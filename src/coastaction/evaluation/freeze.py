"""Freeze a deterministic model-only evaluation before planner tuning.

Stress cases are explicitly synthetic where they change the source evidence.
No baseline result is evidence of field accuracy or operational feasibility.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd
from pydantic import ValidationError
from coastaction.evidence.candidate_case import verify_candidate_case
from coastaction.evidence.features import distances_m
from coastaction.exports.records import canonical_hash, create_run_dir, digest, environment, write_json
from coastaction.mission import Mission, load_mission


# A tenth of a millimetre is far below the resolution of the source grid. It
# makes mathematically tied distances stable across platform math libraries.
DISTANCE_TIE_TOLERANCE_M = 0.0001
PREFLIGHT_DISTANCE_TOLERANCE_M = 0.001


def _policy(config):
    if config.get("seed") != 42 or config.get("baseline") != "deterministic_farthest_first_southwest_start":
        raise ValueError("Unknown benchmark seed or baseline.")
    if config.get("coverage_radius_m") != 2000 or config.get("missing_signal_percent") != 20:
        raise ValueError("Unknown benchmark coverage or missing-data policy.")
    if (config.get("baseline_distance_tie_tolerance_m") != DISTANCE_TIE_TOLERANCE_M or
            config.get("preflight_mean_distance_tolerance_m") != PREFLIGHT_DISTANCE_TOLERANCE_M):
        raise ValueError("Unknown cross-platform baseline tolerance.")


def farthest_first_order(feasible, chosen, distance, site_ids):
    """Rank farthest options, resolving sub-millimetre ties by stable ID."""
    if not feasible or not chosen:
        raise ValueError("Farthest-first ordering needs candidates and selected sites.")
    values={i:min(float(distance[i,j]) for j in chosen) for i in feasible}
    best=max(values.values())
    tied=[i for i in feasible if best-values[i]<=DISTANCE_TIE_TOLERANCE_M]
    remaining=[i for i in feasible if best-values[i]>DISTANCE_TIE_TOLERANCE_M]
    return (sorted(tied,key=lambda i:site_ids[i])+
            sorted(remaining,key=lambda i:(-values[i],site_ids[i])))


def _preflight_reproduces(actual, expected):
    """Check all decisions exactly, allowing only a 1 mm mean-distance drift."""
    def normalise(value, reference, key=None):
        if key=="mean_nearest_visit_distance_m" and type(value) in (int,float) and type(reference) in (int,float):
            if (math.isfinite(value) and math.isfinite(reference) and
                    math.isclose(value,reference,rel_tol=0,abs_tol=PREFLIGHT_DISTANCE_TOLERANCE_M)):
                return reference
            return value
        if isinstance(value,dict) and isinstance(reference,dict):
            return {k:normalise(v,reference.get(k),k) for k,v in value.items()}
        if isinstance(value,list) and isinstance(reference,list) and len(value)==len(reference):
            return [normalise(v,r) for v,r in zip(value,reference)]
        return value
    return canonical_hash(normalise(actual,expected))==canonical_hash(expected)


def baseline(candidates, mission):
    """Farthest-first geometry baseline, enforcing model-screen constraints.

    A travel limit cannot be checked without routes, so it is never ignored.
    """
    if mission.constraints.travel_limit_km is not None:
        return {"status": "unsupported_travel_constraint", "selected_site_ids": [], "shortfall": None}
    cells = candidates.loc[candidates.model_valid].copy().reset_index(drop=True)
    ids = {site: i for i, site in enumerate(cells.site_id)}
    required = set(mission.constraints.required_site_ids)
    completed = set(mission.constraints.completed_site_ids)
    mandatory = sorted(required | completed)
    if any(site not in ids for site in mandatory):
        return {"status": "unresolved_mandatory_site", "selected_site_ids": [], "shortfall": None}
    eligible = set(cells.loc[cells.eligible_model_screen, "site_id"]) | completed
    if any(site not in eligible for site in mandatory):
        return {"status": "mandatory_site_not_eligible", "selected_site_ids": [], "shortfall": None}
    distance = distances_m(cells.latitude, cells.longitude)
    spacing = mission.constraints.minimum_spacing_m
    chosen = [ids[site] for site in mandatory]
    if any(distance[a, b] < spacing for i, a in enumerate(chosen) for b in chosen[i + 1:]):
        return {"status": "mandatory_sites_too_close", "selected_site_ids": [], "shortfall": None}
    options = [i for i, site in enumerate(cells.site_id) if site in eligible and i not in chosen]
    while len(chosen) < mission.constraints.sample_capacity:
        feasible = [i for i in options if all(distance[i, j] >= spacing for j in chosen)]
        if not feasible:
            break
        if not chosen:
            pick = min(feasible, key=lambda i: (cells.latitude.iloc[i], cells.longitude.iloc[i], cells.site_id.iloc[i]))
        else:
            pick = farthest_first_order(feasible,chosen,distance,cells.site_id.to_numpy())[0]
        chosen.append(pick)
        options.remove(pick)
    return {"status": "complete" if len(chosen) == mission.constraints.sample_capacity else "insufficient_eligible_sites",
            "selected_site_ids": [str(cells.site_id.iloc[i]) for i in chosen],
            "shortfall": mission.constraints.sample_capacity - len(chosen)}


def model_metrics(candidates, selected_ids, radius):
    target = candidates.loc[candidates.model_valid].copy().reset_index(drop=True)
    index = {site: i for i, site in enumerate(target.site_id)}
    if not selected_ids or any(s not in index for s in selected_ids):
        return None
    distance = distances_m(target.latitude, target.longitude)
    nearest = distance[:, [index[s] for s in selected_ids]].min(axis=1)
    selected = target[target.site_id.isin(selected_ids)]
    return {"coverage_fraction": float((nearest <= radius).mean()),
            "mean_nearest_visit_distance_m": float(nearest.mean()),
            "elevated_visit_count": int(selected.elevated.fillna(False).sum()),
            "target_model_cells": len(target)}


def score_selection(candidates, mission, config, selected_ids):
    """Score a fixed selection using the frozen model-only rules."""
    _policy(config)
    errors = []
    if mission.constraints.travel_limit_km is not None:
        errors.append("travel_constraint_not_supported")
    if len(selected_ids) != len(set(selected_ids)):
        errors.append("duplicate_sites")
    if len(selected_ids) > mission.constraints.sample_capacity:
        errors.append("capacity_exceeded")
    required = set(mission.constraints.required_site_ids) | set(mission.constraints.completed_site_ids)
    if not required.issubset(selected_ids):
        errors.append("required_or_completed_site_missing")
    valid = candidates.loc[candidates.model_valid].copy().reset_index(drop=True)
    index = {site:i for i,site in enumerate(valid.site_id)}
    eligible = set(valid.loc[valid.eligible_model_screen,"site_id"]) | set(mission.constraints.completed_site_ids)
    if any(s not in index or s not in eligible for s in selected_ids):
        errors.append("unknown_or_ineligible_site")
    if not errors:
        d=distances_m(valid.latitude,valid.longitude)
        chosen=[index[s] for s in selected_ids]
        if any(d[a,b] < mission.constraints.minimum_spacing_m for i,a in enumerate(chosen) for b in chosen[i+1:]):
            errors.append("minimum_spacing_violated")
    if errors:
        return {"status":"rejected","errors":errors,"model_only_metrics":None}
    shortfall = mission.constraints.sample_capacity - len(selected_ids)
    return {"status":"complete" if shortfall==0 else "partial_with_shortfall",
            "errors":[],"shortfall":shortfall,
            "model_only_metrics":model_metrics(candidates,selected_ids,config["coverage_radius_m"])}


def compare_selection(candidates, mission, config, selected_ids):
    """Compare with exactly the same target area, budget, and eligibility."""
    proposed=score_selection(candidates,mission,config,selected_ids)
    reference=baseline(candidates,mission)
    reference_score=score_selection(candidates,mission,config,reference["selected_site_ids"])
    return {"selection":proposed,"baseline":reference,"baseline_score":reference_score,
            "interpretation":"Model-grid proxies only; no field validation or operational feasibility established."}


def definitions(candidates, mission, config):
    _policy(config)
    valid = candidates.loc[candidates.model_valid].copy()
    if len(valid) < 2:
        raise ValueError("At least two valid model cells are needed for stress cases.")
    midpoint = (mission.region.west + mission.region.east) / 2
    split = valid[["site_id", "latitude", "longitude"]].copy()
    split["partition"] = np.where(split.longitude <= midpoint, "development", "held_out")
    grid = {(int(r.study_grid_row), int(r.study_grid_column)): bool(r.model_valid) for r in candidates.itertuples()}
    edge = [r.site_id for r in valid.itertuples()
            if any((r.study_grid_row + dy, r.study_grid_column + dx) in grid and
                   not grid[(r.study_grid_row + dy, r.study_grid_column + dx)]
                   for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)))]
    missing = [s for s in valid.site_id if int(hashlib.sha256(f"{config['seed']}:{s}".encode()).hexdigest(), 16) % 100 < config["missing_signal_percent"]]
    by_name = {s: group.sort_values("site_id") for s,group in split.groupby("partition")}
    fixture_id = str((by_name.get("development", split).sort_values("site_id")).iloc[0].site_id)
    fixture_model = float(valid.loc[valid.site_id == fixture_id, "chlorophyll_ug_l"].iloc[0])
    synthetic_satellite = fixture_model * 2 + 1
    ids = sorted(valid.site_id)
    cases = [
        {"id":"actual_forecast","kind":"real_model_only","site_ids":ids,"purpose":"Saved model values evaluated with model-derived metrics only."},
        {"id":"ordinary_signal","kind":"real_model_subset","site_ids":sorted(valid.loc[~valid.elevated.fillna(False).astype(bool),"site_id"]),"purpose":"Cells at or below the within-area threshold."},
        {"id":"elevated_signal","kind":"real_model_subset","site_ids":sorted(valid.loc[valid.elevated.fillna(False).astype(bool),"site_id"]),"purpose":"Cells strictly above the within-area threshold; not a bloom diagnosis."},
        {"id":"missing_signal","kind":"synthetic_mask_on_real_grid","seed":config["seed"],"masked_site_ids":sorted(missing),"purpose":"Hide the specified model values; do not impute them."},
        {"id":"poor_source_agreement","kind":"synthetic_fixture_not_real_satellite","site_id":fixture_id,"model_ug_l":fixture_model,"synthetic_satellite_ug_l":synthetic_satellite,"purpose":"Exercise the frozen disagreement rule only."},
        {"id":"coastal_edge_proxy","kind":"real_grid_missing_neighbour_proxy","site_ids":sorted(edge),"purpose":"Screen model cells near an internal missing cell; not a navigability or shoreline test."},
        {"id":"impossible_budget","kind":"synthetic_invalid_constraints","required_site_ids":ids[:2],"sample_capacity":1,"expected":"reject"},
        {"id":"required_excluded_conflict","kind":"synthetic_invalid_constraints","required_site_ids":[ids[0]],"excluded_site_ids":[ids[0]],"expected":"reject"}
    ]
    return split.sort_values("site_id").reset_index(drop=True), cases


def scenario_view(candidates, cases, scenario):
    """Apply frozen scenario rules to both planner and baseline inputs."""
    by_id={case["id"]:case for case in cases}
    if scenario not in by_id:
        raise ValueError("Unknown frozen scenario.")
    definition=by_id[scenario]
    view=candidates.copy()
    if scenario in ("ordinary_signal","elevated_signal","coastal_edge_proxy"):
        view["eligible_model_screen"] &= view.site_id.isin(definition["site_ids"])
    elif scenario=="missing_signal":
        mask=view.site_id.isin(definition["masked_site_ids"])
        view.loc[mask,"eligible_model_screen"]=False
        view.loc[mask,"model_valid"]=False
        view.loc[mask,"chlorophyll_ug_l"]=np.nan
        view["elevated"]=view["elevated"].astype("boolean")
        view.loc[mask,"elevated"]=pd.NA
    elif scenario=="poor_source_agreement":
        mask=view.site_id==definition["site_id"]
        if not mask.any():
            raise ValueError("Synthetic disagreement site is outside the requested partition.")
        view.loc[mask,"satellite_chlorophyll_ug_l"]=definition["synthetic_satellite_ug_l"]
        view.loc[mask,"satellite_comparison_status"]="synthetic_fixture_only"
        view.loc[mask,"quality_status"]="synthetic_disagreement_fixture"
    elif scenario!="actual_forecast":
        raise ValueError("Invalid-constraint scenarios test mission validation and cannot be scored as valid plans.")
    return view


def run_preflight(candidates, mission, config, cases):
    """Exercise fixed checks and baseline; does not run a tuned planner."""
    normal = baseline(candidates, mission)
    case_by_id = {case["id"]:case for case in cases}
    case_results = {}
    for name in ("impossible_budget", "required_excluded_conflict"):
        scenario = case_by_id[name]
        data = mission.model_dump(mode="json")
        data["constraints"].update({k:v for k,v in scenario.items() if k in ("sample_capacity","required_site_ids","excluded_site_ids")})
        try:
            Mission.model_validate(data)
            rejected = False
        except ValidationError:
            rejected = True
        case_results[name] = {"rejected":rejected}
    disagreement = case_by_id["poor_source_agreement"]
    a, b = disagreement["model_ug_l"], disagreement["synthetic_satellite_ug_l"]
    case_results["poor_source_agreement"] = {"synthetic":True,"detected":abs(a-b) > max(1.0, .5*max(a,b))}
    masked = set(case_by_id["missing_signal"]["masked_site_ids"])
    altered = scenario_view(candidates,cases,"missing_signal")
    result = baseline(altered, mission)
    case_results["missing_signal"] = {"masked_count":len(masked),"selected_masked_sites":sorted(masked.intersection(result["selected_site_ids"])),"baseline_status":result["status"]}
    for name in ("ordinary_signal","elevated_signal","coastal_edge_proxy"):
        case_results[name] = {"site_count":len(case_by_id[name]["site_ids"])}
    split, _ = definitions(candidates,mission,config)
    split_results = {}
    for partition in ("development","held_out"):
        ids = set(split.loc[split.partition==partition,"site_id"])
        part = candidates.loc[candidates.site_id.isin(ids)].copy()
        if part.empty:
            split_results[partition] = {"status":"no_model_cells"}
            continue
        choice = baseline(part,mission)
        split_results[partition] = {"baseline":choice,
            "model_only_metrics":model_metrics(part,choice["selected_site_ids"],config["coverage_radius_m"])}
    return {"baseline":normal,"model_only_metrics":model_metrics(candidates,normal["selected_site_ids"],config["coverage_radius_m"]),
            "split_baselines":split_results,"case_checks":case_results,"field_accuracy":"not_evaluated_no_independent_observations",
            "claim_limit":"Model-derived coverage and elevated counts are proxies, not demonstrated sampling performance."}


def freeze(root: Path, case: Path, candidates_run: Path) -> Path:
    verified = verify_candidate_case(root, case, candidates_run)
    config = json.loads((root / "config/evaluation.json").read_text())
    if config["coverage_radius_m"] != verified["summary"]["coverage_radius_m"]:
        raise ValueError("The benchmark and candidate coverage radii must match.")
    mission = load_mission(case / "mission.json")
    candidates = pd.read_csv(candidates_run / "candidates.csv")
    split, cases = definitions(candidates, mission, config)
    result = run_preflight(candidates, mission, config, cases)
    run = create_run_dir(case / "evaluations")
    split.to_csv(run / "split_manifest.csv", index=False)
    write_json(run / "protocol.json",config)
    write_json(run / "cases.json",cases)
    write_json(run / "baseline_preflight.json",result)
    files = ("split_manifest.csv","protocol.json","cases.json","baseline_preflight.json")
    modules = ("src/coastaction/evaluation/freeze.py","src/coastaction/evidence/features.py",
               "src/coastaction/evidence/candidate_case.py","src/coastaction/evidence/case.py",
               "src/coastaction/evidence/align.py","src/coastaction/evidence/portal_field.py","src/coastaction/evidence/native_field.py","src/coastaction/quality/standardise.py",
               "src/coastaction/data/cache.py","src/coastaction/mission.py")
    write_json(run / "manifest.json",{
        "model_case_id":case.name,"candidates_id":candidates_run.name,
        "candidate_manifest_sha256":digest(candidates_run / "manifest.json"),
        "feature_rules_sha256":verified["manifest"]["feature_rules_sha256"],
        "protocol_sha256":canonical_hash(config),
        "artifacts_sha256":{name:digest(run/name) for name in files},
        "algorithm_sha256":{name:digest(root/name) for name in modules},
        "environment":environment(root),"planner_tuned":False,"field_evaluation_ready":False})
    return run


def verify_frozen(root: Path, case: Path, run: Path) -> dict:
    if run.resolve().parent != (case / "evaluations").resolve():
        raise ValueError("Evaluation run must belong to this case.")
    manifest=json.loads((run/"manifest.json").read_text())
    cid=manifest["candidates_id"]
    if Path(cid).name!=cid or manifest["model_case_id"]!=case.name:
        raise ValueError("Evaluation references an invalid case.")
    candidate_run=case/"candidates"/cid
    if digest(candidate_run/"manifest.json")!=manifest["candidate_manifest_sha256"]:
        raise ValueError("Candidate manifest changed.")
    verify_candidate_case(root,case,candidate_run)
    for name,sha in manifest["algorithm_sha256"].items():
        if digest(root/name)!=sha:raise ValueError("Frozen benchmark algorithm changed.")
    for name,sha in manifest["artifacts_sha256"].items():
        if Path(name).name!=name or digest(run/name)!=sha:raise ValueError("Frozen evaluation artifact changed.")
    config=json.loads((run/"protocol.json").read_text())
    if canonical_hash(config)!=manifest["protocol_sha256"]:raise ValueError("Frozen protocol changed.")
    candidates=pd.read_csv(candidate_run/"candidates.csv")
    mission=load_mission(case/"mission.json")
    split,cases=definitions(candidates,mission,config)
    saved_split=pd.read_csv(run/"split_manifest.csv")
    from io import StringIO
    pd.testing.assert_frame_equal(pd.read_csv(StringIO(split.to_csv(index=False))),saved_split,check_dtype=False)
    if canonical_hash(cases)!=canonical_hash(json.loads((run/"cases.json").read_text())):
        raise ValueError("Frozen scenario definitions do not reproduce.")
    result=run_preflight(candidates,mission,config,cases)
    if not _preflight_reproduces(result,json.loads((run/"baseline_preflight.json").read_text())):
        raise ValueError("Baseline preflight does not reproduce.")
    return {"manifest":manifest,"results":result,"split_counts":split.partition.value_counts().to_dict()}
