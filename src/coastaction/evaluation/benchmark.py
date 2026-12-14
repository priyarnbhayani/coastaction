"""Run the pre-existing frozen cases without changing their rules.

Metrics describe a single model grid and synthetic stress tests. They are not
estimates of field accuracy, ecological benefit, or operator task time.
"""
from pathlib import Path
import json

import pandas as pd
from pydantic import ValidationError

from coastaction.evaluation.freeze import baseline, scenario_view, score_selection, verify_frozen
from coastaction.exports.records import canonical_hash, create_run_dir, digest, environment, write_json
from coastaction.mission import Mission, load_mission
from coastaction.planning.engine import METHODS, apply_constraints, compare_methods
from coastaction.planning.runs import sensitivity, simulation_example


SCENARIOS = ("actual_forecast", "ordinary_signal", "elevated_signal", "missing_signal",
             "poor_source_agreement", "coastal_edge_proxy")
PARTITIONS = ("development", "held_out")
INVALID = ("impossible_budget", "required_excluded_conflict")


def calculate(candidates, mission, config, adaptive_config, protocol, definitions, split, evaluation):
    """Evaluate identical pre-defined cases and keep every decision and failure."""
    by_name = {c["id"]: c for c in definitions}
    records = []
    for partition, scenario in [(p, s) for p in PARTITIONS for s in SCENARIOS] + [("full", "actual_forecast")]:
        if partition == "full":
            base = candidates.copy()
        else:
            ids = set(split.loc[split.partition == partition, "site_id"])
            base = candidates.loc[candidates.site_id.isin(ids)].copy()
        # The frozen source-disagreement fixture was explicitly assigned to the
        # development partition, so it must not be silently moved into holdout.
        if scenario == "poor_source_agreement" and by_name[scenario]["site_id"] not in set(base.site_id):
            records.append({"partition":partition,"scenario":scenario,"status":"not_applicable",
                            "reason":"frozen_synthetic_fixture_outside_partition","plans":{}})
            continue
        frame = scenario_view(base, definitions, scenario)
        frame["scenario_allowed"] = frame.eligible_model_screen
        applied = apply_constraints(frame, mission)
        plans = compare_methods(frame, mission, config)
        scores = {}
        for method, plan in plans.items():
            scores[method] = score_selection(applied, mission, protocol, plan["selected_site_ids"])
            # A complete plan must independently satisfy the frozen scorer.
            if plan["status"] == "complete" and scores[method]["status"] != "complete":
                raise ValueError(f"{partition}/{scenario}/{method}: constraint scoring disagrees with planner")
        ref = baseline(applied, mission)
        if plans["even_coverage"]["selected_site_ids"] != ref["selected_site_ids"]:
            raise ValueError(f"{partition}/{scenario}: spread method differs from the frozen reference")
        records.append({"partition":partition,"scenario":scenario,"status":"evaluated",
                        "kind":by_name[scenario]["kind"],"plans":plans,"scores":scores})
    for name in INVALID:
        case = by_name[name]
        payload = mission.model_dump(mode="json")
        payload["constraints"].update({k:v for k,v in case.items()
            if k in ("sample_capacity","required_site_ids","excluded_site_ids")})
        try:
            Mission.model_validate(payload)
            reasons = []
        except ValidationError as exc:
            reasons = [e["msg"].replace("Value error, ", "") for e in exc.errors(include_url=False, include_input=False)]
        records.append({"partition":"shared_input_validation","scenario":name,
                        "kind":case["kind"],"status":"rejected_as_expected" if reasons else "unexpected_acceptance",
                        "reasons":reasons,"methods":list(METHODS)})
    sens = sensitivity(candidates, mission, config, evaluation)
    sim = simulation_example(candidates, mission, config, adaptive_config)
    return {"records":records,"sensitivity":sens,"simulated_update":sim}


def summary_rows(result):
    rows = []
    for case in result["records"]:
        for method, plan in case.get("plans", {}).items():
            score=case["scores"][method]
            metrics=score.get("model_only_metrics") or {}
            rows.append({"partition":case["partition"],"scenario":case["scenario"],"case_kind":case["kind"],
                "method":method,"status":plan["status"],"budget":plan["capacity"],
                "selected_count":len(plan["selected_site_ids"]),"selected_site_ids":";".join(plan["selected_site_ids"]),
                "coverage_fraction":metrics.get("coverage_fraction"),
                "mean_nearest_visit_distance_m":metrics.get("mean_nearest_visit_distance_m"),
                "elevated_visit_count":metrics.get("elevated_visit_count"),
                "target_model_cells":metrics.get("target_model_cells"),
                "constraint_errors":";".join(score["errors"])})
    return rows


def run_benchmark(root: Path, case: Path, evaluation: Path) -> Path:
    checked = verify_frozen(root, case, evaluation)
    candidate = case / "candidates" / checked["manifest"]["candidates_id"]
    candidates = pd.read_csv(candidate / "candidates.csv")
    mission = load_mission(case / "mission.json")
    config = json.loads((root / "config/planner.json").read_text())
    adaptive = json.loads((root / "config/adaptive.json").read_text())
    protocol = json.loads((evaluation / "protocol.json").read_text())
    cases = json.loads((evaluation / "cases.json").read_text())
    split = pd.read_csv(evaluation / "split_manifest.csv")
    result = calculate(candidates, mission, config, adaptive, protocol, cases, split, evaluation)
    rows = summary_rows(result)
    run = create_run_dir(case / "benchmarks")
    write_json(run / "benchmark.json", result)
    pd.DataFrame(rows).to_csv(run / "results.csv", index=False)
    evaluated = [r for r in result["records"] if r["status"] == "evaluated"]
    invalid = [r for r in result["records"] if r["scenario"] in INVALID]
    failures = [{"case":r["scenario"],"partition":r["partition"],"method":m,"reason":p.get("reason")}
                for r in evaluated for m,p in r["plans"].items() if p["status"] != "complete"]
    violations = [{"case":r["scenario"],"partition":r["partition"],"method":m,"errors":s["errors"]}
                  for r in evaluated for m,s in r["scores"].items() if s["errors"]]
    if any(r["status"] != "rejected_as_expected" for r in invalid):
        failures.append({"case":"invalid_constraint_validation","reason":"unexpectedly accepted"})
    sim = result["simulated_update"].get("result", {})
    info = {"case_id":case.name,"evaluation_id":evaluation.name,"candidate_id":candidate.name,
            "partition_counts":checked["split_counts"],"evaluated_scenario_partitions":len(evaluated),
            "method_runs":len(rows),"stress_fixture_not_applicable":1,
            "invalid_constraint_scenarios":len(invalid),"failures":failures,"constraint_violations":violations,
            "independent_field_accuracy":"not_reportable_no_matched_independent_field_chlorophyll",
            "practitioner_comparison":"not_run_no_participant",
            "adaptive_comparison":"synthetic_software_demonstration_only",
            "simulated_remaining_sites_changed":sim.get("remaining_sites_changed"),
            "limitations":["Single model day and one region; spatial holdout is not independent field validation.",
              "Area threshold is shared across partitions; no buffer between partitions.",
              "Coverage is a proxy based on valid model-cell centres within 2 km, not surveyed water area.",
              "The benchmark disagreement fixture and adaptive samples are synthetic; no benefit or calibrated uncertainty is claimed.",
              "Operator access and travel safety are not verified."]}
    write_json(run / "summary.json", info)
    modules=["src/coastaction/evaluation/benchmark.py","src/coastaction/planning/engine.py",
             "src/coastaction/planning/runs.py","src/coastaction/planning/adaptive.py"]
    files=["benchmark.json","results.csv","summary.json"]
    write_json(run / "manifest.json", {"kind":"frozen_model_only_benchmark","case_id":case.name,
        "evaluation_id":evaluation.name,"evaluation_manifest_sha256":digest(evaluation/"manifest.json"),
        "planner_settings_sha256":canonical_hash(config),"adaptive_settings_sha256":canonical_hash(adaptive),
        "algorithm_sha256":{f:digest(root/f) for f in modules},"artifacts_sha256":{f:digest(run/f) for f in files},
        "environment":environment(root)})
    return run


def verify_benchmark(root: Path, case: Path, run: Path) -> dict:
    """Check provenance and output integrity before presenting saved results."""
    if run.resolve().parent != (case / "benchmarks").resolve():
        raise ValueError("Benchmark belongs to a different case.")
    m=json.loads((run / "manifest.json").read_text())
    eid=m["evaluation_id"]
    if m["case_id"] != case.name or Path(eid).name != eid:
        raise ValueError("Invalid benchmark case or evaluation.")
    evaluation=case / "evaluations" / eid
    if digest(evaluation / "manifest.json") != m["evaluation_manifest_sha256"]:
        raise ValueError("Frozen evaluation changed.")
    verify_frozen(root,case,evaluation)
    for name,sha in m["algorithm_sha256"].items():
        if digest(root/name) != sha: raise ValueError("Benchmark algorithm changed.")
    for name,sha in m["artifacts_sha256"].items():
        if Path(name).name != name or digest(run/name) != sha: raise ValueError("Benchmark output changed.")
    for file,key in (("planner.json","planner_settings_sha256"),("adaptive.json","adaptive_settings_sha256")):
        if canonical_hash(json.loads((root / "config" / file).read_text())) != m[key]:
            raise ValueError("Benchmark settings changed.")
    return json.loads((run / "summary.json").read_text())
