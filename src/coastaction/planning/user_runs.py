"""Preserve user plans and imported sample files with versioned results."""
from pathlib import Path
from datetime import datetime,timezone
import json
from coastaction.exports.records import canonical_hash,create_run_dir,digest,environment,write_json


def update_context_signature(case: Path,candidate: Path,mission,planner_config,adaptive_config):
    body=mission.model_dump(mode="json") if hasattr(mission,"model_dump") else mission
    return canonical_hash({"case":case.name,"candidate_manifest":digest(candidate/"manifest.json"),
                           "mission":body,"planner":planner_config,"adaptive":adaptive_config})


def save_interactive_plan(root: Path,case: Path,candidate: Path,mission,config,plans,handover=None,bundle_bytes=None)->Path:
    run=create_run_dir(case/"interactive_plans")
    write_json(run/"mission.json",mission.model_dump(mode="json"))
    write_json(run/"planner_settings.json",config)
    write_json(run/"plans.json",plans)
    files=["mission.json","planner_settings.json","plans.json"]
    if handover is not None:
        write_json(run/"result.json",handover["result"])
        files.append("result.json")
    if bundle_bytes is not None:
        (run/"handover.zip").write_bytes(bundle_bytes)
        files.append("handover.zip")
    write_json(run/"manifest.json",{"kind":"user_plan","created_at_utc":datetime.now(timezone.utc).isoformat(),
        "case_id":case.name,"candidate_id":candidate.name,"candidate_manifest_sha256":digest(candidate/"manifest.json"),
        "mission_sha256":canonical_hash(mission.model_dump(mode="json")),"settings_sha256":canonical_hash(config),
        "artifacts_sha256":{f:digest(run/f) for f in files},"environment":environment(root),
        "access_verified":False,"independent_field_validation":False})
    return run


def save_update_run(root: Path,case: Path,candidate: Path,mission,planner_config,adaptive_config,result,original_bytes:bytes,origin:str)->Path:
    if origin not in ("real","simulation"):raise ValueError("Unknown sample origin.")
    run=create_run_dir(case/"updates")
    (run/"samples_original.csv").write_bytes(original_bytes)
    write_json(run/"mission_before.json",mission.model_dump(mode="json"))
    write_json(run/"planner_settings.json",planner_config)
    write_json(run/"adaptive_settings.json",adaptive_config)
    write_json(run/"update.json",result)
    files=("samples_original.csv","mission_before.json","planner_settings.json","adaptive_settings.json","update.json")
    write_json(run/"manifest.json",{"kind":"sample_update","created_at_utc":datetime.now(timezone.utc).isoformat(),
        "case_id":case.name,"candidate_id":candidate.name,"candidate_manifest_sha256":digest(candidate/"manifest.json"),
        "origin":origin,"source_file_preserved":True,"sample_sha256":digest(run/"samples_original.csv"),
        "artifacts_sha256":{f:digest(run/f) for f in files},"environment":environment(root),
        "scientific_validation":False,"field_independence":"not_established"})
    return run


def list_update_runs(case: Path):
    records=[]
    for path in sorted((case/"updates").glob("*/manifest.json"),reverse=True):
        try:
            meta=json.loads(path.read_text())
            if meta.get("kind")=="sample_update" and meta.get("case_id")==case.name:
                records.append({"run_id":path.parent.name,"created_at_utc":meta["created_at_utc"],"origin":meta["origin"]})
        except (OSError,ValueError,KeyError):continue
    return records


def list_plan_runs(case: Path):
    records=[]
    for path in sorted((case/"interactive_plans").glob("*/manifest.json"),reverse=True):
        try:
            meta=json.loads(path.read_text())
            if meta.get("kind")=="user_plan" and meta.get("case_id")==case.name:
                records.append({"run_id":path.parent.name,"created_at_utc":meta["created_at_utc"]})
        except (OSError,ValueError,KeyError):continue
    return records


def load_plan_run(case: Path,candidate: Path,run: Path):
    """Reopen only a plan whose inputs and current decisions still reproduce."""
    from coastaction.mission import Mission,load_mission
    from coastaction.planning.engine import compare_methods
    import pandas as pd
    if run.resolve().parent!=(case/"interactive_plans").resolve():raise ValueError("Plan does not belong to this case.")
    meta=json.loads((run/"manifest.json").read_text())
    if meta["kind"]!="user_plan" or meta["case_id"]!=case.name or meta["candidate_id"]!=candidate.name:
        raise ValueError("Plan refers to different evidence.")
    if digest(candidate/"manifest.json")!=meta["candidate_manifest_sha256"]:raise ValueError("Candidate evidence changed.")
    required={"mission.json","planner_settings.json","plans.json"}
    if not required.issubset(meta["artifacts_sha256"]):raise ValueError("Saved plan artifacts are incomplete.")
    for name,sha in meta["artifacts_sha256"].items():
        if Path(name).name!=name or digest(run/name)!=sha:raise ValueError("A saved plan file has changed.")
    mission=Mission.model_validate_json((run/"mission.json").read_text())
    settings=json.loads((run/"planner_settings.json").read_text())
    plans=json.loads((run/"plans.json").read_text())
    if canonical_hash(mission.model_dump(mode="json"))!=meta["mission_sha256"] or canonical_hash(settings)!=meta["settings_sha256"]:
        raise ValueError("Saved plan settings do not match the manifest.")
    base=load_mission(case/"mission.json")
    if any(getattr(mission,x)!=getattr(base,x) for x in ("region","window","depth","comparison")):
        raise ValueError("Saved plan does not match the data case.")
    result=json.loads((run/"result.json").read_text()) if (run/"result.json").exists() else None
    update=None;controls_mission=mission;predictions=None;note=""
    if result:
        result_without_hash={k:v for k,v in result.items() if k!="result_sha256"}
        if result.get("result_sha256")!=canonical_hash(result_without_hash) or result["plans"]!=plans:
            raise ValueError("Saved handover and plan do not match.")
        note=result["review"]["notes"]
        if result["plan_kind"]!="original":
            rid=result["update_reference"]["run_id"]
            if Path(rid).name!=rid:raise ValueError("Invalid update identifier.")
            update=load_update_run(case,candidate,case/"updates"/rid)
            if not update["engine_current"] or update["metadata"]["sample_sha256"]!=result["update_reference"]["sample_sha256"]:
                raise ValueError("The saved update uses different samples or an earlier calculation version.")
            if canonical_hash(update["result"])!=canonical_hash(result["update"]):raise ValueError("Saved update and plan do not match.")
            controls_mission=Mission.model_validate_json((case/"updates"/rid/"mission_before.json").read_text())
            predictions={r["site_id"]:r["conditioned_median_ug_l"] for r in update["result"]["model"]["predictions"]}
    candidates=pd.read_csv(candidate/"candidates.csv")
    if settings.get("exclusion_rectangle"):
        from coastaction.planning.exclusions import excluded_site_ids
        if "explicit_excluded_site_ids" not in settings:raise ValueError("Saved exclusion settings are incomplete.")
        expected=set(settings["explicit_excluded_site_ids"])|set(excluded_site_ids(candidates,settings["exclusion_rectangle"]))
        if expected!=set(mission.constraints.excluded_site_ids):
            raise ValueError("Saved exclusion area does not match the excluded sites.")
    if settings.get("bathymetry_screen"):
        from coastaction.planning.bathymetry import load_grid,enrich_candidates
        grid=load_grid(case.parents[2])
        if grid is None:raise ValueError("The seabed grid used by this saved plan is unavailable.")
        candidates=enrich_candidates(candidates,grid,settings["bathymetry_screen"])
    if canonical_hash(compare_methods(candidates,mission,settings,predictions))!=canonical_hash(plans):
        raise ValueError("Saved plan no longer reproduces with the current calculation.")
    return {"mission":controls_mission,"settings":settings,"plans":plans,"update":update,"review_notes":note}


def load_update_run(case: Path,candidate: Path,run: Path):
    """Verify persisted update bytes before reopening them."""
    if run.resolve().parent!=(case/"updates").resolve():raise ValueError("Update does not belong to this case.")
    meta=json.loads((run/"manifest.json").read_text())
    if meta["kind"]!="sample_update" or meta["case_id"]!=case.name or meta["candidate_id"]!=candidate.name:
        raise ValueError("Update refers to different evidence.")
    if digest(candidate/"manifest.json")!=meta["candidate_manifest_sha256"]:raise ValueError("Candidate evidence changed.")
    expected={"samples_original.csv","mission_before.json","planner_settings.json","adaptive_settings.json","update.json"}
    if set(meta["artifacts_sha256"])!=expected:raise ValueError("Update artifact list is incomplete.")
    for name,sha in meta["artifacts_sha256"].items():
        if digest(run/name)!=sha:raise ValueError("Saved update file is missing or has changed.")
    if digest(run/"samples_original.csv")!=meta["sample_sha256"]:raise ValueError("Saved sample file has changed.")
    result=json.loads((run/"update.json").read_text())
    if result["validation"]["origin"]!=meta["origin"]:raise ValueError("Update origin does not match its manifest.")
    mission=json.loads((run/"mission_before.json").read_text())
    settings=json.loads((run/"planner_settings.json").read_text())
    adaptive=json.loads((run/"adaptive_settings.json").read_text())
    signature=update_context_signature(case,candidate,mission,settings,adaptive)
    root=case.parents[2];saved_environment=meta.get("environment",{});saved_sources=saved_environment.get("source_files",{})
    files=("src/coastaction/planning/engine.py","src/coastaction/planning/adaptive.py")
    if settings.get("bathymetry_screen"):files+=("src/coastaction/planning/bathymetry.py",)
    if settings.get("exclusion_rectangle"):files+=("src/coastaction/planning/exclusions.py",)
    if result.get("sample_source")=="archived_field_replay":
        files+=("src/coastaction/planning/replay.py","src/coastaction/evidence/sample_review.py")
    import importlib.metadata,platform
    versions=saved_environment.get("packages",{})
    try:versions_match=all(versions.get(name)==importlib.metadata.version(name) for name in ("numpy","scipy","pandas"))
    except importlib.metadata.PackageNotFoundError:versions_match=False
    engine_current=(all(saved_sources.get(path)==digest(root/path) for path in files)
                    and saved_environment.get("requirements_sha256")==digest(root/"requirements.lock")
                    and saved_environment.get("python")==platform.python_version()
                    and versions_match)
    return {"signature":signature,"result":result,"run_id":run.name,"metadata":meta,"engine_current":engine_current}
