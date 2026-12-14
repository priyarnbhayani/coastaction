"""Save reproducible plans, development cases and sensitivity checks."""
from datetime import timedelta
from pathlib import Path
import json
import pandas as pd
from pydantic import ValidationError
from coastaction.evaluation.freeze import scenario_view,score_selection,verify_frozen
from coastaction.exports.records import canonical_hash,create_run_dir,digest,environment,write_json
from coastaction.mission import Mission,load_mission
from coastaction.planning.engine import METHODS,compare_methods,select_sites
from coastaction.planning.adaptive import validate_samples,update_plan


def development_results(candidates,mission,config,evaluation):
    cases=json.loads((evaluation/"cases.json").read_text())
    split=pd.read_csv(evaluation/"split_manifest.csv")
    ids=set(split.loc[split.partition=="development","site_id"])
    dev=candidates.loc[candidates.site_id.isin(ids)].copy()
    protocol=json.loads((evaluation/"protocol.json").read_text())
    output=[]
    for name in ("actual_forecast","ordinary_signal","elevated_signal","missing_signal","poor_source_agreement","coastal_edge_proxy",
                 "impossible_budget","required_excluded_conflict"):
        if name in ("impossible_budget","required_excluded_conflict"):
            definition=next(c for c in cases if c["id"]==name)
            payload=mission.model_dump(mode="json")
            payload["constraints"].update({k:v for k,v in definition.items() if k in ("sample_capacity","required_site_ids","excluded_site_ids")})
            try:
                Mission.model_validate(payload)
                raise ValueError("The frozen invalid-constraint case unexpectedly passed validation.")
            except ValidationError as exc:
                reasons=[e["msg"].replace("Value error, ","") for e in exc.errors(include_url=False,include_input=False)]
                plans={method:{"method":method,"status":"infeasible","reason_code":"invalid_mission_constraints",
                               "reasons":reasons,"selected_site_ids":[],"choices":[],"model_only_metrics":None} for method in METHODS}
                output.append({"case_id":name,"partition":"development","plans":plans,
                               "frozen_rule_scores":{method:None for method in METHODS},"real_field_validation":False})
                continue
        scenario=scenario_view(dev,cases,name)
        scenario["scenario_allowed"]=scenario.eligible_model_screen
        plans=compare_methods(scenario,mission,config)
        scores={}
        for method,plan in plans.items():
            scores[method]=score_selection(scenario,mission,protocol,plan["selected_site_ids"]) if plan["status"]=="complete" else None
        output.append({"case_id":name,"partition":"development","plans":plans,"frozen_rule_scores":scores,
                       "real_field_validation":False})
    return output


def sensitivity(candidates,mission,config,evaluation):
    split=pd.read_csv(evaluation/"split_manifest.csv")
    ids=set(split.loc[split.partition=="development","site_id"])
    dev=candidates.loc[candidates.site_id.isin(ids)].copy()
    reference=select_sites(dev,mission,config,"balanced")
    cases=[]
    def run(name,payload=None,settings=None):
        try:
            changed=Mission.model_validate(payload) if payload is not None else mission
            result=select_sites(dev,changed,settings or config,"balanced")
            cases.append({"change":name,"plan":result})
        except (ValueError,ValidationError) as exc:
            cases.append({"change":name,"plan":{"status":"infeasible","reason":str(exc)}})
    for budget in sorted(set([max(1,mission.constraints.sample_capacity-1),mission.constraints.sample_capacity,mission.constraints.sample_capacity+1])):
        data=mission.model_dump(mode="json");data["constraints"]["sample_capacity"]=budget
        run(f"capacity_{budget}",data)
    discretionary=[c["site_id"] for c in reference["choices"] if c["role"]=="selected"]
    if discretionary:
        data=mission.model_dump(mode="json")
        data["constraints"]["excluded_site_ids"]=sorted(set(data["constraints"]["excluded_site_ids"])|{discretionary[0]})
        run("exclude_first_discretionary_site",data)
    for signal in (.55,.75):
        settings=dict(config);settings["signal_weight"]=signal;settings["coverage_weight"]=round(1-signal,2)
        run(f"signal_weight_{signal:.2f}",settings=settings)
    return {"partition":"development","reference_plan":reference,"cases":cases,
            "interpretation":"Sensitivity checks only; no weight selection from held-out results."}


def simulation_example(candidates,mission,planner_config,adaptive_config):
    original=select_sites(candidates,mission,planner_config,"balanced")
    choices=[x for x in original["choices"] if x["role"]=="selected"][:2]
    if len(choices)<2:return {"status":"simulation_not_available","reason":"Two discretionary sites are needed."}
    rows=[]
    for i,choice in enumerate(choices):
        time=(mission.window.start+timedelta(hours=9,minutes=10*i)).isoformat()
        rows.append({"sample_id":f"SIM-{i+1}","site_id":choice["site_id"],"time_utc":time,
                     "latitude":choice["latitude"],"longitude":choice["longitude"],
                     "depth_m":mission.depth.target_m,"chlorophyll":max(.01,choice["model_chlorophyll_ug_l"]*(.35 if i==0 else .5)),
                     "unit":"ug/L","value_qc":1,"source_reference":"synthetic software demonstration; not field data"})
    validation=validate_samples(rows,candidates,mission,adaptive_config,origin="simulation")
    return {"label":"SIMULATED MEASUREMENTS — NOT REAL FIELD DATA",
            "input_records":rows,"result":update_plan(candidates,mission,planner_config,adaptive_config,validation)}


def create_plan_run(root: Path,case: Path,evaluation: Path)->Path:
    checked=verify_frozen(root,case,evaluation)
    candidate=case/"candidates"/checked["manifest"]["candidates_id"]
    df=pd.read_csv(candidate/"candidates.csv")
    mission=load_mission(case/"mission.json")
    config=json.loads((root/"config/planner.json").read_text())
    adaptive=json.loads((root/"config/adaptive.json").read_text())
    plans=compare_methods(df,mission,config)
    dev=development_results(df,mission,config,evaluation)
    sensitivity_result=sensitivity(df,mission,config,evaluation)
    simulated=simulation_example(df,mission,config,adaptive)
    run=create_run_dir(case/"plans")
    write_json(run/"plans.json",plans)
    write_json(run/"development_cases.json",dev)
    write_json(run/"sensitivity.json",sensitivity_result)
    write_json(run/"simulation_example.json",simulated)
    write_json(run/"planner_settings.json",config)
    write_json(run/"adaptive_settings.json",adaptive)
    summary=[]
    for method,plan in plans.items():
        metrics=plan["model_only_metrics"] or {}
        summary.append({"method":method,"status":plan["status"],"selected_site_ids":";".join(plan["selected_site_ids"]),
                        "model_grid_coverage_fraction":metrics.get("coverage_fraction"),
                        "elevated_model_cells_selected":metrics.get("elevated_visit_count")})
    pd.DataFrame(summary).to_csv(run/"comparison.csv",index=False)
    files=["plans.json","development_cases.json","sensitivity.json","simulation_example.json","planner_settings.json","adaptive_settings.json","comparison.csv"]
    modules=["src/coastaction/planning/engine.py","src/coastaction/planning/adaptive.py","src/coastaction/planning/runs.py"]
    manifest={"model_case_id":case.name,"evaluation_id":evaluation.name,"candidate_id":candidate.name,
              "evaluation_manifest_sha256":digest(evaluation/"manifest.json"),"candidate_manifest_sha256":digest(candidate/"manifest.json"),
              "planner_settings_sha256":canonical_hash(config),"adaptive_settings_sha256":canonical_hash(adaptive),
              "artifacts_sha256":{f:digest(run/f) for f in files},"algorithm_sha256":{f:digest(root/f) for f in modules},
              "environment":environment(root),"independent_field_validation":False,"sample_example_origin":"simulation"}
    write_json(run/"manifest.json",manifest)
    return run


def verify_plan_run(root: Path,case: Path,run: Path):
    if run.resolve().parent!=(case/"plans").resolve():raise ValueError("Plan run must belong to this case.")
    manifest=json.loads((run/"manifest.json").read_text())
    if manifest["model_case_id"]!=case.name:raise ValueError("Plan belongs to a different case.")
    eid=manifest["evaluation_id"]
    if Path(eid).name!=eid:raise ValueError("Invalid evaluation identifier.")
    evaluation=case/"evaluations"/eid
    if digest(evaluation/"manifest.json")!=manifest["evaluation_manifest_sha256"]:raise ValueError("Frozen evaluation changed.")
    verify_frozen(root,case,evaluation)
    candidate=case/"candidates"/manifest["candidate_id"]
    if candidate.resolve().parent!=(case/"candidates").resolve() or digest(candidate/"manifest.json")!=manifest["candidate_manifest_sha256"]:
        raise ValueError("Candidate evidence changed.")
    for name,sha in manifest["algorithm_sha256"].items():
        if digest(root/name)!=sha:raise ValueError("Plan algorithm changed.")
    for name,sha in manifest["artifacts_sha256"].items():
        if Path(name).name!=name or digest(run/name)!=sha:raise ValueError("Plan artifact changed.")
    config=json.loads((run/"planner_settings.json").read_text())
    adaptive=json.loads((run/"adaptive_settings.json").read_text())
    if canonical_hash(config)!=manifest["planner_settings_sha256"] or canonical_hash(adaptive)!=manifest["adaptive_settings_sha256"]:
        raise ValueError("Plan settings changed.")
    df=pd.read_csv(candidate/"candidates.csv");mission=load_mission(case/"mission.json")
    expected={"plans.json":compare_methods(df,mission,config),
              "development_cases.json":development_results(df,mission,config,evaluation),
              "sensitivity.json":sensitivity(df,mission,config,evaluation),
              "simulation_example.json":simulation_example(df,mission,config,adaptive)}
    for name,obj in expected.items():
        if canonical_hash(obj)!=canonical_hash(json.loads((run/name).read_text())):raise ValueError(f"{name} does not reproduce.")
    return {"manifest":manifest,"plans":expected["plans.json"],"development_cases":len(expected["development_cases.json"]),
            "simulation_status":expected["simulation_example.json"].get("result",{}).get("status")}
