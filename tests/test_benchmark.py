"""Benchmark behavior on explicitly synthetic inputs."""
import json
from pathlib import Path

from coastaction.evaluation.benchmark import calculate, summary_rows
from coastaction.evaluation.freeze import definitions
from coastaction.mission import Mission
from test_planning_adaptive import inputs

ROOT=Path(__file__).resolve().parents[1]


def test_benchmark_keeps_frozen_fixture_in_development_and_checks_constraints(inputs,tmp_path):
    candidates,mission,planner,adaptive=inputs
    payload=mission.model_dump(mode="json")
    payload["region"].update(west=24.8,east=24.90)
    payload["constraints"].update(sample_capacity=2,minimum_spacing_m=0)
    mission=Mission.model_validate(payload)
    policy=json.loads((ROOT/"config/evaluation.json").read_text())
    split,cases=definitions(candidates,mission,policy)
    split.to_csv(tmp_path/"split_manifest.csv",index=False)
    result=calculate(candidates,mission,planner,adaptive,policy,cases,split,tmp_path)
    repeat=calculate(candidates,mission,planner,adaptive,policy,cases,split,tmp_path)
    assert result==repeat
    skipped=next(r for r in result["records"] if r["partition"]=="held_out" and r["scenario"]=="poor_source_agreement")
    assert skipped["status"]=="not_applicable"
    invalid=[r for r in result["records"] if r["scenario"] in ("impossible_budget","required_excluded_conflict")]
    assert len(invalid)==2 and all(r["status"]=="rejected_as_expected" for r in invalid)
    full=next(r for r in result["records"] if r["partition"]=="full")
    assert all(p["capacity"]==2 and p["status"]=="complete" for p in full["plans"].values())
    assert all(s["status"]=="complete" and not s["errors"] for s in full["scores"].values())
    assert len([r for r in summary_rows(result) if r["partition"]=="full"])==3
    assert "NOT REAL FIELD DATA" in result["simulated_update"]["label"]
