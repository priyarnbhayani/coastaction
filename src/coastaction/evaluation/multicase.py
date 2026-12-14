"""Compare saved cases under one declared model-grid protocol, not field validation."""
from pathlib import Path
import json

import pandas as pd

from coastaction.evaluation.freeze import verify_frozen
from coastaction.exports.handover import compare_plan_summaries
from coastaction.exports.records import digest
from coastaction.mission import Mission, load_mission
from coastaction.planning.engine import compare_methods


def compare_one_case(frame, mission, config, objective, case_name, field_count=0):
    if objective not in ("chlorophyll", "source_difference"):
        raise ValueError("Unknown comparison objective.")
    payload = mission.model_dump(mode="json")
    payload["constraints"].update(sample_capacity=4, minimum_spacing_m=2000., required_site_ids=[],
                                  excluded_site_ids=[], completed_site_ids=[], travel_limit_km=None, travel_basis=None)
    fixed_mission = Mission.model_validate(payload)
    settings = dict(config)
    settings["priority_objective"] = objective
    # This is an algorithm comparison on the saved model-water candidates;
    # an operator's site restrictions and seabed screen are deliberately not inferred.
    plans = compare_methods(frame, fixed_mission, settings)
    summaries = compare_plan_summaries(plans)
    records = []
    for summary in summaries:
        method = summary["method"]
        plan = plans[method]
        records.append({"case":case_name, "date_utc":mission.window.start.strftime("%Y-%m-%d"),
                        "objective":objective, "method":summary["label"], "method_id":method,
                        "sample_budget":4, "minimum_spacing_m":2000,
                        "status":plan["status"], "reason":plan.get("reason"),
                        "selected_site_ids":";".join(plan["selected_site_ids"]) if plan["status"] == "complete" else "",
                        "model_grid_coverage_fraction":summary["coverage_fraction"],
                        "mean_nearest_visit_distance_m":summary["mean_nearest_visit_distance_m"],
                        "visits_above_area_threshold":summary["elevated_visit_count"],
                        "mean_source_difference_ug_l":summary["mean_source_difference_ug_l"],
                        "comparable_selected_sites":summary["comparable_site_count"],
                        "matched_field_measurements":int(field_count or 0)})
    return records


def compare_saved_cases(root, cases, objective):
    """Verify each saved case and retain an explicit result for unavailable cases."""
    root = Path(root)
    config = json.loads((root / "config/planner.json").read_text())
    rows = []
    for case, evaluation, label in cases:
        case, evaluation = Path(case), Path(evaluation)
        try:
            checked = verify_frozen(root, case, evaluation)
            candidate = case / "candidates" / checked["manifest"]["candidates_id"]
            candidate_manifest = json.loads((candidate / "manifest.json").read_text())
            alignment = case / "alignments" / candidate_manifest["alignment_id"]
            audit = json.loads((alignment / "audit.json").read_text())
            field_count = audit.get("field_comparison", {}).get("matched_provisional") or 0
            result = compare_one_case(pd.read_csv(candidate / "candidates.csv"), load_mission(case / "mission.json"),
                                      config, objective, label, field_count)
            for row in result:
                row.update(case_id=case.name, candidate_id=candidate.name,
                           evaluation_id=evaluation.name, candidate_manifest_sha256=digest(candidate / "manifest.json"),
                           planner_settings_sha256=digest(root / "config/planner.json"))
            rows.extend(result)
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            rows.append({"case":label, "case_id":case.name, "objective":objective,
                         "status":"case_unavailable", "reason":str(exc)})
    return rows
