import numpy as np
from coastaction.evaluation.multicase import compare_one_case
from test_planning_adaptive import inputs


def test_fixed_comparison_is_reproducible_and_uses_same_budget(inputs):
    frame, mission, config, _ = inputs
    rows = compare_one_case(frame,mission,config,"chlorophyll","Example",4)
    assert rows == compare_one_case(frame,mission,config,"chlorophyll","Example",4)
    assert len(rows)==3 and {r["sample_budget"] for r in rows}=={4}
    assert all(r["status"]=="complete" and len(r["selected_site_ids"].split(";"))==4 for r in rows)
    assert all(r["matched_field_measurements"]==4 for r in rows)


def test_satellite_gap_is_reported_for_each_method(inputs):
    frame, mission, config, _ = inputs
    frame=frame.assign(satellite_comparison_status="satellite_missing",satellite_chlorophyll_ug_l=np.nan)
    rows=compare_one_case(frame,mission,config,"source_difference","Example")
    assert all(r["status"]=="infeasible" and r["reason"]=="no_matched_satellite_data" for r in rows)
    assert all(r["model_grid_coverage_fraction"] is None and not r["selected_site_ids"] for r in rows)
