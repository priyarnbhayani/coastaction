from coastaction.ui.next_steps import mission_next_steps


def test_next_steps_follow_current_case_and_feasibility():
    audit = {"field_comparison":{"matched_provisional":0}, "satellite_comparison":{"comparable_cells":0}}
    steps = mission_next_steps({"status":"infeasible", "reason":"no_matched_satellite_data"}, audit,
                               "Check source differences")
    by_code = {s["code"]:s for s in steps}
    assert "Explore chlorophyll" in by_code["fix_plan"]["detail"]
    assert {"field_evidence", "satellite_gap", "operations"} <= by_code.keys()
    assert "replay" not in by_code


def test_replay_and_seabed_actions_change_with_the_plan():
    audit = {"field_comparison":{"matched_provisional":4,"native_quality_screened":True},
             "satellite_comparison":{"comparable_cells":10}}
    steps = mission_next_steps({"status":"complete"}, audit, "Check source differences", seabed_screen_enabled=True)
    by_code = {s["code"]:s for s in steps}
    assert "4 matched" in by_code["field_evidence"]["detail"]
    assert "Switch to Explore chlorophyll" in by_code["replay"]["detail"]
    assert "seabed" not in by_code and "satellite_gap" not in by_code
    assert "replay" not in {s["code"] for s in mission_next_steps({"status":"complete"},audit,"Explore chlorophyll",replay_active=True)}
