"""Actions derived from the current mission, rather than a generic checklist."""


def mission_next_steps(plan, audit, objective, *, seabed_screen_enabled=False,
                       exclusion_area_enabled=False, replay_active=False):
    actions = []
    if plan.get("status") != "complete":
        reason = plan.get("reason") or "unknown"
        fixes = {
            "no_matched_satellite_data": "Choose Explore chlorophyll or a case with comparable satellite cells.",
            "mandatory_sites_too_close": "Reduce the minimum spacing or change the required sites.",
            "mandatory_site_not_eligible": "Change the required site or the site and seabed rules.",
            "insufficient_eligible_sites": "Reduce the sample budget or spacing, or relax an exclusion.",
            "greedy_search_incomplete": "Try reducing the sample budget or spacing, or changing site rules. Another feasible arrangement may exist.",
            "unsupported_travel_constraint": "This planner cannot evaluate the travel limit; remove it to explore a plan and assess travel separately.",
        }
        actions.append({"code":"fix_plan", "title":"Make the plan feasible",
                        "detail":fixes.get(reason, f"Review the mission settings: {reason.replace('_', ' ')}.")})
    field = audit.get("field_comparison", {})
    matches = int(field.get("matched_provisional") or 0)
    if not field.get("independent_evaluation_ready", False):
        if matches:
            detail = (f"This case has {matches} matched field measurement{'s' if matches != 1 else ''}; "
                      "more independent observations are needed to test field performance. "
                      + ("Open Evidence to inspect the available field dates." if field.get("native_quality_screened")
                         else "Open Evidence to inspect the available measurements."))
        else:
            detail = ("No matched field measurements were found in the checked source for this case. "
                      "Open the Skagerrak case or add suitable observations to investigate the results.")
        actions.append({"code":"field_evidence", "title":"Strengthen the field evidence", "detail":detail})
    if not (audit.get("satellite_comparison", {}).get("comparable_cells") or 0):
        actions.append({"code":"satellite_gap", "title":"Address the satellite gap",
                        "detail":"Try a case with matching satellite data to compare the two sources; missing values are not filled."})
    if matches >= 2 and field.get("native_quality_screened") and not replay_active:
        prefix = "Switch to Explore chlorophyll, then open" if objective == "Check source differences" else "Open"
        actions.append({"code":"replay", "title":"Try the historical sample replay",
                        "detail":f"{prefix} Results → Experimental plan update to replay two archived measurements. It is a what-if, not proof of improvement."})
    if not seabed_screen_enabled:
        actions.append({"code":"seabed", "title":"Check the seabed context",
                        "detail":"Enable the seabed-grid screen where available; the grid is not a navigation chart."})
    actions.append({"code":"operations", "title":"Add the real operating constraints",
                    "detail":("The exclusion area screens candidate centres. Confirm actual site access and travel separately."
                              if exclusion_area_enabled else
                              "Enter known site or area exclusions, and confirm actual site access and travel separately.")})
    return actions
