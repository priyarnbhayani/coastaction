"""A transparent retrospective what-if using archived field measurements."""
import pandas as pd
from coastaction.evidence.sample_review import archived_field_records
from coastaction.planning.adaptive import validate_samples,update_plan


def replay_archived_field(field_audit,candidates,mission,planner_config,adaptive_config,audit,*,now=None):
    """Use the first two archived matched records; never expose later values to the update.

    The measurements were collected independently of this particular plan. This
    is a retrospective what-if, not an adaptive-policy evaluation or proof of
    improvement, and issue-time/assimilation independence remain unresolved.
    """
    if not audit.get("field_comparison",{}).get("native_quality_screened"):
        raise ValueError("The archived records do not include screened native quality flags.")
    if planner_config.get("priority_objective","chlorophyll")!="chlorophyll":
        raise ValueError("The historical update requires the chlorophyll objective.")
    records=archived_field_records(field_audit,candidates)
    if len(records)<2:raise ValueError("At least two matched archived measurements are needed for this replay.")
    records.sort(key=lambda r:(pd.Timestamp(r["time_utc"]).value,r["sample_id"]))
    selected=records[:2]
    checked=validate_samples(selected,candidates,mission,adaptive_config,origin="real",now=now)
    if checked["rejected"]:
        reasons=sorted({reason for row in checked["rejected"] for reason in row["reasons"]})
        raise ValueError("The first two archived samples conflict with the current mission: "+", ".join(reasons))
    result=update_plan(candidates,mission,planner_config,adaptive_config,checked)
    result["sample_source"]="archived_field_replay"
    result["replay"]={"kind":"retrospective_archived_field_what_if",
        "selection_rule":"first_two_quality_screened_matched_records_by_collection_time_then_sample_id",
        "matched_archived_records":len(records),"used_records":len(selected),"later_records_not_used":len(records)-len(selected),
        "field_matching_audit_sha256":audit.get("artifact_sha256",{}).get("field_match_audit.csv"),
        "forecast_issue_time":audit.get("sources",{}).get("model",{}).get("forecast_issue_time"),
        "assimilation_independence":"not_established",
        "interpretation":"Retrospective what-if using real historical measurements; the stations were not selected by this planner. Not a field-performance validation."}
    raw=pd.DataFrame(selected).to_csv(index=False).encode("utf-8")
    return result,raw
