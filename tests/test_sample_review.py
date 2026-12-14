"""Measurement comparisons use verified source evidence and preserve gaps."""
from datetime import datetime,timezone
import copy
import pandas as pd
import pytest
from coastaction.evidence.sample_review import archived_field_records,review_measurements
from coastaction.planning.engine import compare_methods
from coastaction.ui.workspace import _site_alternative_table,_comparison_figure
from coastaction.exports.handover import compare_plan_summaries
from test_handover import context
from test_planning_adaptive import inputs,record

NOW=datetime(2026,8,16,tzinfo=timezone.utc)


def test_measurement_comparison_uses_real_values_and_preserves_missing_satellite(inputs):
    df,mission,_,config,evidence,_=context(inputs)
    site=df.site_id.iloc[0]
    evidence[site]["satellite"]={"status":"matched_context_only","chlorophyll_ug_l":3.5,
        "valid_time_utc":"2026-08-15T00:00:00Z","valid_fraction":0.75}
    second=df.site_id.iloc[1]
    evidence[second]["satellite"]={"status":"insufficient_coverage","chlorophyll_ug_l":99.0}
    bad=record(df,2,"bad",value=-1.)
    result=review_measurements([record(df,0,"a",value=2.),record(df,1,"b",value=4.),bad],
                               df,mission,config,evidence,now=NOW)
    assert len(result["accepted"])==2 and len(result["rejected"])==1
    a,b=result["accepted"]
    assert a["sample_minus_model_ug_l"]==pytest.approx(1.)
    assert a["sample_minus_satellite_ug_l"]==pytest.approx(-1.5)
    assert b["satellite_chlorophyll_ug_l"] is None and b["sample_minus_satellite_ug_l"] is None
    assert "negative_chlorophyll" in result["rejected"][0]["reasons"]
    assert not result["independent_validation"]
    broken=copy.deepcopy(evidence);broken[site]["model_source"]["chlorophyll"]+=1
    with pytest.raises(ValueError,match="differs"):
        review_measurements([record(df)],df,mission,config,broken,now=NOW)


def test_archived_field_record_is_traceable_and_native_qc_is_required(inputs):
    df,mission,_,config,evidence,_=context(inputs)
    site=df.iloc[0]
    row={"comparison_status":"matched_provisional","source_file":"station.nc","source_row":42,
         "platform_id":"station","time_utc":"2026-08-15T09:00:00Z","latitude":site.latitude,
         "longitude":site.longitude,"depth":0.,"value_qc":1,"timeQc":1,"positionQc":1,"depthQc":1,
         "matched_field_chlorophyll_ug_l":2.25,"nearest_model_latitude":site.latitude,
         "nearest_model_longitude":site.longitude}
    records=archived_field_records(pd.DataFrame([row]),df)
    assert records[0]["source_reference"]=="station.nc, source row 42"
    # The field sample is at the surface; the model is at 0.501646 m.
    result=review_measurements(records,df,mission,config,evidence,origin="archived_field",now=NOW)
    assert len(result["accepted"])==1 and result["accepted"][0]["depth_m"]==0
    row["positionQc"]=4
    with pytest.raises(ValueError,match="quality flag"):
        archived_field_records(pd.DataFrame([row]),df)


def test_site_alternatives_display_the_same_scores_used_for_selection(inputs):
    df,mission,config,_=inputs
    choice=compare_methods(df,mission,config)["balanced"]["choices"][0]
    displayed=_site_alternative_table(choice,df,"Explore chlorophyll")
    assert displayed[0]["Priority score"]==f"{choice['priority_score']:.3f}"
    assert displayed[0]["New grid cells"]==choice["incremental_coverage_cells"]
    assert displayed[1]["Priority score"]==f"{choice['alternatives'][0]['priority_score']:.3f}"
    assert displayed[1]["New grid cells"]==choice["alternatives"][0]["incremental_cells"]


def test_comparison_chart_uses_exact_plan_summary_values(inputs):
    df,mission,config,_=inputs
    plans=compare_methods(df,mission,config)
    figure=_comparison_figure(plans,"Explore chlorophyll")
    for trace,item in zip(figure.data,compare_plan_summaries(plans)):
        assert trace.x[0]==pytest.approx(item["coverage_fraction"]*100)
        assert trace.y[0]==item["elevated_visit_count"]
