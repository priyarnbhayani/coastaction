"""The retrospective replay uses only the first two actual matching records."""
from datetime import datetime,timezone
import copy
import pandas as pd
import pytest
from coastaction.planning.replay import replay_archived_field
from test_handover import context
from test_planning_adaptive import inputs,change_mission


def test_replay_is_chronological_reproducible_and_does_not_use_later_samples(inputs):
    df,mission,planner,adaptive,_,audit=context(inputs)
    original=df.copy(deep=True)
    rows=[]
    for i,hour in enumerate((10,9,11)):
        site=df.iloc[i]
        rows.append({"comparison_status":"matched_provisional","source_file":f"station{i}.nc","source_row":i,
            "platform_id":f"P{i}","time_utc":f"2026-08-15T{hour:02d}:00:00Z","latitude":site.latitude,
            "longitude":site.longitude,"depth":0.,"value_qc":1,"timeQc":1,"positionQc":1,"depthQc":1,
            "matched_field_chlorophyll_ug_l":float(i+3),"nearest_model_latitude":site.latitude,"nearest_model_longitude":site.longitude})
    audit=copy.deepcopy(audit);audit["field_comparison"]["native_quality_screened"]=True
    kwargs={"now":datetime(2026,8,16,tzinfo=timezone.utc)}
    result,raw=replay_archived_field(pd.DataFrame(rows),df,mission,planner,adaptive,audit,**kwargs)
    repeated,raw_again=replay_archived_field(pd.DataFrame(rows),df,mission,planner,adaptive,audit,**kwargs)
    assert result==repeated and raw==raw_again
    assert result["status"]=="experimental_real_samples" and result["sample_source"]=="archived_field_replay"
    assert result["replay"]["later_records_not_used"]==1
    assert result["model"]["training_sample_ids"]==["station1.nc:1","station0.nc:0"]
    assert "station2.nc:2" not in result["model"]["training_sample_ids"]
    assert not result["scientifically_validated"] and result["heldout_assessment"]["status"]=="not_reportable"
    pd.testing.assert_frame_equal(df,original)
    conflict=change_mission(mission,excluded_site_ids=[df.iloc[1].site_id])
    with pytest.raises(ValueError,match="site_excluded_by_mission"):
        replay_archived_field(pd.DataFrame(rows),df,conflict,planner,adaptive,audit,**kwargs)
    audit["field_comparison"]["native_quality_screened"]=False
    with pytest.raises(ValueError,match="native quality flags"):
        replay_archived_field(pd.DataFrame(rows),df,mission,planner,adaptive,audit,**kwargs)
