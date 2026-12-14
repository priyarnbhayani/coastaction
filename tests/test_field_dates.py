import pandas as pd
import pytest
from coastaction.evidence.field_dates import available_field_dates
from test_planning_adaptive import inputs


def row(**changes):
    base={"time":"2026-08-15T09:00:00Z","platformId":"STATION1","latitude":60.05,"longitude":24.9,
          "depth":0.5,"chlorophyll_ug_l":2.,"exclusion_flags":0,"valueQc":1,"timeQc":1,"positionQc":1,"depthQc":1}
    return {**base,**changes}


def test_inventory_screens_flags_depth_region_and_timezone(inputs):
    _,mission,_,_=inputs
    records=pd.DataFrame([row(),row(platformId="STATION2"),
                          row(time="2026-08-16T00:30:00+01:00",platformId="STATION2"),
                          row(time="2026-08-16T09:00:00Z"),row(valueQc=4),row(depth=1.0),
                          row(latitude=70),row(time="2026-08-15T09:00:00"),row(chlorophyll_ug_l=-1),
                          row(platformId=" ")])
    dates=available_field_dates(records,mission,.1,.5)
    assert dates==[{"date_utc":"2026-08-15","quality_screened_records":3,"platforms":2,"is_current_case_day":True},
                   {"date_utc":"2026-08-16","quality_screened_records":1,"platforms":1,"is_current_case_day":False}]


def test_inventory_rejects_unverifiable_input(inputs):
    _,mission,_,_=inputs
    with pytest.raises(ValueError):available_field_dates(pd.DataFrame([row()]).drop(columns=["valueQc"]),mission,.1,.5)
    with pytest.raises(ValueError):available_field_dates(pd.DataFrame([row()]),mission,-1,.5)
