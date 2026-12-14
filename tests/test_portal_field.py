import pandas as pd
import pytest
from coastaction.evidence.portal_field import screen_portal_field


SOURCE={"product_id":"INSITU_GLO_BGC_DISCRETE_MY_013_046",
        "dataset_id":"cmems_obs-ins_glo_bgc-chl_my_na_irr","version":"202411","part":"history",
        "variable":"CPHL","units":"mg m-3","standard_name":"mass_concentration_of_chlorophyll_a_in_sea_water"}


def test_portal_screen_keeps_raw_and_excludes_bad_quality_and_duplicates(tmp_path):
    raw=("# Product: INSITU_GLO_BGC_DISCRETE_MY_013_046\n"
         "# Dataset: cmems_obs-ins_glo_bgc-chl_my_na_irr\n"
         "# Variable: another catalogue variable\n\n"
         "parameter,platformId,time,longitude,latitude,depth,value,valueQc\n"
         "CPHL,station1,2023-07-15T11:53:00Z,12.7497,55.8662,0,1.2,1\n"
         "CPHL,station2,2023-07-15T12:00:00Z,12.7500,55.8600,0,2.0,5\n"
         "CPHL,station1,2023-07-15T11:53:00Z,12.7497,55.8662,0,1.2,1\n")
    path=tmp_path/"portal.csv";path.write_text(raw)
    result,report=screen_portal_field(path,SOURCE)
    assert path.read_text()==raw
    assert result.exclusion_flags.tolist()==[0,2,128]
    assert result.chlorophyll_ug_l.iloc[0]==1.2
    assert result.chlorophyll_ug_l.iloc[1:].isna().all()
    assert report["screened_records"]==1 and not report["independent_validation_ready"]
    assert report["native_time_position_depth_qc"]=="not supplied in portal CSV"
    with pytest.raises(ValueError,match="product or dataset"):
        screen_portal_field(path,{**SOURCE,"dataset_id":"wrong_dataset"})
