"""Synthetic fixtures verify mechanics only, never ocean or field accuracy."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from coastaction.evidence.features import build_features, incremental_coverage
from coastaction.evidence.align import align_satellite
from coastaction.evaluation.freeze import baseline, definitions, run_preflight, scenario_view, score_selection
from coastaction.mission import Mission, load_mission

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def sample():
    mission=load_mission(ROOT/"config/mission.json")
    config=json.loads((ROOT/"config/features.json").read_text())
    source=json.loads((ROOT/"config/sources.json").read_text())["sources"][0]
    data=np.array([[[[1.,2.],[3.,np.nan]]]])
    flags=np.array([[[[0,0],[0,1]]]])
    model=xr.Dataset({"chlorophyll_ug_l":(("time","depth","latitude","longitude"),data),
                      "exclusion_flags":(("time","depth","latitude","longitude"),flags)},
                     coords={"time":[np.datetime64("2026-08-15")],"depth":[.5016462206840515],
                             "latitude":[60.01,60.03],"longitude":[24.81,24.84]})
    return model,mission,source,config

def test_candidate_features_and_exclusions_are_auditable(sample):
    model,mission,source,config=sample
    rows,evidence,summary=build_features(model,mission,source,config)
    assert summary["model_valid_cells"]==3 and summary["eligible_model_cells"]==3
    assert summary["threshold_ug_l"]==pytest.approx(2.5)
    assert rows.loc[rows.model_valid,"elevated"].tolist()==[False,False,True]
    assert rows.loc[~rows.model_valid,"eligibility_reason"].iloc[0]=="missing_or_invalid_model_water_cell"
    assert evidence[0]["comparison"]["reference_period_anomaly"] is None
    assert evidence[0]["field"]["independent_validation"]=="not_established"
    assert evidence[0]["eligibility"]["access"]=="not_verified"
    chosen=rows.loc[rows.model_valid,"site_id"].iloc[0]
    payload=mission.model_dump(mode="json")
    payload["constraints"]["excluded_site_ids"]=[chosen]
    altered,_,stats=build_features(model,Mission.model_validate(payload),source,config)
    assert not altered.loc[altered.site_id==chosen,"eligible_model_screen"].iloc[0]
    assert stats["threshold_ug_l"]==summary["threshold_ug_l"]  # exclusions don't redefine the reference

def test_incremental_coverage_counts_only_uncovered_cells(sample):
    rows,_,_=build_features(*sample)
    site=rows.loc[rows.model_valid,"site_id"].iloc[0]
    before=incremental_coverage(rows,[],2000).set_index("site_id")
    after=incremental_coverage(rows,[site],2000).set_index("site_id")
    assert before.loc[site,"incremental_coverage_cells"]>=1
    assert after.loc[site,"incremental_coverage_cells"]==0
    assert (after.incremental_coverage_cells<=before.incremental_coverage_cells).all()
    with pytest.raises(ValueError,match="not a valid"):incremental_coverage(rows,["UNKNOWN"],2000)

def test_alignment_coordinate_rounding_maps_to_native_cell(sample):
    model,mission,source,config=sample
    rules=json.loads((ROOT/"config/alignment.json").read_text())
    alignment,_=align_satellite(model,None,rules)
    alignment["model_latitude"]=alignment.model_latitude.round(5)
    alignment["model_longitude"]=alignment.model_longitude.round(5)
    rows,_,_=build_features(model,mission,source,config,alignment)
    assert len(rows)==4 and not rows.satellite_chlorophyll_ug_l.notna().any()
    alignment.loc[0,"satellite_mean_ug_l"]=42
    with pytest.raises(ValueError,match="unmatched satellite"):build_features(model,mission,source,config,alignment)

def test_unknown_mandatory_and_unsupported_travel_are_rejected(sample):
    model,mission,source,config=sample
    payload=mission.model_dump(mode="json")
    payload["constraints"]["required_site_ids"]=["UNKNOWN"]
    mission=Mission.model_validate(payload)
    rows,_,summary=build_features(model,mission,source,config)
    assert summary["unresolved_site_ids"]["required"]==["UNKNOWN"]
    assert baseline(rows,mission)["status"]=="unresolved_mandatory_site"
    payload["constraints"].update(required_site_ids=[],travel_limit_km=4,travel_basis="operator example")
    assert baseline(rows,Mission.model_validate(payload))["status"]=="unsupported_travel_constraint"

def test_baseline_preserves_mandatory_sites_and_checks_spacing(sample):
    model,mission,source,config=sample
    rows,_,_=build_features(model,mission,source,config)
    ids=rows.loc[rows.model_valid,"site_id"].tolist()
    payload=mission.model_dump(mode="json")
    payload["constraints"]["required_site_ids"]=[ids[0]]
    required=Mission.model_validate(payload)
    result=baseline(rows,required)
    assert ids[0] in result["selected_site_ids"]
    payload["constraints"]["required_site_ids"]=[ids[0],ids[1]]
    too_close=Mission.model_validate(payload)
    assert baseline(rows,too_close)["status"]=="mandatory_sites_too_close"
    policy=json.loads((ROOT/"config/evaluation.json").read_text())
    assert "minimum_spacing_violated" in score_selection(rows,too_close,policy,[ids[0],ids[1]])["errors"]

def test_matched_context_and_field_remain_distinct(sample):
    from coastaction.evidence.align import align_field
    model,mission,source,config=sample
    rules=json.loads((ROOT/"config/alignment.json").read_text())
    sat=xr.Dataset({"chlorophyll_ug_l":(("time","latitude","longitude"),np.array([[[4.,5.],[6.,7.]]]))},
                   coords={"time":[np.datetime64("2026-08-15")],"latitude":[60.01,60.03],"longitude":[24.81,24.84]})
    alignment,_=align_satellite(model,sat,rules)
    field=pd.DataFrame([{"variable":"CPHL","time":"2026-08-15T10:00:00Z","latitude":60.01,
                         "longitude":24.81,"depth":.5,"value":9.,"value_qc":1,
                         "chlorophyll_ug_l":9.,"exclusion_flags":0}])
    field_audit,_=align_field(model,field,mission,rules)
    rows,evidence,_=build_features(model,mission,source,config,alignment,field_audit)
    first=evidence[0]
    assert first["model_source"]["chlorophyll"]==1.
    assert first["satellite"]["chlorophyll_ug_l"]==4.
    assert first["satellite"]["status"]=="matched_context_only"
    assert first["field"]["matched_records"][0]["value_ug_l"]==9.
    assert first["field"]["independent_validation"]=="not_established"

def test_frozen_scenarios_and_scoring_are_deterministic(sample):
    model,mission,source,config=sample
    rows,_,_=build_features(model,mission,source,config)
    policy=json.loads((ROOT/"config/evaluation.json").read_text())
    split,cases=definitions(rows,mission,policy)
    _,cases_again=definitions(rows,mission,policy)
    assert cases==cases_again and len(split)==3
    results=run_preflight(rows,mission,policy,cases)
    assert results["case_checks"]["impossible_budget"]["rejected"]
    assert results["case_checks"]["required_excluded_conflict"]["rejected"]
    assert results["case_checks"]["poor_source_agreement"]["detected"]
    assert not results["case_checks"]["missing_signal"]["selected_masked_sites"]
    assert results["field_accuracy"]=="not_evaluated_no_independent_observations"
    chosen=baseline(rows,mission)
    assert chosen["status"]=="insufficient_eligible_sites"
    assert score_selection(rows,mission,policy,chosen["selected_site_ids"])["status"]=="partial_with_shortfall"
    assert "duplicate_sites" in score_selection(rows,mission,policy,[chosen["selected_site_ids"][0]]*2)["errors"]
    assert "unknown_or_ineligible_site" in score_selection(rows,mission,policy,["UNKNOWN"])["errors"]
    missing=scenario_view(rows,cases,"missing_signal")
    masked=set(next(c["masked_site_ids"] for c in cases if c["id"]=="missing_signal"))
    assert missing.loc[missing.site_id.isin(masked),"chlorophyll_ug_l"].isna().all()
    elevated=scenario_view(rows,cases,"elevated_signal")
    assert elevated.loc[elevated.eligible_model_screen,"elevated"].all()
    with pytest.raises(ValueError,match="Invalid-constraint"):scenario_view(rows,cases,"impossible_budget")

def test_complete_candidate_and_frozen_evaluation_replay(tmp_path):
    from test_ocean_data import grid
    from coastaction.data.import_model import import_model
    from coastaction.evidence.case import run_alignment,verify_alignment
    from coastaction.evidence.candidate_case import build_candidate_case,verify_candidate_case
    from coastaction.evaluation.freeze import freeze,verify_frozen
    from coastaction.exports.records import digest
    shutil.copytree(ROOT/"config",tmp_path/"config")
    shutil.copytree(ROOT/"src",tmp_path/"src")
    shutil.copy2(ROOT/"requirements.lock",tmp_path/"requirements.lock")
    mission=load_mission(tmp_path/"config/mission.json")
    inventory=json.loads((tmp_path/"config/sources.json").read_text())
    raw=tmp_path/"synthetic.nc"
    grid(inventory["sources"][0]).to_netcdf(raw,engine="h5netcdf")
    case=import_model(tmp_path,raw,mission,inventory)
    alignment=run_alignment(tmp_path,case,None,None)
    candidate=build_candidate_case(tmp_path,case,alignment)
    assert verify_candidate_case(tmp_path,case,candidate)["summary"]["model_valid_cells"]==4
    evaluation=freeze(tmp_path,case,candidate)
    assert verify_frozen(tmp_path,case,evaluation)["results"]["case_checks"]["impossible_budget"]["rejected"]
    with (evaluation/"cases.json").open("a") as f:f.write(" ")
    with pytest.raises(ValueError,match="altered|changed"):verify_frozen(tmp_path,case,evaluation)
    # Rewriting both a CSV and its checksum must still fail source recomputation.
    cell_path=alignment/"model_satellite_cells.csv"
    cells=pd.read_csv(cell_path)
    cells.loc[0,"model_chlorophyll_ug_l"]=123456
    cells.to_csv(cell_path,index=False)
    audit_path=alignment/"audit.json"
    audit=json.loads(audit_path.read_text())
    audit["artifact_sha256"]["model_satellite_cells.csv"]=digest(cell_path)
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(AssertionError):verify_alignment(alignment,case)
