from datetime import datetime,timezone,timedelta
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from coastaction.evidence.align import align_field,align_satellite
from coastaction.mission import load_mission

ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture
def rules():return json.loads((ROOT/'config/alignment.json').read_text())
@pytest.fixture
def mission():return load_mission(ROOT/'config/mission.json')

def model():
    return xr.Dataset({'chlorophyll_ug_l':(('time','depth','latitude','longitude'),np.array([[[[1.,2.],[3.,4.]]]]))},
                      coords={'time':[np.datetime64('2026-08-15')],'depth':[.5016462206840515],
                              'latitude':[60.01,60.03],'longitude':[24.81,24.84]})

def satellite(day='2026-08-15'):
    v=np.array([[1.,1.,3.,3.],[1.,np.nan,3.,3.],[5.,5.,7.,7.],[5.,5.,7.,7.]])
    return xr.Dataset({'chlorophyll_ug_l':(('time','latitude','longitude'),v[None,:,:])},
                      coords={'time':[np.datetime64(day)],'latitude':[60.005,60.015,60.025,60.035],
                              'longitude':[24.8025,24.8175,24.8325,24.8475]})

def test_satellite_aggregates_valid_pixels_to_model_support(rules):
    cells,summary=align_satellite(model(),satellite(),rules)
    assert summary['comparable_cells']==4 and cells.iloc[0].satellite_pixels_total==4
    assert cells.iloc[0].satellite_pixels_valid==3 and cells.iloc[0].satellite_valid_fraction==pytest.approx(.75)
    assert list(cells.satellite_mean_ug_l)==pytest.approx([1,3,5,7])
    assert all(cells.comparison_status=='matched_context_only')

def test_satellite_different_day_is_never_compared(rules):
    cells,s=align_satellite(model(),satellite('2026-08-16'),rules)
    assert s['satellite_status']=='different_utc_day' and s['comparable_cells']==0
    assert cells.satellite_mean_ug_l.isna().all() and all(cells.comparison_status=='different_utc_day')

def test_satellite_missing_or_low_coverage_stays_missing(rules):
    rules['minimum_satellite_valid_fraction']=.5
    sat=satellite();sat['chlorophyll_ug_l'].values[0,0,:2]=np.nan
    cells,s=align_satellite(model(),sat,rules)
    assert cells.iloc[0].comparison_status=='insufficient_satellite_coverage'
    assert np.isnan(cells.iloc[0].satellite_mean_ug_l) and s['comparable_cells']==3

def test_field_matching_is_provisional_and_audits_every_rejection(rules,mission):
    rows=pd.DataFrame([
        {'variable':'CPHL','time':'2026-08-15T12:00:00Z','latitude':60.01,'longitude':24.81,'depth':.5,'value':2,'value_qc':1,'chlorophyll_ug_l':2.,'exclusion_flags':0},
        {'variable':'FLU2','time':'2026-08-15T12:00:00Z','latitude':60.01,'longitude':24.81,'depth':.5,'value':2,'value_qc':1,'chlorophyll_ug_l':2.,'exclusion_flags':0},
        {'variable':'CPHL','time':'2026-08-16T00:00:00Z','latitude':60.01,'longitude':24.81,'depth':.5,'value':2,'value_qc':4,'chlorophyll_ug_l':2.,'exclusion_flags':0}])
    out,s=align_field(model(),rows,mission,rules)
    assert s['matched_provisional']==1 and not s['independent_evaluation_ready']
    assert out.iloc[0].matched_model_chlorophyll_ug_l==1 and out.iloc[0].distance_to_model_m==pytest.approx(0,abs=.01)
    assert 'wrong_variable' in out.iloc[1].not_compared_reasons
    assert 'different_or_invalid_utc_day' in out.iloc[2].not_compared_reasons and 'value_qc_not_accepted' in out.iloc[2].not_compared_reasons

def test_raw_gui_field_is_never_silently_treated_as_screened(rules,mission):
    raw=pd.DataFrame([{'parameter':'CPHL','time':'2026-08-15T10:00:00Z','latitude':60.01,'longitude':24.81,'depth':.5,'value':2,'valueQc':1}])
    out,s=align_field(model(),raw,mission,rules)
    assert s['matched_provisional']==0 and 'source_qc_and_units_not_verified' in out.iloc[0].not_compared_reasons

def test_naive_field_time_is_not_assumed_utc(rules,mission):
    raw=pd.DataFrame([{'variable':'CPHL','time':'2026-08-15T10:00:00','latitude':60.01,'longitude':24.81,'depth':.5,'value':2,'value_qc':1,'chlorophyll_ug_l':2,'exclusion_flags':0}])
    out,s=align_field(model(),raw,mission,rules)
    assert s['matched_provisional']==0 and 'time_zone_not_explicit' in out.iloc[0].not_compared_reasons

def test_reject_model_mission_mismatch(rules,mission):
    data=mission.model_dump(mode='json');data['window'].update(start='2026-08-14T00:00:00Z',end_exclusive='2026-08-15T00:00:00Z')
    from coastaction.mission import Mission
    mission=Mission.model_validate(data)
    raw=pd.DataFrame([{'parameter':'CPHL','time':'2026-08-15T10:00:00Z','latitude':60.01,'longitude':24.81,'depth':.5,'value':2,'valueQc':1}])
    with pytest.raises(ValueError,match='Model date'):align_field(model(),raw,mission,rules)

def test_real_case_workflow_preserves_and_checks_audit(tmp_path,rules,mission):
    import shutil
    from test_ocean_data import grid
    from coastaction.data.import_model import import_model
    from coastaction.evidence.case import run_alignment,verify_alignment
    shutil.copy2(ROOT/'requirements.lock',tmp_path/'requirements.lock')
    (tmp_path/'config').mkdir();(tmp_path/'config/alignment.json').write_text(json.dumps(rules))
    inventory=json.loads((ROOT/'config/sources.json').read_text())
    model_path=tmp_path/'model.nc';grid(inventory['sources'][0]).to_netcdf(model_path,engine='h5netcdf')
    sat_path=tmp_path/'sat.nc';grid(inventory['sources'][1]).to_netcdf(sat_path,engine='h5netcdf')
    field_path=tmp_path/'field.csv';pd.DataFrame([{'parameter':'FLU2','time':'2026-08-15T12:00:00Z','latitude':60.01,'longitude':24.81,'depth':.5,'value':2,'valueQc':1}]).to_csv(field_path,index=False)
    case=import_model(tmp_path,model_path,mission,inventory);run=run_alignment(tmp_path,case,sat_path,field_path)
    audit=verify_alignment(run,case)
    assert audit['satellite_comparison']['comparable_cells']>0
    assert audit['field_comparison']['matched_provisional']==0 and audit['field_comparison']['fluorescence_records']==1
    assert (run/'field_original.csv').read_bytes()==field_path.read_bytes()
    audit_path=run/'audit.json';changed=json.loads(audit_path.read_text());changed['field_comparison']['matched_provisional']=1
    audit_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='summary'):verify_alignment(run,case)
    audit_path.write_text(json.dumps(audit))
    with (run/'model_satellite_cells.csv').open('a') as f:f.write('tamper')
    with pytest.raises(ValueError,match='altered'):verify_alignment(run,case)
