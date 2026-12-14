"""Known-value fixtures test software only; no fixture is ocean evidence."""
from pathlib import Path
from datetime import datetime, timezone
from types import SimpleNamespace
import json, shutil
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from copernicusmarine.core_functions.models import StatusCode
from coastaction.mission import load_mission
from coastaction.data.catalogue import build_inventory, selected_model_depth, STANDARD_NAME
from coastaction.data.acquire import build_request, acquire_case, _download, DownloadNotCompleted
from coastaction.data.cache import verify_case
from coastaction.data.import_model import import_model
from coastaction.exports.records import digest
from coastaction.quality.standardise import unit_factor, standardise_grid, standardise_field_csv
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(autouse=True)
def project_lock(tmp_path):shutil.copy2(ROOT/"requirements.lock",tmp_path/"requirements.lock")

@pytest.fixture
def mission():return load_mission(ROOT/"config/mission.json")
@pytest.fixture
def inventory():return json.loads((ROOT/"config/sources.json").read_text())

def grid(source, values=None):
    model=source["role"]=="primary_model"
    dims=["time"]+(["depth"] if model else [])+["latitude","longitude"]
    coords={"time":[np.datetime64("2026-08-15")],"latitude":[60.01,60.03],"longitude":[24.81,24.84]}
    if model:coords["depth"]=[min(source["depth"]["values"])]
    shape=[1]* (2 if model else 1)+[2,2]
    data=np.array(values if values is not None else [1.,2.,3.,4.]).reshape(shape)
    ds=xr.Dataset({source["variable"]:(dims,data,{"units":"mg m-3","standard_name":STANDARD_NAME})},coords=coords,
                  attrs={"data_origin":"synthetic_software_test_fixture"})
    ds.latitude.attrs["units"]="degrees_north";ds.longitude.attrs["units"]="degrees_east"
    if model:ds.depth.attrs.update(units="m",positive="down")
    return ds

def save_grid(tmp,ds):
    path=tmp/"input.nc";ds.to_netcdf(path,engine="h5netcdf");return path

def field_rows():
    return pd.DataFrame([dict(variable="CPHL",platform_id="TEST_A",time="2026-08-15T12:00:00Z",latitude=60.01,longitude=24.81,
                              depth=.5,value=9.,value_qc=1,is_depth_from_producer=True)])

def test_released_catalogue_versions_and_field_identity(inventory):
    resolved=build_inventory(ROOT/"source_records/catalogue",datetime(2026,10,29,tzinfo=timezone.utc))
    assert [s["version"] for s in resolved["sources"]]==["202411","202107","202311"]
    assert any(v["version"]=="202611" and v["reason"]=="not_released" for v in resolved["sources"][0]["rejected_versions"])
    assert resolved["sources"][2]["variable"]=="CPHL"
    assert all(s["usable_local_values"] is None for s in resolved["sources"])

def test_exact_requests_do_not_assign_satellite_depth(mission,inventory):
    requests=[build_request(mission,s) for s in inventory["sources"]]
    assert requests[0]["minimum_depth"]==pytest.approx(.5016462206840515)
    assert requests[0]["minimum_depth"]==requests[0]["maximum_depth"]
    assert "minimum_depth" not in requests[1]
    assert requests[2]["file_format"]=="csv" and requests[2]["dataset_part"]=="history"
    assert requests[2]["variables"]==["CPHL"] and requests[2]["maximum_depth"]==1
    assert all(r["end_datetime"].startswith("2026-08-15T23:59:59.999999") for r in requests)

def test_reject_mission_outside_catalogue(mission,inventory):
    mission.region.west=-100;mission.region.east=-99
    with pytest.raises(ValueError,match="outside"):build_request(mission,inventory["sources"][0])

@pytest.mark.parametrize("unit,factor",[("mg m-3",1),("mg/m³",1),("µg/L",1),("mg/L",1000)])
def test_known_unit_conversion(unit,factor):assert unit_factor(unit)*9==9*factor

def test_no_guessed_units():
    with pytest.raises(ValueError):unit_factor("RFU")

def test_fill_masks_sorting_and_raw_preservation(tmp_path,mission,inventory):
    s=inventory["sources"][0];ds=grid(s,[-999.,-1.,np.nan,9.]).isel(latitude=[1,0])
    path=save_grid(tmp_path,ds);before=digest(path)
    out,report=standardise_grid(path,s,mission)
    assert report["valid_values"]==1 and report["excluded_values"]==3
    assert out.chlorophyll_ug_l.max().item()==9
    assert report["coordinate_order"]["latitude"]=="sorted_to_ascending"
    assert report["exclusion_counts_nonexclusive"]["missing_or_land"]==2
    assert digest(path)==before and report["raw_unchanged"]
    assert report["sample_checks"][0]["matches"]

@pytest.mark.parametrize("fault",["variable","units","crs","duplicates","depth","time","ancillary","latitude_units"])
def test_bad_grids_rejected(tmp_path,mission,inventory,fault):
    s=inventory["sources"][0];ds=grid(s)
    if fault=="variable":ds.chl.attrs["standard_name"]="sea_water_temperature"
    elif fault=="units":ds.chl.attrs["units"]="RFU"
    elif fault=="crs":ds["crs"]=xr.DataArray(0,attrs={"grid_mapping_name":"transverse_mercator"})
    elif fault=="duplicates":ds=ds.assign_coords(latitude=[60.01,60.01]);ds.latitude.attrs["units"]="degrees_north"
    elif fault=="depth":ds=ds.assign_coords(depth=[.7]);ds.depth.attrs.update(units="m",positive="down")
    elif fault=="time":ds=ds.assign_coords(time=[np.datetime64("2026-08-16")])
    elif fault=="ancillary":ds.chl.attrs["ancillary_variables"]="unresolved_qc"
    elif fault=="latitude_units":ds.latitude.attrs["units"]="m"
    with pytest.raises(ValueError):standardise_grid(save_grid(tmp_path,ds),s,mission)

def test_packed_range_and_fill_checked_in_decoded_units(tmp_path,mission,inventory):
    s=inventory["sources"][0];ds=grid(s,[.5,1,3,np.nan])
    ds.chl.attrs["valid_range"]=np.array([0,20],dtype="int16")
    ds.chl.encoding.update(dtype="int16",scale_factor=.1,_FillValue=-9999)
    out,report=standardise_grid(save_grid(tmp_path,ds),s,mission)
    assert report["valid_values"]==2
    np.testing.assert_allclose(out.chlorophyll_ug_l.values.ravel(),[.5,1,np.nan,np.nan],equal_nan=True)

def test_satellite_optical_depth_and_all_missing(tmp_path,mission,inventory):
    s=inventory["sources"][1]
    out,report=standardise_grid(save_grid(tmp_path,grid(s,[np.nan]*4)),s,mission)
    assert "depth" not in out.coords and report["source_depth_m"] is None
    assert report["status"]=="rejected_no_usable_values"

def test_field_flags_duplicates_and_originals(tmp_path,mission,inventory):
    df=field_rows();df=pd.concat([df]*8,ignore_index=True)
    df.loc[2,"value_qc"]=4;df.loc[2,"platform_id"]="BAD_FLAG"
    df.loc[3,"depth"]=2;df.loc[3,"platform_id"]="DEEP"
    df.loc[4,"variable"]="FLU2";df.loc[4,"platform_id"]="FLUOR"
    df.loc[5,"value"]=-1;df.loc[5,"platform_id"]="NEGATIVE"
    df.loc[6,"time"]="2026-08-16T00:00:00Z";df.loc[6,"platform_id"]="LATE"
    df.loc[7,"is_depth_from_producer"]=False;df.loc[7,"platform_id"]="DERIVED_DEPTH"
    path=tmp_path/"field.csv";df.to_csv(path,index=False);before=digest(path)
    out,report=standardise_field_csv(path,inventory["sources"][2],mission)
    assert report["accepted_records"]==1 and out.loc[0,"chlorophyll_ug_l"]==9
    assert out.loc[1,"exclusion_flags"]&512
    assert out.loc[2,"exclusion_flags"]&4 and out.loc[4,"exclusion_flags"]&256
    assert out.loc[6,"exclusion_flags"]&32
    assert set(df.columns)<=set(out.columns) and digest(path)==before
    assert not report["evaluation_ready"] and not report["time_position_depth_qc_available"]

def test_conflicts_with_equivalent_timestamps_rejected(tmp_path,mission,inventory):
    df=pd.concat([field_rows()]*2,ignore_index=True)
    df.loc[1,"time"]="2026-08-15T14:00:00+02:00";df.loc[1,"value"]=12
    path=tmp_path/"field.csv";df.to_csv(path,index=False)
    out,report=standardise_field_csv(path,inventory["sources"][2],mission)
    assert report["accepted_records"]==0 and all(out.exclusion_flags&512)

def fake_subset(inventory,calls):
    """Injected test transport. Writes synthetic files only under pytest tmp_path."""
    def subset(**request):
        calls.append(request)
        s=next(s for s in inventory["sources"] if s["dataset_id"]==request["dataset_id"])
        path=Path(request["output_directory"])/request["output_filename"]
        if request["file_format"]=="csv":field_rows().to_csv(path,index=False)
        else:grid(s).to_netcdf(path,engine="h5netcdf")
        return SimpleNamespace(status=StatusCode.SUCCESS,file_path=path)
    return subset

def test_pipeline_cached_replay_and_tamper_rejection(tmp_path,mission,inventory):
    calls=[];run=acquire_case(tmp_path,mission,inventory,subset=fake_subset(inventory,calls))
    assert len(calls)==4 and calls[0]["maximum_longitude"]<calls[1]["maximum_longitude"]
    result=verify_case(tmp_path,run)
    assert result["model_case_usable"] and len(result["verified_sources"])==3
    assert result["manifest"]["field_matching"]["matched_records"]==1
    assert not result["evaluation_ready"] and not result["manifest"]["field_matching"]["coverage_screen"]["passed"]
    assert (run/"primary_model_map.html").exists()
    record=result["manifest"]["sources"]["primary_model"]
    with (tmp_path/record["raw_path"]).open("ab") as f:f.write(b"tampering")
    with pytest.raises(ValueError,match="Checksum"):verify_case(tmp_path,run)

def test_aborted_auth_is_unknown_not_zero_and_stops(tmp_path,mission,inventory):
    calls=[]
    def aborted(**request):calls.append(request);return None
    run=acquire_case(tmp_path,mission,inventory,subset=aborted)
    report=json.loads((run/"sources_manifest.json").read_text())
    assert len(calls)==1 and report["field_matching"]["matched_records"] is None
    assert not report["model_case_usable"] and report["sources"]["primary_model"]["local_coverage"]=="unknown"
    assert list((tmp_path/"data/raw").glob("*/model_probe/request.json"))

def test_explicit_no_data_response_is_recorded(tmp_path):
    result=_download({},tmp_path/"download","empty.nc",lambda **kw:SimpleNamespace(status=StatusCode.NO_DATA_TO_DOWNLOAD))
    assert result["status"]=="no_data_returned" and (tmp_path/"download/download.json").exists()

def test_source_specification_tampering_rejected(tmp_path,mission,inventory):
    run=acquire_case(tmp_path,mission,inventory,subset=fake_subset(inventory,[]))
    (run/"inventory.json").write_text("{}")
    with pytest.raises(ValueError,match="specification"):verify_case(tmp_path,run)

def test_user_model_import_rechecks_source_values_and_tampering(tmp_path,mission,inventory):
    ds=grid(inventory['sources'][0]);path=tmp_path/'provided.nc';ds.to_netcdf(path,engine='h5netcdf')
    before=digest(path)
    run=import_model(tmp_path,path,mission,inventory)
    checked=verify_case(tmp_path,run)
    assert checked['model_case_usable'] and checked['verified_sources']==['primary_model']
    assert not checked['evaluation_ready'] and digest(path)==before
    record=checked['manifest']['sources']['primary_model']
    with (tmp_path/record['raw_path']).open('ab') as f:f.write(b'tamper')
    with pytest.raises(ValueError,match='Checksum'):verify_case(tmp_path,run)
