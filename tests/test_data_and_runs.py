from pathlib import Path
import json
import numpy as np
import pytest
from coastaction.data.local import create_smoke_fixture, read_local_netcdf
from coastaction.quality.checks import inspect_chlorophyll
from coastaction.check_project import check_project
from coastaction.exports.records import digest
from coastaction.data.copernicus import prepare_subset_request
from coastaction.mission import load_mission
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def ds(tmp_path): return read_local_netcdf(create_smoke_fixture(tmp_path/"test.nc"))

def test_known_values_and_missingness(ds):
    r=inspect_chlorophyll(ds)
    assert (r["minimum"],r["maximum"],r["mean"],r["valid_values"],r["missing_values"])==(2,16,9,15,1)
    assert r["data_origin"]=="synthetic_software_test_fixture"
    assert not r["provider_quality_flags_checked"]

@pytest.mark.parametrize("mutation",["units","negative","all_missing","bad_latitude","duplicate_time","invalid_time"])
def test_bad_data_rejected(ds,mutation):
    if mutation=="units": ds.chl.attrs["units"]="unknown"
    elif mutation=="negative": ds.chl.values[0,0,0,1]=-1
    elif mutation=="all_missing": ds.chl.values[:]=np.nan
    elif mutation=="bad_latitude": ds=ds.assign_coords(latitude=[99,60,61,62])
    elif mutation=="duplicate_time":
        import xarray as xr
        ds=xr.concat([ds,ds],dim="time")
    elif mutation=="invalid_time": ds=ds.assign_coords(time=[np.datetime64("NaT","ns")])
    with pytest.raises(ValueError): inspect_chlorophyll(ds)

def test_fixture_never_overwritten(tmp_path):
    p=create_smoke_fixture(tmp_path/"test.nc")
    before=digest(p)
    with pytest.raises(FileExistsError): create_smoke_fixture(p)
    assert digest(p)==before

def test_run_manifest_and_repeat_isolation(tmp_path):
    a=check_project(ROOT,output=tmp_path)
    b=check_project(ROOT,output=tmp_path)
    assert a!=b
    manifest=json.loads((a/"manifest.json").read_text())
    assert manifest["status"]=="passed" and manifest["network_requests"]==0
    assert manifest["input_sha256"]==digest(a/"synthetic_read_check.nc")
    assert "copernicusmarine" in manifest["environment"]["packages"]

def test_failed_config_gets_failure_record(tmp_path):
    cfg=tmp_path/"bad.json";cfg.write_text('{}')
    with pytest.raises(Exception): check_project(ROOT,config=cfg,output=tmp_path/"runs")
    records=list((tmp_path/"runs").glob('*/failure.json'))
    assert len(records)==1
    assert json.loads(records[0].read_text())["status"]=="failed"

def test_request_requires_resolved_dataset_and_depth():
    m=load_mission(ROOT/"config/mission.json")
    with pytest.raises(ValueError): prepare_subset_request(m,"","chl","2026")
    with pytest.raises(ValueError,match="depth"): prepare_subset_request(m,"example","chl","2026")

def test_unresolved_ensemble_axis_is_not_silently_averaged(ds):
    ds=ds.expand_dims(member=[1,2])
    with pytest.raises(ValueError,match="extra dimensions"): inspect_chlorophyll(ds)

def test_coordinate_attached_to_wrong_axis_is_rejected(ds):
    ds=ds.assign_coords(latitude=("longitude",[60.,61.,62.,63.]))
    with pytest.raises(ValueError,match="latitude"): inspect_chlorophyll(ds)

def test_array_budget_includes_coordinates(tmp_path):
    import xarray as xr
    path=tmp_path/"large_coordinates.nc"
    xr.Dataset(coords={"x":np.arange(101)}).to_netcdf(path,engine="scipy")
    with pytest.raises(ValueError,match="too large"): read_local_netcdf(path,max_values=100)

def test_mismatched_read_gets_failure_record(tmp_path,monkeypatch):
    from importlib import import_module
    module=import_module("coastaction.check_project")
    original=module.inspect_chlorophyll
    def corrupted(ds):
        result=original(ds);result["mean"]=123.;return result
    monkeypatch.setattr(module,"inspect_chlorophyll",corrupted)
    with pytest.raises(RuntimeError,match="known fixture"): check_project(ROOT,output=tmp_path)
    failure=json.loads(next(tmp_path.glob("*/failure.json")).read_text())
    assert failure["stage"]=="data_read_and_quality_check"
    assert failure["environment"]["source_sha256"]

def test_request_keeps_day_boundary_and_exact_depth():
    from datetime import datetime
    m=load_mission(ROOT/"config/mission.json")
    m.depth.source_depth_m=0.5
    request=prepare_subset_request(m,"resolved-dataset","chl","202610")
    assert datetime.fromisoformat(request["end_datetime"]) < m.window.end_exclusive
    assert datetime.fromisoformat(request["end_datetime"]).date()==m.window.start.date()
    assert request["minimum_depth"]==request["maximum_depth"]==0.5

def test_extracted_source_is_fingerprinted_without_git(tmp_path):
    import shutil
    from coastaction.exports.records import environment
    for folder in ("src","config"):
        shutil.copytree(ROOT/folder,tmp_path/folder,ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT/"requirements.lock",tmp_path/"requirements.lock")
    first=environment(tmp_path)
    assert first["source_commit"] is None and first["source_sha256"]
    p=tmp_path/"src/coastaction/mission.py";p.write_text(p.read_text()+"\n# test edit\n")
    assert environment(tmp_path)["source_sha256"] != first["source_sha256"]
