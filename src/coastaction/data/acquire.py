"""Acquire small real subsets, preserve request provenance, and prepare cached cases."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xarray as xr
import plotly.graph_objects as go
from coastaction.data.catalogue import check_catalogue_coverage, selected_model_depth
from coastaction.exports.records import create_run_dir, write_json, digest, canonical_hash, environment
from coastaction.quality.standardise import standardise_grid, standardise_field_csv

class DownloadNotCompleted(RuntimeError):
    pass

def build_request(mission, source: dict) -> dict:
    coverage=check_catalogue_coverage(source,mission)
    if not coverage["inside_catalogue_bbox"] or not coverage["day_within_catalogue_time_extent"]:
        raise ValueError("Mission lies outside the selected dataset catalogue extent.")
    r=mission.region
    request={"dataset_id":source["dataset_id"],"dataset_version":source["version"],"dataset_part":source["part"],
             "variables":[source["variable"]],"minimum_longitude":r.west,"maximum_longitude":r.east,
             "minimum_latitude":r.south,"maximum_latitude":r.north,
             "start_datetime":mission.window.start.isoformat(),
             "end_datetime":(mission.window.end_exclusive-timedelta(microseconds=1)).isoformat(),
             "coordinates_selection_method":"strict-inside","service":"geoseries","disable_progress_bar":True,
             "overwrite":False,"skip_existing":False,"vertical_axis":"depth",
             "file_format":"csv" if source["role"]=="field_observations" else "netcdf"}
    if source["role"]=="primary_model":
        depth=selected_model_depth(mission,source)
        request.update(minimum_depth=depth,maximum_depth=depth)
    elif source["role"]=="field_observations":
        request.update(minimum_depth=mission.depth.minimum_m,maximum_depth=mission.depth.maximum_m)
    return request

def _utc_now():return datetime.now(timezone.utc).isoformat()

def _download(request: dict, directory: Path, filename: str, subset) -> dict:
    directory.mkdir(parents=True,exist_ok=False)
    saved=dict(request,output_filename=filename,output_directory=".")
    write_json(directory/"request.json",saved)
    started=_utc_now()
    result=subset(**request,output_directory=str(directory),output_filename=filename)
    if result is None:
        raise DownloadNotCompleted("Toolbox returned no result. Complete Copernicus login and retry; no data is assumed.")
    status=str(getattr(result.status,"value",result.status))
    if status=="003":
        record={"status":"no_data_returned","request":saved,"retrieved_at_utc":_utc_now(),"request_started_at_utc":started,
                "toolbox_status":status,"raw_file":None,"sha256":None}
        write_json(directory/"download.json",record)
        return record
    if status!="000":raise DownloadNotCompleted(f"Toolbox status {status}; no successful file was verified.")
    path=Path(result.file_path).resolve()
    if not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise DownloadNotCompleted("Toolbox did not produce the expected local subset file.")
    if path.stat().st_size>50*1024*1024:raise ValueError("Downloaded subset exceeds the 50 MB inspection limit.")
    record={"status":"downloaded","request":saved,"retrieved_at_utc":_utc_now(),"request_started_at_utc":started,
            "toolbox_status":status,"raw_file":path.name,"sha256":digest(path),"size_bytes":path.stat().st_size,
            "retrieval_mode":"live_retrieval","demonstration_mode":"historical_replay",
            "forecast_issue_time":None,"forecast_issue_time_note":"Not supplied as an explicit issue time; never inferred from retrieval time."}
    try:
        if path.suffix==".nc":
            with xr.open_dataset(path) as ds:
                if "time" in ds:record["valid_times_utc"]=[str(v)+"Z" for v in ds.time.values]
                name="forecast_reference_time"
                if name in ds and ds[name].size==1 and np.issubdtype(ds[name].dtype,np.datetime64):
                    record["forecast_issue_time"]=str(ds[name].values.reshape(-1)[0])+"Z"
                    record["forecast_issue_time_note"]=f"Explicit source variable {name}."
                for name in ("forecast_reference_time","forecast_issue_time"):
                    if record["forecast_issue_time"] is None and name in ds.attrs:
                        record["forecast_issue_time_source_attribute"]={name:str(ds.attrs[name])}
                        record["forecast_issue_time_note"]="Original issue-time attribute retained; its time zone and interpretation require review."
        elif path.suffix==".csv":
            dates=pd.to_datetime(pd.read_csv(path,usecols=["time"])["time"],utc=True,errors="coerce",format="mixed").dropna()
            record["valid_time_range_utc"]=[dates.min().isoformat(),dates.max().isoformat()] if len(dates) else None
    except Exception as exc:
        # Preserve identity even for an unreadable download. QC will reject it.
        record["time_metadata_read"]="failed"
        record["time_metadata_error_type"]=type(exc).__name__
    write_json(directory/"download.json",record)
    return record

def _map(dataset: xr.Dataset, path: Path, title: str):
    field=dataset.chlorophyll_ug_l.isel(time=0)
    if "depth" in field.dims:field=field.isel(depth=0)
    fig=go.Figure(go.Heatmap(z=field.values,x=field.longitude.values,y=field.latitude.values,
                            colorscale="Viridis",colorbar={"title":"µg/L"},hoverongaps=False))
    fig.update_layout(title=title,xaxis_title="Longitude (°E)",yaxis_title="Latitude (°N)",
                      template="plotly_white",height=550)
    fig.write_html(path,include_plotlyjs=True,full_html=True)

def matched_coverage(model: xr.Dataset, field: pd.DataFrame) -> dict:
    """Count supported matches; a coverage screen is not validation of a planner."""
    grid=model.chlorophyll_ug_l.isel(time=0,depth=0)
    good=field.loc[field.exclusion_flags==0]
    cells=set();platforms=set();matched=0
    for row in good.itertuples():
        y=int(np.argmin(abs(grid.latitude.values-float(row.latitude))))
        x=int(np.argmin(abs(grid.longitude.values-float(row.longitude))))
        lat,lon=np.radians([float(row.latitude),float(row.longitude)])
        lat2,lon2=np.radians([float(grid.latitude.values[y]),float(grid.longitude.values[x])])
        a=np.sin((lat2-lat)/2)**2+np.cos(lat)*np.cos(lat2)*np.sin((lon2-lon)/2)**2
        distance=6371000*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
        if distance<=2000 and abs(float(row.depth)-float(model.depth.values[0]))<=0.5 and np.isfinite(grid.values[y,x]):
            matched+=1;cells.add((y,x));platforms.add(str(row.platform_id))
    return {"matched_records":matched,"distinct_model_cells":len(cells),"distinct_platforms":len(platforms),
            "matching_rules":{"same_UTC_day":True,"maximum_distance_m":2000,"maximum_depth_difference_m":0.5},
            "coverage_screen":{"minimum_distinct_cells":10,"minimum_platforms":3,"passed":len(cells)>=10 and len(platforms)>=3},
            "screen_basis":"Proposed pilot coverage rule for four sampling visits plus held-out cells; not a power calculation or proof of independent measurements.",
            "evaluation_ready":False,"reason":"Review native coordinate QC and measurement independence before evaluation. No performance result is claimed."}

def acquire_case(root: Path, mission, inventory: dict, subset=None) -> Path:
    if subset is None:
        import copernicusmarine
        subset=copernicusmarine.subset
    if mission.window.end_exclusive>datetime.now(timezone.utc):
        raise ValueError("This build supports completed UTC days as historical replay cases.")
    run=create_run_dir(root/"runs/data_cases")
    raw=root/"data/raw"/run.name;processed=root/"data/processed"/run.name
    raw.mkdir(parents=True,exist_ok=False);processed.mkdir(parents=True,exist_ok=False)
    write_json(run/"mission.json",mission.model_dump(mode="json"))
    write_json(run/"inventory.json",inventory)
    report={"case_id":run.name,"created_at_utc":_utc_now(),"mission_sha256":canonical_hash(mission.model_dump(mode="json")),
            "inventory_sha256":canonical_hash(inventory),
            "mode":"historical_replay","sources":{},"evaluation_ready":False,"environment":environment(root)}
    normalised={}
    for source in inventory["sources"]:
        role=source["role"]
        stage="request_validation"
        try:
            request=build_request(mission,source)
            if role=="primary_model":
                probe=dict(request)
                probe.update(maximum_longitude=min(request["minimum_longitude"]+0.1,request["maximum_longitude"]),
                             maximum_latitude=min(request["minimum_latitude"]+0.05,request["maximum_latitude"]))
                stage="probe_download"
                first=_download(probe,raw/"model_probe","model_probe.nc",subset)
                if first["status"]!="downloaded":raise DownloadNotCompleted("The small model probe returned no data.")
                stage="quality_check"
                _,probe_qc=standardise_grid(raw/"model_probe"/first["raw_file"],source,mission)
                write_json(run/"model_probe_qc.json",probe_qc)
                if probe_qc["status"]!="usable":raise DownloadNotCompleted("The small model probe has no usable values; review the area before expanding.")
            extension="csv" if role=="field_observations" else "nc"
            stage="regional_download"
            record=_download(request,raw/role,f"{role}.{extension}",subset)
            record.update(product_id=source["product_id"],dataset_id=source["dataset_id"],version=source["version"],part=source["part"],variable=source["variable"])
            report["sources"][role]=record
            if record["status"]=="no_data_returned":continue
            path=raw/role/record["raw_file"]
            record["raw_path"]=str(path.relative_to(root)).replace("\\","/")
            stage="quality_check"
            if role=="field_observations":
                normalised_source,qc=standardise_field_csv(path,source,mission)
                output=processed/f"{role}.csv";normalised_source.to_csv(output,index=False)
            else:
                normalised_source,qc=standardise_grid(path,source,mission)
                output=processed/f"{role}.nc";normalised_source.to_netcdf(output,engine="h5netcdf")
                if qc["status"]=="usable":_map(normalised_source,run/f"{role}_map.html",f"{role.replace('_',' ').title()} · {mission.window.start:%Y-%m-%d} UTC")
            write_json(run/f"{role}_qc.json",qc)
            record.update(qc=qc,processed_path=str(output.relative_to(root)).replace("\\","/"),processed_sha256=digest(output))
            normalised[role]=normalised_source
        except (Exception,SystemExit,KeyboardInterrupt) as exc:
            report["sources"].setdefault(role,{})
            report["sources"][role].update(status="blocked_or_failed",error_type=type(exc).__name__,
                                          failed_stage=stage,
                                          local_coverage="unknown",message="The source was not verified. Inspect login, request and source QC; do not interpret this as zero observations.")
            if isinstance(exc,DownloadNotCompleted) or (isinstance(exc,ValueError) and stage in {"quality_check","request_validation"}):
                report["sources"][role]["reason"]=str(exc)
            write_json(run/f"{role}_failure.json",report["sources"][role])
            if isinstance(exc,(KeyboardInterrupt,SystemExit)) or (role=="primary_model" and isinstance(exc,DownloadNotCompleted)):
                # Do not repeat credential prompts after an aborted first request.
                for other in inventory["sources"]:
                    if other["role"] not in report["sources"]:report["sources"][other["role"]]={"status":"not_attempted_after_access_failure_or_abort","local_coverage":"unknown"}
                break
    if "primary_model" in normalised and "field_observations" in normalised:
        report["field_matching"]=matched_coverage(normalised["primary_model"],normalised["field_observations"])
    else:
        report["field_matching"]={"evaluation_ready":False,"matched_records":None,"reason":"Required source files have not both been verified."}
    primary=report["sources"].get("primary_model",{}).get("qc",{})
    report["model_case_usable"]=primary.get("status")=="usable" and primary.get("valid_values",0)>=mission.constraints.sample_capacity
    report["case_decision"]="usable_model_demonstration_evaluation_unvalidated" if report["model_case_usable"] else "not_committed_local_coverage_unverified_or_insufficient"
    report["replay_mode"]="cached_snapshot" if report["model_case_usable"] else None
    write_json(run/"sources_manifest.json",report)
    return run
