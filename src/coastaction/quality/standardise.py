"""Source-specific QC. Raw files remain unchanged; exclusions stay inspectable."""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from coastaction.data.catalogue import STANDARD_NAME, selected_model_depth
from coastaction.data.local import read_local_netcdf
from coastaction.exports.records import digest

CALENDARS = {"standard", "gregorian", "proleptic_gregorian"}
FACTORS = {"mgm-3":1., "mg/m3":1., "mg/m^3":1., "mgm^-3":1.,
           "ug/l":1., "ugl-1":1., "mg/l":1000.}

def unit_factor(unit: str) -> float:
    key=str(unit).replace("µ","u").replace("μ","u").replace("³","3").replace("−","-").replace(" ","").lower()
    if key not in FACTORS: raise ValueError(f"Unsupported chlorophyll units: {unit!r}; no conversion guessed.")
    return FACTORS[key]

def _time_bounds(mission):
    return [np.datetime64(t.replace(tzinfo=None),"ns") for t in (mission.window.start,mission.window.end_exclusive)]

def _identity(field, source):
    if source["standard_name"] != STANDARD_NAME or field.attrs.get("standard_name") != STANDARD_NAME:
        raise ValueError("Variable identity is not documented as chlorophyll-a.")
    return unit_factor(field.attrs.get("units"))

def standardise_grid(path: Path, source: dict, mission) -> tuple[xr.Dataset, dict]:
    before=digest(path)
    ds=read_local_netcdf(path)
    variable=source["variable"]
    if variable not in ds: raise ValueError(f"Required variable {variable} is absent.")
    factor=_identity(ds[variable],source)
    if ds[variable].dtype.kind not in "iuf": raise ValueError("Chlorophyll must be a real numeric array.")
    aliases={old:new for old,new in (("lat","latitude"),("lon","longitude"),("TIME","time"),("DEPH","depth")) if old in ds.dims}
    if any(new in ds.variables for new in aliases.values()): raise ValueError("Ambiguous coordinate aliases.")
    ds=ds.rename(aliases)
    calendar=str(ds.get("time",xr.DataArray()).encoding.get("calendar","standard")).lower()
    if calendar not in CALENDARS: raise ValueError(f"Unsupported calendar {calendar}; do not silently convert it.")
    if "elevation" in ds.dims:
        if "depth" in ds.dims: raise ValueError("Both depth and elevation axes are present.")
        if ds.elevation.attrs.get("units") != "m": raise ValueError("Elevation must be in metres.")
        ds=ds.rename({"elevation":"depth"})
        ds=ds.assign_coords(depth=-ds.depth)
        ds.depth.attrs.update(units="m",positive="down")
    model=source["role"]=="primary_model"
    expected={"time","latitude","longitude"}|({"depth"} if model else set())
    if set(ds[variable].dims)!=expected:
        raise ValueError("Unexpected dimensions. Resolve extra axes or curvilinear coordinates explicitly.")
    order={}
    for dim in expected:
        if dim not in ds.coords or ds[dim].dims!=(dim,) or ds[dim].size==0:
            raise ValueError(f"Missing or invalid {dim} coordinate.")
        values=ds[dim].values
        if len(np.unique(values))!=len(values): raise ValueError(f"Duplicate {dim} coordinate.")
        order[dim]="ascending" if len(values)<2 or np.all(values[1:]>values[:-1]) else "sorted_to_ascending"
        if dim!="time":
            if values.dtype.kind not in "iuf" or not np.isfinite(values).all():raise ValueError(f"Invalid {dim} values.")
        ds=ds.sortby(dim)
    for dim,low,high,units in (("latitude",-90,90,{"degrees_north","degree_north"}),
                               ("longitude",-180,180,{"degrees_east","degree_east"})):
        if ds[dim].attrs.get("units") not in units: raise ValueError(f"{dim} must be documented geographic degrees.")
        if ((ds[dim]<low)|(ds[dim]>high)).any():raise ValueError(f"Invalid {dim} range.")
    for v in ds.variables.values():
        if v.attrs.get("grid_mapping_name") not in (None,"latitude_longitude"):
            raise ValueError("A projected grid requires an explicit coordinate transform.")
    times=ds.time.values
    start,end=_time_bounds(mission)
    if not np.issubdtype(times.dtype,np.datetime64) or np.isnat(times).any(): raise ValueError("Time must decode to valid Gregorian timestamps.")
    if (times<start).any() or (times>=end).any():raise ValueError("The file contains time outside the requested UTC day.")
    if len(times)!=1:raise ValueError("This daily comparison requires exactly one daily field.")
    r=mission.region
    if (ds.longitude<r.west).any() or (ds.longitude>r.east).any() or (ds.latitude<r.south).any() or (ds.latitude>r.north).any():
        raise ValueError("The file includes coordinates outside the requested study bounds.")
    if model:
        if ds.depth.attrs.get("units")!="m" or ds.depth.attrs.get("positive")!="down":raise ValueError("Model depth must explicitly use metres positive down.")
        if ds.depth.size!=1 or not mission.depth.minimum_m<=float(ds.depth.values[0])<=mission.depth.maximum_m:
            raise ValueError("Model depth does not fit the mission's allowed single layer.")
        if abs(float(ds.depth.values[0])-selected_model_depth(mission,source))>1e-6:
            raise ValueError("Model depth differs from the exact native layer requested.")
    field=ds[variable].transpose(*(["time","depth","latitude","longitude"] if model else ["time","latitude","longitude"]))
    ancillary=field.attrs.get("ancillary_variables",field.attrs.get("ancillary_variable",""))
    if ancillary: raise ValueError("This gridded source declares ancillary flags; a documented decoder is required before use.")
    raw=np.asarray(field.values,dtype=np.float64)
    flags=np.zeros(raw.shape,dtype=np.uint16)
    # CF decoding has already replaced encoded fill values with NaN. Comparing
    # decoded values with a packed sentinel can wrongly exclude real values.
    missing=np.isnan(raw)
    if model: missing|=raw==-999 # BAL PUM section IV.2, page 30.
    flags[missing]|=1
    flags[np.isinf(raw)]|=2
    flags[np.isfinite(raw)&~missing&(raw<0)]|=4
    scale=float(field.encoding.get("scale_factor",1));offset=float(field.encoding.get("add_offset",0))
    if scale<=0 or not np.isfinite([scale,offset]).all():raise ValueError("Unsupported packing scale or offset.")
    lo=field.attrs.get("valid_min");hi=field.attrs.get("valid_max")
    if lo is not None:flags[np.isfinite(raw)&~missing&(raw<float(lo)*scale+offset)]|=8
    if hi is not None:flags[np.isfinite(raw)&~missing&(raw>float(hi)*scale+offset)]|=8
    if "valid_range" in field.attrs:
        low,high=np.asarray(field.attrs["valid_range"])*scale+offset
        flags[np.isfinite(raw)&~missing&((raw<low)|(raw>high))]|=8
    canonical=np.where(flags==0,raw*factor,np.nan)
    out=xr.Dataset({"chlorophyll_raw_decoded":(field.dims,raw),
                    "chlorophyll_ug_l":(field.dims,canonical),"exclusion_flags":(field.dims,flags)},coords=field.coords)
    out.chlorophyll_raw_decoded.attrs.update(units=field.attrs["units"],standard_name=STANDARD_NAME)
    out.chlorophyll_ug_l.attrs.update(units="ug/L",standard_name=STANDARD_NAME)
    out.exclusion_flags.attrs.update(flag_masks=np.array([1,2,4,8],dtype=np.uint16),flag_meanings="missing_or_land infinite negative outside_declared_valid_range")
    out.attrs.update(product_id=source["product_id"],dataset_id=source["dataset_id"],dataset_version=source["version"],
                     source_sha256=before,source_role=source["role"],crs="EPSG:4326",depth_support="model_layer" if model else "optical_surface_not_a_fixed_sampling_depth")
    valid=flags==0
    per_time=[{"time_utc":str(t)+"Z","valid":int(valid[i].sum()),"total_bbox_cells":int(valid[i].size)} for i,t in enumerate(times)]
    indexes=np.flatnonzero(valid)
    picks=np.unique(np.linspace(0,len(indexes)-1,min(5,len(indexes)),dtype=int)) if len(indexes) else []
    audit=[]
    for pick in picks:
        index=np.unravel_index(indexes[pick],raw.shape)
        expected_value=float(raw[index]*factor)
        coords={d:str(field[d].values[i]) for d,i in zip(field.dims,index)}
        audit.append({"coordinates":coords,"raw_decoded":float(raw[index]),"expected_ug_l":expected_value,
                      "normalised_ug_l":float(canonical[index]),"matches":bool(np.isclose(expected_value,canonical[index],rtol=1e-6,atol=1e-6))})
    reasons={"missing_or_land":int(np.count_nonzero(flags&1)),"infinite":int(np.count_nonzero(flags&2)),
             "negative":int(np.count_nonzero(flags&4)),"outside_declared_valid_range":int(np.count_nonzero(flags&8))}
    report={"status":"usable" if valid.any() else "rejected_no_usable_values","source_role":source["role"],
            "raw_sha256":before,"raw_unchanged":digest(path)==before,"variable":variable,"standard_name":STANDARD_NAME,
            "original_units":field.attrs["units"],"canonical_units":"ug/L","conversion_factor":factor,
            "calendar":calendar,"time_zone_basis":"UTC product convention; original time metadata retained in raw file",
            "coordinate_order":order,"crs_decision":"Geographic latitude/longitude degrees validated; no projection performed",
            "source_depth_m":float(ds.depth.values[0]) if model else None,
            "depth_support":"model_layer" if model else "optical_surface",
            "valid_values":int(valid.sum()),"total_values":int(raw.size),"valid_fraction_of_bbox_grid":float(valid.mean()),
            "coverage_denominator":"All bbox cells, including land/missing cells; this is not a water-only coverage fraction",
            "excluded_values":int((~valid).sum()),"exclusion_counts_nonexclusive":reasons,"coverage_by_time":per_time,
            "quality_policy":"model_documented_fill_and_range" if model else "provider_pre_masked_L3_plus_fill_and_range",
            "provider_pixel_flags_available":False,
            "quality_limitation":"Selected grid exposes no per-pixel provider flags. Preserve provider masking; missing pixels are not filled. Satellite cloud/land causes cannot be separated.",
            "file_quality_index_recorded":str(ds.attrs.get("file_quality_index","not_present")),
            "sample_checks":audit,"numerical_tolerance":{"atol":1e-6,"rtol":1e-6},"manual_review":"pending_real_data_review"}
    return out,report

def standardise_field_csv(path: Path, source: dict, mission) -> tuple[pd.DataFrame,dict]:
    before=digest(path)
    if source["variable"]!="CPHL" or source["standard_name"]!=STANDARD_NAME:
        raise ValueError("Fluorescence or total chlorophyll must not be substituted for CPHL.")
    if path.stat().st_size>50*1024*1024:raise ValueError("Field subset exceeds 50 MB.")
    df=pd.read_csv(path,dtype={"platform_id":"string","variable":"string"})
    needed={"variable","platform_id","time","latitude","longitude","depth","value","value_qc","is_depth_from_producer"}
    if not needed.issubset(df.columns):raise ValueError("Toolbox field CSV is missing required columns: "+", ".join(sorted(needed-set(df.columns))))
    factor=unit_factor(source["units"])
    output=df.copy();output.insert(0,"source_row",np.arange(len(df)))
    number=lambda c:pd.to_numeric(df[c],errors="coerce").to_numpy(dtype=float)
    value,quality,lat,lon,depth=[number(c) for c in ["value","value_qc","latitude","longitude","depth"]]
    times=pd.to_datetime(df.time,utc=True,errors="coerce",format="mixed")
    flags=np.zeros(len(df),dtype=np.uint16)
    flags[~np.isfinite(value)]|=1;flags[np.isfinite(value)&(value<0)]|=2
    flags[~np.isin(quality,[1,2])]|=4
    flags[~np.isfinite(lat)|~np.isfinite(lon)|(abs(lat)>90)|(abs(lon)>180)]|=8
    r=mission.region
    flags[(lat<r.south)|(lat>r.north)|(lon<r.west)|(lon>r.east)]|=16
    flags[(times.isna()|(times<mission.window.start)|(times>=mission.window.end_exclusive)).to_numpy()]|=32
    flags[~np.isfinite(depth)|(depth<mission.depth.minimum_m)|(depth>mission.depth.maximum_m)]|=64
    producer=df.is_depth_from_producer.astype(str).str.lower().isin(["true","1"])
    flags[~producer.to_numpy()]|=128
    flags[~df.variable.eq("CPHL").fillna(False).to_numpy(dtype=bool)]|=256
    key=["platform_id","variable","time","latitude","longitude","depth"]
    canonical_keys=df[key].copy()
    canonical_keys["time"]=times
    canonical_keys["latitude"]=lat;canonical_keys["longitude"]=lon;canonical_keys["depth"]=depth
    # Do not choose between conflicting repeat records. Exact copies retain one row.
    exact=df.duplicated(keep="first")
    distinct=canonical_keys.loc[~exact]
    conflict_keys=distinct.loc[distinct.duplicated(subset=key,keep=False),key]
    conflicts=pd.MultiIndex.from_frame(canonical_keys).isin(pd.MultiIndex.from_frame(conflict_keys))
    flags[exact.to_numpy()|conflicts]|=512
    flags[df.platform_id.isna().to_numpy()|df.platform_id.fillna("").str.strip().eq("").to_numpy()]|=1024
    output["time_utc"]=times.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    output["chlorophyll_ug_l"]=np.where(flags==0,value*factor,np.nan)
    output["exclusion_flags"]=flags
    names={1:"missing_or_infinite",2:"negative",4:"value_qc_not_good_or_probably_good",8:"invalid_position",
           16:"outside_region",32:"invalid_or_outside_time",64:"invalid_or_outside_depth",128:"depth_not_from_producer",
           256:"wrong_variable",512:"duplicate_or_conflicting_record",1024:"missing_platform"}
    output["exclusion_reasons"]=[";".join(name for bit,name in names.items() if flag&bit) for flag in flags]
    good=output.loc[flags==0]
    report={"status":"screened_value_quality_only" if len(good) else "rejected_no_usable_values",
            "raw_sha256":before,"raw_unchanged":digest(path)==before,"total_records":len(df),"accepted_records":len(good),
            "unique_platforms":int(good.platform_id.nunique()),"original_units":source["units"],"canonical_units":"ug/L","conversion_factor":factor,
            "unit_basis":"Exact dataset catalogue variable; Toolbox CSV does not carry per-row units",
            "accepted_value_qc":[1,2],"exclusion_counts_nonexclusive":{name:int(np.count_nonzero(flags&bit)) for bit,name in names.items()},
            "original_columns_retained":list(df.columns),"time_position_depth_qc_available":False,
            "coverage_by_day":[{"day_utc":str(day),"accepted_records":int(n)} for day,n in times.loc[flags==0].dt.date.value_counts().sort_index().items()],
            "evaluation_ready":False,"evaluation_blocker":"Toolbox sparse CSV exports value_qc, not native TIME_QC/POSITION_QC/DEPH_QC. Native metadata and instrument independence must be reviewed before using records as independent evaluation truth.",
            "missing_stays_missing":True}
    return output,report
