"""Compare screened measurements with the actual model and satellite evidence."""
import math
import numpy as np
import pandas as pd
from coastaction.planning.adaptive import validate_samples


def archived_field_records(field_audit, candidates):
    """Convert already matched native-quality-screened field records to input rows.

    The caller must establish that the field audit comes from native-quality-
    screened files. No values or quality flags are inferred for missing rows.
    """
    needed={"comparison_status","source_file","source_row","platform_id","time_utc",
            "latitude","longitude","depth","value_qc","timeQc","positionQc","depthQc",
            "matched_field_chlorophyll_ug_l","nearest_model_latitude","nearest_model_longitude"}
    if not needed.issubset(field_audit.columns):
        raise ValueError("Archived field records lack source, location or native quality details.")
    matched=field_audit.loc[field_audit.comparison_status=="matched_provisional"]
    rows=[]
    for item in matched.itertuples(index=False):
        flags=[getattr(item,x) for x in ("value_qc","timeQc","positionQc","depthQc")]
        if any(pd.isna(x) or float(x) not in (1.,2.) for x in flags):
            raise ValueError("An archived field record lacks an accepted native quality flag.")
        grid=candidates.loc[
            np.isclose(candidates.latitude,float(item.nearest_model_latitude),rtol=0,atol=1e-6) &
            np.isclose(candidates.longitude,float(item.nearest_model_longitude),rtol=0,atol=1e-6)]
        if len(grid)!=1:raise ValueError("An archived field record does not identify a unique model site.")
        rows.append({"sample_id":f"{item.source_file}:{int(item.source_row)}",
                     "site_id":str(grid.iloc[0].site_id),"time_utc":str(item.time_utc),
                     "latitude":float(item.latitude),"longitude":float(item.longitude),
                     "depth_m":float(item.depth),"chlorophyll":float(item.matched_field_chlorophyll_ug_l),
                     "unit":"ug/L","value_qc":int(item.value_qc),
                     "time_qc":int(item.timeQc),"position_qc":int(item.positionQc),"depth_qc":int(item.depthQc),
                     "platform_id":None if pd.isna(item.platform_id) else str(item.platform_id),
                     "source_reference":f"{item.source_file}, source row {int(item.source_row)}"})
    return rows


def review_measurements(records, candidates, mission, config, evidence, *, origin="uploaded", now=None):
    """Screen inputs and compare accepted samples without changing the plan."""
    if origin not in ("uploaded","archived_field"):
        raise ValueError("Unknown measurement origin.")
    submitted=records.to_dict(orient="records") if isinstance(records,pd.DataFrame) else records
    validated=validate_samples(submitted,candidates,mission,config,origin="real",now=now)
    original={}
    for item in submitted:
        if isinstance(item,dict):original.setdefault(str(item.get("sample_id","")).strip(),item)
    comparisons=[]
    for sample in validated["accepted"]:
        site=sample["site_id"]
        if site not in evidence:raise ValueError("Source evidence is missing for a sampled site.")
        ev=evidence[site];model=ev["model_source"];satellite=ev["satellite"]
        model_value=float(model["chlorophyll"])
        if not math.isclose(model_value,sample["model_chlorophyll_ug_l"],rel_tol=1e-6,abs_tol=1e-6):
            raise ValueError("The matched model value differs from the verified source evidence.")
        sat_value=None
        if satellite.get("status")=="matched_context_only":
            try:sat_value=float(satellite["chlorophyll_ug_l"])
            except (TypeError,ValueError,KeyError):raise ValueError("A matched satellite value is missing.")
            if not math.isfinite(sat_value) or sat_value<0:raise ValueError("A matched satellite value is invalid.")
        native_flags=None
        if origin=="archived_field":
            item=original[sample["sample_id"]]
            try:native_flags={k:int(item[k]) for k in ("time_qc","position_qc","depth_qc","value_qc")}
            except (KeyError,TypeError,ValueError):raise ValueError("Archived native quality flags are missing.")
            if any(v not in (1,2) for v in native_flags.values()):raise ValueError("Archived native quality flags are not accepted.")
        comparisons.append({**sample,"native_quality_flags":native_flags,
            "model_valid_time_utc":model.get("valid_time_utc"),"model_depth_m":model.get("depth_m"),
            "model_dataset_id":model.get("dataset_id"),"model_version":model.get("version"),
            "satellite_status":satellite.get("status","not_available"),
            "satellite_chlorophyll_ug_l":sat_value,
            "satellite_valid_time_utc":satellite.get("valid_time_utc") if sat_value is not None else None,
            "satellite_valid_fraction":satellite.get("valid_fraction") if sat_value is not None else None,
            "sample_minus_satellite_ug_l":sample["chlorophyll_ug_l"]-sat_value if sat_value is not None else None})
    return {"schema":"coastaction.sample-comparison.v1","origin":origin,
            "accepted":comparisons,"rejected":validated["rejected"],"independent_validation":False,
            "matching_rules":{"same_utc_day_required":True,
                              "maximum_sample_distance_m":float(config["maximum_sample_distance_m"]),
                              "maximum_depth_difference_m":float(config["maximum_depth_difference_m"]),
                              "accepted_value_qc":config["accepted_value_qc"]},
            "mission":mission.model_dump(mode="json"),
            "interpretation":"Samples are instantaneous, the model is a daily mean and the satellite value represents optical-surface context over a model-cell footprint."}
