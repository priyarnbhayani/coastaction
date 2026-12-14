"""Find candidate field-observation dates without implying gridded coverage."""
import numpy as np
import pandas as pd


def available_field_dates(records,mission,maximum_depth_difference_m,model_depth_m):
    """Summarise native-quality-screened surface records by UTC day and platform."""
    required={"time","platformId","latitude","longitude","depth","chlorophyll_ug_l","exclusion_flags",
              "valueQc","timeQc","positionQc","depthQc"}
    if not required.issubset(records.columns):raise ValueError("Native field records lack required quality or location columns.")
    depth=float(maximum_depth_difference_m)
    source_depth=float(model_depth_m)
    if not np.isfinite(depth) or depth<0 or not np.isfinite(source_depth) or source_depth<0:
        raise ValueError("Depth matching tolerance and model depth must be finite and nonnegative.")
    f=records.copy()
    for key in ("latitude","longitude","depth","chlorophyll_ug_l","exclusion_flags","valueQc","timeQc","positionQc","depthQc"):
        f[key]=pd.to_numeric(f[key],errors="coerce")
    explicitly_zoned=f.time.astype(str).str.contains(r"(?:Z|[+-]\d{2}:\d{2})$",regex=True,na=False)
    times=pd.to_datetime(f.time,utc=True,errors="coerce",format="mixed")
    flags=(f.exclusion_flags==0)
    for key in ("valueQc","timeQc","positionQc","depthQc"):flags &= f[key].isin([1,2])
    valid=(flags & explicitly_zoned & times.notna() & f.platformId.notna() & f.platformId.astype(str).str.strip().ne("") &
           f.latitude.between(mission.region.south,mission.region.north) &
           f.longitude.between(mission.region.west,mission.region.east) &
           f.depth.between(mission.depth.minimum_m,mission.depth.maximum_m) &
           ((f.depth-source_depth).abs()<=depth) &
           np.isfinite(f.chlorophyll_ug_l) & (f.chlorophyll_ug_l>=0))
    accepted=f.loc[valid].copy()
    if accepted.empty:return []
    accepted["day"]=times.loc[valid].dt.strftime("%Y-%m-%d")
    grouped=accepted.groupby("day",as_index=False).agg(records=("platformId","size"),platforms=("platformId","nunique"))
    grouped=grouped.sort_values(["platforms","records","day"],ascending=[False,False,False])
    day=mission.window.start.strftime("%Y-%m-%d")
    return [{"date_utc":str(r.day),"quality_screened_records":int(r.records),"platforms":int(r.platforms),
             "is_current_case_day":str(r.day)==day} for r in grouped.itertuples(index=False)]
