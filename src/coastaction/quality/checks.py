import numpy as np
import xarray as xr

SUPPORTED_UNITS = {"mg m-3", "mg/m3", "mg/m^3", "ug/L", "ug l-1", "µg/L"}

def inspect_chlorophyll(ds: xr.Dataset, variable: str = "chl") -> dict:
    if variable not in ds:
        raise ValueError(f"Variable {variable!r} is absent from the file.")
    unit = ds[variable].attrs.get("units")
    if unit not in SUPPORTED_UNITS:
        raise ValueError("Units are missing or unsupported; do not guess a conversion.")
    axes = {"time", "depth", "latitude", "longitude"}
    if set(ds[variable].dims) != axes:
        raise ValueError("Select one chlorophyll field with exactly time, depth, latitude and longitude axes; resolve extra dimensions first.")
    if ds[variable].dtype.kind not in "iuf":
        raise ValueError("Chlorophyll must contain real numeric values.")
    for dim in ("time", "depth", "latitude", "longitude"):
        if dim not in ds[variable].dims or dim not in ds.coords:
            raise ValueError(f"The {dim} coordinate must be explicitly identified.")
        coord = ds.coords[dim].values
        if ds.coords[dim].dims != (dim,) or coord.ndim != 1 or coord.size == 0 or np.unique(coord).size != coord.size:
            raise ValueError(f"The {dim} coordinate must be nonempty, one-dimensional and unique.")
    for dim,low,high in (("latitude",-90,90),("longitude",-180,180),("depth",0,10000)):
        values = ds[dim].values
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or (values < low).any() or (values > high).any():
            raise ValueError(f"The {dim} coordinate contains invalid values.")
    times=ds.time.values
    if not np.issubdtype(times.dtype,np.datetime64) or np.isnat(times).any():
        raise ValueError("The time coordinate must contain decoded, valid datetimes.")
    raw = np.asarray(ds[variable].values, dtype=float)
    if np.isinf(raw).any() or (raw[np.isfinite(raw)] < 0).any():
        raise ValueError("Chlorophyll contains infinite or negative values requiring quality review.")
    valid = raw[np.isfinite(raw)]
    if not valid.size:
        raise ValueError("No usable chlorophyll values remain.")
    return {"check_level": "basic_structure_only", "variable": variable,
            "original_units": unit, "canonical_units": "ug/L", "conversion_factor": 1.0,
            "valid_values": int(valid.size), "missing_values": int(raw.size - valid.size),
            "minimum": float(valid.min()), "maximum": float(valid.max()),
            "mean": float(valid.mean()), "dimensions": dict(ds.sizes),
            "data_origin": ds.attrs.get("data_origin", "user_file_origin_unverified"),
            "origin_verified": False,
            "provider_quality_flags_checked": False}
