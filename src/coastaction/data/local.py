from pathlib import Path
import numpy as np
import xarray as xr

def create_smoke_fixture(path: Path) -> Path:
    """Write a tiny known-value software fixture. This is not ocean evidence."""
    values = np.arange(1, 17, dtype=float).reshape(1, 1, 4, 4)
    values[0, 0, 0, 0] = np.nan
    ds = xr.Dataset(
        {"chl": (("time", "depth", "latitude", "longitude"), values,
                 {"units": "mg m-3", "long_name": "Synthetic chlorophyll test values"})},
        coords={"time": [np.datetime64("2026-08-15")], "depth": [0.5],
                "latitude": [60.02, 60.07, 60.12, 60.17],
                "longitude": [24.82, 24.94, 25.06, 25.18]},
        attrs={"data_origin": "synthetic_software_test_fixture", "timezone": "UTC",
               "purpose": "Verify file reading only. Not Copernicus data or field observations."},
    )
    if path.exists():
        raise FileExistsError("Refusing to overwrite an existing fixture.")
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, engine="scipy")
    return path

def read_local_netcdf(path: Path, max_values: int = 2_000_000) -> xr.Dataset:
    if path.suffix.lower() not in {".nc", ".netcdf"}:
        raise ValueError("Choose a NetCDF (.nc or .netcdf) file.")
    if path.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("This first data check accepts files up to 50 MB.")
    with xr.open_dataset(path) as ds:
        if sum(v.size for v in ds.variables.values()) > max_values or ds.nbytes > 64 * 1024 * 1024:
            raise ValueError("Subset this file before inspection: the array is too large.")
        return ds.load()
