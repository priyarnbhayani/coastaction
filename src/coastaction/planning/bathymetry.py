"""Verified, offline EMODnet grid context and conservative candidate screening."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


@lru_cache(maxsize=4)
def _read_grid(tiff_path, tiff_mtime, meta_path, meta_mtime):
    del tiff_mtime, meta_mtime
    path, metadata_path = Path(tiff_path), Path(meta_path)
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema") != "coastaction.bathymetry-source.v1":
        raise ValueError("Unknown seabed grid source metadata")
    if metadata.get("file") != path.name or hashlib.sha256(path.read_bytes()).hexdigest() != metadata.get("sha256"):
        raise ValueError("Seabed grid checksum does not match its source record")
    for name, expected in metadata.get("service_metadata_sha256",{}).items():
        if Path(name).name != name or hashlib.sha256((path.parent/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Seabed service metadata checksum mismatch")
    with Image.open(path) as image:
        matrix = image.tag_v2.get(34264)
        keys = image.tag_v2.get(34735)
        if image.mode != "F" or not matrix or len(matrix) != 16 or not keys:
            raise ValueError("Seabed grid has an unsupported format or transform")
        if (2048, 0, 1, 4326) not in tuple(tuple(keys[i:i+4]) for i in range(4, len(keys), 4)):
            raise ValueError("Seabed grid is not in WGS84")
        if matrix[0] <= 0 or matrix[5] >= 0 or matrix[1] != 0 or matrix[4] != 0:
            raise ValueError("Seabed grid has an unsupported orientation")
        resolution=float(metadata["retrieved_resolution_arcseconds"])/3600
        if not math.isclose(matrix[0],resolution,abs_tol=1e-12) or not math.isclose(-matrix[5],resolution,abs_tol=1e-12):
            raise ValueError("Seabed-grid resolution does not match its source record")
        values = np.asarray(image, dtype=float).copy()
    west, south, east, north = metadata["bbox"]
    actual = (matrix[3], matrix[7] + matrix[5] * values.shape[0],
              matrix[3] + matrix[0] * values.shape[1], matrix[7])
    if not all(math.isclose(float(a), float(b), abs_tol=1e-7) for a, b in zip(actual, (west, south, east, north))):
        raise ValueError("Seabed grid bounds do not match its source record")
    return {"metadata": metadata, "values": values, "transform": tuple(matrix)}


def load_grid(root):
    folder = Path(root) / "source_records" / "emodnet"
    source, meta = folder / "danish_seas_2022.tif", folder / "source.json"
    if not source.is_file() or not meta.is_file():
        return None
    return _read_grid(str(source), source.stat().st_mtime_ns, str(meta), meta.stat().st_mtime_ns)


def lookup_grid(grid, latitude, longitude):
    """Read the containing grid pixel; return missing for unavailable cells."""
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    if lat.shape != lon.shape:
        raise ValueError("Coordinates must have matching shapes")
    matrix, raster = grid["transform"], grid["values"]
    finite = np.isfinite(lat) & np.isfinite(lon)
    cols = np.zeros(lat.shape, dtype=np.int64)
    rows = np.zeros(lat.shape, dtype=np.int64)
    cols[finite] = np.floor((lon[finite] - matrix[3]) / matrix[0]).astype(np.int64)
    rows[finite] = np.floor((lat[finite] - matrix[7]) / matrix[5]).astype(np.int64)
    inside = finite & (rows >= 0) & (cols >= 0) & (rows < raster.shape[0]) & (cols < raster.shape[1])
    result = np.full(lat.shape, np.nan, dtype=float)
    result[inside] = raster[rows[inside], cols[inside]]
    result[~np.isfinite(result)] = np.nan
    return result


def grid_covers_candidates(grid, candidates):
    valid = candidates.loc[candidates["model_valid"].astype(bool)]
    if valid.empty:
        return False
    values = lookup_grid(grid, valid["latitude"], valid["longitude"])
    return bool(np.isfinite(values).all())


def enrich_candidates(candidates, grid, screen):
    """Attach the raw grid value and apply one shared screen to every method."""
    if (not isinstance(screen.get("enabled"), bool) or screen.get("missing_policy") != "exclude_when_enabled"
            or screen.get("lookup") != "containing_grid_pixel"):
        raise ValueError("Unknown seabed-grid screening rule")
    expected = screen.get("source_sha256")
    if expected != grid["metadata"]["sha256"]:
        raise ValueError("The seabed grid differs from the one used for this plan")
    minimum = float(screen.get("minimum_depth_m", 0))
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("Minimum seabed-grid depth must be nonnegative and finite")
    result = candidates.copy()
    values = lookup_grid(grid, result["latitude"], result["longitude"])
    result["seabed_grid_elevation_m"] = values
    result["seabed_grid_excluded"] = False
    if screen.get("enabled"):
        allowed = result["scenario_allowed"].astype(bool) if "scenario_allowed" in result else np.ones(len(result), dtype=bool)
        passes = np.isfinite(values) & (values < 0) & (values <= -minimum)
        result["seabed_grid_excluded"] = ~passes
        result["scenario_allowed"] = allowed & passes
    return result


def screen_settings(grid, enabled, minimum_depth_m):
    return {"enabled": bool(enabled), "minimum_depth_m": float(minimum_depth_m),
            "source_sha256": grid["metadata"]["sha256"],
            "missing_policy": "exclude_when_enabled", "lookup": "containing_grid_pixel"}


def context_for_candidates(candidates, grid):
    """Preserve original grid elevations alongside their exact candidate locations."""
    rows = {}
    for row in candidates.itertuples():
        value = float(row.seabed_grid_elevation_m)
        rows[str(row.site_id)] = {"latitude": float(row.latitude), "longitude": float(row.longitude),
                                  "elevation_m": value if math.isfinite(value) else None}
    return {"source": dict(grid["metadata"]), "locations": rows}
