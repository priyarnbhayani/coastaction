"""Read the bundled, generalised coastline for geographic context."""
from functools import lru_cache
import json
from pathlib import Path


def _intersects(a, b):
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


@lru_cache(maxsize=4)
def _load(path, modified_ns):
    del modified_ns
    try:
        data = json.loads(Path(path).read_text())
        if data.get("crs") != "EPSG:4326" or len(data.get("extent", [])) != 4:
            return None
        return data
    except (OSError, ValueError, TypeError):
        return None


def coastline_for(root, bounds):
    """Return source line coordinates and whether this area is covered.

    This is a cartographic overlay only, not a navigation or land mask.
    """
    path = Path(root) / "assets" / "nordic_coastline_10m.json"
    try:
        data = _load(str(path), path.stat().st_mtime_ns)
    except OSError:
        return [], [], False
    if not data:
        return [], [], False
    extent = data["extent"]
    covered = (extent[0] <= bounds[0] and extent[1] <= bounds[1]
               and extent[2] >= bounds[2] and extent[3] >= bounds[3])
    if not covered:
        return [], [], False
    x, y = [], []
    for segment in data["segments"]:
        if _intersects(segment["bbox"], bounds):
            for longitude, latitude in segment["points"]:
                x.append(longitude)
                y.append(latitude)
            x.append(None)
            y.append(None)
    return x, y, True
