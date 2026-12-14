"""Apply a user-supplied geographic exclusion to native candidate centres."""
import math


def validate_rectangle(rectangle):
    """Validate a non-wrapping WGS84 rectangle with an inclusive boundary."""
    if not isinstance(rectangle,dict) or set(rectangle)!={"west","east","south","north","crs"}:
        raise ValueError("An exclusion area needs west, east, south and north bounds in EPSG:4326.")
    if rectangle["crs"]!="EPSG:4326":raise ValueError("Exclusion area coordinates must use EPSG:4326.")
    try:bounds={k:float(rectangle[k]) for k in ("west","east","south","north")}
    except (ValueError,TypeError,OverflowError):raise ValueError("Exclusion bounds must be numbers.")
    if not all(math.isfinite(x) for x in bounds.values()):raise ValueError("Exclusion bounds must be finite.")
    if not (-180<=bounds["west"]<bounds["east"]<=180 and -90<=bounds["south"]<bounds["north"]<=90):
        raise ValueError("Exclusion area requires west < east and south < north within valid coordinate ranges.")
    return {**bounds,"crs":"EPSG:4326"}


def excluded_site_ids(candidates,rectangle):
    """Exclude site centres inside or exactly on the supplied rectangle."""
    bounds=validate_rectangle(rectangle)
    if not {"site_id","longitude","latitude"}.issubset(candidates.columns):
        raise ValueError("Candidate locations are missing.")
    inside=(candidates.longitude.between(bounds["west"],bounds["east"]) &
            candidates.latitude.between(bounds["south"],bounds["north"]))
    return sorted(candidates.loc[inside,"site_id"].astype(str).tolist())
