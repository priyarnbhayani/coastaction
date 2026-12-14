"""Request preparation only. No network calls are made during project checks."""
from datetime import timedelta
from coastaction.mission import Mission

def prepare_subset_request(mission: Mission, dataset_id: str, variable: str, version: str) -> dict:
    if not all(isinstance(v, str) and v.strip() for v in (dataset_id, variable, version)):
        raise ValueError("Resolve the exact dataset ID, variable and version in Step 04.")
    if mission.depth.source_depth_m is None:
        raise ValueError("Resolve the source depth before preparing a data request.")
    return {"dataset_id": dataset_id, "dataset_version": version, "variables": [variable],
            "minimum_longitude": mission.region.west, "maximum_longitude": mission.region.east,
            "minimum_latitude": mission.region.south, "maximum_latitude": mission.region.north,
            "start_datetime": mission.window.start.isoformat(),
            "end_datetime": (mission.window.end_exclusive - timedelta(microseconds=1)).isoformat(),
            "minimum_depth": mission.depth.source_depth_m, "maximum_depth": mission.depth.source_depth_m}
