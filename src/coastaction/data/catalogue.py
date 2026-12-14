"""Resolve download specifications from captured, public Toolbox metadata."""
from datetime import datetime, timezone
from pathlib import Path
import json
from coastaction.exports.records import digest

CANDIDATES = [
    ("primary_model", "BALTICSEA_ANALYSISFORECAST_BGC_003_007", "cmems_mod_bal_bgc_anfc_P1D-m", "default", "chl"),
    ("satellite_context", "OCEANCOLOUR_BAL_BGC_HR_L3_NRT_009_202", "cmems_obs_oc_bal_bgc_tur-spm-chl_nrt_l3-hr-mosaic_P1D-m", "default", "CHL"),
    ("field_observations", "INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032", "cmems_obs-ins_bal_phybgcwav_mynrt_na_irr", "history", "CPHL"),
]
STANDARD_NAME = "mass_concentration_of_chlorophyll_a_in_sea_water"

def selected_model_depth(mission, source: dict) -> float:
    choices=[v for v in source["depth"].get("values",[]) if mission.depth.minimum_m<=v<=mission.depth.maximum_m]
    if not choices:raise ValueError("No source model layer lies inside the allowed sampling-depth range.")
    target=mission.depth.source_depth_m if mission.depth.source_depth_m is not None else mission.depth.target_m
    selected=min(choices,key=lambda v:abs(v-target))
    if mission.depth.source_depth_m is not None and abs(selected-target)>1e-6:
        raise ValueError("The configured source depth is not a native layer of this dataset version.")
    return selected

def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))

def resolve_source(snapshot: dict, role: str, dataset_id: str, part_name: str, variable: str, as_of: datetime) -> dict:
    if as_of.utcoffset() is None:
        raise ValueError("Catalogue resolution requires an aware timestamp.")
    product = snapshot["products"][0]
    dataset = next(d for d in product["datasets"] if d["dataset_id"] == dataset_id)
    choices, rejected = [], []
    for version in dataset["versions"]:
        for part in version["parts"]:
            if part["name"] != part_name: continue
            release, retire = part.get("released_date"), part.get("retired_date")
            reason = ("not_released" if release and timestamp(release) > as_of else
                      "retired" if retire and timestamp(retire) <= as_of else None)
            services = [s for s in part["services"] if s["service_name"] == "arco-geo-series"]
            if not services and reason is None: reason = "no_subset_service"
            if reason:
                rejected.append({"version": version["label"], "reason": reason, "release": release})
            else:
                choices.append((version["label"], part, services[0]))
    if not choices: raise ValueError(f"No released subset service for {dataset_id}/{part_name}.")
    version, part, service = sorted(choices, key=lambda item: item[0])[-1]
    field = next(v for v in service["variables"] if v["short_name"] == variable)
    if field["standard_name"] != STANDARD_NAME:
        raise ValueError("The selected variable is not identified as chlorophyll-a.")
    coordinates = {c["coordinate_id"]: c for c in field["coordinates"]}
    time = next(c for c in coordinates.values() if c["axis"] == "t")
    if time["coordinate_unit"].startswith("milliseconds since 1970"):
        start, end = [datetime.fromtimestamp(time[k]/1000,timezone.utc).isoformat() for k in ("minimum_value", "maximum_value")]
    elif time["coordinate_unit"] == "ISO8601":
        start, end = time["minimum_value"], time["maximum_value"]
    else: raise ValueError("Unrecognised catalogue time unit.")
    depth = next((c for c in coordinates.values() if c["axis"] == "z"), None)
    return {
        "role": role, "product_id": product["product_id"], "dataset_id": dataset_id,
        "version": version, "part": part_name, "variable": variable, "units": field["units"],
        "standard_name": field["standard_name"], "spatial_bbox_wsen": field["bbox"],
        "time_start_utc": start, "time_end_utc": end,
        "depth": depth if depth else {"meaning": "optical_surface", "numeric_sample_depth_m": None},
        "coordinates": coordinates, "service": "geoseries", "service_format": service["service_format"],
        "service_url": service["uri"], "metadata_url": part["url_metadata"],
        "released_at": part.get("released_date"), "retired_at": part.get("retired_date"),
        "rejected_versions": rejected, "doi": product["digital_object_identifier"],
        "user_manual": product["product_user_manual"], "quality_document": product["quality_information_document"],
        "access_route": "copernicusmarine.subset with dataset_id, dataset_version, dataset_part, variables and explicit bounds",
        "local_coverage_decision": "pending_real_subset", "usable_local_values": None,
        "independent_observations": "not_yet_checked" if role == "field_observations" else "not_a_field_observation_source",
    }

def build_inventory(directory: Path, as_of: datetime) -> dict:
    sources = []
    for role, product, dataset, part, variable in CANDIDATES:
        path = directory / f"{product}.json"
        source = resolve_source(json.loads(path.read_text()),role,dataset,part,variable,as_of)
        source["catalogue_snapshot_file"] = path.name
        source["catalogue_snapshot_sha256"] = digest(path)
        sources.append(source)
    return {"status": "exact_catalogue_specifications_resolved_local_coverage_pending",
            "resolved_at_utc": as_of.isoformat(), "sources": sources,
            "case_decision": "Helsinki 15 August is a candidate only until the downloaded arrays pass coverage checks.",
            "field_evaluation_decision": "Unknown: no field records retrieved. This is not evidence of zero observations."}

def check_catalogue_coverage(source: dict, mission) -> dict:
    west,south,east,north = source["spatial_bbox_wsen"]
    r=mission.region
    spatial = west <= r.west < r.east <= east and south <= r.south < r.north <= north
    # A daily label at midnight may be the final valid day in a catalogue.
    temporal = timestamp(source["time_start_utc"]) <= mission.window.start <= timestamp(source["time_end_utc"])
    return {"inside_catalogue_bbox": spatial, "day_within_catalogue_time_extent": temporal,
            "local_usable_coverage": "unknown_until_data_read",
            "catalogue_overlap_is_not_observed_coverage": True}
