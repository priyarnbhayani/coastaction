"""Provisional screening of a supported Copernicus portal CPHL CSV.

Portal CSVs omit native time, position and depth QC; passing this screen does
not establish that observations are independent or fit for validation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from coastaction.exports.records import digest
from coastaction.quality.standardise import unit_factor


def screen_portal_field(path: Path, source: dict):
    """Keep the provider file unchanged and flag unsafe or repeated rows."""
    if path.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("Field subset exceeds 50 MB.")
    headers = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("#"):
                break
            key, sep, value = line[1:].strip().partition(":")
            if sep:
                headers[key.strip()] = value.strip()
    if headers.get("Product") != source["product_id"] or headers.get("Dataset") != source["dataset_id"]:
        raise ValueError("Portal field product or dataset does not match the case inventory.")
    if source["variable"] != "CPHL" or source["standard_name"] != "mass_concentration_of_chlorophyll_a_in_sea_water":
        raise ValueError("Only a declared chlorophyll-a concentration is supported.")
    factor = unit_factor(source["units"])
    df = pd.read_csv(path, comment="#", dtype={"platformId": "string", "parameter": "string"})
    required = {"parameter", "platformId", "time", "longitude", "latitude", "depth", "value", "valueQc"}
    if not required.issubset(df.columns):
        raise ValueError("Portal field CSV lacks required columns: " + ", ".join(sorted(required - set(df.columns))))
    n = len(df)
    flags = np.zeros(n, dtype=np.uint16)
    number = lambda name: pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
    value, quality, lat, lon, depth = (number(name) for name in ("value", "valueQc", "latitude", "longitude", "depth"))
    times = pd.to_datetime(df.time, utc=True, errors="coerce", format="mixed")
    explicit = df.time.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, regex=True).to_numpy()
    flags[~np.isfinite(value) | (value < 0)] |= 1
    flags[~np.isin(quality, [1, 2])] |= 2
    flags[~np.isfinite(lat) | ~np.isfinite(lon) | (abs(lat) > 90) | (abs(lon) > 180)] |= 4
    flags[~np.isfinite(depth) | (depth < 0)] |= 8
    flags[times.isna().to_numpy() | ~explicit] |= 16
    flags[~df.parameter.eq("CPHL").fillna(False).to_numpy(dtype=bool)] |= 32
    flags[df.platformId.isna().to_numpy() | df.platformId.fillna("").str.strip().eq("").to_numpy()] |= 64
    keys = pd.DataFrame({"platform": df.platformId, "parameter": df.parameter, "time": times,
                         "latitude": lat, "longitude": lon, "depth": depth})
    exact = df.duplicated(keep="first")
    distinct = keys.loc[~exact]
    conflicts = distinct.loc[distinct.duplicated(keep=False)]
    conflict = pd.MultiIndex.from_frame(keys).isin(pd.MultiIndex.from_frame(conflicts))
    flags[exact.to_numpy() | conflict] |= 128
    output = df.copy()
    output.insert(0, "source_row", np.arange(n))
    output["chlorophyll_ug_l"] = np.where(flags == 0, value * factor, np.nan)
    output["exclusion_flags"] = flags
    report = {
        "screening_mode": "portal_cphl_provisional_v1", "raw_sha256": digest(path),
        "product_id": source["product_id"], "dataset_id": source["dataset_id"],
        "dataset_version": source["version"], "dataset_part": source["part"],
        "variable": "CPHL", "units": source["units"], "unit_factor_to_ug_l": factor,
        "unit_basis": "Copernicus catalogue CPHL variable metadata; portal CSV has no per-row units.",
        "portal_header_variable": headers.get("Variable"),
        "header_variable_note": "The generic portal header can name another variable; row parameter and catalogue metadata are used.",
        "total_records": n, "screened_records": int((flags == 0).sum()),
        "accepted_value_qc": [1, 2],
        "exclusion_counts_nonexclusive": {str(bit): int(np.count_nonzero(flags & bit)) for bit in (1, 2, 4, 8, 16, 32, 64, 128)},
        "flag_meanings": {"1": "invalid_value", "2": "value_qc_not_accepted", "4": "invalid_position",
                          "8": "invalid_depth", "16": "invalid_or_unzoned_time", "32": "wrong_variable",
                          "64": "missing_platform", "128": "duplicate_or_conflicting_record"},
        "native_time_position_depth_qc": "not supplied in portal CSV",
        "independent_validation_ready": False,
        "limitation": "Value QC is screened; native time, position, depth QC and measurement independence require review.",
    }
    return output, report
