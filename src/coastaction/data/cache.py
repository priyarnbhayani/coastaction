"""Offline, checksum-verified replay of an acquired case."""
from pathlib import Path
from io import StringIO
import json
import numpy as np
import pandas as pd
import xarray as xr
from coastaction.mission import load_mission
from coastaction.data.local import read_local_netcdf
from coastaction.exports.records import digest, canonical_hash
from coastaction.quality.standardise import standardise_grid, standardise_field_csv

def case_file(root: Path, relative: str, prefix: str) -> Path:
    path=(root/relative).resolve()
    if not path.is_relative_to((root/prefix).resolve()) or not path.is_file():
        raise ValueError("Case file is missing or outside its expected project data directory.")
    return path

def verify_case(root: Path, run: Path) -> dict:
    manifest=json.loads((run/"sources_manifest.json").read_text())
    mission=load_mission(run/"mission.json")
    if canonical_hash(mission.model_dump(mode="json"))!=manifest["mission_sha256"]:
        raise ValueError("The cached mission has changed.")
    inventory=json.loads((run/"inventory.json").read_text())
    if canonical_hash(inventory)!=manifest["inventory_sha256"]:
        raise ValueError("The cached source specification has changed.")
    sources={s["role"]:s for s in inventory["sources"]}
    verified=[]
    for role,record in manifest["sources"].items():
        if "processed_path" not in record:continue
        raw=case_file(root,record["raw_path"],"data/raw")
        processed=case_file(root,record["processed_path"],"data/processed")
        if digest(raw)!=record["sha256"] or digest(processed)!=record["processed_sha256"]:
            raise ValueError(f"Checksum mismatch for {role}; cached replay rejected.")
        if role=="field_observations":
            expected,qc=standardise_field_csv(raw,sources[role],mission)
            # Compare through the same lossless-enough CSV representation used on disk.
            expected=pd.read_csv(StringIO(expected.to_csv(index=False)))
            actual=pd.read_csv(processed)
            pd.testing.assert_frame_equal(expected,actual,check_dtype=False,atol=1e-6,rtol=1e-6)
        else:
            source_path=raw
            if record.get("derived_subset_path"):
                source_path=case_file(root,record["derived_subset_path"],"data/processed")
                if digest(source_path)!=record["derived_subset_sha256"]:
                    raise ValueError(f"Checksum mismatch for {role} extracted subset.")
                with xr.open_dataset(raw) as original, xr.open_dataset(source_path) as subset:
                    variable=sources[role]["variable"]
                    if variable not in original or variable not in subset:raise ValueError("Chlorophyll is missing from the source or extracted subset.")
                    source=original[variable].sel({d:subset[d].values for d in subset[variable].dims})
                    if not source.coords.equals(subset[variable].coords):raise ValueError("Extracted subset coordinates differ from the original.")
                    np.testing.assert_allclose(source.values,subset[variable].values,atol=1e-6,rtol=1e-6,equal_nan=True)
            expected,qc=standardise_grid(source_path,sources[role],mission)
            actual=read_local_netcdf(processed)
            if not expected.coords.equals(actual.coords):raise ValueError("Processed coordinates differ from the source.")
            for name in ("chlorophyll_raw_decoded","chlorophyll_ug_l","exclusion_flags"):
                np.testing.assert_allclose(expected[name],actual[name],atol=1e-6,rtol=1e-6,equal_nan=True)
        for key in ("status","valid_values","accepted_records","exclusion_counts_nonexclusive"):
            if qc.get(key)!=record["qc"].get(key):raise ValueError("The recorded QC differs from the current raw-file check.")
        verified.append(role)
    return {"mode":"cached_snapshot","verified_sources":verified,"raw_and_processed_checksums_match":True,
            "normalised_values_match_raw":True,"model_case_usable":bool(manifest["model_case_usable"] and "primary_model" in verified),
            "evaluation_ready":False,"manifest":manifest}
