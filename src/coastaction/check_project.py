"""Offline reproducibility check with a deliberately synthetic NetCDF fixture."""
from pathlib import Path
from datetime import datetime, timezone
from coastaction.mission import load_mission
from coastaction.data.local import create_smoke_fixture, read_local_netcdf
from coastaction.quality.checks import inspect_chlorophyll
from coastaction.exports.records import create_run_dir, write_json, canonical_hash, digest, environment

def check_project(root: Path, config: Path | None = None, output: Path | None = None) -> Path:
    run = create_run_dir(output or root / "runs")
    stage = "mission_validation"
    try:
        mission = load_mission(config or root / "config/mission.json")
        saved = mission.model_dump(mode="json")
        write_json(run / "mission.json", saved)
        stage = "fixture_creation"
        source = create_smoke_fixture(run / "synthetic_read_check.nc")
        stage = "data_read_and_quality_check"
        summary = inspect_chlorophyll(read_local_netcdf(source))
        if (summary["valid_values"], summary["missing_values"], summary["minimum"], summary["maximum"], summary["mean"]) != (15, 1, 2.0, 16.0, 9.0):
            raise RuntimeError("The read result does not match the known fixture values.")
        write_json(run / "data_check.json", summary)
        manifest = {"status": "passed", "kind": "offline_software_read_check", "created_at": datetime.now(timezone.utc).isoformat(),
                    "mission_sha256": canonical_hash(saved), "input_file": source.name, "input_sha256": digest(source),
                    "network_requests": 0, "field_validation": False, "environment": environment(root)}
        write_json(run / "manifest.json", manifest)
    except Exception as exc:
        write_json(run / "failure.json", {"status": "failed", "error_type": type(exc).__name__,
                                        "stage": stage, "created_at": datetime.now(timezone.utc).isoformat(),
                                        "environment": environment(root),
                                        "message": "The configuration or software read check failed; inspect the local check output."})
        raise
    return run
