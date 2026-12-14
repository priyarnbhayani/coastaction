"""Materialise and verify candidate cells against the saved source case."""
from io import StringIO
from pathlib import Path
import json
import pandas as pd
from coastaction.data.cache import verify_case, case_file
from coastaction.data.local import read_local_netcdf
from coastaction.evidence.case import verify_alignment
from coastaction.evidence.features import build_features
from coastaction.exports.records import canonical_hash, create_run_dir, digest, environment, write_json
from coastaction.mission import load_mission


def _inputs(root, case, alignment, config):
    checked = verify_case(root, case)
    if not checked["model_case_usable"]:
        raise ValueError("The model case is not usable.")
    audit = verify_alignment(alignment, case)
    mission = load_mission(case / "mission.json")
    inventory = json.loads((case / "inventory.json").read_text())
    source = next(s for s in inventory["sources"] if s["role"] == "primary_model")
    model_record = checked["manifest"]["sources"]["primary_model"]
    model = read_local_netcdf(case_file(root, model_record["processed_path"], "data/processed"))
    satellite = pd.read_csv(alignment / "model_satellite_cells.csv")
    field_path = alignment / "field_match_audit.csv"
    field = pd.read_csv(field_path) if field_path.exists() else None
    context = dict(audit["sources"])
    context["satellite_comparison"] = audit["satellite_comparison"]
    return build_features(model, mission, source, config, satellite, field, context), checked, audit


def build_candidate_case(root: Path, case: Path, alignment: Path) -> Path:
    if alignment.resolve().parent != (case / "alignments").resolve():
        raise ValueError("Alignment must belong to this case.")
    config = json.loads((root / "config/features.json").read_text())
    (candidates, evidence, summary), checked, audit = _inputs(root, case, alignment, config)
    run = create_run_dir(case / "candidates")
    candidates.to_csv(run / "candidates.csv", index=False)
    write_json(run / "evidence.json", evidence)
    write_json(run / "summary.json", summary)
    write_json(run / "rules.json", config)
    files = ["candidates.csv", "evidence.json", "summary.json", "rules.json"]
    manifest = {
        "model_case_id": case.name,
        "alignment_id": alignment.name,
        "mission_sha256": checked["manifest"]["mission_sha256"],
        "alignment_audit_sha256": digest(alignment / "audit.json"),
        "model_original_sha256": checked["manifest"]["sources"]["primary_model"]["sha256"],
        "feature_rules_sha256": canonical_hash(config),
        "artifacts_sha256": {name: digest(run / name) for name in files},
        "forecast_issue_time": audit["sources"]["model"]["forecast_issue_time"],
        "access_and_navigation_verified": False,
        "independent_field_validation_established": False,
        "environment": environment(root),
    }
    write_json(run / "manifest.json", manifest)
    return run


def verify_candidate_case(root: Path, case: Path, run: Path) -> dict:
    if run.resolve().parent != (case / "candidates").resolve():
        raise ValueError("Candidate run must belong to this case.")
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["model_case_id"] != case.name:
        raise ValueError("Candidate run belongs to a different case.")
    alignment_id = manifest["alignment_id"]
    if Path(alignment_id).name != alignment_id:
        raise ValueError("Invalid alignment identifier.")
    alignment = case / "alignments" / alignment_id
    if digest(alignment / "audit.json") != manifest["alignment_audit_sha256"]:
        raise ValueError("Alignment audit changed.")
    for name, sha in manifest["artifacts_sha256"].items():
        if Path(name).name != name or digest(run / name) != sha:
            raise ValueError("Candidate artifact is missing or altered.")
    config = json.loads((run / "rules.json").read_text())
    if canonical_hash(config) != manifest["feature_rules_sha256"]:
        raise ValueError("Candidate feature rules changed.")
    (expected, evidence, summary), checked, _ = _inputs(root, case, alignment, config)
    if checked["manifest"]["mission_sha256"] != manifest["mission_sha256"]:
        raise ValueError("Candidate mission changed.")
    if checked["manifest"]["sources"]["primary_model"]["sha256"] != manifest["model_original_sha256"]:
        raise ValueError("Model source changed.")
    # Use the same CSV round-trip for stable dtype inference and numeric precision.
    expected = pd.read_csv(StringIO(expected.to_csv(index=False)))
    actual = pd.read_csv(run / "candidates.csv")
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, atol=1e-10, rtol=1e-10)
    if canonical_hash(evidence) != canonical_hash(json.loads((run / "evidence.json").read_text())):
        raise ValueError("Site evidence differs from the verified source.")
    if canonical_hash(summary) != canonical_hash(json.loads((run / "summary.json").read_text())):
        raise ValueError("Candidate summary differs from the verified source.")
    return {"manifest": manifest, "summary": summary}
