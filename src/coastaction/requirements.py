"""Evidence capture for Step 02. Saving a note never establishes user validation."""
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal
from pydantic import Field, field_validator, model_validator
from coastaction.mission import StrictModel
from coastaction.exports.records import create_run_dir, write_json, canonical_hash

class EvidenceRecord(StrictModel):
    kind: Literal["practitioner_feedback", "organiser_clarification"]
    topic: str = Field(min_length=3, max_length=200)
    source_reference: str = Field(min_length=5, max_length=1000)
    observed_on: date
    summary: str = Field(min_length=20, max_length=6000)
    project_change: str = Field(min_length=10, max_length=3000)
    review_state: Literal["needs_review", "accepted", "rejected"] = "needs_review"
    review_basis: str = Field(default="", max_length=2000)
    actual_feedback_attested: Literal[True]

    @field_validator("observed_on")
    @classmethod
    def no_future_evidence(cls, value):
        if value > datetime.now(timezone.utc).date():
            raise ValueError("Record a conversation or source already received, not a future appointment.")
        return value

    @model_validator(mode="after")
    def basis_for_decision(self):
        if self.review_state != "needs_review" and not self.review_basis.strip():
            raise ValueError("Accepted or rejected evidence needs a review basis.")
        return self

def save_evidence(root: Path, record: EvidenceRecord) -> Path:
    run = create_run_dir(root / "runs")
    data = record.model_dump(mode="json")
    write_json(run / "evidence.json", data)
    write_json(run / "manifest.json", {
        "kind": "requirement_evidence", "created_at": datetime.now(timezone.utc).isoformat(),
        "record_sha256": canonical_hash(data),
        "effect": "Recorded for review; does not automatically validate user need or change official requirements.",
    })
    return run

def load_evidence(root: Path) -> tuple[list[tuple[Path, EvidenceRecord]], int]:
    records, skipped = [], 0
    for path in sorted((root / "runs").glob("*/evidence.json"), reverse=True):
        try:
            record = EvidenceRecord.model_validate_json(path.read_text(encoding="utf-8"))
            records.append((path, record))
        except (OSError, ValueError):
            skipped += 1
    return records, skipped
