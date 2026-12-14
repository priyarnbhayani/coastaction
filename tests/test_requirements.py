"""Guard evidence boundaries, not the wording of project notes."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def test_unconfirmed_timezone_has_no_machine_timestamp():
    data=json.loads((ROOT/"project_notes/event_checklist.json").read_text())
    if data["timezone_status"]=="unconfirmed":
        assert data["timezone"] is None
        assert data["final_submission"]["timezone"] is None
        assert data["final_submission"]["utc_timestamp"] is None

def test_official_rubric_is_not_assigned_invented_weights():
    data=json.loads((ROOT/"project_notes/judging_readiness.json").read_text())
    assert len(data["criteria"])==4
    assert data["official_weights"] is None and data["official_scoring_scale"] is None

def test_no_interviews_cannot_be_presented_as_validated():
    data=json.loads((ROOT/"project_notes/practitioner_notes.json").read_text())
    if not data["interviews"]: assert data["status"]=="unvalidated"
