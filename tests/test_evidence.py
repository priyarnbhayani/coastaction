from datetime import datetime, timedelta, timezone
import json
import pytest
from pydantic import ValidationError
from coastaction.requirements import EvidenceRecord, save_evidence, load_evidence
from coastaction.exports.records import canonical_hash

@pytest.fixture
def note():
    return dict(kind="practitioner_feedback",topic="Synthetic test fixture",
                source_reference="Software test only; no real interview",
                observed_on=datetime.now(timezone.utc).date(),
                summary="Simulated evidence-entry test, not practitioner feedback.",
                project_change="Check persistence and review state only.",actual_feedback_attested=True)

@pytest.mark.parametrize("change", [
    {"actual_feedback_attested":False}, {"source_reference":""}, {"review_state":"accepted"},
    {"observed_on":datetime.now(timezone.utc).date()+timedelta(days=1)},
])
def test_evidence_needs_real_source_and_review_basis(note,change):
    note.update(change)
    with pytest.raises(ValidationError): EvidenceRecord(**note)

def test_evidence_is_immutable_reloadable_and_not_automatic_validation(tmp_path,note):
    record=EvidenceRecord(**note)
    a=save_evidence(tmp_path,record);b=save_evidence(tmp_path,record)
    assert a!=b
    records,skipped=load_evidence(tmp_path)
    assert len(records)==2 and skipped==0
    manifest=json.loads((a/"manifest.json").read_text())
    assert manifest["record_sha256"]==canonical_hash(record.model_dump(mode="json"))
    assert "does not automatically" in manifest["effect"]

def test_corrupt_evidence_does_not_crash_status_panel(tmp_path):
    path=tmp_path/"runs/bad/evidence.json";path.parent.mkdir(parents=True);path.write_text('{}')
    records,skipped=load_evidence(tmp_path)
    assert records==[] and skipped==1
