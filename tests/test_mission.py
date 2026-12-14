import copy, json
from pathlib import Path
import pytest
from pydantic import ValidationError
from coastaction.mission import Mission, load_mission
from coastaction.mission import reconcile_edits
ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def data(): return json.loads((ROOT/"config/mission.json").read_text())

def test_default_round_trip(data):
    m=Mission.model_validate(data)
    assert Mission.model_validate_json(m.model_dump_json())==m
    assert m.constraints.remaining_capacity==4

@pytest.mark.parametrize("path,value",[
    (("region","west"),30),(("region","north"),-91),(("region","east"),float("nan")),
    (("window","start"),"2026-08-17T00:00:00Z"),(("window","start"),"2026-08-15T00:00:00"),
    (("window","start"),"2026-08-15T03:00:00Z"),(("depth","source_depth_m"),5),
    (("depth","target_m"),2),(("constraints","sample_capacity"),2.5),
    (("constraints","sample_capacity"),True),(("comparison","percentile"),100),
    (("constraints","required_site_ids"),["S1","S1"]),
    (("constraints","travel_limit_km"),10),
])
def test_invalid_settings_rejected(data,path,value):
    data[path[0]][path[1]]=value
    with pytest.raises(ValidationError): Mission.model_validate(data)

def test_exclusion_conflict(data):
    data["constraints"].update(required_site_ids=["S1"],excluded_site_ids=["S1"])
    with pytest.raises(ValidationError,match="excluded"): Mission.model_validate(data)

def test_capacity_counts_union_not_double(data):
    data["constraints"].update(required_site_ids=["S1","S2"],completed_site_ids=["S1"],sample_capacity=2)
    assert Mission.model_validate(data).constraints.remaining_capacity==1
    data["constraints"]["required_site_ids"]=["S1","S2","S3"]
    with pytest.raises(ValidationError,match="exceed"): Mission.model_validate(data)

def test_unknown_secret_field_rejected(data):
    data["password"]="not-a-real-secret"
    with pytest.raises(ValidationError): Mission.model_validate(data)

def test_confirmation_requires_basis(data):
    data["settings_status"]["region"]={"state":"confirmed","basis":"   "}
    with pytest.raises(ValidationError): Mission.model_validate(data)

def test_daily_comparison_cannot_silently_pool_days(data):
    data["window"]["end_exclusive"]="2026-08-18T00:00:00Z"
    with pytest.raises(ValidationError,match="one UTC day"): Mission.model_validate(data)

def test_completed_required_visits_do_not_reserve_twice(data):
    data["constraints"].update(required_site_ids=["S1","S2"],completed_site_ids=["S1","S3"])
    m=Mission.model_validate(data)
    assert m.constraints.outstanding_required_site_ids==["S2"]
    assert m.constraints.remaining_capacity==2 and m.constraints.discretionary_capacity==1
    assert "1 discretionary" in m.decision_example

@pytest.mark.parametrize("changes", [{"required_site_ids":["S1"]}, {"excluded_site_ids":["S2"]},
                                     {"completed_site_ids":["S3"]}, {"travel_limit_km":20,"travel_basis":"Operator briefing"}])
def test_access_edits_invalidate_confirmation(data,changes):
    data["settings_status"]["site_access"]={"state":"confirmed","basis":"Earlier operator review"}
    draft=copy.deepcopy(data);draft["constraints"].update(changes)
    assert reconcile_edits(data,draft).settings_status["site_access"].state=="proposed"

def test_region_edit_clears_old_source_depth(data):
    data["depth"]["source_depth_m"]=0.5
    draft=copy.deepcopy(data);draft["region"]["west"]=24.9
    assert reconcile_edits(data,draft).depth.source_depth_m is None

def test_expected_output_does_not_keep_old_capacity(data):
    draft=copy.deepcopy(data);draft["constraints"]["sample_capacity"]=6
    m=reconcile_edits(data,draft)
    assert "6 total visits" in m.decision_example
    assert "Four" not in m.expected_output

def test_fully_used_budget_does_not_suggest_another_visit(data):
    data["constraints"].update(sample_capacity=2,required_site_ids=["S1"],completed_site_ids=["S1","S2"])
    m=Mission.model_validate(data)
    assert m.constraints.remaining_capacity==m.constraints.discretionary_capacity==0
    assert "0 discretionary" in m.decision_example

def test_source_depth_is_re_resolved_when_sampling_range_changes(data):
    data["depth"]["source_depth_m"]=0.5
    draft=copy.deepcopy(data)
    draft["depth"].update(target_m=2,minimum_m=1,maximum_m=3)
    m=reconcile_edits(data,draft)
    assert m.depth.source_depth_m is None and m.depth.target_m==2

def test_export_scope_uses_current_constraints_and_assumptions(data):
    from coastaction.exports.scope import scope_markdown
    data["constraints"].update(sample_capacity=6,required_site_ids=["S1","S2"],completed_site_ids=["S1"])
    text=scope_markdown(Mission.model_validate(data))
    assert "6 total visits; 5 remain; 1 still required; 4 discretionary" in text
    assert "Source depth: unresolved" in text and "Region (proposed)" in text
