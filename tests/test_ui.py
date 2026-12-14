from pathlib import Path
import json, shutil
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]

def app(tmp_path):
    for folder in ("config","project_notes"):
        shutil.copytree(ROOT/folder,tmp_path/folder,dirs_exist_ok=True)
    shutil.copy2(ROOT/"requirements.lock",tmp_path/"requirements.lock")
    return AppTest.from_string(f"from pathlib import Path\nfrom coastaction.ui.app import render\nrender(Path({str(tmp_path)!r}))",default_timeout=30).run()

def test_app_starts_and_saves(tmp_path):
    a=app(tmp_path)
    assert not a.exception
    a.button(key="save_mission").click().run()
    assert not a.exception
    assert any("Mission saved" in s.value for s in a.success)

def test_conflict_disables_save_then_recovers(tmp_path):
    a=app(tmp_path)
    a.text_input(key="required").input("S1")
    a.text_input(key="excluded").input("S1").run()
    assert not a.exception and a.button(key="save_mission").disabled
    assert any("excluded" in e.value for e in a.error)
    a.text_input(key="excluded").input("").run()
    assert not a.button(key="save_mission").disabled

def test_edits_invalidate_saved_status(tmp_path):
    a=app(tmp_path)
    a.button(key="save_mission").click().run()
    a.number_input(key="capacity").set_value(3).run()
    assert not a.exception
    assert not any("Mission saved" in s.value for s in a.success)
    assert any("Unsaved changes" in s.value for s in a.caption)

def test_read_check_interaction(tmp_path):
    a=app(tmp_path)
    a.button(key="read_check").click().run()
    assert not a.exception
    assert any("Read check passed" in s.value for s in a.success)
    assert any("Synthetic" in s.value for s in a.warning)

def test_save_edit_and_reopen_round_trip(tmp_path):
    a=app(tmp_path)
    a.number_input(key="capacity").set_value(6).run()
    a.text_input(key="required").input("ST01, ST02").run()
    a.text_input(key="completed").input("ST01").run()
    a.button(key="save_mission").click().run()
    a.number_input(key="capacity").set_value(9).run()
    a.button(key="reopen_mission").click().run()
    assert not a.exception
    assert a.number_input(key="capacity").value==6
    assert a.text_input(key="required").value=="ST01, ST02"
    metrics={m.label:m.value for m in a.metric}
    assert metrics["STILL REQUIRED"]=="1" and metrics["DISCRETIONARY"]=="4"

def test_confirmation_survives_rerun_then_resets_after_change(tmp_path):
    a=app(tmp_path)
    a.selectbox(key="review_setting").select("window").run()
    a.selectbox(key="review_state").select("confirmed").run()
    a.text_area(key="review_basis").input("Software test review only; not a real source.").run()
    a.button(key="apply_review").click().run()
    assert not a.exception
    a.button(key="save_mission").click().run()
    saved=json.loads(next(tmp_path.glob("runs/*/mission.json")).read_text())
    assert saved["settings_status"]["window"]["state"]=="confirmed"
    from datetime import date
    a.date_input(key="start_day").set_value(date(2026,8,16)).run()
    assert any("Window · proposed" in m.value for m in a.markdown)

def test_blank_review_cannot_confirm(tmp_path):
    a=app(tmp_path)
    a.selectbox(key="review_state").select("confirmed").run()
    a.button(key="apply_review").click().run()
    assert not a.exception and any("review basis" in e.value for e in a.error)

def test_evidence_form_validates_and_persists(tmp_path):
    a=app(tmp_path)
    a.button(key="save_evidence").click().run()
    assert a.error and not list(tmp_path.glob("runs/*/evidence.json"))
    a.text_input(key="evidence_topic").input("Software test fixture")
    a.text_input(key="evidence_source").input("Simulated input for a UI test, not real feedback")
    a.text_area(key="evidence_summary").input("Synthetic test of the feedback entry workflow, with no scientific or practitioner evidence.")
    a.text_area(key="evidence_change").input("Verify only that the form saves and reopens.")
    a.checkbox(key="evidence_actual").check()
    a.button(key="save_evidence").click().run()
    assert not a.exception and any("Evidence record saved" in s.value for s in a.success)
    assert len(list(tmp_path.glob("runs/*/evidence.json")))==1
    a=app(tmp_path)
    assert any("1 received-evidence records" in c.value for c in a.caption)

def test_ocean_data_is_honest_when_no_real_case_exists(tmp_path):
    a=app(tmp_path)
    assert not a.exception
    assert any("04–07" in tab.label for tab in a.tabs)
    assert any("No real subset has been verified" in w.value for w in a.warning)
    assert not a.button(key="save_mission").disabled

def test_cached_data_display_rechecks_real_source_contract(tmp_path):
    # This test transport creates explicitly synthetic data in pytest's temp dir.
    from test_ocean_data import fake_subset
    from coastaction.data.acquire import acquire_case
    from coastaction.mission import load_mission
    a=app(tmp_path)
    inv=json.loads((tmp_path/"config/sources.json").read_text())
    run=acquire_case(tmp_path,load_mission(tmp_path/"config/mission.json"),inv,subset=fake_subset(inv,[]))
    a=app(tmp_path)
    a.button(key="verify_cached_case").click().run()
    assert not a.exception and any("Cached replay verified" in s.value for s in a.success)
    report=json.loads((run/"sources_manifest.json").read_text())
    with (tmp_path/report["sources"]["satellite_context"]["processed_path"]).open("ab") as f:f.write(b"tamper")
    a.run()
    assert not a.exception and any("Cached replay rejected" in e.value for e in a.error)
