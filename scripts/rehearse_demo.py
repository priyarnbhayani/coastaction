"""Exercise the exact cached demo twice, offline, in fresh app sessions.

This is an automated interaction check, not a presenter rehearsal or a video.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import sys
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

def blocked(*args,**kwargs):
    raise AssertionError("Unexpected network connection in cached demo")

def exercise(number):
    code=f"from pathlib import Path\nfrom coastaction.ui.workspace import render\nrender(Path({str(ROOT)!r}))"
    app=AppTest.from_string(code,default_timeout=90).run()
    def healthy():
        if app.exception:raise AssertionError(str(app.exception))
    healthy()
    if any(b.key=="open_coastaction" for b in app.button):
        app.button(key="open_coastaction").click().run();healthy()
    assert [t.label for t in app.tabs]==["Plan","Evidence","Results"]
    if app.radio(key="plan_objective").value!="Explore chlorophyll":
        app.radio(key="plan_objective").set_value("Explore chlorophyll").run();healthy()
    original=app.selectbox(key="selected_plan_site")
    original_options=list(original.options)
    assert len(original_options)==4
    assert any("saved data snapshot" in x.value.lower() for x in app.info)
    assert any("Benchmark of the saved demonstration" in x.label for x in app.expander)
    app.number_input(key="plan_capacity").set_value(3).run();healthy()
    assert len(app.selectbox(key="selected_plan_site").options)==3
    app.number_input(key="plan_capacity").set_value(4).run();healthy()
    assert list(app.selectbox(key="selected_plan_site").options)==original_options
    app.button(key="simulate_samples").click().run();healthy()
    assert any("Simulation only" in x.value for x in app.warning)
    next(r for r in app.radio if r.label=="Plan version").set_value("Updated plan · simulation").run();healthy()
    updated=list(app.selectbox(key="selected_plan_site").options)
    assert len(updated)==4
    assert any("Simulated update" in x.value for x in app.info)
    # Editing the budget makes the saved update stale rather than silently applying it.
    app.number_input(key="plan_capacity").set_value(3).run();healthy()
    assert any("settings changed" in x.value.lower() for x in app.info)
    selected=app.selectbox(key="selected_plan_site").value
    app.multiselect(key="plan_excluded").select(selected).run();healthy()
    app.multiselect(key="plan_required").select(selected).run();healthy()
    assert any("cannot also be excluded" in x.value for x in app.error)
    return {"session":number,"status":"passed","original_site_labels":original_options,
            "updated_site_labels":updated,"checked":["three views","four-site plan","budget change and restoration",
                "labelled simulation","changed update","stale update after change","required/excluded conflict"],
            "network":"socket connections blocked","screen_recording":"not_created",
            "presenter_timing":"not_measured"}

with patch.object(socket.socket,"connect",blocked),patch.object(socket,"create_connection",blocked):
    results=[exercise(1),exercise(2)]
assert results[0]["original_site_labels"]==results[1]["original_site_labels"]
assert results[0]["updated_site_labels"]==results[1]["updated_site_labels"]
output=ROOT/"runs"/"demo_rehearsals"/"automated_rehearsal.json"
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps({"created_at_utc":datetime.now(timezone.utc).isoformat(),
    "kind":"two fresh automated UI sessions; no video or human presenter", "sessions":results},indent=2)+"\n",encoding="utf-8")
print(f"Two automated offline sessions passed: {output}")
