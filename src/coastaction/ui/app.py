from pathlib import Path
from datetime import datetime, date, time, timezone, timedelta
import hashlib, json, tempfile
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError
from coastaction.mission import Mission, load_mission, parse_site_ids, reconcile_edits
from coastaction.data.local import read_local_netcdf
from coastaction.quality.checks import inspect_chlorophyll
from coastaction.check_project import check_project
from coastaction.exports.records import canonical_hash, create_run_dir, write_json, environment
from coastaction.ui.requirements import render_evidence
from coastaction.exports.scope import scope_markdown
from coastaction.ui.ocean_data import render_ocean_data
from coastaction.ui.candidates import render_candidates

CSS = """<style>
.block-container{max-width:1260px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3{letter-spacing:-.035em}h1{font-size:2.7rem!important}
[data-testid="stMetric"]{background:#fff;border:1px solid #e1e8eb;border-radius:12px;padding:14px 18px}
[data-testid="stMetricLabel"]{font-size:.8rem;color:#617784}
[data-testid="stMetricValue"]{font-size:1.65rem}
.eyebrow{font-size:.75rem;letter-spacing:.18em;font-weight:750;color:#087f8c;margin-bottom:8px}
.brand{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #dce6e9;padding-bottom:18px;margin-bottom:28px}
.brand b{font-size:1.25rem;letter-spacing:-.04em}.badge{font-size:.73rem;border:1px solid #d9e6e7;border-radius:20px;padding:5px 12px;color:#55727d}
.quiet{color:#617784;font-size:.94rem}.rule{border-left:3px solid #087f8c;padding:12px 18px;background:#eaf4f4;border-radius:0 8px 8px 0;margin:12px 0}
button[kind="primary"]{border-radius:8px}
</style>"""

def hydrate(m: Mission):
    data = m.model_dump(mode="json")
    st.session_state["mission_base"] = data
    values = {"name":m.name, "region_name":m.region.name, "west":m.region.west, "east":m.region.east,
              "south":m.region.south, "north":m.region.north, "start_day":m.window.start.date(),
              "target_depth":m.depth.target_m, "min_depth":m.depth.minimum_m, "max_depth":m.depth.maximum_m,
              "capacity":m.constraints.sample_capacity, "spacing":m.constraints.minimum_spacing_m,
              "required":", ".join(m.constraints.required_site_ids), "excluded":", ".join(m.constraints.excluded_site_ids),
              "completed":", ".join(m.constraints.completed_site_ids), "percentile":m.comparison.percentile,
              "travel_enabled":m.constraints.travel_limit_km is not None,
              "travel_limit":m.constraints.travel_limit_km or 10.0, "travel_basis":m.constraints.travel_basis or ""}
    for k,v in values.items(): st.session_state[k] = v
    st.session_state.pop("saved_hash", None)

def assemble():
    s=st.session_state
    data=json.loads(json.dumps(s["mission_base"]))
    data.update(name=s["name"], region={"name":s["region_name"],"west":s["west"],"east":s["east"],"south":s["south"],"north":s["north"],"crs":"EPSG:4326"})
    data["window"].update(start=datetime.combine(s["start_day"],time.min,tzinfo=timezone.utc).isoformat().replace("+00:00","Z"),end_exclusive=datetime.combine(s["start_day"]+timedelta(days=1),time.min,tzinfo=timezone.utc).isoformat().replace("+00:00","Z"))
    data["depth"].update(target_m=s["target_depth"],minimum_m=s["min_depth"],maximum_m=s["max_depth"])
    data["comparison"]["percentile"]=s["percentile"]
    data["constraints"].update(sample_capacity=s["capacity"],minimum_spacing_m=s["spacing"],required_site_ids=parse_site_ids(s["required"]),excluded_site_ids=parse_site_ids(s["excluded"]),completed_site_ids=parse_site_ids(s["completed"]),travel_limit_km=s["travel_limit"] if s["travel_enabled"] else None,travel_basis=s["travel_basis"] if s["travel_enabled"] else None)
    return reconcile_edits(s["mission_base"], data)

def region_figure(mission):
    r=mission.region
    fig=go.Figure(go.Scattermap(lon=[r.west,r.east,r.east,r.west,r.west],lat=[r.south,r.south,r.north,r.north,r.south],mode="lines",fill="toself",fillcolor="rgba(8,127,140,0.14)",line={"color":"#087f8c","width":2},hoverinfo="skip"))
    span=max(r.east-r.west,r.north-r.south)
    zoom=max(1,min(11,8-np.log2(max(span,.01)/.5)))
    fig.update_layout(map={"style":"carto-positron","center":{"lon":(r.west+r.east)/2,"lat":(r.south+r.north)/2},"zoom":zoom},height=340,margin={"l":0,"r":0,"t":0,"b":0},showlegend=False)
    return fig

def show_errors(exc):
    for error in exc.errors(include_url=False,include_input=False):
        field=" / ".join(str(p) for p in error["loc"]) or "Mission"
        st.error(f"{field}: {error['msg']}")

def reopen_mission(path):
    try:
        hydrate(load_mission(Path(path)))
        st.session_state["reopen_notice"]="Saved mission reopened."
    except (OSError, ValidationError):
        st.session_state["reopen_notice"]="That mission could not be reopened. Check the file or import a valid JSON."

def review_setting():
    try:
        data=assemble().model_dump(mode="json")
        data["settings_status"][st.session_state["review_setting"]]={
            "state":st.session_state["review_state"],"basis":st.session_state["review_basis"]}
        mission=Mission.model_validate(data)
        # Widgets already hold the current values; only update the comparison baseline.
        st.session_state["mission_base"]=mission.model_dump(mode="json")
        st.session_state.pop("review_error",None)
    except ValidationError:
        st.session_state["review_error"]="Provide a review basis and resolve invalid mission settings first."

def saved_missions(root):
    entries=[]
    for path in sorted((root/"runs").glob("*/mission.json"),reverse=True):
        try:
            manifest=json.loads((path.parent/"manifest.json").read_text())
            if manifest.get("kind")=="mission_setup": entries.append(str(path))
        except (OSError,ValueError): continue
    return entries

def render(root: Path):
    st.set_page_config(page_title="CoastAction | Mission workspace",page_icon="🌊",layout="wide")
    st.markdown(CSS,unsafe_allow_html=True)
    st.markdown('<div class="brand"><b>≋ &nbsp; CoastAction</b><span class="badge">OCEAN DATA &nbsp; / &nbsp; v0.3</span></div>',unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">FROM OCEAN EVIDENCE TO FIELD DECISIONS</div>',unsafe_allow_html=True)
    st.title("Start with a clear mission.")
    st.markdown('<p class="quiet">Define the area, the investigation and the sampling resources. Keep every assumption visible.</p>',unsafe_allow_html=True)
    if "mission_base" not in st.session_state: hydrate(load_mission(root/"config/mission.json"))
    mission_tab,status_tab,data_tab,ocean_tab,candidates_tab=st.tabs(["01  Mission","02  Need & event","03  Project check","04–07  Ocean data","08–09  Candidates & tests"])
    with mission_tab:
        with st.expander("Open an existing mission"):
            saved=saved_missions(root)
            if saved:
                selected=st.selectbox("Saved missions",saved,format_func=lambda p:Path(p).parent.name,key="saved_mission_choice")
                st.button("Reopen saved mission",on_click=reopen_mission,args=(selected,),key="reopen_mission")
            if st.session_state.get("reopen_notice"): st.info(st.session_state["reopen_notice"])
            uploaded=st.file_uploader("Mission JSON",type=["json"],key="mission_upload")
            if uploaded:
                payload=uploaded.getvalue()
                checksum=hashlib.sha256(payload).hexdigest()
                if checksum!=st.session_state.get("loaded_upload"):
                    try:
                        hydrate(Mission.model_validate_json(payload))
                        st.session_state["loaded_upload"]=checksum
                        st.success("Mission loaded. All settings are available below.")
                    except ValidationError as e: show_errors(e)
        left,right=st.columns([1.13,1],gap="large")
        with left:
            st.subheader("Mission settings")
            st.text_input("Mission name",key="name")
            st.caption("Primary user · Coastal monitoring sampling coordinator")
            st.text_input("Study area",key="region_name")
            a,b=st.columns(2)
            with a:
                st.number_input("West longitude",min_value=-180.,max_value=180.,format="%.3f",key="west")
                st.number_input("South latitude",min_value=-90.,max_value=90.,format="%.3f",key="south")
            with b:
                st.number_input("East longitude",min_value=-180.,max_value=180.,format="%.3f",key="east")
                st.number_input("North latitude",min_value=-90.,max_value=90.,format="%.3f",key="north")
            st.date_input("Mission day (UTC)",key="start_day",min_value=min(date(1900,1,1),st.session_state["start_day"]),max_value=max(date(2100,12,31),st.session_state["start_day"]))
            st.caption("One UTC day per mission; the saved interval ends at midnight the following day.")
            a,b,c=st.columns(3)
            with a: st.number_input("Target depth (m)",min_value=0.,max_value=10000.,step=.1,key="target_depth")
            with b: st.number_input("Minimum depth (m)",min_value=0.,max_value=10000.,step=.1,key="min_depth")
            with c: st.number_input("Maximum depth (m)",min_value=0.,max_value=10000.,step=.1,key="max_depth")
            a,b=st.columns(2)
            with a: st.number_input("Sample capacity",min_value=1,max_value=100,step=1,key="capacity")
            with b: st.number_input("Minimum spacing (m)",min_value=0.,step=100.,key="spacing")
            with st.expander("Required sites, exclusions and travel"):
                st.text_input("Required site IDs",placeholder="e.g. ST01, ST04",key="required")
                st.text_input("Excluded site IDs",placeholder="e.g. ST09",key="excluded")
                st.text_input("Completed site IDs",key="completed")
                st.checkbox("A genuine travel limit is available",key="travel_enabled")
                if st.session_state["travel_enabled"]:
                    st.number_input("Travel limit (km)",min_value=.1,step=1.,key="travel_limit")
                    st.text_input("Travel limit source or reason",key="travel_basis")
                    st.caption("The limit is recorded. Route feasibility is not evaluated in this foundation build.")
            with st.expander("Chlorophyll comparison"):
                st.number_input("Within-area percentile",min_value=1.,max_value=99.,key="percentile")
                st.caption("Strictly above this percentile of valid model-water cells, before candidate exclusions. A relative daily comparison; not an ecological-status threshold.")
        mission=None
        try: mission=assemble()
        except ValidationError as e:
            with right:
                st.subheader("Resolve these settings")
                show_errors(e)
                st.caption("Saving is disabled until the mission is consistent.")
        if mission:
            with right:
                st.subheader("Your study area")
                st.plotly_chart(region_figure(mission),width="stretch",config={"displayModeBar":False},key="region_map")
                st.caption("Study boundary only · no sample sites selected · basemap needs internet")
                a,b,c=st.columns(3)
                a.metric("TOTAL VISITS",mission.constraints.sample_capacity)
                b.metric("STILL REQUIRED",len(mission.constraints.outstanding_required_site_ids))
                c.metric("DISCRETIONARY",mission.constraints.discretionary_capacity)
                st.caption(f"{mission.constraints.remaining_capacity} visits remain after completed visits. Required visits are included in this budget.")
                st.markdown('<div class="rule"><b>The decision</b><br>Where should additional chlorophyll samples be collected to characterise this coastal area?</div>',unsafe_allow_html=True)
                st.caption(f"Compare values strictly above the {mission.comparison.percentile:g}th within-area percentile at a target sampling depth of {mission.depth.target_m:g} m.")
                with st.expander("Explain this mission with an example"):
                    st.write(mission.decision_example)
                st.info("Mission setup is ready. Check source access and cached coverage in Ocean data. Site selection is a later stage.",icon="ℹ️")
                with st.expander("Confirmed settings and assumptions"):
                    for key,status in mission.settings_status.items():
                        st.markdown(f"**{key.replace('_',' ').title()} · {status.state}**")
                        st.caption(status.basis)
                    st.selectbox("Setting to review",list(mission.settings_status),key="review_setting")
                    st.selectbox("Review status",["proposed","confirmed"],key="review_state")
                    st.text_area("Review basis or source",key="review_basis",max_chars=500)
                    st.caption("Use confirmed only for settings actually checked with a source or operator. A later edit resets the affected confirmation.")
                    st.button("Apply setting review",on_click=review_setting,key="apply_review")
                    if st.session_state.get("review_error"): st.error(st.session_state["review_error"])
        st.divider()
        a,b,c=st.columns([1,1,2])
        current_hash=canonical_hash(mission.model_dump(mode="json")) if mission else None
        with a:
            if st.button("Save mission",type="primary",disabled=mission is None,key="save_mission",width="stretch"):
                try:
                    run=create_run_dir(root/"runs")
                    body=mission.model_dump(mode="json")
                    write_json(run/"mission.json",body)
                    with (run/"scope.md").open("x",encoding="utf-8") as scope:
                        scope.write(scope_markdown(mission))
                    write_json(run/"manifest.json",{"kind":"mission_setup","mission_sha256":current_hash,"data_status":mission.data_status,"environment":environment(root)})
                    st.session_state["saved_hash"]=current_hash
                    st.session_state["saved_run"]=run.name
                except OSError:
                    st.error("The mission could not be written. Use Download JSON and check folder permissions.")
        with b:
            st.download_button("Download JSON",data=mission.model_dump_json(indent=2) if mission else "",file_name="coastaction_mission.json",mime="application/json",disabled=mission is None,width="stretch")
            st.download_button("Download scope",data=scope_markdown(mission) if mission else "",file_name="coastaction_scope.md",mime="text/markdown",disabled=mission is None,width="stretch")
        with c:
            if st.session_state.get("saved_hash")==current_hash and mission:
                st.success("Mission saved. Reopen it from Open an existing mission, or download its JSON.")
            elif st.session_state.get("saved_hash"):
                st.caption("Unsaved changes · the current settings differ from your saved mission.")
    with ocean_tab:
        render_ocean_data(root,mission)
    with candidates_tab:
        render_candidates(root)
    with data_tab:
        st.subheader("Check the data-reading pipeline")
        st.write("Run a known-value NetCDF check or inspect a small local file. These checks validate the software wiring, not scientific accuracy.")
        st.caption("The offline check uses the included reference mission and a fixed synthetic fixture. It does not establish data coverage for your edited mission.")
        if st.button("Run offline read check",type="primary",key="read_check"):
            try:
                run=check_project(root)
                st.session_state["read_check_run"]=str(run)
            except Exception:
                st.error("The read check failed. A failure record was saved under runs; run scripts/check_project.py for details.")
        if st.session_state.get("read_check_run"):
            run=Path(st.session_state["read_check_run"])
            result=json.loads((run/"data_check.json").read_text())
            st.success("Read check passed: 15 valid values, 1 missing value, expected range 2-16 µg/L.")
            st.warning("Synthetic software fixture · not Copernicus data or field observations.")
            ds=read_local_netcdf(run/"synthetic_read_check.nc")
            fig=go.Figure(go.Heatmap(z=ds.chl.isel(time=0,depth=0).values,x=ds.longitude.values,y=ds.latitude.values,colorscale="Teal",colorbar={"title":"µg/L"},hoverongaps=False))
            fig.update_layout(title="Known-value read check",xaxis_title="Longitude",yaxis_title="Latitude",height=340,margin={"t":45,"b":45})
            st.plotly_chart(fig,width="stretch",key="smoke_chart")
            with st.expander("Run record"):
                st.json(json.loads((run/"manifest.json").read_text()))
        st.divider()
        file=st.file_uploader("Inspect a local NetCDF subset (up to 50 MB)",type=["nc","netcdf"],key="nc_upload")
        variable=st.text_input("Chlorophyll variable name",value="chl",key="variable_name")
        if st.button("Inspect file",disabled=file is None,key="inspect_file"):
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/"input.nc"; path.write_bytes(file.getvalue())
                    result=inspect_chlorophyll(read_local_netcdf(path),variable)
                st.json(result)
                st.caption("Provider quality flags, mission matching and source provenance still need their later-stage checks.")
            except Exception as e:
                st.error(f"File inspection failed ({type(e).__name__}). {str(e)[:250]}")
    with status_tab:
        st.subheader("Three steps. A runnable foundation.")
        st.warning("Pitch video: 3 minutes · Materials due Saturday 31 October, 08:30 · Confirm the organiser's timezone.")
        st.write("**01 · Mission setup** — validated inputs, assumption labels, save and reload.")
        st.write("**02 · Need and event requirements** — current evidence and outstanding confirmations.")
        requirements=json.loads((root/"project_notes/event_checklist.json").read_text())
        for item in requirements["requirements"]:
            with st.expander(f"{item['status'].upper()} · {item['item']}"):
                st.write(item["finding"])
                if item.get("source_document"):
                    st.caption(item["source_document"]+" · pages "+", ".join(map(str,item["source_pages"])))
                if item.get("source_url"): st.link_button("View source",item["source_url"])
        render_evidence(root)
        st.subheader("Prepare for the judging")
        rubric=json.loads((root/"project_notes/judging_readiness.json").read_text())
        st.caption(rubric["status_note"])
        for item in rubric["criteria"]:
            with st.expander(item["criterion"]):
                st.write("**What we should show:** "+item["evidence_to_prepare"])
                st.write("**Current position:** "+item["current_position"])
        st.write("**03 · Reproducible project** — separate modules, pinned dependencies, tests and immutable run records.")
        st.caption("Site selection, real Copernicus downloads and adaptive measurements are later build stages.")
