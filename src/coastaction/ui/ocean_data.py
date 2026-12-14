"""Visible source decisions and verified cached data; no automatic network calls."""
import json
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go
from coastaction.data.acquire import build_request
from coastaction.data.cache import case_file
from coastaction.data.local import read_local_netcdf
from coastaction.exports.records import canonical_hash
from coastaction.ui.verified import dependency_signature,cached_case,cached_alignment

def show_alignment(root: Path,case: Path,signature):
    audits=sorted((case/'alignments').glob('*/audit.json'),reverse=True)
    if not audits:return
    st.divider()
    st.subheader('Evidence check')
    try:
        audit=cached_alignment(str(audits[0].parent),str(case),signature)
        sat=audit['satellite_comparison'];field=audit['field_comparison']
        a,b,c=st.columns(3)
        a.metric('MODEL CELLS',sat['model_valid_cells'])
        b.metric('MATCHED SATELLITE CELLS',sat['comparable_cells'])
        c.metric('MATCHED FIELD RECORDS',field.get('matched_provisional') if field.get('matched_provisional') is not None else 'Not checked')
        satellite_day=sat['satellite_valid_time_utc'][:10] if sat.get('satellite_valid_time_utc') else 'not provided'
        st.caption(f"Model date: {sat['model_valid_time_utc'][:10]} · Satellite date: {satellite_day}")
        if field.get('time_range_utc'):
            st.caption(f"Field data dates: {field['time_range_utc'][0][:10]} to {field['time_range_utc'][1][:10]}")
        if sat['satellite_status']=='different_utc_day':st.warning('The satellite file is from a different day, so its values are not compared with this model forecast.')
        elif sat['satellite_status']=='no_comparable_cells':st.warning('No model cells have enough valid satellite pixels to compare.')
        if field.get('CPHL_records')==0:st.warning('The supplied field file has no CPHL chlorophyll-a measurements. Fluorescence remains a separate variable.')
        st.caption('A matching result is an evidence screen, not independent validation or a sampling recommendation.')
        with st.expander('Matching rules and full audit'):
            st.write('Same UTC day; field within 2 km of a valid model cell and within 0.5 m of the model layer. Satellite pixels are aggregated within each model-cell footprint; optical surface support is kept distinct from fixed-depth samples.')
            st.caption('The field audit records the nearest model-cell distance and time difference for each supplied observation.')
            st.json({'satellite':sat,'field':field},expanded=False)
            st.download_button('Download matching audit',json.dumps(audit,indent=2),file_name='coastaction_matching_audit.json',mime='application/json',key='alignment_audit_download')
            rows=audits[0].parent/'field_match_audit.csv'
            if rows.is_file():
                st.download_button('Download field matching details',rows.read_bytes(),file_name='field_matching_details.csv',mime='text/csv',key='alignment_rows_download')
    except (OSError,ValueError,KeyError,AssertionError) as exc:
        st.error(f'Evidence check could not be verified: {exc}')

def render_ocean_data(root: Path, mission):
    st.subheader("Resolve, download and check ocean data")
    inventory=json.loads((root/"config/sources.json").read_text())
    st.caption(f"Catalogue captured {inventory['resolved_at_utc']}. Exact source versions are fixed for reproducibility.")
    rows=[]
    for s in inventory["sources"]:
        rows.append({"Source":s["role"].replace("_"," ").title(),"Dataset":s["dataset_id"],"Version":s["version"],
                     "Variable":s["variable"],"Units":s["units"],"Part":s["part"]})
    st.dataframe(rows,hide_index=True,width="stretch")
    st.info("The Helsinki case is provisional. Catalogue coverage does not establish usable local data or matched field observations.")
    st.write("Model: the nearest allowed surface layer is about 0.502 m. Satellite: optical surface, without a fixed sampling depth. Field data: CPHL; fluorescence is kept separate.")
    if mission:
        with st.expander("Exact download requests for your current mission"):
            try:
                requests={s["role"]:build_request(mission,s) for s in inventory["sources"]}
                st.json(requests,expanded=False)
                st.download_button("Download request specifications",json.dumps(requests,indent=2),file_name="coastaction_requests.json",mime="application/json",key="requests_download")
            except ValueError as exc:st.error(str(exc))
    cases=sorted((root/"runs/data_cases").glob("*/sources_manifest.json"),reverse=True)
    if not cases:
        st.warning("No real subset has been verified in this project yet. Copernicus Marine login is required to finish retrieval.")
    with st.expander("Download a real case"):
        st.write("With Python 3.12 installed, run Download_CoastAction_Data.bat on Windows, or the command below on macOS/Linux. The official Toolbox prompts for your Copernicus account. Keep your password out of mission files.")
        st.code("bash download_coastaction_data.sh",language="bash")
        st.caption("The launcher uses config/mission.json. To use an edited mission, save it and pass --mission followed by its JSON path. A small model slice is checked before the regional download expands.")
        st.write("Successful runs create raw files, normalised data, exclusions, source records and an offline map. Reopen the app to select the cached case below.")
    if not cases:return
    selected=st.selectbox("Cached data runs",[str(p.parent) for p in cases],format_func=lambda p:Path(p).name,key="cached_case")
    if "opened_case" not in st.session_state:
        st.session_state["opened_case"]=selected
    if st.button("Verify and open cached case",key="verify_cached_case"):
        st.session_state["opened_case"]=selected
    if st.session_state.get("opened_case")!=selected:return
    try:
        signature=dependency_signature(root,Path(selected))
        checked=cached_case(str(root),selected,signature)
        report=checked["manifest"]
        if not checked["model_case_usable"]:
            st.warning("This run has no verified usable model case. Failed access does not mean zero observations.")
        else:
            st.success("Cached replay verified: raw and processed checksums match; normalised values match the source arrays.")
            if report.get('mode')=='forecast_snapshot':
                st.info("Forecast demonstration: the model is valid for the saved case date. Its issue time is unknown; independent field observations are not matched.")
        if mission and report["mission_sha256"]!=canonical_hash(mission.model_dump(mode="json")):
            st.warning("This cached run belongs to different mission settings. The display uses its saved mission.")
        for role,record in report["sources"].items():
            st.markdown(f"**{role.replace('_',' ').title()} · {record['status']}**")
            if role in checked["verified_sources"] and role!="field_observations" and record["qc"]["status"]=="usable":
                ds=read_local_netcdf(case_file(root,record["processed_path"],"data/processed"))
                values=ds.chlorophyll_ug_l.isel(time=0)
                if "depth" in values.dims:values=values.isel(depth=0)
                fig=go.Figure(go.Heatmap(z=values.values,x=values.longitude.values,y=values.latitude.values,colorscale="Viridis",hoverongaps=False,colorbar={"title":"µg/L"}))
                fig.update_layout(xaxis_title="Longitude (°E)",yaxis_title="Latitude (°N)",height=400)
                st.plotly_chart(fig,width="stretch",key=f"cached_{role}_map")
                st.caption("Cached model data · missing values stay blank · no sample sites selected")
            with st.expander(f"{role.replace('_',' ').title()} quality and provenance"):
                st.json(record,expanded=False)
        show_alignment(root,Path(selected),signature)
        st.warning("Independent field evaluation remains unvalidated. Field coverage and native quality metadata must be reviewed before making a performance claim.")
        st.download_button("Download sources manifest",json.dumps(report,indent=2),file_name="sources_manifest.json",mime="application/json",key="sources_manifest_download")
    except (OSError,ValueError,KeyError,AssertionError) as exc:
        st.error(f"Cached replay rejected: {exc}")
