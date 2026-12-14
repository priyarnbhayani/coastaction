"""Candidate evidence and frozen benchmark display."""
import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from coastaction.evidence.features import incremental_coverage
from coastaction.ui.verified import dependency_signature,cached_candidates,cached_evaluation
from coastaction.mission import load_mission


def render_candidates(root: Path):
    st.subheader("Explore candidate evidence")
    case_files = sorted((root / "runs/data_cases").glob("*/sources_manifest.json"), reverse=True)
    if not case_files:
        st.info("Import and align a model case before building candidate evidence.")
        return
    cases = [p.parent for p in case_files]
    case = Path(st.selectbox("Source case", [str(p) for p in cases],
                             format_func=lambda p: Path(p).name, key="candidate_source_case"))
    runs = sorted((case / "candidates").glob("*/manifest.json"), reverse=True)
    if not runs:
        st.info("No candidate table for this case yet. Run scripts/build_evidence.py with its case and alignment paths.")
        return
    run = runs[0].parent
    try:
        signature = dependency_signature(root,case)
        checked = cached_candidates(str(root),str(case),str(run),signature)
        summary = checked["summary"]
        mission = load_mission(case / "mission.json")
        df = pd.read_csv(run / "candidates.csv")
        evidence = {x["site_id"]:x for x in json.loads((run / "evidence.json").read_text())}
        a,b,c = st.columns(3)
        a.metric("MODEL-SCREEN CANDIDATES",summary["eligible_model_cells"])
        b.metric("ELEVATED MODEL CELLS",summary["elevated_model_cells"])
        c.metric("RELATIVE THRESHOLD",f"{summary['threshold_ug_l']:.2f} µg/L")
        st.caption(f"Model values valid {mission.window.start:%d %B %Y} UTC ({mission.window.mode.replace('_',' ')}). Elevated means strictly above the within-area {mission.comparison.percentile:g}th percentile; it is not a long-term anomaly or bloom diagnosis.")
        st.warning("These are possible model-grid locations, not selected or safe sampling sites. Access, navigation, practitioner needs and independent field validation remain unverified.")
        water = df.loc[df.model_valid].copy()
        fig = go.Figure(go.Scatter(x=water.longitude,y=water.latitude,mode="markers",
            marker={"color":water.chlorophyll_ug_l,"colorscale":"Viridis","size":8,
                    "colorbar":{"title":"µg/L"}},customdata=water[["site_id","within_area_percentile_rank"]],
            hovertemplate="Site %{customdata[0]}<br>Longitude %{x:.5f}°<br>Latitude %{y:.5f}°<br>Rank %{customdata[1]:.1f}<extra></extra>"))
        fig.update_layout(title="Valid model-grid cells",xaxis_title="Longitude (°E)",
                          yaxis_title="Latitude (°N)",height=430,margin={"t":55,"b":40})
        st.plotly_chart(fig,width="stretch",key="candidate_grid")
        choices = df.sort_values("site_id").site_id.tolist()
        selected = st.selectbox("Inspect one cell", choices, key="candidate_inspect")
        st.json(evidence[selected],expanded=False)
        with st.expander("Incremental geographic coverage"):
            st.write(f"Choose cells already visited or being considered. The table counts the remaining model-cell centres each possible location could cover within {summary['coverage_radius_m']/1000:g} km. This is a grid-coverage proxy, not travel or water access.")
            completed = df.loc[df.completed & df.model_valid,"site_id"].tolist()
            optional = [s for s in water.site_id if s not in completed]
            selected_ids = completed + st.multiselect("Cells to count as already covered",optional,key="coverage_selected")
            coverage = incremental_coverage(df,selected_ids,summary["coverage_radius_m"])
            eligible = df.loc[df.eligible_model_screen,["site_id","chlorophyll_ug_l"]]
            st.dataframe(eligible.merge(coverage,on="site_id").sort_values("incremental_coverage_cells",ascending=False),
                         hide_index=True,width="stretch")
        with st.expander("Download candidate evidence"):
            st.download_button("Candidate table (CSV)",(run/"candidates.csv").read_bytes(),
                               file_name="coastaction_candidates.csv",mime="text/csv",key="candidates_download")
            st.download_button("Site evidence (JSON)",(run/"evidence.json").read_bytes(),
                               file_name="coastaction_site_evidence.json",mime="application/json",key="site_evidence_download")
            st.download_button("Candidate summary (JSON)",(run/"summary.json").read_bytes(),
                               file_name="coastaction_candidate_summary.json",mime="application/json",key="candidate_summary_download")
    except (OSError,ValueError,KeyError,AssertionError) as exc:
        st.error(f"Candidate evidence could not be verified: {exc}")
        return
    st.divider()
    st.subheader("Frozen evaluation setup")
    evaluations = sorted((case/"evaluations").glob("*/manifest.json"),reverse=True)
    if not evaluations:
        st.info("Run scripts/freeze_evaluation.py to save a reproducible benchmark before tuning a planner.")
        return
    try:
        evaluation = evaluations[0].parent
        checked = cached_evaluation(str(root),str(case),str(evaluation),signature)
        results = checked["results"]
        st.success("Benchmark rules and cases are frozen; the baseline and checks reproduce.")
        st.caption(f"Spatial split: {checked['split_counts'].get('development',0)} development cells and {checked['split_counts'].get('held_out',0)} held-out cells. These share one model day and a common reference percentile, so they do not establish independent accuracy.")
        st.write("The baseline uses the same visit budget and spacing, spreading sites by distance. It is a comparison for a future planner, not a recommended route.")
        st.json(results["case_checks"],expanded=False)
        st.warning("No independent field accuracy or demonstrated sampling benefit can be reported yet. Source disagreement and impossible constraints above are synthetic tests.")
        st.download_button("Evaluation protocol", (evaluation/"protocol.json").read_bytes(),
                           file_name="coastaction_evaluation_protocol.json",mime="application/json",key="eval_protocol_download")
        st.download_button("Evaluation cases", (evaluation/"cases.json").read_bytes(),
                           file_name="coastaction_evaluation_cases.json",mime="application/json",key="eval_cases_download")
        st.download_button("Development and held-out split", (evaluation/"split_manifest.csv").read_bytes(),
                           file_name="coastaction_evaluation_split.csv",mime="text/csv",key="eval_split_download")
    except (OSError,ValueError,KeyError,AssertionError) as exc:
        st.error(f"Frozen evaluation could not be verified: {exc}")
