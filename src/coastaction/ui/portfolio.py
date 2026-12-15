"""Offline tour of archived grid evidence using the original planning engine."""
import json
import pandas as pd
import streamlit as st

from coastaction.mission import load_mission
from coastaction.planning.engine import compare_methods
from coastaction.exports.handover import reason_text
from coastaction.ui.workspace import _model_map, _summary_table

REGIONS = ["Kattegat", "Skagerrak", "Landskrona", "Helsinki"]


def load_case(root, region):
    path = root / "demo" / region.lower()
    mission = load_mission(path / "mission.json")
    frame = pd.read_csv(path / "candidates.csv")
    return mission, frame


def plan_case(root, mission, frame, difference, visits):
    config = json.loads((root / "config/planner.json").read_text())
    config["priority_objective"] = "source_difference" if difference else "chlorophyll"
    mission = mission.model_copy(deep=True)
    mission.constraints.sample_capacity = visits
    return compare_methods(frame, mission, config)


def render_demo(root):
    st.set_page_config(page_title="CoastAction | Sampling priorities", layout="wide")
    st.html("""<style>
    [data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:4.5rem}
    h1,h2,h3{letter-spacing:-.03em}
    .ocean{background:#07394c;color:white;border-radius:16px;padding:22px 28px}
    .ocean strong{color:#8ce4d9;font-size:13px;letter-spacing:1.6px}
    .ocean h1{color:white;font-size:clamp(23px,3vw,34px);padding:8px 0}
    [data-testid="stMetric"]{padding:10px 16px;background:white;border-radius:10px}
    </style>""")
    with st.sidebar:
        st.header("CoastAction")
        st.caption("COPERNICUS MARINE  /  SAVED CASES")
        region = st.selectbox("Study area", REGIONS)
        mission, frame = load_case(root, region)
        matches = int((frame.satellite_comparison_status == "matched_context_only").sum())
        objectives = ["Source disagreement", "High chlorophyll"] if matches else ["High chlorophyll"]
        difference = st.radio("Prioritise", objectives) == "Source disagreement"
        visits = st.slider("Sampling visits", 3, 5, 4)
        st.write("**Site spacing**  ·  2 km minimum")
        st.write("**Coverage radius**  ·  2 km")
        st.caption("Signal weight 65% · New coverage 35%")
        if not matches:
            st.info("No same-day satellite comparison. Only model values are available.")
        st.divider()
        st.caption("Research demonstration. Site access, travel and operational feasibility require separate review.")

    plans = plan_case(root, mission, frame, difference, visits)
    plan = plans["balanced"]
    if plan["status"] != "complete":
        st.warning("No complete balanced plan. Reduce the visit budget or change objective.")
        return
    total = int(frame.model_valid.sum())
    covered = sum(c["incremental_coverage_cells"] for c in plan["choices"])
    subtitle = ("Find places where model and satellite estimates differ." if difference
                else "Explore high model estimates while covering more of the study grid.")
    st.html(f"""<div class="ocean"><strong>{region.upper()} &nbsp; / &nbsp; {mission.window.start:%d %b %Y} UTC</strong>
        <h1>Where should we sample next?</h1>{subtitle}</div>""")
    a,b,c = st.columns(3)
    a.metric("Valid model cells", total)
    b.metric("Satellite matches", matches)
    c.metric("Grid coverage", f"{covered/total:.1%}")
    layers = ["Difference", "Model", "Satellite"] if matches else ["Model"]
    layer = st.radio("Map layer", layers, index=0 if difference or not matches else 1,
                     horizontal=True, key=f"{region}-{difference}")
    st.plotly_chart(_model_map(frame, plan, layer.lower(), root=root), width="stretch")
    st.caption(f"{covered} of {total} valid cell centres within 2 km of a selected site. "
               "Blank cells lack usable values for the displayed layer. Concentrations in µg/L.")
    st.subheader("Compare sampling strategies")
    st.dataframe(pd.DataFrame(_summary_table(plans)), hide_index=True, width="stretch")
    st.write("Grid coverage measures nearby cells. Mean distance describes the whole region. "
             "A plan can improve one and worsen the other.")
    if difference:
        st.caption("All methods choose from matched cells. The high-chlorophyll baseline still ranks model values. "
                   "Disagreement alone cannot identify the more accurate source.")
    st.subheader("Suggested visits")
    sites = pd.DataFrame([{"Site": row["order"], "Latitude": row["latitude"], "Longitude": row["longitude"],
                           "Model (µg/L)": row["model_chlorophyll_ug_l"],
                           "New cells": row["incremental_coverage_cells"], "Reason": reason_text(row)}
                          for row in plan["choices"]])
    st.dataframe(sites, hide_index=True, width="stretch")
    st.download_button("Download suggested sites", sites.to_csv(index=False),
                       f"{region}-{objectives[0] if difference else 'chlorophyll'}-{visits}.csv", "text/csv")
    st.caption("Generated using E.U. Copernicus Marine Service Information. Coastline from Natural Earth. "
               "See README for data sources, methods and limitations.")
