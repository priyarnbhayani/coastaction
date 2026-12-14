"""A compact, single-result sampling workspace."""
from io import BytesIO
from pathlib import Path
from datetime import datetime,timezone
import json,tempfile,shutil,math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError
from coastaction.exports.records import canonical_hash,digest
from coastaction.exports.handover import (make_handover,reason_text,sites_csv,handover_zip,
                                         collect_handover_inputs,compare_plan_summaries)
from coastaction.exports.brief import render_brief
from coastaction.mission import Mission,load_mission
from coastaction.planning.engine import compare_methods
from coastaction.planning.exclusions import validate_rectangle,excluded_site_ids
from coastaction.planning.bathymetry import (load_grid, grid_covers_candidates, enrich_candidates,
                                            screen_settings, context_for_candidates)
from coastaction.planning.adaptive import REQUIRED_COLUMNS,validate_samples,update_plan
from coastaction.planning.replay import replay_archived_field
from coastaction.planning.user_runs import (save_interactive_plan,save_update_run,list_update_runs,load_update_run,
                                          update_context_signature,list_plan_runs,load_plan_run)
from coastaction.ui.verified import cached_evaluation,cached_environment,dependency_signature
from coastaction.data.user_case import import_user_case
from coastaction.evaluation.benchmark import verify_benchmark
from coastaction.ui.intro import render_intro
from coastaction.ui.motion import render_background,render_dolphin
from coastaction.ui.coastline import coastline_for
from coastaction.evidence.sample_review import archived_field_records,review_measurements
from coastaction.evidence.field_dates import available_field_dates
from coastaction.evaluation.multicase import compare_saved_cases
from coastaction.ui.next_steps import mission_next_steps


CSS="""<style>
[data-testid="stAppViewContainer"] {background:transparent !important; isolation:isolate;}
[data-testid="stMain"], .stApp {background:transparent !important;}
.coast-background-video {position:fixed; inset:0; width:100vw; height:100dvh; object-fit:cover;
 z-index:-2; pointer-events:none; filter:saturate(.85);}
.coast-background-tint {position:fixed; inset:0; z-index:-1; pointer-events:none; background:rgba(239,248,250,.87);}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stAppDeployButton"] {display:none !important;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,rgba(8,44,66,.96) 0%,rgba(13,64,84,.94) 100%); border-right:1px solid #245c6b;}
.block-container {max-width:1360px; padding-top:1.1rem; padding-bottom:4rem;}
h1,h2,h3,h4 {letter-spacing:-.035em;color:#10374c !important;}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {color:#f1ffff !important;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {color:#d7eef0;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {color:#e2f4f6 !important;}
[data-testid="stSidebar"] [data-testid="stCheckbox"] [data-testid="stMarkdownContainer"] p {color:#e2f4f6 !important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#bedde2 !important;opacity:1 !important;}
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] button {color:#cce8ea;}
[data-testid="stSidebar"] [data-testid="stExpander"] {background:rgba(255,255,255,.08);border:1px solid #396b79;}
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover,
[data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary {background:#254d5e !important;}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p {color:#e5f8f8;}
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {color:#c5e7e8;}
[data-testid="stSidebar"] [data-testid="stExpanderToggleIcon"] {color:#c5e7e8 !important;}
.coast-topline {display:flex;align-items:center;justify-content:space-between;gap:1rem;margin:0 0 .8rem;}
.coast-brand {font-size:1.35rem;font-weight:800;letter-spacing:-.045em;color:#063f57;}
.coast-topnote {font-size:.66rem;font-weight:750;letter-spacing:.14em;text-transform:uppercase;color:#285969;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {color:#345b6c !important;}
.coast-hero {position:relative;overflow:hidden;min-height:168px;padding:1.2rem 2rem;
 border-radius:18px;background:linear-gradient(90deg,rgba(3,30,47,.96) 0%,rgba(3,39,54,.84) 48%,rgba(3,39,54,.20) 100%),
 url("/app/static/ocean_hero.png") center 74% / cover no-repeat,#073247;
 box-shadow:0 16px 32px rgba(5,51,65,.14);}
.coast-hero-kicker {font-size:.69rem;font-weight:800;letter-spacing:.15em;text-transform:uppercase;color:#83e6db;margin:0 0 .45rem;}
.coast-hero h1 {font-size:clamp(2rem,3.25vw,2.8rem);line-height:1.05;letter-spacing:-.045em;color:#fff !important;margin:0 0 .45rem;padding:0;}
.coast-hero-copy {font-size:.99rem;line-height:1.42;color:#d6eff1;max-width:34rem;margin:0;}
.coast-hero-note {position:absolute;right:1rem;bottom:.65rem;font-size:.65rem;letter-spacing:.02em;color:#edfafa;
 background:rgba(3,28,42,.75);border-radius:5px;padding:.18rem .4rem;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#fff,#e9f8f4);border:1px solid #c5e5df;border-radius:14px;padding:12px;box-shadow:0 6px 16px rgba(14,76,90,.06);}
[data-testid="stMetricValue"] {font-size:1.55rem;color:#10374c;}
[data-testid="stExpander"] {border:1px solid #c9e5e1;border-radius:11px;background:rgba(248,253,251,.92);}
[data-testid="stTabs"] [role="tablist"] {gap:1.1rem;}
[data-testid="stTabs"] [role="tab"] {color:#365f6e;font-weight:700;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {color:#006272;}
button[kind="primary"] {border-radius:9px;background:#087f91;border-color:#087f91;}
.coast-footer {--dolphin-width:clamp(145px,13vw,205px); position:relative; height:205px;
 overflow:hidden; margin:2rem auto 0; isolation:isolate; pointer-events:none;}
.coast-dolphin-track {position:absolute; z-index:1; bottom:24px; width:var(--dolphin-width);
 left:calc(-1 * var(--dolphin-width)); animation:coast-travel 18s linear -2s infinite;}
.coast-dolphin {display:block; width:100%; height:auto; transform-origin:50% 58%;
 filter:brightness(1.10) saturate(.72) drop-shadow(0 5px 5px rgba(12,67,86,.15)); animation:coast-leap 3.6s ease-in-out -2s infinite;}
.coast-water {position:absolute; z-index:2; left:0; right:0; bottom:0; width:100%; height:55px;}
@keyframes coast-travel {from {left:calc(-1 * var(--dolphin-width));} to {left:100%;}}
@keyframes coast-leap {0%,100% {transform:translateY(15px) rotate(8deg);}
 25% {transform:translateY(-12px) rotate(-9deg);} 50% {transform:translateY(-38px) rotate(-2deg);}
 75% {transform:translateY(-12px) rotate(10deg);}}
@supports (width:1cqw) {
 [data-testid="stMain"] {container-type:inline-size;}
 .coast-footer {width:100cqw; left:calc(50% - 50cqw);}
}
@media (prefers-reduced-motion:reduce) {
 .coast-background-video {display:none;}
 .coast-dolphin-track {animation:none;left:calc(50% - var(--dolphin-width) / 2);}
 .coast-dolphin {animation:none;}
}
@media (max-width:700px) {
 .coast-topnote {display:none;}
 .coast-hero {padding:1.25rem;min-height:190px;background-position:center,70% 74%;}
 .coast-hero-copy {max-width:16rem;font-size:.9rem;}
}
</style>"""


def _case_options(root):
    out=[];seen=set()
    for manifest in sorted((root/"runs/data_cases").glob("*/sources_manifest.json"),reverse=True):
        case=manifest.parent
        evaluations=sorted((case/"evaluations").glob("*/manifest.json"),reverse=True)
        if evaluations:
            try:
                m=load_mission(case/"mission.json")
                identity=(m.region.name,m.region.west,m.region.east,m.region.south,m.region.north,m.window.start)
                if identity in seen:continue
                seen.add(identity)
                out.append((case,evaluations[0].parent,f"{m.region.name} · {m.window.start:%d %b %Y}"))
            except (OSError,ValueError,ValidationError):continue
    return sorted(out,key=lambda item:(0 if item[2].startswith('Kattegat,') else 1 if item[2].startswith('Skagerrak,') else 2))


def _coverage_circle(latitude,longitude,radius_m):
    """WGS84-style great-circle display of the planner's coverage radius."""
    angular=radius_m/6371000.;lat=math.radians(latitude);lon=math.radians(longitude)
    xs=[];ys=[]
    for degree in range(0,361,5):
        bearing=math.radians(degree)
        lat2=math.asin(math.sin(lat)*math.cos(angular)+math.cos(lat)*math.sin(angular)*math.cos(bearing))
        lon2=lon+math.atan2(math.sin(bearing)*math.sin(angular)*math.cos(lat),math.cos(angular)-math.sin(lat)*math.sin(lat2))
        xs.append(math.degrees(lon2));ys.append(math.degrees(lat2))
    return xs,ys


def _model_map(df,plan,layer="model",field_points=None,root=None,selected_site=None,exclusion_rectangle=None):
    if layer not in ("model","satellite","difference"):raise ValueError("Unknown map layer.")
    frame=df.copy()
    if layer=="difference":
        frame["source_difference"]=(frame.chlorophyll_ug_l-frame.satellite_chlorophyll_ug_l).abs()
        frame.loc[frame.satellite_comparison_status!="matched_context_only","source_difference"]=float('nan')
    variable={"model":"chlorophyll_ug_l","satellite":"satellite_chlorophyll_ug_l","difference":"source_difference"}[layer]
    grid=frame.pivot(index="latitude",columns="longitude",values=variable).sort_index()
    ocean_scale=[[0,"#194c70"],[.25,"#197ca1"],[.5,"#20aab2"],[.75,"#78d2b6"],[1,"#e5e993"]]
    fig=go.Figure(go.Heatmap(x=grid.columns,y=grid.index,z=grid.to_numpy(),colorscale=ocean_scale,
        colorbar={"title":"µg/L"},hoverongaps=False,
        hovertemplate="Longitude %{x:.4f}°<br>Latitude %{y:.4f}°<br>"+{"model":"Model","satellite":"Satellite surface mean","difference":"Absolute model–satellite difference"}[layer]+" %{z:.2f} µg/L<extra></extra>"))
    west,east=float(frame.longitude.min()),float(frame.longitude.max())
    south,north=float(frame.latitude.min()),float(frame.latitude.max())
    lon_pad=max(.12,(east-west)*.25);lat_pad=max(.10,(north-south)*.25)
    bounds=(west-lon_pad,south-lat_pad,east+lon_pad,north+lat_pad)
    coast_x,coast_y,coast_covered=coastline_for(root,bounds) if root is not None else ([],[],False)
    if coast_x:
        fig.add_trace(go.Scatter(x=coast_x,y=coast_y,mode="lines",line={"color":"#9ecfd2","width":1.7},
                                 name="Coastline",hoverinfo="skip"))
    if "seabed_grid_excluded" in frame:
        rejected=frame.loc[frame.model_valid.astype(bool)&frame.seabed_grid_excluded.astype(bool)]
        if not rejected.empty:
            fig.add_trace(go.Scatter(x=rejected.longitude,y=rejected.latitude,mode="markers",
                marker={"symbol":"x","size":7,"color":"#a4c2c8"},name="Screened by seabed grid",
                hovertemplate="Screened by seabed grid<br>%{y:.4f}° N, %{x:.4f}° E<extra></extra>"))
    choices=plan.get("choices",[])
    selected=next((p for p in choices if p["site_id"]==selected_site),None)
    if selected is not None and float(plan.get("coverage_radius_m",0))>0:
        circle_x,circle_y=_coverage_circle(selected["latitude"],selected["longitude"],float(plan["coverage_radius_m"]))
        fig.add_trace(go.Scatter(x=circle_x,y=circle_y,mode="lines",line={"color":"#8ce9df","width":2,"dash":"dot"},
                                 name="Selected-site coverage radius",hoverinfo="skip"))
    if choices:
        fig.add_trace(go.Scatter(x=[p["longitude"] for p in choices],y=[p["latitude"] for p in choices],
            mode="markers+text",text=[str(p["order"]) for p in choices],textposition="middle center",
            textfont={"size":11,"color":"#17384a"},marker={"size":24,
            "color":["#f5c869" if p["site_id"]==selected_site else "white" for p in choices],
            "line":{"color":"#17384a","width":2}},
            customdata=[p["site_id"] for p in choices],hovertemplate="Site %{text}<br>%{customdata}<extra></extra>"))
    if field_points is not None and len(field_points):
        fig.add_trace(go.Scatter(x=field_points.longitude,y=field_points.latitude,mode="markers",
            marker={"symbol":"diamond","size":12,"color":"#e7a520","line":{"color":"#7a4b00","width":1}},
            customdata=field_points.matched_field_chlorophyll_ug_l,
            hovertemplate="Field sample<br>%{customdata:.2f} µg/L<br>%{y:.4f}° N, %{x:.4f}° E<extra></extra>"))
    fig.update_layout(height=485,margin={"l":10,"r":10,"t":10,"b":10},plot_bgcolor="#10394a",
        paper_bgcolor="#082e42",font_color="#d6eef0",clickmode="event+select",
        xaxis_title="Longitude (°E)",yaxis_title="Latitude (°N)",showlegend=False)
    latitude=float(df.latitude.mean())
    fig.update_xaxes(range=[bounds[0],bounds[2]],constrain="domain",showgrid=False,zeroline=False,
                     tickfont={"color":"#cce7eb"},title_font={"color":"#cce7eb"})
    fig.update_yaxes(range=[bounds[1],bounds[3]],scaleanchor="x",
                     scaleratio=1/max(.01,abs(math.cos(math.radians(latitude)))),constrain="domain",showgrid=False,zeroline=False,
                     tickfont={"color":"#cce7eb"},title_font={"color":"#cce7eb"})
    fig.update_layout(meta={"coastline_available":coast_covered})
    if exclusion_rectangle:
        area=validate_rectangle(exclusion_rectangle)
        fig.add_shape(type="rect",x0=area["west"],x1=area["east"],y0=area["south"],y1=area["north"],
                      line={"color":"#ffb293","width":2,"dash":"dash"},fillcolor="rgba(255,146,110,0.14)")
    return fig


def _selected_site_from_map(event,choices):
    """Accept only a selected numbered site; heatmap cells are not site picks."""
    allowed={item["site_id"] for item in choices}
    for point in reversed(event.get("selection",{}).get("points",[])):
        value=point.get("customdata")
        if isinstance(value,(list,tuple)) and len(value)==1:value=value[0]
        if isinstance(value,str) and value in allowed:return value
    return None


def _site_label(row):
    return f"Site {row['order']} · {row['latitude']:.4f}°, {row['longitude']:.4f}°"


def _summary_table(plans):
    rows=[]
    difference_mode=any(c.get('priority_objective')=='source_difference' for c in plans['balanced']['choices'])
    for item in compare_plan_summaries(plans):
        row={"Approach":item["label"],"Status":{"complete":"Complete","incomplete":"Search incomplete"}.get(item["status"],"Infeasible"),
             "Grid coverage":f"{item['coverage_fraction']:.1%}" if item["coverage_fraction"] is not None else "—",
             "Mean distance to a site":f"{item['mean_nearest_visit_distance_m']/1000:.1f} km" if item["mean_nearest_visit_distance_m"] is not None else "—"}
        if difference_mode:
            mean=item["mean_source_difference_ug_l"]
            row['Mean source difference']=f"{mean:.2f} µg/L ({item['comparable_site_count']}/{item['selected_count']} sites)" if mean is not None else '—'
        else:
            row['Above area threshold']=item["elevated_visit_count"] if item["elevated_visit_count"] is not None else "—"
        rows.append(row)
    return rows


def _comparison_figure(plans,objective):
    """Plot the same summary values used by the table and exported brief."""
    difference_mode=objective=="Check source differences"
    items=compare_plan_summaries(plans)
    points=[item for item in items if item["coverage_fraction"] is not None and
            (item["mean_source_difference_ug_l"] if difference_mode else item["elevated_visit_count"]) is not None]
    if not points:return None
    colours={"balanced":"#087f91","even_coverage":"#66829c","highest_chlorophyll":"#d49a41"}
    fig=go.Figure()
    for item in points:
        y=item["mean_source_difference_ug_l"] if difference_mode else item["elevated_visit_count"]
        count=f"<br>Satellite comparisons: {item['comparable_site_count']}/{item['selected_count']}" if difference_mode else ""
        fig.add_trace(go.Scatter(x=[item["coverage_fraction"]*100],y=[y],mode="markers+text",
            text=[item["label"]],textposition="top center",name=item["label"],
            marker={"size":17 if item["method"]=="balanced" else 13,"color":colours[item["method"]],
                    "line":{"width":1.5,"color":"white"}},
            hovertemplate=item["label"]+"<br>Grid coverage: %{x:.1f}%<br>"+
                ("Mean source gap: %{y:.2f} µg/L" if difference_mode else "Visits above threshold: %{y}")+count+"<extra></extra>"))
    fig.update_layout(height=310,margin={"l":20,"r":25,"t":28,"b":25},showlegend=False,
        xaxis_title="Model-grid coverage (%)",
        yaxis_title="Mean source difference (µg/L)" if difference_mode else "Visits above area threshold",
        plot_bgcolor="rgba(255,255,255,.65)",paper_bgcolor="rgba(0,0,0,0)",font_color="#10374c")
    fig.update_xaxes(rangemode="tozero",gridcolor="#dcebee",zeroline=False)
    fig.update_yaxes(rangemode="tozero",gridcolor="#dcebee",zeroline=False)
    return fig


def _site_alternative_table(choice,candidates,objective):
    """Present the exact options scored by the greedy planner at this step."""
    locations={str(r.site_id):(float(r.latitude),float(r.longitude)) for r in candidates.itertuples()}
    rows=[]
    options=[("Selected",choice),*((f"Alternative {i}",a) for i,a in enumerate(choice["alternatives"],1))]
    for label,option in options:
        lat,lon=locations[option["site_id"]]
        if objective=="Check source differences":
            value=option.get("source_difference_ug_l")
            signal="Source gap (µg/L)"
        else:
            value=option.get("decision_chlorophyll_ug_l",option.get("chlorophyll_ug_l"))
            signal="Decision chlorophyll (µg/L)"
        rows.append({"Option":label,"Location":f"{lat:.4f}°, {lon:.4f}°",
                     signal:f"{value:.2f}" if value is not None else "—",
                     "New grid cells":option.get("incremental_coverage_cells",option.get("incremental_cells")),
                     "Priority score":f"{option['priority_score']:.3f}"})
    return rows


def _measurement_comparison_view(case,candidate,mission,df,evidence,audit,adaptive_config,signature):
    """Compare archived field measurements against the unchanged source fields."""
    st.subheader("Field measurements")
    field=audit["field_comparison"]
    archived_count=field.get("matched_provisional") or 0
    native_screened=bool(field.get("native_quality_screened"))
    archived=False
    if native_screened and archived_count:
        archived=st.button(f"Compare {archived_count} field samples",key="compare_archived_samples")
    else:
        st.caption("No field samples for this case.")
    if archived:
        try:
            alignment_id=json.loads((candidate/"manifest.json").read_text())["alignment_id"]
            matches=pd.read_csv(case/"alignments"/alignment_id/"field_match_audit.csv")
            rows=archived_field_records(matches,df)
            result=review_measurements(rows,df,mission,adaptive_config,evidence,origin="archived_field")
            provenance={}
            for name,info in audit.get("sources",{}).items():
                if isinstance(info,dict):
                    request=info.get("download_request") or {}
                    provenance[name]={"dataset_id":info.get("dataset_id") or request.get("dataset_id"),
                                      "version":info.get("version") or request.get("version"),
                                      "original_sha256":info.get("original_sha256")}
            result.update(case_id=case.name,candidate_id=candidate.name,source_provenance=provenance,
                          original_upload_sha256=None,
                          field_matching_audit_sha256=audit.get("artifact_sha256",{}).get("field_match_audit.csv"))
            st.session_state["measurement_comparison"]={"signature":signature,"result":result}
            st.session_state.pop("measurement_comparison_error",None)
        except (OSError,ValueError,KeyError,TypeError,pd.errors.ParserError) as exc:
            st.session_state.pop("measurement_comparison",None)
            st.session_state["measurement_comparison_error"]=str(exc)
    if st.session_state.get("measurement_comparison_error"):st.error(st.session_state["measurement_comparison_error"])
    saved=st.session_state.get("measurement_comparison")
    if not saved:return
    if saved["signature"]!=signature:
        st.info("The case or mission changed. Compare the measurements again for the current settings.")
        return
    result=saved["result"]
    if result["origin"]!="archived_field":
        return
    accepted=result["accepted"];rejected=result["rejected"]
    st.info(f"Archived Copernicus samples · {len(accepted)} accepted · {len(rejected)} rejected.")
    if accepted:
        st.dataframe([{"Station or sample":x["platform_id"] or x["sample_id"],
                       "Field (µg/L)":round(x["chlorophyll_ug_l"],2),
                       "Model (µg/L)":round(x["model_chlorophyll_ug_l"],2),
                       "Satellite (µg/L)":f"{x['satellite_chlorophyll_ug_l']:.2f}" if x["satellite_chlorophyll_ug_l"] is not None else "—",
                       "Field − model":round(x["sample_minus_model_ug_l"],2),
                       "Field − satellite":f"{x['sample_minus_satellite_ug_l']:.2f}" if x["sample_minus_satellite_ug_l"] is not None else "—"}
                      for x in accepted],hide_index=True,width="stretch")
        st.caption("Sample values are instantaneous. The model is a daily mean; satellite estimates represent an optical surface over the comparison grid cell.")
        with st.expander("Collection details"):
            st.dataframe([{"Sample ID":x["sample_id"],"Time (UTC)":x["time_utc"],"Sample depth (m)":x["depth_m"],
                           "Distance to model (m)":round(x["distance_to_site_m"]),"Value quality":x["value_qc"]}
                          for x in accepted],hide_index=True,width="stretch")
        st.download_button("Download comparison CSV",pd.DataFrame(accepted).to_csv(index=False).encode(),
                           file_name="coastaction_measurement_comparison.csv",mime="text/csv",key="sample_comparison_csv")
    if rejected:
        st.dataframe([{"Row":x["row"],"Sample":x["sample_id"],
                       "Reason":", ".join(r.replace("_"," ") for r in x["reasons"])} for x in rejected],hide_index=True,width="stretch")
    st.download_button("Download comparison record",json.dumps(result,indent=2,allow_nan=False),
                       file_name="coastaction_measurement_comparison.json",mime="application/json",key="sample_comparison_json")


def _evidence_figure(row,plan_kind):
    labels=["Model","Area threshold"]
    values=[row["model_chlorophyll_ug_l"],row["within_area_threshold_ug_l"]]
    colours=["#087f8c","#a0afb4"]
    if plan_kind!="original":
        labels.append("Experimental update")
        values.append(row["decision_chlorophyll_ug_l"])
        colours.append("#e3a32c")
    if row["satellite_chlorophyll_ug_l"] is not None and row["satellite_status"]=="matched_context_only":
        labels.append("Satellite surface")
        values.append(row["satellite_chlorophyll_ug_l"])
        colours.append("#516fb0")
    fig=go.Figure(go.Bar(x=labels,y=values,marker_color=colours,
                         text=[f"{x:.2f}" for x in values],textposition="outside",
                         hovertemplate="%{x}: %{y:.2f} µg/L<extra></extra>"))
    fig.update_layout(height=300,margin={"l":10,"r":10,"t":15,"b":20},yaxis_title="Chlorophyll (µg/L)",showlegend=False)
    fig.update_yaxes(rangemode="tozero")
    return fig


def _benchmark_view(root,case,evaluation):
    runs=sorted((case/"benchmarks").glob("*/manifest.json"),reverse=True)
    if not runs:
        return
    with st.expander("Benchmark of the saved demonstration"):
        try:
            run=runs[0].parent
            info=verify_benchmark(root,case,run)
            if info["evaluation_id"] != evaluation.name:
                raise ValueError("The benchmark uses a different frozen evaluation.")
            rows=pd.read_csv(run/"results.csv")
            options={"Full demonstration area":"full","Development cells":"development","Held-out model cells":"held_out"}
            label=st.selectbox("Comparison area",list(options),key="benchmark_partition")
            part=rows[(rows.partition==options[label]) & (rows.scenario=="actual_forecast")].copy()
            names={"balanced":"Balanced plan","even_coverage":"Spread sites","highest_chlorophyll":"Highest chlorophyll"}
            part["Approach"]=part.method.map(names)
            part["Grid cells within 2 km (%)"]=(part.coverage_fraction*100).round(1)
            part["Mean distance to a selected site (km)"]=(part.mean_nearest_visit_distance_m/1000).round(2)
            part["Sites above area threshold"]=part.elevated_visit_count
            st.dataframe(part[["Approach","Grid cells within 2 km (%)","Mean distance to a selected site (km)",
                                "Sites above area threshold"]],hide_index=True,width="stretch")
            fig=go.Figure(go.Bar(x=part["Approach"],y=part["Grid cells within 2 km (%)"],
                                 marker_color=["#6f8c98","#c18948","#147b88"],
                                 text=part["Grid cells within 2 km (%)"],textposition="outside"))
            fig.update_layout(height=280,margin={"l":10,"r":10,"t":15,"b":10},
                              yaxis_title="Model-grid coverage (%)",showlegend=False)
            st.plotly_chart(fig,width="stretch",config={"displayModeBar":False},key="benchmark_chart")
            st.caption("Frozen comparison: four sites, 2 km minimum spacing and a 2 km grid-coverage radius. "
                       "These numbers describe one model day, not field accuracy or surveyed water area. "
                       "The held-out cells share the same day and are not independent field observations. "
                       "This saved benchmark does not change when the current mission controls change.")
            if info.get("failures"):
                st.warning(f"{len(info['failures'])} stress-test method runs could not fill the budget under their restricted candidate sets. "
                           "The downloaded results distinguish a shortage of eligible sites from an incomplete greedy search.")
            if info.get("constraint_violations"):
                st.error(f"{len(info['constraint_violations'])} constraint violations were recorded in this benchmark.")
            st.download_button("Download benchmark results",(run/"results.csv").read_bytes(),
                               file_name="coastaction_benchmark.csv",mime="text/csv",key="benchmark_download")
        except (OSError,ValueError,KeyError,AssertionError) as exc:
            st.warning(f"The saved benchmark cannot be verified: {exc}")


def _multicase_view(root,cases):
    with st.expander("Compare the saved cases"):
        st.caption("Same four-sample budget, 2 km spacing and candidate rules for all three approaches within each case. "
                   "This experiment uses saved model-valid cells without the mission's area exclusions or seabed screen; it does not verify access or field performance.")
        objective=st.radio("Comparison objective",["Explore chlorophyll","Check source differences"],
                           horizontal=True,key="multicase_objective")
        code="source_difference" if objective=="Check source differences" else "chlorophyll"
        dependencies={case.name:dependency_signature(root,case) for case,_,_ in cases}
        signature=canonical_hash({"objective":code,"cases":[(c.name,e.name) for c,e,_ in cases],"dependencies":dependencies})
        if st.button("Run comparison across cases",key="run_multicase"):
            with st.spinner("Comparing saved data cases…"):
                rows=compare_saved_cases(root,cases,code)
            st.session_state["multicase_result"]={"signature":signature,"rows":rows}
        saved=st.session_state.get("multicase_result")
        if saved and saved["signature"]==signature:
            rows=saved["rows"]
            display=[]
            for r in rows:
                coverage=r.get("model_grid_coverage_fraction")
                difference=r.get("mean_source_difference_ug_l")
                display.append({"Case":r["case"],"Approach":r.get("method","—"),
                                "Status":"Complete" if r["status"]=="complete" else (r.get("reason") or r["status"]).replace("_"," "),
                                "Grid coverage":f"{coverage:.1%}" if coverage is not None else "—",
                                "Mean source gap":f"{difference:.2f} µg/L" if difference is not None else "—",
                                "Field matches":r.get("matched_field_measurements","—")})
            st.dataframe(display,hide_index=True,width="stretch")
            st.download_button("Download case comparison",pd.DataFrame(rows).to_csv(index=False).encode(),
                               file_name="coastaction_case_comparison.csv",mime="text/csv",key="multicase_download")
            st.caption("Coverage counts model-cell centres within the configured radius. Differences in regions, dates and data coverage limit direct comparisons between cases. No field improvement is established.")
        elif saved:
            st.info("Cases, settings or source files changed. Run the comparison again for current results.")


def _import_view(root,base):
    with st.expander("Add another data case"):
        st.caption("Use a NetCDF from the supported Copernicus Baltic forecast dataset. Satellite and field files are optional; their matching status will be checked.")
        st.caption("Supported datasets: model cmems_mod_bal_bgc_anfc_P1D-m (202411); satellite cmems_obs_oc_bal_bgc_tur-spm-chl_nrt_l3-hr-mosaic_P1D-m (202107). Other products need additional import support.")
        with st.form("import_data_case"):
            model=st.file_uploader("Model NetCDF",type=["nc","netcdf"],key="new_model_file")
            satellite=st.file_uploader("Satellite chlorophyll NetCDF · optional",type=["nc","netcdf"],key="new_satellite_file")
            field=st.file_uploader("Field observations CSV · optional",type=["csv"],key="new_field_file")
            st.caption("The model date is read from the file. Choose the study bounds and depth for the new case.")
            a,b=st.columns(2)
            with a:
                west=st.number_input("West longitude",value=float(base.region.west),format="%.4f")
                south=st.number_input("South latitude",value=float(base.region.south),format="%.4f")
                minimum=st.number_input("Minimum sampling depth (m)",min_value=0.,value=float(base.depth.minimum_m),format="%.2f")
            with b:
                east=st.number_input("East longitude",value=float(base.region.east),format="%.4f")
                north=st.number_input("North latitude",value=float(base.region.north),format="%.4f")
                maximum=st.number_input("Maximum sampling depth (m)",min_value=0.,value=float(base.depth.maximum_m),format="%.2f")
            target=st.number_input("Target sampling depth (m)",min_value=0.,value=float(base.depth.target_m),format="%.2f")
            create=st.form_submit_button("Import and prepare case")
        if create and model is None:
            st.error("Choose a model NetCDF file first.")
        if create and model:
            try:
                inputs=[x for x in (model,satellite,field) if x is not None]
                if any(x.size>200_000_000 for x in inputs):raise ValueError("Each uploaded source file must be 200 MB or smaller. Create a regional subset for larger files.")
                payload=base.model_dump(mode="json")
                payload["region"].update(west=west,east=east,south=south,north=north)
                payload["depth"].update(minimum_m=minimum,maximum_m=maximum,target_m=target,source_depth_m=None)
                payload["constraints"].update(required_site_ids=[],excluded_site_ids=[],completed_site_ids=[])
                payload["settings_status"]["region"]={"state":"proposed","basis":"Bounds supplied during data import; site access is not verified."}
                payload["settings_status"]["depth"]={"state":"proposed","basis":"Depth supplied during data import; source layer is checked during preparation."}
                payload["settings_status"]["site_access"]={"state":"proposed","basis":"No operator-approved site-access layer was supplied."}
                mission=Mission.model_validate(payload)
                with tempfile.TemporaryDirectory() as tmp:
                    def store_uploaded(upload,subdir):
                        if upload is None:return None
                        directory=Path(tmp)/subdir;directory.mkdir()
                        path=directory/Path(upload.name).name
                        upload.seek(0)
                        with path.open("wb") as output:shutil.copyfileobj(upload,output)
                        return path
                    model_path=store_uploaded(model,"model")
                    sat_path=store_uploaded(satellite,"satellite")
                    field_path=store_uploaded(field,"field")
                    with st.spinner("Checking and preparing your data…"):
                        created=import_user_case(root,model_path,mission,sat_path,field_path)
                for key in ("workspace_case","plan_capacity","plan_spacing","plan_required","plan_excluded",
                            "plan_completed","plan_travel_enabled","plan_travel_limit","plan_travel_basis",
                            "plan_signal_weight","selected_plan_site","sample_update"):
                    st.session_state.pop(key,None)
                st.session_state["case_import_notice"]=f"Data case prepared: {created['case'].name}."
                st.rerun()
            except (OSError,ValueError,KeyError,AssertionError,ValidationError) as exc:
                st.error(f"The data case could not be prepared: {exc}")


def _update_view(root,case,candidate,mission,df,planner_config,adaptive_config,plans,signature,alignment=None,audit=None):
    replay_available=bool(alignment and audit and audit.get("field_comparison",{}).get("native_quality_screened")
                          and (audit.get("field_comparison",{}).get("matched_provisional") or 0)>=2)
    with st.container(horizontal=True,gap="small"):
        replay=st.button("Replay field samples",key="replay_archived_samples") if replay_available else False
        with st.popover("Upload samples"):
            template=",".join(REQUIRED_COLUMNS)+",platform_id,source_reference\n"
            sample_file=st.file_uploader("CSV file",type=["csv"],key="sample_csv")
            st.download_button("CSV template",template,file_name="coastaction_sample_template.csv",mime="text/csv",key="sample_template")
            review=st.button("Update plan",key="review_samples") if sample_file is not None else False
    if review and sample_file:
        try:
            raw=sample_file.getvalue()
            if len(raw)>5_000_000:raise ValueError("The CSV must be 5 MB or smaller.")
            rows=pd.read_csv(BytesIO(raw))
            missing=[name for name in REQUIRED_COLUMNS if name not in rows.columns]
            if missing:raise ValueError("Missing columns: "+", ".join(missing))
            if len(rows)>500:raise ValueError("Please submit no more than 500 records at a time.")
            validation=validate_samples(rows,df,mission,adaptive_config,origin="real")
            result=update_plan(df,mission,planner_config,adaptive_config,validation)
            run=save_update_run(root,case,candidate,mission,planner_config,adaptive_config,result,raw,"real")
            st.session_state["sample_update"]={"signature":signature,"result":result,"run_id":run.name}
            if result.get("status")=="experimental_real_samples" and result.get("adaptive_plan",{}).get("status")=="complete":
                st.session_state["plan_version_"+signature[:12]+"_"+run.name[-8:]]="Updated plan · experimental"
            st.session_state.pop("sample_update_error",None)
            st.rerun()
        except (OSError,ValueError,KeyError,pd.errors.ParserError) as exc:
            st.session_state["sample_update_error"]=str(exc)
            st.session_state.pop("sample_update",None)
    if replay:
        try:
            match_file=alignment/"field_match_audit.csv"
            if digest(match_file)!=audit["artifact_sha256"]["field_match_audit.csv"]:
                raise ValueError("The archived field-matching audit has changed.")
            result,raw=replay_archived_field(pd.read_csv(match_file),df,mission,planner_config,adaptive_config,audit)
            run=save_update_run(root,case,candidate,mission,planner_config,adaptive_config,result,raw,"real")
            st.session_state["sample_update"]={"signature":signature,"result":result,"run_id":run.name}
            if result.get("status")=="experimental_real_samples" and result.get("adaptive_plan",{}).get("status")=="complete":
                st.session_state["plan_version_"+signature[:12]+"_"+run.name[-8:]]="Updated plan · experimental"
            st.session_state.pop("sample_update_error",None)
            st.rerun()
        except (OSError,ValueError,KeyError,pd.errors.ParserError) as exc:
            st.session_state["sample_update_error"]=str(exc)
            st.session_state.pop("sample_update",None)
    history=list_update_runs(case)
    if history:
        with st.expander("Saved update history"):
            ids=[row["run_id"] for row in history]
            labels={row["run_id"]:f"{row['created_at_utc'][:19].replace('T',' ')} UTC · {row['origin']} · {row['run_id'][-6:]}" for row in history}
            selected=st.selectbox("Saved update",ids,format_func=lambda s:labels[s],key="history_update_select")
            if st.button("Open saved update",key="open_update"):
                try:
                    st.session_state["sample_update"]=load_update_run(case,candidate,case/"updates"/selected)
                    st.session_state.pop("sample_update_error",None)
                    st.rerun()
                except (OSError,ValueError,KeyError) as exc:st.error(f"The saved update could not be opened: {exc}")
    if st.session_state.get("sample_update_error"):st.error(st.session_state["sample_update_error"])
    saved=st.session_state.get("sample_update")
    if not saved:return
    sample_path=case/"updates"/saved["run_id"]/"samples_original.csv" if Path(saved["run_id"]).name==saved["run_id"] else None
    if saved.get("engine_current") is False:
        st.info("This saved update used an earlier calculation version. Re-upload its sample file to calculate a current plan.")
        st.download_button("Download saved update",json.dumps(saved["result"],indent=2),file_name="coastaction_saved_update.json",mime="application/json",key="historic_update_download")
        if sample_path is not None and sample_path.is_file():
            st.download_button("Download original samples",sample_path.read_bytes(),
                               file_name="coastaction_original_samples.csv",mime="text/csv",key="historic_samples_download")
        return
    if saved["signature"]!=signature:
        st.info("The mission settings changed. Review the measurements again to update the plan.")
        if sample_path is not None and sample_path.is_file():
            st.download_button("Download original samples",sample_path.read_bytes(),
                               file_name="coastaction_original_samples.csv",mime="text/csv",key="stale_samples_download")
        return
    try:
        verified=load_update_run(case,candidate,case/"updates"/saved["run_id"])
        if not verified["engine_current"] or verified["signature"]!=signature or canonical_hash(verified["result"])!=canonical_hash(saved["result"]):
            raise ValueError("Saved update no longer matches its recorded result.")
    except (OSError,ValueError,KeyError) as exc:
        st.error(f"The saved update failed verification: {exc}")
        return
    result=saved["result"];validation=result["validation"]
    if validation["origin"]=="simulation":st.warning("Simulation only: these measurements were created to demonstrate the feature. They are not field observations.")
    elif result.get("sample_source")=="archived_field_replay":
        st.info("Historical replay · experimental. The stations were not chosen by CoastAction.")
        st.caption("Samples are instantaneous; the model is a daily mean. Independence is unverified.")
    else:st.info("Uploaded observations have been screened, but their independence and scientific quality are not yet verified.")
    x,y=st.columns(2);x.metric("Accepted",len(validation["accepted"]));y.metric("Rejected",len(validation["rejected"]))
    if validation["accepted"]:
        st.dataframe([{"Site":s["site_id"],"Sample (µg/L)":round(s["chlorophyll_ug_l"],2),
                       "Model (µg/L)":round(s["model_chlorophyll_ug_l"],2),
                       "Sample minus model":round(s["sample_minus_model_ug_l"],2)} for s in validation["accepted"]],
                     hide_index=True,width="stretch")
    if validation["rejected"]:
        st.dataframe([{"Row":r["row"],"Sample":r["sample_id"],"Reason":", ".join(s.replace("_"," ") for s in r["reasons"])} for r in validation["rejected"]],hide_index=True,width="stretch")
    status=result["status"]
    if status=="insufficient_samples":
        st.info(f"At least {adaptive_config['minimum_samples_for_experimental_update']} accepted samples are needed for the experimental update. The deterministic plan is retained.")
    elif status in ("sample_constraints_infeasible","prior_plan_infeasible"):
        st.error("The sample or mission constraints are incompatible with a valid plan. Review the required sites, budget and spacing.")
    elif status in ("experimental_simulation","experimental_real_samples"):
        remaining_count=sum(p["role"]!="completed" for p in result["adaptive_plan"]["choices"])
        if remaining_count==0:st.info("All visits in this budget are already sampled, so no sampling sites remain.")
        else:st.success("The remaining sites were recalculated." if result["remaining_sites_changed"] else "The remaining sites stay the same under these inputs.")
        left,right=st.columns(2)
        for column,title,plan in ((left,"Without adaptation",result["without_adaptation"]),(right,"With experimental update",result["adaptive_plan"])):
            with column:
                st.markdown(f"**{title}**")
                remaining=[{"Site":p["site_id"],"Latitude":round(p["latitude"],4),"Longitude":round(p["longitude"],4)}
                           for p in plan["choices"] if p["role"]!="completed"]
                st.dataframe(remaining,hide_index=True,width="stretch")
        st.caption("The update is not validated against independent field data.")
    st.download_button("Download update record",json.dumps(result,indent=2),file_name="coastaction_sample_update.json",mime="application/json",key="update_download")


def render(root: Path):
    st.set_page_config(page_title="CoastAction | Sampling planner",page_icon="🌊",layout="wide")
    st.markdown(CSS,unsafe_allow_html=True)
    if render_intro(root):return
    render_background()
    st.markdown('<div class="coast-topline"><div class="coast-brand">≋ &nbsp; CoastAction</div>'
                '<div class="coast-topnote">Copernicus Marine data</div></div>',unsafe_allow_html=True)
    st.markdown('<section class="coast-hero"><h1>Where should we sample next?</h1>'
                '<p class="coast-hero-copy">Choose where to collect limited chlorophyll samples.</p></section>',unsafe_allow_html=True)
    if st.session_state.get("case_import_notice"):
        st.success(st.session_state.pop("case_import_notice"))
    cases=_case_options(root)
    if not cases:
        st.info("Add a Baltic chlorophyll model file to prepare your first data case.")
        _import_view(root,load_mission(root/"config/mission.json"))
        return
    with st.sidebar:
        st.header("Your mission")
        index=st.selectbox("Data case",range(len(cases)),format_func=lambda i:cases[i][2],key="workspace_case")
    case,evaluation,_=cases[index]
    base=load_mission(case/"mission.json")
    try:
        signature=dependency_signature(root,case)
        with st.spinner("Checking the saved data…"):
            frozen=cached_evaluation(str(root),str(case),str(evaluation),signature)
        candidate=case/"candidates"/frozen["manifest"]["candidates_id"]
        df=pd.read_csv(candidate/"candidates.csv")
        evidence={x["site_id"]:x for x in json.loads((candidate/"evidence.json").read_text())}
        alignment=case/"alignments"/json.loads((candidate/"manifest.json").read_text())["alignment_id"]
        audit=json.loads((alignment/"audit.json").read_text())
        source_manifest=json.loads((case/"sources_manifest.json").read_text())
        planner_config=json.loads((root/"config/planner.json").read_text())
        adaptive_config=json.loads((root/"config/adaptive.json").read_text())
    except (OSError,ValueError,KeyError,AssertionError) as exc:
        st.error(f"The saved case failed verification: {exc}");return
    water=df.loc[df.model_valid].copy()
    lookup={r.site_id:f"{r.latitude:.4f}°, {r.longitude:.4f}°"+("" if r.model_valid else " · no valid model value") for r in df.itertuples()}
    saved_sites=set(base.constraints.required_site_ids)|set(base.constraints.excluded_site_ids)|set(base.constraints.completed_site_ids)
    if saved_sites-set(lookup):
        st.error("A saved required, excluded or completed site is not in this data case. Review the mission before planning.")
        return
    site_options=sorted(lookup)
    try:
        seabed_grid=load_grid(root)
        seabed_available=seabed_grid is not None and grid_covers_candidates(seabed_grid,df)
        seabed_error=None
    except (OSError,ValueError,KeyError,TypeError) as exc:
        seabed_grid=None;seabed_available=False;seabed_error=str(exc)
    # Site IDs and saved selections belong to a case, not to the whole app.
    previous_case=st.session_state.get("_mission_case_id")
    if previous_case is not None and previous_case!=case.name:
        for key in ("plan_required","plan_excluded","plan_completed","selected_plan_site",
                    "saved_plan_select","sample_update","measurement_comparison","measurement_comparison_error",
                    "_processed_map_selection","plan_depth_screen","plan_min_grid_depth","plan_area_enabled",
                    "plan_area_west","plan_area_east","plan_area_south","plan_area_north"):
            st.session_state.pop(key,None)
        if not audit["satellite_comparison"].get("comparable_cells"):
            st.session_state["plan_objective"]="Explore chlorophyll"
    st.session_state["_mission_case_id"]=case.name
    with st.sidebar:
        saved_plans=list_plan_runs(case)
        if saved_plans:
            with st.expander("Saved plans"):
                ids=[x["run_id"] for x in saved_plans]
                labels={x["run_id"]:x["created_at_utc"][:19].replace("T"," ")+" UTC · "+x["run_id"][-6:] for x in saved_plans}
                chosen=st.selectbox("Plan",ids,format_func=lambda s:labels[s],key="saved_plan_select")
                if st.button("Open saved plan",key="open_saved_plan"):
                    try:
                        loaded=load_plan_run(case,candidate,case/"interactive_plans"/chosen)
                        old=loaded["mission"];c=old.constraints
                        if (set(c.required_site_ids)|set(c.excluded_site_ids)|set(c.completed_site_ids))-set(site_options):
                            raise ValueError("A saved site is missing from this data case.")
                        area=loaded["settings"].get("exclusion_rectangle")
                        explicit=loaded["settings"].get("explicit_excluded_site_ids",c.excluded_site_ids)
                        for key,value in {"plan_capacity":c.sample_capacity,"plan_spacing":c.minimum_spacing_m/1000,
                                          "plan_required":c.required_site_ids,"plan_excluded":explicit,
                                          "plan_completed":c.completed_site_ids,"plan_travel_enabled":c.travel_limit_km is not None,
                                          "plan_travel_limit":c.travel_limit_km or 10.,"plan_travel_basis":c.travel_basis or "",
                                          "plan_signal_weight":int(round(100*loaded["settings"]["signal_weight"])),
                                          "plan_area_enabled":bool(area)}.items():
                            st.session_state[key]=value
                        if area:
                            for edge in ("west","east","south","north"):st.session_state["plan_area_"+edge]=area[edge]
                        st.session_state["plan_objective"]=("Check source differences" if loaded["settings"].get("priority_objective")=="source_difference" else "Explore chlorophyll")
                        screen=loaded["settings"].get("bathymetry_screen") or {}
                        if seabed_available:
                            st.session_state["plan_depth_screen"]=bool(screen.get("enabled",False))
                            st.session_state["plan_min_grid_depth"]=float(screen.get("minimum_depth_m",base.depth.target_m))
                        notes_key="review_notes_"+canonical_hash({"case":case.name,"plan":loaded["plans"]["balanced"]})[:16]
                        st.session_state[notes_key]=loaded["review_notes"]
                        if loaded["update"]:
                            saved=loaded["update"];st.session_state["sample_update"]=saved
                            label="Updated plan · simulation" if saved["result"]["status"]=="experimental_simulation" else "Updated plan · experimental"
                            st.session_state["plan_version_"+saved["signature"][:12]+"_"+saved["run_id"][-8:]]=label
                        else:st.session_state.pop("sample_update",None)
                        st.rerun()
                    except (OSError,ValueError,KeyError,AssertionError) as exc:
                        st.error(f"The saved plan could not be opened: {exc}")
        capacity=st.number_input("Number of samples",min_value=1,max_value=100,value=base.constraints.sample_capacity,key="plan_capacity")
        spacing=st.number_input("Minimum spacing (km)",min_value=0.,max_value=100.,value=float(base.constraints.minimum_spacing_m/1000),step=.5,key="plan_spacing")
        objective=st.radio("Sampling objective",["Explore chlorophyll","Check source differences"],index=1 if base.region.name.startswith('Kattegat,') else 0,key="plan_objective",
                           help="Source differences use only cells with a comparable model and satellite value.")
        with st.expander("Site rules"):
            required=st.multiselect("Must include",site_options,default=base.constraints.required_site_ids,format_func=lambda s:lookup[s],key="plan_required")
            excluded=st.multiselect("Do not use",site_options,default=base.constraints.excluded_site_ids,format_func=lambda s:lookup[s],key="plan_excluded")
            completed=st.multiselect("Already sampled",site_options,default=base.constraints.completed_site_ids,format_func=lambda s:lookup[s],key="plan_completed")
            area_enabled=st.checkbox("Exclude a rectangular area",key="plan_area_enabled",
                help="Enter an operator-supplied exclusion rectangle. Site centres on or inside it are excluded.")
            rectangle=None
            if area_enabled:
                lon_range=base.region.east-base.region.west;lat_range=base.region.north-base.region.south
                a,b=st.columns(2)
                with a:
                    west=st.number_input("Exclusion west (°E)",min_value=-180.,max_value=180.,value=float(base.region.west+.2*lon_range),format="%.4f",key="plan_area_west")
                    south=st.number_input("Exclusion south (°N)",min_value=-90.,max_value=90.,value=float(base.region.south+.2*lat_range),format="%.4f",key="plan_area_south")
                with b:
                    east=st.number_input("Exclusion east (°E)",min_value=-180.,max_value=180.,value=float(base.region.west+.3*lon_range),format="%.4f",key="plan_area_east")
                    north=st.number_input("Exclusion north (°N)",min_value=-90.,max_value=90.,value=float(base.region.south+.3*lat_range),format="%.4f",key="plan_area_north")
                rectangle={"west":west,"east":east,"south":south,"north":north,"crs":"EPSG:4326"}
                st.caption("Enter the operating restriction in WGS84. This screens candidate centres, not full grid-cell footprints.")
            if seabed_available:
                depth_screen=st.checkbox("Screen sites with the seabed grid",value=True,key="plan_depth_screen",
                    help="Exclude missing or shallower grid cells. The generalised grid is not a navigation chart.")
                minimum_grid_depth=st.number_input("Minimum seabed-grid depth (m)",min_value=0.,max_value=10000.,
                    value=float(base.depth.target_m),step=.5,key="plan_min_grid_depth",disabled=not depth_screen)
                st.caption("EMODnet 2022 grid. This screen does not verify routes, access or safety.")
            else:
                depth_screen=False;minimum_grid_depth=float(base.depth.target_m)
                if seabed_error:st.caption("The optional seabed grid could not be verified.")
                else:st.caption("No seabed grid is available for the full case area.")
            travel_enabled=st.checkbox("A travel limit applies",value=base.constraints.travel_limit_km is not None,key="plan_travel_enabled")
            travel_limit=st.number_input("Travel limit (km)",min_value=.1,value=float(base.constraints.travel_limit_km or 10.),key="plan_travel_limit") if travel_enabled else None
            travel_basis=st.text_input("Source of travel limit",value=base.constraints.travel_basis or "",key="plan_travel_basis") if travel_enabled else None
            if travel_enabled:st.caption("Routing is not supported yet, so the app will report this limit as unsupported.")
        with st.expander("Decision balance"):
            signal_percent=st.slider("Weight for the selected objective",0,100,int(round(planner_config["signal_weight"]*100)),5,key="plan_signal_weight")
            st.caption("Remaining weight goes to coverage.")
        st.caption("Routes and site access are not checked.")
    payload=base.model_dump(mode="json")
    if rectangle:
        try:
            rectangle=validate_rectangle(rectangle)
            area_ids=excluded_site_ids(df,rectangle)
        except ValueError as exc:
            st.error(f"The exclusion area is invalid: {exc}")
            return
    else:area_ids=[]
    all_excluded=sorted(set(excluded)|set(area_ids))
    payload["constraints"].update(sample_capacity=int(capacity),minimum_spacing_m=float(spacing*1000),
                                  required_site_ids=required,excluded_site_ids=all_excluded,completed_site_ids=completed,
                                  travel_limit_km=travel_limit,travel_basis=travel_basis)
    try:mission=Mission.model_validate(payload)
    except ValidationError as exc:
        st.error("The mission settings conflict: "+"; ".join(e["msg"].replace("Value error, ","") for e in exc.errors(include_url=False,include_input=False)))
        return
    config=dict(planner_config);config["signal_weight"]=signal_percent/100;config["coverage_weight"]=(100-signal_percent)/100
    if rectangle:
        config["exclusion_rectangle"]=rectangle
        config["explicit_excluded_site_ids"]=sorted(excluded)
        st.sidebar.caption(f"{len(area_ids)} candidate centres inside the exclusion area.")
    if objective=="Check source differences":config["priority_objective"]="source_difference"
    bathymetry_context=None
    if seabed_available:
        config["bathymetry_screen"]=screen_settings(seabed_grid,depth_screen,minimum_grid_depth)
        df=enrich_candidates(df,seabed_grid,config["bathymetry_screen"])
        bathymetry_context=context_for_candidates(df,seabed_grid)
        if depth_screen:
            count=int((df.model_valid.astype(bool)&df.seabed_grid_excluded.astype(bool)).sum())
            if count:st.sidebar.caption(f"{count} cells screened by the seabed grid.")
    map_context=(case.name,objective)
    if st.session_state.get("_map_context")!=map_context:
        st.session_state["map_layer"]="Difference" if objective=="Check source differences" else "Model"
        st.session_state["_map_context"]=map_context
    original_mission=mission
    with st.spinner("Preparing the sampling plan…"):
        original_plans=compare_methods(df,mission,config)
    context_hash=update_context_signature(case,candidate,mission,config,adaptive_config)
    plans=original_plans;plan_kind="original";update_record=None;update_reference=None;sample_bytes=None
    saved=st.session_state.get("sample_update")
    if (saved and saved.get("signature")==context_hash and saved.get("engine_current",True)
            and saved["result"].get("status") in ("experimental_simulation","experimental_real_samples")
            and saved["result"].get("adaptive_plan",{}).get("status")=="complete"):
        label="Updated plan · simulation" if saved["result"]["status"]=="experimental_simulation" else "Updated plan · experimental"
        with st.sidebar:
            version=st.radio("Plan version",["Original plan",label],key="plan_version_"+context_hash[:12]+"_"+saved["run_id"][-8:])
        if version==label:
            update_record=saved["result"]
            if Path(saved["run_id"]).name!=saved["run_id"]:st.error("Invalid saved update identifier.");return
            try:
                saved_record=load_update_run(case,candidate,case/"updates"/saved["run_id"])
                if saved_record["signature"]!=context_hash or not saved_record["engine_current"]:
                    raise ValueError("The update is stale or uses an earlier calculation version.")
                update_reference={"run_id":saved["run_id"],"sample_sha256":saved_record["metadata"]["sample_sha256"]}
                sample_bytes=(case/"updates"/saved["run_id"]/"samples_original.csv").read_bytes()
            except (OSError,ValueError,KeyError) as exc:st.error(f"The update cannot be used: {exc}");return
            mission=Mission.model_validate(update_record["updated_mission"])
            predictions={x["site_id"]:x["conditioned_median_ug_l"] for x in update_record["model"]["predictions"]}
            plans=compare_methods(df,mission,config,predictions)
            if canonical_hash(plans["balanced"])!=canonical_hash(update_record["adaptive_plan"]):
                st.error("The saved update no longer reproduces. Review the measurements again.");return
            plan_kind=update_record["status"]
    plan=plans["balanced"]
    # An infeasible plan can contain partial attempts for diagnostics. They are
    # not a valid recommendation and must never appear as a completed plan.
    displayed_plan=plan if plan["status"]=="complete" else {**plan,"choices":[],"selected_site_ids":[]}
    notes_key="review_notes_"+canonical_hash({"case":case.name,"plan":plan})[:16]
    package=None
    if plan["status"]=="complete":
        try:
            package=make_handover(case.name,candidate.name,mission,config,plans,evidence,source_manifest,audit,
                                  st.session_state.get(notes_key,""),plan_kind,update_record,update_reference,
                                  cached_environment(str(root),signature),adaptive_config if update_record else None,
                                  bathymetry_context=bathymetry_context)
        except (ValueError,KeyError) as exc:
            st.error(f"Plan evidence could not be reconciled: {exc}");return
    st.caption(f"{mission.region.name} · {mission.window.start:%d %B %Y} UTC · {mission.depth.target_m:g} m target · saved data snapshot")
    if plan_kind=="experimental_simulation":
        st.info("Simulated update: the measurements are illustrative, not field data.")
    elif plan_kind=="experimental_real_samples":
        st.info("Historical what-if using archived field measurements; the experimental update has not been independently validated." if update_record and update_record.get("sample_source")=="archived_field_replay" else "Experimental plan using uploaded samples; accuracy has not been independently established.")
    actions=mission_next_steps(plan,audit,objective,seabed_screen_enabled=depth_screen,
                               exclusion_area_enabled=bool(rectangle),
                               replay_active=bool(update_record and update_record.get("sample_source")=="archived_field_replay"))
    with st.expander(f"Next steps · {len(actions)}"):
        for action in actions:
            st.markdown(f"**{action['title']}**  \n{action['detail']}")
    plan_tab,evidence_tab,update_tab=st.tabs(["Plan","Evidence","Results"],key="workspace_view",on_change="rerun")
    with plan_tab:
        if plan["status"]!="complete":
            details={"mandatory_site_not_eligible":"a required site does not pass the current site rules or seabed-grid screen",
                     "mandatory_sites_too_close":"required sites are closer than the minimum spacing",
                     "insufficient_eligible_sites":"the eligible site count is smaller than the sample budget",
                     "greedy_search_incomplete":"the planner did not find enough spaced sites; another arrangement may exist",
                     "no_matched_satellite_data":"no satellite cells meet the matching rules for this case",
                     "unsupported_travel_constraint":"the entered travel limit cannot be checked by this planner"}
            st.error("No complete plan was found: "+details.get(plan["reason"],plan["reason"].replace("_"," "))+".")
        else:
            st.subheader("Your suggested sites")
        left,right=st.columns([1.6,1],gap="large")
        with left:
            layer=st.radio("Map layer",["Model","Satellite","Difference"],horizontal=True,key="map_layer")
            field_map=pd.read_csv(alignment/"field_match_audit.csv") if (alignment/"field_match_audit.csv").exists() else pd.DataFrame()
            if not field_map.empty:field_map=field_map.loc[field_map.comparison_status=="matched_provisional"]
            field_legend=("Diamonds: field samples. " if len(field_map) else "")
            if layer in ("Satellite","Difference") and not audit["satellite_comparison"]["comparable_cells"]:
                st.info("No satellite cells meet the comparison rule for this case.")
            choices=displayed_plan["choices"]
            ids=[x["site_id"] for x in choices]
            if ids and st.session_state.get("selected_plan_site") not in ids:
                st.session_state["selected_plan_site"]=ids[0]
            figure=_model_map(df,displayed_plan,layer.lower(),field_map,root,st.session_state.get("selected_plan_site"),rectangle)
            map_event=st.plotly_chart(figure,width="stretch",config={"displayModeBar":False},
                                      key="planning_map",on_select="rerun",selection_mode="points",
                                      alt=f"{layer} chlorophyll map, coastline and numbered suggested sampling sites")
            st.caption(("Click a site. Ring: coverage radius. " if choices else "No complete plan. ")+field_legend+
                       ("Blank: no satellite match. " if layer in ("Satellite","Difference") else "")+
                       ("Crosses: seabed screen. " if depth_screen else "")+
                       ("Dashed box: exclusion. " if rectangle else "")+
                       ("Coastline: Natural Earth." if figure.layout.meta["coastline_available"] else ""))
            map_site=_selected_site_from_map(map_event,displayed_plan["choices"])
            map_token=canonical_hash({"plan":displayed_plan["selected_site_ids"],"selected":map_site})
            if map_token!=st.session_state.get("_processed_map_selection"):
                changed=map_site is not None and map_site!=st.session_state.get("selected_plan_site")
                if changed:st.session_state["selected_plan_site"]=map_site
                st.session_state["_processed_map_selection"]=map_token
                if changed:st.rerun()
        with right:
            choices=displayed_plan["choices"]
            if choices:
                ids=[x["site_id"] for x in choices];by_id={x["site_id"]:x for x in choices}
                selected=st.selectbox("Inspect a suggested site",ids,format_func=lambda s:_site_label(by_id[s]),key="selected_plan_site")
                row=by_id[selected]
                st.write(reason_text(row))
                site=next(r for r in package["result"]["selected_sites"] if r["site_id"]==selected)
                satellite=site.get("satellite_chlorophyll_ug_l")
                comparable=site.get("satellite_status")=="matched_context_only" and satellite is not None
                x,y=st.columns(2)
                x.metric("Model (µg/L)",f"{row['model_chlorophyll_ug_l']:.2f}")
                y.metric("Satellite (µg/L)",f"{satellite:.2f}" if comparable else "No match")
                difference=abs(row["model_chlorophyll_ug_l"]-satellite) if comparable else None
                x,y=st.columns(2)
                x.metric("Difference (µg/L)",f"{difference:.2f}" if difference is not None else "—")
                y.metric("New grid cells",row["incremental_coverage_cells"])
                if seabed_available:
                    sea_value=site.get("seabed_grid_elevation_m")
                    if sea_value is not None and sea_value < 0:
                        st.caption(f"Seabed grid: ~{-sea_value:.1f} m below chart datum.")
                    elif sea_value is not None:
                        st.warning("The seabed grid places this site at or above its reference level.")
                    else:st.caption("Seabed grid: no value at this site.")
                if plan_kind!="original":st.caption(f"Experimental updated estimate: {row['decision_chlorophyll_ug_l']:.2f} µg/L.")
                with st.expander("Why this site?"):
                    if difference is not None:st.caption("A source difference does not identify which source is correct.")
                    if row["role"]=="required":st.caption("You marked this station as required; the priority score did not choose it.")
                    elif row["role"]=="completed":st.caption("This visit has already been sampled and stays within the visit budget.")
                    else:st.caption(f"At this step the score combines {config['signal_weight']:.0%} signal and {config['coverage_weight']:.0%} new coverage.")
                    st.dataframe(_site_alternative_table(row,df,objective),hide_index=True,width="stretch")
                    st.caption(f"Selected-site components: signal {row['signal_component']:.3f}, coverage {row['coverage_component']:.3f}. Priority is a relative score, not a probability.")
                    st.caption("Site ID: "+row["site_id"])
            else:st.info("Change the mission settings to create a feasible plan.")
        if plan["status"]=="complete":
            with st.expander("Compare the three approaches",expanded=True):
                comparison_chart=_comparison_figure(plans,objective)
                if comparison_chart is not None:
                    st.plotly_chart(comparison_chart,width="stretch",config={"displayModeBar":False},key="live_comparison_chart",
                                    alt="Comparison of the three approaches by model-grid coverage and the current sampling objective")
                else:st.info("No comparable metrics are available for these settings.")
                st.caption("Coverage: model-grid cells within 2 km. This is not field accuracy.")
                with st.expander("Comparison values"):
                    st.dataframe(_summary_table(plans),hide_index=True,width="stretch")
                with st.expander("Locations selected by each approach"):
                    comparison_labels={"balanced":"CoastAction","even_coverage":"Spread sites","highest_chlorophyll":"Highest chlorophyll"}
                    st.dataframe([{"Approach":comparison_labels[name],"Site":choice["order"],
                                   "Latitude":round(choice["latitude"],4),"Longitude":round(choice["longitude"],4)}
                                  for name in ("balanced","even_coverage","highest_chlorophyll")
                                  for choice in plans[name]["choices"]],hide_index=True,width="stretch")
            with st.expander("Review and export"):
                st.text_area("Approval or override notes (optional)",key=notes_key,max_chars=2000,
                             help="Notes are saved as supplied; the app does not verify approval or identity.")
                bundle=None
                try:
                    pdf=render_brief(package)
                    inputs=collect_handover_inputs(root,case,candidate,alignment,source_manifest,audit,bathymetry_context)
                    bundle=handover_zip(package,pdf,sample_bytes,inputs)
                    x,y,z=st.columns(3)
                    x.download_button("PDF brief",pdf,file_name="coastaction_sampling_brief.pdf",mime="application/pdf",key="brief_download",width="stretch")
                    y.download_button("Site list (CSV)",sites_csv(package["result"]),file_name="coastaction_sites.csv",mime="text/csv",key="plan_csv_download",width="stretch")
                    z.download_button("Full handover (ZIP)",bundle,file_name="coastaction_handover.zip",mime="application/zip",key="handover_download",width="stretch")
                    st.caption("The handover also contains GeoJSON, configuration, matching audit and source manifest.")
                except (ValueError,OSError,KeyError) as exc:st.error(f"The handover could not be generated: {exc}")
            if st.button("Save plan",key="save_current_plan"):
                try:
                    if bundle is None:raise ValueError("The complete handover is unavailable.")
                    run=save_interactive_plan(root,case,candidate,mission,config,plans,package,bundle)
                    st.success(f"Plan saved: {run.name}")
                except (OSError,ValueError):st.error("The plan could not be saved. Download the handover instead.")
    with evidence_tab:
        st.subheader("Data behind the plan")
        sat=audit["satellite_comparison"];field=audit["field_comparison"]
        matched=field.get("matched_provisional")
        field_check=source_manifest.get('sources',{}).get('field_observations',{}).get('availability_check',{})
        empty_local_query=field_check.get('result')=='empty_subset'
        model_col,sat_col,field_col,seabed_col=st.columns(4)
        with model_col:
            with st.expander(f"Model · {int(water.shape[0])} cells"):
                st.write(f"Model date: {mission.window.start:%d %b %Y} UTC.")
                st.write(f"Source depth: {audit['sources']['model']['depth_m']:.3f} m.")
        with sat_col:
            with st.expander(f"Satellite · {sat['comparable_cells']} matches"):
                st.write("Source date: "+str(sat.get("satellite_valid_time_utc") or "not supplied")[:10]+".")
                if sat.get("satellite_status")=="different_utc_day":st.write("The satellite observation is from a different day than the model.")
                if sat.get("satellite_valid_cells")==0:st.write("No usable satellite values were found in the selected area.")
        with field_col:
            with st.expander(f"Field · {matched if matched is not None else 'none in checked source' if empty_local_query else 'not checked'} matches"):
                if empty_local_query:st.write("No surface chlorophyll-a records were returned for this area and day in the checked Copernicus Baltic latest dataset.")
                elif field.get("CPHL_records")==0:st.write("The supplied file contains no chlorophyll-a measurements; fluorescence is a separate variable.")
                elif field.get("native_quality_screened"):st.write("Original field files were checked for time, position, depth and chlorophyll quality. Measurement-specific positions are used.")
                else:st.write("Field observations are compared when time, depth, location and value-quality rules are met. The portal export lacks native time, position and depth quality flags.")
        with seabed_col:
            with st.expander("Seabed · EMODnet 2022" if seabed_available else "Seabed · unavailable"):
                if seabed_available:
                    st.write("2022 mean terrain grid, resampled to 7.5 arc-seconds; elevations are read from the containing pixel.")
                    st.write("The EMODnet product describes depths in metres relative to lowest astronomical tide. The WCS unit label is inconsistent; the original metadata and cross-check are retained.")
                    st.caption("Generalised grid; not a navigation chart or verification of access and safety.")
                else:st.write("The bundled regional seabed grid does not cover this full case or could not be verified.")
        if field.get("native_quality_screened") and (alignment/"field_screened.csv").is_file():
            with st.expander("Find more field-observation dates"):
                try:
                    path=alignment/"field_screened.csv"
                    if digest(path)!=audit["artifact_sha256"]["field_screened.csv"]:raise ValueError("The screened field file changed.")
                    date_rows=available_field_dates(pd.read_csv(path),original_mission,
                                                    json.loads((alignment/"rules.json").read_text())["maximum_field_depth_difference_m"],
                                                    audit["sources"]["model"]["depth_m"])
                    st.write(f"{len(date_rows)} dates contain quality-screened surface measurements in this area.")
                    st.dataframe([{"Date (UTC)":r["date_utc"],"Records":r["quality_screened_records"],"Platforms":r["platforms"],
                                   "Status":"Current data case" if r["is_current_case_day"] else "Field records only; gridded match not checked"}
                                  for r in date_rows[:25]],hide_index=True,width="stretch")
                    st.caption("These are candidate dates from the archived field files. Dates other than the current case are not yet matched to model or satellite data.")
                    if date_rows:st.download_button("Download field-date inventory",pd.DataFrame(date_rows).to_csv(index=False).encode(),
                        file_name="coastaction_field_dates.csv",mime="text/csv",key="field_dates_download")
                except (OSError,ValueError,KeyError,pd.errors.ParserError) as exc:st.warning(f"Field dates could not be checked: {exc}")
        if matched:
            rows=pd.read_csv(alignment/"field_match_audit.csv")
            rows=rows.loc[rows.comparison_status=="matched_provisional"]
            field_label="quality-screened" if field.get("native_quality_screened") else "provisional"
            with st.expander(f"View {matched} {field_label} field measurement{'s' if matched!=1 else ''}",expanded=True):
                st.dataframe([{"Time (UTC)":r.time_utc,"Field chlorophyll (µg/L)":r.matched_field_chlorophyll_ug_l,
                               "Model chlorophyll (µg/L)":r.matched_model_chlorophyll_ug_l,
                               "Depth (m)":r.depth,"Distance to model (m)":round(r.distance_to_model_m),
                               "Value quality":r.value_qc} for r in rows.itertuples()],hide_index=True,width="stretch")
                st.caption("Context only: instantaneous samples and daily model means.")
                if any(abs(r.matched_model_chlorophyll_ug_l-r.matched_field_chlorophyll_ug_l)>
                       max(1,.5*max(r.matched_model_chlorophyll_ug_l,r.matched_field_chlorophyll_ug_l)) for r in rows.itertuples()):
                    st.info("Some field and model values differ substantially.")
        selected=st.session_state.get("selected_plan_site")
        row=next((x for x in package["result"]["selected_sites"] if x["site_id"]==selected),None) if package else None
        if row:
            st.subheader("Selected site")
            st.write(f"Site {row['order']} · {row['latitude']:.4f}°, {row['longitude']:.4f}°")
            st.plotly_chart(_evidence_figure(row,plan_kind),width="stretch",config={"displayModeBar":False},key="site_evidence_chart")
            st.caption(f"Model valid {row['model_valid_time_utc']} · model depth {row['model_depth_m']:.3f} m · sample target {mission.depth.target_m:g} m.")
            if plan_kind!="original":st.caption("The area threshold comes from the original model; the update is an experimental estimate.")
            st.write(row["reason"])
            st.caption(f"Satellite: {row['satellite_status'].replace('_',' ')} · matched field records: {row['field_matches']} · source: {row['model_dataset_id']} / {row['model_version']}")
            selected_evidence=package["result"]["selected_evidence"][selected]
            if row["satellite_valid_time_utc"]:
                difference=row["satellite_time_difference_hours"]
                age=(f" · {abs(difference)/24:g} days {'earlier' if difference<0 else 'later'} than the model" if difference is not None and difference!=0 else "")
                st.caption(f"Satellite valid time: {row['satellite_valid_time_utc']}{age} · optical-surface support.")
            field_records=selected_evidence["field"]["matched_records"]
            if field_records:
                st.write("Matched field measurements")
                st.dataframe([{"Time (UTC)":r["time_utc"],"Chlorophyll (µg/L)":r["value_ug_l"],
                               "Depth (m)":r["sample_depth_m"],"Distance to model (m)":round(r["distance_m"],1),
                               "Value quality":r["value_qc"]} for r in field_records],hide_index=True,width="stretch")
                st.caption("Instantaneous field samples and daily model means have different support.")
            if update_record:
                measurements=[s for s in update_record["validation"]["accepted"] if s["site_id"]==selected]
                if measurements:
                    label=("Simulated sample" if plan_kind=="experimental_simulation" else
                           "Archived field sample" if update_record.get("sample_source")=="archived_field_replay" else "Uploaded sample")
                    st.caption(f"{label}: {measurements[0]['chlorophyll_ug_l']:.2f} µg/L at {measurements[0]['time_utc']}.")
        with st.expander("Sources, matching rules and site evidence"):
            st.json({"model":audit["sources"]["model"],"satellite":sat,"field":field},expanded=False)
            site=st.session_state.get("selected_plan_site")
            if site in evidence and any(r["site_id"]==site for r in plan["choices"]):
                st.write("Evidence for the site selected in Plan")
                st.json(evidence[site],expanded=False)
            st.download_button("Download matching audit",(alignment/"audit.json").read_bytes(),file_name="matching_audit.json",mime="application/json",key="audit_download")
            st.download_button("Download all candidate evidence",(candidate/"candidates.csv").read_bytes(),file_name="candidate_cells.csv",mime="text/csv",key="all_candidates_download")
        _import_view(root,base)
    with update_tab:
        _measurement_comparison_view(case,candidate,original_mission,df,evidence,audit,adaptive_config,context_hash)
        if objective=="Explore chlorophyll":
            with st.expander("Update plan · experimental",expanded=bool(st.session_state.get("sample_update"))):
                _update_view(root,case,candidate,original_mission,df,config,adaptive_config,original_plans,context_hash,alignment,audit)
        _multicase_view(root,cases)
        _benchmark_view(root,case,evaluation)
    render_dolphin()
