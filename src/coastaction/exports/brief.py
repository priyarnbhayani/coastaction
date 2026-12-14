"""Generate a compact evidence-linked PDF sampling brief offline."""
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle,getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,KeepTogether,PageBreak

NAVY=colors.HexColor("#17384a");TEAL=colors.HexColor("#087f8c")
INK=colors.HexColor("#20343e");MUTED=colors.HexColor("#5a6c73");PALE=colors.HexColor("#edf5f5")


def _fonts():
    base=Path(reportlab.__file__).resolve().parent/"fonts"
    if "CoastVera" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("CoastVera",str(base/"Vera.ttf")))
        pdfmetrics.registerFont(TTFont("CoastVeraBold",str(base/"VeraBd.ttf")))


def _p(text,style):
    return Paragraph(escape(str(text)).replace("\n","<br/>"),style)


def render_brief(package):
    _fonts()
    result=package["result"];mission=result["mission"];settings=result["planner_settings"]
    sites=result["selected_sites"];metrics=result["plans"]["balanced"]["model_only_metrics"]
    model=result["source_summary"]["model"];sat=result["source_summary"]["satellite"];field=result["source_summary"]["field"]
    out=BytesIO()
    doc=SimpleDocTemplate(out,pagesize=A4,leftMargin=19*mm,rightMargin=19*mm,topMargin=20*mm,bottomMargin=20*mm,
                          title="CoastAction sampling brief",author="CoastAction")
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoastKicker",fontName="CoastVeraBold",fontSize=8,leading=10,textColor=TEAL,spaceAfter=6))
    styles.add(ParagraphStyle(name="CoastTitle",fontName="CoastVeraBold",fontSize=20,leading=24,textColor=NAVY,spaceAfter=5))
    styles.add(ParagraphStyle(name="CoastSub",fontName="CoastVera",fontSize=9.2,leading=14,textColor=MUTED,spaceAfter=9))
    styles.add(ParagraphStyle(name="CoastHeading",fontName="CoastVeraBold",fontSize=10,leading=14,textColor=NAVY,spaceBefore=9,spaceAfter=5))
    styles.add(ParagraphStyle(name="CoastBody",fontName="CoastVera",fontSize=8.4,leading=12.4,textColor=INK,spaceAfter=5,splitLongWords=1))
    styles.add(ParagraphStyle(name="CoastSmall",fontName="CoastVera",fontSize=7.1,leading=10,textColor=INK,splitLongWords=1))
    styles.add(ParagraphStyle(name="CoastTableHead",fontName="CoastVeraBold",fontSize=7.1,leading=9,textColor=colors.white))
    styles.add(ParagraphStyle(name="CoastLabel",fontName="CoastVeraBold",fontSize=7.2,leading=10,textColor=MUTED))
    p=lambda t:_p(t,styles["CoastBody"])
    small=lambda t:_p(t,styles["CoastSmall"])
    head=lambda t:_p(t,styles["CoastHeading"])
    kind=result["plan_kind"]
    status="MODEL-BASED PLAN FOR REVIEW"
    if kind=="experimental_simulation":status="SIMULATED UPDATE - NOT REAL FIELD DATA"
    elif kind=="experimental_real_samples":status="EXPERIMENTAL UPDATE - NOT VALIDATED"
    flow=[_p("COASTACTION  /  SAMPLING BRIEF",styles["CoastKicker"]),
          _p(mission["name"],styles["CoastTitle"]),
          _p(status,styles["CoastSub"])]
    flow += [p(mission["question"])]
    grid=[
        [_p("STUDY AREA",styles["CoastLabel"]),_p("VALID DAY (UTC)",styles["CoastLabel"]),
         _p("SAMPLE DEPTH",styles["CoastLabel"]),_p("VISIT BUDGET",styles["CoastLabel"])],
        [small(mission["region"]["name"]),small(mission["window"]["start"][:10]),
         small(f"{mission['depth']['target_m']:g} m"),small(str(mission["constraints"]["sample_capacity"]))]]
    overview=Table(grid,colWidths=[58*mm,39*mm,34*mm,35*mm])
    overview.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),PALE),("VALIGN",(0,0),(-1,-1),"TOP"),
         ("TOPPADDING",(0,0),(-1,0),8),("BOTTOMPADDING",(0,0),(-1,0),2),
         ("TOPPADDING",(0,1),(-1,1),2),("BOTTOMPADDING",(0,1),(-1,1),9)]))
    flow += [overview,head("Selected sites")]
    cells=[[_p("SITE",styles["CoastTableHead"]),_p("LAT / LON",styles["CoastTableHead"]),
            _p("MODEL µg/L",styles["CoastTableHead"])]]
    if kind!="original":cells[0].append(_p("UPDATE µg/L",styles["CoastTableHead"]))
    cells[0].append(_p("WHY IT IS INCLUDED",styles["CoastTableHead"]))
    for row in sites:
        cells.append([small(str(row["order"])),small(f"{row['latitude']:.4f}\n{row['longitude']:.4f}"),
                      small(f"{row['model_chlorophyll_ug_l']:.2f}")])
        if kind!="original":cells[-1].append(small(f"{row['decision_chlorophyll_ug_l']:.2f}"))
        cells[-1].append(small(row["reason"]))
    widths=[13,34,24,24,71] if kind!="original" else [13,38,28,87]
    table=Table(cells,colWidths=[x*mm for x in widths],repeatRows=1,hAlign="LEFT")
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f5f9fa")]),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("LINEBELOW",(0,0),(-1,0),.4,NAVY),
        ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
    flow.append(table)
    for row in sites:
        other=[]
        if row["satellite_status"]=="matched_context_only" and row["satellite_chlorophyll_ug_l"] is not None:
            other.append(f"satellite optical-surface estimate {row['satellite_chlorophyll_ug_l']:.2f} µg/L ({row['satellite_valid_time_utc']})")
        if row.get("seabed_grid_depth_below_lat_m") is not None:
            other.append(f"EMODnet 2022 seabed grid {row['seabed_grid_depth_below_lat_m']:.1f} m below LAT")
        elif row.get("seabed_grid_status")=="at_or_above_datum":
            other.append("seabed grid at or above its reference level")
        observations=result["selected_evidence"][row["site_id"]]["field"]["matched_records"]
        for observation in observations:
            other.append(f"field {observation['value_ug_l']:.2f} µg/L at {observation['time_utc']} "
                         f"(depth {observation['sample_depth_m']:g} m; distance {observation['distance_m']:.0f} m)")
        if other:
            support=" Field and model supports differ." if observations else ""
            flow.append(small(f"Site {row['order']}: "+"; ".join(other)+"."+support))
    if kind!="original":
        flow.append(Spacer(1,4*mm))
        flow.append(p("The UPDATE values are experimental and not independently validated. The original model values remain unchanged."))
    objective="model–satellite difference" if settings.get('priority_objective')=='source_difference' else "within-area chlorophyll rank"
    flow += [head("Decision basis"),p(f"Objective: {objective}. Signal weight {settings['signal_weight']:.0%}; coverage weight {settings['coverage_weight']:.0%}. "
       f"Minimum spacing {mission['constraints']['minimum_spacing_m']/1000:g} km. "
       f"Each site's coverage counts previously uncovered valid model-cell centres within {settings['coverage_radius_m']/1000:g} km.")]
    if settings.get("exclusion_rectangle"):
        r=settings["exclusion_rectangle"]
        flow.append(p(f"User-defined exclusion rectangle (EPSG:4326): {r['west']:.4f}° to {r['east']:.4f}° longitude, "
                      f"{r['south']:.4f}° to {r['north']:.4f}° latitude. Candidate centres on or inside the boundary are excluded."))
    if metrics is not None:
        flow.append(p(f"Model-grid coverage: {metrics['coverage_fraction']:.1%}. "
                      f"Selected sites above the within-area {sites[0]['comparison_percentile']:g}th-percentile model threshold "
                      f"of {sites[0]['within_area_threshold_ug_l']:.2f} µg/L: "
                      f"{metrics['elevated_visit_count']} of {len(sites)}. These are model-based indicators, not measured field performance."))
    comparisons=result.get("comparisons",[])
    if comparisons:
        # Keep the comparison and source context together on a readable second page.
        flow.append(PageBreak())
        difference_mode=settings.get("priority_objective")=="source_difference"
        header=["APPROACH","GRID COVERAGE",("MEAN SOURCE GAP" if difference_mode else "ABOVE THRESHOLD")]
        rows=[[_p(x,styles["CoastTableHead"]) for x in header]]
        for item in comparisons:
            coverage=f"{item['coverage_fraction']:.1%}" if item["coverage_fraction"] is not None else "—"
            value=(f"{item['mean_source_difference_ug_l']:.2f} µg/L ({item['comparable_site_count']}/{item['selected_count']} sites)" if item["mean_source_difference_ug_l"] is not None else "—") if difference_mode else (str(item["elevated_visit_count"]) if item["elevated_visit_count"] is not None else "—")
            rows.append([small(item["label"]),small(coverage),small(value)])
        flow.append(head("Comparison with simpler approaches"))
        comparison_table=Table(rows,colWidths=[65*mm,48*mm,53*mm],repeatRows=1,hAlign="LEFT")
        comparison_table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f5f9fa")]),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
        flow.append(comparison_table)
        flow.append(p("All approaches use the same budget, eligible sites and current site rules. These are model-grid comparisons, not proof of field performance."))
    flow += [head("Evidence and limitations")]
    sat_status=str(sat.get("satellite_status","not provided")).replace("_"," ")
    field_count=field.get("matched_provisional")
    field_text="not checked" if field_count is None else str(field_count)
    model_time=str(model.get("valid_time_utc") or "unknown").replace("T"," ").replace("+00:00"," UTC")
    depth=model.get("depth_m");depth_label=f"{float(depth):.3f} m" if depth is not None else "unknown"
    flow.append(p(f"Model valid time: {model_time}; model layer: {depth_label}. "
                  f"Forecast issue time: {model.get('forecast_issue_time') or 'unknown'}."))
    flow.append(p(f"Satellite: {sat_status}; comparable model cells: {sat.get('comparable_cells','not checked')}. "
                  f"Comparable field chlorophyll records: {field_text}."))
    if result["source_summary"].get("bathymetry"):
        screen=settings.get("bathymetry_screen",{})
        flow.append(p("EMODnet 2022 provides generalised seabed-grid context. " +
            (f"New and required sites shallower than {screen['minimum_depth_m']:g} m and missing grid cells are screened out; completed visits remain recorded. " if screen.get("enabled") else "The seabed screen is off. ")+
            "The grid is not a navigation chart and does not verify site access or safety."))
    flow.append(p("The selected locations require operator review of access and safety. Independent field accuracy, ecological status and route feasibility have not been established."))
    flow.append(head("Source and review record"))
    if sites:
        flow.append(p(f"Model dataset: {sites[0]['model_dataset_id']} / version {sites[0]['model_version']}."))
        sha=sites[0]["model_original_sha256"] or "not available"
        flow.append(small("Original model SHA-256: "+sha))
    flow.append(Spacer(1,2*mm))
    flow.append(p("Operator review / override notes: "+(result["review"]["notes"] or "None recorded.")))
    flow.append(p("Approval is not independently verified. Required, excluded and completed site IDs are recorded in the accompanying mission configuration."))
    def footer(canvas,document):
        canvas.saveState();w,h=A4;canvas.setStrokeColor(colors.HexColor("#cfdddf"));canvas.line(19*mm,15*mm,w-19*mm,15*mm)
        canvas.setFont("CoastVera",7);canvas.setFillColor(MUTED)
        canvas.drawString(19*mm,10.5*mm,"COASTACTION  |  SAMPLING BRIEF")
        canvas.drawRightString(w-19*mm,10.5*mm,f"{result['result_sha256'][:12]}   |   {document.page}")
        canvas.restoreState()
    doc.build(flow,onFirstPage=footer,onLaterPages=footer)
    return out.getvalue()
