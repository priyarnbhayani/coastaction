"""The PDF, CSV, GeoJSON and UI share one structured plan result."""
import csv,hashlib,json,shutil,subprocess,zipfile
from io import BytesIO,StringIO
import pytest
import pandas as pd
from test_planning_adaptive import inputs
from coastaction.exports.handover import make_handover,sites_csv,sites_geojson,handover_zip
from coastaction.exports.brief import render_brief
from coastaction.mission import Mission
from coastaction.planning.engine import compare_methods
from coastaction.planning.runs import simulation_example
from coastaction.ui.workspace import _model_map,_evidence_figure,_selected_site_from_map,_summary_table,_comparison_figure


def context(inputs):
    df,mission,config,adaptive=inputs
    evidence={}
    for row in df.itertuples():
        evidence[row.site_id]={"site_id":row.site_id,"location":{"latitude":row.latitude,"longitude":row.longitude,"crs":"EPSG:4326"},
            "model_source":{"chlorophyll":row.chlorophyll_ug_l,"valid_time_utc":row.model_valid_time_utc,
                "depth_m":row.model_depth_m,"dataset_id":row.model_source_dataset,"version":row.model_source_version,
                "original_sha256":"a"*64},
            "comparison":{"threshold_ug_l":row.comparison_threshold_ug_l,"percentile":75.},
            "satellite":{"status":"not_available"},"field":{"matched_records":[]}}
    audit={"sources":{"model":{"valid_time_utc":mission.window.start.isoformat(),"depth_m":.501646,"forecast_issue_time":None}},
           "satellite_comparison":{"satellite_status":"not_provided","comparable_cells":0},
           "field_comparison":{"matched_provisional":None}}
    return df,mission,config,adaptive,evidence,audit


def text_from_pdf(pdf):
    try:
        from pypdf import PdfReader
    except ImportError:
        pass
    else:
        return "\n".join(page.extract_text() for page in PdfReader(BytesIO(pdf)).pages)
    if shutil.which("pdftotext") is None:pytest.skip("System PDF text extraction is unavailable.")
    result=subprocess.run(["pdftotext","-layout","-","-"],input=pdf,capture_output=True,check=True)
    return result.stdout.decode()


def test_site_exports_and_pdf_use_identical_values(inputs):
    df,mission,config,_,evidence,audit=context(inputs)
    plans=compare_methods(df,mission,config)
    assert all('Mean distance to a site' in row for row in _summary_table(plans))
    package=make_handover("case","candidate",mission,config,plans,evidence,{"sources":{}},audit,
                          "Reviewed by operator; access remains to be checked.")
    result=package["result"]
    csv_rows=list(csv.DictReader(StringIO(sites_csv(result).decode())))
    geo=sites_geojson(result)
    pdf=render_brief(package)
    assert pdf.startswith(b"%PDF") and len(csv_rows)==len(result["selected_sites"])==4
    map_figure=_model_map(df,plans["balanced"])
    assert map_figure.layout.clickmode=="event+select"
    assert list(map_figure.data[1].x)==[r["longitude"] for r in result["selected_sites"]]
    assert list(map_figure.data[1].y)==[r["latitude"] for r in result["selected_sites"]]
    first_id=plans["balanced"]["selected_site_ids"][0]
    assert _selected_site_from_map({"selection":{"points":[{"customdata":first_id}]}},plans["balanced"]["choices"])==first_id
    assert _selected_site_from_map({"selection":{"points":[{"customdata":[first_id]}]}},plans["balanced"]["choices"])==first_id
    assert _selected_site_from_map({"selection":{"points":[{"x":25.1,"y":60.1}]}},plans["balanced"]["choices"]) is None
    assert _selected_site_from_map({"selection":{"points":[{"customdata":"UNKNOWN"}]}},plans["balanced"]["choices"]) is None
    satellite=df.copy();satellite['satellite_chlorophyll_ug_l']=float('nan')
    satellite.loc[satellite.index[0],'satellite_chlorophyll_ug_l']=2.5
    field=pd.DataFrame([{'latitude':float(df.latitude.iloc[0]),'longitude':float(df.longitude.iloc[0]),'matched_field_chlorophyll_ug_l':1.2}])
    sat_figure=_model_map(satellite,plans['balanced'],'satellite',field)
    assert pd.DataFrame(sat_figure.data[0].z).stack().dropna().tolist()==[2.5]
    assert list(sat_figure.data[-1].customdata)==[1.2]
    first=result["selected_sites"][0]
    chart=_evidence_figure(first,"original")
    assert list(chart.data[0].y)==[first["model_chlorophyll_ug_l"],first["within_area_threshold_ug_l"]]
    assert first["model_valid_time_utc"]==mission.window.start.isoformat()
    for row,csv_row,feature in zip(result["selected_sites"],csv_rows,geo["features"]):
        assert csv_row["site_id"]==row["site_id"]
        assert float(csv_row["model_chlorophyll_ug_l"])==row["model_chlorophyll_ug_l"]
        assert feature["geometry"]["coordinates"]==[row["longitude"],row["latitude"]]
        assert feature["properties"]["reason"]==row["reason"]
    text=text_from_pdf(pdf)
    for row in result["selected_sites"]:
        assert f"{row['latitude']:.4f}" in text and f"{row['model_chlorophyll_ug_l']:.2f}" in text
    assert "Reviewed by operator" in text and "not independently verified" in text
    archive=handover_zip(package,pdf,verified_inputs={"data/example.txt":b"synthetic fixture"})
    with zipfile.ZipFile(BytesIO(archive)) as z:
        assert {"sampling_brief.pdf","sites.csv","sites.geojson","mission.json","planner_settings.json",
                "source_manifest.json","matching_audit.json","run_result.json","handover_manifest.json","data/example.txt"}<=set(z.namelist())
        assert z.read("sites.csv")==sites_csv(result)
        manifest=json.loads(z.read("handover_manifest.json"))
        assert hashlib.sha256(z.read("sampling_brief.pdf")).hexdigest()==manifest["files_sha256"]["sampling_brief.pdf"]


def test_source_evidence_mismatch_is_rejected(inputs):
    df,mission,config,_,evidence,audit=context(inputs)
    plans=compare_methods(df,mission,config)
    first=plans["balanced"]["selected_site_ids"][0]
    evidence[first]["model_source"]["chlorophyll"]+=1
    with pytest.raises(ValueError,match="does not match"):make_handover("c","d",mission,config,plans,evidence,{},audit)


def test_comparison_values_match_screen_and_pdf(inputs):
    df,mission,config,_,evidence,audit=context(inputs)
    df=df.copy()
    df["satellite_comparison_status"]="matched_context_only"
    df["satellite_chlorophyll_ug_l"]=df.chlorophyll_ug_l+2.0
    for row in df.itertuples():
        evidence[row.site_id]["satellite"]={"status":"matched_context_only",
            "chlorophyll_ug_l":row.satellite_chlorophyll_ug_l,"valid_time_utc":mission.window.start.isoformat()}
    settings={**config,"priority_objective":"source_difference"}
    plans=compare_methods(df,mission,settings)
    package=make_handover("case","candidate",mission,settings,plans,evidence,{"sources":{}},audit)
    screen=_summary_table(plans)
    chart=_comparison_figure(plans,"Check source differences")
    text=text_from_pdf(render_brief(package))
    for result,display,trace in zip(package["result"]["comparisons"],screen,chart.data):
        assert result["label"]==display["Approach"]
        assert display["Grid coverage"]==f"{result['coverage_fraction']:.1%}"
        assert trace.x[0]==pytest.approx(result["coverage_fraction"]*100)
        assert trace.y[0]==pytest.approx(result["mean_source_difference_ug_l"])
        assert f"{result['mean_source_difference_ug_l']:.2f} µg/L" in display["Mean source difference"]
        assert result["label"] in text and f"{result['coverage_fraction']:.1%}" in text
        assert f"{result['mean_source_difference_ug_l']:.2f}" in text
        assert f"{result['comparable_site_count']}/{result['selected_count']} sites" in text


def test_simulated_update_export_keeps_sample_and_label(inputs):
    df,mission,config,adaptive,evidence,audit=context(inputs)
    update=simulation_example(df,mission,config,adaptive)["result"]
    amended=Mission.model_validate(update["updated_mission"])
    values={r["site_id"]:r["conditioned_median_ug_l"] for r in update["model"]["predictions"]}
    plans=compare_methods(df,amended,config,values)
    sample_bytes=b"synthetic input used only by this software test\n"
    reference={"run_id":"simulated-test","sample_sha256":hashlib.sha256(sample_bytes).hexdigest()}
    package=make_handover("case","candidate",amended,config,plans,evidence,{},audit,
                          plan_kind="experimental_simulation",update=update,update_reference=reference,adaptive_settings=adaptive)
    pdf=render_brief(package)
    assert "SIMULATED UPDATE" in text_from_pdf(pdf)
    archive=handover_zip(package,pdf,sample_bytes,{"data/example.txt":b"fixture"})
    with zipfile.ZipFile(BytesIO(archive)) as z:
        assert z.read("samples_original.csv")==sample_bytes and {"sample_update.json","adaptive_settings.json"}<=set(z.namelist())
    with pytest.raises(ValueError,match="differs"):handover_zip(package,pdf,b"tampered",{"data/example.txt":b"fixture"})
