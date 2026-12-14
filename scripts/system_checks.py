"""Run the release checks and save an evidence-backed system report."""
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,tempfile,xml.etree.ElementTree as ET,zipfile
from datetime import datetime,timezone
from io import BytesIO,StringIO
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"scripts"))
from check_environment import check_environment
from coastaction.data.cache import verify_case
from coastaction.evidence.case import verify_alignment
from coastaction.evaluation.freeze import verify_frozen
from coastaction.planning.runs import verify_plan_run
from coastaction.planning.engine import compare_methods
from coastaction.mission import load_mission
from coastaction.exports.records import create_run_dir,digest,environment,write_json
from coastaction.exports.handover import make_handover,collect_handover_inputs,handover_zip,sites_csv,sites_geojson
from coastaction.exports.brief import render_brief
import pandas as pd


def test_details(path):
    root=ET.parse(path).getroot();results=[]
    for case in root.findall(".//testcase"):
        failure=case.find("failure");error=case.find("error");skip=case.find("skipped")
        status="failed" if failure is not None else ("error" if error is not None else ("skipped" if skip is not None else "passed"))
        detail=failure if failure is not None else (error if error is not None else skip)
        results.append({"case":case.get("classname","")+"::"+case.get("name",""),
                        "expected":"pass","observed":status,
                        "detail":detail.get("message") if detail is not None else None})
    return results


def run_checks(case: Path,evaluation: Path,plan_run: Path):
    run=create_run_dir(ROOT/"runs/system_checks")
    checks=[];failures=[]
    def check(name,expected,fn):
        try:
            observed=fn()
            checks.append({"case":name,"expected":expected,"observed":observed,"status":"passed"})
            return observed
        except Exception as exc:
            checks.append({"case":name,"expected":expected,"observed":f"{type(exc).__name__}: {exc}","status":"failed"})
            failures.append(name)
            return None
    def environment_check():
        issues=check_environment(ROOT)
        if issues:raise ValueError("; ".join(issues))
        return "Python and all applicable locked package versions match."
    check("pinned_environment","Every installed dependency matches requirements.lock.",environment_check)
    def source_check():
        result=verify_case(ROOT,case)
        if not result["model_case_usable"]:raise ValueError("Model case is not usable.")
        return {"raw_and_processed_checksums_match":True,"normalised_values_match_raw":True}
    check("source_and_normalisation","Cached model checksums and every extracted/normalised value match the source.",source_check)
    candidate_id=json.loads((evaluation/"manifest.json").read_text())["candidates_id"]
    candidate=case/"candidates"/candidate_id
    align_id=json.loads((candidate/"manifest.json").read_text())["alignment_id"]
    alignment=case/"alignments"/align_id
    def matching_check():
        a=verify_alignment(alignment,case)
        return {"matched_satellite_cells":a["satellite_comparison"]["comparable_cells"],
                "matched_field_records":a["field_comparison"].get("matched_provisional"),
                "note":"Unmatched or absent observations are recorded, not treated as zero environmental signal."}
    check("source_matching","Matching rules and row-level source comparisons reproduce.",matching_check)
    check("frozen_benchmark","The fixed split, cases and baseline reproduce.",lambda:verify_frozen(ROOT,case,evaluation)["split_counts"])
    def plan_check():
        result=verify_plan_run(ROOT,case,plan_run)
        states={name:plan["status"] for name,plan in result["plans"].items()}
        if any(x!="complete" for x in states.values()):raise ValueError(f"Default plan did not complete: {states}")
        return {"methods":states,"development_cases":result["development_cases"],"sample_update":result["simulation_status"]}
    check("baselines_and_planner","Default methods and all frozen development cases reproduce.",plan_check)
    def export_check():
        mission=load_mission(case/"mission.json")
        settings=json.loads((ROOT/"config/planner.json").read_text())
        data=pd.read_csv(candidate/"candidates.csv")
        plans=compare_methods(data,mission,settings)
        evidence={r["site_id"]:r for r in json.loads((candidate/"evidence.json").read_text())}
        source=json.loads((case/"sources_manifest.json").read_text());audit=json.loads((alignment/"audit.json").read_text())
        package=make_handover(case.name,candidate.name,mission,settings,plans,evidence,source,audit,software=environment(ROOT))
        result=package["result"];pdf=render_brief(package)
        inputs=collect_handover_inputs(ROOT,case,candidate,alignment,source,audit)
        archive=handover_zip(package,pdf,verified_inputs=inputs)
        csv_rows=list(csv.DictReader(StringIO(sites_csv(result).decode())))
        geo=sites_geojson(result)
        if len(csv_rows)!=len(result["selected_sites"]) or len(geo["features"])!=len(csv_rows):raise ValueError("Export site counts disagree.")
        for row,csv_row,feature in zip(result["selected_sites"],csv_rows,geo["features"]):
            if csv_row["site_id"]!=row["site_id"] or float(csv_row["model_chlorophyll_ug_l"])!=row["model_chlorophyll_ug_l"]:
                raise ValueError("CSV and plan values differ.")
            if feature["geometry"]["coordinates"]!=[row["longitude"],row["latitude"]]:raise ValueError("GeoJSON coordinates differ.")
        if not pdf.startswith(b"%PDF"):raise ValueError("PDF header is invalid.")
        if shutil.which("pdftotext"):
            extracted=subprocess.run(["pdftotext","-layout","-","-"],input=pdf,capture_output=True,check=True).stdout.decode()
            for row in result["selected_sites"]:
                if f"{row['latitude']:.4f}" not in extracted or f"{row['model_chlorophyll_ug_l']:.2f}" not in extracted:
                    raise ValueError("PDF and plan values differ.")
            pdf_text_check="passed"
        else:pdf_text_check="unavailable: pdftotext not installed"
        with zipfile.ZipFile(BytesIO(archive)) as z:
            if z.testzip() is not None:raise ValueError("Handover ZIP integrity failed.")
            manifest=json.loads(z.read("handover_manifest.json"))
            for name,sha in manifest["files_sha256"].items():
                if hashlib.sha256(z.read(name)).hexdigest()!=sha:raise ValueError("Handover file checksum mismatch.")
        (run/"example_brief.pdf").write_bytes(pdf)
        (run/"example_handover.zip").write_bytes(archive)
        return {"sites":len(csv_rows),"pdf_text_check":pdf_text_check,"handover_files":len(manifest["files_sha256"]),
                "result_sha256":result["result_sha256"]}
    exported=check("consistent_exports","PDF, CSV, GeoJSON and source bundle use the same site results.",export_check)
    if exported and exported["pdf_text_check"]!="passed":failures.append("pdf_text_validation_unavailable")
    junit=run/"pytest_results.xml"
    proc=subprocess.run([sys.executable,"-m","pytest","-q","--junitxml",str(junit)],cwd=ROOT,text=True,
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env={**os.environ,"PYTHONHASHSEED":"0"})
    (run/"pytest_output.txt").write_text(proc.stdout,encoding="utf-8")
    if junit.exists():tests=test_details(junit)
    else:tests=[];failures.append("pytest_report_missing")
    if proc.returncode!=0:failures.append("automated_tests")
    if any(t["observed"]=="skipped" and "test_handover" in t["case"] for t in tests):
        failures.append("handover_test_skipped")
    offline=[t for t in tests if t["case"].endswith("test_plan_run_and_streamlit_workspace")]
    offline_pass=bool(offline and offline[0]["observed"]=="passed")
    checks.append({"case":"offline_cached_app","expected":"The cached workspace renders with socket connections blocked.",
                   "observed":"passed" if offline_pass else "not passed","status":"passed" if offline_pass else "failed"})
    if not offline_pass:failures.append("offline_cached_app")
    report={"created_at_utc":datetime.now(timezone.utc).isoformat(),"case_id":case.name,
            "evaluation_id":evaluation.name,"plan_id":plan_run.name,"checks":checks,
            "test_summary":{"total":len(tests),"passed":sum(t["observed"]=="passed" for t in tests),
                            "failed":sum(t["observed"] in ("failed","error") for t in tests),
                            "skipped":sum(t["observed"]=="skipped" for t in tests),"exit_code":proc.returncode},
            "tests":tests,"failures":failures,"status":"passed" if not failures else "failed",
            "scientific_limitations":["No independent matched field chlorophyll validation for the bundled forecast.",
                "The bundled adaptive update is simulated and uncertainty is not calibrated.",
                "Operator access and route feasibility are not established."],
            "browser_visual_review":"Not performed by this automated check.",
            "environment":environment(ROOT)}
    write_json(run/"system_report.json",report)
    lines=["COASTACTION SYSTEM CHECK",f"Status: {report['status'].upper()}",
           f"Tests: {report['test_summary']['passed']} passed, {report['test_summary']['failed']} failed, {report['test_summary']['skipped']} skipped.",""]
    for item in checks:
        lines.extend([item["case"].replace("_"," ").title(),f"Expected: {item['expected']}",
                      "Observed: "+(json.dumps(item["observed"],ensure_ascii=False) if isinstance(item["observed"],dict) else str(item["observed"])),
                      f"Status: {item['status']}",""])
    lines.extend(["Individual test outcomes: system_report.json and pytest_results.xml.",
                  "Scientific limitations:",*[f"- {x}" for x in report["scientific_limitations"]],
                  "Browser visual appearance was not checked by this automated report."])
    (run/"system_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    artifacts={p.name:digest(p) for p in run.iterdir() if p.is_file()}
    write_json(run/"manifest.json",{"kind":"system_checks","status":report["status"],"artifacts_sha256":artifacts})
    return run,report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",type=Path,required=True)
    parser.add_argument("--evaluation",type=Path,required=True)
    parser.add_argument("--plan",type=Path,required=True)
    args=parser.parse_args()
    directory,report=run_checks(args.case.resolve(),args.evaluation.resolve(),args.plan.resolve())
    print(f"System checks: {report['status']}; report: {directory}")
    print(f"Tests: {report['test_summary']}")
    sys.exit(0 if report["status"]=="passed" else 1)
