"""One evidence-linked result used by the interface and every export."""
from io import BytesIO,StringIO
from pathlib import Path
import csv,json,math,zipfile
from coastaction.exports.records import canonical_hash
from coastaction.data.cache import case_file


def compare_plan_summaries(plans):
    """Use the same measured quantities for the interface and the brief."""
    labels={"balanced":"CoastAction","even_coverage":"Spread sites","highest_chlorophyll":"Highest chlorophyll"}
    rows=[]
    for method in ("balanced","even_coverage","highest_chlorophyll"):
        plan=plans[method]
        complete=plan["status"]=="complete"
        metrics=(plan.get("model_only_metrics") or {}) if complete else {}
        choices=plan["choices"] if complete else []
        differences=[c["source_difference_ug_l"] for c in choices if c.get("source_difference_ug_l") is not None]
        rows.append({"method":method,"label":labels[method],"status":plan["status"],
                     "selected_count":len(choices),"coverage_fraction":metrics.get("coverage_fraction"),
                     "mean_nearest_visit_distance_m":metrics.get("mean_nearest_visit_distance_m"),
                     "elevated_visit_count":metrics.get("elevated_visit_count"),
                     "mean_source_difference_ug_l":sum(differences)/len(differences) if differences else None,
                     "comparable_site_count":len(differences)})
    return rows


def reason_text(choice):
    if choice["role"]=="completed":return "Already sampled; retained within the total visit budget."
    if choice["role"]=="required":return "Included because the operator marked this site as required."
    if choice["reason_code"]=="recovery_avoids_greedy_dead_end":
        return "An earlier higher-priority choice left too few spaced sites. This alternative allows the sample budget to be filled."
    if choice.get("priority_objective")=="source_difference":
        return (f"Combines a {choice['source_difference_ug_l']:.2f} µg/L model–satellite difference "
                f"with {choice['incremental_coverage_cells']} newly covered model-grid cells.")
    return (f"Combines a {choice['within_area_signal_rank']:.0%} within-area decision rank with "
            f"{choice['incremental_coverage_cells']} newly covered model-grid cells.")


def make_handover(case_id,candidate_id,mission,settings,plans,evidence,source_manifest,audit,
                  review_notes="",plan_kind="original",update=None,update_reference=None,software=None,adaptive_settings=None,
                  bathymetry_context=None):
    if plan_kind not in ("original","experimental_real_samples","experimental_simulation"):
        raise ValueError("Unknown plan kind.")
    active=plans["balanced"]
    if active["status"]!="complete":raise ValueError("A complete plan is required for export.")
    choices=active["choices"]
    if len({c["site_id"] for c in choices})!=len(choices):raise ValueError("Duplicate site in plan.")
    if settings.get("bathymetry_screen"):
        if not bathymetry_context or bathymetry_context["source"]["sha256"]!=settings["bathymetry_screen"]["source_sha256"]:
            raise ValueError("The seabed source does not match the plan settings.")
    rows=[]
    for choice in choices:
        site=choice["site_id"]
        if site not in evidence:raise ValueError(f"Evidence is missing for {site}.")
        ev=evidence[site]
        model=ev["model_source"];loc=ev["location"]
        if not math.isclose(float(choice["model_chlorophyll_ug_l"]),float(model["chlorophyll"]),abs_tol=1e-6,rel_tol=1e-6):
            raise ValueError("Plan chlorophyll does not match the verified source evidence.")
        if not (math.isclose(float(choice["latitude"]),float(loc["latitude"]),abs_tol=1e-6)
                and math.isclose(float(choice["longitude"]),float(loc["longitude"]),abs_tol=1e-6)):
            raise ValueError("Plan location does not match the verified source evidence.")
        rows.append({"order":choice["order"],"site_id":site,"latitude":choice["latitude"],"longitude":choice["longitude"],
            "role":choice["role"],"reason":reason_text(choice),"reason_code":choice["reason_code"],
            "model_chlorophyll_ug_l":choice["model_chlorophyll_ug_l"],
            "decision_chlorophyll_ug_l":choice["decision_chlorophyll_ug_l"],
            "decision_value_basis":choice["decision_value_basis"],
            "model_valid_time_utc":model["valid_time_utc"],"model_depth_m":model["depth_m"],
            "within_area_threshold_ug_l":ev["comparison"]["threshold_ug_l"],
            "comparison_percentile":ev["comparison"]["percentile"],"incremental_coverage_cells":choice["incremental_coverage_cells"],
            "signal_component":choice["signal_component"],"coverage_component":choice["coverage_component"],
            "priority_score":choice["priority_score"],"satellite_status":ev["satellite"]["status"],
            "satellite_chlorophyll_ug_l":ev["satellite"].get("chlorophyll_ug_l"),
            "satellite_valid_time_utc":ev["satellite"].get("valid_time_utc"),
            "satellite_time_difference_hours":ev["satellite"].get("time_difference_from_model_hours"),
            "field_matches":len(ev["field"]["matched_records"]),"model_dataset_id":model["dataset_id"],
            "model_version":model["version"],"model_original_sha256":model["original_sha256"]})
        if choice.get('priority_objective')=='source_difference':
            if choice['source_difference_ug_l'] is not None:
                expected=abs(float(model['chlorophyll'])-float(ev['satellite']['chlorophyll_ug_l']))
                if not math.isclose(choice['source_difference_ug_l'],expected,abs_tol=1e-6,rel_tol=1e-6):
                    raise ValueError('Source difference does not match the verified evidence.')
            rows[-1]['priority_objective']='source_difference'
            rows[-1]['source_difference_ug_l']=choice['source_difference_ug_l']
        if bathymetry_context is not None:
            record=bathymetry_context["locations"].get(site)
            if not record or not (math.isclose(float(record["latitude"]),float(choice["latitude"]),abs_tol=1e-6)
                                  and math.isclose(float(record["longitude"]),float(choice["longitude"]),abs_tol=1e-6)):
                raise ValueError("Seabed context does not match the selected site.")
            elevation=record["elevation_m"]
            if elevation is not None and not math.isfinite(float(elevation)):
                raise ValueError("Invalid seabed-grid value for the selected site.")
            screen=settings.get("bathymetry_screen") or {}
            if (screen.get("enabled") and choice["role"]!="completed" and
                    (elevation is None or elevation >= 0 or elevation > -float(screen["minimum_depth_m"]))):
                raise ValueError("A selected site does not pass the seabed-grid screen.")
            rows[-1]["seabed_grid_elevation_m"]=elevation
            rows[-1]["seabed_grid_depth_below_lat_m"]=-elevation if elevation is not None and elevation<0 else None
            rows[-1]["seabed_grid_status"]=("missing" if elevation is None else "below_datum" if elevation<0 else "at_or_above_datum")
    notes=str(review_notes or "").strip()
    if len(notes)>2000:raise ValueError("Review notes must be 2,000 characters or fewer.")
    if plan_kind!="original" and (not update or update.get("status")!=plan_kind or not update_reference or not adaptive_settings):
        raise ValueError("The experimental plan must include its matching update record.")
    summary={"schema_version":"1.0","case_id":case_id,"candidate_id":candidate_id,
             "plan_kind":plan_kind,"mission":mission.model_dump(mode="json"),"planner_settings":settings,
             "plans":plans,"comparisons":compare_plan_summaries(plans),
             "selected_sites":rows,"selected_evidence":{r["site_id"]:evidence[r["site_id"]] for r in rows},
             "review":{"status":"notes_supplied_not_independently_verified" if notes else "approval_not_recorded","notes":notes},
             "update":update if plan_kind!="original" else None,
             "update_reference":update_reference if plan_kind!="original" else None,
             "adaptive_settings":adaptive_settings if plan_kind!="original" else None,
             "software":software,
             "source_summary":{"model":audit["sources"]["model"],"satellite":audit["satellite_comparison"],
                               "field":audit["field_comparison"],
                               "bathymetry":bathymetry_context["source"] if bathymetry_context is not None else None},
             "limitations":{"operator_access":"not_verified","independent_field_validation":"not_established",
                            "ecological_status":"not_assessed","route_feasibility":"not_evaluated"}}
    summary["result_sha256"]=canonical_hash(summary)
    manifest=json.loads(json.dumps(source_manifest))
    if bathymetry_context is not None:
        manifest.setdefault("sources",{})["bathymetry_context"]=bathymetry_context["source"]
    return {"result":summary,"source_manifest":manifest,"alignment_audit":audit}


def sites_csv(result):
    rows=result["selected_sites"]
    columns=list(rows[0]) if rows else ["site_id","latitude","longitude"]
    out=StringIO(newline="");writer=csv.DictWriter(out,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def sites_geojson(result):
    features=[]
    for row in result["selected_sites"]:
        properties={k:v for k,v in row.items() if k not in ("latitude","longitude")}
        features.append({"type":"Feature","geometry":{"type":"Point","coordinates":[row["longitude"],row["latitude"]]},
                         "properties":properties})
    return {"type":"FeatureCollection","name":"CoastAction selected sites",
            "description":"WGS84 coordinates; model-based plan requiring operator review.","features":features}


def collect_handover_inputs(root: Path,case: Path,candidate: Path,alignment: Path,source_manifest,audit,bathymetry_context=None):
    """Collect checksum-verified regional inputs without the large original model."""
    import hashlib
    manifest=json.loads((candidate/"manifest.json").read_text())
    files={"data/candidate_manifest.json":(candidate/"manifest.json").read_bytes()}
    for name,target in (("candidates.csv","candidate_cells.csv"),("evidence.json","candidate_evidence.json"),("rules.json","candidate_rules.json")):
        data=(candidate/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=manifest["artifacts_sha256"][name]:raise ValueError("Candidate input checksum mismatch.")
        files["data/"+target]=data
    rule_bytes=(alignment/"rules.json").read_bytes()
    if canonical_hash(json.loads(rule_bytes))!=audit["rules_sha256"]:raise ValueError("Matching rules changed.")
    files["data/alignment/rules.json"]=rule_bytes
    for name,expected in audit["artifact_sha256"].items():
        if Path(name).name!=name:raise ValueError("Unsafe alignment artifact name.")
        data=(alignment/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:raise ValueError("Alignment input checksum mismatch.")
        files["data/alignment/"+name]=data
    record=source_manifest["sources"]["primary_model"]
    if record.get("derived_subset_path"):
        relative=record["derived_subset_path"];expected=record["derived_subset_sha256"];prefix="data/processed"
    else:
        relative=record["raw_path"];expected=record["sha256"];prefix="data/raw"
    data=case_file(root,relative,prefix).read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError("Regional model source checksum mismatch.")
    files["data/model_regional_subset.nc"]=data
    if bathymetry_context is not None:
        source=bathymetry_context["source"]
        if source.get("file")!="danish_seas_2022.tif":raise ValueError("Unknown seabed source file.")
        grid=(root/"source_records/emodnet"/source["file"]).read_bytes()
        if hashlib.sha256(grid).hexdigest()!=source["sha256"]:raise ValueError("Seabed grid checksum mismatch.")
        files["data/bathymetry/"+source["file"]]=grid
        files["data/bathymetry/source.json"]=json.dumps(source,indent=2,allow_nan=False).encode()
        files["data/bathymetry/candidate_grid_values.json"]=json.dumps(bathymetry_context["locations"],allow_nan=False).encode()
        for name,expected in source.get("service_metadata_sha256",{}).items():
            if Path(name).name!=name:raise ValueError("Invalid seabed metadata filename.")
            value=(root/"source_records/emodnet"/name).read_bytes()
            if hashlib.sha256(value).hexdigest()!=expected:raise ValueError("Seabed service metadata checksum mismatch.")
            files["data/bathymetry/"+name]=value
    files["requirements.lock"]=(root/"requirements.lock").read_bytes()
    files["README.txt"]=(
        "This handover contains the regional model subset, candidate evidence, matching inputs, "
        "configuration and exact result used for the plan. Where available, the verified regional seabed grid is included. The full original model file is not included; "
        "its SHA-256 and location in the project are in source_manifest.json. Run the matching CoastAction "
        "project to recompute the selection. Satellite and field gaps are recorded in matching_audit.json.\n"
    ).encode()
    return files


def handover_zip(package,pdf,original_sample_bytes=None,verified_inputs=None):
    result=package["result"]
    files={"sampling_brief.pdf":pdf,"sites.csv":sites_csv(result),
           "sites.geojson":json.dumps(sites_geojson(result),indent=2,allow_nan=False).encode(),
           "mission.json":json.dumps(result["mission"],indent=2,allow_nan=False).encode(),
           "planner_settings.json":json.dumps(result["planner_settings"],indent=2,allow_nan=False).encode(),
           "source_manifest.json":json.dumps(package["source_manifest"],indent=2,allow_nan=False).encode(),
           "matching_audit.json":json.dumps(package["alignment_audit"],indent=2,allow_nan=False).encode(),
           "run_result.json":json.dumps(result,indent=2,allow_nan=False).encode()}
    if verified_inputs is None:raise ValueError("Verified regional source inputs are required for a complete handover.")
    if any(name in files or name.startswith("/") or ".." in Path(name).parts for name in verified_inputs):
        raise ValueError("Invalid handover input filename.")
    files.update(verified_inputs)
    if result["update"] is not None:
        files["sample_update.json"]=json.dumps(result["update"],indent=2,allow_nan=False).encode()
        files["adaptive_settings.json"]=json.dumps(result["adaptive_settings"],indent=2,allow_nan=False).encode()
        if original_sample_bytes is None:raise ValueError("The original sample file is required for an updated handover.")
        import hashlib
        if hashlib.sha256(original_sample_bytes).hexdigest()!=result["update_reference"]["sample_sha256"]:
            raise ValueError("The original sample file differs from its update record.")
        files["samples_original.csv"]=original_sample_bytes
    import hashlib
    manifest={"schema_version":"1.0","result_sha256":result["result_sha256"],
              "files_sha256":{name:hashlib.sha256(data).hexdigest() for name,data in files.items()}}
    files["handover_manifest.json"]=json.dumps(manifest,indent=2).encode()
    out=BytesIO()
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as zf:
        for name,data in files.items():zf.writestr(name,data)
    return out.getvalue()
