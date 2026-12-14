"""Validate sample records and condition a local, explicitly provisional GP."""
from datetime import datetime,timezone
import math
import hashlib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from coastaction.evidence.features import distances_m
from coastaction.mission import Mission
from coastaction.planning.engine import apply_constraints,select_sites
from coastaction.quality.standardise import unit_factor

REQUIRED_COLUMNS=("sample_id","site_id","time_utc","latitude","longitude","depth_m","chlorophyll","unit","value_qc")


def validate_samples(records,candidates,mission,config,origin="real",now=None):
    """Keep the supplied row and give a reason for every rejected sample."""
    if origin not in ("real","simulation"):raise ValueError("Sample origin must be real or simulation.")
    if isinstance(records,pd.DataFrame): records=records.to_dict(orient="records")
    if not isinstance(records,list):raise ValueError("Samples must be a list of records.")
    data=apply_constraints(candidates,mission)
    grid={r.site_id:r for r in data.itertuples()}
    cutoff=now or datetime.now(timezone.utc)
    if cutoff.tzinfo is None:raise ValueError("Current time must have an explicit timezone.")
    accepted=[];rejected=[];seen_ids=set();seen_sites=set()
    for number,raw in enumerate(records,start=1):
        reasons=[]
        if not isinstance(raw,dict):
            rejected.append({"row":number,"sample_id":None,"reasons":["record_is_not_an_object"]});continue
        sample_id=str(raw.get("sample_id","")).strip()
        site_id=str(raw.get("site_id","")).strip()
        if not sample_id or sample_id.lower() in ("nan","none"):reasons.append("missing_sample_id")
        if sample_id in seen_ids:reasons.append("duplicate_sample_id")
        if site_id in seen_sites:reasons.append("duplicate_site_for_one_visit")
        if site_id not in grid or not bool(grid[site_id].model_valid):reasons.append("unknown_or_invalid_water_site")
        if site_id in mission.constraints.excluded_site_ids:reasons.append("site_excluded_by_mission")
        try:
            t=pd.Timestamp(raw.get("time_utc"))
            if pd.isna(t) or t.tzinfo is None:raise ValueError("timezone")
            t=t.tz_convert("UTC")
            if not (pd.Timestamp(mission.window.start)<=t<pd.Timestamp(mission.window.end_exclusive)):reasons.append("outside_mission_utc_day")
            if origin=="real" and t>pd.Timestamp(cutoff):reasons.append("real_sample_time_is_in_the_future")
            stamp=t.isoformat()
        except (TypeError,ValueError,OverflowError):stamp=None;reasons.append("invalid_or_timezone_free_time")
        def number_field(name):
            try:
                value=float(raw.get(name))
                if not math.isfinite(value):raise ValueError()
                return value
            except (TypeError,ValueError,OverflowError):reasons.append("invalid_"+name);return None
        lat=number_field("latitude");lon=number_field("longitude");depth=number_field("depth_m");value=number_field("chlorophyll")
        if lat is not None and not -90<=lat<=90:reasons.append("invalid_latitude_range")
        if lon is not None and not -180<=lon<=180:reasons.append("invalid_longitude_range")
        if depth is not None:
            if depth<0 or not mission.depth.minimum_m<=depth<=mission.depth.maximum_m:reasons.append("depth_outside_mission")
            if site_id in grid and abs(depth-float(grid[site_id].model_depth_m))>float(config["maximum_depth_difference_m"]):reasons.append("depth_mismatch")
        if value is not None and value<0:reasons.append("negative_chlorophyll")
        try:factor=unit_factor(str(raw.get("unit","")))
        except ValueError:factor=None;reasons.append("unsupported_chlorophyll_unit")
        try:
            qc=float(raw.get("value_qc"))
            if not math.isfinite(qc) or qc not in config["accepted_value_qc"]:raise ValueError()
            qc=int(qc)
        except (TypeError,ValueError,OverflowError):qc=None;reasons.append("value_quality_not_accepted")
        distance=None
        if site_id in grid and lat is not None and lon is not None and -90<=lat<=90 and -180<=lon<=180:
            site=grid[site_id]
            distance=float(distances_m([lat,site.latitude],[lon,site.longitude])[0,1])
            if distance>float(config["maximum_sample_distance_m"]):reasons.append("sample_too_far_from_site")
        # Duplicate IDs and sites are reserved by the first submitted record,
        # including rejected rows, so the input must be corrected explicitly.
        if sample_id:seen_ids.add(sample_id)
        if site_id:seen_sites.add(site_id)
        if reasons:
            rejected.append({"row":number,"sample_id":sample_id or None,"reasons":reasons});continue
        def optional_text(key):
            item=raw.get(key)
            return None if item is None or pd.isna(item) or not str(item).strip() else str(item).strip()
        accepted.append({"sample_id":sample_id,"site_id":site_id,"time_utc":stamp,
            "latitude":lat,"longitude":lon,"depth_m":depth,"original_value":value,"original_unit":str(raw["unit"]),
            "chlorophyll_ug_l":float(value*factor),"value_qc":qc,"distance_to_site_m":distance,
            "model_chlorophyll_ug_l":float(grid[site_id].chlorophyll_ug_l),
            "sample_minus_model_ug_l":float(value*factor-float(grid[site_id].chlorophyll_ug_l)),
            "origin":origin,"source_reference":optional_text("source_reference"),
            "platform_id":optional_text("platform_id"),
            "quality_status":"value_flag_accepted_native_time_position_depth_flags_not_verified",
            "support_note":"Instantaneous sample and daily model mean have different temporal support."})
    return {"accepted":accepted,"rejected":rejected,"origin":origin,
            "independent_validation":False,"quality_interpretation":"Accepted input, not proof of independent or calibrated observations."}


def condition_model(candidates,accepted,config):
    """Condition a GP on log-space residuals against the unchanged model.

    The kernel parameters and noise are fixed demonstration assumptions; the
    resulting intervals have not been validated or calibrated.
    """
    minimum=int(config["minimum_samples_for_experimental_update"])
    if len(accepted)<minimum:raise ValueError(f"At least {minimum} accepted samples are required for the experimental update.")
    water=candidates.loc[candidates.model_valid].copy().reset_index(drop=True)
    if water.empty:raise ValueError("No valid model cells for an update.")
    if water.latitude.max()-water.latitude.min()>5 or water.longitude.max()-water.longitude.min()>10:
        raise ValueError("The local projection is only supported for a small regional case.")
    if config.get("model")!="log_chlorophyll_fixed_hyperparameter_gaussian_process_residual" or config.get("kernel")!="radial_basis_function_on_local_equirectangular_coordinates":
        raise ValueError("Unknown adaptive model.")
    length=float(config["length_scale_m"]);signal=float(config["signal_std_log"]);noise=float(config["noise_std_log"]);jitter=float(config["jitter"]);floor=float(config["log_floor_ug_l"])
    if not all(math.isfinite(x) and x>0 for x in (length,signal,noise,jitter,floor)):raise ValueError("Adaptive model settings must be finite and positive.")
    ids={s:i for i,s in enumerate(water.site_id)}
    if len(ids)!=len(water) or any(s["site_id"] not in ids for s in accepted):raise ValueError("A sample is not on the valid model grid.")
    ref_lat=float(water.latitude.mean());earth=6371000.
    def xy(lat,lon):
        return np.column_stack((earth*np.cos(np.radians(ref_lat))*np.radians(np.asarray(lon,float)),
                                earth*np.radians(np.asarray(lat,float))))
    grid_xy=xy(water.latitude,water.longitude)
    sample_xy=xy([s["latitude"] for s in accepted],[s["longitude"] for s in accepted])
    def kernel(a,b):return signal**2*np.exp(-.5*(cdist(a,b)/length)**2)
    model_values=water.chlorophyll_ug_l.to_numpy(dtype=float)
    if not np.isfinite(model_values).all() or (model_values<0).any():raise ValueError("Model values must be finite and nonnegative.")
    prior=np.log(np.maximum(model_values,floor))
    sample_prior=np.array([prior[ids[s["site_id"]]] for s in accepted])
    observed=np.log(np.maximum([s["chlorophyll_ug_l"] for s in accepted],floor))
    covariance=kernel(sample_xy,sample_xy)+(noise**2+jitter)*np.eye(len(accepted))
    cross=kernel(grid_xy,sample_xy)
    factor=cho_factor(covariance,lower=True,check_finite=True)
    alpha=cho_solve(factor,observed-sample_prior)
    mu=prior+cross@alpha
    variance=np.maximum(0.,signal**2-np.sum(cross*cho_solve(factor,cross.T).T,axis=1))
    sd=np.sqrt(variance);z=float(config["interval_multiplier"])
    if not math.isfinite(z) or z<=0:raise ValueError("Interval multiplier must be positive.")
    # Bound machine exponent only; ordinary values remain unchanged.
    if np.max(np.abs(mu+z*sd))>600 or np.max(np.abs(mu-z*sd))>600:raise ValueError("Predictions exceed supported numerical range.")
    predictive_sd=np.sqrt(variance+noise**2)
    if np.max(np.abs(mu+z*predictive_sd))>600 or np.max(np.abs(mu-z*predictive_sd))>600:raise ValueError("Predictive intervals exceed supported numerical range.")
    middle=np.exp(mu);lower=np.exp(mu-z*sd);upper=np.exp(mu+z*sd)
    observation_lower=np.exp(mu-z*predictive_sd);observation_upper=np.exp(mu+z*predictive_sd)
    table=[{"site_id":str(water.site_id.iloc[i]),"prior_model_ug_l":float(model_values[i]),
            "conditioned_median_ug_l":float(middle[i]),"illustrative_lower_ug_l":float(lower[i]),
            "illustrative_upper_ug_l":float(upper[i]),"posterior_sd_log":float(sd[i]),
            "observation_interval_lower_ug_l":float(observation_lower[i]),
            "observation_interval_upper_ug_l":float(observation_upper[i])} for i in range(len(water))]
    return {"predictions":table,"parameters":{"length_scale_m":length,"signal_std_log":signal,"noise_std_log":noise,"jitter":jitter,"log_floor_ug_l":floor,"interval_multiplier":z,"reference_latitude":ref_lat},
            "training_sample_ids":[s["sample_id"] for s in accepted],"calibrated":False,
            "scientifically_validated":False,"note":"Conditioned residuals are experimental; intervals and sampling benefit have not been independently evaluated."}


def assess_heldout(model,training,heldout,config,*,assimilation_independence_basis=None,
                   forecast_issue_time_utc=None,simulation_fixture=False):
    """Evaluate observation intervals only after fixed platform and leakage checks.

    The freeze's platform split is SHA-256 of '42:platform_id' modulo ten;
    values below seven are development, others are held out. The model must
    never have seen held-out samples. Results are descriptive and not proof of
    calibration, especially with the small proposed pilot threshold.
    """
    reasons=[]
    if not heldout:reasons.append("no_held_out_observations")
    if len(heldout)<int(config["minimum_holdout_observations"]):reasons.append("too_few_held_out_observations")
    if not assimilation_independence_basis or not assimilation_independence_basis.strip():reasons.append("assimilation_independence_not_documented")
    if not forecast_issue_time_utc:reasons.append("forecast_issue_time_unknown")
    train_ids={s["sample_id"] for s in training};test_ids={s["sample_id"] for s in heldout}
    train_sites={s["site_id"] for s in training};test_sites={s["site_id"] for s in heldout}
    if train_ids&test_ids or train_sites&test_sites:reasons.append("training_and_holdout_overlap")
    if set(model["training_sample_ids"])!=train_ids:reasons.append("model_training_records_do_not_match")
    if any(not s.get("platform_id") for s in training+heldout):reasons.append("platform_id_missing")
    train_platforms={s.get("platform_id") for s in training if s.get("platform_id")}
    test_platforms={s.get("platform_id") for s in heldout if s.get("platform_id")}
    if train_platforms&test_platforms:reasons.append("platform_overlap")
    if len(test_platforms)<int(config["minimum_holdout_platforms"]):reasons.append("too_few_held_out_platforms")
    def split(platform):
        return "development" if int(hashlib.sha256(f"42:{platform}".encode()).hexdigest(),16)%10<7 else "held_out"
    if any(split(p)!="development" for p in train_platforms) or any(split(p)!="held_out" for p in test_platforms):
        reasons.append("platform_partition_differs_from_frozen_rule")
    if not simulation_fixture and any(s["origin"]!="real" for s in training+heldout):reasons.append("simulation_cannot_be_real_validation")
    if forecast_issue_time_utc:
        try:
            issue=pd.Timestamp(forecast_issue_time_utc)
            if issue.tzinfo is None:raise ValueError()
            issue=issue.tz_convert("UTC")
            if any(pd.Timestamp(s["time_utc"])<issue for s in training+heldout):reasons.append("sample_precedes_model_issue_time")
        except (TypeError,ValueError,OverflowError):reasons.append("invalid_forecast_issue_time")
    prediction={r["site_id"]:r for r in model["predictions"]}
    if any(s["site_id"] not in prediction for s in heldout):reasons.append("heldout_site_has_no_prediction")
    if reasons:return {"status":"not_reportable","reasons":reasons,"scientifically_validated":False}
    rows=[]
    for sample in heldout:
        p=prediction[sample["site_id"]];observed=sample["chlorophyll_ug_l"]
        rows.append({"sample_id":sample["sample_id"],"site_id":sample["site_id"],"observed_ug_l":observed,
                     "original_model_ug_l":p["prior_model_ug_l"],"conditioned_median_ug_l":p["conditioned_median_ug_l"],
                     "inside_observation_interval":p["observation_interval_lower_ug_l"]<=observed<=p["observation_interval_upper_ug_l"]})
    return {"status":"synthetic_fixture_only" if simulation_fixture else "computed_review_required",
            "observations":len(rows),"platforms":len(test_platforms),
            "observation_interval_coverage":float(np.mean([r["inside_observation_interval"] for r in rows])),
            "original_model_mae_ug_l":float(np.mean([abs(r["observed_ug_l"]-r["original_model_ug_l"]) for r in rows])),
            "conditioned_model_mae_ug_l":float(np.mean([abs(r["observed_ug_l"]-r["conditioned_median_ug_l"]) for r in rows])),
            "records":rows,"assimilation_independence_basis":assimilation_independence_basis,
            "forecast_issue_time_utc":forecast_issue_time_utc,"scientifically_validated":False,
            "interpretation":"Descriptive pilot result. Fixed model assumptions, data quality and independence require expert review."}


def update_plan(candidates,mission,planner_config,adaptive_config,validation):
    """Compare a provisional conditioned update with the same non-adaptive plan."""
    accepted=validation["accepted"]
    prior=select_sites(candidates,mission,planner_config,"balanced")
    if prior["status"]!="complete":return {"status":"prior_plan_infeasible","prior_plan":prior,"validation":validation}
    payload=mission.model_dump(mode="json")
    completed=sorted(set(payload["constraints"]["completed_site_ids"])|{s["site_id"] for s in accepted})
    payload["constraints"]["completed_site_ids"]=completed
    try:updated_mission=Mission.model_validate(payload)
    except Exception as exc:
        return {"status":"sample_constraints_infeasible","reason":str(exc),"prior_plan":prior,"validation":validation}
    no_update=select_sites(candidates,updated_mission,planner_config,"balanced")
    result={"prior_plan":prior,"without_adaptation":no_update,"validation":validation,
            "updated_mission":updated_mission.model_dump(mode="json"),"scientifically_validated":False}
    if no_update["status"]!="complete":
        result["status"]="sample_constraints_infeasible";return result
    if len(accepted)<int(adaptive_config["minimum_samples_for_experimental_update"]):
        result.update(status="insufficient_samples",adaptive_plan=None,model=None)
        return result
    model=condition_model(apply_constraints(candidates,updated_mission),accepted,adaptive_config)
    predictions={row["site_id"]:row["conditioned_median_ug_l"] for row in model["predictions"]}
    adaptive=select_sites(candidates,updated_mission,planner_config,"balanced",predictions)
    result.update(status="experimental_simulation" if validation["origin"]=="simulation" else "experimental_real_samples",
                  adaptive_plan=adaptive,model=model,
                  remaining_sites_changed=sorted(set(adaptive["selected_site_ids"])-set(completed))!=sorted(set(no_update["selected_site_ids"])-set(completed)),
                  benefit_claim="not_established_no_independent_held_out_field_evaluation",
                  heldout_assessment={"status":"not_reportable","reasons":["no_held_out_observations","assimilation_independence_not_documented","forecast_issue_time_unknown"],"scientifically_validated":False})
    return result
