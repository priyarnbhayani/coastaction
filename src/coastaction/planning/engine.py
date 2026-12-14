"""Deterministic alternatives and an explainable greedy site planner."""
import math
import numpy as np
import pandas as pd
from coastaction.evidence.features import distances_m
from coastaction.evaluation.freeze import model_metrics, farthest_first_order


METHODS = ("even_coverage", "highest_chlorophyll", "balanced")


def validate_config(config):
    for name in ("signal_weight","coverage_weight","coverage_radius_m"):
        if name not in config or not math.isfinite(float(config[name])):raise ValueError("Planner settings must be finite.")
    a,b=float(config["signal_weight"]),float(config["coverage_weight"])
    if a<0 or b<0 or abs(a+b-1)>1e-9:raise ValueError("Planner weights must be nonnegative and sum to one.")
    if float(config["coverage_radius_m"])<=0:raise ValueError("Coverage radius must be positive.")
    if config.get("tie_break")!="site_id_ascending":raise ValueError("Unknown planner tie break.")
    if config.get("signal_normalisation")!="fraction_of_valid_scoped_predictions_less_than_or_equal":
        raise ValueError("Unknown signal normalisation.")
    if config.get("coverage_normalisation")!="incremental_uncovered_cells_divided_by_maximum_among_current_feasible_choices":
        raise ValueError("Unknown coverage normalisation.")
    if config.get("even_coverage_first_site")!="southernmost_then_westernmost_then_site_id":
        raise ValueError("Unknown even-coverage starting rule.")
    if config.get("priority_objective","chlorophyll") not in ("chlorophyll","source_difference"):
        raise ValueError("Unknown planning objective.")


def apply_constraints(candidates, mission):
    """Apply one mission to all methods without mutating source evidence."""
    df=candidates.copy().reset_index(drop=True)
    if df.site_id.duplicated().any():raise ValueError("Duplicate candidate IDs.")
    if df.empty:raise ValueError("No candidate data.")
    times=pd.to_datetime(df["model_valid_time_utc"],utc=True,errors="coerce")
    if times.isna().any() or not (times==pd.Timestamp(mission.window.start)).all():
        raise ValueError("Candidate data belong to a different mission day.")
    inside=(df.latitude.between(mission.region.south,mission.region.north)&df.longitude.between(mission.region.west,mission.region.east))
    depth=df.model_depth_m.between(mission.depth.minimum_m,mission.depth.maximum_m)
    df["model_valid"]=df.model_valid.astype(bool)&inside&depth
    excluded=set(mission.constraints.excluded_site_ids)
    completed=set(mission.constraints.completed_site_ids)
    scenario_allowed=df["scenario_allowed"].astype(bool) if "scenario_allowed" in df else True
    df["eligible_model_screen"]=df.model_valid&~df.site_id.isin(excluded|completed)&scenario_allowed
    return df


def _preflight(df,mission):
    c=mission.constraints
    if c.travel_limit_km is not None:return "unsupported_travel_constraint"
    if set(c.excluded_site_ids)-set(df.site_id):return "unknown_excluded_site"
    valid=set(df.loc[df.model_valid,"site_id"])
    mandatory=set(c.required_site_ids)|set(c.completed_site_ids)
    if mandatory-valid:return "unresolved_or_invalid_mandatory_site"
    if mandatory.intersection(c.excluded_site_ids):return "mandatory_site_excluded"
    eligible=set(df.loc[df.eligible_model_screen,"site_id"])|set(c.completed_site_ids)
    if mandatory-eligible:return "mandatory_site_not_eligible"
    if len(mandatory)>c.sample_capacity:return "mandatory_sites_exceed_budget"
    return None


def select_sites(candidates,mission,config,method="balanced",predictions=None):
    """Return one plan, with all selection decisions and alternatives.

    Complete and required sites consume the common total budget. A route/travel
    limit is explicitly unsupported; it cannot be silently ignored.
    """
    validate_config(config)
    if method not in METHODS:raise ValueError("Unknown selection method.")
    df=apply_constraints(candidates,mission)
    err=_preflight(df,mission)
    header={"method":method,"capacity":mission.constraints.sample_capacity,
            "minimum_spacing_m":float(mission.constraints.minimum_spacing_m),
            "coverage_radius_m":float(config["coverage_radius_m"]),
            "travel_feasibility":"not_evaluated","access_status":"not_verified"}
    def fail(reason,choices=None):
        choices=choices or []
        status="incomplete" if reason=="greedy_search_incomplete" else "infeasible"
        return {**header,"status":status,"reason":reason,"selected_site_ids":[x["site_id"] for x in choices],
                "choices":choices,"shortfall":mission.constraints.sample_capacity-len(choices),"model_only_metrics":None}
    if err:return fail(err)
    water=df.loc[df.model_valid].copy().reset_index(drop=True)
    if water.empty:return fail("no_valid_model_cells")
    by_id={site:i for i,site in enumerate(water.site_id)}
    if predictions is None:
        decision_values=water.chlorophyll_ug_l.to_numpy(dtype=float)
        value_basis="original_model_forecast"
    else:
        if set(water.site_id)-set(predictions):return fail("predictions_missing_for_valid_model_cells")
        decision_values=np.array([predictions[s] for s in water.site_id],dtype=float)
        value_basis="experimental_conditioned_model"
    if not np.isfinite(decision_values).all() or (decision_values<0).any():return fail("invalid_predicted_chlorophyll")
    difference_mode=config.get("priority_objective","chlorophyll")=="source_difference"
    difference=None;comparable=None
    if difference_mode:
        if predictions is not None:return fail("source_difference_update_not_supported")
        required_columns={"satellite_comparison_status","satellite_chlorophyll_ug_l"}
        if not required_columns.issubset(water):return fail("no_matched_satellite_data")
        satellite=pd.to_numeric(water.satellite_chlorophyll_ug_l,errors="coerce").to_numpy(dtype=float)
        comparable=(water.satellite_comparison_status.to_numpy()=="matched_context_only")&np.isfinite(satellite)&(satellite>=0)
        if not comparable.any():return fail("no_matched_satellite_data")
        difference=np.abs(decision_values-satellite)
        ordered=np.sort(difference[comparable]);signal=np.zeros(len(water),dtype=float)
        signal[comparable]=np.searchsorted(ordered,difference[comparable],side="right")/len(ordered)
    else:
        ordered=np.sort(decision_values)
        signal=np.searchsorted(ordered,decision_values,side="right")/len(ordered)
    distances=distances_m(water.latitude,water.longitude)
    radius=float(config["coverage_radius_m"])
    spacing=float(mission.constraints.minimum_spacing_m)
    mandatory=sorted(set(mission.constraints.required_site_ids)|set(mission.constraints.completed_site_ids))
    chosen=[]
    for site in mandatory:
        i=by_id[site]
        if any(distances[i,j]<spacing for j in chosen):return fail("mandatory_sites_too_close")
        chosen.append(i)
    # Build mandatory rows in order, computing marginal coverage against the
    # visits that precede them. The same rows feed UI, exports and comparisons.
    chosen=[]
    choices=[]
    allowed=set(water.loc[water.eligible_model_screen,"site_id"])|set(mission.constraints.completed_site_ids)
    if difference_mode:
        # All methods have the same comparable candidates. Mandatory sites are
        # honoured even when satellite evidence is missing; no difference is
        # invented for them.
        allowed &= set(water.loc[comparable,"site_id"])|set(mandatory)
    site_ids=water.site_id.astype(str).to_numpy()
    latitudes=water.latitude.to_numpy(dtype=float)
    longitudes=water.longitude.to_numpy(dtype=float)
    allowed_mask=np.array([site in allowed for site in site_ids],dtype=bool)
    coverage_matrix=distances<=radius
    def add(i,reason_code,feasible):
        covered=np.zeros(len(water),dtype=bool)
        for j in chosen:covered|=distances[j]<=radius
        counts=np.sum((distances<=radius)&(~covered[None,:]),axis=1)
        max_count=max((int(counts[j]) for j in feasible),default=int(counts[i]))
        coverage_score=float(counts[i]/max_count) if max_count else 0.
        composite=float(config["signal_weight"]*signal[i]+config["coverage_weight"]*coverage_score)
        alternatives=[]
        for j in feasible:
            if j==i:continue
            alt_coverage=float(counts[j]/max_count) if max_count else 0.
            alternatives.append({"site_id":str(water.site_id.iloc[j]),
                  "priority_score":float(config["signal_weight"]*signal[j]+config["coverage_weight"]*alt_coverage),
                  "chlorophyll_ug_l":float(decision_values[j]),
                  "incremental_cells":int(counts[j]),
                  "nearest_selected_distance_m":float(min(distances[j,k] for k in chosen)) if chosen else None})
            if difference_mode:
                alternatives[-1]["source_difference_ug_l"]=float(difference[j]) if comparable[j] else None
        if method=="balanced":alternatives.sort(key=lambda x:(-x["priority_score"],x["site_id"]))
        elif method=="highest_chlorophyll":alternatives.sort(key=lambda x:(-x["chlorophyll_ug_l"],x["site_id"]))
        elif chosen:alternatives.sort(key=lambda x:(-x["nearest_selected_distance_m"],x["site_id"]))
        else:alternatives.sort(key=lambda x:(float(water.latitude.iloc[by_id[x["site_id"]]]),float(water.longitude.iloc[by_id[x["site_id"]]]),x["site_id"]))
        role="completed" if water.site_id.iloc[i] in mission.constraints.completed_site_ids else ("required" if water.site_id.iloc[i] in mission.constraints.required_site_ids else "selected")
        row={"order":len(choices)+1,"site_id":str(water.site_id.iloc[i]),"latitude":float(water.latitude.iloc[i]),
             "longitude":float(water.longitude.iloc[i]),"role":role,"reason_code":reason_code,
             "model_chlorophyll_ug_l":float(water.chlorophyll_ug_l.iloc[i]),"decision_chlorophyll_ug_l":float(decision_values[i]),
             "decision_value_basis":value_basis,"within_area_signal_rank":float(signal[i]),
             "incremental_coverage_cells":int(counts[i]),"incremental_coverage_fraction":float(counts[i]/len(water)),
             "normalised_coverage":coverage_score,"signal_component":float(config["signal_weight"]*signal[i]),
             "coverage_component":float(config["coverage_weight"]*coverage_score),"priority_score":composite,
             "priority_is_probability":False,"priority_drives_selection":method=="balanced" and role=="selected" and reason_code!="recovery_avoids_greedy_dead_end",
             "alternatives":alternatives[:2]}
        if difference_mode:
            row["priority_objective"]="source_difference"
            row["source_difference_ug_l"]=float(difference[i]) if comparable[i] else None
            row["satellite_chlorophyll_ug_l"]=float(satellite[i]) if comparable[i] else None
            row["difference_rank_among_comparable_cells"]=float(signal[i]) if comparable[i] else None
        chosen.append(i);choices.append(row)
    for site in mandatory:
        i=by_id[site]
        feasible=[j for j in range(len(water)) if water.site_id.iloc[j] in allowed and j not in chosen and all(distances[j,k]>=spacing for k in chosen)]
        if i not in feasible:feasible.append(i)
        add(i,"completed_visit" if site in mission.constraints.completed_site_ids else "required_site",feasible)
    def rank(prefix):
        mask=allowed_mask.copy()
        if prefix:
            mask[prefix]=False
            mask &= np.all(distances[:,prefix]>=spacing,axis=1)
        feasible=np.flatnonzero(mask).tolist()
        if not feasible:return []
        if method=="even_coverage":
            if not prefix:return sorted(feasible,key=lambda j:(latitudes[j],longitudes[j],site_ids[j]))
            return farthest_first_order(feasible,prefix,distances,site_ids)
        elif method=="highest_chlorophyll":
            return sorted(feasible,key=lambda j:(-decision_values[j],site_ids[j]))
        else:
            covered=np.zeros(len(water),dtype=bool)
            for j in prefix:covered|=coverage_matrix[j]
            counts=np.sum(coverage_matrix&(~covered[None,:]),axis=1)
            max_count=max(int(counts[j]) for j in feasible)
            def priority(j):
                c=float(counts[j]/max_count) if max_count else 0.
                return float(config["signal_weight"]*signal[j]+config["coverage_weight"]*c)
            return sorted(feasible,key=lambda j:(-priority(j),site_ids[j]))

    def normal_reason(prefix):
        if method=="even_coverage":return "farthest_from_already_selected" if prefix else "southernmost_westernmost_start"
        if method=="highest_chlorophyll":return "highest_predicted_chlorophyll"
        return "source_difference_and_new_coverage" if difference_mode else "balanced_signal_and_new_coverage"

    def recover(partial):
        # Both frozen baselines stay unchanged. For the CoastAction planner,
        # try at most 64 deterministic alternatives and 256 rankings to an earlier
        # greedy pick, then resume the normal ranking. This is not an optimiser
        # and failure to find a sequence does not prove infeasibility.
        if method!="balanced" or len(allowed)<mission.constraints.sample_capacity:return None,0,0
        attempts=0;rankings=0
        def limited_rank(prefix):
            nonlocal rankings
            if rankings>=256:return None
            rankings+=1
            return rank(prefix)
        for position in range(len(partial)-1,len(mandatory)-1,-1):
            prefix=partial[:position]
            alternatives=limited_rank(prefix)
            if alternatives is None:return None,attempts,rankings
            for alternative in alternatives:
                if alternative==partial[position]:continue
                attempts+=1
                trial=prefix+[alternative]
                while len(trial)<mission.constraints.sample_capacity:
                    options=limited_rank(trial)
                    if options is None:return None,attempts,rankings
                    if not options:break
                    trial.append(options[0])
                if len(trial)==mission.constraints.sample_capacity:return (trial,position),attempts,rankings
                if attempts>=64:return None,attempts,rankings
        return None,attempts,rankings

    recovery=None
    while len(chosen)<mission.constraints.sample_capacity:
        feasible=rank(chosen)
        if not feasible:
            replacement,attempts,rankings=recover(chosen)
            if replacement is None:
                reason="insufficient_eligible_sites" if len(allowed)<mission.constraints.sample_capacity else "greedy_search_incomplete"
                return fail(reason,choices)
            order,branch=replacement
            chosen[:]=[];choices[:]=[]
            for position,i in enumerate(order):
                feasible_now=rank(chosen)
                if i not in feasible_now:feasible_now.append(i)  # completed mandatory site
                reason=("completed_visit" if water.site_id.iloc[i] in mission.constraints.completed_site_ids else
                        "required_site" if water.site_id.iloc[i] in mission.constraints.required_site_ids else
                        "recovery_avoids_greedy_dead_end" if position==branch else normal_reason(chosen))
                add(i,reason,feasible_now)
            recovery={"method":"bounded_deterministic_greedy_recovery","alternative_attempts":attempts,
                      "maximum_attempts":64,"rankings_evaluated":rankings,"maximum_rankings":256,"changed_choice_order":branch+1,
                      "interpretation":"Search recovery, not proof of optimality."}
            break
        add(feasible[0],normal_reason(chosen),feasible)
    ids=[x["site_id"] for x in choices]
    result={**header,"status":"complete","reason":None,"selected_site_ids":ids,"choices":choices,"shortfall":0,
            "model_only_metrics":model_metrics(df,ids,radius)}
    if recovery:result["recovery"]=recovery
    return result


def compare_methods(candidates,mission,config,predictions=None):
    """Use identical candidates, constraints and resources for every method."""
    return {method:select_sites(candidates,mission,config,method,predictions) for method in METHODS}
