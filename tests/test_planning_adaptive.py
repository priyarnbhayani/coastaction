"""Known synthetic inputs check decisions, constraints and update mechanics."""
from datetime import datetime,timezone
from pathlib import Path
import copy,json,shutil
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError
from coastaction.evidence.features import build_features
from coastaction.evaluation.freeze import baseline,score_selection
from coastaction.mission import Mission,load_mission
from coastaction.planning.engine import compare_methods,select_sites
from coastaction.planning.adaptive import validate_samples,condition_model,update_plan,assess_heldout
from coastaction.planning.runs import simulation_example

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def inputs():
    mission=load_mission(ROOT/"config/mission.json")
    source=json.loads((ROOT/"config/sources.json").read_text())["sources"][0]
    features=json.loads((ROOT/"config/features.json").read_text())
    planner=json.loads((ROOT/"config/planner.json").read_text())
    adaptive=json.loads((ROOT/"config/adaptive.json").read_text())
    values=np.arange(1.,10.).reshape(1,1,3,3)
    model=xr.Dataset({"chlorophyll_ug_l":(("time","depth","latitude","longitude"),values),
                      "exclusion_flags":(("time","depth","latitude","longitude"),np.zeros_like(values,dtype=int))},
                     coords={"time":[np.datetime64("2026-08-15")],"depth":[.5016462206840515],
                             "latitude":[60.01,60.04,60.07],"longitude":[24.81,24.85,24.89]})
    candidates,_,_=build_features(model,mission,source,features)
    return candidates,mission,planner,adaptive

def change_mission(mission,**constraints):
    payload=mission.model_dump(mode="json");payload["constraints"].update(**constraints)
    return Mission.model_validate(payload)

def record(df,index=0,sample_id="S1",value=2.,time="2026-08-15T09:00:00Z"):
    r=df.iloc[index]
    return {"sample_id":sample_id,"site_id":r.site_id,"time_utc":time,"latitude":r.latitude,
            "longitude":r.longitude,"depth_m":.5,"chlorophyll":value,"unit":"ug/L","value_qc":1,
            "source_reference":"synthetic unit test"}

def test_all_methods_obey_same_constraints_and_are_reproducible(inputs):
    df,base,config,_=inputs
    ids=df.site_id.tolist()
    mission=change_mission(base,required_site_ids=[ids[0]],excluded_site_ids=[ids[1]],completed_site_ids=[ids[8]])
    plans=compare_methods(df,mission,config)
    assert plans==compare_methods(df,mission,config)
    protocol=json.loads((ROOT/"config/evaluation.json").read_text())
    for plan in plans.values():
        assert plan["status"]=="complete" and len(plan["choices"])==mission.constraints.sample_capacity
        assert {ids[0],ids[8]}.issubset(plan["selected_site_ids"]) and ids[1] not in plan["selected_site_ids"]
        scored=score_selection(df.assign(eligible_model_screen=~df.site_id.isin([ids[1],ids[8]])),mission,protocol,plan["selected_site_ids"])
        assert scored["status"]=="complete"
        assert all(c["reason_code"] and not c["priority_is_probability"] for c in plan["choices"])
    assert {c["role"] for c in plans["balanced"]["choices"]}>={"required","completed","selected"}

def test_even_baseline_matches_frozen_rule_and_highest_selects_highest(inputs):
    df,mission,config,_=inputs
    plans=compare_methods(df,mission,config)
    assert plans["even_coverage"]["selected_site_ids"]==baseline(df,mission)["selected_site_ids"]
    assert plans["highest_chlorophyll"]["choices"][0]["model_chlorophyll_ug_l"]==9.
    for choice in plans["balanced"]["choices"]:
        assert choice["priority_score"]==pytest.approx(choice["signal_component"]+choice["coverage_component"])
        assert choice["alternatives"] and choice["priority_drives_selection"]

def test_difference_objective_uses_only_matched_values_and_common_constraints(inputs):
    df,base,config,_=inputs
    df=df.copy()
    df['satellite_comparison_status']=['matched_context_only']*5+['satellite_missing']*4
    df['satellite_chlorophyll_ug_l']=[1.,2.,30.,4.,5.]+[np.nan]*4
    settings={**config,'priority_objective':'source_difference','signal_weight':1.,'coverage_weight':0.}
    mission=change_mission(base,sample_capacity=3,minimum_spacing_m=0,excluded_site_ids=[df.site_id.iloc[1]])
    plans=compare_methods(df,mission,settings)
    assert plans==compare_methods(df,mission,settings)
    for plan in plans.values():
        assert plan['status']=='complete'
        assert set(plan['selected_site_ids']).issubset(set(df.site_id.iloc[:5])-{df.site_id.iloc[1]})
    first=plans['balanced']['choices'][0]
    assert first['site_id']==df.site_id.iloc[2]
    assert first['source_difference_ug_l']==pytest.approx(abs(3.-30.))
    assert first['model_chlorophyll_ug_l']==3. and first['satellite_chlorophyll_ug_l']==30.
    empty=df.assign(satellite_comparison_status='satellite_missing',satellite_chlorophyll_ug_l=np.nan)
    assert select_sites(empty,mission,settings)['reason']=='no_matched_satellite_data'
    assert select_sites(df,mission,settings,predictions=dict(zip(df.site_id,df.chlorophyll_ug_l)))['reason']=='source_difference_update_not_supported'

def test_invalid_constraints_and_shortfalls_are_explicit(inputs):
    df,mission,config,_=inputs
    ids=df.site_id.tolist()
    too_close=change_mission(mission,required_site_ids=ids[:2],minimum_spacing_m=5000)
    assert select_sites(df,too_close,config)["reason"]=="mandatory_sites_too_close"
    unknown=change_mission(mission,required_site_ids=["UNKNOWN"])
    assert select_sites(df,unknown,config)["reason"]=="unresolved_or_invalid_mandatory_site"
    unavailable=df.assign(scenario_allowed=True)
    unavailable.loc[unavailable.site_id==ids[0],'scenario_allowed']=False
    assert select_sites(unavailable,change_mission(mission,required_site_ids=[ids[0]]),config)["reason"]=="mandatory_site_not_eligible"
    travel=change_mission(mission,travel_limit_km=5,travel_basis="fixture")
    assert select_sites(df,travel,config)["reason"]=="unsupported_travel_constraint"
    impossible=change_mission(mission,sample_capacity=10,minimum_spacing_m=0)
    result=select_sites(df,impossible,config)
    assert result["status"]=="infeasible" and result["reason"]=="insufficient_eligible_sites"
    assert result["shortfall"]==1 and len(result["selected_site_ids"])==9
    with pytest.raises(ValidationError):
        change_mission(mission,sample_capacity=1,required_site_ids=ids[:2])

def test_sample_validation_preserves_units_and_rejects_bad_rows(inputs):
    df,mission,_,config=inputs
    rows=[record(df,0,"good"),record(df,0,"duplicate-site"),record(df,1,"bad-unit"),record(df,2,"bad-qc"),
          record(df,3,"naive-time",time="2026-08-15T10:00:00"),record(df,4,"too-far"),
          record(df,5,"bad-depth"),record(df,6,"negative")]
    rows[0]["unit"]="mg/L";rows[0]["chlorophyll"]=.002
    rows[2]["unit"]="RFU";rows[3]["value_qc"]=4;rows[5]["latitude"]+=1;rows[6]["depth_m"]=2;rows[7]["chlorophyll"]=-1
    result=validate_samples(rows,df,mission,config,now=datetime(2026,8,16,tzinfo=timezone.utc))
    assert len(result["accepted"])==1 and result["accepted"][0]["chlorophyll_ug_l"]==pytest.approx(2)
    reasons={x for row in result["rejected"] for x in row["reasons"]}
    assert {"duplicate_site_for_one_visit","unsupported_chlorophyll_unit","value_quality_not_accepted",
            "invalid_or_timezone_free_time","sample_too_far_from_site","depth_outside_mission","negative_chlorophyll"}<=reasons
    assert not result["independent_validation"]

def test_future_sample_is_rejected_unless_explicit_simulation(inputs):
    df,mission,_,config=inputs;rows=[record(df)]
    now=datetime(2026,8,15,8,tzinfo=timezone.utc)
    real=validate_samples(rows,df,mission,config,origin="real",now=now)
    sim=validate_samples(rows,df,mission,config,origin="simulation",now=now)
    assert "real_sample_time_is_in_the_future" in real["rejected"][0]["reasons"]
    assert len(sim["accepted"])==1 and sim["accepted"][0]["origin"]=="simulation"

def test_gp_known_one_point_calculation_and_source_unchanged(inputs):
    df,mission,_,config=inputs
    before=df.copy(deep=True);settings=dict(config);settings["minimum_samples_for_experimental_update"]=1
    v=validate_samples([record(df,0,value=3.)],df,mission,settings,origin="simulation")
    result=condition_model(df,v["accepted"],settings)
    cell=next(x for x in result["predictions"] if x["site_id"]==df.iloc[0].site_id)
    s=settings["signal_std_log"]**2;n=settings["noise_std_log"]**2+settings["jitter"]
    expected=1.*3.**(s/(s+n))
    assert cell["conditioned_median_ug_l"]==pytest.approx(expected)
    assert cell["posterior_sd_log"]<settings["signal_std_log"]
    assert cell["illustrative_lower_ug_l"]<cell["conditioned_median_ug_l"]<cell["illustrative_upper_ug_l"]
    assert not result["calibrated"] and not result["scientifically_validated"]
    pd.testing.assert_frame_equal(df,before)

def test_update_retains_completed_visits_and_never_claims_validation(inputs):
    df,mission,planner,config=inputs
    rows=[record(df,0,"one",value=4),record(df,1,"two",value=5)]
    validation=validate_samples(rows,df,mission,config,origin="simulation")
    result=update_plan(df,mission,planner,config,validation)
    assert result["status"]=="experimental_simulation"
    assert result["benefit_claim"]=="not_established_no_independent_held_out_field_evaluation"
    for name in ("without_adaptation","adaptive_plan"):
        assert result[name]["status"]=="complete"
        assert {rows[0]["site_id"],rows[1]["site_id"]}.issubset(result[name]["selected_site_ids"])
    example=simulation_example(df,mission,planner,config)
    assert "NOT REAL FIELD DATA" in example["label"]
    assert example["result"]["validation"]["origin"]=="simulation"
    one=validate_samples(rows[:1],df,mission,config,origin="simulation")
    assert update_plan(df,mission,planner,config,one)["status"]=="insufficient_samples"

def test_heldout_uncertainty_requires_separation_and_is_labelled_synthetic(inputs):
    import hashlib
    df,mission,_,config=inputs
    dev=[];hold=[]
    for i in range(100):
        p=f"platform-{i}"
        bucket=int(hashlib.sha256(f"42:{p}".encode()).hexdigest(),16)%10
        (dev if bucket<7 else hold).append(p)
    rows=[record(df,i,f"sample-{i}",value=i+2.) for i in range(5)]
    for i,row in enumerate(rows):row["platform_id"]=(dev[i] if i<2 else hold[(i-2)%2])
    validated=validate_samples(rows,df,mission,config,origin="simulation")
    training=validated["accepted"][:2];heldout=validated["accepted"][2:]
    model=condition_model(df,training,config)
    blocked=assess_heldout(model,training,heldout,config)
    assert blocked["status"]=="not_reportable" and "forecast_issue_time_unknown" in blocked["reasons"]
    result=assess_heldout(model,training,heldout,config,assimilation_independence_basis="synthetic software fixture",
                          forecast_issue_time_utc="2026-08-14T00:00:00Z",simulation_fixture=True)
    assert result["status"]=="synthetic_fixture_only" and result["observations"]==3
    assert 0<=result["observation_interval_coverage"]<=1 and not result["scientifically_validated"]
    overlap=assess_heldout(model,training,[training[0],*heldout],config,
                           assimilation_independence_basis="synthetic software fixture",
                           forecast_issue_time_utc="2026-08-14T00:00:00Z",simulation_fixture=True)
    assert "training_and_holdout_overlap" in overlap["reasons"]

def test_plan_run_and_streamlit_workspace(tmp_path,monkeypatch):
    from test_ocean_data import grid
    from streamlit.testing.v1 import AppTest
    from coastaction.data.import_model import import_model
    from coastaction.evidence.case import run_alignment
    from coastaction.evidence.candidate_case import build_candidate_case
    from coastaction.evaluation.freeze import freeze
    from coastaction.planning.runs import create_plan_run,verify_plan_run
    from coastaction.planning.user_runs import load_update_run,load_plan_run,save_update_run
    shutil.copytree(ROOT/"config",tmp_path/"config")
    shutil.copytree(ROOT/"src",tmp_path/"src")
    shutil.copy2(ROOT/"requirements.lock",tmp_path/"requirements.lock")
    mission=change_mission(load_mission(tmp_path/"config/mission.json"),minimum_spacing_m=0)
    inventory=json.loads((tmp_path/"config/sources.json").read_text())
    raw=tmp_path/"synthetic.nc";grid(inventory["sources"][0]).to_netcdf(raw,engine="h5netcdf")
    case=import_model(tmp_path,raw,mission,inventory)
    aligned=run_alignment(tmp_path,case,None,None)
    candidate=build_candidate_case(tmp_path,case,aligned)
    evaluation=freeze(tmp_path,case,candidate)
    run=create_plan_run(tmp_path,case,evaluation)
    checked=verify_plan_run(tmp_path,case,run)
    assert checked["development_cases"]==8 and all(p["status"]=="complete" for p in checked["plans"].values())
    assert checked["simulation_status"]=="experimental_simulation"
    import socket
    def blocked(*args,**kwargs):raise AssertionError("Unexpected network access during cached demo")
    with monkeypatch.context() as offline:
        # Windows asyncio creates its wakeup pair over local loopback.
        # Keep blocking all application connections, even to localhost.
        import sys
        connect = socket.socket.connect
        def guarded_connect(sock, address):
            if (sys.platform == "win32" and isinstance(address, tuple)
                    and address[0] in ("127.0.0.1", "::1")
                    and sys._getframe(1).f_code is socket._fallback_socketpair.__code__):
                return connect(sock, address)
            blocked()
        offline.setattr(socket.socket,"connect",guarded_connect)
        offline.setattr(socket,"create_connection",blocked)
        app=AppTest.from_string(f"from pathlib import Path\nfrom coastaction.ui.workspace import render\nrender(Path({str(tmp_path)!r}))",default_timeout=60).run()
    assert not app.exception and not app.error and [t.label for t in app.tabs]==["Plan","Evidence","Results"]
    assert any(b.label=="Import and prepare case" for b in app.button)
    note_key=app.text_area[0].key
    app.text_area(key=note_key).input("Review note for this plan").run()
    app.button(key="save_current_plan").click().run()
    plan_dir=next(case.glob("interactive_plans/*"))
    assert load_plan_run(case,candidate,plan_dir)["review_notes"]=="Review note for this plan"
    import zipfile
    with zipfile.ZipFile(plan_dir/"handover.zip") as handover:
        assert {"sampling_brief.pdf","sites.csv","sites.geojson","data/model_regional_subset.nc",
                "data/candidate_cells.csv","data/alignment/model_satellite_cells.csv","requirements.lock"}<=set(handover.namelist())
    app.number_input(key="plan_capacity").set_value(3).run()
    app.button(key="open_saved_plan").click().run()
    assert not app.exception and app.number_input(key="plan_capacity").value==4
    assert any(t.value=="Review note for this plan" for t in app.text_area)
    # The interface stays focused; saved simulations still reopen for reproducible review.
    assert not any(button.key=="simulate_samples" for button in app.button)
    mission=load_plan_run(case,candidate,plan_dir)["mission"]
    candidates=pd.read_csv(candidate/"candidates.csv")
    planner=json.loads((tmp_path/"config/planner.json").read_text())
    adaptive=json.loads((tmp_path/"config/adaptive.json").read_text())
    example=simulation_example(candidates,mission,planner,adaptive)
    raw=pd.DataFrame(example["input_records"]).to_csv(index=False).encode()
    save_update_run(tmp_path,case,candidate,mission,planner,adaptive,example["result"],raw,"simulation")
    app.run()
    app.button(key="open_update").click().run()
    assert not app.exception and any("Simulation only" in w.value for w in app.warning)
    assert list(case.glob("updates/*/samples_original.csv"))
    version=next(r for r in app.radio if r.label=="Plan version")
    assert "Updated plan · simulation" in version.options
    version.set_value("Updated plan · simulation").run()
    assert not app.exception and any("Simulated update" in w.value for w in app.info)
    assert not app.error
    app.button(key="save_current_plan").click().run()
    updated_dir=sorted(case.glob("interactive_plans/*"))[-1]
    loaded_plan=load_plan_run(case,candidate,updated_dir)
    assert loaded_plan["update"]["result"]["validation"]["origin"]=="simulation"
    assert (updated_dir/"handover.zip").is_file()
    with zipfile.ZipFile(updated_dir/"handover.zip") as handover:
        assert {"samples_original.csv","sample_update.json","adaptive_settings.json"}<=set(handover.namelist())
    update_dir=next(case.glob("updates/*"))
    reopened=load_update_run(case,candidate,update_dir)
    assert reopened["engine_current"] and reopened["result"]["validation"]["origin"]=="simulation"
    new_session=AppTest.from_string(f"from pathlib import Path\nfrom coastaction.ui.workspace import render\nrender(Path({str(tmp_path)!r}))",default_timeout=60).run()
    assert new_session.button(key="open_update")
    new_session.button(key="open_update").click().run()
    assert not new_session.exception and any("Simulation only" in w.value for w in new_session.warning)
    new_session.button(key="open_saved_plan").click().run()
    assert not new_session.exception and any("Simulated update" in w.value for w in new_session.info)
    sample_path=update_dir/"samples_original.csv"
    original=sample_path.read_bytes();sample_path.write_bytes(original+b"changed")
    with pytest.raises(ValueError,match="changed"):load_update_run(case,candidate,update_dir)
    app.run()
    assert any("update cannot be used" in e.value.lower() or "failed verification" in e.value.lower() for e in app.error)
    sample_path.write_bytes(original)
    app.run()
    assert not app.exception and not app.error
    app.number_input(key="plan_capacity").set_value(3).run()
    assert not app.exception and any("settings changed" in x.value.lower() for x in app.info)
    selected=app.selectbox(key="selected_plan_site").value
    app.multiselect(key="plan_excluded").select(selected).run()
    assert not app.exception and app.selectbox(key="selected_plan_site").value!=selected
    app.multiselect(key="plan_required").select(selected).run()
    assert not app.exception and any("cannot also be excluded" in e.value for e in app.error)
    manifest=json.loads((case/"sources_manifest.json").read_text())
    processed=tmp_path/manifest["sources"]["primary_model"]["processed_path"]
    original_processed=processed.read_bytes();processed.write_bytes(original_processed+b"changed")
    app.run()
    assert any("failed verification" in e.value.lower() for e in app.error)
    processed.write_bytes(original_processed)
    with (run/"plans.json").open("a") as f:f.write(" ")
    with pytest.raises(ValueError,match="artifact changed"):verify_plan_run(tmp_path,case,run)

def test_empty_workspace_offers_data_import(tmp_path):
    from streamlit.testing.v1 import AppTest
    shutil.copytree(ROOT/"config",tmp_path/"config")
    app=AppTest.from_string(f"from pathlib import Path\nfrom coastaction.ui.workspace import render\nrender(Path({str(tmp_path)!r}))",default_timeout=30).run()
    assert not app.exception and any("first data case" in x.value for x in app.info)
    button=next(x for x in app.button if x.label=="Import and prepare case")
    button.click().run()
    assert not app.exception and any("Choose a model" in e.value for e in app.error)

def test_local_model_file_import_checks_metadata_and_prepares_case(tmp_path):
    from test_ocean_data import grid
    from coastaction.data.user_case import import_user_case
    shutil.copytree(ROOT/"config",tmp_path/"config")
    shutil.copytree(ROOT/"src",tmp_path/"src")
    shutil.copy2(ROOT/"requirements.lock",tmp_path/"requirements.lock")
    mission=change_mission(load_mission(tmp_path/"config/mission.json"),minimum_spacing_m=0)
    source=json.loads((tmp_path/"config/sources.json").read_text())["sources"][0]
    ds=grid(source)
    path=tmp_path/"model.nc"
    ds.to_netcdf(path,engine="h5netcdf")
    with pytest.raises(ValueError,match="metadata"):import_user_case(tmp_path,path,mission)
    ds.attrs.update({"subset:productId":source["product_id"],"subset:datasetId":source["dataset_id"]+"_"+source["version"]})
    ds.to_netcdf(path,mode="w",engine="h5netcdf")
    created=import_user_case(tmp_path,path,mission)
    assert all(created[k].is_dir() for k in ("case","alignment","candidate","evaluation"))
    assert (tmp_path/"data/raw"/created["case"].name/"primary_model"/"original_model.nc").read_bytes()==path.read_bytes()
    field=tmp_path/'field.csv'
    field.write_text('# Product: INSITU_GLO_BGC_DISCRETE_MY_013_046\n# Dataset: cmems_obs-ins_glo_bgc-chl_my_na_irr\n'
                     'parameter,platformId,time,longitude,latitude,depth,value,valueQc\n'
                     'CPHL,station,2026-08-15T12:00:00Z,24.81,60.01,0.5,1.2,1\n')
    created=import_user_case(tmp_path,path,mission,field_path=field)
    audit=json.loads((created['alignment']/'audit.json').read_text())
    assert audit['field_comparison']['matched_provisional']==1
    assert not audit['field_comparison']['independent_evaluation_ready']
    assert audit['sources']['field']['version']=='not_embedded_in_portal_csv'
    assert (created['alignment']/'field_original.csv').read_bytes()==field.read_bytes()
