"""The real seabed source, constraints and handover share the same grid values."""
import csv
import copy
import json
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from coastaction.planning.bathymetry import (load_grid, lookup_grid, enrich_candidates,
                                            screen_settings, context_for_candidates)
from coastaction.planning.engine import compare_methods, select_sites
from coastaction.exports.handover import make_handover, sites_csv
from coastaction.exports.brief import render_brief
from test_planning_adaptive import inputs, change_mission
from test_handover import context, text_from_pdf

ROOT = Path(__file__).resolve().parents[1]


def fixture_grid():
    matrix = (.04, 0., 0., 24.8, 0., -.03, 0., 60.08, 0., 0., 0., 0., 0., 0., 0., 1.)
    return {"metadata":{"sha256":"fixture-grid","source_name":"Synthetic grid"},
            "transform":matrix,"values":np.array([[-2.,0.,-3.],[-3.,-.2,-4.],[-1.,-2.,-5.]])}


def test_real_source_value_and_outside_coverage():
    grid=load_grid(ROOT)
    assert grid["metadata"]["coverage_id"] == "emodnet__mean_2022"
    values=lookup_grid(grid,[56.5748,60.1],[11.4583,24.9])
    assert values[0] == pytest.approx(-25.845638,abs=1e-5)
    assert np.isnan(values[1])


def test_tampered_grid_is_rejected(tmp_path):
    target=tmp_path/"source_records/emodnet";target.mkdir(parents=True)
    (target/"source.json").write_bytes((ROOT/"source_records/emodnet/source.json").read_bytes())
    (target/"danish_seas_2022.tif").write_bytes(b"tampered grid")
    with pytest.raises(ValueError,match="checksum"):
        load_grid(tmp_path)


def test_grid_screen_applies_to_every_method_and_required_sites(inputs):
    candidates,mission,planner,_=inputs
    grid=fixture_grid();screen=screen_settings(grid,True,.5)
    enriched=enrich_candidates(candidates,grid,screen)
    eligible=set(enriched.loc[enriched.scenario_allowed,"site_id"])
    excluded=set(enriched.loc[~enriched.scenario_allowed,"site_id"])
    assert excluded and len(eligible)>=mission.constraints.sample_capacity
    plans=compare_methods(enriched,mission,{**planner,"bathymetry_screen":screen})
    for plan in plans.values():
        assert plan["status"]=="complete"
        assert set(plan["selected_site_ids"])<=eligible
    conflict=change_mission(mission,required_site_ids=[next(iter(excluded))])
    assert select_sites(enriched,conflict,{**planner,"bathymetry_screen":screen})["reason"]=="mandatory_site_not_eligible"
    unfiltered=enrich_candidates(candidates,grid,screen_settings(grid,False,.5))
    assert "scenario_allowed" not in unfiltered
    with pytest.raises(ValueError,match="differs"):
        enrich_candidates(candidates,grid,{**screen,"source_sha256":"wrong"})


def test_zero_depth_threshold_still_rejects_grid_at_datum():
    grid=fixture_grid();screen=screen_settings(grid,True,0)
    candidates=pd.DataFrame({"site_id":["below","datum"],
                             "latitude":[60.07,60.07],"longitude":[24.82,24.86]})
    result=enrich_candidates(candidates,grid,screen).set_index("site_id")
    assert result.loc["below","scenario_allowed"]
    assert not result.loc["datum","scenario_allowed"]


def test_seabed_values_are_consistent_across_result_csv_and_brief(inputs):
    candidates,mission,planner,_,evidence,audit=context(inputs)
    grid=fixture_grid();screen=screen_settings(grid,True,.5)
    candidates=enrich_candidates(candidates,grid,screen)
    settings={**planner,"bathymetry_screen":screen}
    plans=compare_methods(candidates,mission,settings)
    bathymetry=context_for_candidates(candidates,grid)
    package=make_handover("case","candidate",mission,settings,plans,evidence,{"sources":{}},audit,
                          bathymetry_context=bathymetry)
    result=package["result"]
    csv_rows=list(csv.DictReader(StringIO(sites_csv(result).decode())))
    pdf_text=text_from_pdf(render_brief(package))
    for row,csv_row in zip(result["selected_sites"],csv_rows):
        assert float(csv_row["seabed_grid_elevation_m"]) == row["seabed_grid_elevation_m"]
        assert float(csv_row["seabed_grid_depth_below_lat_m"]) == -row["seabed_grid_elevation_m"]
        assert f"{row['seabed_grid_depth_below_lat_m']:.1f} m below LAT" in pdf_text
    assert package["source_manifest"]["sources"]["bathymetry_context"]["sha256"]=="fixture-grid"
    altered=copy.deepcopy(bathymetry)
    altered["locations"][result["selected_sites"][0]["site_id"]]["elevation_m"]=1.0
    with pytest.raises(ValueError,match="does not pass"):
        make_handover("case","candidate",mission,settings,plans,evidence,{"sources":{}},audit,
                      bathymetry_context=altered)
    zero_settings={**settings,"bathymetry_screen":screen_settings(grid,True,0)}
    altered["locations"][result["selected_sites"][0]["site_id"]]["elevation_m"]=0.0
    with pytest.raises(ValueError,match="does not pass"):
        make_handover("case","candidate",mission,zero_settings,plans,evidence,{"sources":{}},audit,
                      bathymetry_context=altered)
