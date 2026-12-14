"""Operator-supplied areas and map radii must match actual planning rules."""
import numpy as np
import pytest
from coastaction.planning.exclusions import validate_rectangle,excluded_site_ids
from coastaction.planning.engine import compare_methods
from coastaction.evidence.features import distances_m
from coastaction.ui.workspace import _coverage_circle,_model_map
from test_planning_adaptive import inputs,change_mission


def test_rectangle_includes_boundaries_and_applies_to_all_methods(inputs):
    df,base,config,_=inputs
    site=df.iloc[0]
    rectangle={"west":site.longitude,"east":site.longitude+.001,"south":site.latitude,"north":site.latitude+.001,"crs":"EPSG:4326"}
    excluded=excluded_site_ids(df,rectangle)
    assert excluded==[site.site_id]
    mission=change_mission(base,excluded_site_ids=excluded,minimum_spacing_m=0)
    plans=compare_methods(df,mission,config)
    assert all(p["status"]=="complete" and site.site_id not in p["selected_site_ids"] for p in plans.values())
    fig=_model_map(df,plans["balanced"],selected_site=plans["balanced"]["choices"][0]["site_id"],exclusion_rectangle=rectangle)
    assert len(fig.layout.shapes)==1 and fig.layout.shapes[0].x0==site.longitude


@pytest.mark.parametrize("rectangle",[
    {"west":1,"east":1,"south":2,"north":3,"crs":"EPSG:4326"},
    {"west":1,"east":2,"south":3,"north":2,"crs":"EPSG:4326"},
    {"west":1,"east":2,"south":2,"north":3,"crs":"EPSG:3857"},
    {"west":float('nan'),"east":2,"south":2,"north":3,"crs":"EPSG:4326"},
])
def test_invalid_rectangles_are_rejected(rectangle):
    with pytest.raises(ValueError):validate_rectangle(rectangle)


def test_coverage_ring_is_the_configured_geodesic_distance():
    longitude,latitude=_coverage_circle(56.4,11.2,2000.)
    distances=distances_m([56.4,*latitude],[11.2,*longitude])[0,1:]
    assert np.allclose(distances,2000.,atol=.01)
    assert longitude[0]==pytest.approx(longitude[-1]) and latitude[0]==pytest.approx(latitude[-1])
