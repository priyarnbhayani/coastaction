"""Geographic context must not alter the scientific values or site choices."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from coastaction.ui.coastline import coastline_for
from coastaction.ui.workspace import _model_map
from scripts.build_coastline_asset import build

ROOT = Path(__file__).resolve().parents[1]


def test_bundled_coastline_rebuilds_from_preserved_source(tmp_path):
    source = ROOT / "source_records/natural_earth/ne_10m_coastline.zip"
    expected = ROOT / "assets/nordic_coastline_10m.json"
    output = tmp_path / "coastline.json"
    build(source, output)
    assert output.read_bytes() == expected.read_bytes()
    data = json.loads(output.read_text())
    assert data["source_version"] == "5.0.0-pre9"
    assert data["source_sha256"] == "bfa04cdbcbef07ef90dfca1dabb48062eca29900a113df0f389303e255484017"
    x, y, covered = coastline_for(ROOT, (10.89, 56.2, 11.61, 56.7))
    assert covered and any(a is not None and 10.89 <= a <= 11.61 and 56.2 <= b <= 56.7
                           for a, b in zip(x, y))
    assert coastline_for(ROOT, (-8, 50, -7, 51)) == ([], [], False)


def test_map_preserves_differences_missing_values_and_selected_site():
    df = pd.DataFrame([
        {"latitude":56.3,"longitude":11.0,"chlorophyll_ug_l":1.,"satellite_chlorophyll_ug_l":3.,"satellite_comparison_status":"matched_context_only"},
        {"latitude":56.3,"longitude":11.5,"chlorophyll_ug_l":2.,"satellite_chlorophyll_ug_l":np.nan,"satellite_comparison_status":"satellite_missing"},
        {"latitude":56.6,"longitude":11.0,"chlorophyll_ug_l":3.,"satellite_chlorophyll_ug_l":4.,"satellite_comparison_status":"matched_context_only"},
        {"latitude":56.6,"longitude":11.5,"chlorophyll_ug_l":4.,"satellite_chlorophyll_ug_l":6.,"satellite_comparison_status":"matched_context_only"},
    ])
    original = df.copy(deep=True)
    plan = {"choices":[{"site_id":"site-a","longitude":11.0,"latitude":56.3,"order":1}]}
    fig = _model_map(df, plan, "difference", root=ROOT, selected_site="site-a")
    grid = np.asarray(fig.data[0].z, dtype=float)
    assert grid[0,0] == 2. and np.isnan(grid[0,1])
    assert any(trace.name == "Coastline" for trace in fig.data)
    assert fig.data[-1].customdata[0] == "site-a"
    assert fig.data[-1].marker.color[0] == "#f5c869"
    pd.testing.assert_frame_equal(df, original)
