from pathlib import Path
import pandas as pd
import pytest
from coastaction.ui.portfolio import REGIONS, load_case, plan_case

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("region", REGIONS)
def test_saved_selections(region):
    mission, cells = load_case(ROOT, region)
    plans = plan_case(ROOT, mission, cells, False, 4)
    reference = pd.read_csv(ROOT / "demo" / region.lower() / "comparison.csv")
    for row in reference.itertuples():
        plan = plans[row.method]
        assert plan["selected_site_ids"] == row.selected_site_ids.split(";")
        count = sum(x["incremental_coverage_cells"] for x in plan["choices"])
        assert count / cells.model_valid.sum() == pytest.approx(row.model_grid_coverage_fraction)


@pytest.mark.parametrize("region", REGIONS)
def test_budget_and_scope(region):
    mission, cells = load_case(ROOT, region)
    for count in (3, 4, 5):
        difference = region != "Helsinki"
        plan = plan_case(ROOT, mission, cells, difference, count)["balanced"]
        assert plan["status"] == "complete" and len(set(plan["selected_site_ids"])) == count
        if difference:
            selected = cells[cells.site_id.isin(plan["selected_site_ids"])]
            assert (selected.satellite_comparison_status == "matched_context_only").all()
        if region == "Kattegat" and count == 4:
            assert sum(x["incremental_coverage_cells"] for x in plan["choices"]) == 20
    assert mission.constraints.sample_capacity == 4
