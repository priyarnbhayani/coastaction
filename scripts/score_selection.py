"""Score fixed site IDs against the frozen model-only comparison."""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coastaction.evaluation.freeze import compare_selection, scenario_view, verify_frozen
from coastaction.mission import load_mission

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", type=Path)
parser.add_argument("evaluation", type=Path)
parser.add_argument("selection", type=Path, help="JSON object containing selected_site_ids (including completed visits)")
parser.add_argument("--partition", choices=("development","held_out","full"), default="development")
parser.add_argument("--scenario", choices=("actual_forecast","ordinary_signal","elevated_signal","missing_signal","poor_source_agreement","coastal_edge_proxy"), default="actual_forecast")
args = parser.parse_args()
case, evaluation = args.case.resolve(), args.evaluation.resolve()
checked = verify_frozen(ROOT,case,evaluation)
candidate_run = case / "candidates" / checked["manifest"]["candidates_id"]
candidates = pd.read_csv(candidate_run / "candidates.csv")
if args.partition != "full":
    split = pd.read_csv(evaluation / "split_manifest.csv")
    ids = set(split.loc[split.partition==args.partition,"site_id"])
    candidates = candidates.loc[candidates.site_id.isin(ids)].copy()
candidates = scenario_view(candidates,json.loads((evaluation/"cases.json").read_text()),args.scenario)
selected = json.loads(args.selection.read_text())["selected_site_ids"]
if not isinstance(selected,list) or any(not isinstance(x,str) for x in selected):
    raise ValueError("selected_site_ids must be a JSON list of strings.")
result = compare_selection(candidates,load_mission(case/"mission.json"),
                           json.loads((evaluation/"protocol.json").read_text()),selected)
result["partition"] = args.partition
result["scenario"] = args.scenario
print(json.dumps(result,indent=2))
