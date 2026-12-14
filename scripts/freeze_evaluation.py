"""Freeze the evaluation rules before tuning the future planner."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coastaction.evaluation.freeze import freeze, verify_frozen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", type=Path, help="Saved model case directory")
parser.add_argument("candidates", type=Path, help="Candidate directory inside the case")
args = parser.parse_args()
run = freeze(ROOT, args.case.resolve(), args.candidates.resolve())
checked = verify_frozen(ROOT, args.case.resolve(), run)
print(f"Saved and verified evaluation: {run}")
print(f"Spatial split: {checked['split_counts']}; independent field evaluation is not ready.")
