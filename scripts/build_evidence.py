"""Build reproducible candidate and site-evidence records for a saved case."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coastaction.evidence.candidate_case import build_candidate_case, verify_candidate_case

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", type=Path, help="Saved model case directory")
parser.add_argument("alignment", type=Path, help="Alignment directory inside the saved case")
args = parser.parse_args()
run = build_candidate_case(ROOT, args.case.resolve(), args.alignment.resolve())
checked = verify_candidate_case(ROOT, args.case.resolve(), run)
print(f"Saved verified candidates: {run}")
print(f"Valid model cells: {checked['summary']['model_valid_cells']}; access is unverified.")
