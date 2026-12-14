"""Re-run frozen evaluation checks and reject modified evidence or rules."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coastaction.evaluation.freeze import verify_frozen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", type=Path, help="Saved model case directory")
parser.add_argument("evaluation", type=Path, help="Frozen evaluation directory")
args = parser.parse_args()
checked = verify_frozen(ROOT, args.case.resolve(), args.evaluation.resolve())
print("Frozen benchmark checks reproduce.")
print(checked["results"])
