"""Save baseline plans, transparent choices and development-case checks."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from coastaction.planning.runs import create_plan_run,verify_plan_run

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("case",type=Path)
parser.add_argument("evaluation",type=Path)
args=parser.parse_args()
run=create_plan_run(ROOT,args.case.resolve(),args.evaluation.resolve())
checked=verify_plan_run(ROOT,args.case.resolve(),run)
print(f"Saved verified plans: {run}")
print({method:plan["status"] for method,plan in checked["plans"].items()})
print("Adaptive example is simulated; field validation remains unavailable.")
