"""Run the unchanged frozen benchmark and save its model-only results."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from coastaction.evaluation.benchmark import run_benchmark, verify_benchmark

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("case",type=Path)
parser.add_argument("evaluation",type=Path)
args=parser.parse_args()
run=run_benchmark(ROOT,args.case.resolve(),args.evaluation.resolve())
summary=verify_benchmark(ROOT,args.case.resolve(),run)
print(f"Benchmark: {run}")
print(f"Scenario partitions: {summary['evaluated_scenario_partitions']}; method runs: {summary['method_runs']}")
print(f"Plan failures: {len(summary['failures'])}; constraint violations: {len(summary['constraint_violations'])}")
sys.exit(1 if summary["constraint_violations"] else 0)
