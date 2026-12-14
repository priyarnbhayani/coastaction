from pathlib import Path
import argparse, json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from coastaction.data.cache import verify_case
parser=argparse.ArgumentParser(description="Recheck a cached case offline, including raw/processed checksums.")
parser.add_argument("case",type=Path,help="Path to a runs/data_cases case directory")
args=parser.parse_args()
result=verify_case(ROOT,args.case)
print(json.dumps({k:v for k,v in result.items() if k!="manifest"},indent=2))
raise SystemExit(0 if result["model_case_usable"] else 2)
