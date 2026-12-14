"""Prepare requests or acquire and validate a real Copernicus case."""
from pathlib import Path
import argparse, json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from coastaction.mission import load_mission
from coastaction.data.acquire import acquire_case, build_request
from coastaction.exports.records import create_run_dir, write_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission",type=Path,default=ROOT/"config/mission.json")
    parser.add_argument("--prepare-only",action="store_true",help="Save exact requests without a network call")
    parser.add_argument("--login",action="store_true",help="Use the official Toolbox login prompt before downloading")
    args=parser.parse_args()
    mission=load_mission(args.mission)
    inventory=json.loads((ROOT/"config/sources.json").read_text())
    if args.prepare_only:
        run=create_run_dir(ROOT/"runs/request_preparations")
        write_json(run/"mission.json",mission.model_dump(mode="json"))
        write_json(run/"requests.json",{s["role"]:build_request(mission,s) for s in inventory["sources"]})
        print(f"Requests prepared; no data downloaded: {run}")
        return 0
    if args.login:
        import copernicusmarine
        print("Sign in using the official Toolbox prompt. Credentials are stored outside this project.")
        if not copernicusmarine.login():
            print("Login did not complete. No data request was made.")
            return 2
    run=acquire_case(ROOT,mission,inventory)
    report=json.loads((run/"sources_manifest.json").read_text())
    print(f"Run record: {run}")
    for role,record in report["sources"].items():
        print(f"{role}: {record['status']} / {record.get('qc',{}).get('status','not verified')}")
    print("Independent field evaluation: not yet validated.")
    return 0 if report["model_case_usable"] else 2

if __name__=="__main__":
    raise SystemExit(main())
