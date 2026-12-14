"""Refresh public catalogue snapshots or rebuild the inventory offline."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from coastaction.data.catalogue import CANDIDATES, build_inventory

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--refresh",action="store_true")
    args=parser.parse_args()
    directory=ROOT/"source_records/catalogue"
    if args.refresh:
        import copernicusmarine
        directory=directory/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory.mkdir(parents=True,exist_ok=False)
        for _,product,*_ in CANDIDATES:
            result=copernicusmarine.describe(product_id=product,show_all_versions=True,disable_progress_bar=True,raise_on_error=True)
            (directory/f"{product}.json").write_text(result.model_dump_json(indent=2))
    result=build_inventory(directory,datetime.now(timezone.utc))
    output=directory/"source_inventory.json"
    if output.exists():
        output=directory/("source_inventory_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".json")
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(f"Resolved catalogue specifications: {output}")
    print("Local coverage still requires a real download. Review before promoting this inventory to config/sources.json.")
