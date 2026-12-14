from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coastaction.check_project import check_project
if __name__ == "__main__":
    path = check_project(ROOT)
    print(f"PASS: mission validated and synthetic NetCDF read correctly. Run record: {path}")
