"""Align an existing verified case with optional provided satellite/field files."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from coastaction.evidence.case import run_alignment
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('case',type=Path);p.add_argument('--satellite',type=Path);p.add_argument('--field',type=Path)
args=p.parse_args()
print(run_alignment(ROOT,args.case,args.satellite,args.field))
