"""KKWAK Studio launcher and offline integration test."""
import argparse, subprocess, sys
from pathlib import Path
from runtime.system import ROOT, simulate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--simulate',action='store_true',help='offline single-tick integration, no hardware')
    p.add_argument('--map',type=Path,default=ROOT/'2_PathPlanner/tests/sample_map.json')
    p.add_argument('--pitch',type=float,nargs=2,default=[.10,.10],metavar=('X','Y'))
    p.add_argument('--output',type=Path,default=ROOT/'output/runtime_report.json')
    a,rest=p.parse_known_args()
    if a.simulate:
        if rest: p.error('unexpected simulation arguments: '+str(rest))
        print(simulate(a.map,a.pitch,a.output))
    else:
        raise SystemExit(subprocess.call([sys.executable,str(ROOT/'0_GUI/main.py'),*rest],cwd=ROOT/'0_GUI'))
if __name__=='__main__': main()
