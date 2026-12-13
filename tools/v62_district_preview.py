"""Adaptive V6.2 preview using cached validated historical district graphs."""
import argparse
from pathlib import Path
import subprocess
import sys
from v61_district_preview import ROOT, prepare, ascii_name


def main():
    from src.hanoi_route_art.district_engine import DISTRICTS,DISTRICT_FILE
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--districts',nargs='+'); ap.add_argument('--boundary-source',type=Path)
    ap.add_argument('--cache-dir',type=Path,default=ROOT/'cache'/'v61_district_graphs'); ap.add_argument('--rebuild',action='store_true')
    ap.add_argument('--no-cross-district',action='store_true'); ap.add_argument('--fallback-graph',type=Path,default=ROOT/'data/maps/hanoi_urban_walk_5000.graphml')
    args,video=ap.parse_known_args()
    if '--video' not in video or any(x in video for x in ('--graph','--region','--boundaries')): ap.error('Supply --video and V6.2 preview options; district mode selects its own graphs and boundaries')
    items=prepare(args); names={ascii_name(n):n for n in DISTRICTS.values()}
    cmd=[sys.executable,str(Path(__file__).with_name('v62_video.py'))]
    for name,path in items: cmd+=['--region',f'{names[name]}={path}']
    if not args.no_cross_district and args.fallback_graph.is_file(): cmd+=['--region',f'Central Hanoi={args.fallback_graph}']
    if DISTRICT_FILE.is_file(): cmd+=['--boundaries',str(DISTRICT_FILE)]
    subprocess.run(cmd+video,check=True)


if __name__=='__main__': main()
