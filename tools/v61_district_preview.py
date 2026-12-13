"""Reuse the repository's validated historical district polygons for V6.1."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def fingerprint(paths,source_id):
    entries=[]
    for path in paths:
        path=Path(path); st=path.stat(); entries.append((str(path.resolve()),st.st_size,st.st_mtime_ns))
    return hashlib.sha256(json.dumps([source_id,entries]).encode()).hexdigest()[:20]


def ascii_name(name):
    return ''.join(c for c in unicodedata.normalize('NFKD',name.replace('Đ','D').replace('đ','d')) if not unicodedata.combining(c))


def prepare(args):
    import osmnx as ox
    from src.hanoi_route_art.config import load_preset
    from src.hanoi_route_art.map_engine import load_map,road_edges
    from src.hanoi_route_art.district_engine import DISTRICTS,DISTRICT_FILE,SOURCE_FILE,SOURCE_ID,load_districts,strict_subgraph
    wanted=args.districts or list(DISTRICTS)
    if len(set(wanted))!=len(wanted) or any(k not in DISTRICTS for k in wanted): raise ValueError('Invalid historical district list')
    preset=load_preset('full_hanoi')
    boundary=args.boundary_source or (DISTRICT_FILE if DISTRICT_FILE.exists() else SOURCE_FILE)
    def cache_dir(): return args.cache_dir/fingerprint([preset.graph_path,preset.boundary_path,boundary],SOURCE_ID)
    def entries(directory): return [(ascii_name(DISTRICTS[k]),directory/f'{k}.graphml') for k in wanted]
    if boundary.exists():
        directory=cache_dir(); items=entries(directory)
        if not args.rebuild and all(p.is_file() and p.stat().st_size>0 for _,p in items):
            print('[DISTRICTS] Reusing',directory,flush=True); return items
    graph,city,_=load_map(preset)
    if city is None: raise ValueError('Saved full-Hanoi boundary is required')
    districts=load_districts(city,args.boundary_source)
    boundary=args.boundary_source or DISTRICT_FILE; directory=cache_dir(); directory.mkdir(parents=True,exist_ok=True)
    edges=road_edges(graph); items=entries(directory); failures=[]
    for key,(_,path) in zip(wanted,items):
        if not args.rebuild and path.is_file() and path.stat().st_size>0: continue
        temp=path.with_suffix('.tmp.graphml')
        try:
            row=districts.loc[districts.district_id==key].iloc[0]
            sub,_=strict_subgraph(graph,edges,row.geometry)
            ox.io.save_graphml(sub,filepath=temp); temp.replace(path)
            print('[DISTRICT]',key,len(sub),sub.number_of_edges(),flush=True)
        except Exception as exc:
            failures.append(f'{key}: {exc}')
        finally: temp.unlink(missing_ok=True)
    if failures: raise RuntimeError('District extraction failed: '+'; '.join(failures))
    return items


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--districts',nargs='+'); ap.add_argument('--boundary-source',type=Path)
    ap.add_argument('--cache-dir',type=Path,default=ROOT/'cache'/'v61_district_graphs'); ap.add_argument('--rebuild',action='store_true')
    args,video=ap.parse_known_args()
    if '--video' not in video: ap.error('Supply --video and V6.1 preview options; see tools/v61_video.py --help')
    if any(x in video for x in ('--graph','--region')): ap.error('District mode selects its own strict graphs')
    items=prepare(args); cmd=[sys.executable,str(Path(__file__).with_name('v61_video.py')),'--legacy-districts']
    for name,path in items: cmd+=['--region',f'{name}={path}']
    subprocess.run(cmd+video,check=True)


if __name__=='__main__': main()
