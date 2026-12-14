"""V7.8 refinement benchmark using the exact saved V7.7 road edge IDs.

This is an incremental post-processing experiment, not end-to-end generation.
Input identity, camera plan, frame identity and seed raster metrics are checked.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from v63_global import GlobalRoads,GlobalCartography
from v62_cartography import Cartography
from v70_features import WIDTH,HEIGHT,source_mask,extract
from v70_feature_lab import read_scene
from v76_feature_lab import open_writer,publish_video,sha256_file
from v77_direct import make_target,pixel_metrics
from v78_coherence import CoherentProjection,refine,jaccard,stable_corridor_jaccard

METRICS=tuple(f"{k}_{t}px" for t in (1,2,4,6) for k in ("coverage","precision","f1"))

def camera_tuple(c):
    c=tuple(map(float,c))
    if len(c)!=4 or not all(map(math.isfinite,c)) or c[2]<=0:
        raise ValueError("Invalid V7.7 camera")
    return c

def load_seed(root,args,hashes):
    report=json.loads((root/"report.json").read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("profile")!="direct_edge_v77":
        raise ValueError("Expected a complete V7.7 benchmark")
    for key,value in dict(source_sha256=hashes[0],graph_sha256=hashes[1],
                          fps=args.fps,duration=args.duration).items():
        if report.get(key)!=value:
            raise ValueError(f"V7.7 mismatch: {key}")
    scenes={}
    for s in report["scenes"]:
        start=float(s["start"])
        if start not in args.starts: continue
        if start in scenes: raise ValueError("Duplicate scene")
        folder=root/s["directory"]
        with (folder/"frames.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        n=round(args.duration*args.fps)
        if s["frames"]!=n or len(rows)!=n or [int(r["frame"]) for r in rows]!=list(range(n)):
            raise ValueError("V7.7 frame count/order mismatch")
        path=folder/"selected_edges.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; keep the original V7.7 selected_edges.npz")
        with np.load(path,allow_pickle=False) as data:
            ids=data["fixed_edge_ids" if args.seed_mode=="fixed" else "edge_ids"]
            offsets=data["fixed_offsets" if args.seed_mode=="fixed" else "offsets"]
            if args.seed_mode=="fixed":
                cameras=[camera_tuple(c) for c in data["fixed_cameras"]]
            else:
                starts=data["block_starts"]
                cams=data["cameras"]
                if len(starts)!=len(cams) or not len(starts) or int(starts[0])!=0:
                    raise ValueError("Invalid block camera plan")
                cameras=[]
                for j,(a,c) in enumerate(zip(starts,cams)):
                    b=int(starts[j+1]) if j+1<len(starts) else n
                    a=int(a)
                    if not 0<=a<b<=n or a!=len(cameras): raise ValueError("Invalid block interval")
                    cameras.extend([camera_tuple(c)]*(b-a))
        if (len(cameras)!=n or len(offsets)!=n+1 or offsets[0]!=0 or offsets[-1]!=len(ids)
                or np.any(np.diff(offsets)<0) or ids.ndim!=1 or ids.dtype.kind not in "iu"
                or offsets.dtype.kind not in "iu"):
            raise ValueError("Malformed V7.7 edge archive")
        # Source report stores cameras as tuple strings. Verify archive plan too.
        import ast
        key="fixed_camera" if args.seed_mode=="fixed" else "camera"
        for i,c in enumerate(cameras):
            if camera_tuple(ast.literal_eval(rows[i][key]))!=c:
                raise ValueError("V7.7 edge archive camera differs from CSV")
        scenes[start]=(s,rows,ids,offsets,cameras)
    if set(scenes)!=set(args.starts):
        raise ValueError("V7.7 baseline missing requested scenes")
    return report,scenes

class Cache:
    def __init__(self,roads,capacity):
        self.roads=roads; self.capacity=capacity; self.items=OrderedDict(); self.builds=0
    def get(self,camera):
        if camera not in self.items:
            self.items[camera]=CoherentProjection(self.roads,camera); self.builds+=1
        self.items.move_to_end(camera)
        while len(self.items)>self.capacity: self.items.popitem(last=False)
        return self.items[camera]

def read_number(row,key):
    v=row[key]
    return None if v in ("",None) else float(v)

def assert_seed(row,metrics,prefix):
    for k,v in metrics.items():
        old=read_number(row,prefix+"source_all_"+k)
        if ((old is None)!=(v is None) or
                (old is not None and abs(old-v)>1e-8)):
            raise ValueError(f"V7.7 saved edge raster differs from CSV at frame {row['frame']}: {k}")

def art(mask):
    img=np.full((HEIGHT,WIDTH,3),(12,15,18),np.uint8)
    img[mask!=0]=(243,226,174)
    return img

def comparison(mask,seed,image,sec):
    panels=np.hstack((cv2.cvtColor(mask*255,cv2.COLOR_GRAY2BGR),art(seed),art(image)))
    out=cv2.copyMakeBorder(panels,36,36,0,0,cv2.BORDER_CONSTANT,value=(12,15,18))
    for i,label in enumerate((f"Source | {sec:.2f}s","V7.7 | same camera","V7.8 | refined roads")):
        cv2.putText(out,label,(i*WIDTH+12,25),cv2.FONT_HERSHEY_SIMPLEX,.56,(235,235,235),1,cv2.LINE_AA)
    cv2.putText(out,"Unmodified real road edges | same camera | no synthetic joins",
                (12,HEIGHT+60),cv2.FONT_HERSHEY_SIMPLEX,.52,(185,190,195),1,cv2.LINE_AA)
    return out

def preview(cart,camera,paths,sec,total,length,args):
    bg,pix=cart.background(0,camera)
    # Dim the actual map including road names, not the highlight. Retain map
    # attribution and side panel. AA is display-only and excluded from F1.
    bg=np.rint(bg.astype(np.float32)*args.background_gain).astype(np.uint8)
    for p in paths:
        cv2.polylines(bg,[pix(p)],False,(242,225,170),args.stroke,cv2.LINE_AA)
    return Cartography.compose(cart,bg,pix,[],"Full Hanoi",["Full Hanoi"],sec,total,{"length_m":length})

def average(rows,k):
    values=[r[k] for r in rows if r[k] is not None]
    return mean(values) if values else None

def compare(rows,k):
    pairs=[(r["v77_"+k],r[k]) for r in rows if r["v77_"+k] is not None and r[k] is not None]
    ds=[b-a for a,b in pairs]
    # Component count and ratio are lower-is-better; edge count is diagnostic.
    direction=-1 if k in ("weak_components","fragmentation_ratio","screen_components_2x") else 1
    out=dict(before=mean(a for a,b in pairs) if pairs else None,
             after=mean(b for a,b in pairs) if pairs else None,
             delta=mean(ds) if ds else None,unchanged=sum(abs(d)<=1e-9 for d in ds),frames=len(ds))
    if k=="selected_edges":
        out.update(increased=sum(d>1e-9 for d in ds),decreased=sum(d< -1e-9 for d in ds))
    else:
        out.update(improved=sum(direction*d>1e-9 for d in ds),regressed=sum(direction*d< -1e-9 for d in ds))
    return out

def run_scene(args,cap,total,start,folder,roads,cart,baseline):
    folder.mkdir(parents=True)
    scene,old_rows,edge_ids,offsets,cameras=baseline
    if np.any(edge_ids<0) or np.any(edge_ids>=len(roads.edges)):
        raise ValueError("V7.7 archive contains invalid edge IDs for current graph")
    cache=Cache(roads,args.cache_cameras)
    previous_camera=None; previous=set(); previous_seed=set()
    previous_image=previous_seed_image=previous_guide=None
    rows=[]; arrays=[]; extraction=projection=refining=rendering=0.
    temps=[folder/"comparison.partial.mp4"]; finals=[folder/"comparison.mp4"]; writers=[]
    if cart is not None:
        temps.append(folder/"preview.partial.mp4"); finals.append(folder/"preview.mp4")
    n=len(old_rows); prefix="fixed_" if args.seed_mode=="fixed" else ""
    try:
        writers.append(open_writer(temps[0],args.fps,(WIDTH*3,HEIGHT+72)))
        if cart is not None: writers.append(open_writer(temps[1],args.fps,(1280,720)))
        for i,(sec,frame) in enumerate(read_scene(cap,start,args.duration,args.fps)):
            if i>=n: raise RuntimeError("Too many source frames")
            t=perf_counter()
            mask=source_mask(frame); fs,_=extract(mask); target=make_target(mask,fs)
            old=old_rows[i]
            if abs(float(old["timestamp"])-sec)>1e-8 or int(old["reference_pixels"])!=int(target.reference.sum()):
                raise ValueError(f"V7.7 source mismatch at {start} frame {i}")
            extraction+=perf_counter()-t; t=perf_counter()
            camera=cameras[i]
            if camera!=previous_camera:
                previous=set(); previous_seed=set()
                previous_image=previous_seed_image=previous_guide=None
            p=cache.get(camera); projection+=perf_counter()-t; t=perf_counter()
            seed=set(map(int,edge_ids[offsets[i]:offsets[i+1]]))
            if len(seed)!=int(offsets[i+1]-offsets[i]):
                raise ValueError("Duplicate seed edge IDs")
            result=refine(p,target,seed,previous,previous_image,previous_guide,
                          args.max_new,args.max_bridges,args.bridge_hops,args.bridge_expansions)
            assert_seed(old,result["baseline_metrics"],prefix)
            if int(old[prefix+"selected_edges"])!=len(seed) or int(old[prefix+"weak_components"])!=result["baseline_components"]:
                raise ValueError("V7.7 graph index or edge set differs from CSV")
            row=dict(frame=i,timestamp=sec,camera=str(camera),reference_pixels=int(target.reference.sum()),
                     v77_selected_edges=len(seed),selected_edges=len(result["ids"]),
                     v77_weak_components=result["baseline_components"],weak_components=result["weak_components"],
                     v77_screen_components_2x=result["baseline_screen_components_2x"],
                     screen_components_2x=result["screen_components_2x"],
                     v77_screen_largest_fraction_2x=result["baseline_screen_largest_fraction_2x"],
                     screen_largest_fraction_2x=result["screen_largest_fraction_2x"],
                     v77_fragmentation_ratio=result["baseline_components"]/max(len(seed),1),
                     fragmentation_ratio=result["weak_components"]/max(len(result["ids"]),1),
                     v77_edge_jaccard=jaccard(seed,previous_seed) if previous_camera==camera else None,
                     edge_jaccard=result["edge_jaccard"] if previous_camera==camera else None,
                     v77_stable_pixel_jaccard=stable_corridor_jaccard(previous_seed_image,result["baseline_image"],
                                             previous_guide,target.guide_distance),
                     stable_pixel_jaccard=result["stable_pixel_jaccard"],
                     v77_blank_with_boundary=int(target.reference.any() and not result["baseline_image"].any()),
                     blank_with_boundary=int(target.reference.any() and not result["image"].any()))
            for k in METRICS:
                row["source_all_"+k]=result["metrics"][k]; row["v77_source_all_"+k]=result["baseline_metrics"][k]
            for k in result["detail"]:
                row[k+"_recall_2px"]=result["detail"][k]
                row["v77_"+k+"_recall_2px"]=result["baseline_detail"][k]
            for k in ("representative_swaps","added_edges","removed_edges","exact_bridge_edges",
                      "bridge_expansions","rejected","guard_regressed","length_m"):
                row[k]=result[k]
            rows.append(row); arrays.append(result["ids"])
            previous_camera=camera; previous=set(map(int,result["ids"])); previous_seed=seed
            previous_image=result["image"]; previous_seed_image=result["baseline_image"]
            previous_guide=target.guide_distance
            refining+=perf_counter()-t; t=perf_counter()
            view=comparison(mask,result["baseline_image"],result["image"],sec)
            writers[0].write(view)
            if cart is not None:
                mapped=preview(cart,camera,result["paths"],sec,total,result["length_m"],args)
                writers[1].write(mapped)
            if i in (0,n//2,n-1):
                if not cv2.imwrite(str(folder/f"frame_{i:04}.png"),view):
                    raise RuntimeError("Cannot write comparison PNG")
                if cart is not None and not cv2.imwrite(str(folder/f"map_{i:04}.png"),mapped):
                    raise RuntimeError("Cannot write map PNG")
            rendering+=perf_counter()-t
            if (i+1)%12==0 or i+1==n:
                print(f"[V78] {start:g}s {i+1}/{n} F1@1={row['source_all_f1_1px']} bridges={row['exact_bridge_edges']}",flush=True)
        if len(rows)!=n: raise RuntimeError("Incomplete output")
        for w in writers: w.release()
        for temp,final in zip(temps,finals): publish_video(temp,final,n)
    finally:
        for w in writers: w.release()
        for temp in temps: temp.unlink(missing_ok=True)
    with (folder/"frames.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Per-frame camera array supports either original V7.7 mode.
    np.savez_compressed(folder/"selected_edges.npz",edge_ids=np.concatenate(arrays),
                        offsets=np.r_[0,np.cumsum([len(x) for x in arrays])],
                        frame_cameras=np.asarray(cameras))
    plan=[]
    for i,c in enumerate(cameras):
        if not plan or tuple(plan[-1]["camera"])!=c:
            plan.append(dict(start_frame=i,end_frame=i+1,camera=list(c)))
        else:
            plan[-1]["end_frame"]=i+1
    (folder/"plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    summary=dict(start=start,directory=folder.name,frames=n,extraction_seconds=extraction,
                 projection_seconds=projection,refinement_seconds=refining,render_seconds=rendering,
                 incremental_seconds=extraction+projection+refining+rendering,projection_builds=cache.builds,
                 camera_changes=len(plan)-1,
                 v77_experiment_seconds=sum(scene[k] for k in ("extraction_seconds","planning_seconds","direct_seconds","render_seconds")))
    for k in rows[0]:
        if k.endswith(("1px","2px","4px","6px","_jaccard","_ratio","selected_edges","weak_components","_2x")):
            summary[k]=average(rows,k)
        elif k in ("representative_swaps","added_edges","removed_edges","exact_bridge_edges",
                   "bridge_expansions","rejected","guard_regressed","blank_with_boundary","v77_blank_with_boundary"):
            summary[k]=sum(r[k] for r in rows)
    return summary,rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("graph","video","baseline-v77"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--starts",nargs="+",type=float,default=[60,120])
    p.add_argument("--duration",type=float,default=2.)
    p.add_argument("--fps",type=int,default=24)
    p.add_argument("--seed-mode",choices=("optimized","fixed"),default="optimized")
    p.add_argument("--max-new",type=int,default=512)
    p.add_argument("--max-bridges",type=int,default=64)
    p.add_argument("--bridge-hops",type=int,default=4)
    p.add_argument("--bridge-expansions",type=int,default=2500)
    p.add_argument("--cache-cameras",type=int,default=2)
    p.add_argument("--background-gain",type=float,default=.48)
    p.add_argument("--stroke",type=int,default=3)
    p.add_argument("--output",type=Path,default=Path("output/v78_coherence"))
    p.add_argument("--index-cache",type=Path,default=Path("cache/v63_index"))
    p.add_argument("--no-map-preview",action="store_true")
    boundary=Path(__file__).resolve().parents[1]/"data/boundaries/hanoi_legacy_districts_2020.geojson"
    p.add_argument("--boundaries",type=Path,default=boundary if boundary.is_file() else None)
    args=p.parse_args()
    if (not math.isfinite(args.duration) or args.duration<=0 or args.fps<=0
            or round(args.duration*args.fps)<1 or len(set(args.starts))!=len(args.starts)
            or any(not math.isfinite(s) or s<0 for s in args.starts)
            or not 0<=args.max_new<=4096 or not 0<=args.max_bridges<=512
            or not 1<=args.bridge_hops<=8 or not 0<=args.bridge_expansions<=20000
            or not 1<=args.cache_cameras<=4 or not .15<=args.background_gain<=1.
            or not 1<=args.stroke<=6):
        p.error("Invalid refinement settings")
    if args.output.exists() and any(args.output.iterdir()): p.error("Choose an empty output directory")
    hashes=(sha256_file(args.video),sha256_file(args.graph))
    old_report,baselines=load_seed(args.baseline_v77,args,hashes)
    cap=cv2.VideoCapture(str(args.video))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS)); total=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0.
        if not cap.isOpened() or fps<=0 or any(s+args.duration>total+1e-5 for s in args.starts):
            p.error("Video unavailable or scene out of range")
        t=perf_counter()
        roads=GlobalRoads(args.graph,args.index_cache)
        specs=[("Full Hanoi",args.graph)]
        cart=None if args.no_map_preview else GlobalCartography(specs,[("Full Hanoi",roads)],args.boundaries)
        if cart is not None: cart.version="V7.8 coherent roads"
        setup=perf_counter()-t
        args.output.mkdir(parents=True,exist_ok=True)
        scenes=[]; all_rows=[]; comparisons=[]
        keys=["source_all_f1_1px","source_all_f1_2px","source_all_f1_4px","source_all_f1_6px",
              "silhouette_recall_2px","thin_recall_2px","particle_recall_2px",
              "edge_jaccard","stable_pixel_jaccard","weak_components","fragmentation_ratio","selected_edges",
              "screen_components_2x","screen_largest_fraction_2x"]
        for j,start in enumerate(args.starts,1):
            s,rows=run_scene(args,cap,total,start,args.output/f"scene_{j:02d}_{start:g}s",
                             roads,cart,baselines[start])
            scenes.append(s); all_rows.extend(rows)
            comparisons.append(dict(start=start,metrics={k:compare(rows,k) for k in keys}))
    finally: cap.release()
    report=dict(complete=True,profile="coherence_v78",mode="saved_edge_incremental_refinement",
                seed_mode=args.seed_mode,source_sha256=hashes[0],graph_sha256=hashes[1],
                fps=args.fps,duration=args.duration,frames=len(all_rows),setup_seconds=setup,scenes=scenes,
                incremental_seconds=sum(s["incremental_seconds"] for s in scenes),
                settings=dict(max_new=args.max_new,max_bridges=args.max_bridges,bridge_hops=args.bridge_hops,
                              bridge_expansions=args.bridge_expansions,background_gain=args.background_gain,stroke=args.stroke),
                notes=["V7.7 seed raster and source identity verified against saved CSV.",
                       "Same camera as selected V7.7 mode; no global camera search.",
                       "Timing excludes V7.7 generation; not an end-to-end speed comparison.",
                       "Stable pixel Jaccard restricted to shared 1.5px source-guide corridor; no optical flow.",
                       "Weak connectivity does not certify a continuous directed route.",
                       "Display stroke/background do not enter raw-raster F1.",
                       "2x screen continuity is measured on unthickened real-edge geometry."])
    comparison_data=dict(seed_mode=args.seed_mode,frames=len(all_rows),
                         metrics={k:compare(all_rows,k) for k in keys},scenes=comparisons,
                         guard_regressed=sum(r["guard_regressed"] for r in all_rows))
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    (args.output/"comparison_v78.json").write_text(json.dumps(comparison_data,indent=2,allow_nan=False),encoding="utf-8")
    with (args.output/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(scenes[0])); w.writeheader(); w.writerows(scenes)
    print("[DONE] V7.8 saved-edge refinement",flush=True)

if __name__=="__main__":
    main()
