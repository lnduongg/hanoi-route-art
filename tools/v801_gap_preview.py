"""Re-render saved V8 frames with real-road gap bridging, without camera search."""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from v63_global import GlobalRoads
from v70_features import source_mask,extract
from v70_feature_lab import read_scene
from v76_feature_lab import open_writer,publish_video,sha256_file
from v77_direct import make_target
from v80_cache import Cache
from v80_final import add_gap_args,valid_gap_args,mean,gap_refine
from v80_map import FinalMap,W,H
from v791_navigation import read_pois,read_graph_pois
from v791_full import write_json

def load_scene(root,scene):
    folder=root/scene["directory"];n=int(scene["frames"])
    with (folder/"frames.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    with np.load(folder/"selected_edges.npz",allow_pickle=False) as d:
        ids=d["edge_ids"];offsets=d["offsets"];cameras=d["frame_cameras"]
    if (len(rows)!=n or [int(r["frame"]) for r in rows]!=list(range(n))
        or ids.ndim!=1 or ids.dtype.kind not in "iu" or offsets.dtype.kind not in "iu"
        or offsets.shape!=(n+1,) or offsets[0]!=0 or offsets[-1]!=len(ids)
        or np.any(np.diff(offsets)<0) or cameras.shape!=(n,4)
        or not np.isfinite(cameras).all() or np.any(cameras[:,2]<=0)):
        raise ValueError("Malformed V8 edge archive")
    plan=json.loads((folder/"plan.json").read_text(encoding="utf-8"))
    expected=[]
    for block in plan:
        a,b=int(block["start_frame"]),int(block["end_frame"])
        if a!=len(expected) or not a<b<=n:raise ValueError("Invalid V8 camera blocks")
        expected.extend([block["camera"]]*(b-a))
    if len(expected)!=n or not np.array_equal(cameras,np.asarray(expected)):
        raise ValueError("V8 archived cameras do not match plan")
    return rows,ids,offsets,cameras,plan

def assert_baseline(row,result):
    for k,v in result["baseline_metrics"].items():
        before=row["source_all_"+k]
        before=None if before=="" else float(before)
        if (before is None)!=(v is None) or (before is not None and abs(before-v)>1e-8):
            raise ValueError(f"V8 edge archive differs from baseline at frame {row['frame']}: {k}")
    if result["baseline_components"]!=int(row["weak_components"]):
        raise ValueError("V8 graph component count differs")

def label_frame(frame,label):
    out=frame.copy()
    cv2.rectangle(out,(W-260,12),(W-12,45),(24,21,19),-1)
    cv2.putText(out,label,(W-247,34),cv2.FONT_HERSHEY_SIMPLEX,.52,(220,232,238),1,cv2.LINE_AA)
    return out

def run(args,cap,total,scene,roads,cache,renderer,root):
    start=float(scene["start"]);n=int(scene["frames"])
    old,all_ids,offsets,cameras,plan=load_scene(args.baseline_v80,scene)
    if np.any(all_ids<0) or np.any(all_ids>=len(roads.edges)):
        raise ValueError("Invalid original road IDs")
    folder=root/scene["directory"];folder.mkdir()
    rows=[];arrays=[];previous=set();last_camera=None;processing=rendering=0.
    temp=[folder/"preview.partial.mp4",folder/"comparison.partial.mp4"]
    final=[folder/"preview.mp4",folder/"comparison.mp4"];writers=[]
    try:
        writers.append(open_writer(temp[0],args.fps,(W,H)))
        writers.append(open_writer(temp[1],args.fps,(2*W,H)))
        for i,(sec,frame) in enumerate(read_scene(cap,start,n/args.fps,args.fps)):
            if i>=n:raise ValueError("Too many source frames")
            t=perf_counter();camera=tuple(map(float,cameras[i]))
            if camera!=last_camera:previous=set()
            mask=source_mask(frame);fs,_=extract(mask);target=make_target(mask,fs)
            r0=old[i]
            if abs(float(r0["timestamp"])-sec)>1e-8 or int(r0["reference_pixels"])!=int(target.reference.sum()):
                raise ValueError("Source frame differs from V8 baseline")
            seed=set(map(int,all_ids[offsets[i]:offsets[i+1]]))
            if len(seed)!=int(r0["selected_edges"]) or len(seed)!=int(offsets[i+1]-offsets[i]):
                raise ValueError("V8 selected edge count differs")
            p=cache.get(camera)
            result=gap_refine(args,p,target,{"ids":seed},previous)
            assert_baseline(r0,result)
            row=dict(frame=i,timestamp=sec,scale_km=camera[2]/1000.,selected_edges=len(result["ids"]),
                     baseline_selected_edges=len(seed))
            for k,v in result["baseline_metrics"].items():row["v80_"+k]=v
            for k,v in result["metrics"].items():row["source_all_"+k]=v
            for k in ("weak_components","baseline_components","display_components","baseline_display_components",
                      "thin_components","baseline_thin_components","gap_edges","gap_joins","visible_joins",
                      "gap_proposals","gap_attempts","gap_expansions","gap_guard_rejected","gap_fallback"):
                row[k]=result[k]
            previous=seed;last_camera=camera;arrays.append(result["ids"])
            processing+=perf_counter()-t;t=perf_counter()
            before=renderer.render(camera,{"paths":roads.xy[roads.edges[sorted(seed)]]},sec,total)[0]
            after,names,pois=renderer.render(camera,result,sec,total)
            writers[0].write(after)
            view=np.hstack((label_frame(before,"V8.0 | BEFORE"),label_frame(after,"V8.0.1 | REAL GAP BRIDGES")))
            writers[1].write(view)
            if i in (0,n//2,n-1):
                if not cv2.imwrite(str(folder/f"compare_{i:04}.png"),view):raise RuntimeError("PNG write failed")
            rows.append(row);rendering+=perf_counter()-t
            if (i+1)%12==0 or i+1==n:
                print(f"[GAP] {start:g}s {i+1}/{n} | added={row['gap_edges']} | screen {row['baseline_display_components']} -> {row['display_components']}",flush=True)
        if len(rows)!=n:raise RuntimeError("Incomplete scene")
        for w in writers:w.release()
        for a,b in zip(temp,final):publish_video(a,b,n)
    finally:
        for w in writers:w.release()
        for a in temp:a.unlink(missing_ok=True)
    with (folder/"frames.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(folder/"plan.json",plan)
    np.savez_compressed(folder/"selected_edges.npz",edge_ids=np.concatenate(arrays),
                       offsets=np.r_[0,np.cumsum([len(x) for x in arrays])],frame_cameras=cameras)
    summary=dict(start=start,directory=folder.name,frames=n,processing_seconds=processing,
                 render_seconds=rendering,incremental_seconds=processing+rendering,
                 stroke=args.stroke,frames_display_improved=sum(r["display_components"]<r["baseline_display_components"] for r in rows),
                 frames_graph_improved=sum(r["weak_components"]<r["baseline_components"] for r in rows))
    for k in rows[0]:
        if k not in ("frame","timestamp","gap_fallback","gap_guard_rejected"):
            summary[k]=mean([r[k] for r in rows])
        elif k in ("gap_fallback","gap_guard_rejected"):summary[k]=sum(r[k] for r in rows)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph",required=True,type=Path);p.add_argument("--video",required=True,type=Path)
    p.add_argument("--baseline-v80",type=Path,default=Path("output/v80_preview"))
    p.add_argument("--output",type=Path,default=Path("output/v801_gap"))
    p.add_argument("--stroke",type=int,default=3);p.add_argument("--poi-csv",type=Path)
    p.add_argument("--index-cache",type=Path,default=Path("cache/v63_index"))
    add_gap_args(p);args=p.parse_args()
    if not valid_gap_args(args) or not 1<=args.stroke<=6:p.error("Invalid gap settings")
    if args.output.exists() and any(args.output.iterdir()):p.error("Choose an empty output folder")
    report=json.loads((args.baseline_v80/"report.json").read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("profile")!="final_direct_v80" or "scenes" not in report:
        raise ValueError("Expected completed V8 preview")
    if report.get("gap_bridge"):raise ValueError("Use original V8 baseline without gap bridging")
    hashes=(sha256_file(args.video),sha256_file(args.graph))
    if hashes!=(report["source_sha256"],report["graph_sha256"]):raise ValueError("Input hashes differ from V8")
    if report.get("poi_sha256")!=(sha256_file(args.poi_csv) if args.poi_csv else None):
        raise ValueError("Provide the same POI CSV used in V8")
    args.fps=int(report["fps"]);args.gap_bridge=True
    cap=cv2.VideoCapture(str(args.video))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS));total=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0.
        if not cap.isOpened() or fps<=0:raise ValueError("Invalid video")
        t=perf_counter();roads=GlobalRoads(args.graph,args.index_cache)
        pois=read_pois(args.poi_csv)
        if report.get("graph_pois"):pois.extend(read_graph_pois(args.graph))
        cache=Cache(roads,2);renderer=FinalMap(roads,pois,args.stroke);setup=perf_counter()-t
        args.output.mkdir(parents=True,exist_ok=True)
        scenes=[run(args,cap,total,s,roads,cache,renderer,args.output) for s in report["scenes"]]
    finally:cap.release()
    out=dict(complete=True,profile="gap_bridge_v801",mode="incremental_real_road_gap_repair",
             source_sha256=hashes[0],graph_sha256=hashes[1],fps=args.fps,frames=sum(s["frames"] for s in scenes),
             settings=dict(stroke=args.stroke,gap_pixels=args.gap_pixels,gap_corridor=args.gap_corridor,
                           gap_max_edges=args.gap_max_edges,gap_max_joins=args.gap_max_joins,
                           gap_loss2=args.gap_loss2,gap_loss4=args.gap_loss4),
             setup_seconds=setup,incremental_seconds=sum(s["incremental_seconds"] for s in scenes),
             scenes=scenes,notes=["Same cameras and original edge sets as saved V8 preview.",
                                  "Screen components use actual map projection, binary LINE_8 stroke.",
                                  "Road connectivity is weak, not a single directed route.",
                                  "Timing excludes original V8 reconstruction."])
    write_json(args.output/"report.json",out)
    with (args.output/"summary.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(scenes[0]));writer.writeheader();writer.writerows(scenes)
    print("[DONE] V8.0.1 gap preview",flush=True)
if __name__=="__main__":main()
