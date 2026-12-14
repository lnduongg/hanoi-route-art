"""V7.6 topology-aware progressive planning and local contour repair."""
import argparse
import csv
import hashlib
import json
import math
from itertools import islice
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import v67_quality
from v62_video import passes
from v63_global import GlobalCartography, global_screen
from v6_shape_lab import contours
from v70_features import WIDTH, HEIGHT, source_mask, extract, target_raster, reference_boundary, agreement
from v70_feature_lab import read_scene, average
from v71_features_routing import raster, world
from v76_geometry import evaluate_block
from v76_planner import ProgressiveSelector
from v74_edge_match import geometry_index, camera_probe


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--starts", nargs="+", type=float, default=[5,25,60,120,180])
    ap.add_argument("--duration", type=float, default=2.)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--block-seconds", type=float, default=2.)
    ap.add_argument("--min-block-seconds", type=float, default=.5)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--refine", type=int, default=4)
    ap.add_argument("--min-coverage", type=float, default=.85)
    ap.add_argument("--min-precision", type=float, default=.75)
    ap.add_argument("--min-fine", type=float, default=.40)
    ap.add_argument("--boundaries", type=Path)
    ap.add_argument("--context-graph", type=Path, default=None)
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("output/v76_topology"))
    ap.add_argument("--legacy", action="store_true", help="Independent V6.7 legacy extraction baseline on the shared reference")
    ap.add_argument("--no-map-preview", action="store_true", help="Only source-aligned diagnostic MP4")
    ap.add_argument("--max-thin", type=int, default=48)
    ap.add_argument("--max-particles", type=int, default=256)
    ap.add_argument("--stroke-budget", type=int, default=600)
    ap.add_argument("--camera-trials", type=int, default=0, help="Legacy extra camera trials (must be 0)")
    ap.add_argument("--geometry-contours", type=int, default=1, help="Maximum primary contour trials per frame")
    ap.add_argument("--geometry-budget", type=int, default=8000, help="Total node expansions per primary trial")
    ap.add_argument("--geometry-thin", type=int, default=8, help="Maximum missing thin features tried per frame")
    ap.add_argument("--thin-budget", type=int, default=1600, help="Node expansions per thin feature")
    ap.add_argument("--feature-top", type=int, default=6)
    ap.add_argument("--recovery-budget", type=int, default=48, help="Max extra detail attempts per frame")
    ap.add_argument("--guard-slack", type=float, default=.005)
    ap.add_argument("--edge-contours", type=int, default=1)
    ap.add_argument("--edge-budget", type=int, default=2400)
    ap.add_argument("--edge-thin", type=int, default=4)
    ap.add_argument("--edge-thin-budget", type=int, default=1000)
    ap.add_argument("--no-edge-camera-probe", action="store_true")
    ap.add_argument("--distance-only", action="store_true", help="Ablate geometry shortlist, keep topology screening")
    ap.add_argument("--camera-probe-limit",type=int,default=5)
    ap.add_argument("--camera-finalists",type=int,default=2)
    ap.add_argument("--camera-probe-frames",type=int,default=3)
    ap.add_argument("--topology-windows",type=int,default=4)
    ap.add_argument("--topology-budget",type=int,default=40)
    ap.add_argument("--local-repairs",type=int,default=3)
    ap.add_argument("--local-repair-budget",type=int,default=1200)
    ap.add_argument("--no-v76-reuse",action="store_true")
    factories = v67_quality.configure(ap)
    return ap, factories


def detail_camera(roads, frames, previous, args):
    """Screen actual detail target points when an entire block has no silhouette."""
    ids = sorted(frames)
    ids = [ids[j] for j in sorted(set(np.rint(np.linspace(0,len(ids)-1,min(len(ids),args.samples))).astype(int)))]
    points = []
    for i in ids:
        for f in frames[i]:
            p = f.normalized()
            if len(p):
                points.extend(p[np.linspace(0,len(p)-1,min(len(p),8)).astype(int)])
    if not points:
        return previous
    p = np.asarray(points)
    if len(p)>384:
        p = p[np.linspace(0,len(p)-1,384).astype(int)]
    pool = [(point.reshape(1,2),False) for point in p]
    candidates = global_screen(roads,pool,args.top,
                               sorted(set(s*1000 for s in args.scales_km)),
                               sorted(set(args.angles)))
    if previous is not None:
        candidates.append(previous[1])
    if not candidates:
        return previous
    def loss(c):
        d = roads.distances(world(p,c))/max(c[2]*.012,12.)
        return float(np.minimum(d,5).mean()+.65*np.mean(d>1)+.20*np.mean(d>.5))
    chosen = min(candidates,key=loss)
    if previous is not None and loss(previous[1]) <= loss(chosen)+.04:
        return previous
    return (0,tuple(chosen))


def metrics(row, prefix, ref, actual):
    for tolerance in (2,4,6):
        score = agreement(ref,actual,tolerance)
        for k in ("coverage","precision","f1"):
            row[f"{prefix}_{k}_{tolerance}px"] = score[k]


def comparison(mask, main, combined, sec, version):
    def art(a):
        out=np.full((HEIGHT,WIDTH,3),(20,22,25),np.uint8)
        out[a!=0]=(249,181,112)
        return out
    panels = np.hstack([cv2.cvtColor(mask*255,cv2.COLOR_GRAY2BGR),art(main),art(combined)])
    out=cv2.copyMakeBorder(panels,36,36,0,0,cv2.BORDER_CONSTANT,value=(20,22,25))
    for i,label in enumerate((f"Source | {sec:.2f}s","V7.5 refinement | same camera",version+" | all road paths")):
        cv2.putText(out,label,(i*WIDTH+12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv2.LINE_AA)
    cv2.putText(out,"Source-aligned actual road geometry | no artificial connectors",(12,HEIGHT+60),
                cv2.FONT_HERSHEY_SIMPLEX,.5,(180,180,180),1,cv2.LINE_AA)
    return out


def open_writer(path,fps,size):
    w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,size)
    if not w.isOpened():
        w.release()
        raise RuntimeError("Cannot open video writer: "+str(path))
    return w


def publish_video(temp,final,count):
    cap=cv2.VideoCapture(str(temp))
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=count:
            raise RuntimeError("Incomplete MP4: "+str(temp))
    finally:
        cap.release()
    temp.replace(final)


def run_scene(args, cap, total, start, directory, regions, factory, cart):
    directory.mkdir(parents=True)
    roads=regions[0][1]
    n=round(args.duration*args.fps)
    block=max(1,round(args.block_seconds*args.fps))
    minimum=max(1,round(args.min_block_seconds*args.fps))
    gate=lambda m:passes(m,args.min_coverage,args.min_precision,args.min_fine)
    previous=None
    rows,plans,used=[],[],[]
    selections=[]
    candidate_frame_solves=0
    prev_keys=None
    last_detail_camera=display_previous=None
    prior_records=[]
    v73_state={}
    planning=detail_time=rendering=extraction=camera_time=0.
    camera_attempts=camera_accepted=0
    version="V7.6"
    stream=iter(read_scene(cap,start,args.duration,args.fps))
    temps=[directory/"comparison.partial.mp4"]
    finals=[directory/"comparison.mp4"]
    writers=[]
    if not args.no_map_preview:
        temps.append(directory/"preview.partial.mp4")
        finals.append(directory/"preview.mp4")
    try:
        writers.append(open_writer(temps[0],args.fps,(WIDTH*3,HEIGHT+72)))
        if not args.no_map_preview:
            writers.append(open_writer(temps[1],args.fps,(1280,720)))
        for a in range(0,n,block):
            t=perf_counter()
            source={}
            features={}
            primary={}
            counts={}
            batch=list(islice(stream,min(block,n-a)))
            if len(batch)!=min(block,n-a):
                raise RuntimeError("Missing source frames")
            for i,(sec,frame) in enumerate(batch,a):
                mask=source_mask(frame)
                fs,cs=extract(mask)
                source[i]=(sec,mask)
                features[i]=fs
                counts[i]=cs
                primary[i]=contours(frame) if args.legacy else [(f.normalized(),f.closed) for f in fs if f.kind=="silhouette"]
            extraction+=perf_counter()-t
            b=a+len(batch)
            t=perf_counter()
            planner=factory(regions,primary,gate,args.top,args.samples,args.refine,minimum,not args.no_repair)
            planner.v73_traces={}
            if a==0:
                planner.state.clear()
                planner.quality_state.clear()
            hint=previous
            if not args.legacy and not any(primary.values()):
                hint=detail_camera(roads,features,previous,args)
            selector=ProgressiveSelector(planner,features,args)
            planner.block_selector=selector.select
            blocks=planner.plan(a,b,hint)
            camera_candidates=selector.candidates
            selections.extend(selector.diagnostics)
            candidate_frame_solves+=len(selector.scores)
            planning+=perf_counter()-t
            # Keep the V7.1 camera planner state independent of displayed trials.
            previous=blocks[-1][2]
            t=perf_counter()
            frame_results={}
            for lo,hi,selected,ok,candidates in blocks:
                if last_detail_camera!=selected:
                    prior_records=[]
                portion,prior_records=evaluate_block(planner,selected,lo,hi,features,source,args,prior_records,v73_state)
                frame_results.update(portion)
                last_detail_camera=selected
            detail_time+=perf_counter()-t
            for lo,hi,selected,ok,candidates in blocks:
                if display_previous!=selected:
                    prev_keys=None
                display_previous=selected
                r,c=selected
                name,roads=regions[r]
                ok=all(gate(frame_results[i]["main"][0]) for i in range(lo,hi))
                probe=[]
                if not args.no_edge_camera_probe:
                    ct=perf_counter()
                    probe=camera_probe(roads,features,lo,hi,c,camera_candidates)
                    camera_time+=perf_counter()-ct
                    camera_attempts+=len(probe)
                plans.append(dict(start_frame=lo,end_frame=hi,region=name,camera=c,
                                  primary_quality_passed=bool(ok),candidates=candidates,
                                  edge_camera_probe=probe))
                print(f"[BLOCK] {start:g}s {lo}-{hi} {version} camera={c}",flush=True)
                for i in range(lo,hi):
                    result=frame_results[i]
                    base,main_paths,main_keys=result["main"]
                    fs=features[i]
                    extra,by_kind,extra_keys,details,_,_=result["details"]
                    t=perf_counter()
                    sec,mask=source[i]
                    all_paths=list(main_paths)+extra
                    keys=main_keys|extra_keys
                    reference=reference_boundary(mask)
                    main=raster(main_paths,c)
                    combined=raster(all_paths,c)
                    main_ref=target_raster([f for f in fs if f.kind=="silhouette"])
                    row=dict(frame=i,timestamp=sec,region=name,
                             silhouette_targets=sum(f.kind=="silhouette" for f in fs),
                             reference_pixels=int(reference.sum()),
                             primary_coverage=base["coverage"],primary_precision=base["precision"],
                             primary_fine_f1=base["fine_f1"],primary_contours=base["contours"],
                             primary_routed=base["routed"],primary_partial=base["partial_contours"],
                             primary_closed_required=base["closed_required"],primary_closed_routed=base["closed_routed"],
                             primary_quality_passed=bool(gate(base)),primary_length_m=base["length_m"],
                             length_m=base["length_m"]+details["detail_length_m"],
                             blank_with_boundary=int(reference.any() and not combined.any()),
                             edge_jaccard=None if prev_keys is None or not (keys|prev_keys) else len(keys&prev_keys)/len(keys|prev_keys),
                             **counts[i],**details,**result["diagnostics"])
                    for k,v in result["baseline"].items():
                        row["v71_"+k]=v
                    prev_keys=keys
                    metrics(row,"source_main",reference,main)
                    metrics(row,"source_all",reference,combined)
                    metrics(row,"silhouette",main_ref,main)
                    for kind in ("thin","particle"):
                        target=target_raster([f for f in fs if f.kind==kind])
                        metrics(row,kind,target,raster(by_kind[kind],c))
                    rows.append(row)
                    view=comparison(mask,result["control_image"],combined,sec,version)
                    writers[0].write(view)
                    if len(writers)>1:
                        if not used:
                            used.append(name)
                        bg,pix=cart.background(r,c)
                        art=cart.compose(bg,pix,all_paths,name,used,sec,total,dict(base,length_m=row["length_m"]))
                        writers[1].write(art)
                    if i in (0,n//2,n-1):
                        if not cv2.imwrite(str(directory/f"frame_{i:04d}.png"),view):
                            raise RuntimeError("Cannot write comparison frame")
                        if len(writers)>1 and not cv2.imwrite(str(directory/f"map_{i:04d}.png"),art):
                            raise RuntimeError("Cannot write map frame")
                    rendering+=perf_counter()-t
        if len(rows)!=n or [r["frame"] for r in rows]!=list(range(n)):
            raise RuntimeError("Incomplete or unordered output")
        for w in writers:
            w.release()
        for temp,final in zip(temps,finals):
            publish_video(temp,final,n)
    finally:
        for w in writers:
            w.release()
        for temp in temps:
            temp.unlink(missing_ok=True)
    with (directory/"frames.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (directory/"plan.json").write_text(json.dumps(plans,indent=2),encoding="utf-8")
    (directory/"camera_selection.json").write_text(json.dumps(selections,indent=2),encoding="utf-8")
    summary=dict(start=start,frames=n,directory=directory.name,extraction_seconds=extraction,
                 planning_seconds=planning,detail_seconds=detail_time,render_seconds=rendering,
                 camera_trial_seconds=0.,camera_trials=0,camera_accepted=0,
                 topology_expansions=sum(s["topology_expansions"] for s in selections),
                 camera_screen_calls=len(selections),candidate_frame_solves=candidate_frame_solves,
                 edge_camera_probe_seconds=camera_time,edge_camera_probes=camera_attempts,
                 recovery_attempts=sum(r["recovery_attempts"] for r in rows),
                 recovery_kept=sum(r["recovery_kept"] for r in rows),
                 recovery_rejected=sum(r["recovery_rejected"] for r in rows),
                 tracked_particles_kept=sum(r["tracked_kept"] for r in rows),
                 v71_source_all_f1_4px=average(rows,"v71_all_f1_4"),
                 v71_blank=sum(r["v71_blank"] for r in rows),
                 blank_with_boundary=sum(r["blank_with_boundary"] for r in rows),
                 camera_changes=sum(x["camera"]!=y["camera"] for x,y in zip(plans,plans[1:])),
                 primary_failed_frames=sum(not r["primary_quality_passed"] for r in rows),
                 primary_complete_frames=sum(r["primary_contours"]>0 and r["primary_contours"]==r["primary_routed"] for r in rows))
    for k in rows[0]:
        if k.endswith(("2px","4px","6px")) or k in ("edge_jaccard","primary_coverage","primary_precision","primary_fine_f1"):
            summary[k]=average(rows,k)
        elif (k.startswith(("thin_","particle_")) and k.split("_")[-1] in ("targets","attempted","matched","shared","unmatched","conflict","skipped")) or k in ("detail_expansions","detail_length_m","length_m","primary_length_m","primary_closed_required","primary_closed_routed","silhouette_targets","dropped_pixels"):
            summary[k]=sum(r[k] for r in rows)
    for k in rows[0]:
        if k.startswith("v76_control_") and "_f1_" in k:
            summary[k]=average(rows,k)
        elif k.startswith(("v75_","v76_")):
            summary[k]=sum(r[k] for r in rows)
        elif k.startswith(("v72_","v73_")):
            suffix=k[4:]
            summary[k]=average(rows,k) if ("_f1_" in k or suffix in ("primary_coverage","primary_precision","primary_fine_f1")) else sum(r[k] for r in rows)
    (directory/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(f"[SCENE] {start:g}s | F1@4px {summary['source_all_f1_4px']} | "
          f"particles {summary['particle_matched']} new + {summary['particle_shared']} shared / {summary['particle_targets']} | "
          f"V7.3 F1@4px {summary['v73_all_f1_4']} | "
          f"primary kept {summary['v75_primary_kept']} | closed recovered {summary['v75_closed_kept']} | "
          f"thin recovered {summary['v75_thin_kept']} | regressed {summary['v75_guard_regressed']} | "
          f"edge candidates {summary['v75_primary_candidates']} primary + {summary['v75_thin_candidates']} thin | camera proxies {camera_attempts} | "
          f"planning {planning:.2f}s + details {detail_time:.2f}s + camera proxies {camera_time:.2f}s",flush=True)
    return summary


def sha256_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap,factories=parser()
    args=ap.parse_args()
    if (not all(math.isfinite(x) and x>0 for x in (args.duration,args.block_seconds,args.min_block_seconds))
            or args.fps<=0 or round(args.duration*args.fps)<1
            or args.min_block_seconds>args.block_seconds
            or any(not math.isfinite(s) or s<0 for s in args.starts)
            or len(set(args.starts))!=len(args.starts)
            or min(args.top,args.samples,args.refine)<1
            or not all(0<=x<=1 for x in (args.min_coverage,args.min_precision,args.min_fine))
            or not 0<=args.max_thin<=256 or not 0<=args.max_particles<=1024
            or not 2<=args.stroke_budget<=5000
            or args.camera_trials!=0 or not 1<=args.feature_top<=16
            or not 0<=args.geometry_contours<=3 or not 100<=args.geometry_budget<=20000
            or not 0<=args.geometry_thin<=32 or not 100<=args.thin_budget<=8000
            or not 0<=args.recovery_budget<=128 or not 0<=args.guard_slack<=.01
            or not 0<=args.edge_contours<=4 or not 100<=args.edge_budget<=20000
            or not 0<=args.edge_thin<=32 or not 100<=args.edge_thin_budget<=8000
            or not 2<=args.camera_probe_limit<=16
            or not 1<=args.camera_finalists<=args.camera_probe_limit
            or not 1<=args.camera_probe_frames<=9
            or not 1<=args.topology_windows<=12
            or not 4<=args.topology_budget<=256
            or not 0<=args.local_repairs<=8
            or not 0<=args.local_repair_budget<=10000
            or args.legacy):
        ap.error("Invalid time, quality or feature budget")
    if args.output.exists() and any(args.output.iterdir()):
        ap.error("Output is not empty; choose a new directory")
    if not args.graph.is_file() or not args.video.is_file():
        ap.error("GraphML or source video does not exist")
    cap=cv2.VideoCapture(str(args.video))
    source_fps=float(cap.get(cv2.CAP_PROP_FPS))
    total=cap.get(cv2.CAP_PROP_FRAME_COUNT)/source_fps if source_fps>0 else 0
    if not cap.isOpened() or not math.isfinite(total) or total<=0 or any(s+args.duration>total+1e-5 for s in args.starts):
        cap.release()
        ap.error("Unreadable video or requested scene exceeds source")
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        t=perf_counter()
        roads_factory,factory=factories(args)
        specs=[("Full Hanoi",args.graph)]
        regions=[(specs[0][0],roads_factory(args.graph))]
        geometry_index(regions[0][1])
        cart=None if args.no_map_preview else GlobalCartography(specs,regions,args.boundaries)
        if cart is not None:
            cart.version="V7.6"
        setup=perf_counter()-t
        scenes=[]
        for i,start in enumerate(args.starts):
            scenes.append(run_scene(args,cap,total,start,args.output/f"scene_{i+1:02d}_{start:g}s",regions,factory,cart))
    finally:
        cap.release()
    report=dict(complete=True,stage="real_road_feature_routing",
                profile="topology_v76",
                control_profile="geometry_v75_same_camera",
                camera_probe_limit=args.camera_probe_limit,camera_finalists=args.camera_finalists,
                camera_probe_frames=args.camera_probe_frames,topology_windows=args.topology_windows,
                topology_budget=args.topology_budget,local_repairs=args.local_repairs,
                local_repair_budget=args.local_repair_budget,v76_reuse=not args.no_v76_reuse,
                distance_only=args.distance_only,
                edge_contours=args.edge_contours,edge_budget=args.edge_budget,
                edge_thin=args.edge_thin,edge_thin_budget=args.edge_thin_budget,
                edge_camera_probe=not args.no_edge_camera_probe,
                geometry_contours=args.geometry_contours,geometry_budget=args.geometry_budget,
                geometry_thin=args.geometry_thin,thin_budget=args.thin_budget,
                recovery_budget=args.recovery_budget,guard_slack=args.guard_slack,
                camera_trials=args.camera_trials,feature_top=args.feature_top,
                video=str(args.video),graph=str(args.graph),fps=args.fps,duration=args.duration,
                source_sha256=sha256_file(args.video),graph_sha256=sha256_file(args.graph),
                camera_settings=dict(scales=args.scales_km,angles=args.angles,top=args.top,samples=args.samples,refine=args.refine,block_seconds=args.block_seconds,min_block_seconds=args.min_block_seconds),
                max_thin=args.max_thin,max_particles=args.max_particles,stroke_budget=args.stroke_budget,
                setup_seconds=setup,scenes=scenes)
    with (args.output/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(scenes[0]))
        w.writeheader()
        w.writerows(scenes)
    (args.output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("[DONE] V7.6; inspect same-camera V7.5 refinement control and camera_selection.json. Compare full V7.5 separately.",flush=True)


if __name__=="__main__":
    main()
