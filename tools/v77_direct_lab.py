"""V7.7 feasibility lab: direct edge subsets versus full V7.5/V7.6 routes.

Baseline inputs are local benchmark directories. Compare exact source frames
and SHA256 identities. Same-camera direct reconstruction isolates the removal
of the continuous-walk constraint. The optimized camera experiment is separate.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from v63_global import GlobalRoads,GlobalCartography,global_screen
from v62_cartography import Cartography
from v70_features import WIDTH,HEIGHT,source_mask,extract
from v70_feature_lab import read_scene
from v76_feature_lab import open_writer,publish_video,sha256_file
from v77_direct import ProjectionCache,make_target,solve,pixel_metrics,feasibility,KINDS

METRICS=("source_all_f1_2px","source_all_f1_4px","source_all_f1_6px",
         "silhouette_f1_2px","silhouette_f1_4px","thin_f1_4px","particle_f1_4px")

def read_baseline(root,profile,hashes,args):
    report=json.loads((root/"report.json").read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("profile")!=profile:
        raise ValueError(f"Expected complete {profile} report: {root}")
    for k,v in dict(source_sha256=hashes[0],graph_sha256=hashes[1],
                    duration=args.duration,fps=args.fps).items():
        if report.get(k)!=v:
            raise ValueError(f"Baseline {root}: mismatch {k}")
    scenes={}
    for s in report["scenes"]:
        folder=root/s["directory"]
        with (folder/"frames.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        cams={}
        for block in json.loads((folder/"plan.json").read_text(encoding="utf-8")):
            c=tuple(map(float,block["camera"]))
            if len(c)!=4 or not all(map(math.isfinite,c)) or c[2]<=0:
                raise ValueError("Invalid baseline camera")
            for i in range(block["start_frame"],block["end_frame"]):
                if i in cams:
                    raise ValueError("Overlapping baseline camera blocks")
                cams[i]=c
        if (len(rows)!=s["frames"] or sorted(cams)!=list(range(len(rows)))
                or [int(r["frame"]) for r in rows]!=list(range(len(rows)))):
            raise ValueError("Incomplete baseline rows or camera plan")
        key=float(s["start"])
        if key in scenes:
            raise ValueError("Duplicate baseline scene")
        scenes[key]=(s,rows,cams,folder)
    if not set(args.starts)<=set(scenes):
        raise ValueError(f"Baseline missing requested scenes: {root}")
    return scenes

def probe_ids(a,b,n):
    return sorted(set(map(int,np.rint(np.linspace(a,b-1,min(n,b-a))))))

def choose_camera(roads,cache,targets,features,base_cameras,a,b,args,previous):
    """Citywide distance shortlist, followed by actual direct-edge solves."""
    ids=probe_ids(a,b,args.probes)
    # Include all source feature classes; raw boundary points also preserve
    # tiny components omitted by extraction. This is a shortlist, not exhaustive.
    pool=[]
    for i in ids:
        pool.extend((f.normalized(),f.closed) for f in features[i] if len(f.points)>0)
        yy,xx=np.nonzero(targets[i].reference)
        if len(xx):
            for j in np.unique(np.rint(np.linspace(0,len(xx)-1,min(96,len(xx)))).astype(int)):
                p=(np.array([[xx[j],yy[j]]],float)-[239.5,179.5])*[1/WIDTH,-1/WIDTH]
                pool.append((p,False))
    screened=global_screen(roads,pool,args.top,[v*1000 for v in sorted(args.scales_km)],
                           sorted(args.angles)) if pool else []
    candidates=list(dict.fromkeys(list(base_cameras)+([previous] if previous else [])+
                                  [tuple(c) for c in screened]))
    if not candidates:
        candidates=[(*map(float,(roads.lo+roads.hi)/2),float(min(roads.hi-roads.lo)*.7),0.)]
    # Fast upper-bound screen. Preserve every known baseline camera for
    # actual probing, even if its optimistic ceiling is lower.
    proxy=[]
    for c in candidates:
        p=cache.get(c)
        vals=[feasibility(p,targets[i])["potential_f1_ceiling_2px"] for i in ids]
        vals=[v for v in vals if v is not None]
        proxy.append((mean(vals) if vals else 1.,c))
    order=[c for _,c in sorted(proxy,key=lambda x:x[0],reverse=True)]
    shortlisted=list(dict.fromkeys(list(base_cameras)+([previous] if previous else [])+
                                   order[:args.finalists]))
    ranked=[]
    for c in shortlisted:
        p=cache.get(c)
        vals=[solve(p,targets[i],radii=args.radii,bridges=0)["objective"] for i in ids]
        value=.75*mean(vals)+.25*min(vals)
        ranked.append((value,c))
    ranked.sort(key=lambda x:x[0],reverse=True)
    winner=ranked[0][1]
    # Stable camera if it is within the explicitly declared small margin.
    if previous is not None:
        old=next((v for v,c in ranked if c==previous),None)
        if old is not None and old+args.camera_slack>=ranked[0][0]:
            winner=previous
    return winner,dict(start_frame=a,end_frame=b,camera=list(winner),probes=ids,
                       potential_screen=[dict(camera=list(c),ceiling_f1_2=v) for v,c in proxy],
                       actual_probes=[dict(camera=list(c),objective=v) for v,c in ranked])

def render_comparison(mask,fixed,best,sec):
    def art(m):
        out=np.full((HEIGHT,WIDTH,3),(18,20,23),np.uint8)
        out[m!=0]=(249,181,112)
        return out
    panels=np.hstack((cv2.cvtColor(mask*255,cv2.COLOR_GRAY2BGR),art(fixed),art(best)))
    out=cv2.copyMakeBorder(panels,36,36,0,0,cv2.BORDER_CONSTANT,value=(18,20,23))
    for i,label in enumerate((f"Source | {sec:.2f}s","Direct | V7.6 camera","Direct | optimized camera")):
        cv2.putText(out,label,(i*WIDTH+10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv2.LINE_AA)
    cv2.putText(out,"Real road subedges only | disconnected fragments allowed | not a continuous route",
                (10,HEIGHT+60),cv2.FONT_HERSHEY_SIMPLEX,.5,(190,190,190),1,cv2.LINE_AA)
    return out

def scores(row,prefix,result,target):
    for k,v in result["metrics"].items():
        row[prefix+"source_all_"+k]=v
    for kind in KINDS:
        # Assignment by nearest feature geometry, NOT a feature-level match.
        for k,v in pixel_metrics(target.kinds[kind],result["kinds"][kind]).items():
            row[prefix+kind+"_"+k]=v
    for k,v in result["feasibility"].items():
        row[prefix+k]=v
    for k in ("objective","radius","sparse","candidates","weak_components",
              "largest_component_vertices","length_m","bridge_attempts","bridge_kept"):
        row[prefix+k]=result[k]
    row[prefix+"selected_edges"]=len(result["ids"])
    row[prefix+"blank_with_boundary"]=int(target.reference.any() and not result["image"].any())

def nvalue(row,k):
    value=row[k]
    return None if value in ("",None) else float(value)

def delta(rows,before,after,k):
    pairs=[(nvalue(r,before+k),nvalue(r,after+k)) for r in rows]
    pairs=[(1. if a is None else a,1. if b is None else b)
           for a,b in pairs if a is not None or b is not None]
    if not pairs:
        return dict(before=None,after=None,delta=None,improved=0,regressed=0,unchanged=0,frames=0)
    ds=[b-a for a,b in pairs]
    return dict(before=mean(a for a,b in pairs),after=mean(b for a,b in pairs),delta=mean(ds),
                improved=sum(d>1e-9 for d in ds),regressed=sum(d< -1e-9 for d in ds),
                unchanged=sum(abs(d)<=1e-9 for d in ds),frames=len(ds))

def average(rows,k):
    v=[nvalue(r,k) for r in rows]
    v=[x for x in v if x is not None]
    return mean(v) if v else None

def run_scene(args,cap,total,start,directory,roads,cart,baseline76,baseline75):
    directory.mkdir(parents=True)
    s76,rows76,cams76,_=baseline76
    s75,rows75,cams75,_=baseline75
    cache=ProjectionCache(roads,args.cache_cameras)
    n=round(args.duration*args.fps)
    block=max(1,round(args.block_seconds*args.fps))
    previous=previous_fixed=None; old=set(); old_fixed=set()
    rows=[]; plans=[]; edge_arrays=[]; fixed_arrays=[]
    extraction=planning=direct_time=rendering=0.
    writers=[]; temps=[directory/"comparison.partial.mp4"]; finals=[directory/"comparison.mp4"]
    if cart is not None:
        temps.append(directory/"preview.partial.mp4"); finals.append(directory/"preview.mp4")
    stream=iter(read_scene(cap,start,args.duration,args.fps))
    try:
        writers.append(open_writer(temps[0],args.fps,(WIDTH*3,HEIGHT+72)))
        if cart is not None:
            writers.append(open_writer(temps[1],args.fps,(1280,720)))
        for a in range(0,n,block):
            b=min(n,a+block); t=perf_counter()
            source={}; features={}; targets={}
            for i in range(a,b):
                sec,frame=next(stream); mask=source_mask(frame)
                fs,_=extract(mask)
                target=make_target(mask,fs)
                for r in (rows75[i],rows76[i]):
                    if (abs(float(r["timestamp"])-sec)>1e-8 or
                            int(r["reference_pixels"])!=int(target.reference.sum())):
                        raise ValueError(f"Source mismatch at {start} frame {i}")
                source[i]=(sec,mask); features[i]=fs; targets[i]=target
            extraction+=perf_counter()-t; t=perf_counter()
            bases=list(dict.fromkeys([cams76[i] for i in range(a,b)]+[cams75[i] for i in range(a,b)]))
            camera,plan=choose_camera(roads,cache,targets,features,bases,a,b,args,previous)
            plans.append(plan); planning+=perf_counter()-t
            if camera!=previous:
                old=set()
            previous=camera
            print(f"[V77] {start:g}s {a}-{b} selected {camera}",flush=True)
            for i in range(a,b):
                t=perf_counter()
                fixed_camera=cams76[i]
                if fixed_camera!=previous_fixed:
                    old_fixed=set()
                fixed=solve(cache.get(fixed_camera),targets[i],old_fixed,args.radii,args.bridges)
                if camera==fixed_camera and old==old_fixed:
                    best=fixed
                else:
                    best=solve(cache.get(camera),targets[i],old,args.radii,args.bridges)
                p75=cache.get(cams75[i])
                bound75=feasibility(p75,targets[i])
                new=set(map(int,best["ids"])); new_fixed=set(map(int,fixed["ids"]))
                overlap=lambda x,y:len(x&y)/len(x|y) if x|y else None
                row=dict(frame=i,timestamp=source[i][0],reference_pixels=int(targets[i].reference.sum()),
                         edge_jaccard=overlap(new,old) if old else None,
                         fixed_edge_jaccard=overlap(new_fixed,old_fixed) if old_fixed else None,
                         camera=str(camera),fixed_camera=str(fixed_camera))
                scores(row,"",best,targets[i]); scores(row,"fixed_",fixed,targets[i])
                for k in METRICS:
                    row["v75_"+k]=nvalue(rows75[i],k); row["v76_"+k]=nvalue(rows76[i],k)
                for k,v in bound75.items():
                    row["v75_camera_"+k]=v
                # Every selected pixel should exist in the complete road raster.
                for result,c in ((best,camera),(fixed,fixed_camera)):
                    p=cache.get(c)
                    if np.any((result["image"]!=0)&(p.all_roads==0)):
                        raise RuntimeError("Rendered pixel not supported by actual road raster")
                rows.append(row); edge_arrays.append(best["ids"]); fixed_arrays.append(fixed["ids"])
                old,old_fixed=new,new_fixed; previous_fixed=fixed_camera
                direct_time+=perf_counter()-t; t=perf_counter()
                sec,mask=source[i]
                view=render_comparison(mask,fixed["image"],best["image"],sec)
                writers[0].write(view)
                if cart is not None:
                    bg,pix=cart.background(0,camera)
                    # Use existing map styling but skip the expensive union of
                    # thousands of disconnected segments for district inference.
                    art=Cartography.compose(cart,bg,pix,best["paths"],"Full Hanoi",
                                            ["Full Hanoi"],sec,total,{"length_m":best["length_m"]})
                    writers[1].write(art)
                if i in (0,n//2,n-1):
                    if not cv2.imwrite(str(directory/f"frame_{i:04}.png"),view):
                        raise RuntimeError("Cannot write preview frame")
                    if cart is not None:
                        cv2.imwrite(str(directory/f"map_{i:04}.png"),art)
                rendering+=perf_counter()-t
        if len(rows)!=n:
            raise RuntimeError("Incomplete output")
        for w in writers: w.release()
        for temp,final in zip(temps,finals): publish_video(temp,final,n)
    finally:
        for w in writers: w.release()
        for temp in temps: temp.unlink(missing_ok=True)
    with (directory/"frames.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (directory/"plan.json").write_text(json.dumps(plans,indent=2,allow_nan=False),encoding="utf-8")
    def flatten(arrays):
        return np.concatenate(arrays),np.r_[0,np.cumsum([len(a) for a in arrays])]
    edge_ids,offsets=flatten(edge_arrays); fixed_ids,fixed_offsets=flatten(fixed_arrays)
    np.savez_compressed(directory/"selected_edges.npz",edge_ids=edge_ids,offsets=offsets,
                        fixed_edge_ids=fixed_ids,fixed_offsets=fixed_offsets,
                        cameras=np.asarray([p["camera"] for p in plans]),
                        block_starts=np.asarray([p["start_frame"] for p in plans]),
                        fixed_cameras=np.asarray([cams76[i] for i in range(n)]))
    summary=dict(start=start,directory=directory.name,frames=n,extraction_seconds=extraction,
                 planning_seconds=planning,direct_seconds=direct_time,render_seconds=rendering,
                 v75_planning_seconds=s75["planning_seconds"],v76_planning_seconds=s76["planning_seconds"],
                 projection_builds=cache.builds,
                 camera_changes=sum(x["camera"]!=y["camera"] for x,y in zip(plans,plans[1:])))
    for k in rows[0]:
        if k.endswith(("1px","2px","4px","6px")) or k in ("objective","fixed_objective","edge_jaccard",
                "fixed_edge_jaccard","selected_edges","fixed_selected_edges","weak_components","fixed_weak_components"):
            summary[k]=average(rows,k)
        elif k.endswith(("bridge_attempts","bridge_kept","blank_with_boundary")):
            summary[k]=sum(r[k] for r in rows)
    print(f"[SCENE] {start:g}s fixed F1@2={summary['fixed_source_all_f1_2px']} | "
          f"optimized F1@2={summary['source_all_f1_2px']} | "
          f"fixed ceiling={summary['fixed_potential_f1_ceiling_2px']}",flush=True)
    return summary,rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("graph","video","baseline-v75","baseline-v76"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--starts",nargs="+",type=float,default=[60,120])
    p.add_argument("--duration",type=float,default=2.)
    p.add_argument("--fps",type=int,default=24)
    p.add_argument("--block-seconds",type=float,default=2.)
    p.add_argument("--scales-km",nargs="+",type=float,default=[3.,4.5,6.5,8.5,12.,18.,24.])
    p.add_argument("--angles",nargs="+",type=float,default=[-30.,-15.,0.,15.,30.])
    p.add_argument("--top",type=int,default=8)
    p.add_argument("--probes",type=int,default=3)
    p.add_argument("--finalists",type=int,default=3)
    p.add_argument("--radii",nargs="+",type=float,default=[.75,1.25,1.75,2.25])
    p.add_argument("--bridges",type=int,default=8)
    p.add_argument("--camera-slack",type=float,default=.005)
    p.add_argument("--cache-cameras",type=int,default=4)
    p.add_argument("--index-cache",type=Path,default=Path("cache/v63_index"))
    p.add_argument("--output",type=Path,default=Path("output/v77_direct"))
    p.add_argument("--no-map-preview",action="store_true")
    boundary=Path(__file__).resolve().parents[1]/"data/boundaries/hanoi_legacy_districts_2020.geojson"
    p.add_argument("--boundaries",type=Path,default=boundary if boundary.is_file() else None)
    args=p.parse_args()
    if (not all(math.isfinite(v) and v>0 for v in (args.duration,args.block_seconds))
            or args.fps<=0 or round(args.duration*args.fps)<1
            or len(set(args.starts))!=len(args.starts) or any(s<0 or not math.isfinite(s) for s in args.starts)
            or not 1<=args.top<=24 or not 1<=args.finalists<=args.top or not 1<=args.probes<=9
            or not 0<=args.bridges<=32 or not 2<=args.cache_cameras<=8
            or not 0<=args.camera_slack<=.02
            or any(not math.isfinite(x) or not .25<=x<=5 for x in args.radii)
            or any(not math.isfinite(x) or x<=0 for x in args.scales_km)
            or any(not math.isfinite(x) for x in args.angles)):
        p.error("Invalid search parameters")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose an empty output directory")
    hashes=(sha256_file(args.video),sha256_file(args.graph))
    base75=read_baseline(args.baseline_v75,"geometry_v75",hashes,args)
    base76=read_baseline(args.baseline_v76,"topology_v76",hashes,args)
    cap=cv2.VideoCapture(str(args.video))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS)); total=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0.
        if not cap.isOpened() or fps<=0 or any(s+args.duration>total+1e-5 for s in args.starts):
            p.error("Video unavailable or scene out of range")
        t=perf_counter()
        roads=GlobalRoads(args.graph,args.index_cache)
        specs=[("Full Hanoi",args.graph)]
        cart=None if args.no_map_preview else GlobalCartography(specs,[("Full Hanoi",roads)],args.boundaries)
        if cart is not None: cart.version="V7.7 direct edges"
        setup=perf_counter()-t
        args.output.mkdir(parents=True,exist_ok=True); scenes=[]; all_rows=[]
        for j,start in enumerate(args.starts,1):
            s,rows=run_scene(args,cap,total,start,args.output/f"scene_{j:02d}_{start:g}s",
                             roads,cart,base76[start],base75[start])
            scenes.append(s); all_rows.extend(rows)
    finally:
        cap.release()
    report=dict(complete=True,profile="direct_edge_v77",mode="disconnected_real_road_subedges",
                source_sha256=hashes[0],graph_sha256=hashes[1],fps=args.fps,duration=args.duration,
                setup_seconds=setup,scenes=scenes,frames=len(all_rows),
                planning_seconds=sum(s["planning_seconds"] for s in scenes),
                direct_seconds=sum(s["direct_seconds"] for s in scenes),
                settings=dict(radii=args.radii,bridges=args.bridges,probes=args.probes,top=args.top,
                              finalists=args.finalists,block_seconds=args.block_seconds,
                              scales_km=args.scales_km,angles=args.angles,camera_slack=args.camera_slack),
                notes=["Feasibility ceiling is conditional on camera, not attainable F1.",
                       "Direct edge set need not be connected or a directed walk.",
                       "Kind metrics use nearest-feature edge assignment, unlike routed feature matches.",
                       "Fixed V7.6 camera and optimized direct runs are timed together.",
                       "No synthetic connectors; bridge trials use single real subedges."])
    comparisons={name:{k:delta(all_rows,a,b,k) for k in METRICS}
                 for name,a,b in (("v75_to_direct","v75_",""),("v76_to_fixed_direct","v76_","fixed_"),
                                   ("v76_to_direct","v76_",""),("fixed_to_direct","fixed_",""))}
    for name,a,b in (("v75_to_direct","v75_",""),("v76_to_fixed_direct","v76_","fixed_"),
                     ("v76_to_direct","v76_",""),("fixed_to_direct","fixed_","")):
        comparisons[name+"_by_scene"]=[dict(start=s["start"],metrics={k:delta(
            [r for r in all_rows if s["start"]<=r["timestamp"]<s["start"]+args.duration],a,b,k) for k in METRICS})
            for s in scenes]
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    (args.output/"comparison_v77.json").write_text(json.dumps(comparisons,indent=2,allow_nan=False),encoding="utf-8")
    with (args.output/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(scenes[0])); w.writeheader(); w.writerows(scenes)
    print("[DONE] V7.7 direct edge feasibility experiment",flush=True)

if __name__=="__main__":
    main()
