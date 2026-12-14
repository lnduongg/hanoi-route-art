"""V8 final direct-edge art. Quality-first V7.7 + V7.8, one-pass rendering.

No route reconstruction. Every artwork stroke uses an unchanged road subedge.
Preview and production use the same solver, camera policy and map styling.
"""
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

from v63_global import GlobalRoads,global_screen
from v70_features import WIDTH,HEIGHT,source_mask,extract
from v70_feature_lab import read_scene
from v76_feature_lab import open_writer,publish_video,sha256_file
from v77_direct import Projection,make_target,solve,feasibility
from v78_coherence import refine,stable_corridor_jaccard
from v791_navigation import read_pois,read_graph_pois
from v791_full import write_json,video_ok,abandon,stitch
from v80_cache import Cache
from v80_map import FinalMap,W,H,DRAW_W
from v802_districts import DEFAULT_BOUNDARIES
from v802_camera import due,remember,tour_camera
from v801_gap import bridge,quality_ok

# Exact successful optimized camera plans from the V7.8 Hanoi benchmark.
# These hints are used only for the identical graph and source file hashes.
KNOWN_GRAPH="382481c5612dc960c668ec7a7022dd39d7d7d9430e6d14f53fdfe2a22fe94367"
KNOWN_SOURCE="eef4fa8332ad3efb37d8a85b0fffa877e2873aba011f35a594a7fb7a543799de"
HINTS=((60.,(583816.446913597,2321576.5600972697,13440.000000000002,0.)),
       (120.,(583444.7643416034,2326258.2726871455,20160.000000000004,-30.)))

def mean(vals):
    vals=[float(x) for x in vals if x is not None]
    return sum(vals)/len(vals) if vals else None

def source_indices(a,b,count):
    return sorted(set(map(int,np.rint(np.linspace(a,b-1,min(count,b-a))))))

def known_hints(hashes,sec,scales):
    if tuple(hashes)!=(KNOWN_SOURCE,KNOWN_GRAPH):
        return []
    lo,hi=min(scales)*1000,max(scales)*1000
    return [c for _,c in sorted(HINTS,key=lambda x:abs(x[0]-sec)) if lo<=c[2]<=hi]

def score_result(r):
    m=r["metrics"]
    if m["f1_2px"] is None: return None
    return .20*m["f1_1px"]+.60*m["f1_2px"]+.20*m["f1_4px"]

def choose_camera(roads,cache,targets,features,a,b,previous,args,hashes,sec):
    probes=source_indices(a,b,args.probes)
    scales=sorted(set(args.scales_km)); lo,hi=min(scales)*1000,max(scales)*1000
    hints=known_hints(hashes,sec,scales)
    ranked=[]; tested={}
    def evaluate(c):
        c=tuple(c)
        if c in tested:return tested[c]
        p=cache.get(c)
        results=[solve(p,targets[i],radii=args.radii,bridges=0) for i in probes]
        ms=[r["metrics"] for r in results if r["metrics"]["f1_2px"] is not None]
        values=[score_result(r) for r in results if score_result(r) is not None]
        quality=.75*mean(values)+.25*min(values) if values else 1.
        passes=all(m["f1_2px"]>=args.min_f1 and m["f1_4px"]>=args.min_f4 for m in ms)
        # Mild hysteresis prevents an accepted tour view from snapping back to
        # the original dense center on the very next two-second block.
        hold_passes=passes or (args.explore_seconds>0 and all(
            m["f1_2px"]>=min(args.min_f1,.94) and m["f1_4px"]>=min(args.min_f4,.97) for m in ms))
        row=dict(camera=list(c),quality=quality,f1_2=mean([m["f1_2px"] for m in ms]),
                 f1_4=mean([m["f1_4px"] for m in ms]),passes=passes,hold_passes=hold_passes)
        ranked.append(row); tested[c]=row
        return row
    tour_attempt=None
    def plan(c,reason):
        out=dict(start_frame=a,end_frame=b,camera=list(c),probes=probes,
                 reason=reason,candidates=ranked)
        if tour_attempt is not None:out["tour_attempt"]=tour_attempt
        return tuple(c),out
    if not any(targets[i].guide.any() for i in range(a,b)):
        c=previous or (hints[0] if hints else (*map(float,(roads.lo+roads.hi)/2),scales[-1]*1000,0.))
        return plan(c,"blank")
    # Do not let blank probe frames certify a nonblank block.
    if not any(targets[i].guide.any() for i in probes):
        nonblank=next(i for i in range(a,b) if targets[i].guide.any())
        probes=sorted(set(probes+[nonblank]))
    # Scheduled geographic exploration, independent of the early reuse gate.
    if previous is not None and lo<=previous[2]<=hi and due(sec,args.block_seconds,args.explore_seconds):
        explored=tour_camera(roads,cache,targets,features,a,b,previous,args,probes)
        if explored is not None:
            c,detail=explored
            if detail["reason"]=="tour_quality_pass" or evaluate(previous)["hold_passes"]:
                return c,detail
            # If the old camera is poor, let the unrestricted fallback choose
            # a better camera, but keep the tour diagnostics in the plan.
            tour_attempt=detail
        else:tour_attempt=None
    else:tour_attempt=None
    if previous is not None and lo<=previous[2]<=hi and evaluate(previous)["hold_passes"]:
        return plan(previous,"reuse")
    for c in hints:
        # Initial block can start from a proven hint. After a tour begins,
        # a failed camera must compete against global alternatives instead
        # of immediately returning to the first historical hint.
        if evaluate(c)["passes"] and (previous is None or args.explore_seconds<=0):
            return plan(c,"validated_v78_hint")
    pool=[]
    for i in probes:
        pool.extend((f.normalized(),f.closed) for f in features[i] if len(f.points))
        yy,xx=np.nonzero(targets[i].reference)
        if len(xx):
            for j in np.unique(np.rint(np.linspace(0,len(xx)-1,min(48,len(xx)))).astype(int)):
                pool.append(((np.array([[xx[j],yy[j]]],float)-[239.5,179.5])*[1/WIDTH,-1/WIDTH],False))
    screened=global_screen(roads,pool,args.top,[s*1000 for s in scales],args.angles) if pool else []
    candidates=[tuple(c) for c in screened if lo-1e-6<=c[2]<=hi+1e-6]
    if not candidates and not tested:
        candidates=[(*map(float,(roads.lo+roads.hi)/2),scales[-1]*1000,0.)]
    # Cheap upper bound before expensive direct reconstruction. No fake routes.
    proxy=[]
    for c in dict.fromkeys(candidates):
        if c in tested:continue
        p=Projection(roads,c)
        vals=[feasibility(p,targets[i])["potential_f1_ceiling_2px"] for i in probes]
        v=mean(vals)
        proxy.append((1. if v is None else v,c))
    proxy.sort(reverse=True)
    for _,c in proxy[:args.finalists]:evaluate(c)
    if not ranked:raise RuntimeError("No camera candidates")
    winner=max(ranked,key=lambda r:(r["quality"]+(args.camera_slack if tuple(r["camera"])==previous else 0.),r["quality"]))
    return plan(winner["camera"],"search")

def comparison(mask,base,final,sec,gap=False):
    def art(m):
        out=np.full((HEIGHT,WIDTH,3),(24,21,19),np.uint8);out[m!=0]=(235,209,150);return out
    panels=np.hstack((cv2.cvtColor(mask*255,cv2.COLOR_GRAY2BGR),art(base),art(final)))
    out=cv2.copyMakeBorder(panels,36,36,0,0,cv2.BORDER_CONSTANT,value=(24,21,19))
    for i,label in enumerate((f"Source | {sec:.2f}s","V8 base" if gap else "V7.7 direct edges",
                              "V8.0.1 | real gap bridges" if gap else "V8 | coherent road edges")):
        cv2.putText(out,label,(i*WIDTH+10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(220,230,235),1,cv2.LINE_AA)
    cv2.putText(out,"Real Hanoi road geometry only | separate road fragments allowed",
                (10,HEIGHT+60),cv2.FONT_HERSHEY_SIMPLEX,.52,(160,170,180),1,cv2.LINE_AA)
    return out

def save_state(path,camera,seed,ids,image,guide):
    np.savez_compressed(path,camera=np.asarray(camera),seed=np.asarray(sorted(seed),np.int64),
                        ids=np.asarray(sorted(ids),np.int64),image=image,guide=guide)

def load_state(path,roads):
    with np.load(path,allow_pickle=False) as d:
        c=tuple(map(float,d["camera"]));seed=d["seed"];ids=d["ids"];im=d["image"];guide=d["guide"]
    if (len(c)!=4 or not all(map(math.isfinite,c)) or c[2]<=0
        or im.shape!=(HEIGHT,WIDTH) or guide.shape!=(HEIGHT,WIDTH)
        or any(x.ndim!=1 or x.dtype.kind not in "iu" or np.any(x<0) or np.any(x>=len(roads.edges)) for x in (seed,ids))):
        raise ValueError("Invalid checkpoint state")
    return c,set(map(int,seed)),set(map(int,ids)),im,guide

def gap_refine(args,p,target,base,previous):
    return bridge(p,target,base["ids"],previous=previous,stroke=args.stroke,
                  gap=args.gap_pixels,radius=args.gap_corridor,max_added=args.gap_max_edges,
                  max_joins=args.gap_max_joins,loss2=args.gap_loss2,loss4=args.gap_loss4)

def add_gap_args(p):
    p.add_argument("--gap-bridge",action="store_true")
    p.add_argument("--gap-pixels",type=float,default=7.)
    p.add_argument("--gap-corridor",type=float,default=4.)
    p.add_argument("--gap-max-edges",type=int,default=1024)
    p.add_argument("--gap-max-joins",type=int,default=240)
    p.add_argument("--gap-loss2",type=float,default=.02)
    p.add_argument("--gap-loss4",type=float,default=.01)

def valid_gap_args(args):
    return (math.isfinite(args.gap_pixels) and 1<=args.gap_pixels<=12
            and math.isfinite(args.gap_corridor) and 1<=args.gap_corridor<=6
            and 0<=args.gap_max_edges<=4096 and 0<=args.gap_max_joins<=600
            and 0<=args.gap_loss2<=.04 and 0<=args.gap_loss4<=.02)

def run_scene(args,cap,total,start,n,folder,roads,renderer,cache,hashes,state=None):
    folder.mkdir(parents=True)
    camera,seed_prev,prev,old_image,old_guide=state or (None,set(),set(),None,None)
    if state is None:args._tour_recent=[]
    block=max(1,round(args.block_seconds*args.fps))
    rows=[];plans=[]; arrays=[]; cameras=[]
    extraction=planning=reconstruct=rendering=0.
    temps=[folder/"preview.partial.mp4"];finals=[folder/"preview.mp4"];writers=[]
    if not args.full:temps.append(folder/"comparison.partial.mp4");finals.append(folder/"comparison.mp4")
    stream=iter(read_scene(cap,start,n/args.fps,args.fps))
    try:
        writers.append(open_writer(temps[0],args.fps,(W,H)))
        if not args.full:writers.append(open_writer(temps[1],args.fps,(WIDTH*3,HEIGHT+72)))
        for a in range(0,n,block):
            t=perf_counter();b=min(n,a+block);batch=list(islice(stream,b-a))
            if len(batch)!=b-a:raise RuntimeError("Incomplete source block")
            source={};features={};targets={}
            for i,(sec,frame) in enumerate(batch,a):
                mask=source_mask(frame);fs,_=extract(mask)
                source[i]=(sec,mask);features[i]=fs;targets[i]=make_target(mask,fs)
            extraction+=perf_counter()-t;t=perf_counter()
            chosen,plan=choose_camera(roads,cache,targets,features,a,b,camera,args,hashes,source[a][0])
            if chosen!=camera:
                seed_prev=set();prev=set();old_image=old_guide=None
            camera=chosen;remember(args,camera)
            if renderer.district_context:
                location=renderer.district_context.describe(camera,W,H,DRAW_W)
                plan["center_district"]=location["center_district"]
                plan["visible_districts"]=location["visible_districts"]
            plans.append(plan);p=cache.get(camera)
            planning+=perf_counter()-t
            print(f"[V8 BLOCK] {source[a][0]:.2f}s frames {a}-{b} | {camera[2]/1000:.2f} km | {plan['reason']}",flush=True)
            for i in range(a,b):
                t=perf_counter();target=targets[i];sec,mask=source[i]
                raw=solve(p,target,seed_prev,args.radii,args.bridges)
                seed=set(map(int,raw["ids"]))
                if args.no_refine:
                    result=dict(raw,guard_regressed=0,stable_pixel_jaccard=stable_corridor_jaccard(
                        old_image,raw["image"],old_guide,target.guide_distance))
                else:
                    result=refine(p,target,seed,prev,old_image,old_guide,
                                  args.max_new,args.max_bridges)
                ids=set(map(int,result["ids"]))
                if np.any((result["image"]!=0)&(p.all_roads==0)):
                    raise RuntimeError("Output pixel is not supported by real roads")
                if any(raw["metrics"][k] is not None and
                       (result["metrics"][k] is None or result["metrics"][k]+1e-9<raw["metrics"][k])
                       for k in ("f1_1px","f1_2px","f1_4px")):
                    raise RuntimeError("Refinement guard regressed")
                # Preserve V8's state and guards; bridging is an additive final stage.
                base=result; base_ids=ids
                if args.gap_bridge:
                    gap=gap_refine(args,p,target,base,prev)
                    if not quality_ok(base["metrics"],gap["metrics"],args.gap_loss2,args.gap_loss4):
                        raise RuntimeError("Gap stage exceeded quality budget")
                    result=dict(base); result.update(gap)
                    ids=set(map(int,result["ids"]))
                m=result["metrics"]
                row=dict(frame=i,timestamp=sec,scale_km=camera[2]/1000.,reference_pixels=int(target.reference.sum()),
                         selected_edges=len(ids),weak_components=result["weak_components"],
                         edge_jaccard=len(base_ids&prev)/len(base_ids|prev) if prev and base_ids|prev else None,
                         stable_pixel_jaccard=base["stable_pixel_jaccard"],guard_regressed=base["guard_regressed"],
                         below_quality=int(m["f1_2px"] is not None and (m["f1_2px"]<args.min_f1 or m["f1_4px"]<args.min_f4)),
                         blank_with_boundary=int(target.reference.any() and not result["image"].any()))
                for k,v in m.items():row["source_all_"+k]=v
                for k,v in raw["metrics"].items():row["direct_"+k]=v
                for k,v in raw["feasibility"].items():row[k]=v
                if args.gap_bridge:
                    # These two temporal metrics describe the untouched V8 seed,
                    # not the final gap-enhanced image.
                    row["v80_edge_jaccard"]=row.pop("edge_jaccard")
                    row["v80_stable_pixel_jaccard"]=row.pop("stable_pixel_jaccard")
                    for k,v in base["metrics"].items():row["v80_"+k]=v
                    for k in ("baseline_components","baseline_display_components","display_components",
                              "baseline_thin_components","thin_components","gap_edges","gap_joins",
                              "visible_joins","gap_proposals","gap_attempts","gap_expansions",
                              "gap_guard_rejected","gap_fallback"):
                        row[k]=result[k]
                arrays.append(np.asarray(sorted(ids),np.int64));cameras.append(camera)
                seed_prev,prev=seed,base_ids;old_image=base["image"];old_guide=target.guide_distance
                reconstruct+=perf_counter()-t;t=perf_counter()
                mapped,names,pois=renderer.render(camera,result,sec,total);writers[0].write(mapped)
                row["road_names_shown"]=names;row["pois_shown"]=pois
                row["center_district"]=plan.get("center_district") or ""
                row["visible_districts"]=" | ".join(plan.get("visible_districts",[]))
                if not args.full:
                    view=comparison(mask,base["image"] if args.gap_bridge else raw["image"],result["image"],sec,args.gap_bridge);writers[1].write(view)
                    if i in (0,n//2,n-1):
                        if not cv2.imwrite(str(folder/f"frame_{i:04d}.png"),view):raise RuntimeError("PNG write failed")
                        if not cv2.imwrite(str(folder/f"map_{i:04d}.png"),mapped):raise RuntimeError("PNG write failed")
                rows.append(row);rendering+=perf_counter()-t
                if (i+1)%24==0 or i+1==n:
                    print(f"[V8 FRAME] {sec:.2f}s {i+1}/{n} F1@2={m['f1_2px']}",flush=True)
        if len(rows)!=n:raise RuntimeError("Incomplete output")
        for w in writers:w.release()
        for tmp,final in zip(temps,finals):publish_video(tmp,final,n)
    finally:
        for w in writers:w.release()
        for tmp in temps:tmp.unlink(missing_ok=True)
    with (folder/"frames.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(folder/"plan.json",plans)
    np.savez_compressed(folder/"selected_edges.npz",edge_ids=np.concatenate(arrays),
                        offsets=np.r_[0,np.cumsum([len(x) for x in arrays])],frame_cameras=np.asarray(cameras))
    save_state(folder/"state.npz",camera,seed_prev,prev,old_image,old_guide)
    summary=dict(start=start,directory=folder.name,frames=n,extraction_seconds=extraction,
                 planning_seconds=planning,reconstruction_seconds=reconstruct,render_seconds=rendering,
                 total_seconds=extraction+planning+reconstruct+rendering,
                 camera_changes=sum(a["camera"]!=b["camera"] for a,b in zip(plans,plans[1:])),
                 reused_blocks=sum(p["reason"]=="reuse" for p in plans),
                 validated_hint_blocks=sum(p["reason"]=="validated_v78_hint" for p in plans),
                 tour_switches=sum(p["reason"]=="tour_quality_pass" for p in plans),
                 tour_kept=sum(p["reason"]=="tour_kept_quality" for p in plans),
                 center_districts=list(dict.fromkeys(p["center_district"] for p in plans if p.get("center_district"))),
                 camera_centers=[p["camera"] for p in plans])
    for k in rows[0]:
        if k.endswith(("1px","2px","4px","6px","_jaccard")) or k in ("scale_km","selected_edges","weak_components","road_names_shown","pois_shown",
             "baseline_components","baseline_display_components","display_components","baseline_thin_components","thin_components",
             "gap_edges","gap_joins","visible_joins","gap_proposals","gap_attempts","gap_expansions"):
            summary[k]=mean([r[k] for r in rows])
        elif k in ("guard_regressed","below_quality","blank_with_boundary","gap_guard_rejected","gap_fallback"):
            summary[k]=sum(r[k] for r in rows)
    return summary,(camera,seed_prev,prev,old_image,old_guide)

def settings(args,hashes,n):
    return dict(profile="final_direct_v80",frames=n,fps=args.fps,source_sha256=hashes[0],graph_sha256=hashes[1],
                block_seconds=args.block_seconds,scales_km=args.scales_km,angles=args.angles,
                top=args.top,finalists=args.finalists,probes=args.probes,camera_slack=args.camera_slack,
                min_f1=args.min_f1,min_f4=args.min_f4,radii=args.radii,bridges=args.bridges,
                max_new=args.max_new,max_bridges=args.max_bridges,no_refine=args.no_refine,
                stroke=args.stroke,graph_pois=args.graph_pois,gap_bridge=args.gap_bridge,
                gap_pixels=args.gap_pixels,gap_corridor=args.gap_corridor,gap_max_edges=args.gap_max_edges,
                gap_max_joins=args.gap_max_joins,gap_loss2=args.gap_loss2,gap_loss4=args.gap_loss4,
                poi_sha256=sha256_file(args.poi_csv) if args.poi_csv else None,
                boundaries_sha256=sha256_file(args.boundaries) if args.boundaries else None,
                explore_seconds=args.explore_seconds,move_km=args.move_km,
                camera_loss=args.camera_loss,component_slack=args.component_slack)

def render_full(args,cap,total,roads,renderer,cache,hashes,setup):
    root=args.output.resolve();source_fps=float(cap.get(cv2.CAP_PROP_FPS))
    source_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));n=math.floor(total*args.fps+1e-8)
    while n>0 and round((n-1)*source_fps/args.fps)>=source_frames:n-=1
    if n<=0:raise ValueError("Empty video")
    step=max(1,round(args.chunk_seconds*args.fps))
    signature=settings(args,hashes,n);signature["chunk_frames"]=step
    signature["code_sha256"]={name:sha256_file(Path(__file__).with_name(name)) for name in (
        "v80_final.py","v80_cache.py","v80_map.py","v801_gap.py","v77_direct.py","v78_coherence.py",
        "v802_districts.py","v802_camera.py",
        "v791_full.py","v791_navigation.py","v63_global.py","v70_features.py","v71_features_routing.py")}
    stamp=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    mp=root/"manifest.json"
    if mp.exists():
        if not args.resume:raise ValueError("Use --resume")
        manifest=json.loads(mp.read_text(encoding="utf-8"))
        if manifest.get("signature")!=signature or manifest.get("stamp")!=stamp:
            raise ValueError("Checkpoint settings, source or code changed; use a new output folder")
    else:
        if any(root.iterdir()):raise ValueError("No valid manifest in output folder")
        manifest=dict(signature=signature,stamp=stamp,complete=False,chunks=[])
        write_json(mp,manifest)
    if manifest.get("complete") and video_ok(root/"bad_apple_hanoi.mp4",n,args.fps):
        print("[DONE] Final video already exists",flush=True);return
    state=None;scenes=[];parts=[];args._tour_recent=[]
    for j,k in enumerate(range(0,n,step),1):
        count=min(step,n-k);folder=root/f"chunk_{j:04d}";stage=root/f"chunk_{j:04d}.partial"
        if folder.exists():
            saved=json.loads((folder/"chunk_report.json").read_text(encoding="utf-8"))
            if (saved.get("stamp")!=stamp or saved.get("start_index")!=k
                or saved["summary"]["frames"]!=count or not video_ok(folder/"preview.mp4",count,args.fps)):
                raise ValueError(f"Invalid checkpoint {folder}")
            summary=saved["summary"];state=load_state(folder/"state.npz",roads)
            for block in json.loads((folder/"plan.json").read_text(encoding="utf-8")):remember(args,block["camera"])
            print(f"[RESUME] chunk {j} | {k+count}/{n}",flush=True)
        else:
            if stage.exists():abandon(stage)
            summary,state=run_scene(args,cap,total,k/args.fps,count,stage,roads,renderer,cache,hashes,state)
            summary["directory"]=folder.name
            write_json(stage/"chunk_report.json",dict(stamp=stamp,start_index=k,summary=summary))
            stage.rename(folder)
        scenes.append(summary);parts.append(folder/"preview.mp4")
        manifest.update(complete=False,chunks=scenes,completed_frames=k+count);write_json(mp,manifest)
    final,audio=stitch(root,parts,args.video,args.fps,n)
    report=dict(complete=True,**signature,setup_seconds=setup,
                processing_seconds=sum(s["total_seconds"] for s in scenes),chunks=scenes,
                output=final.name,audio=audio,guard_regressed=sum(s["guard_regressed"] for s in scenes),
                below_quality=sum(s["below_quality"] for s in scenes),
                tour_switches=sum(s["tour_switches"] for s in scenes),
                tour_kept=sum(s["tour_kept"] for s in scenes),
                center_districts=list(dict.fromkeys(d for s in scenes for d in s["center_districts"])),
                blank_with_boundary=sum(s["blank_with_boundary"] for s in scenes),
                mode="disconnected_real_road_subedges")
    write_json(root/"report.json",report)
    manifest.update(complete=True,output=final.name,audio=audio);write_json(mp,manifest)
    print("[DONE] Final video:",final,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph",type=Path,required=True);p.add_argument("--video",type=Path,required=True)
    p.add_argument("--starts",nargs="+",type=float,default=[60,120]);p.add_argument("--duration",type=float,default=2.)
    p.add_argument("--fps",type=int,default=24);p.add_argument("--block-seconds",type=float,default=2.)
    p.add_argument("--scales-km",nargs="+",type=float,default=[12,16,20,24])
    p.add_argument("--angles",nargs="+",type=float,default=[-30,-15,0,15,30])
    p.add_argument("--top",type=int,default=4);p.add_argument("--finalists",type=int,default=2)
    p.add_argument("--probes",type=int,default=3);p.add_argument("--camera-slack",type=float,default=.012)
    p.add_argument("--min-f1",type=float,default=.95);p.add_argument("--min-f4",type=float,default=.98)
    p.add_argument("--radii",nargs="+",type=float,default=[.75,1.25,1.75,2.25]);p.add_argument("--bridges",type=int,default=8)
    p.add_argument("--max-new",type=int,default=512);p.add_argument("--max-bridges",type=int,default=64)
    p.add_argument("--no-refine",action="store_true");p.add_argument("--stroke",type=int,default=3)
    p.add_argument("--cache-cameras",type=int,default=2);p.add_argument("--poi-csv",type=Path)
    p.add_argument("--graph-pois",action="store_true");p.add_argument("--index-cache",type=Path,default=Path("cache/v63_index"))
    p.add_argument("--full",action="store_true");p.add_argument("--resume",action="store_true")
    p.add_argument("--chunk-seconds",type=float,default=8.);p.add_argument("--output",type=Path,default=Path("output/v80_preview"))
    p.add_argument("--boundaries",type=Path,default=DEFAULT_BOUNDARIES if DEFAULT_BOUNDARIES.is_file() else None)
    p.add_argument("--explore-seconds",type=float,default=8.,help="Periodic search for a geographically different view; 0 disables")
    p.add_argument("--move-km",type=float,default=7.)
    p.add_argument("--camera-loss",type=float,default=.02)
    p.add_argument("--component-slack",type=float,default=.25)
    add_gap_args(p)
    args=p.parse_args()
    if (not math.isfinite(args.explore_seconds) or args.explore_seconds<0
        or not math.isfinite(args.move_km) or not 1<=args.move_km<=35
        or not 0<=args.camera_loss<=.04 or not 0<=args.component_slack<=1):
        p.error("Invalid geographic exploration settings")
    if args.boundaries is not None and not args.boundaries.is_file():p.error("Boundary GeoJSON not found")
    if args.boundaries is None:print("[WARN] Historical district GeoJSON missing; pass --boundaries to enable district map",flush=True)
    if (not valid_gap_args(args) or args.fps<=0 or not all(math.isfinite(v) and v>0 for v in (args.duration,args.block_seconds,args.chunk_seconds))
        or round(args.duration*args.fps)<1 or args.chunk_seconds<args.block_seconds
        or len(set(args.starts))!=len(args.starts) or any(not math.isfinite(s) or s<0 for s in args.starts)
        or any(not math.isfinite(s) or not 1<=s<=35 for s in args.scales_km)
        or any(not math.isfinite(x) or abs(x)>45 for x in args.angles)
        or any(not math.isfinite(x) or not .25<=x<=5 for x in args.radii)
        or not 1<=args.finalists<=args.top<=12 or not 1<=args.probes<=9
        or not 0<=args.camera_slack<=.1 or not 0<=args.min_f1<=1 or not 0<=args.min_f4<=1
        or not 0<=args.bridges<=32 or not 0<=args.max_new<=4096 or not 0<=args.max_bridges<=512
        or not 1<=args.stroke<=6 or not 1<=args.cache_cameras<=4):
        p.error("Invalid settings")
    if args.resume and not args.full:p.error("--resume requires --full")
    if args.output.exists() and any(args.output.iterdir()) and not (args.full and args.resume):
        p.error("Choose an empty output folder or use --full --resume")
    hashes=(sha256_file(args.video),sha256_file(args.graph))
    cap=cv2.VideoCapture(str(args.video))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS));total=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0.
        if not cap.isOpened() or fps<=0 or (not args.full and any(s+args.duration>total+1e-5 for s in args.starts)):
            p.error("Video unavailable or scene out of range")
        t=perf_counter();roads=GlobalRoads(args.graph,args.index_cache)
        pois=read_pois(args.poi_csv)
        if args.graph_pois:pois.extend(read_graph_pois(args.graph))
        renderer=FinalMap(roads,pois,args.stroke,args.boundaries);cache=Cache(roads,args.cache_cameras);setup=perf_counter()-t
        args.output.mkdir(parents=True,exist_ok=True)
        if args.full:
            render_full(args,cap,total,roads,renderer,cache,hashes,setup);return
        n=round(args.duration*args.fps);scenes=[]
        for j,start in enumerate(args.starts,1):
            s,_=run_scene(args,cap,total,start,n,args.output/f"scene_{j:02d}_{start:g}s",roads,renderer,cache,hashes)
            scenes.append(s)
        report=dict(complete=True,**settings(args,hashes,n*len(scenes)),setup_seconds=setup,scenes=scenes,
                    duration=args.duration,processing_seconds=sum(s["total_seconds"] for s in scenes),
                    mode="disconnected_real_road_subedges",poi_count=len(pois))
        write_json(args.output/"report.json",report)
        with (args.output/"summary.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(scenes[0]));writer.writeheader();writer.writerows(scenes)
        print("[DONE] V8 preview",flush=True)
    finally:cap.release()
if __name__=="__main__":main()
