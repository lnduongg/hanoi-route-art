"""V7.9.1 contour-guided street-scale benchmark. Independent of prior outputs."""
import argparse
import csv
import json
import math
from collections import OrderedDict
from itertools import islice
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from v63_global import GlobalRoads,global_screen
from v70_features import WIDTH,HEIGHT,source_mask,extract
from v70_feature_lab import read_scene
from v76_feature_lab import open_writer,publish_video,sha256_file
from v77_direct import make_target,Projection
from v791_routes import reconstruct
from v791_navigation import StreetMap,read_pois,read_graph_pois,readable_name_count

class Cache:
    def __init__(self,roads,capacity=2):
        self.roads=roads; self.capacity=capacity; self.items=OrderedDict()
    def get(self,c):
        c=tuple(c)
        if c not in self.items: self.items[c]=Projection(self.roads,c)
        self.items.move_to_end(c)
        while len(self.items)>self.capacity: self.items.popitem(last=False)
        return self.items[c]

def solve(p,target,features,args,previous=None):
    return reconstruct(p,target,features,max_routes=args.max_routes,radius=args.corridor,
                       step=args.anchor_step,lookahead=args.lookahead,previous=previous)

def select_camera(roads,cache,targets,features,a,b,previous,args):
    """Compare real routed shapes at street-scale candidates. Keep a hard scale cap."""
    ids=sorted(set(map(int,np.rint(np.linspace(a,b-1,min(args.probes,b-a))))))
    pool=[]
    for i in ids:
        pool.extend((f.normalized(),f.closed) for f in features[i])
        yy,xx=np.nonzero(targets[i].reference)
        for j in np.unique(np.rint(np.linspace(0,len(xx)-1,min(48,len(xx)))).astype(int)) if len(xx) else []:
            pool.append(((np.array([[xx[j],yy[j]]],float)-[239.5,179.5])*[1/WIDTH,-1/WIDTH],False))
    scales=sorted(set(v*1000 for v in args.scales_km))
    # Production can keep a verified good camera instead of searching the city again.
    # Benchmark mode always attempts each requested scale independently.
    prior={}
    if getattr(args,"full",False) and previous is not None and previous[2] in scales:
        p=cache.get(previous)
        prior={i:solve(p,targets[i],features[i],args) for i in ids}
        ms=[v["metrics"] for v in prior.values() if v["metrics"]["f1_2px"] is not None]
        if all(m["f1_2px"]>=args.reuse_min_f1 and m["f1_4px"]>=args.reuse_min_f4 for m in ms):
            return previous,dict(start_frame=a,end_frame=b,camera=list(previous),probes=ids,
                                 reused=True,candidates=[]),prior
    candidates=[previous] if previous is not None and previous[2] in scales else []
    if pool:
        for scale in scales:
            candidates.extend(tuple(c) for c in global_screen(roads,pool,args.top,[scale],args.angles))
    if not candidates:
        candidates=[(*map(float,(roads.lo+roads.hi)/2),scales[0],0.)]
    candidates=list(dict.fromkeys(candidates))
    ranked=[]; solutions={}
    for c in candidates:
        if not scales[0]-1e-6<=c[2]<=scales[-1]+1e-6: continue
        p=cache.get(c); values=[]; fine=[]; coarse=[]; routes=[]; longest=[]
        solutions[c]={}
        for i in ids:
            result=prior[i] if c==previous and i in prior else solve(p,targets[i],features[i],args)
            solutions[c][i]=result
            routes.append(result["route_count"]); longest.append(result["longest_route_m"])
            m=result["metrics"]
            if m["f1_2px"] is not None:
                values.append(.65*m["f1_2px"]+.35*m["f1_4px"])
                fine.append(m["f1_2px"]); coarse.append(m["f1_4px"])
        names=readable_name_count(roads,c)
        quality=.75*mean(values)+.25*min(values) if values else 1.
        zoom=1.-math.log(c[2]/scales[0])/max(math.log(scales[-1]/scales[0]),1e-9) if len(scales)>1 else 1.
        score=quality+.015*min(names/25.,1.)+.025*zoom-.008*abs(c[3])/30.
        if c==previous: score+=args.camera_slack
        ranked.append(dict(camera=list(c),score=score,routed_f1_2=mean(fine) if fine else None,
                           routed_f1_4=mean(coarse) if coarse else None,visible_named_candidates=names,
                           routes_mean=mean(routes),longest_route_m_mean=mean(longest)))
    if not ranked: raise RuntimeError("No valid street-scale camera")
    ranked.sort(key=lambda r:r["score"],reverse=True)
    winner=tuple(ranked[0]["camera"])
    return winner,dict(start_frame=a,end_frame=b,camera=list(winner),probes=ids,reused=False,candidates=ranked),solutions[winner]

def comparison(mask,direct,route,sec):
    def art(m):
        out=np.full((HEIGHT,WIDTH,3),245,np.uint8); out[m!=0]=(230,105,35); return out
    panels=np.hstack((cv2.cvtColor(mask*255,cv2.COLOR_GRAY2BGR),art(direct),art(route)))
    out=cv2.copyMakeBorder(panels,36,36,0,0,cv2.BORDER_CONSTANT,value=(238,240,242))
    for j,label in enumerate((f"Source | {sec:.2f}s","Direct edges | same camera","V7.9.1 | ordered routes")):
        cv2.putText(out,label,(j*WIDTH+10,25),cv2.FONT_HERSHEY_SIMPLEX,.58,(45,52,59),1,cv2.LINE_AA)
    cv2.putText(out,"Real road geometry only | every displayed route is a directed walk",
                (10,HEIGHT+60),cv2.FONT_HERSHEY_SIMPLEX,.55,(60,65,70),1,cv2.LINE_AA)
    return out

def run_scene(args,cap,total,start,directory,roads,renderer,initial_camera=None,initial_edges=None):
    directory.mkdir(parents=True)
    n=round(args.duration*args.fps); block=max(1,round(args.block_seconds*args.fps))
    cache=Cache(roads,args.cache_cameras); camera=initial_camera; previous=set(initial_edges or ())
    rows=[]; plans=[]; extraction=planning=routing=rendering=0.
    temps=[]; finals=[]; comparison_writer=None; map_writer=None
    if not getattr(args,"full",False):
        temps.append(directory/"comparison.partial.mp4"); finals.append(directory/"comparison.mp4")
    if renderer: temps.append(directory/"preview.partial.mp4"); finals.append(directory/"preview.mp4")
    writers=[]; stream=iter(read_scene(cap,start,args.duration,args.fps))
    try:
        if not getattr(args,"full",False):
            comparison_writer=open_writer(directory/"comparison.partial.mp4",args.fps,(WIDTH*3,HEIGHT+72))
            writers.append(comparison_writer)
        if renderer:
            map_writer=open_writer(directory/"preview.partial.mp4",args.fps,(1280,720))
            writers.append(map_writer)
        with (directory/"routes.jsonl").open("w",encoding="utf-8") as route_file:
            for a in range(0,n,block):
                t=perf_counter(); b=min(n,a+block)
                batch=list(islice(stream,b-a))
                if len(batch)!=b-a: raise RuntimeError("Incomplete source block")
                source={}; features={}; targets={}
                for i,(sec,frame) in enumerate(batch,a):
                    mask=source_mask(frame); fs,_=extract(mask)
                    source[i]=(sec,mask); features[i]=fs; targets[i]=make_target(mask,fs)
                extraction+=perf_counter()-t; t=perf_counter()
                chosen,plan,probed=select_camera(roads,cache,targets,features,a,b,camera,args)
                if chosen!=camera: previous=set()
                camera=chosen; plans.append(plan)
                p=cache.get(camera); planning+=perf_counter()-t
                print(f"[BLOCK V791] {start:g}s frames {a}-{b}; scale={camera[2]/1000:.2f} km",flush=True)
                for i in range(a,b):
                    t=perf_counter(); result=probed.pop(i) if i in probed else solve(p,targets[i],features[i],args,previous)
                    sec,mask=source[i]; ids=result["ids"]
                    row=dict(frame=i,timestamp=sec,camera=str(camera),scale_km=camera[2]/1000.,
                             reference_pixels=int(targets[i].reference.sum()),
                             edge_jaccard=len(ids&previous)/len(ids|previous) if previous and ids|previous else None,
                             blank_with_boundary=int(targets[i].reference.any() and not result["image"].any()))
                    for k,v in result["metrics"].items(): row["source_all_"+k]=v
                    for k,v in result["direct_metrics"].items(): row["direct_"+k]=v
                    for k,v in result["feasibility"].items(): row[k]=v
                    for k in ("route_count","selected_edges","corridor_edges","longest_route_edges",
                              "route_attempts","invalid_routes","length_m","longest_route_m","closed_routes",
                              "anchor_searches","anchors_skipped","route_cap"):
                        row[k]=result[k]
                    route_file.write(json.dumps(dict(frame=i,camera=list(camera),chains=result["chains"]))+"\n")
                    previous=set(ids); routing+=perf_counter()-t; t=perf_counter()
                    if comparison_writer is not None:
                        view=comparison(mask,result["direct_image"],result["image"],sec)
                        comparison_writer.write(view)
                    row["road_names_shown"]=None; row["pois_shown"]=None
                    if renderer:
                        mapped,names,pois=renderer.render(camera,result,sec,total)
                        row["road_names_shown"]=names; row["pois_shown"]=pois
                        map_writer.write(mapped)
                    if i in (0,n//2,n-1):
                        if comparison_writer is not None: cv2.imwrite(str(directory/f"frame_{i:04}.png"),view)
                        if renderer: cv2.imwrite(str(directory/f"map_{i:04}.png"),mapped)
                    rows.append(row); rendering+=perf_counter()-t
                    if (i+1)%12==0 or i+1==n:
                        print(f"[FRAME] {start:g}s {i+1}/{n}; routes={row['route_count']}; F1@2={row['source_all_f1_2px']}",flush=True)
        if len(rows)!=n: raise RuntimeError("Incomplete output")
        for w in writers: w.release()
        for temp,final in zip(temps,finals): publish_video(temp,final,n)
    finally:
        for w in writers: w.release()
        for temp in temps: temp.unlink(missing_ok=True)
    with (directory/"frames.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (directory/"plan.json").write_text(json.dumps(plans,indent=2,allow_nan=False),encoding="utf-8")
    summary=dict(start=start,directory=directory.name,frames=n,extraction_seconds=extraction,
                 planning_seconds=planning,routing_seconds=routing,render_seconds=rendering,
                 total_seconds=extraction+planning+routing+rendering,
                 camera_changes=sum(x["camera"]!=y["camera"] for x,y in zip(plans,plans[1:])),
                 camera_reused_blocks=sum(p.get("reused",False) for p in plans),
                 max_routes=max(r["route_count"] for r in rows),
                 single_route_frames=sum(r["route_count"]==1 for r in rows),
                 blank_with_boundary=sum(r["blank_with_boundary"] for r in rows),
                 invalid_routes=sum(r["invalid_routes"] for r in rows))
    for k in rows[0]:
        if k.endswith(("1px","2px","4px","6px")) or k in ("edge_jaccard","route_count","scale_km",
                "longest_route_edges","selected_edges","road_names_shown","pois_shown","length_m",
                "longest_route_m","closed_routes","anchor_searches","anchors_skipped","route_cap"):
            vals=[r[k] for r in rows if r[k] is not None]
            summary[k]=mean(vals) if vals else None
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph",type=Path,required=True); p.add_argument("--video",type=Path,required=True)
    p.add_argument("--starts",nargs="+",type=float,default=[5,25,60,120,180])
    p.add_argument("--duration",type=float,default=2.); p.add_argument("--fps",type=int,default=24)
    p.add_argument("--block-seconds",type=float,default=2.)
    p.add_argument("--scales-km",nargs="+",type=float,default=[2.5,4.,6.])
    p.add_argument("--angles",nargs="+",type=float,default=[-15.,0.,15.])
    p.add_argument("--top",type=int,default=1); p.add_argument("--probes",type=int,default=3)
    p.add_argument("--max-routes",type=int,default=48)
    p.add_argument("--corridor",type=float,default=8.)
    p.add_argument("--anchor-step",type=float,default=14.)
    p.add_argument("--lookahead",type=int,default=3)
    p.add_argument("--camera-slack",type=float,default=.015)
    p.add_argument("--cache-cameras",type=int,default=2)
    p.add_argument("--poi-csv",type=Path); p.add_argument("--poi-source")
    p.add_argument("--no-map-preview",action="store_true")
    p.add_argument("--graph-pois",action="store_true",help="Read actual named tagged nodes if available")
    p.add_argument("--index-cache",type=Path,default=Path("cache/v63_index"))
    p.add_argument("--output",type=Path,default=Path("output/v791_long"))
    p.add_argument("--full",action="store_true",help="Render the full source with resumable chunks")
    p.add_argument("--resume",action="store_true",help="Resume an existing full-render output")
    p.add_argument("--chunk-seconds",type=float,default=8.)
    p.add_argument("--reuse-min-f1",type=float,default=.60)
    p.add_argument("--reuse-min-f4",type=float,default=.78)
    args=p.parse_args()
    if (not all(math.isfinite(v) and v>0 for v in (args.duration,args.block_seconds)) or args.fps<=0
        or round(args.duration*args.fps)<1 or len(set(args.starts))!=len(args.starts)
        or any(not math.isfinite(s) or s<0 for s in args.starts)
        or any(not math.isfinite(s) or not .5<=s<=8. for s in args.scales_km)
        or any(not math.isfinite(a) or abs(a)>30 for a in args.angles)
        or not 1<=args.top<=8 or not 1<=args.probes<=9 or not 1<=args.max_routes<=64
        or not 3<=args.corridor<=12 or not 6<=args.anchor_step<=30 or not 1<=args.lookahead<=5
        or not 0<=args.camera_slack<=.1 or not 1<=args.cache_cameras<=4
        or not 0<=args.reuse_min_f1<=1 or not 0<=args.reuse_min_f4<=1):
        p.error("Invalid benchmark settings")
    if args.poi_csv and not args.poi_source: p.error("--poi-source is required with --poi-csv")
    if args.resume and not args.full: p.error("--resume requires --full")
    if args.full and (args.no_map_preview or not math.isfinite(args.chunk_seconds) or args.chunk_seconds<args.block_seconds):
        p.error("--full needs map preview and chunk-seconds >= block-seconds")
    if args.output.exists() and any(args.output.iterdir()) and not (args.full and args.resume): p.error("Choose an empty output directory, or use --full --resume")
    hashes=(sha256_file(args.video),sha256_file(args.graph))
    cap=cv2.VideoCapture(str(args.video))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS)); total=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0.
        if not cap.isOpened() or fps<=0 or (not args.full and any(s+args.duration>total+1e-5 for s in args.starts)):
            p.error("Video unavailable or scene out of range")
        t=perf_counter(); roads=GlobalRoads(args.graph,args.index_cache)
        pois=read_pois(args.poi_csv)
        if args.graph_pois: pois.extend(read_graph_pois(args.graph))
        poi_source=args.poi_source or ("GraphML tagged nodes" if args.graph_pois else None)
        renderer=None if args.no_map_preview else StreetMap(roads,pois,poi_source)
        setup=perf_counter()-t; scenes=[]
        args.output.mkdir(parents=True,exist_ok=True)
        if args.full:
            from v791_full import render_full
            render_full(args,cap,total,roads,renderer,hashes,run_scene,setup,poi_source,len(pois))
            return
        for j,start in enumerate(args.starts,1):
            scenes.append(run_scene(args,cap,total,start,args.output/f"scene_{j:02d}_{start:g}s",roads,renderer))
    finally: cap.release()
    report=dict(complete=True,profile="long_route_v791",mode="verified_multiple_directed_routes",
                source_sha256=hashes[0],graph_sha256=hashes[1],fps=args.fps,duration=args.duration,
                setup_seconds=setup,frames=sum(s["frames"] for s in scenes),scenes=scenes,
                total_seconds=sum(s["total_seconds"] for s in scenes),
                settings=dict(scales_km=args.scales_km,angles=args.angles,max_routes=args.max_routes,
                              corridor=args.corridor,anchor_step=args.anchor_step,lookahead=args.lookahead,
                              probes=args.probes,block_seconds=args.block_seconds,poi_source=poi_source,poi_count=len(pois)),
                notes=["Each displayed route is a verified directed graph walk, not necessarily a single route per frame.",
                       "Direct control is computed at the same camera with two radii and no bridges.",
                       "Camera scale is the 480px source width; map pane covers 960/840 times that.",
                       "Street names come from graph index; POIs from tagged graph nodes or optional CSV.",
                       "Visual line casing and markers do not enter raster F1."])
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    with (args.output/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(scenes[0])); w.writeheader(); w.writerows(scenes)
    print("[DONE] V7.9.1 ordered contour benchmark",flush=True)
if __name__=="__main__":
    main()
