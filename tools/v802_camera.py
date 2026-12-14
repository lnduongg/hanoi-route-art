"""Quality-guarded periodic geographic exploration for V8.0.2.

Search outside recent camera centers, then compare the actual final edge
pipeline at identical probe frames. No forced camera switch on poor images.
"""
import math
import numpy as np
from v63_global import global_screen
from v77_direct import Projection,solve,feasibility
from v78_coherence import refine
from v801_gap import bridge,screen_labels
from v70_features import WIDTH

def avg(values):
    return float(np.mean(values)) if values else None

def due(sec,block_seconds,interval):
    if interval<=0:return False
    return math.floor((sec+1e-7)/interval)>math.floor((sec-block_seconds+1e-7)/interval)

def remember(args,camera):
    recent=getattr(args,"_tour_recent",[])
    center=tuple(map(float,camera[:2]))
    if not recent or math.dist(center,recent[-1])>100.:
        recent=[x for x in recent if math.dist(x,center)>100.]
        recent.append(center)
    args._tour_recent=recent[-3:]

def source_pool(targets,features,probes):
    pool=[]
    for i in probes:
        pool.extend((f.normalized(),f.closed) for f in features[i] if len(f.points))
        yy,xx=np.nonzero(targets[i].reference)
        if len(xx):
            for j in np.unique(np.rint(np.linspace(0,len(xx)-1,min(48,len(xx)))).astype(int)):
                pool.append(((np.array([[xx[j],yy[j]]],float)-[239.5,179.5])*[1/WIDTH,-1/WIDTH],False))
    return pool

def acceptable(old,new,loss,component_slack):
    """Compare matching probes; never hide a failure behind a good mean."""
    if not old["samples"] or [x["frame"] for x in old["samples"]]!=[x["frame"] for x in new["samples"]]:return False
    for a,b in zip(old["samples"],new["samples"]):
        for k,floor,margin in (("f1_2px",.94,loss),("f1_4px",.97,min(loss,.01)),
                               ("coverage_2px",.90,loss+.005),("f1_1px",.86,loss+.015)):
            if b[k]+1e-9<max(a[k]-margin,min(a[k],floor)):return False
    # At most a small tolerance for visual fragmentation; prefer improvement.
    return new["display_components"]<=old["display_components"]*(1.+component_slack)+2.

def evaluate(roads,cache,c,targets,probes,args):
    p=cache.get(c);samples=[]
    for i in probes:
        t=targets[i]
        raw=solve(p,t,radii=args.radii,bridges=args.bridges)
        final=raw if args.no_refine else refine(p,t,raw["ids"],max_new=args.max_new,max_bridges=args.max_bridges)
        if args.gap_bridge:
            final=bridge(p,t,final["ids"],stroke=args.stroke,gap=args.gap_pixels,
                         radius=args.gap_corridor,max_added=args.gap_max_edges,max_joins=args.gap_max_joins,
                         loss2=args.gap_loss2,loss4=args.gap_loss4)
            count=final["display_components"]
        else:
            count=screen_labels(roads,final["ids"],c,args.stroke)[0]
        m=final["metrics"]
        if m["f1_2px"] is None:continue
        samples.append(dict(frame=i,display_components=count,**{k:float(m[k]) for k in
                         ("f1_1px","f1_2px","f1_4px","coverage_2px")}))
    return dict(camera=list(c),samples=samples,f1_2=avg([x["f1_2px"] for x in samples]),
                f1_4=avg([x["f1_4px"] for x in samples]),
                f1_1=avg([x["f1_1px"] for x in samples]),
                display_components=avg([x["display_components"] for x in samples]))

def tour_camera(roads,cache,targets,features,a,b,previous,args,probes):
    probes=[i for i in probes if targets[i].reference.any()]
    if not probes:return None
    pool=source_pool(targets,features,probes)
    recent=list(getattr(args,"_tour_recent",[]))
    if not recent or math.dist(recent[-1],previous[:2])>100:recent.append(previous[:2])
    recent=recent[-3:];scales=sorted(set(s*1000 for s in args.scales_km))
    move=args.move_km*1000.
    candidates=global_screen(roads,pool,args.top,scales,args.angles,avoid=recent,min_center_distance=move)
    # If the recent history is too restrictive, still require a move away
    # from the current center, but allow revisiting older areas.
    if not candidates and len(recent)>1:
        candidates=global_screen(roads,pool,args.top,scales,args.angles,avoid=[previous[:2]],min_center_distance=move)
    old=evaluate(roads,cache,previous,targets,probes,args)
    if not old["samples"]:return None
    ranked=[old];proxy=[]
    for c in dict.fromkeys(tuple(c) for c in candidates):
        if math.dist(c[:2],previous[:2])+1e-6<move:continue
        p=Projection(roads,c)
        bound=avg([feasibility(p,targets[i])["potential_f1_ceiling_2px"] for i in probes])
        proxy.append((bound if bound is not None else 0.,c))
    proxy.sort(reverse=True)
    accepted=[]
    for _,c in proxy[:args.finalists]:
        row=evaluate(roads,cache,c,targets,probes,args)
        row["distance_km"]=math.dist(c[:2],previous[:2])/1000.
        row["acceptable"]=len(row["samples"])==len(old["samples"]) and acceptable(
            old,row,args.camera_loss,args.component_slack)
        ranked.append(row)
        if row["acceptable"]:
            quality=.25*row["f1_1"]+.55*row["f1_2"]+.20*row["f1_4"]
            coherence=1.-row["display_components"]/max(1.,old["display_components"])
            novelty=min(math.dist(c[:2],x) for x in recent)/1000.
            accepted.append((quality+.025*coherence+.001*min(novelty,20.),row))
    if accepted:
        winner=max(accepted,key=lambda x:x[0])[1];reason="tour_quality_pass"
    else:
        winner=old;reason="tour_kept_quality"
    return tuple(winner["camera"]),dict(start_frame=a,end_frame=b,camera=winner["camera"],
            probes=probes,reason=reason,candidates=ranked,avoid_centers=[list(c) for c in recent],
            min_move_km=args.move_km)
