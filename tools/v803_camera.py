"""Compact-first camera selection. Small views must pass actual image tests.

Explore geographic alternatives only when both position and visible coverage
change substantially. The existing direct-edge and gap solver stays intact.
"""
import math
import numpy as np
from shapely.geometry import Polygon
from v71_features_routing import world
from v63_global import global_screen
from v77_direct import solve
from v802_camera import due,source_pool,evaluate
from v80_map import MAP_W,H,DRAW_W

def viewport(camera):
    x=MAP_W/(2*DRAW_W);y=H/(2*DRAW_W)
    return Polygon(world(np.array([[-x,y],[x,y],[x,-y],[-x,-y]]),camera))

def overlap_fraction(a,b):
    p,q=viewport(a),viewport(b)
    return p.intersection(q).area/min(p.area,q.area)

def scale_bands(scales):
    scales=sorted(set(float(s)*1000. for s in scales))
    return [b for b in ([s for s in scales if s<=5000.],
                        [s for s in scales if 5000.<s<=8000.],
                        [s for s in scales if 8000.<s<=12000.],
                        [s for s in scales if s>12000.]) if b]

def passes(row,args):
    return bool(row["samples"]) and all(
        r["f1_2px"]>=args.compact_min_f1 and r["f1_4px"]>=args.compact_min_f4
        for r in row["samples"])

def comparison_failures(old,new,args):
    if not old["samples"] or [x["frame"] for x in old["samples"]]!=[x["frame"] for x in new["samples"]]:
        return [{"metric":"probe_mismatch"}]
    failures=[]
    for a,b in zip(old["samples"],new["samples"]):
        for k,loss in (("f1_2px",args.camera_loss),("f1_4px",min(args.camera_loss,.02)),
                       ("f1_1px",args.camera_loss_fine),("coverage_2px",args.camera_loss+.01)):
            if b[k]+1e-9<a[k]-loss:
                failures.append(dict(frame=a["frame"],metric=k,previous=a[k],candidate=b[k],allowed_loss=loss))
    maximum=old["display_components"]*(1.+args.component_slack)+6.
    if new["display_components"]>maximum:
        failures.append(dict(metric="display_components",candidate=new["display_components"],maximum=maximum))
    return failures

def comparable(old,new,args):
    return not comparison_failures(old,new,args)

def quality(row):
    vals=[.20*r["f1_1px"]+.60*r["f1_2px"]+.20*r["f1_4px"] for r in row["samples"]]
    return .75*float(np.mean(vals))+.25*min(vals) if vals else 0.

def choose_compact(roads,cache,targets,features,a,b,previous,args,sec,hints=()):
    probes=sorted(set(map(int,np.rint(np.linspace(a,b-1,min(args.probes,b-a))))))
    probes=[i for i in probes if targets[i].reference.any()]
    if not probes:
        first=next((i for i in range(a,b) if targets[i].reference.any()),None)
        if first is not None:probes=[first]
    bands=scale_bands(args.scales_km)
    lo,hi=bands[0][0],bands[-1][-1]
    checked=[];by_camera={}
    def plan(c,reason):
        return tuple(c),dict(start_frame=a,end_frame=b,camera=list(c),probes=probes,
                             reason=reason,candidates=checked,compact_first=True)
    def test(c):
        c=tuple(c)
        if c not in by_camera:
            r=evaluate(roads,cache,c,targets,probes,args)
            r["quality"]=quality(r);r["passes_compact_floor"]=passes(r,args)
            if previous is not None:
                r["distance_km"]=math.dist(c[:2],previous[:2])/1000.
                r["viewport_overlap"]=overlap_fraction(c,previous)
            checked.append(r);by_camera[c]=r
        return by_camera[c]
    if not probes:
        c=previous or (hints[0] if hints else (*map(float,(roads.lo+roads.hi)/2),lo,0.))
        return plan(c,"blank")
    periodic=(previous is not None and due(sec,args.block_seconds,args.explore_seconds))
    old=None
    if previous is not None and lo<=previous[2]<=hi:
        if not periodic:
            # Reuse only if the current view meets the smaller-view direct
            # quality floor. Periodic checks always use the final gap result.
            p=cache.get(previous)
            samples=[solve(p,targets[i],radii=args.radii,bridges=0)["metrics"] for i in probes]
            if all(m["f1_2px"] is not None and m["f1_2px"]>=args.compact_min_f1
                   and m["f1_4px"]>=args.compact_min_f4 for m in samples):
                return plan(previous,"reuse")
        old=test(previous)
        if not periodic and old["passes_compact_floor"]:return plan(previous,"reuse")
    pool=source_pool(targets,features,probes)
    recent=list(getattr(args,"_tour_recent",[]))[-3:]
    if previous is not None and (not recent or math.dist(recent[-1],previous[:2])>100.):
        recent=(recent+[previous[:2]])[-3:]
    move=args.move_km*1000.
    def distinct(c):
        return (not periodic or (math.dist(c[:2],previous[:2])+1e-6>=move
                and overlap_fraction(c,previous)<=args.max_view_overlap))
    for band in bands:
        if not pool:break
        cs=global_screen(roads,pool,args.top,band,args.angles,
                         avoid=recent if periodic else (),min_center_distance=move if periodic else 0.)
        candidates=[tuple(c) for c in cs if band[0]-1e-6<=c[2]<=band[-1]+1e-6 and distinct(c)]
        # Allow an older location if every alternative was excluded; still
        # require actual geographic separation from the current viewport.
        if periodic and not candidates and len(recent)>1:
            cs=global_screen(roads,pool,args.top,band,args.angles,avoid=[previous[:2]],min_center_distance=move)
            candidates=[tuple(c) for c in cs if band[0]-1e-6<=c[2]<=band[-1]+1e-6 and distinct(c)]
        # Proven old hints are fallback candidates only, never a shortcut
        # around the compact bands. Prefer screened positions.
        candidates+= [tuple(c) for c in hints if band[0]<=c[2]<=band[-1] and distinct(c)]
        accepted=[]
        for c in list(dict.fromkeys(candidates))[:args.finalists]:
            r=test(c)
            r["comparison_failures"]=comparison_failures(old,r,args) if periodic and old is not None else []
            r["acceptable"]=r["passes_compact_floor"] and not r["comparison_failures"]
            if r["acceptable"]:
                accepted.append(r)
                # Avoid expensive full reconstruction of extra candidates
                # once a compact band has met the quality requirements.
                break
        if accepted:
            winner=max(accepted,key=lambda r:r["quality"])
            return plan(winner["camera"],"tour_quality_pass" if periodic else "compact_quality_pass")
    # No usable small/wide candidate: do not force a low-quality location.
    if periodic and old is not None:
        return plan(old["camera"],"tour_kept_quality")
    if not checked:
        c=previous or (*map(float,(roads.lo+roads.hi)/2),hi,0.)
        test(c)
    winner=max(checked,key=lambda r:r["quality"])
    return plan(winner["camera"],"compact_best_available")
