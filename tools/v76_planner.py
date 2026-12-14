"""V7.6: bounded topology screening and progressive, raster-scored camera selection.

Local reachability is a proxy, not a certificate for an entire contour.
Full routing and raster metrics remain the final decision.
"""
import math
import numpy as np
from v70_features import WIDTH, target_raster, agreement
from v71_features_routing import densify, nearest, poly_length, raster, world
from v73_geometry import segment_options
from v75_search import shortlist


def probe_ids(lo, hi, count):
    return sorted(set(map(int,np.rint(np.linspace(lo,hi-1,min(count,hi-lo))))))


def topology_support(roads, q, closed, pixel, windows=4, budget=40):
    """Sample short local arcs and check directed paths in both orientations.

    Do not count a zero-length path as a connected road. For closed contours,
    include the seam among the sampled arcs; this is not a full loop test.
    """
    q=np.asarray(q,float).reshape(-1,2)
    if len(q)<2 or pixel<=0 or budget<1:
        return 0.,0
    if closed and not np.array_equal(q[0],q[-1]):
        q=np.vstack((q,q[0]))
    q=densify(q,3.5*pixel,cap=512)
    if len(q)<2:
        return 0.,0
    ids=probe_ids(0,len(q)-1,windows)
    if closed:
        ids=sorted(set(ids+[len(q)-2]))
    count=[0,0]; used=0
    for i in ids:
        a,b=q[i],q[i+1]
        layers=[nearest(roads,x,2.*pixel,2) for x in (a,b)]
        for direction in (0,1):
            src,dst=layers[direction],layers[1-direction]
            x,y=(a,b) if direction==0 else (b,a)
            remaining=budget
            for j,u in enumerate(src):
                goals=set(dst)-{u}
                if not goals or remaining<=0:
                    continue
                found,n=segment_options(roads,u,goals,x,y,pixel,
                                        max(1,remaining//(len(src)-j)),radius=2.)
                used+=n; remaining-=n
                if found:
                    count[direction]+=1
                    break
    return max(count)/max(len(ids),1),used


def raster_quality(planner, features, cam, i):
    m,paths,_=planner.get(cam,i)
    target=target_raster([f for f in features[i] if f.kind=="silhouette"])
    actual=raster(paths,cam[1])
    fine=agreement(target,actual,2)["f1"]
    coarse=agreement(target,actual,4)["f1"]
    if fine is None or coarse is None:
        return None
    closed=m["closed_routed"]/max(1,m["closed_required"]) if m["closed_required"] else 1.
    complete=m["routed"]/max(1,m["contours"])
    # Source-space error, not world-space tolerance, leads the score.
    value=.60*fine+.25*coarse+.10*complete+.05*closed
    return float(value),float(fine),float(coarse),bool(planner.gate(m))


class ProgressiveSelector:
    def __init__(self,planner,features,args):
        self.planner=planner; self.features=features; self.args=args
        self.candidates=[]; self.diagnostics=[]; self.scores={}

    def quality(self,cam,ids):
        vals=[]
        for i in ids:
            k=(cam,i)
            if k not in self.scores:
                self.scores[k]=raster_quality(self.planner,self.features,cam,i)
            if self.scores[k] is not None:
                vals.append(self.scores[k])
        if not vals:
            return (1.,1.,1.,1.)
        scores=[x[0] for x in vals]
        return (.70*float(np.mean(scores))+.30*min(scores),
                float(np.mean([x[1] for x in vals])),
                float(np.mean([x[2] for x in vals])),
                float(np.mean([x[3] for x in vals])))

    def select(self,lo,hi,previous=None,hints=()):
        p=self.planner; a=self.args
        nonblank=[i for i in range(lo,hi) if p.frames[i]]
        if not nonblank:
            cam=previous or (hints[0] if hints else None)
            if cam is None:
                roads=p.regions[0][1]
                cam=(0,(*map(float,(roads.lo+roads.hi)/2),
                        float(min(roads.hi-roads.lo)*.7),0.))
            return [(lo,hi,cam,True,0)]
        ids=[nonblank[j] for j in probe_ids(0,len(nonblank),p.samples)]
        pool=[item for i in ids for item in p.frames[i]]
        fs=[f for i in ids for f in self.features[i]]
        middle=ids[len(ids)//2]
        contours=sorted((f for f in self.features[middle] if f.kind=="silhouette"),
                        key=lambda f:-poly_length(f.normalized()))[:2]
        thin=sorted((f for f in self.features[middle] if f.kind=="thin"),
                    key=lambda f:-poly_length(f.normalized()))[:1]
        targets=contours+thin
        cams=[]; proxy={}; expansions=0
        for r,(_,roads) in enumerate(p.regions):
            ranked=(p.search_cameras(roads,pool,p.top) if a.distance_only else
                    shortlist(roads,pool,fs,p.top,p.scales,p.angles))
            for j,c in enumerate(ranked):
                cam=(r,tuple(c)); cams.append(cam)
                proxy[cam]=1.-j/max(1,len(ranked)-1)
        cams=list(dict.fromkeys(cams+list(hints)+([previous] if previous else [])))
        if not cams:
            raise RuntimeError("No V7.6 camera candidates")
        self.candidates.extend(c[1] for c in cams)
        scores={}
        for cam in cams:
            roads=p.regions[cam[0]][1]; c=cam[1]
            values=[]
            for f in targets:
                support,n=topology_support(roads,world(f.normalized(),c),f.closed,c[2]/WIDTH,
                                           windows=a.topology_windows,budget=a.topology_budget)
                expansions+=n; values.append(support)
            topo=float(np.mean(values)) if values else .5
            geo=proxy.get(cam,.5)
            scores[cam]=(.45*geo+.55*topo,topo,geo)
        ordered=sorted(cams,key=lambda c:scores[c],reverse=True)
        stage1=ordered[:a.camera_probe_limit]
        # Keep the best geometry candidate and the previous camera in contention.
        mandatory=[max(cams,key=lambda c:proxy.get(c,-1.))]
        if previous:
            mandatory.append(previous)
        stage1=list(dict.fromkeys(mandatory+stage1))[:a.camera_probe_limit]
        first=[middle]
        first_scores={c:self.quality(c,first) for c in stage1}
        stage2=sorted(stage1,key=lambda c:first_scores[c],reverse=True)[:a.camera_finalists]
        probes=[nonblank[j] for j in probe_ids(0,len(nonblank),a.camera_probe_frames)]
        probes=sorted(set(probes+first))
        final_scores={c:self.quality(c,probes) for c in stage2}
        winner=max(stage2,key=lambda c:final_scores[c])
        # Validate the actual winner on every frame, reusing cached probes.
        self.quality(winner,list(range(lo,hi)))
        ok=all(p.gate(p.get(winner,i)[0]) for i in range(lo,hi))
        record=dict(start_frame=lo,end_frame=hi,topology_expansions=expansions,
                    first_probe=first,final_probes=probes,
                    stage1_count=len(stage1),stage2_count=len(stage2),
                    selected=list(winner[1]),quality_passed=bool(ok),
                    candidates=[dict(camera=list(c[1]),topology=scores[c][1],geometry_rank=scores[c][2],
                                     stage1=list(first_scores[c]) if c in first_scores else None,
                                     stage2=list(final_scores[c]) if c in final_scores else None)
                                for c in ordered])
        self.diagnostics.append(record)
        if not ok and hi-lo>=2*p.min_block:
            mid=(lo+hi)//2
            hints=tuple(sorted(stage2,key=lambda c:final_scores[c],reverse=True))
            left=self.select(lo,mid,previous,hints)
            right=self.select(mid,hi,left[-1][2],hints)
            return left+right
        return [(lo,hi,winner,ok,len(cams))]
