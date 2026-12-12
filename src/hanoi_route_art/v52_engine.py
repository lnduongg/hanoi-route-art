"""V5.2: length-uniform contour search, seam repair, and validated temporal reuse."""
from dataclasses import dataclass
import math
import numpy as np
from shapely.geometry import LineString
from shapely.ops import substring
from .continuous_routing import ContinuousResult
from .global_routing import Step, State
from .adaptive import edge_key, overlap
from .camera import camera_quality


class Intervals:
    """Sample by arc length; preserve every original bend in interval targets."""
    def __init__(self, coords, spacing, closed):
        p = np.asarray(coords,dtype=float)
        if closed and not np.allclose(p[0],p[-1],rtol=0,atol=1e-8):
            p = np.vstack((p,p[0]))
        self.line = LineString(p)
        self.length = self.line.length
        self.n = max(3 if closed else 1, int(math.ceil(self.length/spacing)))
        self.distances = np.linspace(0.,self.length,self.n+1)
        self.points = np.array([self.line.interpolate(float(d)).coords[0] for d in self.distances])
        self.cache = {}

    def target(self,i,j):
        key = i,j
        if key in self.cache:
            return self.cache[key]
        a,b = i*self.length/self.n,j*self.length/self.n
        if i>=self.n:
            a-=self.length
            b-=self.length
        if b>self.length+1e-8:
            x = substring(self.line,min(a,self.length),self.length)
            y = substring(self.line,0.,min(b-self.length,self.length))
            result = LineString(list(x.coords)+list(y.coords)[1:])
        else:
            result = substring(self.line,min(a,self.length),min(b,self.length))
        self.cache[key] = result
        return result


def repair(router, grid, steps, old, closed):
    """Merge a closed contour's seam gaps; connect only its own anchors on real roads."""
    from .v5_engine import search_links
    if not steps:
        return [],0
    if closed:
        anchor = next((i for i,s in enumerate(steps) if not s.gap),None)
        if anchor is not None:
            steps = steps[anchor:]+[Step(s.i+grid.n,s.j+grid.n,s.start,s.end,
                                           s.lines,s.length,s.gap) for s in steps[:anchor]]
    output,repaired,i = [],0,0
    while i<len(steps):
        if not steps[i].gap:
            output.append(steps[i])
            i+=1
            continue
        j=i+1
        while j<len(steps) and steps[j].gap:
            j+=1
        a,b=steps[i],steps[j-1]
        start=output[-1].end if output and not output[-1].gap else a.start
        end=steps[j].start if j<len(steps) else (output[0].start if closed and output and not output[0].gap else b.end)
        target=grid.target(a.i,b.j)
        found=None
        if start is not None and end is not None and b.j-a.i<=7:
            p,q=np.asarray(target.coords[0]),np.asarray(target.coords[-1])
            if max(np.linalg.norm(router.xy[start]-p),np.linalg.norm(router.xy[end]-q))<=1.8*router.spacing:
                for factor in (1.35,2.05):
                    found=search_links(router,target,start,[(end,0.)],factor,old,tight=True).get(end)
                    if found and found[2] <= max(1.85*target.length,target.length+router.spacing):
                        break
                    found=None
        if found:
            _,parts,length=found
            output.append(Step(a.i,b.j,start,end,parts,length))
            repaired+=b.j-a.i
        else:
            output.extend(steps[i:j])
        i=j
    return output,repaired


def route_contour(router, coords, closed, old=frozenset(), planning=False):
    from .v5_engine import search_links
    if len(coords)<2 or LineString(coords).length<1e-8:
        return ContinuousResult([],0.,0,0),0
    grid=Intervals(coords,router.spacing,closed)
    points,n=grid.points,grid.n
    width,k=(2,4) if planning else (3,6)
    ds,ids=router.tree.query(points,k=min(k,len(router.nodes)))
    ds=np.asarray(ds).reshape(len(points),-1)
    ids=np.asarray(ids).reshape(len(points),-1)
    candidates=[[(router.nodes[int(j)],float(d)) for d,j in zip(row,idx)
                 if d<=2.5*router.spacing] for row,idx in zip(ds,ids)]
    layers=[[] for _ in points]
    layers[0]=[State(node,node,2*d) for node,d in candidates[0][:width]] or [State(None,None,0.)]
    for i in range(n):
        unique={}
        for s in sorted(layers[i],key=lambda s:s.cost):
            unique.setdefault((s.node,s.first if closed else None),s)
        memo,workspaces={},{}
        for s in list(unique.values())[:width]:
            def destinations(j):
                if closed and j==n and s.first is not None:
                    return [(s.first,float(np.linalg.norm(router.xy[s.first]-points[j])))]
                return candidates[j]
            for hop,factor in ((1,1.1),(1,1.8),(2,1.9),(3,2.3)):
                j=min(i+hop,n)
                dests=destinations(j)
                key=s.node,j,factor,tuple(node for node,_ in dests)
                if key not in memo:
                    workspace=workspaces.setdefault((j,factor),{})
                    memo[key]=search_links(router,grid.target(i,j),s.node,dests,factor,old,workspace,tight=True)
                found=memo[key]
                for node,(cost,parts,length) in found.items():
                    reversal=3*router.spacing if s.step and s.step.lines and edge_key(s.step.lines[-1])==edge_key(parts[0]) else 0.
                    layers[j].append(State(node,s.first,s.cost+cost+reversal,s,
                                           Step(i,j,s.node,node,parts,length)))
                if found:
                    break
            missing=grid.target(i,i+1).length
            for node,snap in (destinations(i+1) or [(None,0.)]):
                first=s.first
                layers[i+1].append(State(node,first,s.cost+10*missing+4*router.spacing+2*snap,s,
                                          Step(i,i+1,s.node,node,(),0.,True)))
        layers[i]=[]
    if not layers[n]:
        return ContinuousResult([],0.,n,n),0
    best=min(layers[n],key=lambda s:s.cost)
    steps=[]
    while best.step is not None:
        steps.append(best.step)
        best=best.prev
    steps,repaired=repair(router,grid,steps[::-1],old,closed)
    return ContinuousResult([p for s in steps for p in s.lines],sum(s.length for s in steps),
                            sum(s.j-s.i for s in steps if s.gap),n),repaired


def canonical_key(points,closed):
    p=np.ascontiguousarray(points,dtype=np.float64)
    if closed and len(p)>2:
        if np.array_equal(p[0],p[-1]):
            p=p[:-1]
        # Cyclic start changes are not changes to the closed source shape.
        start=int(np.lexsort((p[:,1],p[:,0]))[0])
        p=np.concatenate((p[start:],p[:start]))
    return bool(closed),p.tobytes()


@dataclass
class CachedContour:
    points: object
    closed: bool
    result: ContinuousResult
    broken: int


def reuse_candidate(router, points, closed, entries, bounds, angle):
    """Reuse only gap-free routes that independently fit the current source."""
    target=LineString(points)
    if target.length<=1e-8:
        return None
    limit=.28*router.spacing
    best=None
    for entry in entries:
        r=entry.result
        if entry.closed!=closed or not r.lines or r.gaps or entry.broken:
            continue
        old=LineString(entry.points)
        if not .85<=old.length/target.length<=1.15:
            continue
        if max(abs(a-b) for a,b in zip(old.bounds,target.bounds))>limit:
            continue
        if old.hausdorff_distance(target)>limit:
            continue
        if not closed and max(np.linalg.norm(np.asarray(r.lines[0].coords[0])-points[0]),
                              np.linalg.norm(np.asarray(r.lines[-1].coords[-1])-points[-1]))>router.spacing:
            continue
        n=max(3 if closed else 1,int(math.ceil(target.length/router.spacing)))
        candidate=ContinuousResult(r.lines,r.length,0,n)
        m=camera_quality([(points,closed)],candidate,bounds,angle)
        if m["coverage"]>=.90 and m["precision"]>=.90 and m["score"]>=88.:
            if best is None or m["score"]>best[0]:
                best=m["score"],entry,candidate
    return best


def choose_v52(router,targets,bounds,previous=None,angle=0.,planning=False,contour_cache=None):
    from .v5_engine import breaks, route_contour as baseline
    old={edge_key(p) for p in previous.lines} if previous is not None else set()
    lines,length,gaps,segments=[],0.,0,0
    diag=dict(route_breaks=0,closed_contours=0,closed_completed=0,contours_reused=0,
              wide_retries=0,approx_reused=0,repaired_intervals=0)
    next_cache={}
    available=dict(contour_cache or {})
    for points,closed in targets:
        key=canonical_key(points,closed)
        entry=available.pop(key,None)
        repaired=0
        if entry is not None:
            result,broken=entry.result,entry.broken
            diag["contours_reused"]+=1
        else:
            near=reuse_candidate(router,points,closed,available.values(),bounds,angle) if available else None
            if near is not None:
                _,entry,result=near
                available.pop(canonical_key(entry.points,entry.closed),None)
                broken=0
                diag["contours_reused"]+=1
                diag["approx_reused"]+=1
            else:
                result,repaired=route_contour(router,points,closed,old,planning)
                broken=breaks(result,closed)
                # A bounded Fast fallback is only for severely incomplete contours.
                if not planning and (not result.lines or result.gaps/max(1,result.segments)>.25 or (closed and broken>2)):
                    m=camera_quality([(points,closed)],result,bounds,angle)
                    alternative=baseline(router,points,closed,old,fast=True)
                    am=camera_quality([(points,closed)],alternative,bounds,angle)
                    ab=breaks(alternative,closed)
                    diag["wide_retries"]+=1
                    def rank(metrics,route,b):
                        return metrics["score"]-min(8.,1.2*b)+(2*overlap(route,old) if old else 0.)
                    if am["coverage"]>=m["coverage"]-.015 and rank(am,alternative,ab)>rank(m,result,broken):
                        # Rebase missing fraction to the V5.2 sample count for comparable diagnostics.
                        n=result.segments
                        result=ContinuousResult(alternative.lines,alternative.length,
                                                min(n,int(math.ceil(n*alternative.gaps/max(1,alternative.segments)))),n)
                        broken,repaired=ab,0
        diag["repaired_intervals"]+=repaired
        diag["route_breaks"]+=broken
        diag["closed_contours"]+=int(closed)
        diag["closed_completed"]+=int(closed and bool(result.lines) and not broken and not result.gaps)
        next_cache[key]=CachedContour(np.array(points,copy=True),closed,result,broken)
        lines.extend(result.lines)
        length+=result.length
        gaps+=result.gaps
        segments+=result.segments
    if contour_cache is not None:
        contour_cache.clear()
        contour_cache.update(next_cache)
    return ContinuousResult(lines,length,gaps,segments),diag


def scene_reset(before,after,change):
    # Motion is not a cut. Reuse candidates are still checked against the new shape.
    return bool(before)!=bool(after) or change>=.92
