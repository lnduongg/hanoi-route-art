"""Bounded contour-level beam search; all emitted lines are real directed edges."""
from dataclasses import dataclass
import networkx as nx
import numpy as np
from shapely.geometry import LineString
from shapely.prepared import prep
from .continuous_routing import ContinuousResult
from .contour_engine import resample_contour
from .adaptive import choose_route, edge_key, overlap


@dataclass
class Step:
    i: int
    j: int
    start: object
    end: object
    lines: tuple
    length: float
    gap: bool = False


@dataclass
class State:
    node: object
    first: object
    cost: float
    prev: object = None
    step: Step | None = None


def links(router, target, origin, destinations, factor, old):
    """One bounded Dijkstra for all candidate destinations; no geometric shortcuts."""
    if origin is None or not destinations or target.length <= 1e-8:
        return {}
    radius = router.spacing * factor
    corridor = prep(target.buffer(radius))
    budget = max(target.length * 2.5, target.length + 1.25 * radius)
    edges = {}

    def best(u, v, parallel):
        if (u, v) not in edges:
            options = []
            for data in parallel.values():
                geom = data['geometry']
                if corridor.covers(geom):
                    d = target.distance(geom.interpolate(.5, normalized=True))
                    cost = geom.length * (1 + 3 * (d / radius) ** 2)
                    if old and edge_key(geom) in old:
                        cost *= .94
                    options.append((cost, geom))
            edges[u, v] = min(options, key=lambda item: item[0]) if options else (None, None)
        return edges[u, v]

    dist, paths = nx.single_source_dijkstra(router.graph, origin, cutoff=budget * 4,
                                            weight=lambda u,v,p: best(u,v,p)[0])
    found = {}
    for node, snap in destinations:
        if node == origin or node not in paths:
            continue
        path = paths[node]
        parts = tuple(best(u,v,router.graph[u][v])[1] for u,v in zip(path,path[1:]))
        length = sum(p.length for p in parts)
        if length > budget:
            continue
        cost = dist[node] + 2 * snap + 1.5 * abs(length-target.length)
        found[node] = (cost, parts, length)
    return found


def repair(router, points, steps, old):
    """Repair runs of missing intervals only between their own original anchors."""
    output = []
    i = 0
    while i < len(steps):
        if not steps[i].gap:
            output.append(steps[i]); i += 1; continue
        j = i + 1
        while j < len(steps) and steps[j].gap:
            j += 1
        a,b = steps[i],steps[j-1]
        found = None
        if a.start is not None and b.end is not None and b.j-a.i <= 4:
            target = LineString(points[a.i:b.j+1])
            snap = float(np.linalg.norm(router.xy[b.end]-points[b.j]))
            found = links(router,target,a.start,[(b.end,snap)],2.2,old).get(b.end)
        if found is not None:
            _,parts,length = found
            output.append(Step(a.i,b.j,a.start,b.end,parts,length))
        else:
            output.extend(steps[i:j])
        i = j
    return output


def beam_contour(router, coords, closed, old=frozenset(), width=4):
    """Layered beam DP over candidate road nodes, with explicit missing intervals."""
    coords = np.asarray(coords, dtype=float)
    if closed and len(coords)>2 and not np.allclose(coords[0],coords[-1],rtol=0,atol=1e-8):
        coords = np.vstack((coords,coords[0]))
    if len(coords)<2:
        return ContinuousResult([],0.,0,0)
    points = resample_contour(coords,router.spacing)
    n = len(points)-1
    candidates = [router.candidates(p,router.spacing*2.3,k=6) for p in points]
    layers = [[] for _ in points]
    layers[0] = [State(node,node,2*d) for node,d in candidates[0][:width]] or [State(None,None,0.)]
    for i in range(n):
        # Keep distinct end/start pairs; closed contours must remember their anchor.
        unique = {}
        for s in sorted(layers[i],key=lambda s:s.cost):
            unique.setdefault((s.node,s.first if closed else None),s)
        active = list(unique.values())[:width]
        memo = {}
        for s in active:
            def destinations(j):
                if closed and j==n and s.first is not None:
                    return [(s.first,float(np.linalg.norm(router.xy[s.first]-points[j])))]
                return candidates[j]
            # Try the normal interval first; only widen or look ahead if needed.
            for hop,factor in ((1,1.1),(1,1.9),(2,2.0),(3,2.2)):
                j = min(i+hop,n)
                dests = destinations(j)
                key = (s.node,j,factor,tuple(node for node,_ in dests))
                if key not in memo:
                    memo[key] = links(router,LineString(points[i:j+1]),s.node,dests,factor,old)
                found = memo[key]
                for node,(cost,parts,length) in found.items():
                    reversal = 0.
                    if s.step and s.step.lines and edge_key(s.step.lines[-1])==edge_key(parts[0]):
                        reversal = router.spacing*1.5
                    layers[j].append(State(node,s.first,s.cost+cost+reversal,s,
                                           Step(i,j,s.node,node,parts,length)))
                if found:
                    break
            # A gap is never rendered. Retain an explicit restart alternative.
            missing = float(np.linalg.norm(points[i+1]-points[i]))
            for node,snap in (destinations(i+1) or [(None,0.)]):
                layers[i+1].append(State(node,s.first,s.cost+6*missing+3*router.spacing+2*snap,s,
                                         Step(i,i+1,s.node,node,(),0.,True)))
        layers[i] = []
    if not layers[n]:
        return ContinuousResult([],0.,n,n)
    best = min(layers[n],key=lambda s:s.cost)
    steps = []
    while best.step is not None:
        steps.append(best.step); best = best.prev
    steps = repair(router,points,steps[::-1],old)
    return ContinuousResult([p for s in steps for p in s.lines],sum(s.length for s in steps),
                            sum(s.j-s.i for s in steps if s.gap),n)


def choose_global(router, targets, bounds, previous=None, angle=0.):
    """Compare the beam result against V3, retaining the better measured fit."""
    from .camera import camera_quality
    old = {edge_key(p) for p in previous.lines} if previous is not None else set()
    lines,length,gaps,segments = [],0.,0,0
    for points,closed in targets:
        target = [(points,closed)]
        beam = beam_contour(router,points,closed,old)
        baseline = choose_route(router,target,bounds,previous,angle=angle)
        options = [(r,camera_quality(target,r,bounds,angle)) for r in (beam,baseline)]
        best,m = max(options,key=lambda x:(x[1]['score'],x[1]['coverage'],-x[0].gaps,-x[0].length))
        if old:
            near = [(r,q) for r,q in options if q['score']>=m['score']-.75
                    and q['coverage']>=m['coverage']-.005 and r.gaps<=best.gaps]
            best,m = max(near,key=lambda x:(overlap(x[0],old),x[1]['score']))
        lines.extend(best.lines); length+=best.length; gaps+=best.gaps; segments+=best.segments
    return ContinuousResult(lines,length,gaps,segments)


def missing_length(targets,result,bounds):
    """Length-weighted geometric estimate using the original 4px tolerance."""
    from shapely import STRtree, points as make_points
    samples,weights = [],[]
    tolerance = 4*(bounds[1]-bounds[0])*1.12/480
    for coords,_ in targets:
        for a,b in zip(coords,coords[1:]):
            length = float(np.linalg.norm(b-a))
            if length<=0: continue
            n = max(1,int(np.ceil(length/(tolerance/2))))
            samples.extend(a+(b-a)*((i+.5)/n) for i in range(n))
            weights.extend([length/n]*n)
    total = sum(weights)
    if not samples or not result.lines:
        return total,total
    covered = STRtree(result.lines).query(make_points(np.asarray(samples)),predicate='dwithin',distance=tolerance)
    hit = np.zeros(len(samples),dtype=bool)
    hit[covered[0]] = True
    return total,float(np.asarray(weights)[~hit].sum())
