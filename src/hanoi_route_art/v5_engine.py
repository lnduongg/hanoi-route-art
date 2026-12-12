"""V5: bounded directed search, contour-local repair and adaptive camera planning."""
from dataclasses import dataclass
from heapq import heappush, heappop
from itertools import count
import cv2
import numpy as np
from shapely.geometry import LineString
from shapely.prepared import prep
from .continuous_routing import ContinuousResult
from .contour_engine import resample_contour
from .adaptive import edge_key, overlap
from .camera import camera_quality
from .global_routing import Step, State, beam_contour


def search_links(router, target, origin, destinations, factor, old, workspace=None, *, tight=False):
    """Stop after candidate destinations settle; retain only real directed edges."""
    if origin is None or not destinations or target.length <= 1e-8:
        return {}
    radius = router.spacing * factor
    # All beam origins for the same interval share corridor and edge costs.
    if workspace is None:
        workspace = {}
    if 'corridor' not in workspace:
        workspace['corridor'] = prep(target.buffer(radius))
        workspace['edges'] = {}
    corridor = workspace['corridor']
    budget = max(target.length * 2.7, target.length + 1.5 * radius)
    wanted = dict(destinations)
    wanted.pop(origin, None)
    if not wanted:
        return {}
    edge_cache, best, found = workspace['edges'], {origin: (0., 0.)}, {}
    parents = {}
    serial = count()
    queue = [(0., next(serial), origin, 0.)]
    while queue and wanted:
        cost, _, u, length = heappop(queue)
        if (cost, length) != best.get(u):
            continue
        if u in wanted:
            parts, node = [], u
            while node != origin:
                node, geom = parents[node]
                parts.append(geom)
            found[u] = (cost + 2*wanted.pop(u) + 1.5*abs(length-target.length),
                        tuple(reversed(parts)), length)
            if not wanted:
                break
        for v, parallel in router.graph[u].items():
            key = (u, v)
            if key not in edge_cache:
                options = []
                for data in parallel.values():
                    geom = data['geometry']
                    if corridor.covers(geom):
                        midpoint = data.get('_v5_midpoint')
                        if midpoint is None:
                            midpoint = data['_v5_midpoint'] = geom.interpolate(.5, normalized=True)
                        meters = data.get('_v5_length')
                        if meters is None:
                            meters = data['_v5_length'] = geom.length
                        distance = target.distance(midpoint)
                        denominator = min(radius, .85*router.spacing) if tight else radius
                        weight = meters * (1 + 3*(distance/denominator)**2)
                        if old:
                            identity = data.get('_v5_key')
                            if identity is None:
                                identity = data['_v5_key'] = edge_key(geom)
                            if identity in old:
                                weight *= .82
                        options.append((weight, meters, geom))
                edge_cache[key] = min(options, key=lambda item:item[:2]) if options else None
            edge = edge_cache[key]
            if edge is None:
                continue
            weight, meters, geom = edge
            nc, nl = cost+weight, length+meters
            if nl > budget or (nc, nl) >= best.get(v, (float('inf'), float('inf'))):
                continue
            best[v] = (nc, nl)
            parents[v] = (u, geom)
            heappush(queue, (nc, next(serial), v, nl))
    return found


def repair_gaps(router, points, steps, old, closed):
    """Bridge short missing runs using actual neighboring anchors; never join contours."""
    if not steps:
        return []
    output, i = [], 0
    while i < len(steps):
        if not steps[i].gap:
            output.append(steps[i]); i += 1; continue
        j = i+1
        while j < len(steps) and steps[j].gap:
            j += 1
        a,b = steps[i],steps[j-1]
        start = output[-1].end if output and not output[-1].gap else a.start
        end = steps[j].start if j < len(steps) else b.end
        # Prefix/suffix of a closed contour may be repaired to the opposite anchor.
        if closed and i == 0 and not steps[-1].gap:
            start = steps[-1].end
        if closed and j == len(steps) and output and not output[0].gap:
            end = output[0].start
        link = None
        if start is not None and end is not None and b.j-a.i <= 6:
            target = LineString(points[a.i:b.j+1])
            if (np.linalg.norm(router.xy[start]-points[a.i]) <= 2.5*router.spacing
                    and np.linalg.norm(router.xy[end]-points[b.j]) <= 2.5*router.spacing):
                link = search_links(router,target,start,[(end,0.)],2.5,old).get(end)
        if link:
            _,parts,length = link
            output.append(Step(a.i,b.j,start,end,parts,length))
        else:
            output.extend(steps[i:j])
        i = j
    return output


def route_contour(router, coords, closed, old=frozenset(), fast=False, *, shape_first=False):
    coords = np.asarray(coords,dtype=float)
    if len(coords)<2:
        return ContinuousResult([],0.,0,0)
    if closed and not np.allclose(coords[0],coords[-1],rtol=0,atol=1e-8):
        coords = np.vstack((coords,coords[0]))
    points = resample_contour(coords,router.spacing)
    n = len(points)-1
    width,k = (5,8) if shape_first else ((2,4) if fast else (5,8))
    ds,ids = router.tree.query(points,k=min(k,len(router.nodes)))
    ds = np.asarray(ds).reshape(len(points),-1)
    ids = np.asarray(ids).reshape(len(points),-1)
    candidates = [[(router.nodes[int(j)],float(d)) for d,j in zip(row,idx)
                   if d<=2.5*router.spacing] for row,idx in zip(ds,ids)]
    layers = [[] for _ in points]
    layers[0] = [State(node,node,2*d) for node,d in candidates[0][:width]] or [State(None,None,0.)]
    for i in range(n):
        unique = {}
        for s in sorted(layers[i],key=lambda s:s.cost):
            unique.setdefault((s.node,s.first if closed else None),s)
        memo, workspaces = {}, {}
        for s in list(unique.values())[:width]:
            def destinations(j):
                if closed and j==n and s.first is not None:
                    return [(s.first,float(np.linalg.norm(router.xy[s.first]-points[j])))]
                return candidates[j]
            # Shape-first explores multiple destinations before discarding wider corridors.
            hops = ((1,1.1),(1,1.9),(2,2.1),(3,2.5))
            for hop,factor in hops:
                j = min(i+hop,n)
                dests = destinations(j)
                key = (s.node,j,factor,tuple(node for node,_ in dests))
                if key not in memo:
                    interval = (j,factor)
                    if interval not in workspaces:
                        workspaces[interval] = (LineString(points[i:j+1]), {})
                    target, workspace = workspaces[interval]
                    memo[key] = search_links(router,target,s.node,dests,factor,old,workspace)
                found = memo[key]
                for node,(cost,parts,length) in found.items():
                    reversal = (router.spacing*2 if s.step and s.step.lines
                                and edge_key(s.step.lines[-1])==edge_key(parts[0]) else 0.)
                    layers[j].append(State(node,s.first,s.cost+cost+reversal,s,
                                           Step(i,j,s.node,node,parts,length)))
                if found and (not shape_first or (hop==1 and len(found)>=min(3,len(dests)))):
                    break
            missing = float(np.linalg.norm(points[i+1]-points[i]))
            for node,snap in (destinations(i+1) or [(None,0.)]):
                penalty = (18*missing+8*router.spacing) if shape_first else (9*missing+4*router.spacing)
                layers[i+1].append(State(node,s.first,s.cost+penalty+2*snap,s,
                                         Step(i,i+1,s.node,node,(),0.,True)))
        layers[i] = []
    if not layers[n]:
        return ContinuousResult([],0.,n,n)
    best = min(layers[n],key=lambda s:s.cost)
    steps = []
    while best.step is not None:
        steps.append(best.step); best = best.prev
    steps = repair_gaps(router,points,steps[::-1],old,closed)
    return ContinuousResult([p for s in steps for p in s.lines],sum(s.length for s in steps),
                            sum(s.j-s.i for s in steps if s.gap),n)


def breaks(result, closed):
    if not result.lines:
        return 0
    pairs = list(zip(result.lines,result.lines[1:]))
    if closed:
        pairs.append((result.lines[-1],result.lines[0]))
    return sum(any(abs(x-y)>1e-6 for x,y in zip(a.coords[-1],b.coords[0])) for a,b in pairs)


def choose_v5(router, targets, bounds, previous=None, angle=0., fast=False,
              profile='quality', contour_cache=None):
    """Fast: one narrow beam. Balanced: selective wide retry. Quality: original V5."""
    if profile == 'v53':
        from .v53_engine import choose_v53
        return choose_v53(router, targets, bounds, previous, angle, fast, contour_cache)
    if profile == 'v52':
        from .v52_engine import choose_v52
        return choose_v52(router, targets, bounds, previous, angle, fast, contour_cache)
    if fast:
        profile = 'fast'
    if profile not in ('fast','balanced','quality'):
        raise ValueError('Unknown V5 routing profile')
    old = {edge_key(p) for p in previous.lines} if previous is not None else set()
    lines,length,gaps,segments = [],0.,0,0
    diagnostics = dict(route_breaks=0,closed_contours=0,closed_completed=0,
                       contours_reused=0,wide_retries=0)
    next_cache = {}
    for points,closed in targets:
        target = [(points,closed)]
        key = (bool(closed),np.ascontiguousarray(points,dtype=np.float64).tobytes())
        cached = contour_cache.get(key) if contour_cache is not None else None
        if cached is not None:
            result,broken = cached
            diagnostics['contours_reused'] += 1
        elif profile == 'fast':
            # No alternatives, so avoid redundant per-contour raster scoring.
            result = route_contour(router,points,closed,old,fast=True)
            broken = breaks(result,closed)
        else:
            def option(result):
                return result,camera_quality(target,result,bounds,angle),breaks(result,closed)
            first = option(route_contour(router,points,closed,old,fast=profile=='balanced'))
            options = [first]
            if profile == 'balanced':
                if first[1]['coverage'] < .75 or first[1]['score'] < 68.:
                    diagnostics['wide_retries'] += 1
                    options.append(option(route_contour(router,points,closed,old)))
            elif first[0].gaps or first[2] or first[1]['coverage']<.85:
                diagnostics['wide_retries'] += 1
                options.append(option(route_contour(router,points[::-1].copy(),closed,old)))
                if max(x[1]['coverage'] for x in options)<.80:
                    diagnostics['wide_retries'] += 1
                    options.append(option(beam_contour(router,points,closed,old)))
            best = max(options,key=lambda x:(x[1]['score'],x[1]['coverage'],-x[2]))
            eligible = [x for x in options if x[1]['score']>=best[1]['score']-2.
                        and x[1]['coverage']>=best[1]['coverage']-.01]
            result,metrics,broken = max(eligible,key=lambda x:(
                x[1]['score']-min(3.,.65*x[2]) + (3*overlap(x[0],old) if old else 0.),
                -x[0].gaps,-x[0].length))
        if contour_cache is not None:
            next_cache[key] = (result,broken)
        diagnostics['route_breaks'] += broken
        diagnostics['closed_contours'] += int(closed)
        diagnostics['closed_completed'] += int(closed and bool(result.lines) and not result.gaps and not broken)
        lines.extend(result.lines); length+=result.length; gaps+=result.gaps; segments+=result.segments
    if contour_cache is not None:
        # Keep only exact contours in the immediately preceding frame.
        contour_cache.clear()
        contour_cache.update(next_cache)
    return ContinuousResult(lines,length,gaps,segments),diagnostics


def contour_signature(contours):
    return tuple((bool(closed),np.ascontiguousarray(p,dtype=np.int32).tobytes()) for p,closed in contours)


def contour_change(a,b):
    """Tolerance-aware source-edge change, a heuristic (not semantic scene detection)."""
    def mask(contours):
        out = np.zeros((320,480),np.uint8)
        for points,closed in contours:
            cv2.polylines(out,[np.asarray(points,dtype=np.int32)],bool(closed),1,1)
        return out
    x,y = mask(a),mask(b)
    total = int(x.sum())+int(y.sum())
    if not total:
        return 0.
    kernel = np.ones((9,9),np.uint8)
    match = int((x & cv2.dilate(y,kernel)).sum())+int((y & cv2.dilate(x,kernel)).sum())
    return 1.-match/total


def select_adaptive(blocks, penalty=7., changes=None, weights=None, quality_floor=70.):
    """DP on scored cameras; lower switch cost at cuts or when incumbent fit is poor."""
    if not blocks or any(not row for row in blocks) or penalty<0:
        raise ValueError('Empty camera scores or negative switching penalty')
    changes = [0.]*len(blocks) if changes is None else changes
    weights = [1.]*len(blocks) if weights is None else weights
    if len(changes)!=len(blocks) or len(weights)!=len(blocks):
        raise ValueError('Block metadata length mismatch')
    values = {k:v*weights[0] for k,v in blocks[0].items()}
    parents = []
    for i,row in enumerate(blocks[1:],1):
        next_values,parent = {},{}
        for key,score in row.items():
            def objective(old):
                if old==key:
                    return values[old]
                cost = penalty*(.55 if old.split(':')[0]==key.split(':')[0] else 1.)
                if changes[i]>=.65:
                    cost *= .35
                if old in row and row[old]<quality_floor and score>row[old]+5:
                    cost *= .45
                return values[old]-cost
            winner = max(values,key=lambda old:(objective(old),old==key,old))
            next_values[key] = score*weights[i]+objective(winner)
            parent[key] = winner
        values = next_values
        parents.append(parent)
    path = [min(values,key=lambda key:(-values[key],key))]
    for row in reversed(parents):
        path.append(row[path[-1]])
    return path[::-1]
