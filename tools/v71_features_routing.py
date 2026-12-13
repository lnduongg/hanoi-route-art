"""V7.1 bounded feature routing. Every returned chain uses directed graph edges."""
import heapq
import math
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree

from v70_features import WIDTH, HEIGHT


def world(points, camera):
    x, y, scale, angle = camera
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.asarray(points) @ rot.T * scale + [x, y]


def pixels(points, camera):
    x, y, scale, angle = camera
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(points) - [x, y]) @ rot / scale * [WIDTH, -WIDTH] + [239.5, 179.5]


def raster(paths, camera):
    result = np.zeros((HEIGHT, WIDTH), np.uint8)
    for path in paths:
        if len(path) >= 2:
            p = np.rint(pixels(path, camera)).astype(np.int32)
            cv2.polylines(result, [p], False, 1, 1)
    return result


def densify(p, step, cap=512):
    p = np.asarray(p, float)
    if len(p) <= 1:
        return p
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] <= 1e-9:
        return p[:1]
    at = np.linspace(0, d[-1], min(cap, max(2, math.ceil(d[-1]/step)+1)))
    return np.column_stack([np.interp(at, d, p[:, j]) for j in range(2)])


def edge_keys(chain):
    return {(min(u, v), max(u, v)) for u, v in zip(chain, chain[1:])}


def valid_chain(roads, chain, closed=False):
    return (len(chain) >= 2 and len(set(chain)) >= (3 if closed else 2)
            and (not closed or chain[0] == chain[-1])
            and all(any(int(n) == v and float(w) > 0 for n, w in roads.adj[u])
                    for u, v in zip(chain, chain[1:])))


def nearest(roads, p, radius, k=8):
    ds, ids = roads.tree.query(p, k=min(k, len(roads.xy)))
    return [int(i) for d, i in sorted(zip(np.atleast_1d(ds), np.atleast_1d(ids)))
            if d <= radius]


def poly_length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def quality(target, path, pixel_m, tolerance):
    q = densify(target, pixel_m*.5)
    p = densify(path, pixel_m*.5)
    if not len(q) or not len(p):
        return 0., 0., -1.
    d = cKDTree(p).query(q)[0] / pixel_m
    e = cKDTree(q).query(p)[0] / pixel_m
    cov, prec = float(np.mean(d <= tolerance)), float(np.mean(e <= tolerance))
    fine_c, fine_p = float(np.mean(d <= 1.)), float(np.mean(e <= 1.))
    f = lambda a, b: 2*a*b/max(a+b, 1e-9)
    score = .45*f(cov, prec) + .55*f(fine_c, fine_p) - .025*float(np.mean(np.minimum(d, 8))) - .025*float(np.mean(np.minimum(e, 8)))
    return cov, prec, score


def segment_distance(p, a, b):
    v = b-a
    t = float(np.clip((p-a) @ v/max(float(v@v), 1e-12), 0, 1))
    return float(np.linalg.norm(p-a-t*v))


def local_segment(roads, start, goals, a, b, tol, budget):
    """Bounded Dijkstra in the segment corridor; no whole-graph fallback."""
    goals = set(goals)
    if not goals:
        return None, 0
    if start in goals:
        return [start], 0
    if budget <= 0:
        return None, 0
    heap = [(0., start)]
    best, parent = {start: 0.}, {}
    expansions = 0
    limit = max(poly_length(np.array([a,b]))*3.0 + 4*tol, 4*tol)
    while heap and expansions < budget:
        cost, u = heapq.heappop(heap)
        if cost != best[u]:
            continue
        expansions += 1
        if u in goals:
            path = [u]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1], expansions
        for v, length in roads.adj[u]:
            v, length = int(v), float(length)
            if length <= 0:
                continue
            dev = segment_distance(roads.xy[v], a, b)
            if dev > 2*tol:
                continue
            new = cost + length*(1+.65*(dev/max(tol,1e-9))**2)
            if new <= limit and new < best.get(v, math.inf):
                best[v], parent[v] = new, u
                heapq.heappush(heap, (new,v))
    return None, expansions


def stroke_chain(roads, target, closed, pixel_m, budget=600):
    """Follow a thin centerline with bounded local graph searches."""
    anchors = densify(target, 4*pixel_m, 32)
    if len(anchors) < 2:
        return None, 0
    tol = 3*pixel_m
    used = 0
    choices = []
    for reverse in (False, True):
        q = anchors[::-1] if reverse else anchors
        starts = nearest(roads, q[0], tol, 4)
        if not starts:
            continue
        # Share the expansion budget between directions.
        limit = min(budget, used+max(1,budget//2)) if not reverse else budget
        chain = [starts[0]]
        for i,(a,b) in enumerate(zip(q[:-1],q[1:])):
            goals = [chain[0]] if closed and i == len(q)-2 else nearest(roads,b,tol,4)
            part,n = local_segment(roads,chain[-1],goals,a,b,tol,limit-used)
            used += n
            if part is None:
                chain = []
                break
            chain.extend(part[1:])
        if not valid_chain(roads,chain,closed):
            continue
        path = roads.xy[chain]
        cov,prec,score = quality(target,path,pixel_m,3.)
        if (cov >= .70 and prec >= .75
                and poly_length(path) <= 1.7*poly_length(target)+6*pixel_m
                and len(edge_keys(chain)) == len(chain)-1):
            choices.append((score,tuple(chain)))
        if used >= budget:
            break
    return (list(max(choices)[1]) if choices else None), used


def particle_chain(roads, target, pixel_m, max_edges=12):
    """Match a particle to a short real-road fragment, not a fabricated dot."""
    center = np.mean(target, axis=0)
    diameter = float(np.linalg.norm(np.ptp(target,axis=0)))
    length_limit = max(3.5*pixel_m, 1.4*diameter+2*pixel_m)
    radius = max(3.5*pixel_m, diameter/2+2.5*pixel_m)
    seeds = []
    for u in nearest(roads,center,radius,12):
        for v,length in roads.adj[u]:
            v,length = int(v),float(length)
            if (v != u and 0 < length <= length_limit
                    and max(np.linalg.norm(roads.xy[u]-center),np.linalg.norm(roads.xy[v]-center)) <= radius):
                d = segment_distance(center,roads.xy[u],roads.xy[v])
                seeds.append((d,u,v))
    best = None
    for _,u,v in sorted(set(seeds))[:24]:
        chain = [u,v]
        cov,prec,score = quality(target,roads.xy[chain],pixel_m,2.5)
        if best is None or (score,-u,-v) > best[0]:
            best = ((score,-u,-v),chain,cov,prec)
    if best is None:
        return None
    _,chain,cov,prec = best
    score = best[0][0]
    for _ in range(max_edges-1):
        candidates = []
        for v,length in roads.adj[chain[-1]]:
            v,length = int(v),float(length)
            if v in chain or length <= 0 or np.linalg.norm(roads.xy[v]-center)>radius:
                continue
            trial = chain+[v]
            path = roads.xy[trial]
            if poly_length(path)>length_limit:
                continue
            c,p,s = quality(target,path,pixel_m,2.5)
            if s>score+1e-6 and p>=.80:
                candidates.append((s,-v,trial,c,p))
        if not candidates:
            break
        score,_,chain,cov,prec=max(candidates,key=lambda x:(x[0],x[1]))
    return chain if cov>=.50 and prec>=.80 and valid_chain(roads,chain) else None


def route_details(roads, features, camera, occupied=(), max_thin=48,
                  max_particles=256, stroke_budget=600):
    """Route only thin/particle features; preserve the main silhouette paths.

    Shared fragments are counted but never drawn twice. Partial overlaps are
    reported as conflicts rather than silently counted as new successful routes.
    """
    start = perf_counter()
    pixel_m = camera[2]/WIDTH
    occupied = set(occupied)
    paths, by_kind, keys = [], {"thin": [], "particle": []}, set()
    stats = {"detail_expansions":0, "detail_length_m":0.}
    for kind, budget in (("thin",max_thin),("particle",max_particles)):
        items = [f for f in features if f.kind == kind]
        items.sort(key=lambda f:(-poly_length(f.points),f.component,
                                 float(f.points[0,0]),float(f.points[0,1])))
        for label in ("targets","attempted","matched","shared","unmatched","conflict","budget_skipped"):
            stats[kind+"_"+label] = 0
        stats[kind+"_targets"] = len(items)
        stats[kind+"_budget_skipped"] = max(0,len(items)-budget)
        for feature in items[:budget]:
            stats[kind+"_attempted"] += 1
            q = world(feature.normalized(),camera)
            if kind=="thin":
                chain,n = stroke_chain(roads,q,feature.closed,pixel_m,stroke_budget)
                stats["detail_expansions"] += n
            else:
                chain = particle_chain(roads,q,pixel_m)
            if chain is None or not valid_chain(roads,chain,kind=="thin" and feature.closed):
                stats[kind+"_unmatched"] += 1
                continue
            e = edge_keys(chain)
            path = roads.xy[chain]
            if e <= occupied:
                stats[kind+"_shared"] += 1
                by_kind[kind].append(path)
            elif e & occupied:
                stats[kind+"_conflict"] += 1
            else:
                stats[kind+"_matched"] += 1
                paths.append(path)
                by_kind[kind].append(path)
                keys.update(e)
                occupied.update(e)
                stats["detail_length_m"] += poly_length(path)
    stats["detail_seconds"] = perf_counter()-start
    return paths, by_kind, keys, stats
