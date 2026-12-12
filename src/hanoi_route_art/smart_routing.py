"""Candidate snapping and corridor-limited routing without fabricated lines."""
from dataclasses import dataclass
import networkx as nx
import numpy as np
from shapely.geometry import LineString
from shapely.prepared import prep
from .routing_engine import FastContourRouter
from .contour_engine import resample_contour


@dataclass
class RouteResult:
    lines: list
    length: float
    gaps: int
    segments: int


class LocalRouter(FastContourRouter):
    def candidates(self, point, radius, k=3):
        distances, indexes = self.snap_tree.query(point,k=min(k,len(self.snap_nodes)))
        return [(self.snap_nodes[int(i)],float(d)) for d,i in
                zip(np.atleast_1d(distances),np.atleast_1d(indexes)) if d <= radius]

    def route_segment(self, start, end, origins, destinations):
        """Search only original edges wholly inside the target corridor."""
        target = LineString([start,end])
        length = target.length
        radius = max(self.preset.spacing_m*1.3,self.preset.tolerance_m*3.)
        if not length or not origins or not destinations:
            return None
        corridor = prep(target.buffer(radius))
        budget = max(length*3.,length+2*radius)
        cost = self._cost_function(start,end)
        valid = {}
        def eligible(row):
            if row not in valid:
                valid[row] = corridor.covers(self.geometries[row])
            return valid[row]
        def row_for(edges):
            rows = [d["_fast_row"] for d in edges.values() if eligible(d["_fast_row"])]
            return min(rows,key=cost) if rows else None
        def weight(u,v,edges):
            row = row_for(edges)
            return None if row is None else cost(row)
        best = None
        for origin, snap_a in origins:
            distances,paths = nx.single_source_dijkstra(
                self.graph,origin,cutoff=budget*10.,weight=weight)
            for dest,snap_b in destinations:
                if dest not in paths:
                    continue
                path = paths[dest]
                rows = [row_for(self.graph[u][v]) for u,v in zip(path,path[1:])]
                total = sum(float(self.lengths[i]) for i in rows)
                if total > budget:
                    continue
                # Penalize snap error, including a zero-length collapsed segment.
                objective = distances[dest]+2*(snap_a+snap_b)+max(0.,length-total)
                candidate = (objective,dest,origin,rows,total)
                if best is None or candidate[0] < best[0]:
                    best = candidate
        if best is None:
            return None
        _,dest,origin,rows,total = best
        return origin,dest,[self.geometries[i] for i in rows],total

    def route_paths(self, targets):
        lines,total,gaps,segments = [],0.,0,0
        radius = max(self.preset.spacing_m*1.3,self.preset.tolerance_m*3.)
        for points,closed in targets:
            points = resample_contour(points,self.preset.spacing_m)
            candidates = [self.candidates(p,radius) for p in points]
            last,first = None,None
            for i,(a,b) in enumerate(zip(points,points[1:])):
                if np.linalg.norm(b-a) < 1e-8:
                    continue
                segments += 1
                origins,destinations = candidates[i],candidates[i+1]
                if closed and i==len(points)-2 and first is not None:
                    destinations = [(n,d) for n,d in destinations if n==first]
                preferred = [(n,d) for n,d in origins if n==last]
                result = self.route_segment(a,b,preferred or origins,destinations)
                if result is None and preferred:
                    result = self.route_segment(a,b,origins,destinations)
                if result is None:
                    gaps += 1
                    last = None
                    continue
                origin,dest,geometries,length = result
                if last is not None and origin!=last:
                    gaps += 1
                if i==0:
                    first = origin
                last = dest
                lines.extend(geometries)
                total += length
        return RouteResult(lines,total,gaps,segments)
