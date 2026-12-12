"""Continuity-first routing on subdivided, directed OSM road geometries."""
from dataclasses import dataclass
from math import ceil
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import substring
from shapely.prepared import prep


@dataclass
class ContinuousResult:
    lines: list
    length: float
    gaps: int
    segments: int


def subdivide(graph, edges, step):
    """Split long edges without adding intersections or off-road geometry."""
    if step <= 0:
        raise ValueError("Subdivision spacing must be positive")
    out = nx.MultiDiGraph()
    out.add_nodes_from((n, {"x": d["x"], "y": d["y"]}) for n, d in graph.nodes(data=True))
    # Reverse copies of exactly the same road share intermediate nodes.
    shared = {}
    for (u, v, key), row in edges.iterrows():
        line = row.geometry
        if line.geom_type != "LineString" or line.length <= 0:
            continue
        coords = tuple(tuple(c[:2]) for c in line.coords)
        a = np.array([graph.nodes[u]["x"], graph.nodes[u]["y"]])
        if np.linalg.norm(np.asarray(coords[-1])-a) < np.linalg.norm(np.asarray(coords[0])-a):
            coords = coords[::-1]
        line = LineString(coords)
        forward = (u, v, coords)
        reverse = (v, u, coords[::-1])
        if forward in shared:
            nodes, parts = shared[forward]
        elif reverse in shared:
            old_nodes, old_parts = shared[reverse]
            nodes = old_nodes[::-1]
            parts = [LineString(list(p.coords)[::-1]) for p in old_parts[::-1]]
        else:
            count = max(1, ceil(line.length / step))
            nodes = [u]
            for i in range(1, count):
                p = line.interpolate(i/count, normalized=True)
                n = ("road", len(shared), i)
                out.add_node(n, x=p.x, y=p.y)
                nodes.append(n)
            nodes.append(v)
            parts = [substring(line, i/count, (i+1)/count, normalized=True) for i in range(count)]
            shared[forward] = (nodes, parts)
        for a, b, part in zip(nodes, nodes[1:], parts):
            out.add_edge(a, b, geometry=part, length=part.length)
    if not out.number_of_edges():
        raise ValueError("No routable line geometry")
    return out


class ContinuousRouter:
    def __init__(self, graph, edges, preset):
        self.spacing = float(preset.spacing_m)
        self.graph = subdivide(graph, edges, max(5., self.spacing * .45))
        self.nodes = [n for n in self.graph if self.graph.degree(n)]
        self.xy = {n: np.array([self.graph.nodes[n]["x"], self.graph.nodes[n]["y"]]) for n in self.nodes}
        self.tree = cKDTree([self.xy[n] for n in self.nodes])

    def candidates(self, p, radius, k=5):
        ds, ids = self.tree.query(p, k=min(k,len(self.nodes)))
        return [(self.nodes[int(i)],float(d)) for d,i in zip(np.atleast_1d(ds),np.atleast_1d(ids)) if d<=radius]

    def connect(self, target, origins, destinations, factor):
        """Find a bounded real-road path, keeping the preceding endpoint when possible."""
        radius = self.spacing * factor
        corridor = prep(target.buffer(radius))
        budget = max(target.length*2.6, target.length + 1.5*radius)
        cache = {}
        def best_edge(u,v,parallel):
            pair = (u,v)
            if pair not in cache:
                candidates = []
                for data in parallel.values():
                    geom = data["geometry"]
                    if corridor.covers(geom):
                        distance = target.distance(geom.interpolate(.5, normalized=True))
                        candidates.append((data["length"]*(1.+2*(distance/radius)**2),data))
                cache[pair] = min(candidates,key=lambda x:x[0]) if candidates else (None,None)
            return cache[pair]
        def weight(u,v,parallel):
            return best_edge(u,v,parallel)[0]
        best = None
        for origin, snap_a in origins:
            distances, paths = nx.single_source_dijkstra(self.graph,origin,cutoff=budget*3.,weight=weight)
            for dest,snap_b in destinations:
                if dest not in paths or origin==dest:
                    continue
                path = paths[dest]
                data = [best_edge(u,v,self.graph[u][v])[1] for u,v in zip(path,path[1:])]
                length = sum(e["length"] for e in data)
                if length>budget:
                    continue
                score = distances[dest] + 2*(snap_a+snap_b) + max(0.,target.length-length)
                if best is None or score<best[0]:
                    best=(score,origin,dest,[e["geometry"] for e in data],length)
        return None if best is None else best[1:]

    def route_paths(self, targets):
        from .contour_engine import resample_contour
        lines,total,gaps,segments = [],0.,0,0
        for points,closed in targets:
            points = resample_contour(points,self.spacing)
            if len(points)<2:
                continue
            segments += len(points)-1
            candidates = [self.candidates(p,self.spacing*2.3) for p in points]
            i,last,first = 0,None,None
            while i<len(points)-1:
                origins = [(last,float(np.linalg.norm(self.xy[last]-points[i])))] if last is not None else candidates[i][:2]
                result = None
                end_index = i+1
                # First try a tight link, then a wider corridor, then bridge up to
                # three waypoint intervals along the ORIGINAL contour polyline.
                for hop,factor in ((1,.85),(1,1.6),(2,1.8),(3,2.2)):
                    j = min(i+hop,len(points)-1)
                    dests = candidates[j]
                    if closed and j==len(points)-1 and first is not None:
                        dests = [(first,float(np.linalg.norm(self.xy[first]-points[j])))]
                    target = LineString(points[i:j+1])
                    if target.length<=1e-8 or not origins or not dests:
                        continue
                    result = self.connect(target,origins,dests,factor)
                    if result is not None:
                        end_index=j
                        break
                if result is None:
                    gaps += 1
                    last = None
                    i += 1
                    continue
                origin,last,parts,length = result
                if i==0:
                    first=origin
                lines.extend(parts)
                total+=length
                i=end_index
        return ContinuousResult(lines,total,gaps,segments)
