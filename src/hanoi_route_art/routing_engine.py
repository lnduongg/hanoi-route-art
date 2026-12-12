"""Reusable routing with lazy edge costs for larger maps."""
from math import hypot
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree


def create_snap_graph(graph, avoid_dead_ends=True):
    if not avoid_dead_ends:
        return graph
    simple = nx.Graph()
    simple.add_nodes_from(graph)
    simple.add_edges_from((u,v) for u,v in graph.edges() if u != v)
    core = nx.k_core(simple,k=2)
    if not core:
        return graph
    print(f"[SNAP] {len(core):,}/{len(graph):,} nodes in 2-core")
    return graph.subgraph(core.nodes)


def segment_costs(sample_x, sample_y, lengths, start, end, tolerance):
    dx,dy = end-start
    denom = dx*dx+dy*dy
    px,py = sample_x-start[0],sample_y-start[1]
    if denom > 0:
        t = np.clip((px*dx+py*dy)/denom,0.,1.)
        distances = np.hypot(px-t*dx,py-t*dy)
    else:
        distances = np.hypot(px,py)
    return lengths*(1.+(distances.mean(axis=1)/tolerance)**2)


class FastContourRouter:
    def __init__(self, graph, edges, preset):
        if not graph.is_multigraph() or not graph.is_directed():
            raise TypeError("Expected a directed MultiDiGraph")
        self.graph,self.preset = graph,preset
        self.lengths = edges["length"].to_numpy(dtype=float)
        self.geometries = edges.geometry.tolist()
        if not np.isfinite(self.lengths).all() or (self.lengths < 0).any():
            raise ValueError("Invalid road lengths")
        for i,(u,v,key) in enumerate(edges.index):
            graph.edges[u,v,key]["_fast_row"] = i
        samples = []
        for fraction in (0.1,0.3,0.5,0.7,0.9):
            s = edges.geometry.interpolate(fraction,normalized=True)
            samples.append(np.column_stack((s.x,s.y)))
        self.samples = np.stack(samples,axis=1)
        if not np.isfinite(self.samples).all():
            raise ValueError("Invalid road samples")
        if not preset.lazy_costs:
            self.sample_x = np.ascontiguousarray(self.samples[:,:,0])
            self.sample_y = np.ascontiguousarray(self.samples[:,:,1])
        snap = create_snap_graph(graph,preset.avoid_dead_ends)
        self.snap_nodes = list(snap.nodes)
        self.snap_tree = cKDTree([(graph.nodes[n]["x"],graph.nodes[n]["y"]) for n in self.snap_nodes])

    def _cost_function(self,start,end):
        if not self.preset.lazy_costs:
            costs = segment_costs(self.sample_x,self.sample_y,self.lengths,start,end,self.preset.tolerance_m)
            return lambda row: float(costs[row])
        cache = {}
        sx,sy = map(float,start)
        dx,dy = map(float,end-start)
        denom = dx*dx+dy*dy
        tolerance = self.preset.tolerance_m
        def cost(row):
            if row not in cache:
                total = 0.
                for x,y in self.samples[row]:
                    px,py = float(x)-sx,float(y)-sy
                    t = max(0.,min(1.,(px*dx+py*dy)/denom)) if denom else 0.
                    total += hypot(px-t*dx,py-t*dy)
                cache[row] = float(self.lengths[row])*(1.+(total/5/tolerance)**2)
            return cache[row]
        return cost

    @staticmethod
    def best_row(parallel_edges,cost):
        return min((data["_fast_row"] for data in parallel_edges.values()),key=cost)

    def snap_runs(self,waypoints,closed):
        distances,indexes = self.snap_tree.query(waypoints)
        nodes = [self.snap_nodes[i] for i in indexes]
        if self.preset.max_snap_m is None:
            return [(waypoints,nodes,closed)],0
        valid = distances <= self.preset.max_snap_m
        if valid.all():
            return [(waypoints,nodes,closed)],0
        if closed:
            points,ids,ok = waypoints[:-1],nodes[:-1],valid[:-1]
            cut = int(np.flatnonzero(~ok)[0])
            order = list(range(cut+1,len(ok)))+list(range(cut+1))
            waypoints = points[order]
            nodes = [ids[i] for i in order]
            valid = ok[order]
        runs,start = [],0
        for i,keep in enumerate(np.r_[valid,False]):
            if not keep:
                if i-start >= 2:
                    runs.append((waypoints[start:i],nodes[start:i],False))
                start = i+1
        return runs,int((~valid).sum())

    def route(self,waypoints,nodes,expect_closed):
        if len(nodes)<2:
            return [],[],0.
        full,geometries,length = [nodes[0]],[],0.
        for i,(origin,destination) in enumerate(zip(nodes,nodes[1:])):
            if origin==destination:
                continue
            cost = self._cost_function(waypoints[i],waypoints[i+1])
            def weight(u,v,parallel_edges):
                return cost(self.best_row(parallel_edges,cost))
            _,segment = nx.bidirectional_dijkstra(self.graph,origin,destination,weight=weight)
            if full[-1]!=segment[0]:
                raise RuntimeError("Disconnected route")
            for u,v in zip(segment,segment[1:]):
                row = self.best_row(self.graph[u][v],cost)
                geometries.append(self.geometries[row])
                length += float(self.lengths[row])
            full.extend(segment[1:])
        if len(full)<2:
            return [],[],0.
        if not all(self.graph.has_edge(u,v) for u,v in zip(full,full[1:])):
            raise RuntimeError("Route continuity check failed")
        if expect_closed and full[0]!=full[-1]:
            raise RuntimeError("Contour closure check failed")
        return full,geometries,length
