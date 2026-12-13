"""Synthetic directed-road tests for V6.8 (no downloaded map required)."""
import sys
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import v68_selective as v68


def road(xy, edges):
    points = np.array(xy, dtype=float)
    adj = [[] for _ in points]
    for u, v in edges:
        adj[u].append((v, float(np.linalg.norm(points[u]-points[v]))))
    return SimpleNamespace(xy=points, adj=adj, tree=cKDTree(points))


def counters():
    return dict.fromkeys(v68.COUNTERS, 0)


def graph_search(roads, sources, targets, a, b, tol):
    """Tiny BFS test double: only use existing directed edges."""
    result = {}
    for u in sources:
        queue = deque([[u]])
        seen = {u}
        row = {}
        while queue:
            path = queue.popleft()
            if path[-1] in targets:
                row[path[-1]] = (float(len(path)-1), path)
            for v, _ in roads.adj[path[-1]]:
                if v not in seen:
                    seen.add(v)
                    queue.append(path+[v])
        result[u] = row
    return result


class SelectiveTests(unittest.TestCase):
    def test_directed_open_walk(self):
        r = road([(0,0), (10,0), (20,0)], [(0,1),(1,2)])
        c = counters()
        path = v68.solve_layers(r,r.xy,[[0],[1],[2]],False,12.,graph_search,c)
        self.assertEqual(path,[0,1,2])
        self.assertEqual(c['dp_segments'],2)
        self.assertEqual(v68.endpoint_error(r,r.xy,path),0.)

    def test_reverse_cannot_invent_edges(self):
        r = road([(0,0), (10,0), (20,0)], [(0,1),(1,2)])
        c = counters()
        path = v68.solve_layers(r,r.xy[::-1],[[2],[1],[0]],False,12.,graph_search,c)
        self.assertIsNone(path)
        self.assertEqual(c['dp_segments'],1)
        self.assertEqual(c['dp_early_exits'],1)

    def test_closed_walk_returns_to_same_start(self):
        r = road([(0,0),(10,0),(10,10),(0,10)],[(0,1),(1,2),(2,3),(3,0)])
        anchors = r.xy[[0,1,2,3,0]]
        path = v68.solve_layers(r,anchors,[[0],[1],[2],[3],[0]],
                                True,12.,graph_search,counters())
        self.assertEqual(path,[0,1,2,3,0])

    def test_only_reachable_sources_are_searched(self):
        r = road([(0,0),(10,0),(10,5),(20,0)],[(0,1),(1,3),(2,3)])
        seen = []
        def search(roads,sources,targets,a,b,tol):
            seen.append(list(sources))
            return graph_search(roads,sources,targets,a,b,tol)
        path = v68.solve_layers(r,r.xy[[0,1,3]],[[0],[1,2],[3]],
                                False,12.,search,counters())
        self.assertEqual(path,[0,1,3])
        self.assertEqual(seen,[[0],[1]])

    def test_recovery_endpoints_and_orientation(self):
        r = road([(0,0),(10,0),(20,0),(100,0)],[(0,1),(1,2),(2,3)])
        target = r.xy[:3]
        self.assertEqual(v68.endpoint_error(r,target,[2,1,0]),0.)
        self.assertEqual(v68.endpoint_error(r,target,[0,1,2,3]),80.)

    def test_endpoint_layer_rejects_far_roads(self):
        r = road([(0,0),(10,0),(20,0)],[(0,1),(1,2)])
        layers = v68.node_layers(r,np.array([[100.,0.],[20.,0.]]),
                                 12.,False,recover=True)
        self.assertEqual(layers,[])

    def test_risk_prioritizes_missing_contour(self):
        full = SimpleNamespace(full=True,stats=(np.array([1.]),np.array([1.]),10.,0.),
                               target=np.zeros((5,2)))
        partial = SimpleNamespace(full=False,stats=full.stats,target=full.target)
        self.assertGreater(v68.risk(partial,12.),v68.risk(full,12.))


if __name__ == '__main__':
    unittest.main()
