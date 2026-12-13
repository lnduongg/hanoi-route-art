"""Synthetic tests for directed edge-first geometry and bounded search."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from v74_edge_match import EdgeGeometryIndex, edge_paths
from v71_features_routing import edge_keys, valid_chain


class Roads:
    def __init__(self, xy, edges):
        self.xy=np.asarray(xy,float)
        self.adj=[[] for _ in xy]
        for u,v in edges:
            self.adj[u].append((v,float(np.linalg.norm(self.xy[u]-self.xy[v]))))
        self.edges=np.array(sorted({tuple(sorted(e)) for e in edges}),dtype=int)
        self.tree=cKDTree(self.xy)


class EdgeFirstTests(unittest.TestCase):
    def test_open_and_reverse(self):
        xy=[(i,0) for i in range(9)]
        for edges in ([(i,i+1) for i in range(8)],[(i+1,i) for i in range(8)]):
            r=Roads(xy,edges)
            paths,n=edge_paths(r,np.array(xy),False,1.,1000)
            self.assertTrue(paths)
            self.assertLessEqual(n,1000)
            self.assertTrue(all(valid_chain(r,p) for p in paths))
            self.assertTrue(any(len(p)>=7 for p in paths))

    def test_closed_square(self):
        xy=[(0,0),(1,0),(2,0),(3,0),(4,0),(4,1),(4,2),(4,3),
            (4,4),(3,4),(2,4),(1,4),(0,4),(0,3),(0,2),(0,1)]
        r=Roads(xy,[(i,(i+1)%len(xy)) for i in range(len(xy))])
        paths,n=edge_paths(r,np.array(xy),True,1.,3000)
        self.assertTrue(paths)
        for p in paths:
            self.assertTrue(valid_chain(r,p,True))
            self.assertEqual(len(edge_keys(p)),len(p)-1)
        self.assertLessEqual(n,3000)

    def test_disconnected_and_budget(self):
        xy=[(i,0) for i in range(12)]
        r=Roads(xy,[(i,i+1) for i in range(11) if i!=5])
        p,n=edge_paths(r,np.array(xy),False,1.,1000)
        self.assertFalse(p)
        self.assertLessEqual(n,1000)
        p,n=edge_paths(r,np.array(xy),False,1.,1)
        self.assertLessEqual(n,1)

    def test_orientation_proxy(self):
        r=Roads([(0,0),(1,0),(2,0)],[(0,1),(1,2)])
        index=EdgeGeometryIndex(r)
        d,a=index.support([[.5,0],[.5,0]],[[1,0],[0,1]],1.)
        self.assertTrue(np.allclose(d,0))
        self.assertTrue(np.allclose(a,[1,0]))

    def test_no_shortcut_closed(self):
        xy=[(0,0),(1,0),(2,0),(3,0),(4,0),(4,1),(4,2),(4,3),
            (4,4),(3,4),(2,4),(1,4),(0,4),(0,3),(0,2),(0,1)]
        edges=[(i,(i+1)%len(xy)) for i in range(len(xy))]
        edges += [(0,8),(8,0)]
        r=Roads(xy,edges)
        paths,n=edge_paths(r,np.array(xy),True,1.,3000)
        self.assertTrue(paths)
        self.assertTrue(all((0,8) not in edge_keys(p) for p in paths))


if __name__=="__main__":
    unittest.main()
