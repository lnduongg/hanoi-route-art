"""V7.3 synthetic topology and fallback invariants; no city-quality claim."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from v71_features_routing import edge_keys, valid_chain
from v73_geometry import (segment_options, layered_paths, closing_options,
                          fidelity_guard, temporal_guard, details_still_drawn)


def graph(points,edges):
    xy=np.asarray(points,dtype=float)
    adj=[[] for _ in xy]
    for u,v in edges:
        adj[u].append((v,float(np.linalg.norm(xy[u]-xy[v]))))
    return SimpleNamespace(xy=xy,adj=adj,tree=cKDTree(xy))


def score(value=.9):
    return dict(blank=0,thin_matches=1,particle_matches=1,
                all_f1_2=value,all_f1_4=value,
                silhouette_f1_2=value,silhouette_f1_4=value)


class GeometryTests(unittest.TestCase):
    def test_multitarget_and_direction(self):
        roads=graph([(0,0),(4,0),(8,0)],[(0,1),(1,2)])
        found,n=segment_options(roads,0,[1,2],roads.xy[0],roads.xy[2],1.,50)
        self.assertEqual(found[2][1],(0,1,2))
        self.assertIn(1,found)
        self.assertLessEqual(n,50)
        rev,_=segment_options(roads,2,[0],roads.xy[2],roads.xy[0],1.,50)
        self.assertNotIn(0,rev)

    def test_budget(self):
        roads=graph([(0,0),(4,0),(8,0)],[(0,1),(1,2)])
        found,n=segment_options(roads,0,[2],roads.xy[0],roads.xy[2],1.,1)
        self.assertFalse(found)
        self.assertLessEqual(n,1)
        _,n=layered_paths(roads,roads.xy,False,1.,3)
        self.assertLessEqual(n,3)

    def test_layered_avoids_greedy_dead_end(self):
        roads=graph([(0,0),(4,0),(4,1),(8,0)],[(0,1),(0,2),(2,3)])
        paths,n=layered_paths(roads,roads.xy[[0,1,3]],False,1.,500)
        self.assertIn([0,2,3],paths)
        self.assertLessEqual(n,500)
        self.assertTrue(all(valid_chain(roads,p) for p in paths))

    def test_closed_cycle_and_no_shortcut(self):
        roads=graph([(0,0),(4,0),(4,4),(0,4)],[(0,1),(1,2),(2,3),(3,0)])
        target=roads.xy[[0,1,2,3,0]]
        paths,n=layered_paths(roads,target,True,1.,1000)
        self.assertTrue(paths)
        self.assertTrue(all(valid_chain(roads,p,True) for p in paths))
        self.assertTrue(all(len(edge_keys(p))==len(p)-1 for p in paths))
        self.assertLessEqual(n,1000)
        broken=graph(roads.xy,[(0,1),(1,2),(2,3)])
        paths,_=layered_paths(broken,target,True,1.,1000)
        self.assertFalse(paths)

    def test_closure_real_edge_only(self):
        roads=graph([(0,0),(4,0),(4,4),(0,4)],[(0,1),(1,2),(2,3),(3,0)])
        trace=SimpleNamespace(full=False,closed=True,chains=[[0,1,2,3]])
        paths,n=closing_options(roads,trace,1.,100)
        self.assertEqual(paths,[[0,1,2,3,0]])
        self.assertLessEqual(n,100)
        broken=graph(roads.xy,[(0,1),(1,2),(2,3)])
        self.assertFalse(closing_options(broken,trace,1.,100)[0])

    def test_guard_fine_loss(self):
        old=score(); new=dict(old,all_f1_2=.899)
        self.assertFalse(fidelity_guard(old,new,.005))
        self.assertTrue(fidelity_guard(old,dict(old,all_f1_2=.91),.005))
        self.assertFalse(fidelity_guard(old,dict(old,particle_matches=0),.005))
        self.assertFalse(fidelity_guard(old,dict(old,blank=1),.005))

    def test_temporal_guard(self):
        self.assertFalse(temporal_guard({(0,1)},{(2,3)},{(0,1)}))
        self.assertTrue(temporal_guard({(0,1)},{(2,3)},None))

    def test_shared_detail_backing(self):
        details=([],{},set(),{},[],[(object(),(0,1),0)])
        self.assertTrue(details_still_drawn(({},[],{(0,1)}),details))
        self.assertFalse(details_still_drawn(({},[],set()),details))


if __name__=="__main__":
    unittest.main()
