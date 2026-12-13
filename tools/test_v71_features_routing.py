"""Offline tests of V7.1 geometry, topology and bounded detail routing."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from v70_features import Feature, WIDTH
from v71_features_routing import (world, pixels, raster, valid_chain, local_segment,
    stroke_chain, particle_chain, route_details, edge_keys)


def road_graph(xy, edges):
    xy=np.asarray(xy,float)
    adj=[[] for _ in xy]
    for u,v in edges:
        adj[u].append((v,float(np.linalg.norm(xy[u]-xy[v]))))
    return SimpleNamespace(xy=xy,adj=adj,tree=cKDTree(xy))


def feature(kind,p,closed=False,component=1):
    return Feature(kind,np.asarray(p,float),closed,component)


class V71Tests(unittest.TestCase):
    def test_camera_roundtrip(self):
        cam=(580000.,2320000.,6500.,-15.)
        f=feature("thin",[(10,20),(300,150),(479,359)])
        np.testing.assert_allclose(pixels(world(f.normalized(),cam),cam),f.points,atol=1e-8)

    def test_particle_only_real_directed_edge(self):
        r=road_graph([(0,0),(1,0),(2,0),(3,0)],[(0,1),(1,2),(2,3)])
        ch=particle_chain(r,np.array([[1.5,0.]]),1.)
        self.assertIsNotNone(ch)
        self.assertTrue(valid_chain(r,ch))
        self.assertFalse(valid_chain(r,ch[::-1]))

    def test_no_road_means_unmatched(self):
        r=road_graph([(0,0),(1,0)],[(0,1)])
        self.assertIsNone(particle_chain(r,np.array([[100.,100.]]),1.))

    def test_stroke_directed_reverse(self):
        r=road_graph([(i,0) for i in range(21)],[(i+1,i) for i in range(20)])
        ch,n=stroke_chain(r,np.array([[0.,0.],[20.,0.]]),False,1.,600)
        self.assertIsNotNone(ch)
        self.assertTrue(valid_chain(r,ch))
        self.assertGreater(ch[0],ch[-1])
        self.assertLessEqual(n,600)

    def test_search_budget_no_invented_connector(self):
        r=road_graph([(0,0),(1,0),(2,0),(3,0)],[(0,1),(2,3)])
        chain,n=local_segment(r,0,[3],r.xy[0],r.xy[3],1.,2)
        self.assertIsNone(chain)
        self.assertLessEqual(n,2)
        self.assertFalse(valid_chain(r,[0,1,2,3]))

    def test_closed_chain_guard(self):
        r=road_graph([(0,0),(1,0),(1,1)],[(0,1),(1,2),(2,0)])
        self.assertTrue(valid_chain(r,[0,1,2,0],True))
        self.assertFalse(valid_chain(r,[0,1,2],True))

    def test_shared_and_budget_accounting(self):
        r=road_graph([(0,0),(1,0)],[(0,1)])
        cam=(0.,0.,float(WIDTH),0.)
        fs=[feature("particle",[(240,179.5)],component=i) for i in range(3)]
        paths,kinds,keys,m=route_details(r,fs,cam,occupied={(0,1)},max_particles=2)
        self.assertEqual(len(paths),0)
        self.assertEqual(len(kinds["particle"]),2)
        self.assertEqual(len(keys),0)
        self.assertEqual(m["particle_shared"],2)
        self.assertEqual(m["particle_budget_skipped"],1)
        self.assertEqual(m["particle_targets"],m["particle_attempted"]+m["particle_budget_skipped"])

    def test_new_particles_not_drawn_twice(self):
        r=road_graph([(0,0),(1,0)],[(0,1)])
        cam=(0.,0.,float(WIDTH),0.)
        fs=[feature("particle",[(240,179.5)],component=i) for i in range(2)]
        paths,_,keys,m=route_details(r,fs,cam)
        self.assertEqual(len(paths),1)
        self.assertEqual(keys,{(0,1)})
        self.assertEqual((m["particle_matched"],m["particle_shared"]),(1,1))
        self.assertAlmostEqual(m["detail_length_m"],1.)

    def test_raster_does_not_join_paths(self):
        cam=(0.,0.,float(WIDTH),0.)
        paths=[np.array([[-30.,0.],[-25.,0.]]),np.array([[25.,0.],[30.,0.]])]
        a=raster(paths,cam)
        self.assertTrue(a.any())
        self.assertEqual(int(a[:,230:250].sum()),0)


if __name__=="__main__":
    unittest.main()
