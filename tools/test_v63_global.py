import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
from v63_global import GlobalRoads, GlobalPlanner, global_screen
from v62_video import passes, measure


class GlobalTests(unittest.TestCase):
    def test_directed_curved_edges_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'roads.graphml'; cache=Path(tmp)/'cache'
            g=nx.MultiDiGraph(crs='EPSG:32648')
            for i,(x,y) in enumerate([(500000.,2300000.),(500200.,2300000.),(500400.,2300000.)]): g.add_node(str(i),x=x,y=y)
            g.add_edge('0','1',geometry='LINESTRING (500000 2300000, 500100 2300080, 500200 2300000)',name='Road A',highway='residential')
            g.add_edge('1','0',geometry='LINESTRING (500200 2300000, 500100 2300080, 500000 2300000)')
            g.add_edge('1','2')
            nx.write_graphml(g,p); r=GlobalRoads(p,cache,spacing=25.,resolution=5.)
            self.assertGreater(len(r.xy),3); self.assertEqual(len(r.names),1)
            self.assertTrue(np.any(np.isclose(r.xy[:,1],2300080.)))
            self.assertEqual(len(list(cache.glob('*.npz'))),1)
            from scipy.sparse.csgraph import dijkstra
            self.assertTrue(np.isfinite(dijkstra(r.matrix,directed=True,indices=0)[2]))
            self.assertFalse(np.isfinite(dijkstra(r.matrix,directed=True,indices=2)[0]))
            with patch('v63_global.build_index',side_effect=AssertionError('unexpected rebuild')):
                r2=GlobalRoads(p,cache,spacing=25.,resolution=5.)
            np.testing.assert_array_equal(r.xy,r2.xy); self.assertEqual((r.matrix!=r2.matrix).nnz,0)

    def test_search_finds_remote_shape_at_small_scale(self):
        # City extent is deliberately much larger than the target window.
        center=np.array([15000.,4000.]); shape=np.array([[-.4,-.3],[.4,-.3],[.4,.3],[-.4,.3],[-.4,-.3]])
        from scipy.spatial import cKDTree
        from v6_shape_lab import sample
        tree=cKDTree(sample(shape*2000+center,10.))
        roads=SimpleNamespace(lo=np.array([0.,0.]),hi=np.array([20000.,20000.]),distances=lambda p:tree.query(p)[0])
        cams=global_screen(roads,[(shape,True)],6,[2000.,4000.],[-15.,0.,15.])
        self.assertTrue(cams); self.assertLess(np.linalg.norm(np.array(cams[0][:2])-center),300.)
        self.assertLess(abs(cams[0][2]-2000.),350.)

    def test_previous_accepted_camera_skips_global_search(self):
        frames={0:[(np.array([[0.,0.],[.1,0.]]),False)],1:[]}; c=(0,(10.,10.,3000.,0.))
        p=GlobalPlanner([('Full Hanoi',object())],frames,passes,scales=[3000.],angles=[0.])
        p.get=lambda cam,i,fast=False:(dict(contours=int(bool(frames[i])),coverage=.95,precision=.9,fine_f1=.8,score=.9),[],set())
        with patch('v63_global.global_screen',side_effect=AssertionError('unexpected global search')):
            self.assertEqual(p.plan(0,2,c),[(0,2,c,True,0)])


if __name__=='__main__': unittest.main()
