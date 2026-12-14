"""Synthetic tests for V7.6; no Hanoi graph or video required."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
from v76_planner import topology_support, ProgressiveSelector, probe_ids
from v76_geometry import local_repair
from v76_compare import delta_metric
from v71_features_routing import valid_chain


def graph(xy,edges):
    xy=np.asarray(xy,float); adj=[[] for _ in xy]
    for u,v in edges:
        adj[u].append((v,float(np.linalg.norm(xy[v]-xy[u]))))
    return SimpleNamespace(xy=xy,adj=adj,tree=cKDTree(xy))


class V76Tests(unittest.TestCase):
    def test_topology_discriminates_disconnected_geometry(self):
        xy=np.column_stack((np.arange(24),np.zeros(24)))
        joined=graph(xy,[(i,i+1) for i in range(23)])
        disconnected=graph(xy,[])
        target=xy[[0,-1]]
        a,n=topology_support(joined,target,False,1.,windows=4,budget=40)
        b,m=topology_support(disconnected,target,False,1.,windows=4,budget=40)
        self.assertGreater(a,.75)
        self.assertEqual(b,0.)
        self.assertLessEqual(n,4*2*40)
        self.assertLessEqual(m,4*2*40)

    def test_repair_keeps_directed_road_edges(self):
        roads=graph([(0,0),(1,0),(2,0),(3,2),(4,2),(5,0),(6,0),(7,0),(8,0),(3,0),(4,0)],
                    [(i,i+1) for i in range(8)]+[(2,9),(9,10),(10,5)])
        trace=SimpleNamespace(full=True,closed=False,chains=[list(range(9))],
                              target=np.array([[0.,0.],[8.,0.]]))
        chains,used=local_repair(roads,trace,1.,400)
        self.assertTrue(chains)
        self.assertTrue(valid_chain(roads,chains[0],False))
        self.assertIn(9,chains[0])
        self.assertIn(10,chains[0])
        self.assertLessEqual(used,400)
        self.assertEqual(chains[0][0],0)
        self.assertEqual(chains[0][-1],8)

    def test_raster_score_overrides_geometry_rank(self):
        cams=[(0.,0.,10.,0.),(5.,0.,10.,0.)]
        f=SimpleNamespace(kind="silhouette",closed=False,
                          normalized=lambda:np.array([[0.,0.],[.1,.1]]))
        planner=SimpleNamespace(frames={i:[(f.normalized(),False)] for i in range(8)},
                                regions=[("test",object())],samples=5,top=8,
                                scales=[10.],angles=[0.],min_block=4,
                                get=lambda cam,i:({},[],set()),gate=lambda m:True)
        args=SimpleNamespace(distance_only=False,topology_windows=4,topology_budget=40,
                             camera_probe_limit=5,camera_finalists=2,camera_probe_frames=3)
        with patch("v76_planner.shortlist",return_value=cams),              patch("v76_planner.topology_support",return_value=(1.,0)),              patch("v76_planner.raster_quality",side_effect=lambda p,fs,c,i:
                   (.9,.9,.9,True) if c[1]==cams[1] else (.6,.6,.6,True)):
            selector=ProgressiveSelector(planner,{i:[f] for i in range(8)},args)
            result=selector.select(0,8)
        self.assertEqual(result[0][2],(0,cams[1]))
        self.assertEqual(result[0][:2],(0,8))
        self.assertEqual(selector.diagnostics[0]["stage2_count"],2)

    def test_delta_counts_regression_even_if_blank(self):
        a=[{"f":"0.5"},{"f":"0.8"},{"f":""},{"f":""}]
        b=[{"f":"0.6"},{"f":"0.7"},{"f":"0"},{"f":""}]
        out=delta_metric(a,b,"f")
        self.assertEqual((out["improved"],out["regressed"],out["frames"]),(1,2,3))

    def test_probe_ids(self):
        self.assertEqual(probe_ids(0,48,3),[0,24,47])
        self.assertEqual(probe_ids(2,3,5),[2])


if __name__=="__main__":
    unittest.main()
