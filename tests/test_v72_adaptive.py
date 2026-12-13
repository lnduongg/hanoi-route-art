"""Synthetic directed-road checks for the V7.2 experiment."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import v72_adaptive as v
from v70_features import Feature
from v71_features_routing import route_details, valid_chain

class Roads:
    def __init__(self):
        self.xy=np.array([[0.,0.],[1.,0.],[2.,0.],[0.,1.]])
        self.adj=[[(1,1.),(3,1.)],[(2,1.)],[],[]]
        self.tree=cKDTree(self.xy)

class V72Tests(unittest.TestCase):
    def setUp(self):
        self.roads=Roads()
        self.cam=(0.,0.,480.,0.)
        self.f=Feature("particle",np.array([[239.5,179.5]]),False,1)
        self.args=SimpleNamespace(recovery_budget=8,stroke_budget=60,guard_slack=.005)

    def test_v71_first_pass_identical(self):
        old=route_details(self.roads,[self.f],self.cam)
        new=v.collect_details(self.roads,[self.f],self.cam)
        self.assertEqual(old[2],new[2])
        self.assertEqual({k:x for k,x in old[3].items() if k!="detail_seconds"},
                         {k:x for k,x in new[3].items() if k!="detail_seconds"})

    def test_recover_without_fake_edges(self):
        with patch.object(v,"particle_chain",return_value=None):
            old=v.collect_details(self.roads,[self.f],self.cam)
        self.assertEqual(old[3]["particle_unmatched"],1)
        new,diag=v.recover_details(self.roads,[self.f],self.cam,set(),old,[],self.args)
        self.assertEqual(diag["recovery_accepted"],1)
        self.assertEqual(new[3]["particle_matched"],1)
        self.assertEqual(new[3]["particle_unmatched"],0)
        self.assertEqual(old[3]["particle_unmatched"],1)
        for _,chain,_ in new[5]:
            self.assertTrue(valid_chain(self.roads,chain))

    def test_directed_and_overlap(self):
        q=v.world(self.f.normalized(),self.cam)
        self.assertIsNone(v.eligible(self.roads,[2,1],self.f,q,1.,set()))
        self.assertIsNone(v.eligible(self.roads,[0,1,2],self.f,q,1.,{(0,1)}))
        self.assertIsNotNone(v.eligible(self.roads,[0,1],self.f,q,1.,{(0,1)}))

    def test_tracking_ambiguous_and_age(self):
        old=[(self.f,(0,1),0)]
        self.assertEqual(v.tracked_chain(self.f,[self.f],old),((0,1),1))
        other=Feature("particle",self.f.points.copy(),False,2)
        self.assertIsNone(v.tracked_chain(self.f,[self.f,other],old))
        self.assertIsNone(v.tracked_chain(self.f,[self.f],[(self.f,(0,1),2)]))

    def test_guard_rejects_regression(self):
        a=dict(blank=0,thin_matches=2,particle_matches=4,all_f1_4=.85,
               silhouette_f1_4=.90,all_precision_4=.80)
        self.assertFalse(v.guard(a,dict(a,all_f1_4=.8499)))
        self.assertFalse(v.guard(a,dict(a,particle_matches=3)))
        self.assertFalse(v.guard(a,dict(a,blank=1)))
        self.assertTrue(v.guard(a,dict(a,all_f1_4=.86,particle_matches=5)))

    def test_group_sampling_keeps_types(self):
        thin=Feature("thin",np.array([[10.,10.],[40.,10.]]),False,2)
        groups=v.sample_groups({0:[self.f,thin],1:[thin]},0,2,2)
        self.assertEqual(set(groups),{"particle","thin"})
        self.assertLessEqual(len(groups["thin"]),128)

if __name__=="__main__":
    unittest.main()
