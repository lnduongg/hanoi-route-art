"""Synthetic regression tests for V6.7 shape refinement."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from v6_shape_lab import sample
from v62_video import measure
from v64_temporal import Trace, trace_quality
from v66_search import CertifiedSearch
from v67_quality import (adaptive_anchors, direction_cost, adaptive_route,
    valid_chain, candidate_trace, clean_loops, frame_metrics, frame_guard,
    QualityPlanner)
import v65_motion as motion


def roads(xy,edges):
    xy=np.asarray(xy,float); adj=[[] for _ in xy]
    for u,v in edges:
        adj[u].append((v,float(np.linalg.norm(xy[u]-xy[v]))))
    u,v=np.array(edges).T
    matrix=csr_matrix((np.linalg.norm(xy[u]-xy[v],axis=1),(u,v)),
                      shape=(len(xy),len(xy)))
    return SimpleNamespace(xy=xy,adj=adj,tree=cKDTree(xy),matrix=matrix)


def trace(r,chain,target,tol,closed=False,full=True):
    chains=[chain] if chain else []
    s=measure(r,chains,target,tol)
    return Trace(target,closed,chains,s,s,full,target,0)


class V67Tests(unittest.TestCase):
    def test_preserve_corner_and_closed_anchors(self):
        p=np.array([(0,0),(40,0),(40,40),(0,40),(0,0)],float)
        a=adaptive_anchors(p,True,10.)
        np.testing.assert_array_equal(a[0],a[-1])
        self.assertTrue(all(any(np.allclose(v,x) for x in a) for v in p))
        self.assertLessEqual(np.linalg.norm(np.diff(a,axis=0),axis=1).max(),12.000001)

    def test_directed_adaptive_route(self):
        r=roads([(0,0),(10,0),(20,0),(20,10),(20,20),(10,20),(0,20),(0,10)],
                [(i,(i+1)%8) for i in range(8)])
        p=r.xy[[0,2,4,6,0]]
        result=adaptive_route(r,p,True,6.,CertifiedSearch())
        self.assertTrue(valid_chain(r,result,True))
        s=measure(r,[result],sample(p,1.),6.)
        self.assertGreater(trace_quality(s,6.)[0],.95)
        self.assertFalse(valid_chain(r,[0,7,6],False))

    def test_direction_penalty(self):
        r=roads([(0,0),(10,0),(20,0)],[(0,1),(1,0),(1,2)])
        a,b=r.xy[0],r.xy[2]
        self.assertEqual(direction_cost(r,[0,1,2],a,b),0.)
        self.assertGreater(direction_cost(r,[0,1,0,1,2],a,b),0.)

    def test_cleanup_reduces_repeat_without_shortcut(self):
        r=roads([(0,0),(10,0),(20,0),(10,10)],[(0,1),(1,2),(1,3),(3,1)])
        t=trace(r,[0,1,3,1,2],sample(r.xy[[0,2]],1.),4.)
        alt=clean_loops(r,t,4.)
        self.assertEqual(alt.chains,[[0,1,2]])
        self.assertEqual(alt.stats[3],0.)
        self.assertGreater(trace_quality(alt.stats,4.)[1],trace_quality(t.stats,4.)[1])
        self.assertIsNone(candidate_trace(r,t,[0,2,1],4.))

    def test_cleanup_retains_required_spur(self):
        r=roads([(0,0),(10,0),(20,0),(10,20)],[(0,1),(1,2),(1,3),(3,1)])
        chain=[0,1,3,1,2]
        t=trace(r,chain,sample(r.xy[chain],1.),4.)
        self.assertEqual(clean_loops(r,t,4.).chains,[chain])

    def test_frame_counts_and_guard(self):
        r=roads([(0,0),(10,0),(20,0)],[(0,1),(1,2)])
        target=sample(r.xy[[0,2]],1.)
        t=trace(r,[0,1,2],target,4.,full=False)
        before=frame_metrics(r,[t],{},4.)
        after=frame_metrics(r,[trace(r,[0,1,2],target,4.)],{},4.)
        self.assertEqual((after[0]['routed'],after[0]['partial_contours']),(1,0))
        self.assertTrue(frame_guard(before,after,lambda m:True,None))
        self.assertFalse(frame_guard(after,before,lambda m:True,None))
        m=dict(after[0],fine_f1=after[0]['fine_f1']-.01)
        self.assertFalse(frame_guard(after,(m,*after[1:]),lambda m:True,None))
        self.assertFalse(frame_guard(after,(after[0],after[1],{(3,4)}),
                                     lambda m:True,after[2]))

    def test_ablation_keeps_selected_output(self):
        r=roads([(0,0),(10,0),(20,0)],[(0,1),(1,2)])
        t=trace(r,[0,1,2],sample(r.xy[[0,2]],1.),12.)
        cam=(0,(0.,0.,1000.,0.)); key=(cam,0)
        base=frame_metrics(r,[t],{},12.)
        planner=QualityPlanner.__new__(QualityPlanner)
        planner.depth=0; planner.regions=[('test',r)]
        planner.selected_records={key:[t]}; planner.final={key:base}
        planner.quality_state={}; planner.reroutes=2; planner.local_budget=3; planner.enabled=False
        with patch.object(motion.MotionPlanner,'plan',return_value=[(0,1,cam,True,1)]):
            planner.plan(0,1)
        m,paths,keys=planner.final[key]
        self.assertEqual(m['shape_accepted'],0)
        self.assertEqual(keys,base[2])
        self.assertIs(paths,base[1])


if __name__=='__main__':
    unittest.main()
