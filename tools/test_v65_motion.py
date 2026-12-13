"""Regression tests for V6.5 exact reuse and guarded fragment splicing."""
import unittest
from unittest.mock import patch
import numpy as np
from v6_shape_lab import sample
from v62_video import measure, passes
from v64_temporal import Trace, route, local_search, summarize_traces
from test_v64_temporal import make_roads
from v65_motion import (SegmentMemo, MotionMemo, route_segments, edge_keys,
                        source_matches, motion_traces, aligned_chains,
                        fragment_options, MotionPlanner)


def fixture(far=False):
    return make_roads([(0,0),(10,0),(20,.5),(30,0),(40,0),(20,-20 if far else -.5)],
                      [(0,1),(1,2),(2,3),(3,4),(1,5),(5,3)])


def trace(roads,chain,y=0.,closed=False,target=None,full=True):
    if target is None:
        target=sample(np.array([[0.,y],[40.,y]]),3.)
    s=measure(roads,[chain],target,5.)
    return Trace(target,closed,[chain],s,s,full,target,0)


class V65Tests(unittest.TestCase):
    def test_exact_segment_reuse_and_direction(self):
        r=fixture(); a=np.array([0.,0.]); b=np.array([40.,0.])
        m=SegmentMemo(4)
        expected=local_search(r,[0,4],[0,4],a,b,5.)
        self.assertEqual(m(r,[0,4],[0,4],a,b,5.),expected)
        self.assertEqual(m(r,[0,4],[0,4],a.copy(),b.copy(),5.),expected)
        self.assertNotIn(0,expected[4])
        m(r,[0,4],[0,4],a+1e-8,b,5.)
        m(r,[0,4],[0,4],a,b,6.)
        self.assertEqual((m.hits,m.misses),(1,3))

    def test_segment_cache_memory_and_disable(self):
        r=fixture(); a=r.xy[0]; b=r.xy[4]
        m=SegmentMemo(8,node_budget=1)
        m(r,[0],[4],a,b,5.)
        self.assertEqual(len(m.cache),0)
        m=SegmentMemo(0)
        m(r,[0],[4],a,b,5.); m(r,[0],[4],a,b,5.)
        self.assertEqual((m.hits,m.misses),(0,2))
        m=SegmentMemo(1)
        m(r,[0],[4],a,b,5.); m(r,[0],[3],a,r.xy[3],5.)
        self.assertEqual(len(m.cache),1)

    def test_exact_solver_equivalence(self):
        # Square grid, real bidirectional edges, both open and closed walks.
        xy=[(20*x,20*y) for y in range(7) for x in range(7)]
        edges=[]
        for y in range(7):
            for x in range(7):
                i=y*7+x
                for j in ([i+1] if x<6 else [])+([i+7] if y<6 else []):
                    edges.extend([(i,j),(j,i)])
        r=make_roads(xy,edges); m=SegmentMemo()
        for p,closed in ((np.array([[0.,20.],[100.,20.]]),False),
                         (np.array([[20.,20.],[100.,20.],[100.,100.],[20.,100.]]),True)):
            expected=route(r,p,closed,12.)
            self.assertIsNotNone(expected)
            self.assertEqual(route_segments(r,p,closed,12.,m),expected)
            self.assertEqual(route_segments(r,p.copy(),closed,12.,m),expected)
            if closed: self.assertEqual(expected[0],expected[-1])
        self.assertGreater(m.hits,0)

    def test_full_route_cache_keeps_segment_cache_separate(self):
        r=fixture(); p=np.array([[0.,0.],[40.,0.]])
        with patch('v65_motion.route_segments',return_value=[0,1,2,3,4]) as solve:
            m=MotionMemo(2,4); q=m(r,p,False,5.); q.append(99)
            self.assertEqual(m(r,p.copy(),False,5.),[0,1,2,3,4])
            self.assertEqual(solve.call_count,1)

    def test_reuse_fragment_not_whole_route(self):
        r=fixture(); fresh=trace(r,[0,1,2,3,4],.1)
        old=trace(r,[0,1,5,3,4])
        result,n=motion_traces(r,[fresh],[old],5.,edge_keys(old.chains[0]))
        self.assertEqual(n,1)
        self.assertEqual(result[0].chains,old.chains)
        self.assertEqual(fresh.chains,[[0,1,2,3,4]])
        self.assertEqual(result[0].age,0)
        self.assertEqual(result[0].chains[0][0],0)
        self.assertEqual(result[0].chains[0][-1],4)

    def test_reject_far_detour(self):
        r=fixture(far=True); fresh=trace(r,[0,1,2,3,4]); old=trace(r,[0,1,5,3,4])
        result,n=motion_traces(r,[fresh],[old],5.,edge_keys(old.chains[0]))
        self.assertEqual(n,0)
        self.assertIs(result[0],fresh)

    def test_birth_death_and_ambiguous_matching(self):
        r=fixture(); a=trace(r,[0,1,2,3,4],.1); b=trace(r,[0,1,5,3,4])
        unrelated=trace(r,[0,1,2,3,4],100.)
        self.assertEqual(source_matches([a,unrelated],[b],5.),[(0,0)])
        self.assertEqual(source_matches([a,a],[b],5.),[])
        self.assertEqual(source_matches([a],[b,b],5.),[])
        partial=trace(r,[0,1,5,3,4],full=False)
        self.assertEqual(source_matches([a],[partial],5.),[])

    def test_closed_rotation_and_valid_directed_edges(self):
        r=make_roads([(0,0),(10,0),(20,0),(20,20),(0,20),(20.2,10),(19.8,10)],
                     [(0,1),(1,2),(2,5),(5,3),(2,6),(6,3),(3,4),(4,0)])
        target=sample(np.array([[0.,0.],[20.,0.],[20.,20.],[0.,20.],[0.,0.]]),3.)
        a=trace(r,[0,1,2,5,3,4,0],closed=True,target=target)
        b=trace(r,[3,4,0,1,2,6,3],closed=True,target=target)
        x,y=aligned_chains(a.chains[0],b.chains[0],True)
        self.assertEqual((x[0],x[-1],y[0],y[-1]),(0,0,0,0))
        out,n=motion_traces(r,[a],[b],5.,edge_keys(b.chains[0]))
        self.assertEqual(n,1)
        ch=out[0].chains[0]
        self.assertEqual(ch[0],ch[-1])
        self.assertTrue(all(any(v==j for v,_ in r.adj[i]) for i,j in zip(ch,ch[1:])))

    def test_planner_resets_on_camera_change(self):
        r=fixture(); c=(0,(0.,0.,400.,0.)); d=(0,(1.,0.,400.,0.)); state={}
        a=trace(r,[0,1,5,3,4]); b=trace(r,[0,1,2,3,4],.1)
        planner=MotionPlanner([('Full Hanoi',r)],{0:[],1:[]},passes,
                              scales=[400.],angles=[0.],memo=MotionMemo(),state=state)
        for i,(cam,t) in enumerate(((c,a),(d,b))):
            planner.records[cam,i]=[t]
            planner.cache[cam,i]=summarize_traces(r,[t],dict(contours=1,routed=1),12.)
        with patch('v63_global.Planner.plan',return_value=[(0,1,c,True,0),(1,2,d,True,0)]):
            planner.plan(0,2)
        self.assertEqual(planner.get(d,1)[0]['temporal_reused_fragments'],0)
        self.assertEqual(state['index'],1)

    def test_planner_accepts_only_guarded_chronological_fragment(self):
        r=fixture(); cam=(0,(0.,0.,400.,0.)); state={}
        a=trace(r,[0,1,5,3,4]); b=trace(r,[0,1,2,3,4],.1)
        planner=MotionPlanner([('Full Hanoi',r)],{0:[],1:[]},passes,
                              scales=[400.],angles=[0.],memo=MotionMemo(),state=state)
        for i,t in enumerate((a,b)):
            planner.records[cam,i]=[t]
            planner.cache[cam,i]=summarize_traces(r,[t],dict(contours=1,routed=1),12.)
        with patch('v63_global.Planner.plan',return_value=[(0,2,cam,True,0)]):
            planner.plan(0,2)
        self.assertEqual(planner.get(cam,0)[0]['temporal_reused_fragments'],0)
        self.assertEqual(planner.get(cam,1)[0]['temporal_reused_fragments'],1)
        self.assertEqual(state['fresh_traces'][0].chains,b.chains)
        self.assertEqual(planner.get(cam,1)[2],planner.get(cam,0)[2])


if __name__=='__main__': unittest.main()
