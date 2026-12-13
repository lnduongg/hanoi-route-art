"""V6.4 directed routing, cache, and temporal safeguards."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from v6_shape_lab import search, sample
from v62_video import measure, passes
from v64_temporal import (corridor_matrix, local_search, RouteMemo, Trace,
                          close_shape, stable_traces, summarize_traces, StablePlanner)


def make_roads(xy, edges):
    xy=np.asarray(xy,dtype=float)
    u,v=np.asarray(edges,dtype=int).T
    matrix=csr_matrix((np.linalg.norm(xy[u]-xy[v],axis=1),(u,v)),shape=(len(xy),len(xy)))
    adj=[list(zip(matrix.indices[matrix.indptr[i]:matrix.indptr[i+1]],
                  matrix.data[matrix.indptr[i]:matrix.indptr[i+1]])) for i in range(len(xy))]
    return SimpleNamespace(xy=xy,matrix=matrix,tree=cKDTree(xy),adj=adj)


def fixture():
    return make_roads([(0,0),(5,0),(10,0),(0,1),(5,1),(10,1)],[(0,1),(1,2),(3,4),(4,5)])


def trace(roads,chain,y,age=0,closed=False):
    target=sample(np.array([[0.,y],[5.,y],[10.,y]]),3.)
    s=measure(roads,[chain],target,5.)
    return Trace(target,closed,[chain],s,s,True,target,age)


class V64Tests(unittest.TestCase):
    def test_corridor_weights_equal_reference(self):
        rng=np.random.default_rng(87); n=200
        u=rng.integers(0,n,1000); v=rng.integers(0,n,1000)
        m=csr_matrix((rng.uniform(1,10,len(u)),(u,v)),shape=(n,n))
        nodes=np.sort(rng.choice(n,55,replace=False)); dev=rng.uniform(0,5,len(nodes)); tol=4.
        ref=m[nodes][:,nodes].tocoo()
        expected=csr_matrix((ref.data*(1+2.5*((dev[ref.row]+dev[ref.col])/(2*tol))**2),
                              (ref.row,ref.col)),shape=ref.shape)
        np.testing.assert_allclose(corridor_matrix(m,nodes,dev,tol).toarray(),expected.toarray())
        self.assertEqual(corridor_matrix(m,np.array([],dtype=int),np.array([]),tol).shape,(0,0))

    def test_directed_paths_match_v63(self):
        r=fixture(); a=np.array([0.,0.]); b=np.array([10.,0.])
        old=search(r,[0,2,3],[0,2,5],a,b,5.)
        new=local_search(r,[0,2,3],[0,2,5],a,b,5.)
        self.assertEqual(old,new)
        self.assertEqual(new[0][2][1],[0,1,2])
        self.assertNotIn(0,new[2])
        self.assertNotIn(5,new[0])

    def test_exact_memo_and_isolation(self):
        r=fixture(); p=np.array([[0.,0.],[10.,0.]])
        with patch('v64_temporal.route',return_value=[0,1,2]) as solve:
            memo=RouteMemo(2)
            a=memo(r,p,False,5.); a.append(99)
            self.assertEqual(memo(r,p.copy(),False,5.),[0,1,2])
            memo(r,p,True,5.); memo(r,p,False,6.)
            self.assertEqual(solve.call_count,3)
            self.assertEqual(memo.hits,1)
            self.assertEqual(len(memo.cache),2)
            memo(r,p,False,5.)
            self.assertEqual(solve.call_count,4)

    def test_cache_disabled_and_negative_result(self):
        r=fixture(); p=np.array([[0.,0.],[10.,0.]])
        with patch('v64_temporal.route',return_value=None) as solve:
            memo=RouteMemo(0); memo(r,p,False,5.); memo(r,p,False,5.)
            self.assertEqual(solve.call_count,2)
            memo=RouteMemo(2); memo(r,p,False,5.); memo(r,p,False,5.)
            self.assertEqual(solve.call_count,3); self.assertEqual(memo.hits,1)

    def test_stable_walk_when_equal_quality(self):
        r=fixture(); old=trace(r,[0,1,2],.5); fresh=trace(r,[3,4,5],.5)
        chosen,n=stable_traces(r,[fresh],[old],5.)
        self.assertEqual(n,1); self.assertEqual(chosen[0].chains,old.chains)
        self.assertEqual(chosen[0].age,1)
        np.testing.assert_array_equal(chosen[0].origin,old.origin)

    def test_reuse_rejects_motion_age_and_ambiguous_match(self):
        r=fixture(); fresh=trace(r,[3,4,5],.5); old=trace(r,[0,1,2],.5)
        self.assertTrue(math.isinf(close_shape(fresh,trace(r,[0,1,2],.5,age=2),5.)))
        self.assertTrue(math.isinf(close_shape(fresh,trace(r,[0,1,2],3.),5.)))
        self.assertEqual(stable_traces(r,[fresh,fresh],[old,old],5.)[1],0)
        self.assertTrue(math.isinf(close_shape(fresh,trace(r,[0,1,2],.5,closed=True),5.)))

    def test_summary_preserves_topology_and_recomputes_quality(self):
        r=fixture(); t=trace(r,[0,1,2],.5)
        m,paths,keys=summarize_traces(r,[t],dict(contours=1,routed=1,closed_required=0,closed_routed=0),5.)
        self.assertEqual(keys,{(0,1),(1,2)})
        self.assertEqual(m['length_m'],10.)
        self.assertEqual(m['coverage'],1.)
        self.assertEqual(m['precision'],1.)
        self.assertEqual(m['fine_f1'],1.)
        self.assertTrue(passes(m))

    def test_planner_finalizes_chronologically(self):
        r=fixture(); camera=(0,(0.,0.,400.,0.)); state={}
        planner=StablePlanner([('Full Hanoi',r)],{0:[],1:[]},passes,scales=[400.],angles=[0.],
                              memo=RouteMemo(),state=state)
        a=trace(r,[0,1,2],.5); b=trace(r,[3,4,5],.5)
        for i,t in enumerate((a,b)):
            key=(camera,i); planner.records[key]=[t]
            planner.cache[key]=summarize_traces(r,[t],dict(contours=1,routed=1,closed_required=0,closed_routed=0),5.)
        with patch('v63_global.Planner.plan',return_value=[(0,2,camera,True,0)]):
            planner.plan(0,2)
        self.assertEqual(planner.get(camera,1)[0]['temporal_reused_contours'],1)
        self.assertEqual(planner.get(camera,1)[2],planner.get(camera,0)[2])
        self.assertEqual(state['index'],1)


    def test_camera_change_resets_state(self):
        r=fixture(); c=(0,(0.,0.,400.,0.)); d=(0,(1.,0.,400.,0.)); state={}
        planner=StablePlanner([('Full Hanoi',r)],{0:[],1:[]},passes,scales=[400.],angles=[0.],
                              memo=RouteMemo(),state=state)
        for i,(cam,t) in enumerate(((c,trace(r,[0,1,2],.5)),(d,trace(r,[3,4,5],.5)))):
            planner.records[(cam,i)]=[t]
            planner.cache[(cam,i)]=summarize_traces(r,[t],dict(contours=1,routed=1),5.)
        with patch('v63_global.Planner.plan',return_value=[(0,1,c,True,0),(1,2,d,True,0)]):
            planner.plan(0,2)
        self.assertEqual(planner.get(d,1)[0]['temporal_reused_contours'],0)


if __name__=='__main__': unittest.main()
