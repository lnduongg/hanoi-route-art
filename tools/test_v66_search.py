"""Directed path and cost equivalence tests for V6.6."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from v64_temporal import local_search
from v66_search import CertifiedSearch
from v65_motion import SegmentMemo


def make_roads(xy, edges):
    xy=np.asarray(xy,dtype=float); u,v=np.asarray(edges,dtype=int).T
    lengths=np.linalg.norm(xy[u]-xy[v],axis=1)
    matrix=csr_matrix((lengths,(u,v)),shape=(len(xy),len(xy)))
    return SimpleNamespace(xy=xy, matrix=matrix, tree=cKDTree(xy))


def assert_equivalent(case, roads, sources, targets, a,b,tol,fast):
    want=local_search(roads,sources,targets,a,b,tol)
    got=fast(roads,sources,targets,a,b,tol)
    case.assertEqual(set(want),set(got))
    for u in sources:
        case.assertEqual(set(want[u]),set(got[u]))
        for v,(cost,chain) in got[u].items():
            case.assertAlmostEqual(cost,want[u][v][0],delta=max(1e-8,abs(cost)*1e-10))
            case.assertEqual((chain[0],chain[-1]),(u,v))
            p=roads.xy[chain]; ab=b-a; den=max(float(ab@ab),1e-9)
            diff=p-a; dev=np.linalg.norm(diff-np.clip(diff@ab/den,0,1)[:,None]*ab,axis=1)
            case.assertTrue(np.all(dev<=max(5*tol,2.5*np.linalg.norm(ab))+1e-8))
            lengths=np.asarray([roads.matrix[x,y] for x,y in zip(chain,chain[1:])])
            case.assertTrue(np.all(lengths>0))
            actual=np.sum(lengths*(1+2.5*((dev[:-1]+dev[1:])/(2*tol))**2))
            case.assertAlmostEqual(cost,actual,delta=max(1e-8,abs(cost)*1e-10))


class V66Tests(unittest.TestCase):
    def test_certified_and_directed(self):
        r=make_roads([(0,0),(10,0),(20,0),(30,0),(40,0)],[(0,1),(1,2),(2,3),(3,4)])
        fast=CertifiedSearch(); assert_equivalent(self,r,[0,4],[0,4],r.xy[0],r.xy[4],5.,fast)
        self.assertEqual(fast.certified_sources,2)
        self.assertEqual(fast.full_calls,0)

    def test_detour_requires_fallback(self):
        r=make_roads([(0,0),(10,16),(20,16),(30,0)],[(0,1),(1,2),(2,3)])
        fast=CertifiedSearch(); assert_equivalent(self,r,[0],[3],r.xy[0],r.xy[3],5.,fast)
        self.assertEqual(fast.full_calls,1)

    def test_empty_disconnected_and_wide_endpoint(self):
        r=make_roads([(0,0),(10,0),(20,0),(0,49),(10,49)],[(0,1),(3,4)])
        fast=CertifiedSearch()
        assert_equivalent(self,r,[0],[2],r.xy[0],r.xy[2],5.,fast)
        assert_equivalent(self,r,[0,3],[2,4],r.xy[0],r.xy[2],5.,fast)
        self.assertEqual(fast(r,[],[2],r.xy[0],r.xy[2],5.),{})
        self.assertEqual(fast(r,[0],[],r.xy[0],r.xy[2],5.),{0:{}})

    def test_random_directed_corridors(self):
        rng=np.random.default_rng(66); n=21
        xy=np.array([(10*x,10*y) for y in range(n) for x in range(n)],float)+rng.uniform(-1,1,(n*n,2))
        edges=[]
        for y in range(n):
            for x in range(n):
                u=y*n+x
                for v in ([u+1] if x<n-1 else [])+([u+n] if y<n-1 else []):
                    if rng.random()<.86: edges.append((u,v))
                    if rng.random()<.86: edges.append((v,u))
        r=make_roads(xy,edges); fast=CertifiedSearch()
        for _ in range(100):
            a,b=r.xy[rng.integers(0,len(xy),2)]
            s=r.tree.query(a,k=6)[1].tolist(); t=r.tree.query(b,k=6)[1].tolist()
            assert_equivalent(self,r,s,t,a,b,float(rng.uniform(8,30)),fast)
        self.assertGreater(fast.certified_sources,0)
        self.assertGreater(fast.fallback_sources,0)

    def test_segment_memo_injection_and_exact_cache(self):
        r=make_roads([(0,0),(10,0),(20,0)],[(0,1),(1,2)])
        fast=CertifiedSearch(); memo=SegmentMemo(8,search_fn=fast)
        want=local_search(r,[0],[2],r.xy[0],r.xy[2],5.)
        self.assertEqual(memo(r,[0],[2],r.xy[0],r.xy[2],5.),want)
        self.assertEqual(memo(r,[0],[2],r.xy[0].copy(),r.xy[2].copy(),5.),want)
        self.assertEqual((fast.calls,memo.hits,memo.misses),(1,1,1))

if __name__=='__main__': unittest.main()
