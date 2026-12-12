import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString,box
from src.hanoi_route_art.adaptive import candidate_bounds,proxy,sample_pixels,choose_route,cancel_backtracks,select_sparse_sequence
from src.hanoi_route_art.continuous_routing import ContinuousResult

class AdaptiveTests(unittest.TestCase):
    def test_canvas_candidates_contained_and_deterministic(self):
        polygon=box(0,0,3000,2000)
        base=(500.,2300.,400.,1600.)
        xy=[(x,y) for x in range(100,3000,50) for y in range(100,2000,50)]
        a=candidate_bounds(polygon,base,cKDTree(xy),20)
        self.assertEqual(a,candidate_bounds(polygon,base,cKDTree(xy[::-1]),20))
        self.assertEqual(a[0],base)
        self.assertGreater(len(a),3)
        self.assertLessEqual(len(a),20)
        for l,r,b,t in a:
            self.assertTrue(polygon.covers(box(l,b,r,t)))
            self.assertAlmostEqual((r-l)/(t-b),1.5)
    def test_proxy_prefers_shape_near_roads(self):
        xy=np.array([[x,100.] for x in range(0,301,2)])
        road=SimpleNamespace(tree=cKDTree(xy))
        a=SimpleNamespace(bounds=(0.,300.,0.,200.),router=road)
        b=SimpleNamespace(bounds=(0.,300.,200.,400.),router=road)
        samples=[sample_pixels([(np.array([[20.,159.5],[460.,159.5]]),False)])]
        self.assertGreater(proxy(a,samples),proxy(b,samples))
    def test_cancel_exact_reverse(self):
        a=LineString([(0,0),(10,0)])
        b=LineString([(10,0),(10,10)])
        rev=LineString(list(b.coords)[::-1])
        c=LineString([(10,0),(20,0)])
        result=cancel_backtracks(ContinuousResult([a,b,rev,c],40,0,4))
        self.assertEqual(result.lines,[a,c])
        self.assertAlmostEqual(result.length,20)
    def test_cleanup_preserves_target_coverage(self):
        a=LineString([(30,100),(150,100)])
        b=LineString([(150,100),(150,150)])
        rev=LineString(list(b.coords)[::-1])
        c=LineString([(150,100),(270,100)])
        router=SimpleNamespace(route_paths=lambda targets: ContinuousResult([a,b,rev,c],340,0,4))
        targets=[(np.array([[30.,100.],[270.,100.]]),False)]
        result=choose_route(router,targets,(0.,300.,0.,200.))
        self.assertEqual(result.lines,[a,c])
        targets=[(np.array([[30.,100.],[150.,100.],[150.,150.],[150.,100.],[270.,100.]]),False)]
        result=choose_route(router,targets,(0.,300.,0.,200.))
        self.assertEqual(result.lines,[a,b,rev,c])
    def test_alternative_direction(self):
        line=LineString([(20.,100.),(280.,100.)])
        def route(targets):
            if targets[0][0][0,0]<100:
                return ContinuousResult([],0,1,1)
            return ContinuousResult([LineString(list(line.coords)[::-1])],260,0,1)
        result=choose_route(SimpleNamespace(route_paths=route),[(np.array(line.coords),False)],(0.,300.,0.,200.))
        self.assertEqual(result.gaps,0)
        self.assertEqual(result.length,260)
    def test_sparse_plan(self):
        self.assertEqual(select_sparse_sequence([{'a:00':90,'b:00':89},{'a:00':89,'b:00':90}],12),['a:00','a:00'])
        self.assertEqual(select_sparse_sequence([{'a:00':90},{'a:01':90}],12),['a:00','a:01'])
        self.assertEqual(select_sparse_sequence([{'a:00':90},{'a:00':0,'b:00':100}],12),['a:00','b:00'])

if __name__=='__main__': unittest.main()
