import unittest
from unittest.mock import patch
import numpy as np
from shapely.geometry import LineString
from src.hanoi_route_art import v53_engine as e
from src.hanoi_route_art.continuous_routing import ContinuousResult
from src.hanoi_route_art.v5_engine import route_contour, breaks, choose_v5
from tests.test_v5_engine import router


def candidate(coverage=.8, precision=.8, broken=1, gaps=1, segments=10,
              score=70., detour=.8, retention=0., origin="fast"):
    route = ContinuousResult([LineString([(0, 0), (20, 0)])], 20., gaps, segments)
    return e.Candidate(route, dict(coverage=coverage, precision=precision,
                       score=score, detour=detour), broken, retention, origin)


class V53Tests(unittest.TestCase):
    def test_reject_score_inflation(self):
        base = candidate()
        sparse = candidate(coverage=.7, precision=.99, score=95., broken=0, gaps=0)
        self.assertIs(e.select(base, [sparse], False), base)

    def test_reject_more_breaks_or_missing(self):
        base = candidate()
        self.assertFalse(e.acceptable(base, candidate(coverage=.9, broken=2), False))
        self.assertFalse(e.acceptable(base, candidate(coverage=.9, gaps=2), False))

    def test_reject_large_detour(self):
        base = candidate()
        self.assertFalse(e.acceptable(base, candidate(coverage=.99, precision=.65), False))
        self.assertFalse(e.acceptable(base, candidate(coverage=.99, detour=.6), False))

    def test_choose_real_improvement(self):
        base = candidate()
        improved = candidate(coverage=.87, broken=0, gaps=0, score=68., origin="wide")
        self.assertIs(e.select(base, [improved], True), improved)

    def test_temporal_tie_break(self):
        base = candidate(retention=.3)
        stable = candidate(retention=.9, origin="temporal")
        self.assertIs(e.select(base, [stable], False), stable)
        self.assertIs(e.select(base, [candidate(coverage=.79, retention=1.)], False), base)

    def test_jaccard_does_not_reward_deletion(self):
        a = LineString([(0, 0), (20, 0)])
        b = LineString([(20, 0), (40, 0)])
        both = ContinuousResult([a,b], 40., 0, 2)
        short = ContinuousResult([a], 20., 0, 2)
        old = e.edge_lengths(both)
        self.assertAlmostEqual(e.retention(short, old), .5)
        self.assertAlmostEqual(e.retention(both, old), 1.)

    def test_near_contour_match(self):
        r = router({0:(0,0),1:(20,0)}, [(0,1)])
        p = np.array([[0.,0.],[20.,0.]])
        route = ContinuousResult([r.graph[0][1][0]["geometry"]], 20., 0, 1)
        cache = {"a":e.Cached(p,False,route)}
        self.assertIsNotNone(e.match_previous(r,p+[0,1],False,cache))
        self.assertIsNone(e.match_previous(r,p+[0,15],False,cache))
        self.assertIsNone(e.match_previous(r,p+[0,1],True,cache))

    def test_shape_search_preserves_directed_edges(self):
        coords = {0:(0,0),1:(20,0),2:(20,20),3:(0,20)}
        r = router(coords, [(0,1),(1,2),(2,3),(3,0)])
        p = np.array(list(coords.values()),float)
        result = route_contour(r,p,True,shape_first=True)
        self.assertEqual(result.gaps,0)
        self.assertEqual(breaks(result,True),0)
        allowed = {d["geometry"].wkb for _,_,d in r.graph.edges(data=True)}
        self.assertTrue(all(g.wkb in allowed for g in result.lines))

    def test_shape_search_disconnected(self):
        r = router({0:(0,0),1:(20,0),2:(300,0),3:(320,0)},[(0,1),(2,3)])
        result = route_contour(r,np.array([[0.,0.],[320.,0.]]),False,shape_first=True)
        self.assertGreater(result.gaps,0)
        allowed = {d["geometry"].wkb for _,_,d in r.graph.edges(data=True)}
        self.assertTrue(all(g.wkb in allowed for g in result.lines))

    def test_planning_uses_fast(self):
        r = router({0:(0,0),1:(20,0)},[(0,1)])
        p = np.array([[0.,0.],[20.,0.]])
        a, _ = choose_v5(r,[(p,False)],(-30,50,-30,30),profile="fast",fast=True)
        b, d = choose_v5(r,[(p,False)],(-30,50,-30,30),profile="v53",fast=True)
        self.assertEqual([g.wkb for g in a.lines],[g.wkb for g in b.lines])
        self.assertEqual(d["shape_accepted"],0)

    def test_exact_reuse(self):
        r = router({0:(0,0),1:(20,0)},[(0,1)])
        p = np.array([[0.,0.],[20.,0.]])
        cache = {}
        metrics = dict(coverage=1.,precision=1.,detour=1.,score=100.)
        with patch.object(e,"camera_quality",return_value=metrics):
            a,_ = e.choose_v53(r,[(p,False)],(-30,50,-30,30),contour_cache=cache)
            b,d = e.choose_v53(r,[(p,False)],(-30,50,-30,30),previous=a,contour_cache=cache)
        self.assertTrue(a.lines)
        self.assertEqual([g.wkb for g in a.lines],[g.wkb for g in b.lines])
        self.assertEqual(d["contours_reused"],1)


if __name__ == "__main__":
    unittest.main()
