"""Regression tests for V5.1 profiles, contour reuse and shared interval costs."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import networkx as nx
import numpy as np
from shapely.geometry import LineString
from src.hanoi_route_art.continuous_routing import ContinuousResult
from src.hanoi_route_art import v5_engine as engine
from tests.test_v5_engine import router


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.targets = [(np.array([[0.,0.],[40.,0.]]),False)]
        self.bounds = (-20.,60.,-30.,30.)
        self.result = ContinuousResult([LineString(self.targets[0][0])],40.,0,2)

    def test_fast_skips_redundant_quality_scoring(self):
        with patch.object(engine,'route_contour',return_value=self.result) as route, \
             patch.object(engine,'camera_quality',side_effect=AssertionError('unexpected contour scoring')):
            result,metrics = engine.choose_v5(None,self.targets,self.bounds,profile='fast')
        self.assertEqual(result.length,40.)
        self.assertEqual(metrics['wide_retries'],0)
        self.assertEqual(route.call_count,1)
        self.assertTrue(route.call_args.kwargs['fast'])

    def test_balanced_retries_only_when_fit_is_low(self):
        for coverage,score,expected in ((.90,83.,1),(.70,65.,2)):
            with patch.object(engine,'route_contour',return_value=self.result) as route, \
                 patch.object(engine,'camera_quality',return_value={'coverage':coverage,'score':score}):
                _,metrics = engine.choose_v5(None,self.targets,self.bounds,profile='balanced')
            self.assertEqual(route.call_count,expected)
            self.assertEqual(metrics['wide_retries'],expected-1)

    def test_exact_contour_cache(self):
        cache = {}
        with patch.object(engine,'route_contour',return_value=self.result) as route:
            engine.choose_v5(None,self.targets,self.bounds,profile='fast',contour_cache=cache)
            _,metrics = engine.choose_v5(None,self.targets,self.bounds,profile='fast',contour_cache=cache)
            self.assertEqual(route.call_count,1)
            self.assertEqual(metrics['contours_reused'],1)
            changed = [(self.targets[0][0]+[0,1],False)]
            _,metrics = engine.choose_v5(None,changed,self.bounds,profile='fast',contour_cache=cache)
            self.assertEqual(route.call_count,2)
            self.assertEqual(metrics['contours_reused'],0)
            self.assertEqual(len(cache),1)
            engine.choose_v5(None,[],self.bounds,profile='fast',contour_cache=cache)
            self.assertFalse(cache)

    def test_shared_workspace_equivalence(self):
        r = router({0:(0,0),1:(20,0),2:(40,0)},[(0,1),(1,2)])
        t = LineString([(0,0),(40,0)])
        workspace = {}
        for origin in (0,1):
            shared = engine.search_links(r,t,origin,[(2,0)],1.1,set(),workspace)
            single = engine.search_links(r,t,origin,[(2,0)],1.1,set())
            self.assertEqual(shared[2][0],single[2][0])
            self.assertEqual(shared[2][1],single[2][1])
            self.assertEqual(shared[2][2],single[2][2])


if __name__=='__main__':
    unittest.main()
