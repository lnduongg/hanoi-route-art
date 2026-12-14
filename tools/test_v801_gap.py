"""V8.0.1 synthetic regression tests; no Hanoi data required."""
import unittest
from types import SimpleNamespace
import cv2
import numpy as np
from v70_features import WIDTH,HEIGHT
from v77_direct import distance
from v80_cache import CachedProjection
from v801_gap import bridge,quality_ok

CAM=(0.,0.,480.,0.)

def graph(points,edges):
    return SimpleNamespace(xy=np.asarray(points,float)*[1,-1]+[-239.5,179.5],
                           edges=np.asarray(edges,np.int64),names=[])

def target(lines):
    ref=np.zeros((HEIGHT,WIDTH),np.uint8)
    for a,b in lines:cv2.line(ref,a,b,1,1)
    dt=distance(ref)
    return SimpleNamespace(reference=ref,guide=ref,reference_distance=dt,guide_distance=dt)

class GapTests(unittest.TestCase):
    def test_real_two_edge_connector(self):
        roads=graph([(100,100),(105,100),(107,100),(109,100),(114,100)],
                    [(0,1),(1,2),(2,3),(3,4)])
        p=CachedProjection(roads,CAM)
        t=target([((100,100),(114,100))])
        out=bridge(p,t,{0,3})
        self.assertEqual(set(out["ids"]),{0,1,2,3})
        self.assertEqual(out["gap_joins"],1)
        self.assertEqual(out["baseline_components"],2)
        self.assertEqual(out["weak_components"],1)
        self.assertLess(out["display_components"],out["baseline_display_components"])
        self.assertEqual(out["gap_fallback"],0)
        self.assertFalse(np.any((out["image"]!=0)&(p.all_roads==0)))
        np.testing.assert_array_equal(out["paths"],roads.xy[roads.edges[out["ids"]]])

    def test_no_connection_without_graph_edge(self):
        roads=graph([(100,100),(105,100),(109,100),(114,100)],[(0,1),(2,3)])
        out=bridge(CachedProjection(roads,CAM),target([((100,100),(114,100))]),{0,1})
        self.assertEqual(set(out["ids"]),{0,1})
        self.assertEqual(out["gap_joins"],0)
        self.assertEqual(out["weak_components"],2)

    def test_long_detour_is_not_added(self):
        roads=graph([(100,100),(105,100),(107,110),(109,100),(114,100)],
                    [(0,1),(1,2),(2,3),(3,4)])
        out=bridge(CachedProjection(roads,CAM),target([((100,100),(114,100))]),{0,3})
        self.assertEqual(set(out["ids"]),{0,3})
        self.assertEqual(out["gap_edges"],0)

    def test_zero_loss_rejects_bridge_across_separate_source_marks(self):
        roads=graph([(100,100),(105,100),(108,100),(111,100),(116,100)],
                    [(0,1),(1,2),(2,3),(3,4)])
        t=target([((100,100),(105,100)),((111,100),(116,100))])
        out=bridge(CachedProjection(roads,CAM),t,{0,3},loss2=0.,loss4=0.)
        self.assertEqual(set(out["ids"]),{0,3})
        self.assertGreater(out["gap_guard_rejected"],0)

    def test_budget_never_adds_partial_bridge(self):
        roads=graph([(100,100),(105,100),(107,100),(109,100),(114,100)],
                    [(0,1),(1,2),(2,3),(3,4)])
        out=bridge(CachedProjection(roads,CAM),target([((100,100),(114,100))]),{0,3},max_added=1)
        self.assertEqual(set(out["ids"]),{0,3})

    def test_blank_frame(self):
        roads=graph([(100,100),(105,100)],[(0,1)])
        out=bridge(CachedProjection(roads,CAM),target([]),set())
        self.assertEqual(out["gap_edges"],0)
        self.assertEqual(out["display_components"],0)
        self.assertIsNone(out["metrics"]["f1_2px"])

    def test_quality_floor(self):
        old={"f1_1px":.93,"f1_2px":.97,"f1_4px":.99}
        self.assertTrue(quality_ok(old,dict(old,f1_2px=.95,f1_4px=.98),.02,.01))
        self.assertFalse(quality_ok(old,dict(old,f1_2px=.949),.02,.01))
        self.assertFalse(quality_ok(old,dict(old,f1_4px=.979),.02,.01))

if __name__=="__main__":unittest.main()
