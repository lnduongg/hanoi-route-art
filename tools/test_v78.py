"""Synthetic V7.8 tests; no GraphML or video necessary."""
import unittest
from types import SimpleNamespace
import cv2
import numpy as np
from v70_features import WIDTH,HEIGHT,extract
from v77_direct import make_target
from v71_features_routing import raster
from v78_coherence import (CoherentProjection,refine,representatives,exact_connect,
    weak_components,stable_corridor_jaccard,screen_continuity,preserves)

CAM=(0.,0.,480.,0.)

def graph(points,edges):
    xy=np.asarray(points,float)*[1,-1]+[-239.5,179.5]
    return SimpleNamespace(xy=xy,edges=np.asarray(edges,np.int64))

def target():
    mask=np.zeros((HEIGHT,WIDTH),np.uint8)
    cv2.rectangle(mask,(100,100),(120,120),1,-1)
    return make_target(mask,extract(mask)[0])

class V78Tests(unittest.TestCase):
    def test_exact_road_additions_improve_fidelity(self):
        roads=graph([(100,100),(110,100),(120,100),(120,120),(100,120),
                     (150,150),(160,160)],[(0,1),(1,2),(2,3),(3,4),(4,0),(5,6)])
        p=CoherentProjection(roads,CAM)
        out=refine(p,target(),{0},max_new=20,max_bridges=0)
        self.assertGreater(out["metrics"]["f1_1px"],out["baseline_metrics"]["f1_1px"])
        self.assertEqual(out["guard_regressed"],0)
        self.assertNotIn(5,out["ids"])
        np.testing.assert_array_equal(out["paths"],roads.xy[roads.edges[out["ids"]]])
        self.assertFalse(np.any((out["image"]!=0)&(p.all_roads==0)))

    def test_same_pixel_representative_prefers_graph_neighbor(self):
        roads=graph([(100,100),(104,100),(104.1,100),(108,100)],
                    [(0,1),(2,3),(1,3)])
        p=CoherentProjection(roads,CAM)
        seed={0,1}; groups=set(map(int,p.group_of(sorted(seed))))
        chosen,_=representatives(p,seed,groups,set())
        self.assertEqual(chosen,{0,2})
        self.assertEqual(weak_components(roads,chosen),1)
        np.testing.assert_array_equal(raster(roads.xy[roads.edges[sorted(seed)]],CAM),
                                      raster(roads.xy[roads.edges[sorted(chosen)]],CAM))

    def test_multiedge_bridge_is_exact_and_real(self):
        roads=graph([(100,100),(104,100),(104.2,100),(108,100),(104.1,100)],
                    [(0,1),(2,3),(1,4),(4,2)])
        p=CoherentProjection(roads,CAM); ids={0,1}
        image=raster(roads.xy[roads.edges[sorted(ids)]],CAM)
        joined,added,used=exact_connect(p,ids,image,target().guide_distance,set(),
                                       max_edges=2,max_hops=2,max_expansions=100)
        self.assertEqual(joined,{0,1,2,3})
        self.assertEqual(added,2)
        self.assertLessEqual(used,100)
        self.assertEqual(weak_components(roads,joined),1)
        np.testing.assert_array_equal(image,raster(roads.xy[roads.edges[sorted(joined)]],CAM))

    def test_bridge_budget_does_not_add_partial_path(self):
        roads=graph([(100,100),(104,100),(104.2,100),(108,100),(104.1,100)],
                    [(0,1),(2,3),(1,4),(4,2)])
        p=CoherentProjection(roads,CAM); ids={0,1}
        image=raster(roads.xy[roads.edges[sorted(ids)]],CAM)
        joined,added,_=exact_connect(p,ids,image,target().guide_distance,set(),
                                     max_edges=1,max_hops=2,max_expansions=100)
        self.assertEqual(joined,ids)
        self.assertEqual(added,0)

    def test_shared_source_corridor_ignores_moving_region(self):
        old=np.array([[1,1,0]],np.uint8); new=np.array([[1,0,1]],np.uint8)
        old_guide=np.array([[0.,0.,9.]])
        new_guide=np.array([[0.,9.,0.]])
        self.assertEqual(stable_corridor_jaccard(old,new,old_guide,new_guide),1.)
        self.assertIsNone(stable_corridor_jaccard(None,new,None,new_guide))

    def test_guard_rejects_fine_f1_or_detail_loss(self):
        m={f"f1_{i}px":.9 for i in (1,2,4)}
        d={"thin":.95,"particle":None}
        self.assertTrue(preserves(m,m,d,d))
        self.assertFalse(preserves(m,dict(m,f1_1px=.89),d,d))
        self.assertFalse(preserves(m,m,d,dict(d,thin=.90)))

    def test_screen_continuity_empty_and_connected(self):
        roads=graph([(100,100),(110,100),(120,100)],[(0,1),(1,2)])
        self.assertEqual(screen_continuity(np.empty((0,2,2)),CAM),(0,None))
        self.assertEqual(screen_continuity(roads.xy[roads.edges],CAM),(1,1.))

if __name__=="__main__":
    unittest.main()
