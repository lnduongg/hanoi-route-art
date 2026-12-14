"""Synthetic tests: no Hanoi files required."""
import unittest
from types import SimpleNamespace
import cv2
import numpy as np
from v70_features import WIDTH,HEIGHT,extract,agreement
from v77_direct import (Projection,ProjectionCache,Components,make_target,
                        line_pixels,pixel_metrics,solve,feasibility,guarded_bridges,
                        Candidate,draw_segments)
from v71_features_routing import raster

CAM=(0.,0.,480.,0.)

def graph(segments):
    # Pixel-space inputs converted into the exact inverse camera transform.
    # Reuse coordinates only when they are intended to be the same vertex.
    coords={}; edges=[]
    for a,b in segments:
        for p in (a,b):
            if p not in coords: coords[p]=len(coords)
        edges.append((coords[a],coords[b]))
    xy=np.array(list(coords),float)*[1,-1]+[-239.5,179.5]
    return SimpleNamespace(xy=xy,edges=np.asarray(edges,np.int64))

def target():
    mask=np.zeros((HEIGHT,WIDTH),np.uint8)
    cv2.rectangle(mask,(100,100),(120,120),1,-1)
    return make_target(mask,extract(mask)[0])

class V77Tests(unittest.TestCase):
    def test_footprint_matches_road_raster(self):
        rng=np.random.default_rng(17)
        for _ in range(200):
            a=rng.integers([-5,-5],[WIDTH+5,HEIGHT+5])
            b=a+rng.integers(-12,13,2)
            s=np.array([a,b],np.int32)
            actual=draw_segments(s[None])
            np.testing.assert_array_equal(np.flatnonzero(actual),line_pixels(s))

    def test_disconnected_geometry_can_fit_target(self):
        # Four independent half sides: the result is not a connected route.
        roads=graph([((100,100),(108,100)),((112,100),(120,100)),
                     ((120,100),(120,108)),((120,112),(120,120)),
                     ((120,120),(112,120)),((108,120),(100,120)),
                     ((100,120),(100,112)),((100,108),(100,100)),
                     ((160,160),(170,170))])
        t=target(); projection=Projection(roads,CAM)
        result=solve(projection,t,bridges=0)
        self.assertGreater(result["weak_components"],1)
        self.assertGreater(result["metrics"]["f1_4px"],.90)
        self.assertNotIn(8,result["ids"])
        np.testing.assert_array_equal(result["paths"],roads.xy[roads.edges[result["ids"]]])
        self.assertFalse(np.any((result["image"]!=0)&(projection.all_roads==0)))
        for px in (1,2,4,6):
            self.assertLessEqual(result["metrics"][f"f1_{px}px"],
                 result["feasibility"][f"potential_f1_ceiling_{px}px"]+1e-9)

    def test_blank_reference_does_not_draw_roads(self):
        roads=graph([((100,100),(110,100))])
        t=make_target(np.zeros((HEIGHT,WIDTH),np.uint8),[])
        result=solve(Projection(roads,CAM),t)
        self.assertEqual(len(result["ids"]),0)
        self.assertIsNone(result["metrics"]["f1_2px"])

    def test_metrics_match_historical_agreement(self):
        t=target()
        roads=graph([((100,100),(120,100))])
        actual=Projection(roads,CAM).all_roads
        metrics=pixel_metrics(t.reference,actual)
        for tol in (2,4,6):
            expected=agreement(t.reference,actual,tol)
            for k in ("coverage","precision","f1"):
                self.assertAlmostEqual(metrics[f"{k}_{tol}px"],expected[k])

    def test_actual_bridge_reduces_components(self):
        roads=graph([((100,100),(105,100)),((107,100),(112,100)),
                     ((105,100),(107,100))])
        t=target(); projection=Projection(roads,CAM)
        records=[]
        for i,p in enumerate(projection.segments):
            fp=line_pixels(p)
            records.append(Candidate(int(projection.ids[i]),fp,fp,0.,0.,"silhouette"))
        selected=records[:2]
        image=draw_segments(projection.segments[:2])
        selected,image,attempts,kept=guarded_bridges(projection,t,selected,records,image,8)
        self.assertEqual((attempts,kept),(1,1))
        self.assertEqual(Components(roads.edges[[c.edge for c in selected]]).count(),1)
        self.assertFalse(np.any((image!=0)&(projection.all_roads==0)))

    def test_projection_cache_bound(self):
        roads=graph([((100,100),(110,100))]); cache=ProjectionCache(roads,2)
        self.assertIs(cache.get(CAM),cache.get(CAM))
        cache.get((1.,0.,480.,0.)); cache.get((2.,0.,480.,0.))
        self.assertEqual(len(cache.cache),2)
        self.assertEqual(cache.builds,3)

if __name__=="__main__":
    unittest.main()
