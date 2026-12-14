"""V8 regression tests: original direct selection, real geometry and resume state."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from v70_features import WIDTH,HEIGHT,extract
from v77_direct import Projection,make_target,solve,line_pixels
from v78_coherence import refine
from v80_cache import CachedProjection
from v80_final import known_hints,KNOWN_SOURCE,KNOWN_GRAPH,save_state,load_state
from v80_map import FinalMap,W,H

CAM=(0.,0.,480.,0.)

def graph(points,edges):
    xy=np.asarray(points,float)*[1,-1]+[-239.5,179.5]
    return SimpleNamespace(xy=xy,edges=np.asarray(edges,np.int64),names=[])

def source():
    mask=np.zeros((HEIGHT,WIDTH),np.uint8)
    cv2.rectangle(mask,(100,100),(120,120),1,-1)
    return make_target(mask,extract(mask)[0])

class V80Tests(unittest.TestCase):
    def test_group_cache_matches_old_selection(self):
        rng=np.random.default_rng(17)
        points=rng.integers([90,90],[135,135],size=(240,2)).astype(float)
        points+=rng.uniform(-.2,.2,points.shape)
        # Deliberate duplicates in the projected pixel geometry.
        points=np.vstack((points,points+.05))
        e=np.column_stack((np.arange(0,240,2),np.arange(1,240,2)))
        edges=np.vstack((e,e+240))
        roads=graph(points,edges);old=Projection(roads,CAM);new=CachedProjection(roads,CAM)
        t=source()
        for radius in (.75,1.25,2.25,4.):
            for previous in (set(),set(range(120,240,3)),{10000}):
                a,b=old.candidates(t.guide,previous,radius)
                c,d=new.candidates(t.guide,previous,radius)
                np.testing.assert_array_equal(a,c)
                np.testing.assert_array_equal(b,d)
                for idx,seg in zip(c,d):
                    np.testing.assert_array_equal(new.edge_footprint(idx),line_pixels(seg))

    def test_solver_and_guard_keep_original_road_geometry(self):
        roads=graph([(100,100),(110,100),(120,100),(120,110),(120,120),
                     (110,120),(100,120),(100,110),(160,160),(170,170)],
                    [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,0),(8,9)])
        t=source();old=solve(Projection(roads,CAM),t);p=CachedProjection(roads,CAM);new=solve(p,t)
        np.testing.assert_array_equal(old["ids"],new["ids"])
        np.testing.assert_array_equal(old["image"],new["image"])
        out=refine(p,t,new["ids"],max_new=20,max_bridges=8)
        self.assertEqual(out["guard_regressed"],0)
        for k in ("f1_1px","f1_2px","f1_4px"):
            self.assertGreaterEqual(out["metrics"][k]+1e-9,new["metrics"][k])
        np.testing.assert_array_equal(out["paths"],roads.xy[roads.edges[out["ids"]]])
        self.assertFalse(np.any((out["image"]!=0)&(p.all_roads==0)))
        self.assertNotIn(8,out["ids"])

    def test_checkpoint_roundtrip(self):
        roads=graph([(100,100),(110,100)],[(0,1)])
        image=np.zeros((HEIGHT,WIDTH),np.uint8);image[100,100]=1
        guide=np.full((HEIGHT,WIDTH),np.inf,np.float32)
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"state.npz";save_state(path,CAM,{0},{0},image,guide)
            c,seed,ids,im,gd=load_state(path,roads)
            self.assertEqual(c,CAM);self.assertEqual(seed,{0});self.assertEqual(ids,{0})
            np.testing.assert_array_equal(im,image);np.testing.assert_array_equal(gd,guide)

    def test_hints_are_bound_to_real_input_hashes(self):
        self.assertEqual(known_hints(("different",KNOWN_GRAPH),60,[12,24]),[])
        self.assertEqual(known_hints((KNOWN_SOURCE,KNOWN_GRAPH),60,[14,15]),[])
        self.assertAlmostEqual(known_hints((KNOWN_SOURCE,KNOWN_GRAPH),60,[12,24])[0][2],13440.)
        self.assertAlmostEqual(known_hints((KNOWN_SOURCE,KNOWN_GRAPH),120,[12,24])[0][2],20160.)

    def test_final_map_frame(self):
        roads=graph([(100,100),(120,100)],[(0,1)])
        renderer=FinalMap(roads)
        bg,_,_=renderer.background(CAM)
        frame,names,pois=renderer.render(CAM,{"paths":roads.xy[roads.edges]},0.,1.)
        self.assertEqual(frame.shape,(H,W,3));self.assertEqual((names,pois),(0,0))
        self.assertTrue(np.any(frame!=bg))

if __name__=="__main__":unittest.main()
