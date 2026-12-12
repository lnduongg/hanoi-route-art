"""Synthetic regressions for V5.2 (no live map or network needed)."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString,box
from src.hanoi_route_art.config import CRS,load_preset
from src.hanoi_route_art import v52_engine as e
from src.hanoi_route_art.v5_engine import breaks
from src.hanoi_route_art.global_routing import Step
from src.hanoi_route_art.continuous_routing import ContinuousResult
from src.hanoi_route_art.district_engine import District
from src.hanoi_route_art.prepared_cache import save,load
from tests.test_v5_engine import router


class V52Tests(unittest.TestCase):
    def test_length_uniform_preserves_corner(self):
        p=np.array([[0.,0.],[3.,0.],[3.,4.],[10.,4.]])
        grid=e.Intervals(p,5.,False)
        self.assertEqual(grid.n,3)
        self.assertAlmostEqual(grid.target(0,3).length,14.)
        self.assertTrue(grid.target(0,1).covers(LineString([(0,0),(3,0)])))

    def test_directed_closed(self):
        xy={0:(0,0),1:(20,0),2:(20,20),3:(0,20)}
        r=router(xy,[(0,1),(1,2),(2,3),(3,0)])
        result,_=e.route_contour(r,np.array(list(xy.values()),float),True)
        self.assertEqual(result.gaps,0)
        self.assertEqual(breaks(result,True),0)
        self.assertAlmostEqual(result.length,80.)

    def test_seam_repair(self):
        xy={0:(0,0),1:(20,0),2:(20,20),3:(0,20)}
        r=router(xy,[(0,1),(1,2),(2,3),(3,0)])
        grid=e.Intervals(np.array(list(xy.values()),float),20.,True)
        steps=[Step(0,1,0,1,(),0.,True),
               Step(1,2,1,2,(r.graph[1][2][0]["geometry"],),20.),
               Step(2,3,2,3,(r.graph[2][3][0]["geometry"],),20.),
               Step(3,4,3,0,(),0.,True)]
        result,count=e.repair(r,grid,steps,set(),True)
        self.assertEqual(count,2)
        self.assertFalse(any(s.gap for s in result))
        self.assertEqual(result[-1].end,result[0].start)

    def test_disconnected_no_fake_edges(self):
        r=router({0:(0,0),1:(20,0),2:(300,0),3:(320,0)},[(0,1),(2,3)])
        result,_=e.route_contour(r,np.array([[0.,0.],[320.,0.]]),False)
        self.assertGreater(result.gaps,0)
        allowed={d["geometry"].wkb for _,_,d in r.graph.edges(data=True)}
        self.assertTrue(all(g.wkb in allowed for g in result.lines))

    def test_near_reuse_and_reject(self):
        r=router({0:(0,0),1:(20,0),2:(40,0)},[(0,1),(1,2)])
        p=np.array([[0.,0.],[40.,0.]])
        result=ContinuousResult([r.graph[0][1][0]["geometry"],r.graph[1][2][0]["geometry"]],40.,0,2)
        entry=e.CachedContour(p,False,result,0)
        bounds=(-20.,60.,-30.,30.)
        with patch.object(e,"camera_quality",return_value={"coverage":.95,"precision":.95,"score":92.}):
            self.assertIsNotNone(e.reuse_candidate(r,p+[0,1],False,[entry],bounds,0))
            self.assertIsNone(e.reuse_candidate(r,p+[0,15],False,[entry],bounds,0))
            self.assertIsNone(e.reuse_candidate(r,p+[0,1],True,[entry],bounds,0))
        with patch.object(e,"camera_quality",return_value={"coverage":.2,"precision":.95,"score":40.}):
            self.assertIsNone(e.reuse_candidate(r,p+[0,1],False,[entry],bounds,0))

    def test_canonical_closed_and_scene(self):
        p=np.array([[0.,0.],[20.,0.],[20.,20.],[0.,20.]])
        self.assertEqual(e.canonical_key(p,True),e.canonical_key(np.roll(p,1,axis=0),True))
        self.assertFalse(e.scene_reset([(p,True)],[(p+1,True)],.70))
        self.assertTrue(e.scene_reset([(p,True)],[],.50))
        self.assertTrue(e.scene_reset([(p,True)],[(p+100,True)],.99))

    def test_prepared_roundtrip(self):
        r=router({0:(0,0),1:(20,0),2:(40,0)},[(0,1),(1,2)])
        polygon=box(-10,-10,50,30)
        gpd_frame=gpd.GeoDataFrame([{"district_id":"test","name_vi":"Test","geometry":polygon}],crs=CRS)
        roads=gpd.GeoDataFrame([{"geometry":r.graph[0][1][0]["geometry"],"name":"Road","highway":"residential"}],crs=CRS)
        d=District("test","Test",polygon,None,None,(-10.,50.,-10.,30.),load_preset("urban"),r)
        project=SimpleNamespace(contexts=[d],map_edges=roads,failures={})
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"prepared.sqlite"
            save(path,project,"test")
            contexts,edges,failures=load(path,"test",gpd_frame)
            cached=contexts[0].router
            self.assertEqual(list(cached.graph.edges()),list(r.graph.edges()))
            self.assertEqual(cached.tree.query([20,0])[1],1)
            self.assertEqual(edges.geometry.iloc[0].wkb,roads.geometry.iloc[0].wkb)
            self.assertEqual(failures,{})
            with self.assertRaises(ValueError):
                load(path,"wrong",gpd_frame)


if __name__=="__main__":
    unittest.main()
