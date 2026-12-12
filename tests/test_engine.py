"""Synthetic tests: no downloads or user media required."""
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import sys

import cv2
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import LineString, box

from src.hanoi_route_art.config import load_preset
from src.hanoi_route_art.map_engine import fit_bounds, load_map
from src.hanoi_route_art.contour_engine import (
    extract_visible_contours, clip_to_boundary, resample_contour, read_paths,
)
from src.hanoi_route_art.routing_engine import FastContourRouter
from src.hanoi_route_art.renderer import render


class ContourTests(unittest.TestCase):
    def test_presets_and_bounds(self):
        for name in ("urban", "extended", "full_hanoi"):
            p = load_preset(name)
            self.assertGreater(p.spacing_m, 0)
        l,r,b,t = fit_bounds((0,0,80,100))
        self.assertAlmostEqual((r-l)/(t-b),1.5)
        self.assertLessEqual(l,0)
        self.assertGreaterEqual(r,80)
        self.assertLessEqual(b,0)
        self.assertGreaterEqual(t,100)

    def test_uniform_frame(self):
        for value in (False,True):
            paths,_ = extract_visible_contours(np.full((80,100),value),(0,0,100,80))
            self.assertEqual(paths,[])

    def test_closed_interior(self):
        mask = np.zeros((80,100),dtype=bool)
        mask[20:60,25:75] = True
        paths,removed = extract_visible_contours(mask,(0,0,100,80))
        self.assertEqual(len(paths),1)
        self.assertTrue(paths[0][1])
        self.assertEqual(removed,0)

    def test_border_removed(self):
        mask = np.zeros((80,100),dtype=bool)
        mask[:,:50] = True
        paths,removed = extract_visible_contours(mask,(0,0,100,80))
        self.assertEqual(len(paths),1)
        self.assertFalse(paths[0][1])
        self.assertGreater(removed,0)
        self.assertTrue(np.all(paths[0][0][:,0]==49))

    def test_padded_source_border_removed(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)/"frame.png"
            image = np.zeros((80,80),np.uint8)
            image[:,:40] = 255
            cv2.imwrite(str(p),image)
            paths,original,removed = read_paths(p,(0,480,0,320))
            self.assertEqual(original,1)
            self.assertEqual(len(paths),1)
            self.assertFalse(paths[0][1])
            self.assertGreater(removed,0)
            self.assertLess(np.ptp(paths[0][0][:,0]),1)

    def test_boundary_clips_without_closing(self):
        pts = np.array([[-10.,5.],[5.,5.],[20.,5.]])
        parts = clip_to_boundary(pts,False,box(0,0,10,10))
        self.assertEqual(len(parts),1)
        self.assertFalse(parts[0][1])
        np.testing.assert_allclose(parts[0][0][[0,-1]],[[0,5],[10,5]])

    def test_spacing(self):
        pts = resample_contour(np.array([[0.,0.],[10.,0.]]),3.)
        self.assertLessEqual(np.linalg.norm(np.diff(pts,axis=0),axis=1).max(),3.)
        np.testing.assert_allclose(pts[[0,-1]],[[0,0],[10,0]])


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.g = nx.MultiDiGraph()
        xy = {0:(0.,0.),1:(100.,0.),2:(100.,100.),3:(0.,100.),4:(100.,-20.)}
        for n,(x,y) in xy.items():
            self.g.add_node(n,x=x,y=y)
        rows,index = [],[]
        for u,v in ((0,1),(1,2),(2,3),(3,0),(1,4)):
            for a,b in ((u,v),(v,u)):
                line = LineString([xy[a],xy[b]])
                k = self.g.add_edge(a,b,length=line.length)
                index.append((a,b,k))
                rows.append({"geometry":line,"length":line.length})
        # Parallel edge with a detour tests cheapest real geometry selection.
        line = LineString([xy[0],(50.,-50.),xy[1]])
        k = self.g.add_edge(0,1,length=line.length)
        rows.append({"geometry":line,"length":line.length})
        index.append((0,1,k))
        self.edges = gpd.GeoDataFrame(rows,index=pd.MultiIndex.from_tuples(index),geometry="geometry",crs="EPSG:32648")
        self.p = load_preset("urban")

    def test_dead_end_and_closed_route(self):
        router = FastContourRouter(self.g,self.edges,self.p)
        self.assertNotIn(4,router.snap_nodes)
        waypoints = np.array([[0.,0.],[100.,0.],[100.,100.],[0.,100.],[0.,0.]])
        runs,rejected = router.snap_runs(waypoints,True)
        route,_,length = router.route(*runs[0])
        self.assertEqual(rejected,0)
        self.assertEqual(route,[0,1,2,3,0])
        self.assertAlmostEqual(length,400.)

    def test_lazy_cost_matches_vectorized(self):
        a = FastContourRouter(self.g,self.edges,self.p)
        b = FastContourRouter(self.g,self.edges,replace(self.p,lazy_costs=True))
        start,end = np.array([0.,0.]),np.array([100.,50.])
        f,h = a._cost_function(start,end),b._cost_function(start,end)
        for row in range(len(self.edges)):
            self.assertAlmostEqual(f(row),h(row),places=8)
        waypoints = np.array([[0.,0.],[100.,0.],[100.,100.]])
        for router in (a,b):
            run = router.snap_runs(waypoints,False)[0][0]
            self.assertEqual(router.route(*run)[0],[0,1,2])

    def test_far_snap_gap_not_joined(self):
        router = FastContourRouter(self.g,self.edges,replace(self.p,max_snap_m=30.))
        points = np.array([[0.,0.],[100.,0.],[500.,500.],[100.,100.],[0.,100.]])
        runs,rejected = router.snap_runs(points,False)
        self.assertEqual(rejected,1)
        self.assertEqual([r[1] for r in runs],[[0,1],[2,3]])

    def test_closed_gap_becomes_open(self):
        router = FastContourRouter(self.g,self.edges,replace(self.p,max_snap_m=30.))
        points = np.array([[0.,0.],[100.,0.],[500.,500.],[100.,100.],[0.,0.]])
        runs,rejected = router.snap_runs(points,True)
        self.assertEqual(rejected,1)
        self.assertEqual(len(runs),1)
        self.assertFalse(runs[0][2])
        self.assertEqual(runs[0][1],[2,0,1])

    def test_render_outputs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            points = np.array([[0.,0.],[100.,0.]])
            render(self.edges,[LineString(points)],[points],(-30,130,-20,100),path/"clean.png",path/"debug.png")
            for name in ("clean.png","debug.png"):
                with Image.open(path/name) as image:
                    self.assertEqual(image.size,(1920,1280))


if __name__ == "__main__":
    unittest.main()
