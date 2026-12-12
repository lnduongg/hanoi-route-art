"""Offline tests for district selection, strict routing, labels and quality."""
import unittest
from types import SimpleNamespace
from dataclasses import replace

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import LineString, box

from src.hanoi_route_art.config import CRS,load_preset
from src.hanoi_route_art.district_engine import DISTRICTS,slug,select_districts,strict_subgraph,choose_canvas
from src.hanoi_route_art.smart_routing import LocalRouter,RouteResult
from src.hanoi_route_art.quality import quality,select_sequence
from src.hanoi_route_art.map_layers import road_name,road_class,place_label,draw_background,draw_route,style_for
from src.hanoi_route_art.district_cli import pixel_contours
from src.hanoi_route_art.panel_renderer import compose


def fixture_graph():
    g = nx.MultiDiGraph(crs=CRS)
    xy = {0:(0.,0.),1:(100.,0.),2:(200.,0.),3:(100.,300.)}
    for n,(x,y) in xy.items():
        g.add_node(n,x=x,y=y)
    rows,index = [],[]
    for u,v in ((0,1),(1,2),(0,3),(3,2)):
        for a,b in ((u,v),(v,u)):
            line = LineString([xy[a],xy[b]])
            key = g.add_edge(a,b,length=line.length)
            index.append((a,b,key))
            rows.append({"geometry":line,"length":line.length,
                         "name":"Phố Huế","highway":"secondary"})
    # A geometry with both endpoints inside the polygon but a large excursion.
    line = LineString([xy[0],(100.,-300.),xy[2]])
    key = g.add_edge(0,2,length=line.length)
    index.append((0,2,key))
    rows.append({"geometry":line,"length":line.length,"name":"Outside","highway":"service"})
    edges = gpd.GeoDataFrame(rows,index=pd.MultiIndex.from_tuples(index),
                             geometry="geometry",crs=CRS)
    return g,edges


class DistrictPipelineTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(slug("Quận Đống Đa"),"dong_da")
        self.assertEqual(slug("Ba Dinh District"),"ba_dinh")
        self.assertEqual(road_name(["Phố Huế","Phố Huế"]),"Phố Huế")
        self.assertIsNone(road_name(["A","B"]))
        self.assertIsNone(road_name(None))
        self.assertEqual(road_class(["residential","primary"]),"major")

    def test_twelve_historical_areas(self):
        rows = [{"shapeName":"Quận "+name,
                 "geometry":box(500000+i*2000,2300000,500000+i*2000+1000,2301000)}
                for i,name in enumerate(DISTRICTS.values())]
        frame = gpd.GeoDataFrame(rows,crs=CRS)
        city = box(499000,2299000,525000,2302000)
        result = select_districts(frame,city)
        self.assertEqual(set(result.district_id),set(DISTRICTS))
        with self.assertRaises(ValueError):
            select_districts(frame.iloc[:-1],city)

    def test_strict_graph_geometry(self):
        g,edges = fixture_graph()
        polygon = box(-10,-10,210,10)
        sub,subset = strict_subgraph(g,edges,polygon)
        self.assertEqual(set(sub.nodes),{0,1,2})
        self.assertEqual(sub.number_of_edges(),4)
        self.assertTrue(all(polygon.covers(line) for line in subset.geometry))
        self.assertEqual(g.number_of_edges(),9)

    def test_fixed_canvas(self):
        p = box(0,0,3000,2000)
        points = [(x,y) for x in range(100,3000,100) for y in range(100,2000,100)]
        a = choose_canvas(p,points)
        b = choose_canvas(p,points[::-1])
        self.assertEqual(a,b)
        l,r,bot,t = a
        self.assertAlmostEqual((r-l)/(t-bot),1.5)
        self.assertTrue(p.covers(box(l,bot,r,t)))

    def test_local_route_and_detour_rejection(self):
        g,edges = fixture_graph()
        preset = replace(load_preset("urban"),spacing_m=100.,tolerance_m=20.,lazy_costs=True)
        router = LocalRouter(g,edges,preset)
        start,end = np.array([0.,0.]),np.array([200.,0.])
        result = router.route_segment(start,end,[(0,0.)],[(2,0.)])
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[3],200.)
        g.remove_edges_from([(0,1),(1,0),(1,2),(2,1)])
        # Only the upper and lower excursions remain; neither is in the corridor.
        self.assertIsNone(router.route_segment(start,end,[(0,0.)],[(2,0.)]))

    def test_score_and_blank(self):
        bounds = (0.,300.,0.,200.)
        p = np.array([[20.,100.],[280.,100.]])
        good = RouteResult([LineString(p)],260.,0,1)
        far = RouteResult([LineString(p+[0,50])],260.,0,1)
        self.assertAlmostEqual(quality([(p,False)],good,bounds)["score"],100.)
        self.assertLess(quality([(p,False)],far,bounds)["score"],30.)
        self.assertEqual(quality([(p,False)],RouteResult([],0,1,1),bounds)["score"],0.)
        self.assertTrue(quality([],RouteResult([],0,0,0),bounds)["blank"])

    def test_dp(self):
        self.assertEqual(select_sequence([[90,89],[89,90],[90,89]],12),[0,0,0])
        self.assertEqual(select_sequence([[100,0],[0,100]],12),[0,1])

    def test_frame_border_and_labels(self):
        mask = np.zeros((80,120),np.uint8)
        mask[:,:60] = 255
        contours = pixel_contours(mask)
        self.assertEqual(len(contours),1)
        self.assertFalse(contours[0][1])
        image = Image.new("RGB",(300,100))
        used = []
        self.assertTrue(place_label(image,used,"Đống Đa",(150,50),18,"white"))
        self.assertFalse(place_label(image,used,"Phố Huế",(150,50),18,"white"))

    def test_render_1080p(self):
        g,edges = fixture_graph()
        districts = gpd.GeoDataFrame([{"district_id":"dong_da","name_vi":"Đống Đa",
                                      "geometry":box(-50,-30,250,170)}],crs=CRS)
        bounds = (-50.,250.,-30.,170.)
        style = style_for("cinematic")
        base = draw_background(edges,districts,bounds,style)
        p = np.array([[0.,0.],[100.,0.]])
        result = RouteResult([LineString(p)],100.,0,1)
        image = draw_route(base,result,[(p,False)],bounds,style)
        panel = compose(image,SimpleNamespace(key="dong_da",name="Đống Đa"),
                        result,{"score":100.},districts)
        self.assertEqual(panel.size,(1920,1080))
        self.assertNotEqual(image.tobytes(),base.tobytes())


if __name__=="__main__":
    unittest.main()
