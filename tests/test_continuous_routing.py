import unittest
from types import SimpleNamespace
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString
from shapely.ops import unary_union
from src.hanoi_route_art.continuous_routing import ContinuousRouter,subdivide


def fixture(coords,links):
    graph=nx.MultiDiGraph()
    for n,(x,y) in coords.items():
        graph.add_node(n,x=x,y=y)
    rows=[]; ids=[]
    for u,v,points in links:
        line=LineString(points)
        k=graph.add_edge(u,v,length=line.length)
        ids.append((u,v,k)); rows.append({'geometry':line,'length':line.length})
    return graph,gpd.GeoDataFrame(rows,index=pd.MultiIndex.from_tuples(ids),geometry='geometry')


class ContinuousTests(unittest.TestCase):
    def test_long_edge_split_keeps_real_geometry_and_reverses(self):
        g,e=fixture({0:(0,0),1:(200,0)},[(0,1,[(0,0),(100,10),(200,0)]),(1,0,[(200,0),(100,10),(0,0)])])
        d=subdivide(g,e,25)
        self.assertGreater(len(d),2)
        self.assertTrue(nx.is_strongly_connected(d))
        source=unary_union(e.geometry).buffer(1e-7)
        self.assertTrue(all(source.covers(a['geometry']) for _,_,a in d.edges(data=True)))
        self.assertAlmostEqual(sum(a['length'] for _,_,a in d.edges(data=True)),sum(e.length))
        self.assertEqual(len(g),2)
    def test_route_along_long_edge_has_no_gaps(self):
        g,e=fixture({0:(0,0),1:(400,0)},[(0,1,[(0,0),(400,0)]),(1,0,[(400,0),(0,0)])])
        router=ContinuousRouter(g,e,SimpleNamespace(spacing_m=25))
        route=router.route_paths([(np.array([[20.,0.],[380.,0.]]),False)])
        self.assertEqual(route.gaps,0)
        self.assertGreater(route.length,325)
        for a,b in zip(route.lines,route.lines[1:]):
            self.assertEqual(a.coords[-1],b.coords[0])
    def test_disconnected_crossing_not_joined(self):
        g,e=fixture({0:(0,0),1:(100,0),2:(50,-50),3:(50,50)},[(0,1,[(0,0),(100,0)]),(2,3,[(50,-50),(50,50)])])
        d=subdivide(g,e,10)
        self.assertFalse(nx.has_path(d,0,3))
    def test_impossible_gap_not_fake(self):
        g,e=fixture({0:(0,0),1:(50,0),2:(300,0),3:(350,0)},[(0,1,[(0,0),(50,0)]),(2,3,[(300,0),(350,0)])])
        r=ContinuousRouter(g,e,SimpleNamespace(spacing_m=20)).route_paths([(np.array([[0.,0.],[350.,0.]]),False)])
        self.assertGreater(r.gaps,0)
        self.assertTrue(all(unary_union(e.geometry).buffer(1e-7).covers(line) for line in r.lines))
    def test_closed_square(self):
        coords={0:(0,0),1:(100,0),2:(100,100),3:(0,100)}
        links=[(u,v,[coords[u],coords[v]]) for u,v in ((0,1),(1,2),(2,3),(3,0),(1,0),(2,1),(3,2),(0,3))]
        g,e=fixture(coords,links)
        p=np.array([coords[n] for n in (0,1,2,3,0)],dtype=float)
        r=ContinuousRouter(g,e,SimpleNamespace(spacing_m=20)).route_paths([(p,True)])
        self.assertEqual(r.gaps,0)
        self.assertEqual(r.lines[0].coords[0],r.lines[-1].coords[-1])


if __name__=='__main__': unittest.main()
