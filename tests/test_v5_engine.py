import unittest
from types import SimpleNamespace
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import unary_union
from src.hanoi_route_art.v5_engine import (search_links, route_contour, repair_gaps, breaks,
    contour_change, contour_signature, select_adaptive, Step)


def router(coords,edges,spacing=20.):
    graph = nx.MultiDiGraph()
    for n,p in coords.items():
        graph.add_node(n,x=p[0],y=p[1])
    for u,v in edges:
        geom = LineString([coords[u],coords[v]])
        graph.add_edge(u,v,geometry=geom,length=geom.length)
    nodes = list(coords)
    return SimpleNamespace(graph=graph,nodes=nodes,xy={n:np.asarray(p) for n,p in coords.items()},
                           spacing=spacing,tree=cKDTree([coords[n] for n in nodes]))


class V5Tests(unittest.TestCase):
    def test_directed_paths(self):
        r = router({0:(0,0),1:(20,0),2:(40,0)},[(0,1),(1,2)])
        t = LineString([(0,0),(40,0)])
        result = search_links(r,t,0,[(1,0),(2,0)],1.1,set())
        self.assertEqual(result[2][2],40)
        self.assertEqual(search_links(r,t,2,[(0,0)],1.1,set()),{})
    def test_no_shortcuts(self):
        r = router({0:(0,0),1:(20,100),2:(40,0)},[(0,1),(1,2)])
        self.assertEqual(search_links(r,LineString([(0,0),(40,0)]),0,[(2,0)],1.1,set()),{})
    def test_closed_square(self):
        coords = {0:(0,0),1:(20,0),2:(20,20),3:(0,20)}
        r = router(coords,[(0,1),(1,2),(2,3),(3,0)])
        p = np.array(list(coords.values()),float)
        result = route_contour(r,p,True)
        self.assertEqual(result.gaps,0)
        self.assertEqual(breaks(result,True),0)
        self.assertAlmostEqual(result.length,80.)
    def test_disconnected(self):
        r = router({0:(0,0),1:(20,0),2:(300,0),3:(320,0)},[(0,1),(2,3)])
        result = route_contour(r,np.array([[0.,0.],[320.,0.]]),False)
        self.assertGreater(result.gaps,0)
        self.assertTrue(result.lines)
        real = unary_union([d['geometry'] for _,_,d in r.graph.edges(data=True)])
        self.assertTrue(all(real.buffer(1e-7).covers(p) for p in result.lines))
    def test_repair(self):
        r = router({0:(0,0),1:(20,0),2:(40,0)},[(0,1),(1,2)])
        p = np.array([[0.,0.],[20.,0.],[40.,0.]])
        steps = [Step(0,1,0,None,(),0.,True),Step(1,2,None,2,(),0.,True)]
        result = repair_gaps(r,p,steps,set(),False)
        self.assertEqual(len(result),1)
        self.assertFalse(result[0].gap)
        self.assertEqual(result[0].length,40)
    def test_temporal(self):
        a = [(np.array([[10,10],[10,90]]),False)]
        b = [(np.array([[12,10],[12,90]]),False)]
        c = [(np.array([[300,10],[300,90]]),False)]
        self.assertEqual(contour_change(a,b),0.)
        self.assertEqual(contour_change(a,c),1.)
        self.assertEqual(contour_change([],[]),0.)
        self.assertNotEqual(contour_signature(a),contour_signature(b))
    def test_adaptive(self):
        a,b = 'a:00','b:00'
        self.assertEqual(select_adaptive([{a:90,b:89},{a:89,b:90}]),[a,a])
        self.assertEqual(select_adaptive([{a:95,b:70},{a:60,b:85}]),[a,b])
        self.assertEqual(select_adaptive([{a:95,b:75},{a:75,b:80}],changes=[0.,.9]),[a,b])
        self.assertEqual(select_adaptive([{a:95},{b:80}]),[a,b])
    def test_short_block_weight(self):
        a,b = 'a:00','b:00'
        self.assertEqual(select_adaptive([{a:95,b:75},{a:70,b:80}],weights=[1.,.1]),[a,a])

if __name__ == '__main__': unittest.main()
