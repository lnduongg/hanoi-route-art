import unittest
from types import SimpleNamespace
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString,box
from shapely.ops import unary_union
from src.hanoi_route_art.continuous_routing import ContinuousRouter,ContinuousResult
from src.hanoi_route_art.global_routing import beam_contour, repair, Step, missing_length, choose_global
from src.hanoi_route_art.camera import rotate_points, rotate_evaluation, camera_quality, rotated_layers


def router(coords,links,spacing=20):
    g=nx.MultiDiGraph()
    for i,(x,y) in coords.items(): g.add_node(i,x=x,y=y)
    ids,rows=[],[]
    for u,v in links:
        line=LineString([coords[u],coords[v]])
        k=g.add_edge(u,v,length=line.length)
        ids.append((u,v,k)); rows.append({'geometry':line,'length':line.length})
    edges=gpd.GeoDataFrame(rows,index=pd.MultiIndex.from_tuples(ids),geometry='geometry')
    return ContinuousRouter(g,edges,SimpleNamespace(spacing_m=spacing)),edges


class GlobalTests(unittest.TestCase):
    def test_closed_square(self):
        coords={0:(0,0),1:(100,0),2:(100,100),3:(0,100)}
        r,e=router(coords,[(0,1),(1,2),(2,3),(3,0),(1,0),(2,1),(3,2),(0,3)])
        p=np.array([coords[i] for i in (0,1,2,3)],float)
        result=beam_contour(r,p,True)
        self.assertEqual(result.gaps,0)
        self.assertEqual(result.lines[0].coords[0],result.lines[-1].coords[-1])
        for a,b in zip(result.lines,result.lines[1:]): self.assertEqual(a.coords[-1],b.coords[0])
        self.assertTrue(all(unary_union(e.geometry).buffer(1e-7).covers(p) for p in result.lines))
    def test_gap_is_not_drawn(self):
        r,e=router({0:(0,0),1:(50,0),2:(300,0),3:(350,0)},[(0,1),(2,3)])
        p=np.array([[0.,0.],[350.,0.]])
        result=beam_contour(r,p,False)
        self.assertGreater(result.gaps,0)
        self.assertTrue(result.lines)
        self.assertTrue(all(unary_union(e.geometry).buffer(1e-7).covers(p) for p in result.lines))
    def test_repair_real_path(self):
        r,_=router({0:(0,0),1:(40,0)},[(0,1),(1,0)])
        p=np.array([[0.,0.],[20.,0.],[40.,0.]])
        steps=[Step(0,1,0,None,(),0.,True),Step(1,2,None,1,(),0.,True)]
        result=repair(r,p,steps,set())
        self.assertEqual(len(result),1)
        self.assertFalse(result[0].gap)
        self.assertAlmostEqual(result[0].length,40)
    def test_choose_contours_separately(self):
        r,_=router({0:(0,0),1:(100,0),2:(0,100),3:(100,100)},[(0,1),(2,3)])
        targets=[(np.array([[0.,y],[100.,y]]),False) for y in (0.,100.)]
        result=choose_global(r,targets,(-25,125,-25,125))
        self.assertEqual(result.gaps,0)
        self.assertTrue(all(p.coords[0][1]==p.coords[-1][1] for p in result.lines))
    def test_missing_length(self):
        targets=[(np.array([[0.,0.],[100.,0.]]),False)]
        result=ContinuousResult([LineString([(0,0),(50,0)])],50,1,2)
        total,missing=missing_length(targets,result,(-50,150,-50,50))
        self.assertAlmostEqual(total,100)
        self.assertGreater(missing,45)
        self.assertLess(missing,50)
    def test_camera_roundtrip(self):
        bounds=(-150,150,-100,100)
        p=np.array([[-70.,-20.],[70.,20.]])
        q=rotate_points(p,bounds,30)
        result=ContinuousResult([LineString(q)],LineString(q).length,0,1)
        targets=[(q,False)]
        t,r=rotate_evaluation(targets,result,bounds,30)
        np.testing.assert_allclose(t[0][0],p,atol=1e-8)
        np.testing.assert_allclose(np.array(r.lines[0].coords),p,atol=1e-8)
        self.assertAlmostEqual(camera_quality(targets,result,bounds,30)['score'],100)
    def test_rotated_map_layers(self):
        bounds=(-150,150,-100,100)
        g=gpd.GeoDataFrame({'geometry':[LineString([(0,0),(0,100)]),LineString([(1000,1000),(1100,1100)])]},crs='EPSG:32648')
        d=gpd.GeoDataFrame({'geometry':[box(-500,-500,500,500)]},crs=g.crs)
        roads,areas,water=rotated_layers(g,d,None,bounds,90)
        self.assertEqual(len(roads),1)
        np.testing.assert_allclose(np.array(roads.geometry.iloc[0].coords),[[0,0],[100,0]],atol=1e-8)
        self.assertIsNone(water)
        self.assertEqual(len(areas),1)

if __name__=='__main__': unittest.main()
