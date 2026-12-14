"""Unit checks for V8.0.2 geographic exploration and historic district map."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from shapely.geometry import box
from v802_camera import due,remember,acceptable,tour_camera
from v802_districts import DistrictContext
from v80_map import project,W,H,MAP_W,DRAW_W,FinalMap
from v63_global import global_screen

def result(c,quality=.97,components=40,frame=0):
    return dict(camera=list(c),samples=[dict(frame=frame,f1_2px=quality,f1_4px=.99,
                coverage_2px=.95,f1_1px=.93)],f1_2=quality,f1_4=.99,
                f1_1=.93,display_components=components)

class CameraTourTests(unittest.TestCase):
    def test_periodic_exploration(self):
        self.assertEqual([t for t in range(2,26,2) if due(t,2,8)],[8,16,24])
        self.assertFalse(due(8,2,0))
        self.assertTrue(due(64,2,8))
    def test_recent_history(self):
        a=SimpleNamespace()
        for x in (0,10,8000,16000,24000):remember(a,(x,0,12000,0))
        self.assertEqual(a._tour_recent,[(8000.,0.),(16000.,0.),(24000.,0.)])
    def test_quality_gate(self):
        old=result((0,0,12000,0))
        self.assertTrue(acceptable(old,result((8000,0,12000,0),.955,43),.02,.25))
        self.assertFalse(acceptable(old,result((8000,0,12000,0),.92,20),.02,.25))
        self.assertFalse(acceptable(old,result((8000,0,12000,0),.96,60),.02,.25))
        self.assertFalse(acceptable(old,result((8000,0,12000,0),frame=1),.02,.25))
    def test_search_excludes_old_center(self):
        roads=SimpleNamespace(lo=np.array([-30000.,-30000.]),hi=np.array([30000.,30000.]),
                              distances=lambda q:np.linalg.norm(q,axis=-1)*.001)
        pool=[(np.array([[-.1,0.],[.1,0.]]),False)]
        cams=global_screen(roads,pool,4,[12000.],[0.],avoid=[(0.,0.)],min_center_distance=7000.)
        self.assertTrue(cams)
        self.assertTrue(all(math.hypot(*c[:2])>=7000. for c in cams))
    def test_switch_and_keep(self):
        old=(0.,0.,12000.,0.);new=(8000.,0.,12000.,0.)
        args=SimpleNamespace(scales_km=[12],angles=[0],top=4,finalists=2,move_km=7.,
                             camera_loss=.02,component_slack=.25,_tour_recent=[old[:2]])
        targets={0:SimpleNamespace(reference=np.ones((2,2),np.uint8))}
        with patch("v802_camera.source_pool",return_value=[1]), patch("v802_camera.global_screen",return_value=[new]), \
             patch("v802_camera.Projection"), patch("v802_camera.feasibility",return_value={"potential_f1_ceiling_2px":.98}):
            with patch("v802_camera.evaluate",side_effect=[result(old),result(new,.96,32)]):
                c,p=tour_camera(None,None,targets,{},0,1,old,args,[0])
                self.assertEqual(c,new);self.assertEqual(p["reason"],"tour_quality_pass")
            with patch("v802_camera.evaluate",side_effect=[result(old),result(new,.91,20)]):
                c,p=tour_camera(None,None,targets,{},0,1,old,args,[0])
                self.assertEqual(c,old);self.assertEqual(p["reason"],"tour_kept_quality")

class DistrictTests(unittest.TestCase):
    def test_location_and_exact_rotated_viewport(self):
        dc=DistrictContext.__new__(DistrictContext)
        dc.districts=[("West",box(-10000,-10000,0,10000)),("East",box(0,-10000,10000,10000))]
        dc.draw_geoms=dc.districts;dc.lo=np.array([-10000.,-10000.]);dc.hi=-dc.lo;dc.cached=None
        c=(-1000.,0.,12000.,30.)
        info=dc.describe(c,MAP_W,H,DRAW_W)
        self.assertEqual(info["center_district"],"West")
        self.assertEqual(set(info["visible_districts"]),{"West","East"})
        np.testing.assert_allclose(project(info["corners"],c),[[0,0],[MAP_W,0],[MAP_W,H],[0,H]],atol=1)
        self.assertEqual(dc.locator(info).size,(182,216))
    def test_no_title_badge(self):
        roads=SimpleNamespace(xy=np.array([[0.,0.],[1.,0.]]),edges=np.array([[0,1]]),names=[])
        r=FinalMap(roads);frame,_,_=r.render((0.,0.,12000.,0.),{"paths":[]},0.,1.)
        self.assertTrue(np.all(frame[12:79,12:182]==[24,21,19]))

if __name__=="__main__":unittest.main()
