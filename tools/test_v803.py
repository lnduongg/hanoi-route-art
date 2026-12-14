"""Tests for compact map policy, viewport novelty and actual road districts."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from shapely.geometry import box
from v803_camera import scale_bands,overlap_fraction,choose_compact,comparable
from v80_map import FinalMap,MAP_W,W,H,DRAW_W,project
from v802_districts import DistrictContext

def result(c,f2=.94,f4=.98,components=25,frame=0):
    return dict(camera=list(c),samples=[dict(frame=frame,f1_2px=f2,f1_4px=f4,
                f1_1px=.89,coverage_2px=.93)],f1_2=f2,f1_4=f4,f1_1=.89,
                display_components=components)

def args():
    return SimpleNamespace(scales_km=[6,8,10,12,16],angles=[0],top=4,finalists=2,
        probes=1,move_km=5.5,block_seconds=2.,explore_seconds=2.,
        compact_min_f1=.92,compact_min_f4=.97,max_view_overlap=.55,camera_loss=.03,
        component_slack=.35,camera_loss_fine=.075,_tour_recent=[])

class CompactTests(unittest.TestCase):
    def test_scale_bands(self):
        self.assertEqual(scale_bands([16,6,8,12,10]),[[6000.,8000.],[10000.,12000.],[16000.]])
    def test_fine_scale_band(self):
        self.assertEqual(scale_bands([12,4,5,6,8,10]),[[4000.,5000.],[6000.,8000.],[10000.,12000.]])
    def test_recorded_v803_candidate(self):
        # Exact two-probe measurements from the uploaded V8.0.3 plan (64s).
        a=args();old=dict(samples=[
            dict(frame=48,f1_1px=.8489969048308996,f1_2px=.9531432702074494,f1_4px=.9880159786950733,coverage_2px=.9307017543859649),
            dict(frame=71,f1_1px=.874914582503504,f1_2px=.9622549721360865,f1_4px=.9902359641985353,coverage_2px=.9395648670427076)],
            display_components=38.)
        new=dict(samples=[
            dict(frame=48,f1_1px=.8137759264825869,f1_2px=.9433901682522386,f1_4px=.9898094816127603,coverage_2px=.9307017543859649),
            dict(frame=71,f1_1px=.8028549672561036,f1_2px=.9433716855619609,f1_4px=.9894136807817591,coverage_2px=.9129734085414988)],
            display_components=46.)
        a.camera_loss_fine=.045
        self.assertFalse(comparable(old,new,a))
        a.camera_loss_fine=.075
        self.assertTrue(comparable(old,new,a))
        new["samples"][1]["f1_2px"]=.90
        self.assertFalse(comparable(old,new,a))
    def test_overlap_accounts_for_scale_and_rotation(self):
        a=(0.,0.,8000.,0.)
        self.assertAlmostEqual(overlap_fraction(a,a),1.)
        self.assertAlmostEqual(overlap_fraction(a,(0.,0.,16000.,0.)),1.)
        self.assertLess(overlap_fraction(a,(5500.,0.,8000.,15.)),.55)
        self.assertEqual(overlap_fraction(a,(50000.,0.,8000.,0.)),0.)
    def test_small_scale_stops_search(self):
        a=args();small=(0.,0.,8000.,0.)
        targets={0:SimpleNamespace(reference=np.ones((2,2),np.uint8))}
        with patch("v803_camera.source_pool",return_value=[1]), \
             patch("v803_camera.global_screen",return_value=[small]) as search, \
             patch("v803_camera.evaluate",return_value=result(small)):
            c,p=choose_compact(None,None,targets,{},0,1,None,a,60.)
            self.assertEqual(c,small);self.assertEqual(p["reason"],"compact_quality_pass")
            self.assertEqual(search.call_count,1)
    def test_fallback_wider_when_small_fails(self):
        a=args();small=(0.,0.,8000.,0.);medium=(0.,0.,10000.,0.)
        targets={0:SimpleNamespace(reference=np.ones((2,2),np.uint8))}
        with patch("v803_camera.source_pool",return_value=[1]), \
             patch("v803_camera.global_screen",side_effect=[[small],[medium]]), \
             patch("v803_camera.evaluate",side_effect=[result(small,.89),result(medium,.94)]):
            c,p=choose_compact(None,None,targets,{},0,1,None,a,60.)
            self.assertEqual(c,medium);self.assertEqual(len(p["candidates"]),2)
    def test_tour_rejects_same_view(self):
        a=args();old=(0.,0.,8000.,0.);wide=(0.,0.,16000.,0.)
        targets={0:SimpleNamespace(reference=np.ones((2,2),np.uint8))}
        with patch("v803_camera.source_pool",return_value=[1]), \
             patch("v803_camera.global_screen",return_value=[wide]), \
             patch("v803_camera.evaluate",return_value=result(old)):
            c,p=choose_compact(None,None,targets,{},0,1,old,a,64.)
            self.assertEqual(c,old);self.assertEqual(p["reason"],"tour_kept_quality")
    def test_tour_quality_guard(self):
        a=args();old=result((0.,0.,8000.,0.),.97)
        self.assertTrue(comparable(old,result((6000.,0.,8000.,0.),.95),a))
        self.assertFalse(comparable(old,result((6000.,0.,8000.,0.),.92),a))
        self.assertFalse(comparable(old,result((6000.,0.,8000.,0.),.95,components=60),a))

class SidebarTests(unittest.TestCase):
    def test_active_areas_are_based_on_selected_roads_not_viewport(self):
        r=FinalMap(SimpleNamespace(xy=np.zeros((0,2)),edges=np.empty((0,2),np.int64),names=[]))
        d=DistrictContext.__new__(DistrictContext)
        d.districts=[("West",box(-100,-100,0,100)),("East",box(0,-100,100,100))]
        r.district_context=d
        paths=np.array([[[-90.,0.],[-70.,0.]],[[10.,0.],[20.,0.]],[[30.,0.],[40.,0.]]])
        self.assertEqual(r.areas(paths[:1]),[("West",20.)])
        self.assertEqual(dict(r.areas(paths)),{"West":20.,"East":20.})
    def test_area_history_is_stable(self):
        r=FinalMap(SimpleNamespace(xy=np.zeros((0,2)),edges=np.empty((0,2),np.int64),names=[]))
        r.remember_areas(["West","East"])
        r.remember_areas(["East","West"])
        self.assertEqual(r.history,["West","East"])
        r.remember_areas(["East","North"])
        self.assertEqual(r.history,["West","East","North"])
    def test_projection_leaves_sidebar_outside_source_art(self):
        p=project(np.array([[-4000.,0.],[4000.,0.]]),(0.,0.,8000.,0.))
        self.assertGreaterEqual(p[0,0],0);self.assertLess(p[1,0],MAP_W)
        self.assertEqual(project(np.array([[0.,0.]]),(0.,0.,8000.,0.)).tolist(),[[MAP_W//2,H//2]])
        self.assertEqual((W,MAP_W,H),(1280,960,720))
if __name__=="__main__":unittest.main()
