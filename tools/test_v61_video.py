import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from v61_video import cleanup, choose, repair_missing

class Tests(unittest.TestCase):
    def test_spike_removed(self):
        roads=SimpleNamespace(xy=np.array([[0.,0.],[50.,0.],[50.,40.],[100.,0.]]))
        target=np.column_stack((np.linspace(0,100,101),np.zeros(101)))
        c,old,new=cleanup(roads,[0,1,2,1,3],target,10.,False)
        self.assertEqual(c,[0,1,3]); self.assertLess(new[2],old[2]); self.assertEqual(new[3],0)
        self.assertFalse(np.any((old[0]<=5)&(new[0]>5)))
    def test_required_spike_preserved(self):
        roads=SimpleNamespace(xy=np.array([[0.,0.],[50.,0.],[50.,40.],[100.,0.]]))
        target=np.array([[0.,0.],[50.,0.],[50.,40.],[100.,0.]])
        c,_,_=cleanup(roads,[0,1,2,1,3],target,10.,False)
        self.assertEqual(c,[0,1,2,1,3])
    def test_closed_contour_preserved(self):
        roads=SimpleNamespace(xy=np.array([[0.,0.],[50.,0.],[50.,50.],[0.,50.],[80.,0.]]))
        target=np.array([[0.,0.],[50.,0.],[50.,50.],[0.,50.],[0.,0.]])
        c,_,_=cleanup(roads,[0,1,4,1,2,3,0],target,10.,True)
        self.assertEqual(c,[0,1,2,3,0])
    def test_camera_hysteresis(self):
        a=(0.,0.,100.,0.); b=(1.,0.,100.,0.)
        def ev(roads,cs,c,clean): return ({'score':.90 if c==a else .92,'coverage':.95,'routed':1,'contours':1},[],set())
        with patch('v61_video.screen',return_value=[b]),patch('v61_video.evaluate',side_effect=ev):
            selected,_=choose([('sample',object())],[[object()]],(0,a),1,.045)
        self.assertEqual(selected,(0,a))
    def test_bad_camera_replaced(self):
        a=(0.,0.,100.,0.); b=(1.,0.,100.,0.)
        def ev(roads,cs,c,clean): return ({'score':.90 if c==a else .92,'coverage':.70 if c==a else .95,'routed':1,'contours':1},[],set())
        with patch('v61_video.screen',return_value=[b]),patch('v61_video.evaluate',side_effect=ev):
            selected,_=choose([('sample',object())],[[object()]],(0,a),1,.045)
        self.assertEqual(selected,(0,b))

    def test_repair_rejects_distant_route(self):
        roads=SimpleNamespace(xy=np.array([[0.,0.],[100.,0.],[0.,100.],[100.,100.]]))
        target=np.column_stack((np.linspace(0,100,101),np.zeros(101)))
        with patch('v61_video.route',return_value=[2,3]):
            self.assertIsNone(repair_missing(roads,target,False,10.,target))
    def test_repair_accepts_accurate_route(self):
        roads=SimpleNamespace(xy=np.array([[0.,0.],[100.,0.]]))
        target=np.column_stack((np.linspace(0,100,101),np.zeros(101)))
        with patch('v61_video.route',return_value=[1,0]):
            self.assertEqual(repair_missing(roads,target,False,10.,target),[1,0])

if __name__=='__main__': unittest.main()
