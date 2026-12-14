"""Synthetic V7.5 camera selection tests; no Hanoi dataset required."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from argparse import Namespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from v75_camera import sample_ids,camera_runs,guard,improves,select_run


def row(f1=.8,closed=1,thin=1,blank=0,keys=None):
    s={"all_f1_2":f1,"all_f1_4":f1,"silhouette_f1_2":f1,"silhouette_f1_4":f1,
       "thin_matches":thin,"particle_matches":1,"blank":blank}
    return {"score":s,"main":({"routed":1,"closed_routed":closed},[],set(keys or {(1,2)})),
            "details":([],{},set(),{},[],[])}


class CameraTests(unittest.TestCase):
    def test_sample_endpoints(self):
        self.assertEqual(sample_ids(0,48,5),[0,12,24,35,47])
        self.assertEqual(sample_ids(2,4,5),[2,3])
        self.assertEqual(sample_ids(2,7,1),[4])

    def test_same_camera_runs(self):
        c=(0,(0,0,100,0)); d=(0,(1,0,100,0))
        self.assertEqual(camera_runs([(0,24,c,True,2),(24,48,c,True,0),(48,60,d,False,1)]),
                         [(0,48,c,True,2),(48,60,d,False,1)])

    def test_guard(self):
        gate=lambda m: True
        old={0:row(),1:row()}
        self.assertTrue(guard(old,{0:row(.81),1:row(.82)},gate,.005)[0])
        for bad in (row(.79),row(.81,closed=0),row(.81,thin=0),row(.81,blank=1),row(.81,keys={(3,4)})):
            self.assertFalse(guard(old,{0:row(.81),1:bad},gate,.005)[0])
        self.assertFalse(guard(old,{0:row(.81)},gate,.005)[0])

    def test_improvement(self):
        self.assertFalse(improves({0:row()},{0:row()},.001))
        self.assertTrue(improves({0:row()},{0:row(.81)},.001))
        self.assertTrue(improves({0:row()},{0:row(thin=2)},.001))

    def trial(self, bad=False, locked=False):
        cam=(0,(0,0,100,0)); alt=(1,0,100,0)
        args=Namespace(v75_trials=1,v75_full_trials=1,v75_samples=2,v75_min_gain=.001,guard_slack=.005)
        old={i:row() for i in range(3)}
        probe=[{"camera":list(alt),"selected":False,"support":.99}]
        def fake(*a,**kw):
            return ({i:row(.6 if bad and i==1 else .9) for i in a[7]},object())
        with patch("v75_camera.camera_probe",return_value=probe),patch("v75_camera.run_fixed",side_effect=fake) as solve:
            selected,result,diag=select_run(None,[("Hanoi",None)],{},lambda m:True,args,1,0,3,cam,old,
                                           {i:[1] for i in old},{},[alt],locked)
            self.assertEqual(solve.call_count,0 if locked else 2)
        if bad or locked:
            self.assertEqual(selected,cam)
            self.assertIs(result,old)
            self.assertFalse(diag["accepted"])
        else:
            self.assertEqual(selected,(0,alt))
            self.assertTrue(diag["accepted"])
        self.assertEqual(diag["full_trials"],0 if locked else 1)

    def test_proxy_cannot_accept_regression_between_samples(self):
        self.trial(bad=True)

    def test_accept_verified_gain(self):
        self.trial()

    def test_lock_boundary(self):
        self.trial(locked=True)


if __name__=="__main__":
    unittest.main()
