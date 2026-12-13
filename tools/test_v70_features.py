import unittest
import cv2
import numpy as np

from v70_features import (WIDTH, HEIGHT, source_mask, extract, legacy_features,
                          target_raster, reference_boundary, agreement,
                          skeleton_paths, border_runs)


class FeatureTests(unittest.TestCase):
    def blank(self):
        return np.zeros((HEIGHT,WIDTH),np.uint8)

    def test_blank_and_white(self):
        for value in (0,1):
            m=self.blank()+value
            f,_=extract(m)
            self.assertEqual(len(f),0)
            self.assertEqual(int(reference_boundary(m).sum()),0)
            self.assertIsNone(agreement(reference_boundary(m),target_raster(f))["f1"])

    def test_particles_survive(self):
        m=self.blank()
        m[15:18,20:23]=1
        m[60:62,70:72]=1
        f,c=extract(m)
        self.assertEqual(c["particle_components"],2)
        self.assertEqual(len(legacy_features(m)),0)
        self.assertTrue(all(x.kind=="particle" for x in f))
        self.assertEqual(agreement(reference_boundary(m),target_raster(f))["coverage"],1.)

    def test_thin_line(self):
        m=self.blank()
        cv2.line(m,(30,30),(80,80),1,1)
        f,c=extract(m)
        self.assertEqual(c["thin_components"],1)
        self.assertEqual(len(f),1)
        self.assertFalse(f[0].closed)
        self.assertEqual(len(legacy_features(m)),0)
        self.assertEqual(agreement(reference_boundary(m),target_raster(f))["f1"],1.)

    def test_hole(self):
        m=self.blank()
        cv2.rectangle(m,(30,30),(110,110),1,-1)
        cv2.rectangle(m,(55,55),(85,85),0,-1)
        f,_=extract(m)
        self.assertEqual(len(f),2)
        self.assertTrue(all(x.closed and x.kind=="silhouette" for x in f))

    def test_clipped_shape(self):
        m=self.blank()
        m[20:70,:50]=1
        f,_=extract(m)
        self.assertEqual(len(f),1)
        self.assertFalse(f[0].closed)
        self.assertEqual(int(target_raster(f)[21:69,0].sum()),0)

    def test_noise_reported_not_hidden(self):
        m=self.blank()
        m[10,10]=1
        f,c=extract(m)
        self.assertEqual(len(f),0)
        self.assertEqual(c["dropped_pixels"],1)
        self.assertEqual(agreement(reference_boundary(m),target_raster(f))["coverage"],0.)

    def test_junction(self):
        m=np.zeros((9,9),np.uint8)
        m[2:7,4]=1
        m[4,2:7]=1
        paths=skeleton_paths(m)
        self.assertEqual(len(paths),4)
        self.assertEqual(sum(len(p)-1 for p,_ in paths),8)

    def test_cycle(self):
        m=np.zeros((9,9),np.uint8)
        m[2:7,2]=m[2:7,6]=m[2,2:7]=m[6,2:7]=1
        paths=skeleton_paths(m)
        self.assertEqual(len(paths),1)
        self.assertTrue(paths[0][1])
        self.assertEqual(len(paths[0][0])-1,16)

    def test_normalized_coordinates(self):
        m=self.blank()
        m[20:30,40:50]=1
        f,_=extract(m)
        np.testing.assert_allclose(f[0].normalized(),
                                   (f[0].points-[239.5,179.5])*[1/480,-1/480])

    def test_reference_penalizes_missing_targets(self):
        m=self.blank()
        m[40:60,40:60]=1
        ref=reference_boundary(m)
        self.assertEqual(agreement(ref,self.blank())["f1"],0.)
        self.assertEqual(agreement(ref,ref)["f1"],1.)


if __name__=="__main__":
    unittest.main()
