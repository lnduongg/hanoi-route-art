import unittest
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union
from src.hanoi_route_art.viewport import fit_art_bounds,pad_bounds


class ViewportTests(unittest.TestCase):
    def test_irregular_city_retains_full_canvas(self):
        city = unary_union([box(0,0,60000,30000),box(35000,30000,50000,90000)])
        bounds = fit_art_bounds(city,[(10000,10000),(20000,20000)])
        l,r,b,t = bounds
        self.assertTrue(city.buffer(-500).covers(box(l,b,r,t)))
        self.assertAlmostEqual((r-l)/(t-b),1.5)
        self.assertGreater(r-l,40000)

    def test_hole_not_covered(self):
        city = box(0,0,60000,40000).difference(box(25000,15000,35000,25000))
        l,r,b,t = fit_art_bounds(city,[])
        self.assertTrue(city.buffer(-500).covers(box(l,b,r,t)))

    def test_road_occupancy_breaks_tie(self):
        city = unary_union([box(0,0,30000,20000),box(40000,0,70000,20000)])
        x,y = np.meshgrid(np.arange(40500,70000,500),np.arange(500,20000,500))
        nodes = np.column_stack((x.ravel(),y.ravel()))
        bounds = fit_art_bounds(city,nodes,margin_m=0)
        self.assertGreaterEqual(bounds[0],40000)
        self.assertEqual(bounds,fit_art_bounds(city,nodes[::-1],margin_m=0))

    def test_missing_boundary(self):
        with self.assertRaises(ValueError):
            fit_art_bounds(None,[])

    def test_padding(self):
        self.assertEqual(pad_bounds((0,30,0,20),2),(-15,45,-10,30))


if __name__ == '__main__':
    unittest.main()
