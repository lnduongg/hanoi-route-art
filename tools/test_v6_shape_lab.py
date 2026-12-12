import tempfile
import unittest
from pathlib import Path

import cv2
import networkx as nx
import numpy as np

from v6_shape_lab import Roads, contours, route, search


class V6Tests(unittest.TestCase):
    def make_roads(self, points, edges):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        g = nx.MultiDiGraph(crs='EPSG:32648')
        for i, (x, y) in enumerate(points):
            g.add_node(str(i), x=x, y=y)
        for i, j in edges:
            g.add_edge(str(i), str(j))
        path = Path(directory.name) / 'roads.graphml'
        nx.write_graphml(g, path)
        return Roads(path)

    def test_closed_square(self):
        p = np.array([[0., 0.], [200., 0.], [200., 200.], [0., 200.]])
        roads = self.make_roads(p, [(0,1),(1,2),(2,3),(3,0)])
        chain = route(roads, np.vstack([p,p[0]]), True, 15.)
        self.assertIsNotNone(chain)
        self.assertEqual(chain[0], chain[-1])
        self.assertTrue(all(any(v==b for v,_ in roads.adj[a]) for a,b in zip(chain,chain[1:])))

    def test_direction_respected(self):
        roads = self.make_roads([(0.,0.),(100.,0.)], [(0,1)])
        a,b=roads.xy[:2]
        self.assertIn(1,search(roads,[0],[1],a,b,20.)[0])
        self.assertNotIn(0,search(roads,[1],[0],b,a,20.)[1])

    def test_crossing_not_connected(self):
        roads = self.make_roads([(-100.,0.),(100.,0.),(0.,-100.),(0.,100.)], [(0,1),(2,3)])
        self.assertNotIn(3,search(roads,[0],[3],roads.xy[0],roads.xy[3],50.)[0])

    def test_border_is_open(self):
        frame=np.zeros((360,480,3),np.uint8)
        cv2.rectangle(frame,(0,100),(80,180),(255,255,255),-1)
        cv2.circle(frame,(300,180),40,(255,255,255),-1)
        cs=contours(frame)
        self.assertEqual(sorted(closed for _,closed in cs),[False,True])


if __name__=='__main__':
    unittest.main()
