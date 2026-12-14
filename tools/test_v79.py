"""Synthetic directed-walk and street-preview tests for V7.9."""
import unittest
from types import SimpleNamespace
import numpy as np
import cv2
from v70_features import WIDTH,HEIGHT,extract
from v71_features_routing import valid_chain,edge_keys
from v77_direct import make_target
from v78_coherence import CoherentProjection
from v79_hybrid import build_corridor,reconstruct,walk
from v79_navigation import project,readable_name_count

CAM=(0.,0.,480.,0.)

def graph(points,arcs):
    xy=np.asarray(points,float)*[1,-1]+[-239.5,179.5]
    adj=[[] for _ in xy]
    for u,v in arcs:
        adj[u].append((v,float(np.linalg.norm(xy[v]-xy[u]))))
    edges=np.asarray(sorted({(min(u,v),max(u,v)) for u,v in arcs}),np.int64)
    return SimpleNamespace(xy=xy,edges=edges,adj=adj,names=[])

def rectangle():
    mask=np.zeros((HEIGHT,WIDTH),np.uint8)
    cv2.rectangle(mask,(100,100),(120,120),1,-1)
    return make_target(mask,extract(mask)[0])

class V79Tests(unittest.TestCase):
    def test_directed_route_on_rectangle(self):
        points=[(100,100),(110,100),(120,100),(120,110),(120,120),
                (110,120),(100,120),(100,110),(160,160),(170,160)]
        arcs=[(i,(i+1)%8) for i in range(8)]+[(8,9)]
        roads=graph(points,arcs); p=CoherentProjection(roads,CAM)
        r=reconstruct(p,rectangle(),max_routes=1,min_edges=4,min_pixels=6)
        self.assertEqual(r["route_count"],1)
        self.assertEqual(r["invalid_routes"],0)
        self.assertGreater(r["metrics"]["f1_2px"],.8)
        for chain in r["chains"]:
            self.assertTrue(valid_chain(roads,chain))
            self.assertEqual(len(edge_keys(chain)),len(chain)-1)
            self.assertNotIn(8,chain)
            self.assertNotIn(9,chain)
        self.assertFalse(np.any((r["image"]!=0)&(p.all_roads==0)))

    def test_disconnected_edges_are_not_joined_artificially(self):
        roads=graph([(100,100),(105,100),(110,100),
                     (115,100),(120,100),(120,105)],
                    [(0,1),(1,2),(3,4),(4,5)])
        p=CoherentProjection(roads,CAM)
        r=reconstruct(p,rectangle(),max_routes=2,min_edges=2,min_pixels=3)
        self.assertGreater(r["route_count"],0)
        self.assertLessEqual(r["route_count"],2)
        for chain in r["chains"]:
            self.assertTrue(valid_chain(roads,chain))
            self.assertTrue(set(chain)<=set(range(3)) or set(chain)<=set(range(3,6)))

    def test_corridor_retains_only_real_direction(self):
        roads=graph([(100,100),(110,100),(120,100)],[(0,1),(1,2)])
        p=CoherentProjection(roads,CAM)
        records,outgoing,incoming=build_corridor(p,rectangle(),np.array([0,1]),3.5)
        self.assertEqual(outgoing[0],[(1,0)])
        self.assertEqual(outgoing[1],[(2,1)])
        self.assertEqual(outgoing.get(2,[]),[])
        self.assertEqual(incoming[2],[(1,1)])

    def test_blank_source(self):
        roads=graph([(100,100),(110,100)],[(0,1)])
        p=CoherentProjection(roads,CAM)
        t=make_target(np.zeros((HEIGHT,WIDTH),np.uint8),[])
        r=reconstruct(p,t)
        self.assertEqual(r["route_count"],0)
        self.assertIsNone(r["metrics"]["f1_2px"])
        self.assertFalse(r["image"].any())

    def test_map_projection_and_real_label_candidates(self):
        roads=graph([(100,100),(120,100)],[(0,1)])
        np.testing.assert_array_equal(project(np.array([[0.,0.]]),CAM),[[480,360]])
        self.assertEqual(readable_name_count(roads,CAM),0)
        a,b=roads.xy
        roads.names=[(20.,"Test road",a,b,(a+b)/2)]
        self.assertEqual(readable_name_count(roads,CAM),1)

if __name__=="__main__":
    unittest.main()
