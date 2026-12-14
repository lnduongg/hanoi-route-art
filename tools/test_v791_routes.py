import unittest
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from v70_features import WIDTH,HEIGHT,extract
from v71_features_routing import world,valid_chain
from v77_direct import Projection,make_target,distance
from v791_routes import anchors,local_paths,ordered_chains,reconstruct
CAM=(0.,0.,480.,0.)
def graph(points,arcs):
    xy=np.asarray(points,float)*[1,-1]+[-239.5,179.5]
    u,v=zip(*arcs); w=np.linalg.norm(xy[list(u)]-xy[list(v)],axis=1)
    adj=[[] for _ in xy]
    for a,b,c in zip(u,v,w): adj[a].append((b,c))
    return SimpleNamespace(xy=xy,adj=adj,tree=cKDTree(xy),matrix=csr_matrix((w,(u,v)),shape=(len(xy),len(xy))),edges=np.asarray(sorted({(min(a,b),max(a,b)) for a,b in arcs}),np.int64))
class V791Tests(unittest.TestCase):
    def test_one_way_loop_and_long_route(self):
        roads=graph([(100,100),(110,100),(120,100),(130,100),(140,100),(140,110),(140,120),(140,130),(140,140),(130,140),(120,140),(110,140),(100,140),(100,130),(100,120),(100,110)],[(i,(i+1)%16) for i in range(16)])
        mask=np.zeros((HEIGHT,WIDTH),np.uint8);cv2.rectangle(mask,(100,100),(140,140),1,-1)
        fs,_=extract(mask);p=Projection(roads,CAM);r=reconstruct(p,make_target(mask,fs),fs)
        self.assertGreater(r['metrics']['f1_2px'],.9)
        self.assertGreaterEqual(r['longest_route_edges'],12)
        self.assertTrue(all(valid_chain(roads,c) for c in r['chains']))
        self.assertFalse(np.any((r['image']!=0)&(p.all_roads==0)))
    def test_local_detour_and_directedness(self):
        roads=graph([(100,100),(110,106),(120,106),(130,100)],[(0,1),(1,2),(2,3)])
        p=Projection(roads,CAM);q=roads.xy[[0,3]];hint=distance(p.all_roads)
        self.assertEqual(local_paths(p,[0],[3],q,1.,8.,hint)[0][3][1],(0,1,2,3))
        self.assertEqual(local_paths(p,[3],[0],q[::-1],1.,8.,hint),{3:{}})
        self.assertEqual(local_paths(p,[0],[3],q,1.,3.,hint),{0:{}})
    def test_disconnected_no_fake_join(self):
        roads=graph([(100,100),(110,100),(120,100),(140,100),(150,100),(160,100)],[(0,1),(1,2),(3,4),(4,5)])
        p=Projection(roads,CAM);q=world((np.array([[100,100],[110,100],[120,100],[130,100],[140,100],[150,100],[160,100]])-[239.5,179.5])*[1/WIDTH,-1/WIDTH],CAM)
        chains,_,_=ordered_chains(p,q,distance(p.all_roads),radius=6.)
        self.assertEqual(len(chains),2)
        self.assertTrue(all(valid_chain(roads,c) for c in chains))
    def test_blank(self):
        roads=graph([(100,100),(110,100)],[(0,1)])
        p=Projection(roads,CAM);r=reconstruct(p,make_target(np.zeros((HEIGHT,WIDTH),np.uint8),[]),[])
        self.assertEqual(r['route_count'],0);self.assertIsNone(r['metrics']['f1_2px'])
    def test_anchors_closed(self):
        q=anchors(np.array([[0,0],[40,0],[40,40],[0,40]]),True)
        self.assertTrue(np.array_equal(q[0],q[-1]));self.assertTrue(np.max(np.linalg.norm(np.diff(q,axis=0),axis=1))<=14.001)
if __name__=='__main__':unittest.main()
