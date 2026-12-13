import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
from v62_video import Planner, passes, measure, partial_paths


def metric(cov,prec=.9,fine=.7,contours=1):
    return dict(coverage=cov,precision=prec,fine_f1=fine,contours=contours,score=cov)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.a=(0.,0.,100.,0.); self.b=(1.,0.,100.,0.)
        roads=SimpleNamespace(distances=lambda p:np.zeros(len(p)))
        self.frames={i:[(np.array([[0.,0.],[.1,0.]]),False)] for i in range(4)}
        self.regions=[('A',roads),('B',roads)]
    def test_gate_checks_all_frames_not_only_samples(self):
        planner=Planner(self.regions,self.frames,passes,top=1,samples=2,refine=2,min_block=1)
        def get(cam,i,fast=False):
            # First and last samples look excellent; camera A fails at unsampled frame 1.
            return metric(.2 if cam[0]==0 and i==1 else .95),[],set()
        planner.get=get
        with patch('v62_video.screen',return_value=[self.a]):
            blocks=planner.plan(0,4)
        self.assertEqual(blocks,[(0,4,(1,self.a),True,2)])
    def test_unsampled_nonblank_frame_not_marked_blank(self):
        self.frames[0]=self.frames[3]=[]
        planner=Planner(self.regions,self.frames,passes,top=1,samples=2,refine=2,min_block=2)
        planner.get=lambda cam,i,fast=False:(metric(.25 if self.frames[i] else 1.,contours=int(bool(self.frames[i]))),[],set())
        with patch('v62_video.screen',return_value=[self.a]): blocks=planner.plan(0,4)
        self.assertTrue(all(not b[3] for b in blocks))
    def test_split_on_failed_block_and_keep_good_previous(self):
        planner=Planner(self.regions,self.frames,passes,top=1,samples=4,refine=2,min_block=2)
        planner.get=lambda cam,i,fast=False:(metric(.96 if cam[0]==i//2 else .1),[],set())
        with patch('v62_video.screen',return_value=[self.a]): blocks=planner.plan(0,4)
        self.assertEqual([(a,b,c[0],ok) for a,b,c,ok,_ in blocks],[(0,2,0,True),(2,4,1,True)])
    def test_failed_minimum_block_is_reported(self):
        planner=Planner(self.regions,self.frames,passes,top=1,samples=2,refine=2,min_block=2)
        planner.get=lambda cam,i,fast=False:(metric(.4),[],set())
        with patch('v62_video.screen',return_value=[self.a]): blocks=planner.plan(0,2)
        self.assertFalse(blocks[0][3])
    def test_previous_camera_retained(self):
        planner=Planner(self.regions,self.frames,passes,min_block=2)
        planner.get=lambda cam,i,fast=False:(metric(.92),[],set())
        with patch('v62_video.screen') as screen:
            self.assertEqual(planner.plan(0,4,(0,self.a)),[(0,4,(0,self.a),True,0)])
        screen.assert_not_called()
    def test_blank_gate_and_precision(self):
        self.assertTrue(passes(metric(0,0,0,0)))
        self.assertFalse(passes(metric(.99,.4,.99)))
        self.assertFalse(passes(metric(.99,.99,.1)))
    def test_no_artificial_connectors(self):
        xy=np.array([[0.,0.],[20.,0.],[100.,0.],[120.,0.]])
        roads=SimpleNamespace(xy=xy,adj=[[(1,20)],[],[(3,20)],[]],tree=cKDTree(xy))
        target=np.column_stack((np.arange(121),np.zeros(121)))
        d,e,length,_=measure(roads,[[0,1],[2,3]],target,5.)
        self.assertEqual(length,40); self.assertGreater(d[60],30)
        with self.assertRaises(RuntimeError): measure(roads,[[0,1,2,3]],target,5.)
    def test_partial_paths_never_bridge_missing_road(self):
        xy=np.array([[0.,0.],[25.,0.],[50.,0.],[100.,0.],[125.,0.],[150.,0.]])
        roads=SimpleNamespace(xy=xy,adj=[[(1,25)],[(2,25)],[],[(4,25)],[(5,25)],[]],tree=cKDTree(xy))
        q=np.column_stack((np.arange(151),np.zeros(151)))
        def mocked_route(roads,p,closed,tol):
            if p[:,0].max()<=55: return [0,1,2]
            if p[:,0].min()>=95: return [3,4,5]
            return None
        with patch('v62_video.route',side_effect=mocked_route): chains=partial_paths(roads,q,10.)
        self.assertTrue(chains); self.assertTrue(all(not (2 in c and 3 in c) for c in chains))
        measure(roads,chains,q,10.)


class CartographyTests(unittest.TestCase):
    def test_render_with_real_geometry_and_native_labels(self):
        import tempfile
        from pathlib import Path
        import networkx as nx
        import geopandas as gpd
        from shapely.geometry import box
        from v6_shape_lab import Roads
        from v62_cartography import Cartography
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'roads.graphml'; boundary=Path(tmp)/'districts.geojson'
            g=nx.MultiDiGraph(crs='EPSG:32648')
            coords=[(585000.,2323000.),(585200.,2323000.),(585200.,2323200.),(585000.,2323200.)]
            for i,(x,y) in enumerate(coords): g.add_node(str(i),x=x,y=y)
            for i in range(4):
                u,v=str(i),str((i+1)%4)
                g.add_edge(u,v,name='Phố thử nghiệm',highway='residential'); g.add_edge(v,u,name='Phố thử nghiệm',highway='residential')
            nx.write_graphml(g,path)
            gpd.GeoDataFrame({'name_vi':['Hoàn Kiếm']},geometry=[box(584950,2322950,585250,2323250)],crs='EPSG:32648').to_file(boundary,driver='GeoJSON')
            roads=Roads(path); cart=Cartography([('Hoàn Kiếm',path)],[('Hoàn Kiếm',roads)],boundary)
            bg,pix=cart.background(0,(585100.,2323100.,350.,15.))
            self.assertIs(cart.background(0,(585100.,2323100.,350.,15.))[0],bg)
            self.assertTrue(cart.named(0)); self.assertEqual(cart.districts[0][0],'Hoàn Kiếm')
            img=cart.compose(bg,pix,[np.array(coords)],'Hoàn Kiếm',['Hoàn Kiếm'],25.,219.,{'length_m':600.})
            self.assertEqual(img.shape,(720,1280,3)); self.assertGreater(img.std(),5.)


if __name__=='__main__': unittest.main()
