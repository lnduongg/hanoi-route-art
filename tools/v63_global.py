"""V6.3: full-city, multi-scale shape search over a compact directed road index."""
from array import array
from hashlib import sha256
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from shapely import wkt
from v6_shape_lab import sample, transform
from v62_video import Planner, main as video_main
from v62_cartography import Cartography


CACHE_VERSION = 'v63-index-1'


def graph_records(path):
    """Stream GraphML records without retaining the XML tree or unused tags."""
    keys = {}; stack = []
    for event, elem in ET.iterparse(path, events=('start', 'end')):
        tag = elem.tag.rsplit('}', 1)[-1]
        if event == 'start':
            stack.append(elem)
            if tag == 'graph': yield 'graph', dict(elem.attrib), {}
            continue
        parent = stack[-2] if len(stack) > 1 else None
        parent_tag = parent.tag.rsplit('}', 1)[-1] if parent is not None else ''
        if tag == 'key':
            keys[elem.attrib['id']] = elem.attrib.get('attr.name', elem.attrib['id'])
        elif tag in ('node', 'edge'):
            data = {keys.get(d.get('key'), d.get('key')): d.text for d in elem
                    if d.tag.rsplit('}', 1)[-1] == 'data'}
            yield tag, dict(elem.attrib), data
        elif tag == 'data' and parent_tag == 'graph':
            yield 'data', {}, {keys.get(elem.get('key'), elem.get('key')): elem.text}
        if tag in ('node', 'edge', 'key') or (tag == 'data' and parent_tag == 'graph'):
            if parent is not None: parent.remove(elem)
            elem.clear()
        stack.pop()


class Neighbors:
    def __init__(self, matrix): self.matrix = matrix
    def __getitem__(self, u):
        m = self.matrix; a, b = m.indptr[u:u+2]
        return zip(m.indices[a:b], m.data[a:b])


def build_index(path, spacing=20.):
    nodes = {}; coords = []; crs = 'EPSG:4326'; directed = True
    for kind, attr, data in graph_records(path):
        if kind == 'node':
            nodes[attr['id']] = len(coords); coords.append((float(data['x']), float(data['y'])))
        elif kind == 'graph': directed = attr.get('edgedefault') == 'directed'
        elif kind == 'data': crs = data.get('crs', crs)
    if not coords: raise ValueError('GraphML has no nodes')
    tr = Transformer.from_crs(crs, 'EPSG:32648', always_xy=True)
    src = np.asarray(coords); base = np.column_stack(tr.transform(src[:, 0], src[:, 1]))
    points = [tuple(p) for p in base]; us, vs = array('i'), array('i')
    seen = {}; names = []; labels = []; named_keys = set()
    for kind, attr, data in graph_records(path):
        if kind != 'edge': continue
        a, b = nodes[attr['source']], nodes[attr['target']]
        if data.get('geometry'):
            raw = np.asarray(wkt.loads(data['geometry']).coords)
            if np.linalg.norm(raw[0]-src[a]) > np.linalg.norm(raw[-1]-src[a]): raw = raw[::-1]
            raw = raw.copy(); raw[0], raw[-1] = src[a], src[b]
        else: raw = src[[a,b]]
        key = (a,b,raw.tobytes()); reverse = (b,a,raw[::-1].tobytes())
        if key in seen: chain = seen[key]
        elif reverse in seen: chain = seen[reverse][::-1]
        else:
            p = np.column_stack(tr.transform(raw[:,0], raw[:,1])); p[0],p[-1] = base[a],base[b]
            chain = [a]
            for j,(s,t) in enumerate(zip(p[:-1],p[1:])):
                n = max(1, int(math.ceil(math.hypot(*(t-s))/spacing)))
                for k in range(1,n+1):
                    if j == len(p)-2 and k == n: chain.append(b)
                    else: chain.append(len(points)); points.append(tuple(s+(t-s)*(k/n)))
            seen[key] = chain
        us.extend(chain[:-1]); vs.extend(chain[1:])
        if not directed or attr.get('directed') == 'false': us.extend(chain[1:]); vs.extend(chain[:-1])
        name = data.get('name') or ''; highway = data.get('highway') or ''
        nk = (min(a,b),max(a,b),name)
        if name and not name.startswith('[') and nk not in named_keys and any(k in highway for k in ('primary','secondary','tertiary','residential','trunk','unclassified')):
            named_keys.add(nk); p = np.asarray([points[i] for i in chain]); length = float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
            if length > 100:
                names.append(name[:120]); labels.append([length,*p[0],*p[-1],*p[len(p)//2]])
    xy = np.asarray(points); del points, seen
    u = np.asarray(us); v = np.asarray(vs); pairs = np.unique(np.column_stack((u,v)),axis=0)
    lengths = np.linalg.norm(xy[pairs[:,0]]-xy[pairs[:,1]],axis=1); keep = lengths > 1e-7
    pairs = pairs[keep]; matrix = csr_matrix((lengths[keep],(pairs[:,0],pairs[:,1])),shape=(len(xy),len(xy)))
    if not matrix.nnz: raise ValueError('GraphML has no usable edges')
    return dict(xy=xy, indptr=matrix.indptr, indices=matrix.indices, data=matrix.data,
                names=np.asarray(names,dtype=str), labels=np.asarray(labels,dtype=float).reshape(-1,7))


class GlobalRoads:
    def __init__(self, path, cache_dir, spacing=20., resolution=20.):
        path = Path(path).resolve(); stat = path.stat(); cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True)
        stamp = sha256(f'{CACHE_VERSION}|{path}|{stat.st_size}|{stat.st_mtime_ns}|{spacing}'.encode()).hexdigest()[:20]
        cache = cache_dir/f'{stamp}.npz'; arrays = None
        if cache.is_file():
            try:
                with np.load(cache,allow_pickle=False) as f: arrays = {k:f[k] for k in f.files}
                print('[INDEX] cache hit',cache,flush=True)
            except (OSError, ValueError, KeyError): arrays = None
        if arrays is None:
            print('[INDEX] building compact road graph',flush=True); arrays = build_index(path,spacing)
            temp = cache.with_suffix('.partial')
            with temp.open('wb') as f: np.savez(f,**arrays)
            temp.replace(cache)
        self.xy = arrays['xy']; n = len(self.xy)
        self.matrix = csr_matrix((arrays['data'],arrays['indices'],arrays['indptr']),shape=(n,n)); self.adj = Neighbors(self.matrix)
        u = np.repeat(np.arange(n,dtype=np.int32),np.diff(self.matrix.indptr)); v = self.matrix.indices
        self.edges = np.unique(np.column_stack((np.minimum(u,v),np.maximum(u,v))),axis=0)
        self.tree = cKDTree(self.xy); self.lo = self.xy.min(0); self.hi = self.xy.max(0)
        self.names = [(float(row[0]),str(name),row[1:3],row[3:5],row[5:7]) for name,row in zip(arrays['names'],arrays['labels'])]
        self.names.sort(key=lambda x:-x[0])
        self.res = max(resolution,float(max(self.hi-self.lo))/6000.)
        pix = np.rint((self.xy-self.lo)/self.res).astype(np.int32)+2
        width,height = pix.max(0)+3; raster = np.ones((height,width),np.uint8)
        for a in range(0,len(self.edges),50000): cv2.polylines(raster,pix[self.edges[a:a+50000]],False,0,1)
        self.field = cv2.distanceTransform(raster,cv2.DIST_L2,5)*self.res
        print('[INDEX]',n,'vertices;',self.matrix.nnz,'directed edges;',f'{self.res:.1f} m raster',flush=True)

    def distances(self,p):
        q = np.rint((np.asarray(p)-self.lo)/self.res+2).astype(np.int32)
        h,w = self.field.shape; x,y = q[...,0],q[...,1]; valid = (x>=0)&(x<w)&(y>=0)&(y<h)
        out = np.full(x.shape,10000.,dtype=np.float32); out[valid] = self.field[y[valid],x[valid]]
        return out


def global_screen(roads, cs, top, scales, angles, avoid=(), min_center_distance=0.):
    if not cs: return []
    points = np.vstack([sample(p,.018) for p,_ in cs])
    if len(points)>384: points = points[np.linspace(0,len(points)-1,384).astype(int)]
    span = roads.hi-roads.lo; coarse=[]
    # Restrict the search itself, rather than filtering only the final top
    # candidates (which can all cluster around the previously used area).
    avoid=np.asarray(avoid,dtype=float).reshape(-1,2)
    def geographically_valid(centers):
        if not len(avoid) or min_center_distance<=0:
            return np.ones(len(centers),dtype=bool)
        return np.all(np.linalg.norm(centers[:,None,:]-avoid[None,:,:],axis=2)>=min_center_distance,axis=1)
    def loss(d):
        return np.minimum(d,5.).mean(axis=-1)+.65*np.mean(d>1.,axis=-1)+.20*np.mean(d>.5,axis=-1)
    for scale in scales:
        if scale > max(span)*1.5: continue
        step = max(350.,scale*.25); tol=max(scale*.012,12.)
        for angle in angles:
            p = transform(points,(0,0,scale,angle)); lo=roads.lo-p.min(0); hi=roads.hi-p.max(0)
            if np.any(lo>hi): continue
            grids = [np.linspace(a,b,max(1,int(np.ceil((b-a)/step))+1)) for a,b in zip(lo,hi)]
            x,y=np.meshgrid(*grids); centers=np.column_stack((x.ravel(),y.ravel())); centers=centers[geographically_valid(centers)]; scores=[]
            if not len(centers): continue
            for i in range(0,len(centers),256): scores.extend(loss(roads.distances(centers[i:i+256,None,:]+p)/tol))
            scores=np.asarray(scores); k=min(len(scores),max(8,top)); indices=np.argpartition(scores,k-1)[:k]
            coarse.extend((float(scores[i]),(float(centers[i,0]),float(centers[i,1]),float(scale),float(angle))) for i in indices)
    if not coarse: return []
    def diverse(items, limit):
        chosen=[]
        for score,c in sorted(items):
            if all(math.hypot(c[0]-v[0],c[1]-v[1])>min(c[2],v[2])*.12 or abs(math.log(c[2]/v[2]))>.16 or abs(c[3]-v[3])>12 for v in chosen): chosen.append(c)
            if len(chosen)>=limit: break
        return chosen
    # Preserve promising candidates at every scale before fine location search.
    seeds=diverse(coarse,max(24,top*4)); seeds+= [min((v for v in coarse if v[1][2]==s),default=(math.inf,None))[1] for s in scales if any(v[1][2]==s for v in coarse)]
    refined=[]
    for c in dict.fromkeys(seeds):
        x,y,s,a=c; step=max(350.,s*.25)/3
        for scale in (s*.88,s,s*1.12):
            if scale<min(scales) or scale>max(scales): continue
            tol=max(scale*.012,12.)
            for angle in (a-7.5,a,a+7.5):
                if not min(angles)<=angle<=max(angles): continue
                p=transform(points,(0,0,scale,angle)); centers=np.array([(x+i*step,y+j*step) for i in (-1,0,1) for j in (-1,0,1)])
                valid=np.all(centers+p.min(0)>=roads.lo,axis=1)&np.all(centers+p.max(0)<=roads.hi,axis=1)
                centers=centers[valid & geographically_valid(centers)]
                if not len(centers): continue
                scores=loss(roads.distances(centers[:,None,:]+p)/tol)
                refined.extend((float(v),(float(cx),float(cy),float(scale),float(angle))) for v,(cx,cy) in zip(scores,centers))
    return diverse(coarse+refined,top)


class GlobalPlanner(Planner):
    def __init__(self,*args,scales,angles,**kwargs):
        super().__init__(*args,**kwargs); self.scales=scales; self.angles=angles
    def search_cameras(self,roads,pool,top): return global_screen(roads,pool,top,self.scales,self.angles)


class GlobalCartography(Cartography):
    def named(self,r): return self.regions[r][1].names
    def compose(self,bg,pix,paths,name,used,sec,total,m):
        # V6.2 styling is retained; the active district list is populated from actual road geometry.
        current=[]
        if self.districts and paths:
            from shapely.geometry import LineString
            from shapely.ops import unary_union
            trace=unary_union([LineString(p) for p in paths if len(p)>1])
            current=sorted(((trace.intersection(g).length,n) for n,g in self.districts if trace.intersects(g)),reverse=True)
            current=[n for length,n in current if length>1.]
        m['current_areas']=current
        if current and name in used: used.remove(name)
        for n in current:
            if n not in used: used.append(n)
        return super().compose(bg,pix,paths,name,used,sec,total,m)


def configure(ap):
    ap.add_argument('--scales-km',nargs='+',type=float,default=[3.,4.5,6.5,8.5,12.,18.,24.])
    ap.add_argument('--angles',nargs='+',type=float,default=[-30.,-15.,0.,15.,30.])
    ap.add_argument('--index-cache',type=Path,default=Path('cache/v63_index'))
    ap.set_defaults(top=8,refine=4,samples=5)
    boundaries=Path(__file__).resolve().parents[1]/"data/boundaries/hanoi_legacy_districts_2020.geojson"
    if boundaries.is_file(): ap.set_defaults(boundaries=boundaries)
    def factories(args):
        if not args.graph or args.context_graph: ap.error('V6.3 requires one complete --graph and no --context-graph')
        if any(not math.isfinite(s) or s<=0 for s in args.scales_km) or any(not math.isfinite(a) for a in args.angles): ap.error('Invalid search settings')
        scales=sorted(set(s*1000 for s in args.scales_km)); angles=sorted(set(args.angles))
        return (lambda p:GlobalRoads(p,args.index_cache),lambda *a:GlobalPlanner(*a,scales=scales,angles=angles))
    return factories


if __name__=='__main__':
    video_main(graph_name='Full Hanoi',default_output='output/v63',cartography_factory=GlobalCartography,configure=configure,version='V6.3')
