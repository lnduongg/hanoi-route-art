"""V7.7 direct road-subedge reconstruction. No invented or clipped world paths.

A selected edge is an original positive directed graph subedge (stored once
as an undirected geometry ID). The output is a set of road segments, NOT a
single directed walk. A raster feasibility bound is conditional on a camera.
"""
from collections import OrderedDict
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from v70_features import WIDTH, HEIGHT, target_raster, reference_boundary
from v71_features_routing import pixels

SHAPE=(HEIGHT,WIDTH)
KINDS=("silhouette","thin","particle")

def distance(mask):
    return (cv2.distanceTransform((mask==0).astype(np.uint8),cv2.DIST_L2,5)
            if mask.any() else np.full(mask.shape,np.inf,np.float32))

def line_pixels(segment):
    """Raster footprint of an actual projected edge; no world-space clipping."""
    ok,a,b=cv2.clipLine((0,0,WIDTH,HEIGHT),tuple(map(int,segment[0])),tuple(map(int,segment[1])))
    if not ok:
        return np.empty(0,np.int32)
    x,y=min(a[0],b[0]),min(a[1],b[1])
    tile=np.zeros((abs(a[1]-b[1])+1,abs(a[0]-b[0])+1),np.uint8)
    cv2.line(tile,(a[0]-x,a[1]-y),(b[0]-x,b[1]-y),1,1,cv2.LINE_8)
    yy,xx=np.nonzero(tile)
    return ((yy+y)*WIDTH+xx+x).astype(np.int32)

def draw_segments(seg):
    out=np.zeros(SHAPE,np.uint8)
    for i in range(0,len(seg),50000):
        cv2.polylines(out,seg[i:i+50000],False,1,1,cv2.LINE_8)
    return out

class Projection:
    """Every edge whose projected bounding box intersects the source canvas."""
    def __init__(self,roads,camera):
        self.roads=roads; self.camera=tuple(camera)
        xy=np.rint(pixels(roads.xy,camera)).astype(np.int32)
        ids=[]; segments=[]
        for start in range(0,len(roads.edges),100000):
            p=xy[roads.edges[start:start+100000]]
            good=((p[:,:,0].max(1)>=0)&(p[:,:,0].min(1)<WIDTH)&
                  (p[:,:,1].max(1)>=0)&(p[:,:,1].min(1)<HEIGHT))
            ids.append(np.flatnonzero(good)+start); segments.append(p[good])
        self.ids=np.concatenate(ids) if ids else np.empty(0,np.int64)
        self.segments=np.concatenate(segments) if segments else np.empty((0,2,2),np.int32)
        self.all_roads=draw_segments(self.segments)
        self.all_distance=distance(self.all_roads)

    def candidates(self,guide,previous,max_radius):
        if not guide.any() or not len(self.ids):
            return np.empty(0,np.int64),np.empty((0,2,2),np.int32)
        # Conservative endpoint filter. A pixel on an edge can be at most
        # its full projected length (+ rounding) from either endpoint.
        p=self.segments; dt=distance(guide)
        x=np.clip(p[:,:,0],0,WIDTH-1); y=np.clip(p[:,:,1],0,HEIGHT-1)
        length=np.linalg.norm(p[:,1].astype(float)-p[:,0],axis=1)
        keep=np.min(dt[y,x],axis=1)<=max_radius+length+2.
        ids=self.ids[keep]; seg=p[keep]
        if not len(ids):
            return ids,seg
        # Multiple graph subedges can draw the same segment. Prefer the
        # previous representative without changing any geometry.
        old=np.isin(ids,list(previous)) if previous else np.zeros(len(ids),bool)
        order=np.lexsort((ids,~old))
        ids,seg=ids[order],seg[order]
        # Dedup only identical oriented endpoints: avoid assuming reversed
        # Bresenham raster equivalence at half-pixel ties.
        _,first=np.unique(seg.reshape(-1,4),axis=0,return_index=True)
        first=np.sort(first)
        return ids[first],seg[first]

class ProjectionCache:
    def __init__(self,roads,capacity=3):
        self.roads=roads; self.capacity=capacity; self.cache=OrderedDict()
        self.builds=0
    def get(self,camera):
        camera=tuple(camera)
        if camera not in self.cache:
            self.cache[camera]=Projection(self.roads,camera); self.builds+=1
        self.cache.move_to_end(camera)
        while len(self.cache)>self.capacity:
            self.cache.popitem(last=False)
        return self.cache[camera]

@dataclass
class Target:
    reference: np.ndarray
    guide: np.ndarray
    kinds: dict
    reference_distance: np.ndarray
    guide_distance: np.ndarray
    nearest_guide: np.ndarray
    kind_distance: dict

def make_target(mask,features):
    ref=reference_boundary(mask)
    kinds={k:target_raster([f for f in features if f.kind==k]) for k in KINDS}
    guide=ref.copy()
    for value in kinds.values():
        guide|=value
    if guide.any():
        nearest=distance_transform_edt(guide==0,return_distances=False,return_indices=True)
        labels=(nearest[0]*WIDTH+nearest[1]).ravel()
    else:
        labels=np.zeros(HEIGHT*WIDTH,np.int32)
    return Target(ref,guide,kinds,distance(ref),distance(guide),labels,
                  {k:distance(v) for k,v in kinds.items()})

def f1(c,p):
    return 2*c*p/(c+p) if c+p else 0.

def pixel_metrics(reference,actual,ref_distance=None,actual_distance=None):
    """Identical symmetric distance metric to v70_features.agreement."""
    r=reference!=0; a=actual!=0
    if not r.any() and not a.any():
        return {f"{k}_{t}px":None for t in (1,2,4,6) for k in ("coverage","precision","f1")}
    rd=distance(reference) if ref_distance is None else ref_distance
    ad=distance(actual) if actual_distance is None else actual_distance
    out={}
    for t in (1,2,4,6):
        c=float(np.mean(ad[r]<=t)) if r.any() else 0.
        p=float(np.mean(rd[a]<=t)) if a.any() else 0.
        out.update({f"coverage_{t}px":c,f"precision_{t}px":p,f"f1_{t}px":f1(c,p)})
    return out

def objective(target,actual):
    ad=distance(actual)
    m=pixel_metrics(target.reference,actual,target.reference_distance,ad)
    if m["f1_2px"] is None:
        return 1.,m
    base=.15*m["f1_1px"]+.60*m["f1_2px"]+.25*m["f1_4px"]
    # Small independent feature terms prevent a silhouette from hiding
    # thin/particle loss. Recall here is measured against all selected edges.
    score=.80*base; weight=.80
    for kind,w in (("thin",.12),("particle",.08)):
        r=target.kinds[kind]!=0
        if r.any():
            score+=w*float(np.mean(ad[r]<=2)); weight+=w
    return score/weight,m

def feasibility(projection,target):
    """Optimistic coverage/F1 ceiling for this camera and raw boundary only.

    All road pixels are allowed, including disconnected roads. Precision
    cannot exceed one. This is not an attainable F1 or a citywide optimum.
    """
    r=target.reference!=0
    out={"road_pixels":int(projection.all_roads.sum()),"visible_edges":len(projection.ids)}
    for t in (1,2,4,6):
        c=float(np.mean(projection.all_distance[r]<=t)) if r.any() else None
        out[f"potential_coverage_{t}px"]=c
        out[f"potential_f1_ceiling_{t}px"]=f1(c,1.) if c is not None else None
    return out

class Components:
    """Weak graph connectivity only; not a directed Euler walk certificate."""
    def __init__(self,edges):
        self.parent={}; self.size={}
        for u,v in edges:
            self.join(int(u),int(v))
    def root(self,x):
        if x not in self.parent:
            return None
        while self.parent[x]!=x:
            self.parent[x]=self.parent[self.parent[x]]; x=self.parent[x]
        return x
    def join(self,u,v):
        for x in (u,v):
            if x not in self.parent:
                self.parent[x]=x; self.size[x]=1
        a,b=self.root(u),self.root(v)
        if a!=b:
            if self.size[a]<self.size[b]:
                a,b=b,a
            self.parent[b]=a; self.size[a]+=self.size[b]; del self.size[b]
    def count(self):
        return len(self.size)

@dataclass
class Candidate:
    edge: int
    footprint: np.ndarray
    labels: np.ndarray
    mean: float
    maximum: float
    kind: str

def candidate_records(projection,target,previous,max_radius):
    ids,segments=projection.candidates(target.guide,previous,max_radius)
    records=[]; gd=target.guide_distance.ravel()
    kd={k:d.ravel() for k,d in target.kind_distance.items()}
    cached_footprint=getattr(projection,"edge_footprint",None)
    for edge,p in zip(ids,segments):
        fp=cached_footprint(edge) if cached_footprint is not None else line_pixels(p)
        if not len(fp):
            continue
        d=gd[fp]; avg=float(d.mean()); mx=float(d.max())
        if avg>max_radius or mx>max_radius+1.25:
            continue
        kind=min(KINDS,key=lambda k:float(kd[k][fp].mean()))
        if float(kd[kind][fp].mean())>max_radius+1.:
            kind="other"
        records.append(Candidate(int(edge),fp,np.unique(target.nearest_guide[fp]),avg,mx,kind))
    return sorted(records,key=lambda c:(round(c.mean,2),round(c.maximum,2),
                                         c.edge not in previous,c.edge))

def variant(records,radius,sparse):
    drawn=np.zeros(HEIGHT*WIDTH,bool); covered=np.zeros_like(drawn)
    selected=[]
    for c in records:
        if c.mean>radius or c.maximum>radius+1.25:
            continue
        if drawn[c.footprint].all():
            continue
        if sparse and covered[c.labels].all():
            continue
        drawn[c.footprint]=True; covered[c.labels]=True; selected.append(c)
    return selected,drawn.reshape(SHAPE).astype(np.uint8)

def guarded_bridges(projection,target,selected,records,actual,limit):
    """Join weak components with existing single subedges only.

    Bounded optional repair; accept only if raw-boundary F1@2/4 and the
    detail-aware objective do not fall. No invented line between endpoints.
    """
    ids={c.edge for c in selected}
    comp=Components(projection.roads.edges[list(ids)] if ids else [])
    score,m=objective(target,actual); attempts=kept=0
    for c in records:
        if attempts>=limit:
            break
        if c.edge in ids or c.mean>1.75:
            continue
        u,v=map(int,projection.roads.edges[c.edge])
        a,b=comp.root(u),comp.root(v)
        if a is None or b is None or a==b:
            continue
        attempts+=1
        trial=actual.copy(); trial.ravel()[c.footprint]=1
        value,new=objective(target,trial)
        if (value+1e-9>=score and all(m[k] is None or
                (new[k] is not None and new[k]+1e-9>=m[k])
                for k in ("f1_2px","f1_4px"))):
            actual=trial; score,m=value,new
            selected.append(c); ids.add(c.edge); comp.join(u,v); kept+=1
    return selected,actual,attempts,kept

def solve(projection,target,previous=None,radii=(.75,1.25,1.75,2.25),bridges=8):
    previous=set() if previous is None else set(previous)
    records=candidate_records(projection,target,previous,max(radii))
    best=None
    for radius in radii:
        for sparse in (False,True):
            selected,actual=variant(records,radius,sparse)
            value,m=objective(target,actual)
            ids={c.edge for c in selected}
            overlap=len(ids&previous)/max(len(ids|previous),1)
            key=(value+.002*overlap,value,-len(ids))
            if best is None or key>best[0]:
                best=(key,selected,actual,radius,sparse)
    _,selected,actual,radius,sparse=best
    selected,actual,attempts,kept=guarded_bridges(projection,target,selected,records,actual,bridges)
    ids=np.array(sorted(c.edge for c in selected),dtype=np.int64)
    paths=projection.roads.xy[projection.roads.edges[ids]]
    # Final output uses the same raster operation as the historical pipeline.
    # Recompute metrics from the actual selected world edges, not a mask
    # that might have differed at clipped viewport boundaries.
    from v71_features_routing import raster
    actual=raster(paths,projection.camera)
    value,m=objective(target,actual)
    kinds={}
    for k in KINDS:
        kk=np.array([c.edge for c in selected if c.kind==k],dtype=np.int64)
        kinds[k]=raster(projection.roads.xy[projection.roads.edges[kk]],projection.camera)
    comp=Components(projection.roads.edges[ids])
    lengths=np.linalg.norm(paths[:,1]-paths[:,0],axis=1) if len(paths) else np.empty(0)
    return dict(ids=ids,paths=paths,image=actual,kinds=kinds,metrics=m,objective=value,
                feasibility=feasibility(projection,target),radius=radius,sparse=sparse,
                candidates=len(records),weak_components=comp.count(),
                largest_component_vertices=max(comp.size.values(),default=0),
                length_m=float(lengths.sum()),bridge_attempts=attempts,bridge_kept=kept)
