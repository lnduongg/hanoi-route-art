"""Offline V6 shape lab: global camera search and directed contour matching."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import networkx as nx
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely import wkt


def sample(p, step):
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] == 0:
        return p[:1]
    s = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1]/step))+1))
    return np.column_stack([np.interp(s, d, p[:, i]) for i in range(2)])


def contours(frame):
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (480,360))
    mask = cv2.medianBlur((gray >= 128).astype('uint8')*255, 3)
    raw, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out=[]
    for c in raw:
        if cv2.contourArea(c)<65: continue
        p=c[:,0].astype(float)
        border=(p[:,0]==0)|(p[:,0]==479)|(p[:,1]==0)|(p[:,1]==359)
        keep=~(border & np.roll(border,-1))
        if keep.all():
            runs=[(np.vstack([p,p[0]]),True)]
        else:
            start=(int(np.flatnonzero(~keep)[0])+1)%len(p)
            p,keep=np.roll(p,-start,axis=0),np.roll(keep,-start)
            runs=[]; begin=0
            for i,valid in enumerate(keep):
                if not valid:
                    if i-begin>=5: runs.append((p[begin:i+1],False))
                    begin=i+1
        out.extend(((q-[239.5,179.5])*[1/480,-1/480],closed) for q,closed in runs)
    return out


class Roads:
    def __init__(self,path,spacing=20.):
        g=nx.read_graphml(path,force_multigraph=True)
        tr=Transformer.from_crs(g.graph.get('crs','EPSG:4326'),'EPSG:32648',always_xy=True)
        ids=list(g); index={n:i for i,n in enumerate(ids)}
        x,y=tr.transform([float(g.nodes[n]['x']) for n in ids],[float(g.nodes[n]['y']) for n in ids])
        points=list(zip(x,y)); adj=[[] for _ in points]; edges=[]; cache={}
        for u,v,data in g.edges(data=True):
            a,b=index[u],index[v]
            if 'geometry' in data:
                geo=np.asarray(wkt.loads(data['geometry']).coords); p=np.column_stack(tr.transform(geo[:,0],geo[:,1]))
            else: p=np.array([points[a],points[b]])
            if np.linalg.norm(p[0]-points[a])>np.linalg.norm(p[-1]-points[a]): p=p[::-1]
            p=p.copy(); p[0],p[-1]=points[a],points[b]
            key=(a,b,p.round(4).tobytes()); rev=(b,a,p[::-1].round(4).tobytes())
            if rev in cache: chain=cache[rev][::-1]
            elif key in cache: chain=cache[key]
            else:
                chain=[a]
                for j,(s,t) in enumerate(zip(p[:-1],p[1:])):
                    n=max(1,int(np.ceil(np.linalg.norm(t-s)/spacing)))
                    for k in range(1,n+1):
                        if j==len(p)-2 and k==n: chain.append(b)
                        else: chain.append(len(points)); points.append(tuple(s+(t-s)*k/n)); adj.append([])
                cache[key]=chain
            for i,j in zip(chain,chain[1:]):
                length=float(np.linalg.norm(np.subtract(points[i],points[j])))
                if length>1e-7: adj[i].append((j,length)); edges.append((i,j))
        self.xy=np.asarray(points); self.adj=adj; self.edges=np.unique(np.sort(np.asarray(edges),axis=1),axis=0)
        directed=np.unique(np.asarray(edges),axis=0)
        lengths=np.linalg.norm(self.xy[directed[:,0]]-self.xy[directed[:,1]],axis=1)
        self.matrix=csr_matrix((lengths,(directed[:,0],directed[:,1])),shape=(len(points),len(points)))
        self.tree=cKDTree(self.xy); self.lo=self.xy.min(0); self.hi=self.xy.max(0)
        self.res=max((self.hi-self.lo).max()/1200,2.)
        coords=np.rint((self.xy-self.lo)/self.res).astype('int32')+2
        w,h=coords.max(0)+3; raster=np.ones((h,w),np.uint8)
        cv2.polylines(raster,coords[self.edges].reshape(-1,2,2),False,0,1)
        self.field=cv2.distanceTransform(raster,cv2.DIST_L2,5)*self.res

    def distances(self,p):
        xy=((p-self.lo)/self.res+2).astype(np.float32)
        return cv2.remap(self.field,xy[:,0].reshape(1,-1),xy[:,1].reshape(1,-1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=10000).ravel()


def transform(p,c):
    x,y,scale,angle=c; a=np.deg2rad(angle)
    rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return p@rot.T*scale+[x,y]


def screen(roads,cs,top):
    points=np.vstack([sample(p,.009) for p,_ in cs]); span=roads.hi-roads.lo; candidates=[]
    for scale in np.linspace(min(span)*.40,min(span)*.96,5):
        for angle in [-30,-15,0,15,30]:
            shifted=transform(points,(0,0,scale,angle)); left=roads.lo-shifted.min(0)+20; right=roads.hi-shifted.max(0)-20
            if np.any(left>right): continue
            tol=max(scale*.012,12.)
            for x in np.linspace(left[0],right[0],9):
                for y in np.linspace(left[1],right[1],9):
                    d=roads.distances(shifted+[x,y])/tol
                    loss=np.minimum(d,5).mean()+.45*np.mean(d>1.5)+.2*np.quantile(np.minimum(d,5),.9)
                    candidates.append((float(loss),(float(x),float(y),float(scale),float(angle))))
    candidates.sort(); chosen=[]
    for _,c in candidates:
        if all(np.linalg.norm(np.subtract(c[:2],v[:2]))>c[2]*.08 or abs(c[2]-v[2])>c[2]*.12 or abs(c[3]-v[3])>15 for v in chosen): chosen.append(c)
        if len(chosen)>=top: break
    return chosen


def search(roads,sources,targets,a,b,tol):
    """Vectorized multi-source directed shortest paths in a local corridor."""
    ab=b-a; den=max(float(ab@ab),1e-9); half=np.linalg.norm(ab)/2
    limit=max(5*tol,5*half)
    nodes=np.array(sorted(roads.tree.query_ball_point((a+b)/2,limit+half)),dtype=np.int64)
    diff=roads.xy[nodes]-a
    dev=np.linalg.norm(diff-np.clip(diff@ab/den,0,1)[:,None]*ab,axis=1)
    keep=dev<=limit; nodes,dev=nodes[keep],dev[keep]
    lookup={int(n):i for i,n in enumerate(nodes)}
    out={u:{} for u in sources}; src=[u for u in sources if u in lookup]
    dst=[v for v in targets if v in lookup]
    if not src or not dst: return out
    matrix=roads.matrix[nodes][:,nodes].tocoo()
    weights=matrix.data*(1+2.5*((dev[matrix.row]+dev[matrix.col])/(2*tol))**2)
    weighted=csr_matrix((weights,(matrix.row,matrix.col)),shape=matrix.shape)
    distances,prev=dijkstra(weighted,directed=True,indices=[lookup[u] for u in src],return_predecessors=True)
    for i,u in enumerate(src):
        for v in dst:
            j=lookup[v]; cost=distances[i,j]
            if not np.isfinite(cost): continue
            chain=[v]
            while j!=lookup[u]:
                j=int(prev[i,j]); chain.append(int(nodes[j]))
            out[u][v]=(float(cost),chain[::-1])
    return out

def route(roads,p,closed,tol):
    q=cv2.approxPolyDP(p.astype('float32').reshape(-1,1,2),max(tol*.4,5.),closed)[:,0].astype(float)
    if closed: q=np.vstack([q,q[0]])
    if len(q)<2: return None
    anchors=np.vstack([sample(np.array([a,b]),max(tol*1.6,24.))[:-1] for a,b in zip(q[:-1],q[1:])]+[q[-1:]])
    layers=[]
    for a in anchors:
        d,ii=roads.tree.query(a,k=min(60,len(roads.xy))); chosen=[]
        for dd,i in zip(np.atleast_1d(d),np.atleast_1d(ii)):
            if dd>max(tol*4,40): break
            if all(np.linalg.norm(roads.xy[i]-roads.xy[j])>=max(tol*.65,8) for j in chosen): chosen.append(int(i))
            if len(chosen)==6: break
        if not chosen: return None
        layers.append(chosen)
    if closed: layers[-1]=layers[0]
    transitions=[search(roads,src,dst,a,b,tol) for a,b,src,dst in zip(anchors[:-1],anchors[1:],layers[:-1],layers[1:])]
    best=None
    for start in layers[0] if closed else [None]:
        states={u:(float(np.linalg.norm(roads.xy[u]-anchors[0])),[u]) for u in layers[0] if start is None or u==start}
        for idx,trans in enumerate(transitions):
            nxt={}
            for u,(cost,chain) in states.items():
                for v,(delta,path) in trans[u].items():
                    value=cost+delta+1.4*np.linalg.norm(roads.xy[v]-anchors[idx+1])
                    if v not in nxt or value<nxt[v][0]: nxt[v]=(value,chain+path[1:])
            states=nxt
            if not states: break
        if states:
            sol=states.get(start) if closed else min(states.values(),key=lambda x:x[0])
            if sol and len(sol[1])>2 and (best is None or sol[0]<best[0]): best=sol
    return best[1] if best else None


def evaluate(roads,cs,camera):
    tol=max(camera[2]*.012,12.); targets=[]; paths=[]; hit=total=good=drawn=closed_ok=0; length=0.
    for p,closed in cs:
        q=transform(p,camera); target=sample(q,max(tol*.22,3.)); targets.append(q); total+=len(target)
        chain=route(roads,q,closed,tol)
        if not chain: continue
        assert all(any(v==j for v,_ in roads.adj[i]) for i,j in zip(chain,chain[1:]))
        assert not closed or chain[0]==chain[-1]
        path=roads.xy[chain]; paths.append(path); closed_ok+=int(closed)
        r=sample(path,max(tol*.22,3.)); length+=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
        hit+=int(np.sum(cKDTree(r).query(target)[0]<=tol)); good+=int(np.sum(cKDTree(target).query(r)[0]<=tol)); drawn+=len(r)
    recall=hit/max(total,1); precision=good/max(drawn,1); score=2*recall*precision/max(recall+precision,1e-9)
    return {'f1':float(score),'coverage':float(recall),'precision':float(precision),'contours':len(cs),'routed':len(paths),'closed_required':sum(c for _,c in cs),'closed_routed':closed_ok,'length_km':float(length/1000),'camera':camera},targets,paths


def render(roads,result,filename):
    metrics,targets,paths=result; x,y,scale,angle=metrics['camera']; a=np.deg2rad(angle)
    rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    def pixels(p): return np.rint((p-[x,y])@rot/scale*[840,-840]+[480,360]).astype('int32')
    xy=pixels(roads.xy); selected=roads.edges[np.any(np.all((xy[roads.edges]>=-10)&(xy[roads.edges]<=[970,730]),axis=2),axis=1)]
    img=np.full((720,960,3),(23,19,15),np.uint8)
    cv2.polylines(img,xy[selected].reshape(-1,2,2),False,(61,48,39),1,cv2.LINE_AA)
    for p in paths: cv2.polylines(img,[pixels(p)],False,(255,168,80),2,cv2.LINE_AA)
    cv2.putText(img,'OpenStreetMap contributors',(620,700),cv2.FONT_HERSHEY_SIMPLEX,.5,(180,180,180),1,cv2.LINE_AA)
    cv2.imwrite(str(filename),img)
    for p in targets: cv2.polylines(img,[pixels(p)],False,(80,190,255),1,cv2.LINE_AA)
    cv2.imwrite(str(filename.with_name(filename.stem+'_debug.png')),img)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--graph',type=Path,required=True); ap.add_argument('--video',type=Path,required=True); ap.add_argument('--seconds',nargs='+',type=float,default=[25]); ap.add_argument('--top',type=int,default=6); ap.add_argument('--output',type=Path,default=Path('output/v6_lab')); args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True); t=perf_counter(); roads=Roads(args.graph); print('Map setup',round(perf_counter()-t,2),'s',len(roads.xy),'nodes',flush=True)
    cap=cv2.VideoCapture(str(args.video)); results=[]
    for sec in args.seconds:
        start=perf_counter(); cap.set(cv2.CAP_PROP_POS_MSEC,sec*1000); ok,f=cap.read()
        if not ok: raise RuntimeError(f'Cannot decode {sec}s')
        cs=contours(f)
        if not cs: print('Blank frame',sec); continue
        candidates=screen(roads,cs,args.top); print('Screened',len(candidates),'cameras',round(perf_counter()-start,2),'s',flush=True)
        best=None
        for c in candidates:
            r=evaluate(roads,cs,c); print(sec,r[0],flush=True)
            if best is None or r[0]['f1']>best[0]['f1']: best=r
        if best is None: continue
        best[0]['second']=sec; best[0]['elapsed_seconds']=perf_counter()-start; results.append(best[0]); render(roads,best,args.output/f'frame_{sec:g}.png')
        cv2.imwrite(str(args.output/f'frame_{sec:g}_source.png'),cv2.resize(f,(960,720)))
        (args.output/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    cap.release(); (args.output/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf8')


if __name__=='__main__': main()
