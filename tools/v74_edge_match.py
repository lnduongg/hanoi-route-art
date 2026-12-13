"""V7.4 bounded edge-first matching on the existing directed road index.

Candidate roads are scored against local contour tangents and arc progress.
Every returned chain uses actual directed graph subedges; no synthetic links.
The search is bounded and heuristic, not a global optimality certificate.
"""
import heapq
import math

import numpy as np
from scipy.spatial import cKDTree

from v70_features import WIDTH
from v71_features_routing import (
    densify, edge_keys, poly_length, quality, valid_chain, world,
)


class EdgeGeometryIndex:
    """Spatial index of real undirected subedge geometry (direction checked later)."""
    def __init__(self, roads):
        self.roads = roads
        self.edges = roads.edges
        if not len(self.edges):
            raise ValueError("No road edges")
        midpoints = np.empty((len(self.edges), 2), dtype=np.float64)
        for a in range(0, len(self.edges), 100000):
            e = self.edges[a:a+100000]
            midpoints[a:a+len(e)] = (roads.xy[e[:,0]] + roads.xy[e[:,1]]) * .5
        self.tree = cKDTree(midpoints)

    def support(self, points, tangents, pixel, k=12):
        """Distance + orientation proxy; does not establish connected feasibility."""
        p = np.asarray(points, float).reshape(-1,2)
        t = np.asarray(tangents, float).reshape(-1,2)
        if not len(p):
            return np.empty(0), np.empty(0)
        k = min(k, len(self.edges))
        _, ids = self.tree.query(p, k=k)
        e = self.edges[np.asarray(ids).reshape(len(p),k)]
        a,b = self.roads.xy[e[:,:,0]],self.roads.xy[e[:,:,1]]
        d=b-a
        length=np.linalg.norm(d,axis=2)
        proj=np.clip(np.sum((p[:,None,:]-a)*d,axis=2)/np.maximum(length**2,1e-12),0,1)
        dist=np.linalg.norm(p[:,None,:]-a-proj[:,:,None]*d,axis=2)/pixel
        tn=np.linalg.norm(t,axis=1)
        alignment=np.abs(np.sum(d*t[:,None,:],axis=2))/np.maximum(length*tn[:,None],1e-12)
        alignment=np.where(tn[:,None]>1e-9, np.clip(alignment,0,1), 1.)
        loss=dist+.8*(1.-alignment)
        j=np.argmin(loss,axis=1)
        rows=np.arange(len(p))
        return dist[rows,j],alignment[rows,j]

    def seeds(self, target, tangent, pixel, limit=3):
        """Rank directed starting edges by their actual distance and direction."""
        _, ids=self.tree.query(target,k=min(64,len(self.edges)))
        candidates=[]
        for idx in np.atleast_1d(ids):
            a,b=map(int,self.edges[int(idx)])
            for u,v in ((a,b),(b,a)):
                if not any(int(n)==v and float(w)>0 for n,w in self.roads.adj[u]):
                    continue
                delta=self.roads.xy[v]-self.roads.xy[u]
                length=float(np.linalg.norm(delta))
                distance=float(np.linalg.norm(self.roads.xy[u]-target))/pixel
                if length<=1e-9 or distance>2.5:
                    continue
                cos=float(delta@tangent)/length
                if cos<-.15:
                    continue
                candidates.append((distance+.9*(1.-cos),u,v))
        # Distinct start vertices; preserve the best outgoing direction at each.
        unique={}
        for score,u,v in sorted(candidates):
            unique.setdefault(u,(score,u,v))
        return list(unique.values())[:limit]


def geometry_index(roads):
    if getattr(roads,"v74_edge_index",None) is None:
        roads.v74_edge_index=EdgeGeometryIndex(roads)
    return roads.v74_edge_index


class ContourGeometry:
    def __init__(self, target, pixel):
        q=densify(target,1.5*pixel,1024)
        q=q[np.r_[True,np.linalg.norm(np.diff(q,axis=0),axis=1)>1e-8]]
        self.q=q
        self.a=q[:-1]
        delta=np.diff(q,axis=0)
        self.lengths=np.linalg.norm(delta,axis=1)
        self.units=delta/self.lengths[:,None]
        self.arc=np.r_[0.,np.cumsum(self.lengths)]
        self.length=float(self.arc[-1])
        self.tree=cKDTree((q[:-1]+q[1:])*.5)
        self.pixel=pixel
        self.cache={}

    def matches(self, roads, u, v):
        """Assign a directed edge to plausible local contour arcs, including crossings."""
        key=(u,v)
        if key in self.cache:
            return self.cache[key]
        p0,p1=roads.xy[u],roads.xy[v]
        delta=p1-p0
        length=float(np.linalg.norm(delta))
        if length<=1e-9:
            self.cache[key]=[]
            return []
        mid=(p0+p1)*.5
        _,ids=self.tree.query(mid,k=min(10,len(self.a)))
        ids=np.atleast_1d(ids)
        a=self.a[ids]
        unit=self.units[ids]
        limit=self.lengths[ids]
        def project(p):
            along=np.clip(np.sum((p-a)*unit,axis=1),0,limit)
            dev=np.linalg.norm(p-a-along[:,None]*unit,axis=1)
            return along,dev
        x,dx=project(p0)
        y,dy=project(p1)
        _,dm=project(mid)
        cosine=unit@delta/length
        errors=np.maximum(np.maximum(dx,dy),dm)/self.pixel
        mean=(dx+dy+2*dm)/(4*self.pixel)
        good=(errors<=3.)&(cosine>=-.15)&(y+.25*self.pixel>=x)
        out=[]
        for k in np.flatnonzero(good):
            s0=float(self.arc[ids[k]]+x[k])
            s1=float(self.arc[ids[k]]+y[k])
            cost=length*(1.+.85*float(mean[k])**2+.65*(1.-float(cosine[k])))
            out.append((s0,s1,cost))
        self.cache[key]=out
        return out


def search(roads, geometry, seed, closed, budget):
    """A* over (vertex, contour arc bin), not independent junction-to-junction routes."""
    _,start,first_v=seed
    g=geometry
    pixel=g.pixel
    quantum=max(.5*pixel,g.length/2048.)
    max_bin=max(1,int(round(g.length/quantum)))
    start_state=(start,0)
    best={start_state:0.}
    parent={}
    heap=[(.9*g.length,0.,start,0)]
    used=0
    while heap and used<budget:
        _,cost,u,j=heapq.heappop(heap)
        state=(u,j)
        if cost!=best.get(state):
            continue
        used+=1
        progress=min(g.length,j*quantum)
        if progress>=g.length-1.5*pixel and state!=start_state:
            if (closed and u==start) or (not closed and np.linalg.norm(roads.xy[u]-g.q[-1])<=2.*pixel):
                chain=[u]
                cur=state
                while cur!=start_state:
                    cur=parent[cur]
                    chain.append(cur[0])
                chain.reverse()
                if (valid_chain(roads,chain,closed)
                        and len(edge_keys(chain))==len(chain)-1
                        and poly_length(roads.xy[chain])>=.65*g.length):
                    return chain,used
        for raw_v,w in roads.adj[u]:
            v=int(raw_v)
            if v==u or float(w)<=0 or (state==start_state and v!=first_v):
                continue
            for s0,s1,edge_cost in g.matches(roads,u,v):
                # Adjacent geometry alone is insufficient: the matched source
                # arc must also be adjacent to the current contour progress.
                if abs(s0-progress)>max(1.5*pixel,1.5*quantum):
                    continue
                if s1<progress-max(.65*pixel,quantum):
                    continue
                nj=min(max_bin,max(j,int(round(s1/quantum))))
                if closed and v==start and nj*quantum<g.length-1.5*pixel:
                    continue
                nxt=(v,nj)
                value=cost+edge_cost+.8*max(0.,s0-progress)
                if value>=best.get(nxt,math.inf):
                    continue
                best[nxt]=value
                parent[nxt]=state
                h=.9*max(0.,g.length-nj*quantum)
                heapq.heappush(heap,(value+h,value,v,nj))
    return None,used


def edge_paths(roads,target,closed,pixel,budget,cap=96):
    """Return up to four ranked, real directed paths from bounded edge-first trials."""
    target=np.asarray(target,float)
    if pixel<=0 or budget<=0 or len(target)<2 or not np.all(np.isfinite(target)):
        return [],0
    if closed and not np.array_equal(target[0],target[-1]):
        target=np.vstack([target,target[0]])
    if poly_length(target)<pixel*.5:
        return [],0
    index=geometry_index(roads)
    attempts=[]
    for reverse in (False,True):
        q=target[::-1] if reverse else target
        g=ContourGeometry(q,pixel)
        if len(g.q)<2 or g.length<=1e-9:
            continue
        for seed in index.seeds(g.q[0],g.units[0],pixel,limit=2):
            attempts.append((g,seed))
    used=0
    candidates={}
    # Interleave the two directions so neither monopolizes the budget.
    if len(attempts)==4:
        attempts=[attempts[i] for i in (0,2,1,3)]
    for i,(g,seed) in enumerate(attempts):
        quota=(budget-used)//(len(attempts)-i)
        if quota<=0:
            break
        chain,n=search(roads,g,seed,closed,quota)
        used+=n
        if chain is None:
            continue
        path=roads.xy[chain]
        cov,prec,score=quality(target,path,pixel,3.)
        if cov>=.70 and prec>=.75 and poly_length(path)<=1.7*poly_length(target)+6*pixel:
            candidates[tuple(chain)]=score
    return [list(ch) for ch in sorted(candidates,key=lambda ch:(-candidates[ch],ch))[:4]],used


def camera_probe(roads,features,lo,hi,selected,candidates,limit=8):
    """Rank existing full-city camera shortlist by feature geometry support.

    Diagnostic only: the proxy is not a route solver and cannot change the
    selected camera or bypass the V7.3 guard.
    """
    index=geometry_index(roads)
    groups={"silhouette":[], "thin":[], "particle":[]}
    for i in sorted(set(np.rint(np.linspace(lo,hi-1,min(3,hi-lo))).astype(int))):
        for f in features[int(i)]:
            q=f.normalized()
            if not len(q) or f.kind not in groups:
                continue
            ids=np.unique(np.rint(np.linspace(0,len(q)-1,min(len(q),12))).astype(int))
            for j in ids:
                tangent=q[min(j+1,len(q)-1)]-q[max(j-1,0)] if f.kind!="particle" else np.zeros(2)
                groups[f.kind].append((q[j],tangent))
    pool=list(dict.fromkeys([tuple(selected)]+[tuple(c) for c in candidates]))[:limit]
    result=[]
    for c in pool:
        parts={}
        for kind,items in groups.items():
            if not items:
                continue
            ids=np.rint(np.linspace(0,len(items)-1,min(192,len(items)))).astype(int)
            p,t=np.asarray([items[j] for j in ids]).transpose(1,0,2)
            wp=world(p,c)
            wt=world(p+t,c)-wp
            d,a=index.support(wp,wt,c[2]/WIDTH)
            parts[kind]=float(np.mean((d<=2.)&(a>=.65)))
        if parts:
            weights={"silhouette":.6,"thin":.25,"particle":.15}
            score=sum(weights[k]*v for k,v in parts.items())/sum(weights[k] for k in parts)
        else:
            score=0.
        result.append(dict(camera=list(c),support=score,by_kind=parts,selected=c==tuple(selected)))
    return sorted(result,key=lambda x:(-x["support"],x["camera"]))
