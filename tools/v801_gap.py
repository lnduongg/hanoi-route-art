"""Local gap repair of V8 road sets. Only existing graph edges may be added.

Multi-source bounded search finds short connections between distinct weak
components. Prioritize gaps visible in the actual output viewport, then
unthickened gaps. Never replace the seed or invent a straight connector.
This is not a single directed route.
"""
from collections import defaultdict
import heapq
import math
import cv2
import numpy as np

from v77_direct import Components,distance,f1,pixel_metrics
from v71_features_routing import raster
from v80_map import project,MAP_W,H

def screen_labels(roads,ids,camera,stroke):
    mask=np.zeros((H,MAP_W),np.uint8)
    ids=np.asarray(sorted(ids),np.int64)
    if len(ids):
        seg=project(roads.xy[roads.edges[ids]],camera)
        for a in range(0,len(seg),50000):
            cv2.polylines(mask,seg[a:a+50000],False,1,stroke,cv2.LINE_8)
    n,labels=cv2.connectedComponents(mask,connectivity=8)
    return n-1,labels

class LabelUnion:
    def __init__(self,n):
        self.parent=list(range(n+1))
    def root(self,i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]];i=self.parent[i]
        return i
    def distinct(self,a,b):
        return bool(a and b and self.root(a)!=self.root(b))
    def join(self,a,b):
        if a and b:self.parent[self.root(a)]=self.root(b)

def corridor(p,target,base,seed,radius,gap,previous):
    """Adjacency of original whole subedges, restricted to a local corridor."""
    if not base.any():return {},[]
    groups=np.intersect1d(p.nearby(target.guide_distance,radius),
                          p.nearby(distance(base),gap),assume_unique=True)
    adjacency=defaultdict(list); edges=[]
    gd=target.guide_distance.ravel();rd=target.reference_distance.ravel()
    for g in groups:
        fp=p.footprint(int(g))
        if not len(fp) or np.max(gd[fp])>radius or np.max(rd[fp])>radius+1.:
            continue
        err=float(np.mean(rd[fp]))
        ids=p.members(int(g))
        ids=[int(e) for e in ids if int(e) not in seed]
        if not ids:continue
        uv=p.roads.edges[ids]
        lengths=np.linalg.norm(p.roads.xy[uv[:,0]]-p.roads.xy[uv[:,1]],axis=1)*480./p.camera[2]
        for e,(u,v),length in zip(ids,uv,lengths):
            u,v=int(u),int(v);length=float(length)
            if u==v or not 0<length<=gap:continue
            cost=length*(1.+.24*err**2)+.025
            if e in previous:cost*=.97
            edges.append((u,v,e,length,cost))
            adjacency[u].append((v,e,length,cost))
            adjacency[v].append((u,e,length,cost))
    return adjacency,edges

def meetings(adjacency,edges,components,gap,max_hops,max_expansions):
    """One bounded multi-source Dijkstra pass, followed by frontier meetings."""
    # Record (cost, length, hops, origin, predecessor, edge).
    states={};queue=[]
    for u in sorted(components.parent):
        if u in adjacency:
            states[u]=(0.,0.,0,u,None,None)
            heapq.heappush(queue,(0.,u))
    expansions=0
    while queue and expansions<max_expansions:
        cost,u=heapq.heappop(queue);s=states[u]
        if cost!=s[0]:continue
        expansions+=1
        if s[2]>=max_hops:continue
        for v,e,length,delta in adjacency[u]:
            if v in components.parent:continue
            length_new=s[1]+length;cost_new=cost+delta
            if length_new>gap or s[2]+1>=max_hops:continue
            old=states.get(v)
            if old is None or cost_new+1e-12<old[0]:
                states[v]=(cost_new,length_new,s[2]+1,s[3],u,e)
                heapq.heappush(queue,(cost_new,v))
    def back(u):
        out=[]
        while states[u][4] is not None:
            s=states[u];out.append(s[5]);u=s[4]
        return out
    candidates={}
    for u,v,e,length,cost in edges:
        a,b=states.get(u),states.get(v)
        if a is None or b is None:continue
        start,end=a[3],b[3]
        ca,cb=components.root(start),components.root(end)
        if ca==cb or a[1]+b[1]+length>gap or a[2]+b[2]+1>max_hops:continue
        # Keep the best connection for each actual pair of seed endpoints.
        key=(min(start,end),max(start,end))
        value=(a[0]+b[0]+cost,u,v,e,start,end)
        if key not in candidates or value<candidates[key]:candidates[key]=value
    out=[]
    for cost,u,v,e,start,end in candidates.values():
        path=tuple(dict.fromkeys(back(u)+[e]+back(v)))
        if len(path)<=max_hops:out.append((cost,start,end,path))
    return out,expansions

def quality_ok(base,new,loss2,loss4):
    for k,loss,floor in (("f1_1px",.035,0.),("f1_2px",loss2,.94),("f1_4px",loss4,.97)):
        a,b=base[k],new[k]
        if a is None:
            if b is not None:return False
        elif b is None or b+1e-9<max(a-loss,min(a,floor)):return False
    return True

def bridge(p,target,seed,previous=None,stroke=3,gap=7.,radius=4.,
           max_added=1024,max_joins=240,max_hops=24,max_expansions=120000,
           loss2=.02,loss4=.01):
    seed=set(map(int,seed));previous=set() if previous is None else set(previous)
    roads=p.roads
    p.group_of(sorted(seed))
    def draw(ids):
        idx=np.asarray(sorted(ids),np.int64)
        return raster(roads.xy[roads.edges[idx]],p.camera)
    base=draw(seed);bm=pixel_metrics(target.reference,base,target.reference_distance)
    comp=Components(roads.edges[np.asarray(sorted(seed),np.int64)])
    before=comp.count()
    thick,tl=screen_labels(roads,seed,p.camera,stroke)
    thin,nl=screen_labels(roads,seed,p.camera,1)
    ids=set(seed);current=base.copy();attempts=joins=visible_joins=expansions=0
    proposed=0; rejected=0; guard_rejected=0
    # Monotone additions: conservative precision-only F1 lower bounds.
    # Actual coverage cannot decrease. Check exact raster again at end.
    rd=target.reference_distance.ravel(); flat=current.ravel()
    old_pixels=int(base.sum()); count=old_pixels
    matched={t:int(np.count_nonzero((base.ravel()!=0)&(rd<=t))) for t in (1,2,4)}
    if len(seed) and target.reference.any() and max_added and max_joins:
        adjacency,edges=corridor(p,target,base,seed,radius,gap,previous)
        candidates,expansions=meetings(adjacency,edges,comp,gap,max_hops,max_expansions)
        proposed=len(candidates)
        nodes=np.asarray(sorted(comp.parent),np.int64)
        pts=project(roads.xy[nodes],p.camera)
        labels={}
        for u,(x,y) in zip(nodes,pts):
            labels[int(u)]=(int(tl[y,x]),int(nl[y,x])) if 0<=x<MAP_W and 0<=y<H else (0,0)
        tu=LabelUnion(thick);nu=LabelUnion(thin)
        ranked=[]
        for cost,u,v,path in candidates:
            a,b=labels[u],labels[v]
            visible=tu.distinct(a[0],b[0]);fine=nu.distinct(a[1],b[1])
            if not (visible or fine):continue
            ranked.append((not visible,not fine,cost,-sum(e in previous for e in path),u,v,path))
        ranked.sort()
        budget=min(max_added,max(32,math.ceil(.65*len(seed))))
        for _,_,_,_,u,v,path in ranked:
            if joins>=max_joins or len(ids)-len(seed)>=budget:break
            if comp.root(u)==comp.root(v):continue
            a,b=labels[u],labels[v]
            visible=tu.distinct(a[0],b[0]);fine=nu.distinct(a[1],b[1])
            if not (visible or fine):continue
            add=sorted(set(path)-ids)
            if not add or len(ids)-len(seed)+len(add)>budget:continue
            attempts+=1
            fp=np.unique(np.concatenate([p.edge_footprint(e) for e in add]))
            fp=fp[flat[fp]==0]
            next_count=count+len(fp)
            added={t:int(np.count_nonzero(rd[fp]<=t)) for t in (1,2,4)}
            lower={}
            for t in (1,2,4):
                precision=(matched[t]+added[t])/max(next_count,1)
                lower[f"f1_{t}px"]=f1(bm[f"coverage_{t}px"],precision)
            if not quality_ok(bm,lower,loss2,loss4):
                guard_rejected+=1;continue
            for e in add:
                x,y=map(int,roads.edges[e]);comp.join(x,y)
            ids.update(add);flat[fp]=1;count=next_count
            for t in matched:matched[t]+=added[t]
            tu.join(a[0],b[0]);nu.join(a[1],b[1])
            joins+=1;visible_joins+=int(visible)
    actual=draw(ids);metrics=pixel_metrics(target.reference,actual,target.reference_distance)
    after_thick,_=screen_labels(roads,ids,p.camera,stroke)
    after_thin,_=screen_labels(roads,ids,p.camera,1)
    after_comp=comp.count()
    if (not np.array_equal(actual,current) or not quality_ok(bm,metrics,loss2,loss4)
        or after_thick>thick or after_thin>thin or after_comp>before
        or np.any((actual!=0)&(p.all_roads==0))):
        ids=set(seed);actual=base;metrics=bm;after_thick=thick;after_thin=thin;after_comp=before
        joins=visible_joins=0;rejected=1
    arr=np.asarray(sorted(ids),np.int64);paths=roads.xy[roads.edges[arr]]
    return dict(ids=arr,paths=paths,image=actual,metrics=metrics,baseline_image=base,
                baseline_metrics=bm,weak_components=after_comp,baseline_components=before,
                display_components=after_thick,baseline_display_components=thick,
                thin_components=after_thin,baseline_thin_components=thin,
                gap_edges=len(ids-seed),gap_joins=joins,visible_joins=visible_joins,
                gap_proposals=proposed,gap_attempts=attempts,gap_expansions=expansions,
                gap_guard_rejected=guard_rejected,gap_fallback=rejected,
                length_m=float(np.linalg.norm(paths[:,1]-paths[:,0],axis=1).sum()) if len(paths) else 0.)
