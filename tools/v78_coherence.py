"""V7.8 pixel-safe temporal and weak-connectivity refinement of V7.7 edge sets.

All IDs refer to original GlobalRoads subedges. No artificial connectors,
interpolated positions, previous-frame ghost pixels, or modified geometry.
"""
from collections import Counter,defaultdict,deque
import numpy as np
import cv2
from v77_direct import Projection,Components,distance,line_pixels,pixel_metrics,objective
from v71_features_routing import raster,pixels
from v70_features import WIDTH,HEIGHT

class CoherentProjection(Projection):
    """Group exact same oriented screen segments once per camera."""
    def __init__(self,roads,camera):
        super().__init__(roads,camera)
        unique,inverse=np.unique(self.segments.reshape(-1,4),axis=0,return_inverse=True)
        self.groups=unique.reshape(-1,2,2)
        self.inverse=np.asarray(inverse).reshape(-1)
        self.order=np.argsort(self.inverse,kind="stable")
        self.offsets=np.r_[0,np.cumsum(np.bincount(self.inverse,minlength=len(unique)))]
        self.footprints={}
        p=self.groups
        self.x=np.clip(p[:,:,0],0,WIDTH-1)
        self.y=np.clip(p[:,:,1],0,HEIGHT-1)
        self.length=np.linalg.norm(p[:,1].astype(float)-p[:,0],axis=1)

    def group_of(self,ids):
        ids=np.asarray(ids,dtype=np.int64)
        idx=np.searchsorted(self.ids,ids)
        if np.any(idx>=len(self.ids)) or np.any(self.ids[idx]!=ids):
            raise ValueError("Selected edge not in camera viewport")
        return self.inverse[idx]

    def members(self,g):
        a,b=self.offsets[g:g+2]
        return self.ids[self.order[a:b]]

    def footprint(self,g):
        g=int(g)
        if g not in self.footprints:
            a,b=self.groups[g]
            if np.array_equal(a,b):
                x,y=map(int,a)
                self.footprints[g]=(np.array([y*WIDTH+x],np.int32)
                                    if 0<=x<WIDTH and 0<=y<HEIGHT else np.empty(0,np.int32))
            else:
                self.footprints[g]=line_pixels(self.groups[g])
        return self.footprints[g]

    def nearby(self,dt,radius):
        if not np.isfinite(dt).any():
            return np.empty(0,np.int64)
        return np.flatnonzero(np.min(dt[self.y,self.x],axis=1)<=radius+self.length+2.)

def weak_components(roads,ids):
    return Components(roads.edges[np.asarray(sorted(ids),dtype=np.int64)]).count()

def jaccard(a,b):
    return len(a&b)/len(a|b) if a|b else None

def stable_corridor_jaccard(old,new,old_guide,current_guide):
    """Pixel overlap near both source guides; not optical-flow compensation."""
    if old is None or old_guide is None:
        return None
    shared=(old_guide<=1.5)&(current_guide<=1.5)
    a=(old!=0)&shared; b=(new!=0)&shared
    union=int((a|b).sum())
    return float((a&b).sum()/union) if union else None

def screen_continuity(paths,camera):
    """8-connected components of unthickened original edge raster at 2x.
    This is image connectivity, not graph connectivity or display stroke.
    """
    out=np.zeros((HEIGHT*2,WIDTH*2),np.uint8)
    if len(paths):
        p=np.rint((pixels(paths,camera)+.5)*2.-.5).astype(np.int32)
        cv2.polylines(out,p,False,1,1,cv2.LINE_8)
    n,_,stats,_=cv2.connectedComponentsWithStats(out,connectivity=8)
    count=n-1
    total=int(out.sum())
    fraction=float(stats[1:,cv2.CC_STAT_AREA].max()/total) if total else None
    return count,fraction

def detail_recall(target,actual):
    ad=distance(actual)
    return {k:float(np.mean(ad[m!=0]<=2)) if m.any() else None
            for k,m in target.kinds.items()}

def preserves(old,new,old_detail,new_detail,eps=1e-9):
    for k in ("f1_1px","f1_2px","f1_4px"):
        a,b=old[k],new[k]
        if a is None:
            if b is not None: return False
        elif b is None or b+eps<a:
            return False
    for k,a in old_detail.items():
        b=new_detail[k]
        if a is not None and (b is None or b+eps<a): return False
    return True

def representatives(p,ids,groups,previous,passes=2,member_limit=48):
    """Swap screen-identical edge representatives to improve actual graph
    adjacency and retain previous IDs. Keep multi-edge seed groups intact.
    """
    by_group=defaultdict(list)
    seed=sorted(ids)
    for e,g in zip(seed,p.group_of(seed)):
        by_group[int(g)].append(int(e))
    result=set(seed); degree=Counter()
    for e in result:
        degree.update(map(int,p.roads.edges[e]))
    def priority(e):
        u,v=map(int,p.roads.edges[e])
        return (int(degree[u]>0)+int(degree[v]>0),
                int(e in previous),min(degree[u]+degree[v],4),-e)
    swaps=0
    for _ in range(passes):
        changed=0
        for g in sorted(groups):
            old=by_group.get(g,[])
            if len(old)>1:
                continue
            if old:
                e=old[0]; result.remove(e)
                degree.subtract(map(int,p.roads.edges[e]))
            members=p.members(g)
            # Include retained/seed members even when the group is large.
            choices=set(map(int,members[:member_limit]))
            choices.update(int(x) for x in members if int(x) in previous)
            choices.update(old)
            if not choices:
                continue
            best=max(choices,key=priority)
            by_group[g]=[best]; result.add(best)
            degree.update(map(int,p.roads.edges[best]))
            changed+=int(bool(old) and best!=old[0])
        swaps+=changed
        if not changed:
            break
    return result,swaps

def add_exact_pixels(p,target,seed,actual,previous,max_new):
    """Add only edges wholly within 1px of the raw boundary, and only if
    they contribute at least one new pixel. Never synthesize a line.
    """
    if max_new<=0 or not target.reference.any():
        return set(seed),actual.copy(),0
    groups=set(map(int,p.group_of(sorted(seed))))
    result=actual.copy(); flat=result.ravel(); rd=target.reference_distance.ravel()
    added=0
    eligible=[]
    prior_groups=set(map(int,p.group_of(sorted(previous)))) if previous else set()
    for g in p.nearby(target.reference_distance,1.):
        g=int(g)
        if g in groups: continue
        fp=p.footprint(g)
        if len(fp) and np.all(rd[fp]<=1.) and not flat[fp].all():
            eligible.append((g not in prior_groups,float(rd[fp].mean()),-len(fp),g))
    for _,_,_,g in sorted(eligible):
        if added>=max_new: break
        fp=p.footprint(g)
        if flat[fp].all(): continue
        flat[fp]=1; groups.add(g); added+=1
    ids,swaps=representatives(p,seed,groups,previous)
    return ids,result,swaps

def exact_connect(p,ids,image,guide_distance,previous,max_edges=64,max_hops=4,max_expansions=2500):
    """Bounded multi-edge weak-component joins through real subedges whose
    entire screen footprint is already drawn. No pixel changes are allowed.
    """
    ids=set(ids)
    if not ids or max_edges<=0:
        return ids,0,0
    comp=Components(p.roads.edges[np.asarray(sorted(ids),np.int64)])
    flat=image.ravel()
    adjacency=defaultdict(list)
    # Actual drawn pixels are a tighter conservative filter than the guide.
    for g in p.nearby(distance(image),0.):
        fp=p.footprint(g)
        if not len(fp) or not flat[fp].all(): continue
        for e in p.members(int(g)):
            e=int(e)
            if e in ids: continue
            u,v=map(int,p.roads.edges[e])
            if u==v: continue
            adjacency[u].append((v,e)); adjacency[v].append((u,e))
    for v in adjacency:
        adjacency[v].sort(key=lambda x:(x[1] not in previous,x[1]))
    used=added=0
    starts=sorted(comp.parent,key=lambda v:(not any(e in previous for _,e in adjacency.get(v,())),v))
    for start in starts:
        if added>=max_edges or used>=max_expansions: break
        root=comp.root(start)
        queue=deque([(start,())]); seen={start}; found=None
        while queue and used<max_expansions and found is None:
            u,path=queue.popleft(); used+=1
            if len(path)>=min(max_hops,max_edges-added): continue
            for v,e in adjacency.get(u,()):
                if e in ids or v in seen: continue
                seen.add(v); next_path=path+(e,)
                r=comp.root(v)
                if r is not None:
                    if r!=root:
                        found=next_path; break
                    continue
                queue.append((v,next_path))
        if found:
            for e in found:
                if e not in ids:
                    ids.add(e); added+=1
                    u,v=map(int,p.roads.edges[e]); comp.join(u,v)
    return ids,added,used

def refine(p,target,seed,previous=None,old_image=None,old_guide=None,
           max_new=512,max_bridges=64,bridge_hops=4,bridge_expansions=2500):
    seed=set(map(int,seed)); previous=set() if previous is None else set(previous)
    # Validate even the seed, including viewport membership.
    p.group_of(sorted(seed))
    def draw(ids):
        idx=np.asarray(sorted(ids),dtype=np.int64)
        return raster(p.roads.xy[p.roads.edges[idx]],p.camera)
    base=draw(seed)
    bm=pixel_metrics(target.reference,base,target.reference_distance)
    bd=detail_recall(target,base)
    before_components=weak_components(p.roads,seed)
    ids,expected,swaps=add_exact_pixels(p,target,seed,base,previous,max_new)
    candidate=draw(ids)
    # Reject any footprint approximation mismatch rather than altering pixels.
    rejected=0
    if not np.array_equal(candidate,expected):
        ids=set(seed); candidate=base; swaps=0; rejected+=1
    cm=pixel_metrics(target.reference,candidate,target.reference_distance)
    cd=detail_recall(target,candidate)
    if not preserves(bm,cm,bd,cd):
        ids=set(seed); candidate=base; cm=bm; cd=bd; swaps=0; rejected+=1
    # Representative replacement must not increase graph fragmentation ratio
    # without a real pixel improvement. Compare actual graph components.
    c0=weak_components(p.roads,ids)
    gain=any(bm[k] is not None and cm[k] is not None and cm[k]>bm[k]+1e-9
             for k in ("f1_1px","f1_2px","f1_4px"))
    if not gain and c0/max(1,len(ids))>before_components/max(1,len(seed))+1e-9:
        ids=set(seed); candidate=base; swaps=0; rejected+=1
    # Exact connectors preserve selected pixels, but might still improve
    # real weak connectivity. Enforce final pixel equality.
    joined,bridged,expansions=exact_connect(p,ids,candidate,target.guide_distance,previous,
                                           max_bridges,bridge_hops,bridge_expansions)
    image=draw(joined)
    if not np.array_equal(image,candidate):
        joined=ids; image=candidate; bridged=0; rejected+=1
    m=pixel_metrics(target.reference,image,target.reference_distance)
    d=detail_recall(target,image)
    if not preserves(bm,m,bd,d):
        joined=set(seed); image=base; m=bm; d=bd; swaps=bridged=0; rejected+=1
    if np.any((image!=0)&(p.all_roads==0)):
        raise RuntimeError("Output contains non-road pixels")
    arr=np.asarray(sorted(joined),np.int64)
    paths=p.roads.xy[p.roads.edges[arr]]
    seed_paths=p.roads.xy[p.roads.edges[np.asarray(sorted(seed),np.int64)]]
    before_screen,before_fraction=screen_continuity(seed_paths,p.camera)
    screen,screen_fraction=screen_continuity(paths,p.camera)
    return dict(screen_components_2x=screen,baseline_screen_components_2x=before_screen,
                screen_largest_fraction_2x=screen_fraction,baseline_screen_largest_fraction_2x=before_fraction,ids=arr,paths=paths,image=image,baseline_image=base,metrics=m,baseline_metrics=bm,
                detail=d,baseline_detail=bd,weak_components=weak_components(p.roads,joined),
                baseline_components=before_components,representative_swaps=swaps,
                added_edges=len(joined-seed),removed_edges=len(seed-joined),
                exact_bridge_edges=bridged,bridge_expansions=expansions,rejected=rejected,
                guard_regressed=int(not preserves(bm,m,bd,d)),
                edge_jaccard=jaccard(joined,previous),
                stable_pixel_jaccard=stable_corridor_jaccard(old_image,image,old_guide,target.guide_distance),
                length_m=float(np.linalg.norm(paths[:,1]-paths[:,0],axis=1).sum()) if len(paths) else 0.)
