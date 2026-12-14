"""V7.9 hybrid road-art experiment: real directed routes guided by direct edges.

This is a bounded heuristic. Each displayed route is a verified directed walk;
a frame can have several separate routes. No synthetic connectors are drawn.
"""
from collections import defaultdict
import numpy as np
from v70_features import WIDTH,HEIGHT
from v71_features_routing import valid_chain,raster
from v77_direct import solve as direct_solve,objective,pixel_metrics
from v78_coherence import CoherentProjection

def build_corridor(p,target,direct_ids,radius):
    """Retain every eligible graph representative, not just one per pixel."""
    seed_groups=set(map(int,p.group_of(direct_ids)))
    rd=target.guide_distance.ravel()
    records={}; outgoing=defaultdict(list); incoming=defaultdict(list); neighbors={}
    for g in p.nearby(target.guide_distance,radius):
        g=int(g); fp=p.footprint(g)
        if not len(fp): continue
        error=rd[fp]; mean=float(error.mean())
        if mean>radius or float(error.max())>radius+1.: continue
        seg=p.groups[g]
        if not ((seg[:,0]>=0)&(seg[:,0]<WIDTH)&(seg[:,1]>=0)&(seg[:,1]<HEIGHT)).all():
            continue
        labels=np.unique(target.nearest_guide[fp])
        for raw_e in p.members(g):
            e=int(raw_e); u,v=map(int,p.roads.edges[e])
            if u==v: continue
            directions=[]
            for a,b in ((u,v),(v,u)):
                if a not in neighbors:
                    neighbors[a]={int(n) for n,w in p.roads.adj[a] if float(w)>0}
                if b in neighbors[a]: directions.append((a,b))
            if not directions: continue
            records[e]=(labels,mean,g in seed_groups,tuple(directions))
            for a,b in directions:
                outgoing[a].append((b,e)); incoming[b].append((a,e))
    return records,outgoing,incoming

def gain(record,covered):
    labels,err,preferred,_=record
    return int(np.count_nonzero(~covered[labels]))

def walk(seed,records,outgoing,incoming,used,global_covered,max_steps,max_gap,previous):
    """Extend both ends through real directed arcs. Never repeat an edge."""
    a,b,e=seed
    chain=[a,b]; local={e}; covered=global_covered.copy()
    covered[records[e][0]]=True
    for backwards,adj in ((False,outgoing),(True,incoming)):
        gap=0
        while len(local)<max_steps:
            end=chain[0] if backwards else chain[-1]
            options=[]
            for v,idx in adj.get(end,()):
                if idx in local or idx in used: continue
                rec=records[idx]; novelty=gain(rec,covered)
                if novelty==0 and gap>=max_gap: continue
                # Direct-fit support guides the search; unselected corridor
                # edges may bridge short gaps when physically connected.
                score=2.2*novelty-.85*rec[1]+.6*rec[2]+.15*(idx in previous)
                options.append((score,novelty,-idx,v,idx))
            if not options: break
            _,novelty,_,v,idx=max(options)
            if backwards: chain.insert(0,v)
            else: chain.append(v)
            local.add(idx); covered[records[idx][0]]=True
            gap=0 if novelty else gap+1
            if chain[0]==chain[-1] and len(chain)>3: break
    return chain,local,covered

def reconstruct(p,target,max_routes=12,radius=3.5,seed_trials=8,max_steps=192,
                min_edges=4,min_pixels=6,max_gap=3,previous=None):
    previous=set() if previous is None else set(previous)
    direct=direct_solve(p,target,radii=(1.25,2.25),bridges=0)
    image=np.zeros((HEIGHT,WIDTH),np.uint8)
    covered=np.zeros(HEIGHT*WIDTH,bool); used=set(); chains=[]; attempts=0
    if target.guide.any():
        records,outgoing,incoming=build_corridor(p,target,direct["ids"],radius)
    else:
        records,outgoing,incoming={}, {}, {}
    score,_=objective(target,image)
    for _ in range(max_routes):
        ranked=[]
        for e,rec in records.items():
            if e in used: continue
            n=gain(rec,covered)
            if not n: continue
            rank=2.2*n-.85*rec[1]+.6*rec[2]+.15*(e in previous)
            ranked.append((rank,-e,e))
        ranked.sort(reverse=True)
        best=None
        # Try different seed footprints, rather than all pixel duplicates.
        seed_groups=set()
        for _,_,e in ranked:
            signature=tuple(records[e][0])
            if signature in seed_groups: continue
            seed_groups.add(signature)
            for a,b in records[e][3]:
                attempts+=1
                chain,edges,labels=walk((a,b,e),records,outgoing,incoming,used,covered,
                                        max_steps,max_gap,previous)
                if len(edges)<min_edges or not valid_chain(p.roads,chain): continue
                draw=raster([p.roads.xy[chain]],p.camera)
                if int(np.count_nonzero(draw))<min_pixels: continue
                trial=image|draw
                value,metrics=objective(target,trial)
                if value<=score+1e-9: continue
                key=(value,len(edges),-e)
                if best is None or key>best[0]:
                    best=(key,chain,edges,labels,trial)
            if len(seed_groups)>=seed_trials: break
        if best is None: break
        key,chain,edges,covered,image=best
        score=key[0]; chains.append(chain); used.update(edges)
    paths=[p.roads.xy[c] for c in chains]
    actual=raster(paths,p.camera)
    if not np.array_equal(actual,image):
        raise RuntimeError("Route raster mismatch")
    if any(not valid_chain(p.roads,c) for c in chains):
        raise RuntimeError("Invalid directed route")
    if np.any((actual!=0)&(p.all_roads==0)):
        raise RuntimeError("Route outside real road raster")
    m=pixel_metrics(target.reference,actual,target.reference_distance)
    return dict(chains=chains,paths=paths,ids=used,image=actual,metrics=m,
                direct_image=direct["image"],direct_metrics=direct["metrics"],
                feasibility=direct["feasibility"],objective=score,
                route_count=len(chains),selected_edges=len(used),corridor_edges=len(records),
                longest_route_edges=max((len(c)-1 for c in chains),default=0),
                route_attempts=attempts,invalid_routes=0,
                length_m=sum(float(np.linalg.norm(np.diff(x,axis=0),axis=1).sum()) for x in paths))
