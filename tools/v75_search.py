"""V7.5 geometry shortlist and bounded selective edge recovery.

The geometry proxy is heuristic, not proof of connected routing feasibility.
"""
import numpy as np
from v63_global import global_screen
from v70_features import WIDTH
from v71_features_routing import world
from v74_edge_match import geometry_index, edge_paths as original_edge_paths

def samples(q, limit=48):
    q=np.asarray(q,float).reshape(-1,2)
    if not len(q):
        return q,q
    ids=np.unique(np.rint(np.linspace(0,len(q)-1,min(limit,len(q)))).astype(int))
    return q[ids],q[np.minimum(ids+1,len(q)-1)]-q[np.maximum(ids-1,0)]

def support(roads, q, pixel):
    p,t=samples(q)
    if not len(p):
        return 0.
    d,a=geometry_index(roads).support(p,t,pixel)
    return float(np.mean((d<=2.)*(.4+.6*a)))

def shortlist(roads,pool,features,top,scales,angles):
    # Expand the distance-screened citywide pool before directional reranking.
    candidates=global_screen(roads,pool,max(16,2*top),scales,angles)
    groups={}
    for f in features:
        p,t=samples(f.normalized(),12)
        if len(p):
            groups.setdefault(f.kind,[]).append((p,t))
    if not groups:
        return candidates[:top]
    packed={}
    for kind,items in groups.items():
        p=np.vstack([x[0] for x in items]); t=np.vstack([x[1] for x in items])
        ids=np.unique(np.rint(np.linspace(0,len(p)-1,min(192,len(p)))).astype(int))
        packed[kind]=(p[ids],t[ids])
    index=geometry_index(roads)
    weights={"silhouette":.60,"thin":.30,"particle":.10}
    def rank(c):
        score=0.; total=0.
        for kind,(p,t) in packed.items():
            w=weights.get(kind,.1)
            wp=world(p,c); wt=world(p+t,c)-wp
            if kind=="particle":
                wt=np.zeros_like(wt)
            d,a=index.support(wp,wt,c[2]/WIDTH)
            score+=w*(.75*np.mean((d<=2.)*(.4+.6*a))+.25*np.mean(np.exp(-d)))
            total+=w
        return score/max(total,1e-9)
    return sorted(candidates,key=rank,reverse=True)[:top]

def selective_edge_paths(roads,target,closed,pixel,budget,cap=96):
    if len(target)<2 or pixel<=0 or budget<=0:
        return [],0
    s=support(roads,target,pixel)
    # Conservative support floor: only affects optional recovery, not base routing.
    if s<.30:
        return [],0
    fraction=.5 if s<.55 else .75 if s<.75 else 1.
    quota=min(budget,max(1,int(budget*fraction)))
    return original_edge_paths(roads,target,closed,pixel,quota,cap)
