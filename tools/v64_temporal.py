"""V6.4: local CSR corridors, exact routing memo and guarded temporal coherence.

V6.3 remains untouched. All candidate paths use directed road edges.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import sha256
from time import perf_counter
import json
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from v6_shape_lab import sample, transform
from v61_video import cleanup, stats
from v62_video import measure, shape_quality, f1
from v63_global import GlobalPlanner, GlobalCartography, configure as configure_v63
from v62_video import main as video_main


def corridor_matrix(matrix, nodes, dev, tol):
    """Extract only selected CSR rows and remap their column IDs locally.

    Avoid repeated fancy column slicing against the entire city graph.
    Nodes must be sorted unique global indices.
    """
    starts = matrix.indptr[nodes].astype(np.int64)
    counts = matrix.indptr[nodes+1].astype(np.int64) - starts
    prefix = np.cumsum(counts, dtype=np.int64) - counts
    row = np.repeat(np.arange(len(nodes)), counts)
    pos = np.arange(int(counts.sum()), dtype=np.int64) + np.repeat(starts-prefix, counts)
    dst = matrix.indices[pos]
    col = np.searchsorted(nodes, dst)
    keep = col < len(nodes)
    keep[keep] = nodes[col[keep]] == dst[keep]
    row, col, pos = row[keep], col[keep], pos[keep]
    weights = matrix.data[pos] * (1 + 2.5*((dev[row]+dev[col])/(2*tol))**2)
    return csr_matrix((weights,(row,col)), shape=(len(nodes),len(nodes)))


def local_search(roads,sources,targets,a,b,tol):
    """Same corridor, weights and directed Dijkstra as V6.3, local CSR extraction."""
    ab=b-a; den=max(float(ab@ab),1e-9); half=np.linalg.norm(ab)/2
    limit=max(5*tol,5*half)
    nodes=np.asarray(sorted(roads.tree.query_ball_point((a+b)/2,limit+half)),dtype=np.int64)
    diff=roads.xy[nodes]-a
    dev=np.linalg.norm(diff-np.clip(diff@ab/den,0,1)[:,None]*ab,axis=1)
    keep=dev<=limit; nodes,dev=nodes[keep],dev[keep]
    lookup={int(n):i for i,n in enumerate(nodes)}
    out={u:{} for u in sources}; src=[u for u in sources if u in lookup]
    dst=[v for v in targets if v in lookup]
    if not src or not dst: return out
    weighted=corridor_matrix(roads.matrix,nodes,dev,tol)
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
    transitions=[local_search(roads,src,dst,a,b,tol) for a,b,src,dst in zip(anchors[:-1],anchors[1:],layers[:-1],layers[1:])]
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


class RouteMemo:
    """Bounded exact cache shared between coarse and refined passes and blocks."""
    def __init__(self, capacity=2048):
        self.capacity=capacity; self.cache=OrderedDict()
        self.hits=0; self.misses=0; self.seconds=0.; self.cached_nodes=0
    def __call__(self,roads,p,closed,tol):
        if not self.capacity:
            self.misses+=1; t=perf_counter()
            try: return route(roads,p,closed,tol)
            finally: self.seconds+=perf_counter()-t
        a=np.ascontiguousarray(p,dtype=np.float64)
        key=(id(roads),bool(closed),float(tol),a.shape,sha256(a.tobytes()).digest())
        if key in self.cache:
            self.hits+=1; self.cache.move_to_end(key)
            cached=self.cache[key]
            return list(cached) if cached is not None else None
        self.misses+=1; t=perf_counter()
        if self.misses%100==0:
            print('[ROUTE]',self.misses,'solves;',self.hits,'cache hits;',f'{self.seconds:.1f}s routing',flush=True)
        try: value=route(roads,p,closed,tol)
        finally: self.seconds+=perf_counter()-t
        # Bound memory for unusually long walks as well as entry count.
        if value is None or len(value)<=4000:
            self.cache[key]=tuple(value) if value is not None else None
            self.cached_nodes+=len(value) if value is not None else 0
            while len(self.cache)>self.capacity or self.cached_nodes>500000:
                _,old=self.cache.popitem(last=False)
                self.cached_nodes-=len(old) if old is not None else 0
        return value


def repair_missing(roads,q,closed,tol,target,route_fn):
    """Try alternate direction and bounded wider search, score at original tolerance."""
    best=None; best_score=-1.
    for shape,t in ((q[::-1],tol),(q,tol*1.25),(q[::-1],tol*1.25),(q,tol*1.5),(q[::-1],tol*1.5)):
        chain=route_fn(roads,shape,closed,t)
        if not chain: continue
        d,e,_,_=stats(roads,chain,target,tol)
        cov=float(np.mean(d<=tol)); prec=float(np.mean(e<=tol))
        if cov<.80 or prec<.65: continue
        score=2*cov*prec/max(cov+prec,1e-9)
        if score>best_score: best,best_score=chain,score
        if cov>=.95 and prec>=.85: break
    return best


def partial_paths(roads,q,tol,route_fn):
    """Recover contiguous open road walks; never connect their endpoints artificially."""
    p=sample(q,max(tol*.5,3.)); paths=[]
    def recover(a,b,depth):
        part=p[a:b+1]; target=sample(part,max(tol*.22,3.))
        if len(part)<3 or np.linalg.norm(np.diff(part,axis=0),axis=1).sum()<tol: return
        # Avoid routing through an area with no nearby road support.
        if np.mean(roads.tree.query(target)[0]<=tol*2.5)<.30: return
        best=None; score=-1.
        for shape in (part,part[::-1]):
            chain=route_fn(roads,shape,False,tol)
            if not chain: continue
            s=measure(roads,[chain],target,tol); cov,prec,value=shape_quality(s,tol)
            if cov>=.65 and prec>=.72 and value>score: best,score=chain,value
            if cov>=.9 and prec>=.9: break
        if best:
            if paths and paths[-1][-1]==best[0]: paths[-1].extend(best[1:])
            else: paths.append(list(best))
        elif depth and b-a>=8:
            mid=(a+b)//2; recover(a,mid,depth-1); recover(mid,b,depth-1)
    for a in range(0,len(p)-1,20): recover(a,min(a+20,len(p)-1),2)
    return paths


@dataclass
class Trace:
    target: object
    closed: bool
    chains: list
    stats: tuple
    initial: tuple
    full: bool
    origin: object
    age: int


def baseline(roads,cs,camera,clean=True,repair=True,route_fn=route):
    tol=max(camera[2]*.012,12.); hits=total=good=drawn=fine_hit=fine_good=0
    length=repeat=base_length=base_repeat=0.; routed=closed_ok=repaired=0; paths=[]; keys=set()
    for p,closed in cs:
        q=transform(p,camera); target=sample(q,max(tol*.22,3.)); total+=len(target)
        chain=route_fn(roads,q,closed,tol)
        if not chain and clean and repair:
            chain=repair_missing(roads,q,closed,tol,target,route_fn)
            repaired+=int(chain is not None)
        if not chain: continue
        if clean: chain,initial,s=cleanup(roads,chain,target,tol,closed)
        else: initial=s=stats(roads,chain,target,tol)
        if not all(any(v==j for v,_ in roads.adj[i]) for i,j in zip(chain,chain[1:])): raise RuntimeError('Invalid directed edge')
        if closed and chain[0]!=chain[-1]: raise RuntimeError('Open closed contour')
        d,e,l,r=s; hits+=int(np.sum(d<=tol)); fine_hit+=int(np.sum(d<=tol*.5))
        good+=int(np.sum(e<=tol)); fine_good+=int(np.sum(e<=tol*.5)); drawn+=len(e)
        length+=l; repeat+=r; base_length+=initial[2]; base_repeat+=initial[3]
        paths.append(roads.xy[chain]); routed+=1; closed_ok+=int(closed)
        keys.update((min(u,v),max(u,v)) for u,v in zip(chain,chain[1:]))
    def f1(a,b): return 2*a*b/max(a+b,1e-9)
    cov=hits/max(total,1); prec=good/max(drawn,1); fine=f1(fine_hit/max(total,1),fine_good/max(drawn,1))
    score=.55*f1(cov,prec)+.30*fine+.15*routed/max(len(cs),1)-.12*repeat/max(length,1e-9)
    if not cs: score=cov=prec=fine=1.
    return dict(score=score,coverage=cov,precision=prec,fine_f1=fine,contours=len(cs),routed=routed,
                closed_required=sum(c for _,c in cs),closed_routed=closed_ok,length_m=length,repeated_m=repeat,
                baseline_length_m=base_length,baseline_repeated_m=base_repeat,repaired_contours=repaired),paths,keys


def evaluate(roads,cs,camera,repair=True,route_fn=route,records=None):
    tol=max(camera[2]*.012,12.); hits=total=good=drawn=fine_hit=fine_good=0
    length=repeat=base_length=base_repeat=0.; full=partial=closed_ok=repaired=0; paths=[]; keys=set()
    for p,closed in cs:
        q=transform(p,camera); target=sample(q,max(tol*.22,3.)); total+=len(target)
        chain=route_fn(roads,q,closed,tol); original=chain
        if not chain and repair:
            chain=repair_missing(roads,q,closed,tol,target,route_fn); repaired+=int(chain is not None)
        initial=measure(roads,[original] if original else [],target,tol)
        if chain:
            if closed and chain[0]!=chain[-1]: raise RuntimeError('Open closed contour')
            chain,_,_=cleanup(roads,chain,target,tol,closed)
        chains=[chain] if chain else []; s=measure(roads,chains,target,tol)
        cov,prec,value=shape_quality(s,tol); is_full=bool(chain)
        if repair and (not chain or cov<.78 or prec<.65):
            # First try a continuous open walk around the shape, even if closure failed.
            alternate=route_fn(roads,q,False,tol) if closed else route_fn(roads,q[::-1],False,tol)
            if alternate:
                alt=measure(roads,[alternate],target,tol); ac,ap,av=shape_quality(alt,tol)
                if ap>=.72 and av>value+.015:
                    chains,s,cov,prec,value,is_full=[alternate],alt,ac,ap,av,not closed
            if cov<.88 or prec<.70:
                recovered=partial_paths(roads,q,tol,route_fn)
                if recovered:
                    alt=measure(roads,recovered,target,tol); ac,ap,av=shape_quality(alt,tol)
                    if ap>=.70 and av>value+.015:
                        chains,s,is_full=recovered,alt,False
        if records is not None:
            records.append(Trace(target,closed,chains,s,initial,is_full,target,0))
        if not chains: continue
        d,e,l,r=s; hits+=int(np.sum(d<=tol)); fine_hit+=int(np.sum(d<=tol*.5))
        good+=int(np.sum(e<=tol)); fine_good+=int(np.sum(e<=tol*.5)); drawn+=len(e)
        length+=l; repeat+=r; base_length+=initial[2]; base_repeat+=initial[3]
        full+=int(is_full); partial+=int(not is_full); closed_ok+=int(closed and is_full)
        for ch in chains:
            paths.append(roads.xy[ch]); keys.update((min(u,v),max(u,v)) for u,v in zip(ch,ch[1:]))
    cov=hits/max(total,1); prec=good/max(drawn,1); fine=f1(fine_hit/max(total,1),fine_good/max(drawn,1))
    score=.65*f1(cov,prec)+.35*fine-.08*repeat/max(length,1e-9)
    if not cs: score=cov=prec=fine=1.
    return dict(score=score,coverage=cov,precision=prec,fine_f1=fine,contours=len(cs),routed=full,
                partial_contours=partial,closed_required=sum(c for _,c in cs),closed_routed=closed_ok,
                length_m=length,repeated_m=repeat,baseline_length_m=base_length,baseline_repeated_m=base_repeat,
                repaired_contours=repaired),paths,keys


def trace_quality(s,tol):
    d,e,_,_=s
    if not len(d) or not len(e): return (0.,0.,0.)
    return (float(np.mean(d<=tol)),float(np.mean(e<=tol)),
            f1(float(np.mean(d<=tol*.5)),float(np.mean(e<=tol*.5))))


def close_shape(a,b,tol):
    """Symmetric distance in the same world camera, never a translated shape."""
    if a.closed!=b.closed or not a.full or not b.full or b.age>=2:
        return math.inf
    x,y=a.target,b.origin
    if not len(x) or not len(y): return math.inf
    limit=tol*.25
    if np.any(np.abs(x.min(0)-y.min(0))>limit) or np.any(np.abs(x.max(0)-y.max(0))>limit):
        return math.inf
    if not a.closed and min(max(np.linalg.norm(x[0]-y[0]),np.linalg.norm(x[-1]-y[-1])),
                            max(np.linalg.norm(x[0]-y[-1]),np.linalg.norm(x[-1]-y[0])))>limit:
        return math.inf
    return max(float(cKDTree(x).query(y)[0].max()),float(cKDTree(y).query(x)[0].max()))


def stable_traces(roads,current,previous,tol):
    """Reuse a real full walk only after checking it against the current target.

    Compare with a fresh route, not just the previous frame's quality. The
    original target and age bound prevent cumulative drift and frozen motion.
    """
    if len(current)!=len(previous): return current,0
    pairs=[]
    for i,a in enumerate(current):
        for j,b in enumerate(previous):
            d=close_shape(a,b,tol)
            if d<=tol*.25: pairs.append((d,i,j))
    # Ambiguous matches are left fresh rather than swapping nearby components.
    ci={i:sum(k==i for _,k,_ in pairs) for _,i,_ in pairs}
    cj={j:sum(k==j for _,_,k in pairs) for _,_,j in pairs}
    result=list(current); reused=0
    for _,i,j in sorted(pairs):
        if ci[i]!=1 or cj[j]!=1: continue
        a,b=current[i],previous[j]
        if a.chains==b.chains: continue
        if len(b.chains)!=1 or (a.closed and b.chains[0][0]!=b.chains[0][-1]): continue
        s=measure(roads,b.chains,a.target,tol)
        fresh=trace_quality(a.stats,tol); candidate=trace_quality(s,tol)
        if any(c+eps+1e-9<f for c,f,eps in zip(candidate,fresh,(.005,.005,.01))): continue
        if s[2]>a.stats[2]*1.05 or s[3]>a.stats[3]+tol*.5: continue
        result[i]=replace(a,chains=b.chains,stats=s,origin=b.origin,age=b.age+1)
        reused+=1
    return result,reused


def summarize_traces(roads,traces,original,tol):
    hits=total=good=drawn=fine_hit=fine_good=0
    length=repeat=0.; paths=[]; keys=set()
    for t in traces:
        d,e,l,r=t.stats; total+=len(t.target)
        hits+=int(np.sum(d<=tol)); fine_hit+=int(np.sum(d<=tol*.5))
        good+=int(np.sum(e<=tol)); fine_good+=int(np.sum(e<=tol*.5)); drawn+=len(e)
        length+=l; repeat+=r
        for ch in t.chains:
            paths.append(roads.xy[ch]); keys.update((min(u,v),max(u,v)) for u,v in zip(ch,ch[1:]))
    cov=hits/max(total,1); prec=good/max(drawn,1); fine=f1(fine_hit/max(total,1),fine_good/max(drawn,1))
    score=.65*f1(cov,prec)+.35*fine-.08*repeat/max(length,1e-9)
    if not traces: score=cov=prec=fine=1.
    m=dict(original,score=score,coverage=cov,precision=prec,fine_f1=fine,length_m=length,repeated_m=repeat)
    return m,paths,keys


class StablePlanner(GlobalPlanner):
    def __init__(self,*args,memo,state,temporal=True,**kwargs):
        super().__init__(*args,**kwargs); self.memo=memo; self.state=state; self.temporal=temporal
        self.records={}; self.final={}; self.depth=0
    def get(self,cam,i,fast=False):
        key=(cam,i)
        if not fast and key in self.final: return self.final[key]
        cache=self.raw if fast else self.cache
        if key not in cache:
            r,c=cam; roads=self.regions[r][1]
            if fast:
                cache[key]=(baseline(roads,self.frames[i],c,False,route_fn=self.memo)[0],[],set())
            else:
                records=[]
                cache[key]=evaluate(roads,self.frames[i],c,self.repair,route_fn=self.memo,records=records)
                self.records[key]=records
        return cache[key]
    def plan(self,a,b,previous=None,hints=()):
        # Inherited planning makes probes in non-chronological order. Only
        # stabilize after final camera selection, in real playback order.
        self.depth+=1
        try: blocks=super().plan(a,b,previous,hints)
        finally: self.depth-=1
        if self.depth: return blocks
        for lo,hi,cam,ok,n in blocks:
            r,c=cam; roads=self.regions[r][1]; tol=max(c[2]*.012,12.)
            for i in range(lo,hi):
                key=(cam,i); fresh=self.get(cam,i); records=self.records[key]; chosen=fresh; reused=0
                if self.temporal and self.state.get('camera')==cam and self.state.get('index')==i-1:
                    alt,count=stable_traces(roads,records,self.state['traces'],tol)
                    if count:
                        candidate=summarize_traces(roads,alt,fresh[0],tol)
                        m,p,k=candidate; base=fresh[0]; prior=self.state['keys']
                        def jaccard(x): return len(x&prior)/max(len(x|prior),1)
                        if (self.gate(base) and self.gate(m) and all(m[name]+eps+1e-9>=base[name] for name,eps in
                            [('coverage',.005),('precision',.005),('fine_f1',.01)]) and
                            jaccard(k)>jaccard(fresh[2])+1e-9):
                            chosen=candidate; records=alt; reused=count
                m,paths,keys=chosen
                self.final[key]=(dict(m,temporal_reused_contours=reused),paths,keys)
                self.state.update(camera=cam,index=i,traces=records,keys=keys)
            print('[V64]',lo,hi,'route calls',self.memo.misses,'cache hits',self.memo.hits,flush=True)
        return blocks


def configure(ap):
    original=configure_v63(ap)
    ap.add_argument('--route-cache-size',type=int,default=2048)
    ap.add_argument('--no-temporal',action='store_true',help='Disable guarded prior-frame route selection')
    def factories(args):
        roads_factory,_=original(args)
        if not 0<=args.route_cache_size<=8192: ap.error('Route cache size must be 0-8192')
        memo=RouteMemo(args.route_cache_size); state={}
        configure.memo=memo; configure.output=args.output
        scales=sorted(set(s*1000 for s in args.scales_km)); angles=sorted(set(args.angles))
        return roads_factory,lambda *a:StablePlanner(*a,scales=scales,angles=angles,memo=memo,state=state,temporal=not args.no_temporal)
    return factories


def main():
    try:
        video_main(graph_name='Full Hanoi',default_output='output/v64',cartography_factory=GlobalCartography,configure=configure,version='V6.4')
    except SystemExit as exc:
        if exc.code!=2: raise
        report(); raise
    else: report()


def report():
    directory=configure.output; memo=configure.memo
    with (directory/'frames.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    path=directory/'metrics.json'; m=json.loads(path.read_text(encoding='utf8'))
    j=[float(r['edge_jaccard']) for r in rows if r['edge_jaccard']]
    m.update(route_cache_hits=memo.hits,route_calls=memo.misses,route_seconds=memo.seconds,
             temporal_reused_contours=sum(int(r['temporal_reused_contours']) for r in rows),
             edge_jaccard_mean=float(np.mean(j)) if j else None)
    path.write_text(json.dumps(m,indent=2),encoding='utf8')
    print('[V64]',m,flush=True)


if __name__=='__main__': main()
