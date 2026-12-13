"""V6.5: exact segment memoization and guarded motion-aware road fragment reuse."""
from collections import Counter, OrderedDict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import csv
import json
import numpy as np
import cv2
from scipy.spatial import cKDTree
from v6_shape_lab import sample
from v62_video import measure, main as video_main
from v63_global import GlobalPlanner, GlobalCartography, configure as configure_v63
from v64_temporal import (local_search, StablePlanner, stable_traces,
                          summarize_traces, trace_quality)


class SegmentMemo:
    """Cache identical directed corridor problems, never quantize coordinates.

    Paths are read-only internally. Cap both entry count and total path nodes;
    the complete-contour memo remains separate.
    """
    def __init__(self, capacity=2048, node_budget=250000, search_fn=None):
        self.capacity=capacity
        self.node_budget=node_budget
        self.search_fn=search_fn
        self.cache=OrderedDict()
        self.nodes=0
        self.hits=self.misses=0
        self.seconds=0.

    def __call__(self,roads,sources,targets,a,b,tol):
        key=(id(roads),tuple(sources),tuple(targets),float(tol),
             np.asarray(a,dtype=np.float64).tobytes(),
             np.asarray(b,dtype=np.float64).tobytes())
        if key in self.cache:
            self.hits+=1
            self.cache.move_to_end(key)
            return self.cache[key][0]
        self.misses+=1
        t=perf_counter()
        try:
            result=(self.search_fn or local_search)(roads,sources,targets,a,b,tol)
        finally:
            self.seconds+=perf_counter()-t
        size=sum(len(path) for row in result.values() for _,path in row.values())
        if self.capacity and size<=self.node_budget:
            self.cache[key]=(result,size)
            self.nodes+=size
            while len(self.cache)>self.capacity or self.nodes>self.node_budget:
                _,(_,old)=self.cache.popitem(last=False)
                self.nodes-=old
        return result


def route_segments(roads,p,closed,tol,search_fn):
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
    transitions=[search_fn(roads,src,dst,a,b,tol) for a,b,src,dst in zip(anchors[:-1],anchors[1:],layers[:-1],layers[1:])]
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



class MotionMemo:
    """Bounded exact cache shared between coarse and refined passes and blocks."""
    def __init__(self, capacity=2048, segment_capacity=2048):
        self.segments=SegmentMemo(segment_capacity)
        self.capacity=capacity; self.cache=OrderedDict()
        self.hits=0; self.misses=0; self.seconds=0.; self.cached_nodes=0
    def __call__(self,roads,p,closed,tol):
        if not self.capacity:
            self.misses+=1; t=perf_counter()
            try: return route_segments(roads,p,closed,tol,self.segments)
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
        try: value=route_segments(roads,p,closed,tol,self.segments)
        finally: self.seconds+=perf_counter()-t
        # Bound memory for unusually long walks as well as entry count.
        if value is None or len(value)<=4000:
            self.cache[key]=tuple(value) if value is not None else None
            self.cached_nodes+=len(value) if value is not None else 0
            while len(self.cache)>self.capacity or self.cached_nodes>500000:
                _,old=self.cache.popitem(last=False)
                self.cached_nodes-=len(old) if old is not None else 0
        return value



def edge_keys(chain):
    return {(min(u,v),max(u,v)) for u,v in zip(chain,chain[1:])}


def source_matches(current,previous,tol):
    """Mutual unique contour matches using local overlap, not whole-shape equality.

    Targets remain in the same world camera. Contour births/deaths do not
    invalidate other unambiguous matches. Never match incomplete paths.
    """
    scores={}
    for i,a in enumerate(current):
        if not a.full or len(a.chains)!=1 or len(a.target)<2:
            continue
        tree=cKDTree(a.target)
        for j,b in enumerate(previous):
            if not b.full or len(b.chains)!=1 or a.closed!=b.closed or len(b.target)<2:
                continue
            if np.any(a.target.max(0)+tol<b.target.min(0)) or np.any(b.target.max(0)+tol<a.target.min(0)):
                continue
            ab=float(np.mean(tree.query(b.target)[0]<=tol*.65))
            ba=float(np.mean(cKDTree(b.target).query(a.target)[0]<=tol*.65))
            if min(ab,ba)>=.45:
                scores[i,j]=2*ab*ba/max(ab+ba,1e-9)
    def unique_best(items):
        order=sorted(items,key=lambda x:(-x[1],x[0]))
        if not order or (len(order)>1 and order[0][1]-order[1][1]<.08):
            return None
        return order[0][0]
    pairs=[]
    for i in range(len(current)):
        j=unique_best([(y,s) for (x,y),s in scores.items() if x==i])
        if j is not None and unique_best([(x,s) for (x,y),s in scores.items() if y==j])==i:
            pairs.append((i,j))
    return pairs


def aligned_chains(fresh,old,closed):
    """Align closed walks at a shared unique junction without reversing edges."""
    fresh=list(fresh); old=list(old)
    if not closed:
        return fresh,old
    if not fresh or not old or fresh[0]!=fresh[-1] or old[0]!=old[-1]:
        return fresh,old
    a,b=fresh[:-1],old[:-1]
    ca,cb=Counter(a),Counter(b)
    anchor=next((u for u in a if ca[u]==cb[u]==1),None)
    if anchor is None:
        return fresh,old
    x,y=a.index(anchor),b.index(anchor)
    return a[x:]+a[:x]+[anchor],b[y:]+b[:y]+[anchor]


def fragment_options(roads,a,b,tol,prior_keys,max_options=12):
    """Return a rotated fresh chain and bounded, disjoint candidate splices.

    A splice must follow the old directed walk between two identical junction
    IDs. Compare the old and new fragments against the *current* contour.
    """
    fresh,old=aligned_chains(a.chains[0],b.chains[0],a.closed)
    ca,cb=Counter(fresh),Counter(old)
    old_pos={u:j for j,u in enumerate(old) if cb[u]==1}
    pairs=[(i,old_pos[u]) for i,u in enumerate(fresh) if ca[u]==1 and u in old_pos]
    if a.closed and fresh[0]==old[0] and fresh[-1]==old[-1]:
        pairs=[(0,0)]+pairs+[(len(fresh)-1,len(old)-1)]
    tree=cKDTree(a.target)
    options=[]
    for (i,k),(j,l) in zip(pairs,pairs[1:]):
        if i>=j or k>=l or l-k<2 or (i==0 and j==len(fresh)-1):
            continue
        newpart=fresh[i:j+1]; oldpart=old[k:l+1]
        if newpart==oldpart:
            continue
        if not all(any(v==dest for v,_ in roads.adj[src]) for src,dest in zip(oldpart,oldpart[1:])):
            continue
        newkeys,oldkeys=edge_keys(newpart),edge_keys(oldpart)
        gain=len(oldkeys&prior_keys)-len(newkeys&prior_keys)
        if gain<=0:
            continue
        x,y=roads.xy[newpart],roads.xy[oldpart]
        lx=float(np.linalg.norm(np.diff(x,axis=0),axis=1).sum())
        ly=float(np.linalg.norm(np.diff(y,axis=0),axis=1).sum())
        if ly>1.12*lx+.10*tol:
            continue
        dx=tree.query(sample(x,max(tol*.22,3.)))[0]
        dy=tree.query(sample(y,max(tol*.22,3.)))[0]
        if (np.mean(dy<=tol)+.005<np.mean(dx<=tol)
                or np.mean(dy<=tol*.5)+.02<np.mean(dx<=tol*.5)
                or np.quantile(dy,.95)>max(tol,np.quantile(dx,.95))+.10*tol):
            continue
        options.append((gain,i,j,oldpart))
    return fresh,sorted(options,key=lambda x:(-x[0],x[1]))[:max_options]


def splice_chain(fresh,options):
    out=[]; cursor=0
    for _,i,j,part in sorted(options,key=lambda x:x[1]):
        if i<cursor:
            raise ValueError('Overlapping fragment replacements')
        out.extend(fresh[cursor:i]); out.extend(part[:-1]); cursor=j
    return out+fresh[cursor:]


def acceptable_trace(a,stats,tol):
    baseline=trace_quality(a.stats,tol)
    candidate=trace_quality(stats,tol)
    return (all(c+e+1e-9>=f for c,f,e in zip(candidate,baseline,(.005,.005,.01)))
            and stats[2]<=a.stats[2]*1.05+1e-9
            and stats[3]<=a.stats[3]+tol*.25+1e-9)


def motion_traces(roads,current,previous_fresh,tol,prior_keys,diagnostics=None):
    """Try previous fresh fragments, then validate the complete current contour.

    Only the immediately preceding *fresh* solution is eligible. This avoids
    cumulative drift through repeated approximate reuse. No source frames are
    skipped. Partial/unmatched contours remain fresh.
    """
    result=list(current); reused=0
    pairs=source_matches(current,previous_fresh,tol)
    if diagnostics is not None:
        diagnostics['motion_matched_contours']=len(pairs)
    for i,j in pairs:
        a,b=current[i],previous_fresh[j]
        fresh,options=fragment_options(roads,a,b,tol,prior_keys)
        if diagnostics is not None:
            diagnostics['motion_candidate_fragments']+=len(options)
        if not options:
            continue
        # First try all locally acceptable fragments, then a bounded set of
        # individual alternatives if the full combination loses shape quality.
        attempts=[options]+[[o] for o in options[:4]] if len(options)>1 else [options]
        best=None
        basekeys=edge_keys(a.chains[0])
        overlap=lambda k:len(k&prior_keys)/max(len(k|prior_keys),1)
        for chosen in attempts:
            chain=splice_chain(fresh,chosen)
            if a.closed and chain[0]!=chain[-1]:
                continue
            gain=overlap(edge_keys(chain))-overlap(basekeys)
            if gain<=1e-9:
                continue
            s=measure(roads,[chain],a.target,tol)
            if acceptable_trace(a,s,tol) and (best is None or gain>best[0]):
                best=(gain,chain,s,len(chosen))
        if best:
            _,chain,s,count=best
            result[i]=replace(a,chains=[chain],stats=s,origin=a.target,age=0)
            reused+=count
    return result,reused


def frame_candidate(planner,roads,traces,fresh,tol,prior):
    candidate=summarize_traces(roads,traces,fresh[0],tol)
    m,_,keys=candidate; base=fresh[0]
    overlap=lambda k:len(k&prior)/max(len(k|prior),1)
    if (planner.gate(base) and planner.gate(m)
            and all(m[k]+e+1e-9>=base[k] for k,e in
                    [('coverage',.005),('precision',.005),('fine_f1',.01)])
            and m['length_m']<=base['length_m']*1.05+1e-9
            and m['repeated_m']<=base['repeated_m']+tol*.25*max(len(traces),1)+1e-9
            and overlap(keys)>overlap(fresh[2])+1e-9):
        return candidate
    return None


class MotionPlanner(StablePlanner):
    def plan(self,a,b,previous=None,hints=()):
        # Camera selection is identical to V6.4 and sees only fresh results.
        self.depth+=1
        try:
            blocks=GlobalPlanner.plan(self,a,b,previous,hints)
        finally:
            self.depth-=1
        if self.depth:
            return blocks
        for lo,hi,cam,ok,n in blocks:
            r,c=cam; roads=self.regions[r][1]; tol=max(c[2]*.012,12.)
            for i in range(lo,hi):
                key=(cam,i); fresh=self.get(cam,i); records=self.records[key]
                selected=records; chosen=fresh; whole=fragments=0
                diagnostics=dict(motion_matched_contours=0,motion_candidate_fragments=0,
                                 motion_local_accepted_fragments=0,motion_frame_rejected=0)
                if self.temporal and self.state.get('camera')==cam and self.state.get('index')==i-1:
                    prior=self.state['keys']
                    alt,count=motion_traces(roads,records,self.state['fresh_traces'],tol,prior,diagnostics)
                    diagnostics['motion_local_accepted_fragments']=count
                    if count:
                        candidate=frame_candidate(self,roads,alt,fresh,tol,prior)
                        if candidate is not None:
                            chosen,selected,fragments=candidate,alt,count
                        else:
                            diagnostics['motion_frame_rejected']=1
                    # Keep V6.4 whole-contour stabilization as a fallback.
                    if not fragments:
                        alt,count=stable_traces(roads,records,self.state['traces'],tol)
                        if count:
                            candidate=frame_candidate(self,roads,alt,fresh,tol,prior)
                            if candidate is not None:
                                chosen,selected,whole=candidate,alt,count
                m,paths,keys=chosen
                # Opt-in downstream quality pass; V6.5/V6.6 do not retain these.
                if hasattr(self,'selected_records'):
                    self.selected_records[key]=selected
                self.final[key]=(dict(m,temporal_reused_contours=whole,
                                      temporal_reused_fragments=fragments,**diagnostics),paths,keys)
                self.state.update(camera=cam,index=i,traces=selected,
                                  fresh_traces=records,keys=keys)
            print('[V65]',lo,hi,'route calls',self.memo.misses,
                  'segment cache hits',self.memo.segments.hits,flush=True)
        return blocks


def configure(ap):
    original=configure_v63(ap)
    ap.add_argument('--route-cache-size',type=int,default=2048)
    ap.add_argument('--segment-cache-size',type=int,default=2048)
    ap.add_argument('--no-temporal',action='store_true')
    def factories(args):
        roads_factory,_=original(args)
        if not all(0<=v<=8192 for v in (args.route_cache_size,args.segment_cache_size)):
            ap.error('Cache sizes must be 0-8192')
        memo=MotionMemo(args.route_cache_size,args.segment_cache_size)
        configure.memo=memo; configure.output=args.output
        scales=sorted(set(s*1000 for s in args.scales_km)); angles=sorted(set(args.angles))
        return roads_factory,lambda *a:MotionPlanner(*a,scales=scales,angles=angles,
                            memo=memo,state=state,temporal=not args.no_temporal)
    state={}
    return factories


def report(version='V65'):
    directory=configure.output; memo=configure.memo
    with (directory/'frames.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    path=directory/'metrics.json'; m=json.loads(path.read_text(encoding='utf8'))
    j=[float(r['edge_jaccard']) for r in rows if r['edge_jaccard']]
    m.update(route_cache_hits=memo.hits,route_calls=memo.misses,route_seconds=memo.seconds,
             segment_cache_hits=memo.segments.hits,segment_search_calls=memo.segments.misses,
             segment_search_seconds=memo.segments.seconds,
             temporal_reused_contours=sum(int(r['temporal_reused_contours']) for r in rows),
             temporal_reused_fragments=sum(int(r['temporal_reused_fragments']) for r in rows),
             temporal_fragment_frames=sum(int(r['temporal_reused_fragments'])>0 for r in rows),
             edge_jaccard_mean=float(np.mean(j)) if j else None)
    for k in ('motion_matched_contours','motion_candidate_fragments',
              'motion_local_accepted_fragments','motion_frame_rejected'):
        m[k]=sum(int(r[k]) for r in rows)
    path.write_text(json.dumps(m,indent=2),encoding='utf8')
    print(f'[{version}]',m,flush=True)


def main():
    video_main(graph_name='Full Hanoi',default_output='output/v65',
               cartography_factory=GlobalCartography,configure=configure,version='V6.5')
    report()


if __name__=='__main__':
    main()
