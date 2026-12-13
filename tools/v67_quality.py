"""V6.7: bounded shape refinement of the selected V6.6 road walks.

Camera selection, source timestamps and the certified segment solver are
unchanged. All candidates are measured against the same current source.
"""
import csv
import json
from collections import Counter
from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree

import v65_motion as motion
import v66_fast as fast
from v6_shape_lab import sample, transform
from v62_video import measure, main as video_main
from v63_global import GlobalCartography
from v64_temporal import trace_quality, summarize_traces


def adaptive_anchors(p, closed, tol):
    """Preserve corners with finer simplification and denser nearby anchors."""
    p=np.asarray(p,dtype=float)
    if len(p)<2:
        return p
    q=cv2.approxPolyDP(p.astype('float32').reshape(-1,1,2),
                       max(tol*.18,2.),closed)[:,0].astype(float)
    if len(q)<(3 if closed else 2):
        return np.empty((0,2))
    if closed and np.array_equal(q[0],q[-1]):
        q=q[:-1]
    if len(q)<(3 if closed else 2):
        return np.empty((0,2))
    corner=np.zeros(len(q),bool)
    for i in range(len(q)) if closed else range(1,len(q)-1):
        a=q[i]-q[i-1]; b=q[(i+1)%len(q)]-q[i]
        den=np.linalg.norm(a)*np.linalg.norm(b)
        corner[i]=den>1e-9 and float(a@b)/den<.866
    if closed:
        q=np.vstack([q,q[0]]); corner=np.r_[corner,corner[0]]
    pieces=[]
    for i,(a,b) in enumerate(zip(q[:-1],q[1:])):
        step=max(tol*(.85 if corner[i] or corner[i+1] else 1.6),12.)
        pieces.append(sample(np.array([a,b]),step)[:-1])
    return np.vstack(pieces+[q[-1:]])


def direction_cost(roads,path,a,b):
    """Penalize reverse movement and excessive lateral travel on real edges."""
    axis=b-a; norm=float(np.linalg.norm(axis))
    if norm<1e-9 or len(path)<2:
        return 0.
    delta=np.diff(roads.xy[path],axis=0)
    projection=delta@(axis/norm)
    return float(.65*np.maximum(-projection,0).sum()
                 +.25*(np.linalg.norm(delta,axis=1)-np.abs(projection)).sum())


def valid_chain(roads,chain,closed):
    return (chain is not None and len(chain)>=3
            and len(set(chain))>=(3 if closed else 2)
            and (not closed or chain[0]==chain[-1])
            and all(any(v==dest for v,_ in roads.adj[src])
                    for src,dest in zip(chain,chain[1:])))


def adaptive_route(roads,p,closed,tol,search):
    """Layered DP over real node candidates; certified costs for tighter corridors.

    Direction cost re-ranks returned segment paths; it does not claim a global
    optimum under the new objective. No geometric line is used as a road.
    """
    anchors=adaptive_anchors(p,closed,tol)
    if len(anchors)<2:
        return None
    layers=[]
    for a in anchors:
        ds,ids=roads.tree.query(a,k=min(60,len(roads.xy)))
        chosen=[]
        for d,i in zip(np.atleast_1d(ds),np.atleast_1d(ids)):
            if d>max(tol*3.5,30.):
                break
            if all(np.linalg.norm(roads.xy[i]-roads.xy[j])>=max(tol*.50,8.)
                   for j in chosen):
                chosen.append(int(i))
            if len(chosen)==5:
                break
        if not chosen:
            return None
        layers.append(chosen)
    if closed:
        layers[-1]=layers[0]
    transitions=[]
    for a,b,src,dst in zip(anchors[:-1],anchors[1:],layers[:-1],layers[1:]):
        found=search(roads,src,dst,a,b,tol*.85)
        transitions.append({u:{v:(cost+direction_cost(roads,path,a,b),path)
                               for v,(cost,path) in row.items()}
                            for u,row in found.items()})
    best=None
    for start in layers[0] if closed else [None]:
        states={u:(float(np.linalg.norm(roads.xy[u]-anchors[0])),[u])
                for u in layers[0] if start is None or u==start}
        for idx,trans in enumerate(transitions):
            nxt={}
            for u,(cost,chain) in states.items():
                for v,(delta,path) in trans.get(u,{}).items():
                    value=cost+delta+2.*np.linalg.norm(roads.xy[v]-anchors[idx+1])
                    if v not in nxt or value<nxt[v][0]:
                        nxt[v]=(value,chain+path[1:])
            states=nxt
            if not states:
                break
        if states:
            sol=states.get(start) if closed else min(states.values(),key=lambda x:x[0])
            if sol and valid_chain(roads,sol[1],closed) and (best is None or sol[0]<best[0]):
                best=sol
    return best[1] if best else None


def merit(t,tol):
    cov,prec,fine=trace_quality(t.stats,tol)
    length,repeat=t.stats[2:]
    return .20*cov+.35*prec+.45*fine-.15*repeat/max(length,1e-9)+.04*int(t.full)


def accept_trace(old,new,tol):
    a=trace_quality(old.stats,tol); b=trace_quality(new.stats,tol)
    if old.full and not new.full:
        return False
    # Allow a small local precision loss only for recovered whole contours;
    # the final frame guard remains strictly non-regressive.
    precision_slack=.01 if new.full and not old.full else 0.
    if b[0]+1e-9<a[0] or b[1]+precision_slack+1e-9<a[1] or b[2]+1e-9<a[2]:
        return False
    if old.full and (new.stats[2]>old.stats[2]*1.05+1e-9
                     or new.stats[3]>old.stats[3]+1e-9):
        return False
    return merit(new,tol)>merit(old,tol)+1e-7 or (new.full and not old.full)


def candidate_trace(roads,t,chain,tol):
    if not valid_chain(roads,chain,t.closed):
        return None
    s=measure(roads,[chain],t.target,tol)
    alt=replace(t,chains=[chain],stats=s,full=True,origin=t.target,age=0)
    return alt if accept_trace(t,alt,tol) else None


def clean_loops(roads,t,tol,limit=12):
    """Test returning subwalk removal; retain real directed adjacency."""
    if not t.full or len(t.chains)!=1:
        return t
    for _ in range(3):
        chain=list(t.chains[0]); last={}; loops=[]
        for j,u in enumerate(chain):
            if u in last and j-last[u]>1 and (last[u],j)!=(0,len(chain)-1):
                loops.append((last[u],j))
            last[u]=j
        if not loops:
            break
        prefix=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(roads.xy[chain],axis=0),axis=1))]
        best=t
        for i,j in sorted(loops,key=lambda z:-(prefix[z[1]]-prefix[z[0]]))[:limit]:
            alt=candidate_trace(roads,t,chain[:i+1]+chain[j+1:],tol)
            if alt is not None and merit(alt,tol)>merit(best,tol):
                best=alt
        if best is t:
            break
        t=best
    return t


def local_options(roads,t,tol,search,limit):
    """Replace only a high-error subwalk with fixed junction endpoints.

    Restrict to near-straight, ordered source arcs; curved/seam intervals
    are left to the adaptive whole-contour candidate.
    """
    if not t.full or len(t.chains)!=1 or limit<=0:
        return [],0
    chain=list(t.chains[0]); xy=roads.xy[chain]; target=t.target
    if len(chain)<5 or len(target)<3:
        return [],0
    d,idx=cKDTree(target).query(xy)
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    ts=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(target,axis=0),axis=1))]
    windows=[]; options=[]; calls=0
    for k in np.argsort(-d,kind='stable'):
        if d[k]<tol*.5 or k==0 or k==len(chain)-1:
            continue
        i=max(0,int(np.searchsorted(s,s[k]-tol*1.2))-1)
        j=min(len(chain)-1,int(np.searchsorted(s,s[k]+tol*1.2)))
        if j-i<3 or chain[i]==chain[j] or max(d[i],d[j])>tol:
            continue
        if any(i<b and j>a for a,b in windows):
            continue
        u,v=int(idx[i]),int(idx[j]); a,b=target[u],target[v]
        chord=float(np.linalg.norm(b-a))
        if chord<tol*.25 or abs(ts[v]-ts[u])>1.3*chord or chord>3.5*tol:
            continue
        windows.append((i,j)); calls+=1
        found=search(roads,[chain[i]],[chain[j]],a,b,tol*.8)
        result=found.get(chain[i],{}).get(chain[j])
        if result:
            _,part=result
            alt=candidate_trace(roads,t,chain[:i]+part+chain[j+1:],tol)
            if alt is not None:
                options.append(alt)
        if calls>=limit:
            break
    return options,calls


def frame_metrics(roads,traces,original,tol):
    m,paths,keys=summarize_traces(roads,traces,original,tol)
    m.update(routed=sum(t.full for t in traces),
             partial_contours=sum(bool(t.chains) and not t.full for t in traces),
             closed_routed=sum(t.full and t.closed for t in traces))
    return m,paths,keys


def frame_guard(base,candidate,gate,prior):
    old,_,old_keys=base; new,_,new_keys=candidate
    if gate(old) and not gate(new):
        return False
    if any(new[k]+1e-9<old[k] for k in
           ('coverage','precision','fine_f1','routed','closed_routed')):
        return False
    if old['length_m']>0 and new['length_m']>old['length_m']*1.10+1e-9:
        return False
    if new['repeated_m']/max(new['length_m'],1e-9)>old['repeated_m']/max(old['length_m'],1e-9)+1e-9:
        return False
    if prior is not None:
        overlap=lambda keys:len(keys&prior)/max(len(keys|prior),1)
        if overlap(new_keys)+.03+1e-9<overlap(old_keys):
            return False
    return True


class QualityPlanner(motion.MotionPlanner):
    def __init__(self,*a,quality_state,reroutes,local_budget,enabled,**kw):
        super().__init__(*a,**kw)
        self.selected_records={}
        self.quality_state=quality_state
        self.reroutes=reroutes; self.local_budget=local_budget; self.enabled=enabled

    def plan(self,a,b,previous=None,hints=()):
        blocks=super().plan(a,b,previous,hints)
        if self.depth:
            return blocks
        for lo,hi,cam,_,_ in blocks:
            r,c=cam; roads=self.regions[r][1]; tol=max(c[2]*.012,12.)
            for i in range(lo,hi):
                key=(cam,i); base=self.final[key]; chosen=base
                original=self.selected_records.pop(key)
                selected=list(original); reroutes=local_calls=accepted=cleaned=completed=local_accepted=adaptive_accepted=rejected=0
                prior=self.quality_state.get('keys') if (
                    self.quality_state.get('camera')==cam and self.quality_state.get('index')==i-1) else None
                order=sorted(range(len(original)),key=lambda j:(
                    original[j].full,merit(original[j],tol),-len(original[j].target)))
                if self.enabled:
                    for j in order:
                        t=selected[j]; options=[]
                        clean=clean_loops(roads,t,tol)
                        if clean is not t:
                            options.append(('cleanup',clean))
                        cov,prec,fine=trace_quality(t.stats,tol)
                        if local_calls<self.local_budget and (fine<.85 or prec<.95):
                            alternatives,calls=local_options(roads,clean,tol,self.memo.segments,
                                                              self.local_budget-local_calls)
                            local_calls+=calls
                            options.extend(('local',v) for v in alternatives)
                        if reroutes<self.reroutes and (not t.full or fine<.84 or prec<.92):
                            p,closed=self.frames[i][j]; q=transform(p,c)
                            reroutes+=1
                            chain=adaptive_route(roads,q if t.full else q[::-1],closed,tol,self.memo.segments)
                            alt=candidate_trace(roads,t,chain,tol)
                            if alt is not None:
                                options.append(('adaptive',clean_loops(roads,alt,tol)))
                        for mode,alt in sorted(options,key=lambda x:-merit(x[1],tol)):
                            trial=list(selected); trial[j]=alt
                            candidate=frame_metrics(roads,trial,base[0],tol)
                            if not frame_guard(chosen,candidate,self.gate,prior) or not frame_guard(base,candidate,self.gate,prior):
                                rejected+=1
                                continue
                            selected=trial; chosen=candidate; accepted+=1
                            cleaned+=int(mode=='cleanup')
                            local_accepted+=int(mode=='local')
                            adaptive_accepted+=int(mode=='adaptive')
                            completed+=int(alt.full and not t.full)
                            break
                if hasattr(self, 'v73_traces'):
                    self.v73_traces[key]=selected
                m,paths,keys=chosen
                self.final[key]=(dict(m,shape_reroutes=reroutes,shape_local_searches=local_calls,
                    shape_accepted=accepted,shape_cleaned=cleaned,shape_local_accepted=local_accepted,
                    shape_adaptive_accepted=adaptive_accepted,shape_completed=completed,
                    shape_rejected=rejected),paths,keys)
                self.quality_state.update(camera=cam,index=i,keys=keys)
            print('[V67]',lo,hi,'refined contours',
                  sum(self.final[(cam,i)][0]['shape_accepted'] for i in range(lo,hi)),flush=True)
        return blocks


def configure(ap):
    original=fast.configure(ap)
    ap.add_argument('--shape-reroutes',type=int,default=2,help='Max adaptive contour solves per frame')
    ap.add_argument('--shape-local',type=int,default=3,help='Max fixed-endpoint local searches per frame')
    ap.add_argument('--no-shape-refine',action='store_true',help='V6.6 ablation')
    baseline_state={}; quality_state={}
    def factories(args):
        roads_factory,_=original(args)
        if not 0<=args.shape_reroutes<=6 or not 0<=args.shape_local<=12:
            ap.error('Shape budgets: reroutes 0-6, local 0-12')
        scales=sorted(set(s*1000 for s in args.scales_km)); angles=sorted(set(args.angles))
        return roads_factory,lambda *a:QualityPlanner(*a,scales=scales,angles=angles,
            memo=motion.configure.memo,state=baseline_state,temporal=not args.no_temporal,
            quality_state=quality_state,reroutes=args.shape_reroutes,local_budget=args.shape_local,
            enabled=not args.no_shape_refine)
    return factories


def main():
    video_main(graph_name='Full Hanoi',default_output='output/v67',
               cartography_factory=GlobalCartography,configure=configure,version='V6.7')
    motion.report(version='V67')
    directory=motion.configure.output
    with (directory/'frames.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    path=directory/'metrics.json'; m=json.loads(path.read_text(encoding='utf8'))
    for k in ('shape_reroutes','shape_local_searches','shape_accepted','shape_cleaned',
              'shape_local_accepted','shape_adaptive_accepted','shape_completed','shape_rejected'):
        m[k]=sum(int(r[k]) for r in rows)
    m['repeat_ratio']=m['repeated_m']/max(m['length_m'],1e-9)
    search=fast.configure.search
    m.update(search_backend='certified' if search else 'v65_full',
             corridor_factor=fast.configure.factor if search else None)
    if search:
        m.update(search.diagnostics())
    path.write_text(json.dumps(m,indent=2),encoding='utf8')
    print('[V67 QUALITY]',{k:v for k,v in m.items() if k.startswith('shape_') or k=='repeat_ratio'},flush=True)


if __name__=='__main__':
    main()
