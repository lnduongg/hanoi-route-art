"""V6.2: quality-gated adaptive camera planning and real-road contour recovery."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree
from v6_shape_lab import Roads, contours, sample, screen, route, transform
from v61_video import cleanup, repair_missing, evaluate as baseline


def f1(a,b):
    return 2*a*b/max(a+b,1e-9)


def measure(roads,chains,target,tol):
    if not chains:
        return np.full(len(target),np.inf),np.array([]),0.,0.
    points=[]; length=repeat=0.; seen=set()
    for chain in chains:
        p=roads.xy[chain]; points.append(sample(p,max(tol*.22,3.)))
        for u,v,l in zip(chain,chain[1:],np.linalg.norm(np.diff(p,axis=0),axis=1)):
            if not any(j==v for j,_ in roads.adj[u]): raise RuntimeError('Invalid directed edge')
            k=(min(u,v),max(u,v)); length+=l
            if k in seen: repeat+=l
            seen.add(k)
    r=np.vstack(points)
    return cKDTree(r).query(target)[0],cKDTree(target).query(r)[0],length,repeat


def shape_quality(s,tol):
    d,e,_,_=s
    cov=float(np.mean(d<=tol)); prec=float(np.mean(e<=tol)) if len(e) else 0.
    fine=f1(float(np.mean(d<=tol*.5)),float(np.mean(e<=tol*.5)) if len(e) else 0.)
    return cov,prec,.75*f1(cov,prec)+.25*fine


def partial_paths(roads,q,tol):
    """Recover contiguous open road walks; never connect their endpoints artificially."""
    p=sample(q,max(tol*.5,3.)); paths=[]
    def recover(a,b,depth):
        part=p[a:b+1]; target=sample(part,max(tol*.22,3.))
        if len(part)<3 or np.linalg.norm(np.diff(part,axis=0),axis=1).sum()<tol: return
        # Avoid routing through an area with no nearby road support.
        if np.mean(roads.tree.query(target)[0]<=tol*2.5)<.30: return
        best=None; score=-1.
        for shape in (part,part[::-1]):
            chain=route(roads,shape,False,tol)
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


def evaluate(roads,cs,camera,repair=True):
    tol=max(camera[2]*.012,12.); hits=total=good=drawn=fine_hit=fine_good=0
    length=repeat=base_length=base_repeat=0.; full=partial=closed_ok=repaired=0; paths=[]; keys=set()
    for p,closed in cs:
        q=transform(p,camera); target=sample(q,max(tol*.22,3.)); total+=len(target)
        chain=route(roads,q,closed,tol); original=chain
        if not chain and repair:
            chain=repair_missing(roads,q,closed,tol,target); repaired+=int(chain is not None)
        initial=measure(roads,[original] if original else [],target,tol)
        if chain:
            if closed and chain[0]!=chain[-1]: raise RuntimeError('Open closed contour')
            chain,_,_=cleanup(roads,chain,target,tol,closed)
        chains=[chain] if chain else []; s=measure(roads,chains,target,tol)
        cov,prec,value=shape_quality(s,tol); is_full=bool(chain)
        if repair and (not chain or cov<.78 or prec<.65):
            # First try a continuous open walk around the shape, even if closure failed.
            alternate=route(roads,q,False,tol) if closed else route(roads,q[::-1],False,tol)
            if alternate:
                alt=measure(roads,[alternate],target,tol); ac,ap,av=shape_quality(alt,tol)
                if ap>=.72 and av>value+.015:
                    chains,s,cov,prec,value,is_full=[alternate],alt,ac,ap,av,not closed
            if cov<.88 or prec<.70:
                recovered=partial_paths(roads,q,tol)
                if recovered:
                    alt=measure(roads,recovered,target,tol); ac,ap,av=shape_quality(alt,tol)
                    if ap>=.70 and av>value+.015:
                        chains,s,is_full=recovered,alt,False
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


def passes(m,coverage=.85,precision=.75,fine=.40):
    return not m['contours'] or (m['coverage']>=coverage and m['precision']>=precision and m['fine_f1']>=fine)


def rank(ms,gate):
    valid=[m for m in ms if m['contours']]
    if not valid: return (1.,1.,1.,1.)
    quality=[m['score'] for m in valid]
    return (float(np.mean([gate(m) for m in valid])), min(m['coverage'] for m in valid),
            .65*float(np.mean(quality))+.35*min(quality),float(np.mean([m['precision'] for m in valid])))


class Planner:
    def __init__(self,regions,frames,gate,top=5,samples=5,refine=3,min_block=12,repair=True):
        self.regions=regions; self.frames=frames; self.gate=gate; self.top=top; self.samples=samples
        self.refine=refine; self.min_block=min_block; self.repair=repair; self.cache={}; self.raw={}
    def get(self,cam,i,fast=False):
        cache=self.raw if fast else self.cache; key=(cam,i)
        if key not in cache:
            r,c=cam; roads=self.regions[r][1]
            cache[key]=(baseline(roads,self.frames[i],c,False)[0],[],set()) if fast else evaluate(roads,self.frames[i],c,self.repair)
        return cache[key]
    def search_cameras(self,roads,pool,top): return screen(roads,pool,top)
    def plan(self,a,b,previous=None,hints=()):
        selector=getattr(self,'block_selector',None)
        if selector is not None:
            return selector(a,b,previous,hints)
        ids=list(range(a,b)); probes=sorted(set(np.rint(np.linspace(a,b-1,min(self.samples,b-a))).astype(int).tolist()))
        def quality(cam,indices,fast=False): return rank([self.get(cam,i,fast)[0] for i in indices],self.gate)
        def accepted(cam): return all(self.gate(self.get(cam,i)[0]) for i in ids)
        if previous and all(self.gate(self.get(previous,i)[0]) for i in probes) and accepted(previous):
            return [(a,b,previous,True,0)]
        if not any(self.frames[i] for i in probes):
            nonblank=[i for i in ids if self.frames[i]]
            if nonblank: probes=[nonblank[j] for j in sorted(set(np.rint(np.linspace(0,len(nonblank)-1,min(self.samples,len(nonblank)))).astype(int).tolist()))]
        pool=[c for i in probes for c in self.frames[i]]; candidates=list(hints)
        if previous: candidates.append(previous)
        if not pool:
            if not candidates:
                roads=self.regions[0][1]; candidates=[(0,(*map(float,(roads.lo+roads.hi)/2),float(min(roads.hi-roads.lo)*.7),0.))]
            return [(a,b,candidates[0],True,0)]
        for r,(_,roads) in enumerate(self.regions):
            candidates.extend((r,tuple(c)) for c in self.search_cameras(roads,pool,self.top))
        candidates=list(dict.fromkeys(candidates))
        if not candidates: raise RuntimeError('No camera candidates')
        # Screen every region, but run the expensive topology check on a bounded shortlist.
        points=[np.vstack([sample(p,.009) for p,_ in self.frames[i]]) for i in probes if self.frames[i]]
        def field_rank(cam):
            r,c=cam; roads=self.regions[r][1]; tol=max(c[2]*.012,12.)
            ds=[roads.distances(transform(p,c))/tol for p in points]
            return (.65*np.mean([np.mean(d<=1.) for d in ds])+.35*min(np.mean(d<=1.) for d in ds),
                    -float(np.mean([np.minimum(d,5).mean() for d in ds])))
        field_order=sorted(candidates,key=field_rank,reverse=True)
        per_region=list(dict.fromkeys(next(c for c in field_order if c[0]==r) for r in sorted({c[0] for c in field_order})))
        routing_pool=list(dict.fromkeys(field_order[:max(6,2*self.refine)]+per_region+list(hints)+([previous] if previous else [])))
        coarse=sorted(routing_pool,key=lambda c:quality(c,probes,True),reverse=True)
        shortlist=list(dict.fromkeys(coarse[:self.refine]+([previous] if previous else [])))
        ordered=sorted(shortlist,key=lambda c:quality(c,probes),reverse=True)
        # A failed probe is already proof that the camera cannot pass this block.
        for cam in ordered:
            if quality(cam,probes)[0]==1. and accepted(cam):
                return [(a,b,cam,True,len(candidates))]
        if b-a>=2*self.min_block:
            mid=(a+b)//2
            left=self.plan(a,mid,previous,ordered); right=self.plan(mid,b,left[-1][2],ordered)
            return left+right
        # Only at minimum block size evaluate the full diagnostic fallback.
        q,cam=max(((quality(cam,ids),cam) for cam in ordered),key=lambda x:x[0])
        return [(a,b,cam,False,len(candidates))]


def main(*,graph_name="Central Hanoi",default_output="output/v62",cartography_factory=None,configure=None,version="V6.2"):
    from v62_cartography import Cartography
    ap=argparse.ArgumentParser(description=__doc__); src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--graph',type=Path); src.add_argument('--region',action='append',metavar='NAME=GRAPHML')
    ap.add_argument('--video',type=Path,required=True); ap.add_argument('--start',type=float,default=25); ap.add_argument('--duration',type=float,default=2)
    ap.add_argument('--fps',type=float,default=24); ap.add_argument('--block-seconds',type=float,default=2); ap.add_argument('--min-block-seconds',type=float,default=.5)
    ap.add_argument('--top',type=int,default=5); ap.add_argument('--samples',type=int,default=7); ap.add_argument('--refine',type=int,default=3)
    ap.add_argument('--min-coverage',type=float,default=.85); ap.add_argument('--min-precision',type=float,default=.75); ap.add_argument('--min-fine',type=float,default=.40)
    ap.add_argument('--require-quality',action='store_true',help='Exit nonzero if any nonblank frame fails the gate'); ap.add_argument('--no-repair',action='store_true'); ap.add_argument('--boundaries',type=Path); ap.add_argument('--context-graph',type=Path)
    ap.add_argument('--output',type=Path,default=Path(default_output)); factories=configure(ap) if configure else None; args=ap.parse_args()
    roads_factory,planner_factory=factories(args) if factories else (Roads,Planner)
    if args.start<0 or min(args.duration,args.fps,args.block_seconds,args.min_block_seconds)<=0 or args.min_block_seconds>args.block_seconds or min(args.top,args.samples,args.refine)<1 or not all(0<=x<=1 for x in (args.min_coverage,args.min_precision,args.min_fine)): ap.error('Invalid preview settings')
    specs=[(graph_name,args.graph)] if args.graph else [(n,Path(p)) for n,p in (s.split('=',1) for s in args.region)]
    if len(set(n for n,_ in specs))!=len(specs): ap.error('Duplicate region name')
    args.output.mkdir(parents=True,exist_ok=True); t=perf_counter(); regions=[]
    for n,p in specs: print('[MAP]',n,flush=True); regions.append((n,roads_factory(p)))
    cart=(cartography_factory or Cartography)(specs,regions,args.boundaries,args.context_graph); cart.version=version; setup=perf_counter()-t
    cap=cv2.VideoCapture(str(args.video)); source_fps=cap.get(cv2.CAP_PROP_FPS)
    total=cap.get(cv2.CAP_PROP_FRAME_COUNT)/source_fps if source_fps>0 else 0
    if source_fps<=0 or args.start+args.duration>total+1e-5: cap.release(); raise ValueError('Unreadable video or interval exceeds source')
    count=int(round(args.duration*args.fps)); block=max(1,int(round(args.block_seconds*args.fps))); minimum=max(1,int(round(args.min_block_seconds*args.fps)))
    if count<1: cap.release(); raise ValueError('No frames')
    gate=lambda m:passes(m,args.min_coverage,args.min_precision,args.min_fine)
    rows=[]; plans=[]; used=[]; previous=None; prev_keys=None; planning=rendering=0.; writer=None; temp=args.output/'preview.partial.mp4'
    try:
        writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),args.fps,(1280,720))
        if not writer.isOpened(): raise RuntimeError('Cannot open MP4 writer')
        for a in range(0,count,block):
            t=perf_counter(); b=min(a+block,count); frames={}
            for i in range(a,b):
                cap.set(cv2.CAP_PROP_POS_FRAMES,round((args.start+i/args.fps)*source_fps)); ok,f=cap.read()
                if not ok: raise RuntimeError(f'Cannot decode frame {i}')
                frames[i]=contours(f)
            planner=planner_factory(regions,frames,gate,args.top,args.samples,args.refine,minimum,not args.no_repair)
            blocks=planner.plan(a,b,previous); planning+=perf_counter()-t; t=perf_counter()
            for lo,hi,selected,ok,n in blocks:
                r,c=selected; name,roads=regions[r]
                if name not in used: used.append(name)
                if previous!=selected: prev_keys=None
                previous=selected; bg,pix=cart.background(r,c)
                block_metrics=[planner.get(selected,i)[0] for i in range(lo,hi)]
                plans.append(dict(start_frame=lo,end_frame=hi,region=name,camera=c,quality_passed=ok,candidates=n,
                                  coverage_floor=min(m['coverage'] for m in block_metrics),precision_floor=min(m['precision'] for m in block_metrics),
                                  failed_frames=sum(not gate(m) for m in block_metrics)))
                print('[BLOCK]',lo,hi,name,'PASS' if ok else 'BELOW QUALITY GATE',flush=True)
                for i in range(lo,hi):
                    m,paths,keys=planner.get(selected,i); m=dict(m); sec=args.start+i/args.fps
                    retention=None if prev_keys is None or not (keys|prev_keys) else len(keys&prev_keys)/len(keys|prev_keys)
                    prev_keys=keys; m.update(frame=i,timestamp=sec,region=name,edge_jaccard=retention,quality_passed=gate(m)); rows.append(m)
                    img=cart.compose(bg,pix,paths,name,used,sec,total,m); writer.write(img)
                    if i in (0,count//2,count-1): cv2.imwrite(str(args.output/f'frame_{i:04}.png'),img)
            rendering+=perf_counter()-t
        writer.release(); writer=None; temp.replace(args.output/'preview.mp4')
    finally:
        if writer is not None: writer.release()
        cap.release(); temp.unlink(missing_ok=True)
    with (args.output/'frames.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (args.output/'plan.json').write_text(json.dumps(plans,indent=2),encoding='utf8')
    valid=[m for m in rows if m['contours']]; mean=lambda k:float(np.mean([m[k] for m in valid])) if valid else None
    summary=dict(frames=len(rows),nonblank=len(valid),coverage=mean('coverage'),precision=mean('precision'),fine_f1=mean('fine_f1'),complete_frames=sum(m['routed']==m['contours'] for m in valid),
                 missing_frames=sum(not m['length_m'] for m in valid),failed_frames=sum(not m['quality_passed'] for m in valid),quality_passed=all(m['quality_passed'] for m in valid),
                 camera_changes=sum(a['camera']!=b['camera'] or a['region']!=b['region'] for a,b in zip(plans,plans[1:])),setup_seconds=setup,planning_seconds=planning,render_seconds=rendering)
    for k in ('closed_routed','closed_required','baseline_length_m','length_m','baseline_repeated_m','repeated_m','repaired_contours','partial_contours'): summary[k]=sum(m[k] for m in rows)
    (args.output/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8'); print(summary,flush=True)
    if not summary['quality_passed']:
        print('[QUALITY] Diagnostic preview only: some frames failed the gate.',flush=True)
        if args.require_quality: raise SystemExit(2)


if __name__=='__main__': main()
