"""V6.1 experiment: guarded loop removal and block-stable video cameras."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree
from v6_shape_lab import Roads, contours, sample, screen, route, transform


def stats(roads, chain, target, tol):
    p=roads.xy[chain]; r=sample(p,max(tol*.22,3.))
    d=cKDTree(r).query(target)[0]; e=cKDTree(target).query(r)[0]
    lengths=np.linalg.norm(np.diff(p,axis=0),axis=1); seen=set(); repeat=0.
    for u,v,l in zip(chain,chain[1:],lengths):
        k=(min(u,v),max(u,v))
        if k in seen: repeat+=l
        seen.add(k)
    return d,e,float(lengths.sum()),float(repeat)


def cleanup(roads,chain,target,tol,closed):
    """Remove real subwalks returning to the same node, never invent an edge."""
    initial=current=stats(roads,chain,target,tol)
    for _ in range(12):
        last={}; loops=[]
        for j,u in enumerate(chain):
            if u in last and j-last[u]>1 and not (last[u]==0 and j==len(chain)-1): loops.append((last[u],j))
            last[u]=j
        if not loops: break
        prefix=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(roads.xy[chain],axis=0),axis=1))]
        accepted=False
        for i,j in sorted(loops,key=lambda ij:prefix[ij[1]]-prefix[ij[0]],reverse=True)[:24]:
            candidate=chain[:i+1]+chain[j+1:]
            if len(set(candidate))<(3 if closed else 2): continue
            if closed and candidate[0]!=candidate[-1]: continue
            s=stats(roads,candidate,target,tol)
            if any(np.any((initial[0]<=t)&(s[0]>t)) for t in (tol,tol*.5)): continue
            if any(np.mean(s[1]<=t)+1e-9<np.mean(current[1]<=t) for t in (tol,tol*.5)): continue
            chain,current,accepted=candidate,s,True; break
        if not accepted: break
    return chain,initial,current


def repair_missing(roads,q,closed,tol,target):
    """Try alternate direction and bounded wider search, score at original tolerance."""
    best=None; best_score=-1.
    for shape,t in ((q[::-1],tol),(q,tol*1.25),(q[::-1],tol*1.25),(q,tol*1.5),(q[::-1],tol*1.5)):
        chain=route(roads,shape,closed,t)
        if not chain: continue
        d,e,_,_=stats(roads,chain,target,tol)
        cov=float(np.mean(d<=tol)); prec=float(np.mean(e<=tol))
        if cov<.80 or prec<.65: continue
        score=2*cov*prec/max(cov+prec,1e-9)
        if score>best_score: best,best_score=chain,score
        if cov>=.95 and prec>=.85: break
    return best


def evaluate(roads,cs,camera,clean=True,repair=True):
    tol=max(camera[2]*.012,12.); hits=total=good=drawn=fine_hit=fine_good=0
    length=repeat=base_length=base_repeat=0.; routed=closed_ok=repaired=0; paths=[]; keys=set()
    for p,closed in cs:
        q=transform(p,camera); target=sample(q,max(tol*.22,3.)); total+=len(target)
        chain=route(roads,q,closed,tol)
        if not chain and clean and repair:
            chain=repair_missing(roads,q,closed,tol,target)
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


def choose(regions,samples,previous,top,margin):
    pool=[c for cs in samples for c in cs]
    if not pool:
        r=regions[0][1]; return previous or (0,(*((r.lo+r.hi)/2),float(min(r.hi-r.lo)*.7),0.)),[]
    options=[]
    for i,(name,roads) in enumerate(regions):
        cameras=screen(roads,pool,top)
        if previous and previous[0]==i and previous[1] not in cameras: cameras.append(previous[1])
        for c in cameras:
            ms=[evaluate(roads,cs,c,False)[0] for cs in samples if cs]
            q=.7*np.mean([m['score'] for m in ms])+.3*min(m['score'] for m in ms)
            options.append(dict(region=i,camera=c,quality=float(q),floor=min(m['coverage'] for m in ms),complete=all(m['routed']==m['contours'] for m in ms)))
    if not options: raise RuntimeError('No feasible cameras')
    best=max(options,key=lambda o:(o['complete'],o['quality']))
    old=next((o for o in options if (o['region'],o['camera'])==previous),None)
    if old and old['complete']>=best['complete'] and old['floor']>=.8 and old['quality']>=best['quality']-margin: best=old
    return (best['region'],best['camera']),options


def background(roads,c):
    x,y,scale,angle=c; a=np.deg2rad(angle); rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    def pix(p): return np.rint((p-[x,y])@rot/scale*[840,-840]+[480,360]).astype('int32')
    seg=pix(roads.xy)[roads.edges]
    visible=(seg[:,:,0].max(1)>=0)&(seg[:,:,0].min(1)<960)&(seg[:,:,1].max(1)>=0)&(seg[:,:,1].min(1)<720)
    bg=np.full((720,960,3),(25,21,17),np.uint8)
    cv2.polylines(bg,seg[visible].reshape(-1,2,2),False,(62,52,43),1,cv2.LINE_AA)
    return bg,pix


def compose(bg,pix,paths,name,used,sec,total,m,legacy=False):
    art=bg.copy()
    for p in paths: cv2.polylines(art,[pix(p)],False,(255,179,91),2,cv2.LINE_AA)
    img=np.full((720,1280,3),(30,26,22),np.uint8); img[:,:960]=art
    def label(s,x,y,size=.48,col=(181,184,186),th=1): cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,col,th,cv2.LINE_AA)
    label('HANOI ROUTE ART',980,42,.68,(240,242,243),2); label('Shape study / V6.1',980,68)
    cv2.line(img,(980,86),(1258,86),(69,65,59),1); label('CURRENT AREA',980,118,.42); label(name,980,153,.69,(255,179,91),2)
    label(f"{m['length_m']/1000:.2f} km",980,211,.85,(240,242,243),2); label('Traced road length',980,235,.44); label('AREAS USED',980,296,.42)
    for j,n in enumerate(used[-12:]): label(n,980,324+24*j,.5,(255,179,91) if n==name else (181,184,186))
    if legacy:
        label('Historical districts / 2020',980,638,.38)
        label('geoBoundaries / OCHA ROAP',980,655,.37)
        label('Government of Viet Nam / CC BY 3.0 IGO',980,669,.29)
    label('OpenStreetMap contributors',980,684,.40); label(f'{int(sec)//60:02}:{sec%60:05.2f}',20,694,.47,(225,225,225))
    cv2.rectangle(img,(20,705),(940,707),(62,52,43),-1); cv2.rectangle(img,(20,705),(20+int(920*min(sec/total,1)),707),(255,179,91),-1)
    return img


def main():
    ap=argparse.ArgumentParser(description=__doc__); src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--graph',type=Path); src.add_argument('--region',action='append',metavar='NAME=GRAPHML')
    ap.add_argument('--video',type=Path,required=True); ap.add_argument('--start',type=float,default=25); ap.add_argument('--duration',type=float,default=2)
    ap.add_argument('--fps',type=float,default=24); ap.add_argument('--block-seconds',type=float,default=3); ap.add_argument('--top',type=int,default=3)
    ap.add_argument('--samples',type=int,default=5,help='Frame samples per camera block')
    ap.add_argument('--no-repair',action='store_true',help='Disable missing-contour fallback')
    ap.add_argument('--legacy-districts',action='store_true',help='Display historical boundary attribution')
    ap.add_argument('--switch-margin',type=float,default=.045); ap.add_argument('--output',type=Path,default=Path('output/v61')); args=ap.parse_args()
    if args.start<0 or min(args.duration,args.fps,args.block_seconds)<=0 or args.top<1 or args.samples<1: ap.error('Invalid preview settings')
    specs=[('Central Hanoi',args.graph)] if args.graph else [(n,Path(p)) for n,p in (s.split('=',1) for s in args.region)]
    if len(set(n for n,_ in specs))!=len(specs): ap.error('Duplicate region name')
    args.output.mkdir(parents=True,exist_ok=True); t=perf_counter(); regions=[]
    for n,p in specs: print('[MAP]',n,flush=True); regions.append((n,Roads(p)))
    setup=perf_counter()-t; cap=cv2.VideoCapture(str(args.video)); fps=cap.get(cv2.CAP_PROP_FPS)
    total=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0
    if fps<=0 or args.start+args.duration>total+1e-5: raise ValueError('Unreadable video or interval exceeds source')
    count=int(round(args.duration*args.fps)); block=max(1,int(round(args.block_seconds*args.fps)))
    if count<1: raise ValueError('No frames')
    def read(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES,round((args.start+i/args.fps)*fps)); ok,f=cap.read()
        if not ok: raise RuntimeError(f'Cannot decode frame {i}')
        return contours(f)
    rows=[]; plans=[]; used=[]; previous=None; previous_keys=None; planning=rendering=0.; writer=None
    temp=args.output/'preview.partial.mp4'
    try:
        writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),args.fps,(1280,720))
        if not writer.isOpened(): raise RuntimeError('Cannot open MP4 writer')
        for a in range(0,count,block):
            b=min(a+block,count); t=perf_counter(); ids=sorted(set(np.rint(np.linspace(a,b-1,min(args.samples,b-a))).astype(int).tolist()))
            selected,options=choose(regions,[read(i) for i in ids],previous,args.top,args.switch_margin)
            planning+=perf_counter()-t; idx,c=selected; name,roads=regions[idx]
            plans.append(dict(start_frame=a,end_frame=b,region=name,camera=c,candidates=options))
            if selected!=previous: previous_keys=None
            previous=selected
            if name not in used: used.append(name)
            print('[BLOCK]',a,b,name,c,flush=True); bg,pix=background(roads,c); t=perf_counter()
            for i in range(a,b):
                m,paths,keys=evaluate(roads,read(i),c,repair=not args.no_repair); sec=args.start+i/args.fps
                retention=None if not previous_keys or not keys else len(keys&previous_keys)/len(keys|previous_keys)
                previous_keys=keys; m.update(frame=i,timestamp=sec,region=name,edge_jaccard=retention); rows.append(m)
                img=compose(bg,pix,paths,name,used,sec,total,m,args.legacy_districts); writer.write(img)
                if i in (0,count//2,count-1): cv2.imwrite(str(args.output/f'frame_{i:04}.png'),img)
                if i%max(1,int(args.fps))==0: print('[FRAME]',i,count,round(m['coverage'],3),flush=True)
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
                 camera_changes=sum(a['camera']!=b['camera'] or a['region']!=b['region'] for a,b in zip(plans,plans[1:])),setup_seconds=setup,planning_seconds=planning,render_seconds=rendering)
    for k in ('closed_routed','closed_required','baseline_length_m','length_m','baseline_repeated_m','repeated_m','repaired_contours'): summary[k]=sum(m[k] for m in rows)
    (args.output/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8'); print(summary,flush=True)


if __name__=='__main__': main()
