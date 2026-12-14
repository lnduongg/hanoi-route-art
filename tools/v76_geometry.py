"""V7.6: pixel-driven, fixed-endpoint repair over real directed road edges.

The V7.5 refinement is a same-camera control; full V7.5 camera selection
is compared separately by v76_compare.py. No cross-camera edge reuse.
"""
from dataclasses import replace
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
import v67_quality as primary
import v72_adaptive as control
import v75_geometry as v75
from v62_video import measure
from v65_motion import source_matches
from v70_features import WIDTH
from v71_features_routing import densify,edge_keys,raster,valid_chain
from v73_geometry import segment_options,closing_options,fidelity_guard,temporal_guard,all_keys,details_still_drawn


def local_repair(roads, trace, pixel, budget):
    """Try one high-error, near-straight window with fixed existing endpoints."""
    if not trace.full or len(trace.chains)!=1 or budget<=0:
        return [],0
    chain=list(trace.chains[0])
    if len(chain)<5:
        return [],0
    path=roads.xy[chain]
    q=densify(trace.target,max(.5*pixel,1e-6),cap=2048)
    if len(q)<2:
        return [],0
    d,indices=cKDTree(q).query(path)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    source_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    for k in np.argsort(-d,kind="stable"):
        if d[k]<pixel or k in (0,len(chain)-1):
            continue
        i=max(0,int(np.searchsorted(arc,arc[k]-4*pixel))-1)
        j=min(len(chain)-1,int(np.searchsorted(arc,arc[k]+4*pixel)))
        if j-i<3 or chain[i]==chain[j] or max(d[i],d[j])>1.75*pixel:
            continue
        if trace.closed and i==0 and j==len(chain)-1:
            continue
        u,v=int(indices[i]),int(indices[j])
        a,b=q[u],q[v]
        chord=float(np.linalg.norm(b-a))
        if chord<pixel or abs(source_arc[v]-source_arc[u])>1.35*chord:
            continue
        found,used=segment_options(roads,chain[i],[chain[j]],a,b,pixel,budget,radius=1.75)
        if chain[j] not in found:
            return [],used
        part=list(found[chain[j]][1])
        joined=chain[:i]+part+chain[j+1:]
        if joined==chain or not valid_chain(roads,joined,trace.closed):
            return [],used
        if len(edge_keys(joined))!=len(joined)-1:
            return [],used
        return [joined],used
    return [],0


def refine(roads,fs,mask,camera,base,gate,args,prior,old_traces):
    main=base["main"]; details=base["details"]; score=base["score"]
    original_main=main; original_score=score
    original_keys=all_keys(main,details)
    chosen=list(base["traces"])
    pixel=camera[2]/WIDTH; tol=max(camera[2]*.012,12.)
    diag=dict(v76_local_attempts=0,v76_local_kept=0,v76_closed_kept=0,
              v76_local_expansions=0,v76_reuse_attempts=0,v76_reuse_kept=0,
              v76_rejected=0,v76_guard_regressed=0)
    def attempt(j,chain,reuse=False):
        nonlocal main,score,chosen
        old=chosen[j]
        if not valid_chain(roads,chain,old.closed):
            return False
        alt=replace(old,chains=[list(chain)],stats=measure(roads,[list(chain)],old.target,tol),
                    full=True,origin=old.target,age=0)
        trial=list(chosen); trial[j]=alt
        candidate=primary.frame_metrics(roads,trial,main[0],tol)
        keys=all_keys(candidate,details)
        if (not primary.frame_guard(main,candidate,gate,None)
                or not primary.frame_guard(original_main,candidate,gate,None)
                or (candidate[2]&set(details[2]))-main[2]
                or not details_still_drawn(candidate,details)
                or not temporal_guard(original_keys,keys,prior)):
            diag["v76_rejected"]+=1; return False
        new=control.scores(mask,fs,candidate[1],details,camera)
        if not fidelity_guard(score,new,args.guard_slack) or not fidelity_guard(original_score,new,args.guard_slack):
            diag["v76_rejected"]+=1; return False
        gain=any(new[k] is not None and score[k] is not None and new[k]>score[k]+1e-9
                 for k in ("all_f1_2","all_f1_4","silhouette_f1_2","silhouette_f1_4"))
        complete=not old.full
        stable=reuse and prior is not None and len(keys&prior)/max(len(keys|prior),1)>len(all_keys(main,details)&prior)/max(len(all_keys(main,details)|prior),1)+1e-9
        if not (gain or complete or stable):
            diag["v76_rejected"]+=1; return False
        main,score,chosen=candidate,new,trial
        diag["v76_closed_kept"]+=int(complete and old.closed)
        return True
    if old_traces and not args.no_v76_reuse:
        for i,j in source_matches(chosen,old_traces,tol)[:args.local_repairs]:
            old=old_traces[j]
            if chosen[i].chains==old.chains:
                continue
            diag["v76_reuse_attempts"]+=1
            diag["v76_reuse_kept"]+=int(attempt(i,old.chains[0],True))
    order=sorted(range(len(chosen)),key=lambda j:(chosen[j].full,primary.merit(chosen[j],tol),j))
    for j in order[:args.local_repairs]:
        remaining=args.local_repair_budget-diag["v76_local_expansions"]
        if remaining<=0:
            break
        t=chosen[j]
        if not t.full and not t.closed:
            continue
        diag["v76_local_attempts"]+=1
        quota=min(remaining,max(1,args.local_repair_budget//max(1,args.local_repairs)))
        chains,n=(closing_options(roads,t,pixel,quota) if not t.full else local_repair(roads,t,pixel,quota))
        diag["v76_local_expansions"]+=n
        for chain in chains:
            if attempt(j,chain):
                diag["v76_local_kept"]+=1
                break
    if not (primary.frame_guard(original_main,main,gate,None)
            and fidelity_guard(original_score,score,args.guard_slack)
            and details_still_drawn(main,details)
            and temporal_guard(original_keys,all_keys(main,details),prior)):
        main=original_main; score=original_score; chosen=list(base["traces"])
        for k in ("v76_local_kept","v76_reuse_kept","v76_closed_kept"):
            diag[k]=0
        diag["v76_rejected"]+=1
    diag["v76_guard_regressed"]=int(not fidelity_guard(original_score,score,args.guard_slack))
    for k in ("all_f1_2","all_f1_4","silhouette_f1_2","silhouette_f1_4","blank"):
        diag["v76_control_"+k]=original_score[k]
    return dict(main=main,details=details,score=score,traces=chosen,baseline=base["baseline"],
                control_image=raster(list(original_main[1])+details[0],camera),
                diagnostics=dict(base["diagnostics"],**diag))


def evaluate_block(planner,selected,lo,hi,features,source,args,prior,state):
    base,records=v75.evaluate_block(planner,selected,lo,hi,features,source,args,prior,state.setdefault("v75_control",{}))
    roads=planner.regions[selected[0]][1]; c=selected[1]
    own=state.setdefault("v76",{}); out={}
    for i in range(lo,hi):
        same=own.get("camera")==selected and own.get("index")==i-1
        t=perf_counter()
        result=refine(roads,features[i],source[i][1],c,base[i],planner.gate,args,
                      own.get("keys") if same else None,own.get("traces") if same else None)
        result["diagnostics"]["v76_seconds"]=perf_counter()-t
        own.update(camera=selected,index=i,keys=all_keys(result["main"],result["details"]),traces=result["traces"])
        out[i]=result
    return out,records
