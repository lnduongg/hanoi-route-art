"""V7.4 private control copy of V7.3; route behavior unchanged.

Only original directed graph edges are returned. This is a bounded heuristic,
not a global optimum; the V7.2 result is the independent same-run control.
"""
import heapq
import math
from dataclasses import replace
from time import perf_counter

import numpy as np

import v67_quality as primary
import v72_adaptive as control
from v62_video import measure
from v64_temporal import trace_quality
from v70_features import WIDTH
from v71_features_routing import (
    densify, edge_keys, nearest, poly_length, quality, raster, valid_chain, world,
)


def segment_options(roads, start, goals, a, b, pixel, budget, radius=3.0):
    """One bounded directed search to several endpoints, retaining shape cost."""
    goals=set(goals)
    if not goals or budget<=0:
        return {},0
    a=np.asarray(a,float); b=np.asarray(b,float)
    axis=b-a; length=float(np.linalg.norm(axis))
    unit=axis/max(length,1e-9)
    tol=radius*pixel
    limit=3.0*length+8*tol
    heap=[(0.,start)]
    best={start:0.}; parent={}; found={}; used=0
    local={}
    def deviation(u):
        if u not in local:
            d=roads.xy[u]-a
            projection=float(d@unit)
            offset=d-min(length,max(0.,projection))*unit
            local[u]=(float(np.linalg.norm(offset)),projection)
        return local[u]
    while heap and used<budget and len(found)<len(goals):
        cost,u=heapq.heappop(heap)
        if cost!=best[u]:
            continue
        used+=1
        if u in goals:
            chain=[u]
            while chain[-1]!=start:
                chain.append(parent[chain[-1]])
            found[u]=(cost,tuple(reversed(chain)))
        dev_u,proj_u=deviation(u)
        for v,w in roads.adj[u]:
            v,w=int(v),float(w)
            if v==u or w<=0:
                continue
            dev_v,proj_v=deviation(v)
            if max(dev_u,dev_v)>2*tol:
                continue
            delta=roads.xy[v]-roads.xy[u]
            geo=float(np.linalg.norm(delta))
            if geo<=1e-9:
                continue
            alignment=(proj_v-proj_u)/geo if length>1e-9 else 1.
            dev=(dev_u+dev_v)/(2*tol)
            value=cost+w*(1.+.65*dev*dev+.35*(1.-alignment)+.75*max(0.,-alignment))
            if value<=limit and value<best.get(v,math.inf):
                best[v]=value; parent[v]=u
                heapq.heappush(heap,(value,v))
    return found,used


def layered_paths(roads,target,closed,pixel,budget,cap=64,radius=3.0):
    """Layered DP with multiple junctions, fixed loop seam, and bounded work.

    Keep up to two states per (start,end). Repeated undirected edges are
    forbidden in new candidates. Actual road geometry is never smoothed.
    """
    if pixel<=0 or budget<=0 or len(target)<2:
        return [],0
    target=np.asarray(target,float)
    if closed and not np.array_equal(target[0],target[-1]):
        target=np.vstack([target,target[0]])
    anchors=densify(target,4*pixel,cap)
    if len(anchors)<(4 if closed else 2):
        return [],0
    used=0; candidates=set()
    for reverse in (False,True):
        q=anchors[::-1] if reverse else anchors
        stop=budget if reverse else max(1,budget//2)
        layers=[nearest(roads,a,radius*pixel,4) for a in q]
        if closed:
            layers[-1]=layers[0]
        if any(not layer for layer in layers):
            continue
        # State = cost, chain, undirected edge set. Start is part of the
        # state for closed contours, so the last layer must use that start.
        states={(u if closed else -1,u):[(float(np.linalg.norm(roads.xy[u]-q[0])),
                                         (u,),frozenset())] for u in layers[0]}
        for j,(a,b) in enumerate(zip(q[:-1],q[1:])):
            if used>=stop:
                states={}; break
            sources=sorted({u for _,u in states})
            transitions={}
            for idx,u in enumerate(sources):
                remaining=stop-used
                if remaining<=0:
                    break
                # Reserve budget for all remaining layers and active starts.
                quota=max(1,remaining//max(1,(len(q)-1-j)*(len(sources)-idx)))
                found,n=segment_options(roads,u,layers[j+1],a,b,pixel,
                                        min(remaining,quota),radius)
                transitions[u]=found; used+=n
            nxt={}
            for (first,u),entries in states.items():
                for v,(cost,part) in transitions.get(u,{}).items():
                    if closed and j==len(q)-2 and v!=first:
                        continue
                    pe=frozenset(edge_keys(part))
                    if len(pe)!=len(part)-1:
                        continue
                    for old,chain,edges in entries:
                        if pe&edges:
                            continue
                        key=(first,v)
                        val=old+cost+1.5*float(np.linalg.norm(roads.xy[v]-b))
                        nxt.setdefault(key,[]).append((val,chain+part[1:],edges|pe))
            states={}
            for key,entries in nxt.items():
                unique={}
                for entry in entries:
                    if entry[1] not in unique or entry[0]<unique[entry[1]][0]:
                        unique[entry[1]]=entry
                states[key]=sorted(unique.values(),key=lambda x:(x[0],x[1]))[:2]
            if not states:
                break
        for entries in states.values():
            for _,chain,_ in entries:
                if valid_chain(roads,chain,closed):
                    candidates.add(chain)
    ranked=[]
    for chain in candidates:
        path=roads.xy[list(chain)]
        cov,prec,score=quality(target,path,pixel,3.)
        if cov>=.70 and prec>=.75 and poly_length(path)<=1.7*poly_length(target)+6*pixel:
            ranked.append((score,chain))
    return [list(ch) for _,ch in sorted(ranked,reverse=True)[:4]],used


def closing_options(roads,trace,pixel,budget):
    """Try a short real-road bridge at the seam of a single incomplete walk."""
    if trace.full or not trace.closed or len(trace.chains)!=1:
        return [],0
    chain=list(trace.chains[0])
    if len(chain)<3 or chain[0]==chain[-1]:
        return [],0
    a,b=roads.xy[chain[-1]],roads.xy[chain[0]]
    if np.linalg.norm(b-a)>8*pixel:
        return [],0
    found,n=segment_options(roads,chain[-1],[chain[0]],a,b,pixel,budget,2.)
    if chain[0] not in found:
        return [],n
    part=found[chain[0]][1]
    if edge_keys(chain)&edge_keys(part):
        return [],n
    joined=chain+list(part[1:])
    return ([joined] if valid_chain(roads,joined,True) else []),n


def fidelity_guard(old,new,slack):
    if not control.guard(old,new,slack):
        return False
    # Fine and ordinary boundary F1 must never regress on any accepted frame.
    for k in ("all_f1_2","all_f1_4","silhouette_f1_2","silhouette_f1_4"):
        if old[k] is not None and (new[k] is None or new[k]+1e-9<old[k]):
            return False
    return True


def temporal_guard(old_keys,new_keys,prior):
    if prior is None:
        return True
    def overlap(keys):
        return len(keys&prior)/max(len(keys|prior),1)
    return overlap(new_keys)+.03+1e-9>=overlap(old_keys)


def all_keys(main,details):
    return set(main[2])|set(details[2])


def details_still_drawn(main,details):
    # In V7.2 a fully shared detail is counted without drawing it again.
    # Do not remove its backing road in a silhouette replacement.
    keys=all_keys(main,details)
    return all(edge_keys(chain)<=keys for _,chain,_ in details[5])


def refine_frame(roads,features,mask,camera,baseline,traces,gate,args,prior):
    main=baseline["main"]; details=baseline["details"]; score=baseline["score"]
    original_main=main; original_score=score; original_keys=all_keys(main,details)
    original_details=details; chosen=list(traces)
    pixel=camera[2]/WIDTH; tol=max(camera[2]*.012,12.)
    diag=dict(v73_primary_attempted=0,v73_primary_kept=0,v73_closed_kept=0,
              v73_thin_attempted=0,v73_thin_kept=0,v73_rejected=0,
              v73_expansions=0,v73_guard_regressed=0)
    order=sorted(range(len(chosen)),key=lambda j:(
        chosen[j].full,not chosen[j].closed,
        trace_quality(chosen[j].stats,tol)[2],-len(chosen[j].target),j))
    for j in order[:args.geometry_contours]:
        old=chosen[j]
        if old.full and trace_quality(old.stats,tol)[2]>=.92:
            continue
        diag["v73_primary_attempted"]+=1
        chains,n=closing_options(roads,old,pixel,args.geometry_budget//5)
        extra,used=layered_paths(roads,old.target,old.closed,pixel,
                                args.geometry_budget-n,cap=96)
        diag["v73_expansions"]+=n+used
        chains+=extra
        options=[]
        for chain in chains:
            if not valid_chain(roads,chain,old.closed):
                continue
            s=measure(roads,[chain],old.target,tol)
            new=replace(old,chains=[chain],stats=s,full=True,origin=old.target,age=0)
            q0=trace_quality(old.stats,tol); q1=trace_quality(s,tol)
            if (any(b+1e-9<a for a,b in zip(q0,q1)) or
                    (old.full and primary.merit(new,tol)<=primary.merit(old,tol)+1e-7)):
                continue
            options.append(new)
        for new in sorted(options,key=lambda x:-primary.merit(x,tol)):
            trial=list(chosen); trial[j]=new
            candidate=primary.frame_metrics(roads,trial,main[0],tol)
            if (not primary.frame_guard(main,candidate,gate,None) or
                    not primary.frame_guard(original_main,candidate,gate,None) or
                    (candidate[2]&set(details[2]))-main[2] or
                    not details_still_drawn(candidate,details)):
                diag["v73_rejected"]+=1; continue
            keys=all_keys(candidate,details)
            if not temporal_guard(original_keys,keys,prior):
                diag["v73_rejected"]+=1; continue
            s=control.scores(mask,features,candidate[1],details,camera)
            if not fidelity_guard(score,s,args.guard_slack) or not fidelity_guard(original_score,s,args.guard_slack):
                diag["v73_rejected"]+=1; continue
            chosen=trial; main=candidate; score=s
            diag["v73_primary_kept"]+=1
            diag["v73_closed_kept"]+=int(old.closed and not old.full)
            break
    # Recover thin features not already accepted by the independent V7.2 control.
    resolved={id(f) for f,_,_ in details[5]}
    for f,reason in [(f,r) for f,r in details[4]
                     if f.kind=="thin" and id(f) not in resolved][:args.geometry_thin]:
        diag["v73_thin_attempted"]+=1
        q=world(f.normalized(),camera)
        candidates,n=layered_paths(roads,q,f.closed,pixel,args.thin_budget,cap=40)
        diag["v73_expansions"]+=n
        occupied=all_keys(main,details)
        eligible=[]
        for chain in candidates:
            hit=control.eligible(roads,chain,f,q,pixel,occupied)
            if hit is not None:
                eligible.append((hit[0],tuple(chain),hit[1]))
        for _,chain,edges in sorted(eligible,key=lambda x:(-x[0],x[1])):
            paths,by_kind,keys,stats,pending,records=details
            paths=list(paths); by_kind={k:list(v) for k,v in by_kind.items()}
            keys=set(keys); stats=dict(stats); records=list(records)
            path=roads.xy[list(chain)]
            stats["thin_"+reason]-=1
            if edges<=occupied:
                stats["thin_shared"]+=1
            else:
                stats["thin_matched"]+=1
                paths.append(path); keys.update(edges)
                stats["detail_length_m"]+=poly_length(path)
            by_kind["thin"].append(path); records.append((f,chain,0))
            candidate=(paths,by_kind,keys,stats,pending,records)
            if not temporal_guard(original_keys,all_keys(main,candidate),prior):
                diag["v73_rejected"]+=1; continue
            s=control.scores(mask,features,main[1],candidate,camera)
            if not fidelity_guard(score,s,args.guard_slack) or not fidelity_guard(original_score,s,args.guard_slack):
                diag["v73_rejected"]+=1; continue
            details=candidate; score=s; resolved.add(id(f))
            diag["v73_thin_kept"]+=1
            break
    # Whole-frame fail-safe; even a later change cannot bypass the original guard.
    if not (fidelity_guard(original_score,score,args.guard_slack)
            and primary.frame_guard(original_main,main,gate,None)
            and temporal_guard(original_keys,all_keys(main,details),prior)
            and details_still_drawn(main,details)):
        main=original_main; details=original_details; score=original_score; chosen=list(traces)
        for key in ("v73_primary_kept","v73_closed_kept","v73_thin_kept"):
            diag[key]=0
        diag["v73_rejected"]+=1
    diag["v73_guard_regressed"]=int(not fidelity_guard(original_score,score,args.guard_slack))
    diag.update(v72_all_f1_2=original_score["all_f1_2"],
                v72_all_f1_4=original_score["all_f1_4"],
                v72_silhouette_f1_2=original_score["silhouette_f1_2"],
                v72_silhouette_f1_4=original_score["silhouette_f1_4"],
                v72_blank=original_score["blank"],
                v72_primary_routed=original_main[0]["routed"],
                v72_primary_coverage=original_main[0]["coverage"],
                v72_primary_precision=original_main[0]["precision"],
                v72_primary_fine_f1=original_main[0]["fine_f1"],
                v72_primary_complete=int(original_main[0]["contours"]>0 and
                    original_main[0]["contours"]==original_main[0]["routed"]),
                v72_closed_routed=original_main[0]["closed_routed"],
                v72_thin_matches=original_score["thin_matches"],
                v72_particle_matches=original_score["particle_matches"])
    return dict(main=main,details=details,score=score,traces=chosen,baseline=baseline["baseline"],
                control_image=raster(list(original_main[1])+original_details[0],camera),
                diagnostics=dict(baseline["diagnostics"],**diag))


def evaluate_block(planner,selected,lo,hi,features,source,args,prior,state):
    # The independent V7.2 temporal state remains untouched by V7.3 trials.
    baseline,records=control.evaluate_block(planner,selected,lo,hi,features,source,args,prior)
    r,c=selected; roads=planner.regions[r][1]
    out={}
    for i in range(lo,hi):
        before=state.get("keys") if state.get("camera")==selected and state.get("index")==i-1 else None
        traces=planner.v73_traces.pop((selected,i))
        t=perf_counter()
        result=refine_frame(roads,features[i],source[i][1],c,baseline[i],traces,planner.gate,args,before)
        result["diagnostics"]["v73_seconds"]=perf_counter()-t
        out[i]=result
        state.update(camera=selected,index=i,keys=all_keys(result["main"],result["details"]))
    return out,records
