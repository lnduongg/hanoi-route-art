"""V7.5 selective edge-first trials guarded by independent same-run V7.3 output."""
from dataclasses import replace
from time import perf_counter

import v67_quality as primary
import v72_adaptive as control
import v74_control as baseline_v73
from v62_video import measure
from v64_temporal import trace_quality
from v70_features import WIDTH
from v71_features_routing import edge_keys, poly_length, raster, valid_chain, world
from v73_geometry import fidelity_guard, temporal_guard, all_keys, details_still_drawn
from v75_search import selective_edge_paths as edge_paths

def refine_frame(roads,features,mask,camera,baseline,traces,gate,args,prior):
    main=baseline["main"]; details=baseline["details"]; score=baseline["score"]
    original_main=main; original_score=score; original_keys=all_keys(main,details)
    original_details=details; chosen=list(traces)
    pixel=camera[2]/WIDTH; tol=max(camera[2]*.012,12.)
    diag=dict(v75_primary_attempted=0,v75_primary_kept=0,v75_closed_kept=0,
              v75_thin_attempted=0,v75_thin_kept=0,v75_rejected=0,
              v75_expansions=0,v75_guard_regressed=0,
              v75_primary_candidates=0,v75_thin_candidates=0)
    order=sorted(range(len(chosen)),key=lambda j:(
        chosen[j].full,not chosen[j].closed,
        trace_quality(chosen[j].stats,tol)[2],-len(chosen[j].target),j))
    for j in order[:args.edge_contours]:
        old=chosen[j]
        if old.full and trace_quality(old.stats,tol)[2]>=.92:
            continue
        diag["v75_primary_attempted"]+=1
        chains,used=edge_paths(roads,old.target,old.closed,pixel,args.edge_budget)
        diag["v75_expansions"]+=used
        diag["v75_primary_candidates"]+=len(chains)
        options=[]
        for chain in chains:
            if not valid_chain(roads,chain,old.closed):
                continue
            s=measure(roads,[chain],old.target,tol)
            new=replace(old,chains=[chain],stats=s,full=True,origin=old.target,age=0)
            if old.full and primary.merit(new,tol)<=primary.merit(old,tol)+1e-7:
                continue
            options.append(new)
        for new in sorted(options,key=lambda x:-primary.merit(x,tol)):
            trial=list(chosen); trial[j]=new
            candidate=primary.frame_metrics(roads,trial,main[0],tol)
            if (not primary.frame_guard(main,candidate,gate,None) or
                    not primary.frame_guard(original_main,candidate,gate,None) or
                    (candidate[2]&set(details[2]))-main[2] or
                    not details_still_drawn(candidate,details)):
                diag["v75_rejected"]+=1; continue
            keys=all_keys(candidate,details)
            if not temporal_guard(original_keys,keys,prior):
                diag["v75_rejected"]+=1; continue
            s=control.scores(mask,features,candidate[1],details,camera)
            if not fidelity_guard(score,s,args.guard_slack) or not fidelity_guard(original_score,s,args.guard_slack):
                diag["v75_rejected"]+=1; continue
            chosen=trial; main=candidate; score=s
            diag["v75_primary_kept"]+=1
            diag["v75_closed_kept"]+=int(old.closed and not old.full)
            break
    # Recover thin features not already accepted by the independent V7.3 control.
    resolved={id(f) for f,_,_ in details[5]}
    for f,reason in [(f,r) for f,r in details[4]
                     if f.kind=="thin" and id(f) not in resolved][:args.edge_thin]:
        diag["v75_thin_attempted"]+=1
        q=world(f.normalized(),camera)
        candidates,n=edge_paths(roads,q,f.closed,pixel,args.edge_thin_budget)
        diag["v75_thin_candidates"]+=len(candidates)
        diag["v75_expansions"]+=n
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
                diag["v75_rejected"]+=1; continue
            s=control.scores(mask,features,main[1],candidate,camera)
            if not fidelity_guard(score,s,args.guard_slack) or not fidelity_guard(original_score,s,args.guard_slack):
                diag["v75_rejected"]+=1; continue
            details=candidate; score=s; resolved.add(id(f))
            diag["v75_thin_kept"]+=1
            break
    # Whole-frame fail-safe; even a later change cannot bypass the original guard.
    if not (fidelity_guard(original_score,score,args.guard_slack)
            and primary.frame_guard(original_main,main,gate,None)
            and temporal_guard(original_keys,all_keys(main,details),prior)
            and details_still_drawn(main,details)):
        main=original_main; details=original_details; score=original_score; chosen=list(traces)
        for key in ("v75_primary_kept","v75_closed_kept","v75_thin_kept"):
            diag[key]=0
        diag["v75_rejected"]+=1
    diag["v75_guard_regressed"]=int(not fidelity_guard(original_score,score,args.guard_slack))
    diag.update(v73_all_f1_2=original_score["all_f1_2"],
                v73_all_f1_4=original_score["all_f1_4"],
                v73_silhouette_f1_2=original_score["silhouette_f1_2"],
                v73_silhouette_f1_4=original_score["silhouette_f1_4"],
                v73_blank=original_score["blank"],
                v73_primary_routed=original_main[0]["routed"],
                v73_primary_coverage=original_main[0]["coverage"],
                v73_primary_precision=original_main[0]["precision"],
                v73_primary_fine_f1=original_main[0]["fine_f1"],
                v73_primary_complete=int(original_main[0]["contours"]>0 and
                    original_main[0]["contours"]==original_main[0]["routed"]),
                v73_closed_routed=original_main[0]["closed_routed"],
                v73_thin_matches=original_score["thin_matches"],
                v73_particle_matches=original_score["particle_matches"])
    return dict(main=main,details=details,score=score,traces=chosen,baseline=baseline["baseline"],
                control_image=raster(list(original_main[1])+original_details[0],camera),
                diagnostics=dict(baseline["diagnostics"],**diag))



def evaluate_block(planner,selected,lo,hi,features,source,args,prior,state):
    # Each engine has an independent temporal state; experimental paths
    # never affect the V7.3 route, camera or V7.2 detail control.
    base,records=baseline_v73.evaluate_block(
        planner,selected,lo,hi,features,source,args,prior,state.setdefault("v73",{}))
    r,c=selected
    roads=planner.regions[r][1]
    own=state.setdefault("v75",{})
    out={}
    for i in range(lo,hi):
        before=own.get("keys") if own.get("camera")==selected and own.get("index")==i-1 else None
        t=perf_counter()
        result=refine_frame(roads,features[i],source[i][1],c,base[i],
                            base[i]["traces"],planner.gate,args,before)
        result["diagnostics"]["v75_seconds"]=perf_counter()-t
        out[i]=result
        own.update(camera=selected,index=i,keys=all_keys(result["main"],result["details"]))
    return out,records
