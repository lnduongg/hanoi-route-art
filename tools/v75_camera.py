"""V7.5 real-road camera trials; V7.4 remains an independent control."""
from argparse import Namespace
from statistics import mean
from time import perf_counter

from v74_edge_match import camera_probe
from v74_geometry import evaluate_block
from v73_geometry import fidelity_guard, all_keys
from v72_adaptive import camera_candidates


def sample_ids(lo,hi,count):
    if hi<=lo or count<1:
        raise ValueError("Invalid sample interval")
    n=min(count,hi-lo)
    if n==1:
        return [(lo+hi-1)//2]
    return sorted({lo+round(j*(hi-lo-1)/(n-1)) for j in range(n)})


def camera_runs(blocks):
    """Merge adjacent baseline blocks using the same camera."""
    runs=[]
    for lo,hi,cam,ok,count in blocks:
        if runs and runs[-1][1]==lo and runs[-1][2]==cam:
            a,_,c,good,n=runs[-1]
            runs[-1]=(a,hi,c,good and ok,n+count)
        else:
            runs.append((lo,hi,cam,ok,count))
    return runs


def objective(rows):
    def avg(k):
        vals=[r["score"][k] for r in rows.values() if r["score"][k] is not None]
        return mean(vals) if vals else 0.
    matches=sum(r["score"]["thin_matches"]+r["score"]["particle_matches"] for r in rows.values())
    return (avg("all_f1_4"),avg("all_f1_2"),matches)


def improves(old,new,gain):
    a,b=objective(old),objective(new)
    return (b[0]>=a[0]+gain-1e-9 and b[0]>a[0]+1e-9
            or b[0]+1e-9>=a[0] and b[1]>=a[1]+gain-1e-9 and b[1]>a[1]+1e-9
            or b[0]+1e-9>=a[0] and b[1]+1e-9>=a[1] and b[2]>a[2])


def jaccard(a,b):
    return len(a&b)/len(a|b) if a|b else None


def guard(old,new,gate,slack,temporal_slack=.03):
    """Source-space fidelity, topology and within-run temporal guard."""
    if set(old)!=set(new):
        return False,"frame_set"
    prev_old=prev_new=None
    for i in sorted(old):
        a,b=old[i],new[i]
        if not fidelity_guard(a["score"],b["score"],slack):
            return False,f"fidelity:{i}"
        am,bm=a["main"][0],b["main"][0]
        if (gate(am) and not gate(bm)) or any(bm[k]<am[k] for k in ("routed","closed_routed")):
            return False,f"topology:{i}"
        ak,bk=all_keys(a["main"],a["details"]),all_keys(b["main"],b["details"])
        if prev_old is not None:
            x,y=jaccard(prev_old,ak),jaccard(prev_new,bk)
            if x is not None and (y is None or y+temporal_slack+1e-9<x):
                return False,f"temporal:{i}"
        prev_old,prev_new=ak,bk
    return True,"pass"


def run_fixed(factory,regions,primary,gate,args,minimum,cam,ids,features,source,reuse=None):
    """Exact V7.4 routing at a fixed camera, with isolated temporal state."""
    p=factory(regions,primary,gate,args.top,args.samples,args.refine,minimum,not args.no_repair)
    p.state={}; p.quality_state={}; p.v73_traces={}
    if reuse is not None:
        # Fresh pre-temporal geometry only; final sampled paths are not reused.
        p.cache.update(reuse.cache); p.raw.update(reuse.raw); p.records.update(reuse.records)
    p.search_cameras=lambda road,pool,top:[cam[1]]
    state={}; prior=[]; out={}; runs=[]
    for i in sorted(ids):
        if runs and runs[-1][1]==i:
            runs[-1]=(runs[-1][0],i+1)
        else:
            runs.append((i,i+1))
    for lo,hi in runs:
        if out:
            prior=[]; p.state.clear(); p.quality_state.clear(); state.clear()
        blocks=p.plan(lo,hi,None,(cam,))
        if any(block[2]!=cam for block in blocks):
            raise RuntimeError("Unexpected fixed-camera selection")
        for a,b,selected,_,_ in blocks:
            portion,prior=evaluate_block(p,selected,a,b,features,source,args,prior,state)
            out.update(portion)
    if set(out)!=set(ids):
        raise RuntimeError("Incomplete camera trial")
    return out,p


def select_run(factory,regions,primary,gate,args,minimum,lo,hi,selected,
               baseline,features,source,candidates,locked=False):
    """Sample a bounded shortlist, then accept only a guarded full run."""
    t=perf_counter()
    diag=dict(locked=bool(locked),sample_frames=[],probes=[],trials=[],
              full_trials=0,accepted=False,reason="baseline",seconds=0.)
    def finish(cam,rows,reason):
        diag.update(accepted=cam!=selected,reason=reason,seconds=perf_counter()-t)
        return cam,rows,diag
    if locked:
        return finish(selected,baseline,"stream_boundary_lock")
    if not args.v75_trials:
        return finish(selected,baseline,"disabled")
    if not any(features[i] for i in range(lo,hi)):
        return finish(selected,baseline,"empty")
    roads=regions[selected[0]][1]
    ids=sample_ids(lo,hi,args.v75_samples)
    diag["sample_frames"]=ids
    pool=list(dict.fromkeys(tuple(c) for c in candidates if tuple(c)!=selected[1]))
    # Existing proposals first; recover a full-city feature shortlist on demand.
    if len(pool)<args.v75_trials:
        options=Namespace(**vars(args))
        options.camera_trials=max(args.feature_top,args.v75_trials)
        pool.extend(camera_candidates(roads,features,lo,hi,selected[1],options))
    pool=list(dict.fromkeys(pool))
    probes=camera_probe(roads,features,lo,hi,selected[1],pool,limit=len(pool)+1)
    diag["probes"]=probes
    sample_base={i:baseline[i] for i in ids}
    ranked=[]
    for probe in [p for p in probes if not p["selected"]][:args.v75_trials]:
        cam=(selected[0],tuple(probe["camera"]))
        entry=dict(camera=list(cam[1]),proxy=probe["support"])
        trial,p=run_fixed(factory,regions,primary,gate,args,minimum,cam,ids,features,source)
        entry.update(sample_objective=objective(trial),baseline_sample_objective=objective(sample_base))
        # Sparse trials are a shortlist, not an acceptance proof.
        good=(sum(r["score"]["blank"] for r in trial.values())<=sum(r["score"]["blank"] for r in sample_base.values())
              and improves(sample_base,trial,args.v75_min_gain))
        entry["sample_passed"]=bool(good)
        diag["trials"].append(entry)
        if good:
            ranked.append((objective(trial),cam,p,entry,trial))
    best_cam,best=selected,baseline
    for _,cam,p,entry,trial in sorted(ranked,key=lambda r:(r[0],r[1]),reverse=True)[:args.v75_full_trials]:
        diag["full_trials"]+=1
        full=trial if len(ids)==hi-lo else run_fixed(
            factory,regions,primary,gate,args,minimum,cam,range(lo,hi),features,source,reuse=p)[0]
        ok,reason=guard(baseline,full,gate,args.guard_slack)
        gain=improves(best,full,args.v75_min_gain)
        entry.update(full_objective=objective(full),guard_passed=ok,guard_reason=reason,improved=gain)
        if ok and gain:
            best_cam,best=cam,full
    return finish(best_cam,best,"verified_gain" if best_cam!=selected else "no_verified_gain")


def control_fields(row,gate):
    s=row["score"]; m=row["main"][0]
    return dict(v75_base_all_f1_2=s["all_f1_2"],v75_base_all_f1_4=s["all_f1_4"],
                v75_base_silhouette_f1_2=s["silhouette_f1_2"],v75_base_silhouette_f1_4=s["silhouette_f1_4"],
                v75_base_blank=s["blank"],v75_base_routed=m["routed"],v75_base_closed_routed=m["closed_routed"],
                v75_base_complete=int(m["contours"]>0 and m["contours"]==m["routed"]),
                v75_base_gate=int(gate(m)),v75_base_thin_matches=s["thin_matches"],
                v75_base_particle_matches=s["particle_matches"])
