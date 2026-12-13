"""V7.2 bounded feature-aware search and guarded recovery on real road edges."""
from time import perf_counter
import numpy as np

from v63_global import global_screen
from v70_features import WIDTH, agreement, reference_boundary, target_raster
from v71_features_routing import (
    world, raster, poly_length, valid_chain, edge_keys, quality, densify,
    nearest, local_segment, segment_distance, stroke_chain, particle_chain,
)

def collect_details(roads, features, camera, occupied=(), max_thin=48,
                  max_particles=256, stroke_budget=600):
    """Route only thin/particle features; preserve the main silhouette paths.

    Shared fragments are counted but never drawn twice. Partial overlaps are
    reported as conflicts rather than silently counted as new successful routes.
    """
    start = perf_counter()
    pixel_m = camera[2]/WIDTH
    occupied = set(occupied)
    paths, by_kind, keys = [], {"thin": [], "particle": []}, set()
    stats = {"detail_expansions":0, "detail_length_m":0.}
    pending, records = [], []
    for kind, budget in (("thin",max_thin),("particle",max_particles)):
        items = [f for f in features if f.kind == kind]
        items.sort(key=lambda f:(-poly_length(f.points),f.component,
                                 float(f.points[0,0]),float(f.points[0,1])))
        for label in ("targets","attempted","matched","shared","unmatched","conflict","budget_skipped"):
            stats[kind+"_"+label] = 0
        stats[kind+"_targets"] = len(items)
        stats[kind+"_budget_skipped"] = max(0,len(items)-budget)
        for feature in items[:budget]:
            stats[kind+"_attempted"] += 1
            q = world(feature.normalized(),camera)
            if kind=="thin":
                chain,n = stroke_chain(roads,q,feature.closed,pixel_m,stroke_budget)
                stats["detail_expansions"] += n
            else:
                chain = particle_chain(roads,q,pixel_m)
            if chain is None or not valid_chain(roads,chain,kind=="thin" and feature.closed):
                stats[kind+"_unmatched"] += 1
                pending.append((feature, "unmatched"))
                continue
            e = edge_keys(chain)
            path = roads.xy[chain]
            if e <= occupied:
                stats[kind+"_shared"] += 1
                by_kind[kind].append(path)
                records.append((feature, tuple(chain), 0))
            elif e & occupied:
                stats[kind+"_conflict"] += 1
                pending.append((feature, "conflict"))
            else:
                stats[kind+"_matched"] += 1
                records.append((feature, tuple(chain), 0))
                paths.append(path)
                by_kind[kind].append(path)
                keys.update(e)
                occupied.update(e)
                stats["detail_length_m"] += poly_length(path)
    stats["detail_seconds"] = perf_counter()-start
    return paths, by_kind, keys, stats, pending, records


def sample_groups(features, lo, hi, samples):
    """Balance feature types and sample time; particles cannot drown silhouettes."""
    ids = np.unique(np.rint(np.linspace(lo, hi-1, min(samples, hi-lo))).astype(int))
    groups = {}
    for kind in ("silhouette", "thin", "particle"):
        chunks = []
        for i in ids:
            points = []
            for f in features[i]:
                if f.kind != kind or not len(f.points):
                    continue
                p = f.normalized()
                if kind == "particle":
                    points.append(np.mean(p, axis=0))
                else:
                    points.extend(densify(p, .012, 32))
            if points:
                p = np.asarray(points)
                chunks.extend(p[np.linspace(0, len(p)-1, min(len(p), 48)).astype(int)])
        if chunks:
            p = np.asarray(chunks)
            groups[kind] = p[np.linspace(0, len(p)-1, min(len(p), 128)).astype(int)]
    return groups


def camera_candidates(roads, features, lo, hi, baseline, args):
    groups = sample_groups(features, lo, hi, args.samples)
    if not groups:
        return []
    weights = {"silhouette": .5, "thin": .25, "particle": .25}
    # Search the entire indexed extent, across the configured scales and angles.
    # The coarse road-distance field is only a proposal mechanism.
    scales = sorted(set(s*1000 for s in args.scales_km))
    angles = sorted(set(args.angles))
    pool = []
    for kind, pts in groups.items():
        cap = 192 if kind == "silhouette" else 96
        pool.extend((p.reshape(1,2), False) for p in
                    pts[np.linspace(0, len(pts)-1, min(len(pts),cap)).astype(int)])
    candidates = global_screen(roads, pool, args.feature_top, scales, angles)
    details = [item for kind, pts in groups.items() if kind != "silhouette"
               for item in [(p.reshape(1,2), False) for p in pts]]
    if details and "silhouette" in groups:
        candidates += global_screen(roads, details, args.feature_top, scales, angles)
    def loss(c):
        pixel_m = c[2]/WIDTH
        total = 0.
        for kind, pts in groups.items():
            d = roads.distances(world(pts,c))/pixel_m
            total += weights[kind]*(np.minimum(d,8.).mean()+2.*np.mean(d>2.))
        return total/sum(weights[k] for k in groups)
    ranked = sorted(set(map(tuple,candidates)) - {tuple(baseline)}, key=lambda c:(loss(c),c))
    return ranked[:args.camera_trials]


def eligible(roads, chain, f, q, pixel_m, occupied):
    if chain is None or not valid_chain(roads, chain, f.kind=="thin" and f.closed):
        return None
    keys = edge_keys(chain)
    if not keys or (keys & occupied and not keys <= occupied):
        return None
    if f.kind=="thin" and len(keys)!=len(chain)-1:
        return None
    path = roads.xy[list(chain)]
    cov,prec,score = quality(q,path,pixel_m,3. if f.kind=="thin" else 2.5)
    if f.kind=="thin":
        if cov<.70 or prec<.75 or poly_length(path)>1.7*poly_length(q)+6*pixel_m:
            return None
    else:
        diameter = float(np.linalg.norm(np.ptp(q,axis=0)))
        if cov<.50 or prec<.80 or poly_length(path)>max(3.5*pixel_m,1.4*diameter+2*pixel_m):
            return None
    return score,keys


def particle_alternatives(roads,q,pixel_m):
    """Try additional short directed edges when V7.1's preferred chain conflicts."""
    center = q.mean(axis=0)
    diameter = float(np.linalg.norm(np.ptp(q,axis=0)))
    radius = max(3.5*pixel_m,diameter/2+2.5*pixel_m)
    limit = max(3.5*pixel_m,1.4*diameter+2*pixel_m)
    seeds = set()
    for u in nearest(roads,center,radius,24):
        for v,length in roads.adj[u]:
            v,length=int(v),float(length)
            if u!=v and 0<length<=limit and np.linalg.norm(roads.xy[v]-center)<=radius:
                seeds.add((segment_distance(center,roads.xy[u],roads.xy[v]),u,v))
    for _,u,v in sorted(seeds)[:24]:
        yield [u,v]
        # Try a second edge in the same direction; cap work independently of graph size.
        nexts = [(np.linalg.norm(roads.xy[int(w)]-center),int(w)) for w,l in roads.adj[v]
                 if int(w)!=u and int(w)!=v and 0<float(l)<=limit and
                 np.linalg.norm(roads.xy[int(w)]-center)<=radius]
        for _,w in sorted(nexts)[:2]:
            ch=[u,v,w]
            if poly_length(roads.xy[ch])<=limit:
                yield ch


def thin_alternatives(roads,q,closed,pixel_m,budget):
    """Try several initial junctions in both directions, with a shared hard budget."""
    anchors=densify(q,4*pixel_m,32)
    if len(anchors)<2:
        return [],0
    tol=3*pixel_m
    used=0
    out=[]
    for direction in (anchors,anchors[::-1]):
        for start in nearest(roads,direction[0],tol,3):
            if used>=budget:
                return out,used
            limit=min(budget,used+max(1,budget//4))
            chain=[start]
            for j,(a,b) in enumerate(zip(direction[:-1],direction[1:])):
                goals=[start] if closed and j==len(direction)-2 else nearest(roads,b,tol,6)
                part,n=local_segment(roads,chain[-1],goals,a,b,tol,limit-used)
                used+=n
                if part is None:
                    chain=[]
                    break
                chain.extend(part[1:])
            if chain:
                out.append(chain)
    return out,used


def tracked_chain(feature, current, prior):
    """Conservative one-to-one particle correspondence in source pixels.

    Only immediately preceding accepted records, at the same camera, are used.
    Reused chains are still evaluated against the current target by eligible().
    """
    if feature.kind!="particle":
        return None
    center=feature.points.mean(axis=0)
    span=np.linalg.norm(np.ptp(feature.points,axis=0))
    matches=[]
    for old,chain,age in prior:
        if old.kind!="particle" or age>=2:
            continue
        other=old.points.mean(axis=0)
        old_span=np.linalg.norm(np.ptp(old.points,axis=0))
        if np.linalg.norm(center-other)>2.5 or abs(span-old_span)>max(2.,span*.35):
            continue
        nearby=[f for f in current if f.kind=="particle" and
                np.linalg.norm(f.points.mean(axis=0)-other)<=2.5]
        if len(nearby)==1 and nearby[0] is feature:
            matches.append((chain,age+1))
    return matches[0] if len(matches)==1 else None


def recover_details(roads,features,camera,main_keys,base,prior,args):
    paths,by_kind,keys,stats,pending,records=base
    paths=list(paths); by_kind={k:list(v) for k,v in by_kind.items()}
    keys=set(keys); stats=dict(stats); records=list(records)
    occupied=set(main_keys)|keys
    pixel_m=camera[2]/WIDTH
    t=perf_counter()
    attempts=accepted=tracked=0
    for f,reason in pending[:args.recovery_budget]:
        attempts+=1
        q=world(f.normalized(),camera)
        candidates=[]
        match=tracked_chain(f,features,prior)
        if match:
            candidates.append(match)
        if f.kind=="thin":
            options,n=thin_alternatives(roads,q,f.closed,pixel_m,args.stroke_budget)
            stats["detail_expansions"]+=n
        else:
            options=particle_alternatives(roads,q,pixel_m)
        candidates.extend((ch,0) for ch in options)
        best=None
        for chain,age in candidates:
            chain=tuple(chain)
            result=eligible(roads,chain,f,q,pixel_m,occupied)
            if result is None:
                continue
            score,edges=result
            # Prior route wins only an essentially equal geometric match.
            rank=(round(score,5),int(age>0),-len(chain),chain)
            if best is None or rank>best[0]:
                best=(rank,chain,age,edges)
        if best is None:
            continue
        _,chain,age,edges=best
        path=roads.xy[list(chain)]
        stats[f.kind+"_"+reason]-=1
        if edges<=occupied:
            stats[f.kind+"_shared"]+=1
        else:
            stats[f.kind+"_matched"]+=1
            paths.append(path); keys.update(edges); occupied.update(edges)
            stats["detail_length_m"]+=poly_length(path)
        by_kind[f.kind].append(path)
        records.append((f,chain,age))
        accepted+=1; tracked+=int(age>0)
    stats["detail_seconds"]+=perf_counter()-t
    return (paths,by_kind,keys,stats,pending,records),dict(
        recovery_attempts=attempts,recovery_accepted=accepted,tracked_particles=tracked)


def scores(mask,features,main,details,camera):
    extra,by_kind,_,stats,_,_=details
    ref=reference_boundary(mask)
    main_image=raster(main,camera)
    combined=raster(list(main)+extra,camera)
    out={"blank":int(ref.any() and not combined.any())}
    refs={"all":(ref,combined),"silhouette":(target_raster([f for f in features if f.kind=="silhouette"]),main_image)}
    for k in ("thin","particle"):
        refs[k]=(target_raster([f for f in features if f.kind==k]),raster(by_kind[k],camera))
        out[k+"_matches"]=stats[k+"_matched"]+stats[k+"_shared"]
    for k,(reference,actual) in refs.items():
        for tol in (2,4,6):
            m=agreement(reference,actual,tol)
            for metric in ("coverage","precision","f1"):
                out[f"{k}_{metric}_{tol}"]=m[metric]
    return out


def guard(old,new,slack=.005):
    """Same-reference per-frame guard. No new blank, missing match or F1@4 loss."""
    if new["blank"]>old["blank"]:
        return False
    for k in ("thin_matches","particle_matches"):
        if new[k]<old[k]:
            return False
    for k,a in old.items():
        if k=="blank" or k.endswith("_matches"):
            continue
        b=new[k]
        if a is None:
            if b is not None:
                return False
            continue
        eps=0. if k in ("all_f1_4","silhouette_f1_4") else slack
        if b is None or b+eps+1e-9<a:
            return False
    return True


def evaluate_block(planner,selected,lo,hi,features,source,args,prior=None):
    """Compute both baseline and recovered details, retaining V7.1 on regression."""
    r,c=selected; roads=planner.regions[r][1]
    out={}
    previous_records=[] if prior is None else prior
    for i in range(lo,hi):
        base,main,main_keys=planner.get(selected,i)
        fs=features[i]; mask=source[i][1]
        raw=collect_details(roads,fs,c,main_keys,args.max_thin,args.max_particles,args.stroke_budget)
        old=scores(mask,fs,main,raw,c)
        trial,diag=recover_details(roads,fs,c,main_keys,raw,previous_records,args)
        new=scores(mask,fs,main,trial,c) if diag["recovery_accepted"] else old
        ok=guard(old,new,args.guard_slack)
        # Account for rejected recovery work as well.
        chosen=trial if ok else raw
        if not ok:
            chosen[3]["detail_seconds"]=trial[3]["detail_seconds"]
        previous_records=chosen[5]
        diag.update(recovery_kept=diag["recovery_accepted"] if ok else 0,
                    recovery_rejected=int(not ok),
                    tracked_kept=diag["tracked_particles"] if ok else 0)
        out[i]=dict(main=(base,main,main_keys),details=chosen,score=new if ok else old,
                    baseline=old,diagnostics=diag)
    return out,previous_records


def block_guard(baseline,trial,args):
    if set(baseline)!=set(trial):
        return False
    if not all(guard(baseline[i]["score"],trial[i]["score"],args.guard_slack) for i in baseline):
        return False
    def objective(rows):
        vals=[row["score"]["all_f1_4"] for row in rows.values()
              if row["score"]["all_f1_4"] is not None]
        return (float(np.mean(vals)) if vals else 0.,
                sum(row["score"]["particle_matches"]+row["score"]["thin_matches"] for row in rows.values()))
    a,b=objective(baseline),objective(trial)
    return b[0]>a[0]+1e-7 or (b[0]+1e-9>=a[0] and b[1]>a[1])


def alternate_camera(factory,regions,primary,gate,args,minimum,lo,hi,features,source,baseline,selected):
    """Evaluate a bounded shortlist with actual V6.7 routing, no field-score acceptance."""
    r,c=selected
    best=baseline; chosen=selected; attempts=0
    for candidate in camera_candidates(regions[r][1],features,lo,hi,c,args):
        cam=(r,candidate)
        p=factory(regions,primary,gate,args.top,args.samples,args.refine,minimum,not args.no_repair)
        # The factory normally shares temporal dictionaries. Isolate the trial.
        p.state={}; p.quality_state={}
        p.search_cameras=lambda roads,pool,top:[candidate]
        blocks=p.plan(lo,hi,None,(cam,))
        attempts+=1
        if any(b[2]!=cam for b in blocks):
            raise RuntimeError("Unexpected alternate camera")
        trial,_=evaluate_block(p,cam,lo,hi,features,source,args)
        primary_ok=all(
            (not gate(baseline[i]["main"][0]) or gate(trial[i]["main"][0]))
            and all(trial[i]["main"][0][k]>=baseline[i]["main"][0][k]
                    for k in ("routed","closed_routed"))
            for i in baseline)
        if primary_ok and block_guard(baseline,trial,args) and block_guard(best,trial,args):
            best,chosen=trial,cam
    return chosen,best,attempts
