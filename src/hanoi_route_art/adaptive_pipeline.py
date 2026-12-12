"""Shape-aware camera shortlisting and segment planning."""
from dataclasses import replace
import numpy as np
from .adaptive import make_pool, sample_pixels, shortlist, select_sparse_sequence


def pools_for(project,args):
    if args.engine in ("v4","v5"):
        from .camera import camera_pool
        angles = () if args.no_rotation else (-30,-15,15,30)
        pools = {d.key:camera_pool(d,args.canvases,angles) for d in project.contexts}
    else:
        pools = {d.key:make_pool(d,args.canvases) for d in project.contexts}
    if args.engine=="v5":
        for pool in pools.values():
            for view in pool:
                view.engine = "v5"
                view.show_fit = args.routing_profile not in ("v52","v53") or project.debug
    print(f"[{args.engine.upper()}] {sum(map(len,pools.values()))} candidate cameras across {len(pools)} districts",flush=True)
    return pools


def candidates_for(pool,samples,args,retain=None):
    if args.engine not in ("v4","v5"):
        return shortlist(pool,samples,args.shortlist,retain)
    from .camera import camera_proxy
    ranked = sorted(pool[1:],key=lambda d:(-camera_proxy(d,samples),d.canvas_id))
    chosen = {d.canvas_id:d for d in [pool[0],*ranked[:args.shortlist]]}
    if retain is not None:
        chosen[retain.canvas_id] = retain
    return list(chosen.values())


def compare_adaptive(project,contours,args):
    from .district_cli import evaluate
    samples = [sample_pixels(contours)]
    contexts,evaluations = [],[]
    for key,pool in pools_for(project,args).items():
        options = [(d,evaluate(d,contours,routing_profile=args.routing_profile)) for d in candidates_for(pool,samples,args)]
        d,ev = max(options,key=lambda pair:pair[1][2]["score"])
        contexts.append(d)
        evaluations.append(ev)
        print(f"[{args.engine.upper()}] {d.canvas_id}: {ev[2]['score']:.1f}",flush=True)
    return replace(project,contexts=contexts),evaluations


def plan_adaptive(project,blocks,read_contours,args,directory,duration):
    from .district_cli import evaluate,write_comparison
    pools = pools_for(project,args)
    views = {d.canvas_id:d for pool in pools.values() for d in pool}
    retained,scores,sample_rows = {},[],[]
    changes,weights = [],[]
    for block,(a,b) in enumerate(blocks):
        indexes = sorted(set(np.linspace(a,b-1,min(args.samples,b-a),dtype=int).tolist()))
        contours = [read_contours(i) for i in indexes]
        samples = [sample_pixels(c) for c in contours]
        if args.engine=="v5":
            from .v5_engine import contour_change
            changes.append(contour_change(read_contours(a-1),contours[0]) if a else 0.)
            weights.append((b-a)/(args.block_seconds*args.fps))
        block_scores = {}
        first_contexts,first_evs = [],[]
        for key,pool in pools.items():
            first_options = []
            candidates = candidates_for(pool,samples,args,retained.get(key))
            for d in candidates:
                evaluations = [evaluate(d,c,planning=args.engine=="v5",
                                        routing_profile=args.routing_profile) for c in contours]
                metrics = [ev[2] for ev in evaluations]
                active = [m["score"] for m in metrics if not m["blank"]]
                value = .65*float(np.mean(active))+.35*min(active) if active else 100.
                if args.engine=="v5" and args.routing_profile=="v52" and active:
                    # Lower tail and real continuity matter more than isolated good samples.
                    breaks = [m["route_breaks"] for m in metrics if not m["blank"]]
                    value = max(0.,.5*float(np.mean(active))+.5*min(active)-min(8.,.5*float(np.mean(breaks))))
                block_scores[d.canvas_id] = value
                for index,m in zip(indexes,metrics):
                    sample_rows.append({"block":block,"timestamp":args.start+index/args.fps,
                                        "district_id":d.key,"canvas_id":d.canvas_id,**m})
                if block==0:
                    first_options.append((d,evaluations[0]))
            retained[key] = max(candidates,key=lambda d:block_scores[d.canvas_id])
            if block==0:
                d,ev = max(first_options,key=lambda pair:pair[1][2]["score"])
                first_contexts.append(d)
                first_evs.append(ev)
            print(f"[{args.engine.upper()}] block {block+1}/{len(blocks)} {key}: {len(candidates)} cameras",flush=True)
        if block==0 and not getattr(args,"skip_comparison",False):
            if args.engine=="v5" and args.routing_profile!="fast":
                # Render using the requested profile; fast can reuse planning results.
                first_evs = [evaluate(d,contours[0],routing_profile=args.routing_profile) for d in first_contexts]
            write_comparison(replace(project,contexts=first_contexts),first_evs,
                             directory/"first_frame",args.start,duration)
        scores.append(block_scores)
        print(f"[PLAN] Block {block+1}/{len(blocks)} scored ({len(block_scores)} cameras)",flush=True)
    if args.engine=="v5":
        from .v5_engine import select_adaptive
        selected = select_adaptive(scores,args.switch_penalty,changes,weights)
    else:
        selected = select_sparse_sequence(scores,args.switch_penalty)
    planned = [views[k] for k in selected]
    plan = []
    for i,((a,b),d) in enumerate(zip(blocks,planned)):
        plan.append({"start_frame":a,"end_frame_exclusive":b,
                     "start_seconds":args.start+a/args.fps,"end_seconds":args.start+b/args.fps,
                     "district_id":d.key,"name":d.name,"canvas_id":d.canvas_id,
                     "bounds":list(d.bounds),"score":scores[i][d.canvas_id],
                     "candidate_scores":scores[i]})
        if args.engine in ("v4","v5"):
            plan[-1]["camera_angle_deg"] = d.angle
        if args.engine=="v5":
            plan[-1]["source_change_at_boundary"] = changes[i]
            plan[-1]["score_mode"] = "v52_continuity" if args.routing_profile=="v52" else "fast_v5"
    return plan,planned,sample_rows
