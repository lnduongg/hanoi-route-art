"""Shape-aware camera shortlisting and segment planning."""
from dataclasses import replace
import numpy as np
from .adaptive import make_pool, sample_pixels, shortlist, select_sparse_sequence


def pools_for(project,args):
    pools = {d.key:make_pool(d,args.canvases) for d in project.contexts}
    print(f"[V3] {sum(map(len,pools.values()))} candidate cameras across {len(pools)} districts",flush=True)
    return pools


def compare_adaptive(project,contours,args):
    from .district_cli import evaluate
    samples = [sample_pixels(contours)]
    contexts,evaluations = [],[]
    for key,pool in pools_for(project,args).items():
        options = [(d,evaluate(d,contours)) for d in shortlist(pool,samples,args.shortlist)]
        d,ev = max(options,key=lambda pair:pair[1][2]["score"])
        contexts.append(d)
        evaluations.append(ev)
        print(f"[V3] {d.canvas_id}: {ev[2]['score']:.1f}",flush=True)
    return replace(project,contexts=contexts),evaluations


def plan_adaptive(project,blocks,read_contours,args,directory,duration):
    from .district_cli import evaluate,write_comparison
    pools = pools_for(project,args)
    views = {d.canvas_id:d for pool in pools.values() for d in pool}
    retained,scores,sample_rows = {},[],[]
    for block,(a,b) in enumerate(blocks):
        indexes = sorted(set(np.linspace(a,b-1,min(args.samples,b-a),dtype=int).tolist()))
        contours = [read_contours(i) for i in indexes]
        samples = [sample_pixels(c) for c in contours]
        block_scores = {}
        first_contexts,first_evs = [],[]
        for key,pool in pools.items():
            first_options = []
            candidates = shortlist(pool,samples,args.shortlist,retained.get(key))
            for d in candidates:
                evaluations = [evaluate(d,c) for c in contours]
                metrics = [ev[2] for ev in evaluations]
                active = [m["score"] for m in metrics if not m["blank"]]
                value = .65*float(np.mean(active))+.35*min(active) if active else 100.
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
            print(f"[V3] block {block+1}/{len(blocks)} {key}: {len(candidates)} cameras",flush=True)
        if block==0:
            write_comparison(replace(project,contexts=first_contexts),first_evs,
                             directory/"first_frame",args.start,duration)
        scores.append(block_scores)
        print(f"[PLAN] Block {block+1}/{len(blocks)} scored ({len(block_scores)} cameras)",flush=True)
    selected = select_sparse_sequence(scores,args.switch_penalty)
    planned = [views[k] for k in selected]
    plan = []
    for i,((a,b),d) in enumerate(zip(blocks,planned)):
        plan.append({"start_frame":a,"end_frame_exclusive":b,
                     "start_seconds":args.start+a/args.fps,"end_seconds":args.start+b/args.fps,
                     "district_id":d.key,"name":d.name,"canvas_id":d.canvas_id,
                     "bounds":list(d.bounds),"score":scores[i][d.canvas_id],
                     "candidate_scores":scores[i]})
    return plan,planned,sample_rows
