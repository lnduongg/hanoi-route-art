"""Check V7.3 output against its independent V7.2 same-run control."""
import argparse
import csv
import json
import math
from pathlib import Path


def compare(root):
    report=json.loads((root/"report.json").read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("profile")!="geometry_v73":
        raise ValueError("Expected a complete V7.3 report")
    if report.get("camera_trials")!=0:
        raise ValueError("Control must use the same fixed camera")
    scenes=report["scenes"]
    if not scenes:
        raise ValueError("No scenes")
    regressions=[]
    aggregate=[]
    for s in scenes:
        with (root/s["directory"]/"frames.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=s["frames"] or [int(r["frame"]) for r in rows]!=list(range(s["frames"])):
            raise ValueError("Missing, duplicated or unordered frames")
        def number(r,k):
            v=r[k]
            if v=="":
                return None
            x=float(v)
            if not math.isfinite(x):
                raise ValueError("Non-finite metric: "+k)
            return x
        errors=0
        for r in rows:
            problems=[]
            for a,b in (("v72_all_f1_2","source_all_f1_2px"),
                        ("v72_all_f1_4","source_all_f1_4px"),
                        ("v72_silhouette_f1_2","silhouette_f1_2px"),
                        ("v72_silhouette_f1_4","silhouette_f1_4px"),
                        ("v72_primary_coverage","primary_coverage"),
                        ("v72_primary_precision","primary_precision"),
                        ("v72_primary_fine_f1","primary_fine_f1"),
                        ("v72_primary_routed","primary_routed"),
                        ("v72_closed_routed","primary_closed_routed")):
                old,new=number(r,a),number(r,b)
                if (old is None)!=(new is None) or (old is not None and new+1e-9<old):
                    problems.append(b)
            for kind in ("thin","particle"):
                if int(r[kind+"_matched"])+int(r[kind+"_shared"])<int(r["v72_"+kind+"_matches"]):
                    problems.append(kind+"_matches")
            if int(r["blank_with_boundary"])>int(r["v72_blank"]):
                problems.append("blank")
            if int(r["v73_guard_regressed"]):
                problems.append("internal_guard")
            if problems:
                regressions.append((s["start"],int(r["frame"]),problems))
                errors+=1
        def fmt(x):
            return "n/a" if x is None else f"{x:.4f}"
        print(f"{s['start']:>5g}s | F1@2px {fmt(s['v72_all_f1_2'])} -> {fmt(s['source_all_f1_2px'])} | "
              f"F1@4px {fmt(s['v72_all_f1_4'])} -> {fmt(s['source_all_f1_4px'])} | "
              f"thin {s['v72_thin_matches']} -> {s['thin_matched']+s['thin_shared']}/{s['thin_targets']} | "
              f"closed {s['v72_closed_routed']} -> {s['primary_closed_routed']}/{s['primary_closed_required']} | "
              f"complete {s['v72_primary_complete']} -> {s['primary_complete_frames']}/{s['frames']} | "
              f"regressed {errors} | extra geometry {s['v73_seconds']:.2f}s")
        aggregate.extend(rows)
    def average(key):
        vals=[float(r[key]) for r in aggregate if r[key]!=""]
        return sum(vals)/len(vals) if vals else None
    def summed(key):
        return sum(int(r[key]) for r in aggregate)
    def ratio(n,d):
        return n/d if d else None
    goals={
        "F1@2px":(average("source_all_f1_2px"),.72),
        "F1@4px":(average("source_all_f1_4px"),.88),
        "particles":(ratio(summed("particle_matched")+summed("particle_shared"),summed("particle_targets")),.90),
        "thin":(ratio(summed("thin_matched")+summed("thin_shared"),summed("thin_targets")),.80),
        "primary complete":(ratio(sum(s["primary_complete_frames"] for s in scenes),len(aggregate)),.70),
        "closed":(ratio(summed("primary_closed_routed"),summed("primary_closed_required")),.90),
    }
    elapsed=sum(s["planning_seconds"]+s["detail_seconds"]+s["camera_trial_seconds"] for s in scenes)
    for name,(value,target) in goals.items():
        print(f"{name}: {fmt(value)} | stretch >= {target:.2f} | "+("MET" if value is not None and value>=target else "NOT MET"))
    print(f"Planning + details + camera trials: {elapsed:.2f}s | stretch <= 600s | "+("MET" if elapsed<=600 else "NOT MET"))
    for sec,frame,fields in regressions[:20]:
        print(f"REGRESSION {sec:g}s frame {frame}: {', '.join(fields)}")
    print("QUALITY: "+("REVIEW REQUIRED" if regressions else "PROVISIONAL PASS (same-run metrics)"))
    print("Inspect source-aligned motion; quality metrics do not establish perceptual fidelity.")
    return not regressions


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    raise SystemExit(0 if compare(args.output) else 2)
