"""Compare V7.4 against the V7.3 control evaluated in the same run."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def ratio(a,b):
    return a/b if b else None


def fmt(x):
    return "n/a" if x is None else f"{x:.4f}"


def avg(rows,key):
    values=[r[key] for r in rows if r[key] is not None]
    return mean(values) if values else None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report",type=Path)
    args=ap.parse_args()
    report=json.loads(args.report.read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("profile")!="edge_v74" or report.get("control_profile")!="geometry_v73":
        ap.error("Expected a completed V7.4 report with same-run V7.3 control")
    scenes=report["scenes"]
    if not scenes:
        ap.error("No scenes")
    regressions=[]
    total_time=0.
    for s in scenes:
        with (args.report.parent/s["directory"]/"frames.csv").open(encoding="utf-8",newline="") as f:
            frames=list(csv.DictReader(f))
        if len(frames)!=s["frames"] or [int(r["frame"]) for r in frames]!=list(range(s["frames"])):
            ap.error("Incomplete frame table: "+s["directory"])
        for r in frames:
            failures=[]
            for old,new in (
                ("v73_all_f1_2","source_all_f1_2px"),
                ("v73_all_f1_4","source_all_f1_4px"),
                ("v73_silhouette_f1_2","silhouette_f1_2px"),
                ("v73_silhouette_f1_4","silhouette_f1_4px"),
                ("v73_primary_routed","primary_routed"),
                ("v73_closed_routed","primary_closed_routed"),
            ):
                a,b=r[old],r[new]
                if a and (not b or float(b)+1e-9<float(a)):
                    failures.append(new)
            for kind in ("thin","particle"):
                if int(r[kind+"_matched"])+int(r[kind+"_shared"])<int(r["v73_"+kind+"_matches"]):
                    failures.append(kind)
            if int(r["blank_with_boundary"])>int(r["v73_blank"]) or int(r["v74_guard_regressed"]):
                failures.append("guard")
            if failures:
                regressions.append((s["start"],r["frame"],failures))
        elapsed=s["planning_seconds"]+s["detail_seconds"]+s["edge_camera_probe_seconds"]
        total_time+=elapsed
        print(f"{s['start']:6g}s | F1@2px {fmt(s['v73_all_f1_2'])} -> {fmt(s['source_all_f1_2px'])} | "
              f"F1@4px {fmt(s['v73_all_f1_4'])} -> {fmt(s['source_all_f1_4px'])} | "
              f"primary candidates/kept {s['v74_primary_candidates']}/{s['v74_primary_kept']} | "
              f"thin candidates/kept {s['v74_thin_candidates']}/{s['v74_thin_kept']} | "
              f"closed +{s['v74_closed_kept']} | complete {s['v73_primary_complete']} -> {s['primary_complete_frames']}/{s['frames']} | "
              f"extra edge search {s['v74_seconds']:.2f}s | camera proxies {s['edge_camera_probes']}")
    total=lambda key:sum(s[key] for s in scenes)
    metrics=[
        ("F1@2px",avg(scenes,"v73_all_f1_2"),avg(scenes,"source_all_f1_2px"),.72),
        ("F1@4px",avg(scenes,"v73_all_f1_4"),avg(scenes,"source_all_f1_4px"),.88),
        ("particles",ratio(total("v73_particle_matches"),total("particle_targets")),ratio(total("particle_matched")+total("particle_shared"),total("particle_targets")),.90),
        ("thin",ratio(total("v73_thin_matches"),total("thin_targets")),ratio(total("thin_matched")+total("thin_shared"),total("thin_targets")),.80),
        ("primary complete",ratio(total("v73_primary_complete"),total("frames")),ratio(total("primary_complete_frames"),total("frames")),.70),
        ("closed",ratio(total("v73_closed_routed"),total("primary_closed_required")),ratio(total("primary_closed_routed"),total("primary_closed_required")),.90),
    ]
    for name,old,new,target in metrics:
        print(f"{name}: {fmt(old)} -> {fmt(new)} | stretch >= {target:.2f} | {'MET' if new is not None and new>=target else 'NOT MET'}")
    print(f"Planning + details + camera proxies: {total_time:.2f}s | stretch <= 600s | {'MET' if total_time<=600 else 'NOT MET'}")
    print(f"V7.4 extra seconds: {total('v74_seconds'):.2f}")
    print(f"REGRESSED FRAMES: {len(regressions)}")
    for row in regressions[:20]:
        print(" ",row)
    improved=any(old is not None and new is not None and new>old+1e-6 for _,old,new,_ in metrics)
    print("QUALITY:", "REVIEW REQUIRED" if regressions else "PROVISIONAL PASS (same-run control)")
    print("EDGE MATCHING:", "IMPROVED METRICS" if improved else "NO MEASURED IMPROVEMENT")
    print("Camera proxy ranking is diagnostic, not a topology or motion guarantee.")
    if regressions:
        raise SystemExit(2)


if __name__=="__main__":
    main()
