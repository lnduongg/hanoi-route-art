"""Compare V7.5 against its independent same-run V7.4 control."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report",type=Path)
    args=ap.parse_args()
    report=json.loads(args.report.read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("profile")!="camera_v75" or report.get("control_profile")!="edge_v74":
        ap.error("Expected complete V7.5 same-run V7.4 report")
    scenes=report["scenes"]
    if not scenes:
        ap.error("No scenes")
    regressions=[]; elapsed=0.; accepted=full=sampled=total_frames=0
    pairs=(("v75_base_all_f1_2","source_all_f1_2px"),("v75_base_all_f1_4","source_all_f1_4px"),
           ("v75_base_silhouette_f1_2","silhouette_f1_2px"),("v75_base_silhouette_f1_4","silhouette_f1_4px"),
           ("v75_base_routed","primary_routed"),("v75_base_closed_routed","primary_closed_routed"))
    def fmt(v): return "n/a" if v is None else f"{v:.4f}"
    for s in scenes:
        with (args.report.parent/s["directory"]/"frames.csv").open(encoding="utf-8",newline="") as f:
            frames=list(csv.DictReader(f))
        if len(frames)!=s["frames"] or [int(r["frame"]) for r in frames]!=list(range(s["frames"])):
            ap.error("Incomplete frame table: "+s["directory"])
        total_frames+=len(frames)
        for r in frames:
            failures=[new for old,new in pairs if r[old] and (not r[new] or float(r[new])+1e-9<float(r[old]))]
            for k in ("thin","particle"):
                if int(r[k+"_matched"])+int(r[k+"_shared"])<int(r["v75_base_"+k+"_matches"]):
                    failures.append(k)
            if int(r["blank_with_boundary"])>int(r["v75_base_blank"]): failures.append("blank")
            if int(r["v75_base_gate"]) and r["primary_quality_passed"]!="True": failures.append("gate")
            if failures: regressions.append((s["start"],r["frame"],failures))
        if s["camera_changes"]>s["baseline_camera_changes"]:
            regressions.append((s["start"],"camera_cuts",[]))
        elapsed+=s["planning_seconds"]+s["detail_seconds"]+s["camera_trial_seconds"]
        accepted+=s["camera_accepted"]; full+=s["v75_full_trials"]; sampled+=s["camera_trials"]
        print(f"{s['start']:6g}s | F1@2px {fmt(s['v75_base_all_f1_2'])} -> {fmt(s['source_all_f1_2px'])} | "
              f"F1@4px {fmt(s['v75_base_all_f1_4'])} -> {fmt(s['source_all_f1_4px'])} | "
              f"camera sample/full/accepted {s['camera_trials']}/{s['v75_full_trials']}/{s['camera_accepted']} | "
              f"cuts {s['baseline_camera_changes']} -> {s['camera_changes']} | "
              f"camera seconds {s['camera_trial_seconds']:.2f}")
    def total(k): return sum(s[k] for s in scenes)
    def avg(k):
        vals=[s[k] for s in scenes if s[k] is not None]
        return mean(vals) if vals else None
    def ratio(a,b): return a/b if b else None
    metrics=[
        ("F1@2px",avg("v75_base_all_f1_2"),avg("source_all_f1_2px"),.72),
        ("F1@4px",avg("v75_base_all_f1_4"),avg("source_all_f1_4px"),.88),
        ("particles",ratio(total("v75_base_particle_matches"),total("particle_targets")),ratio(total("particle_matched")+total("particle_shared"),total("particle_targets")),.90),
        ("thin",ratio(total("v75_base_thin_matches"),total("thin_targets")),ratio(total("thin_matched")+total("thin_shared"),total("thin_targets")),.80),
        ("primary complete",ratio(total("v75_base_complete"),total_frames),ratio(total("primary_complete_frames"),total_frames),.70),
        ("closed",ratio(total("v75_base_closed_routed"),total("primary_closed_required")),ratio(total("primary_closed_routed"),total("primary_closed_required")),.90),
    ]
    for name,a,b,target in metrics:
        print(f"{name}: {fmt(a)} -> {fmt(b)} | stretch >= {target:.2f} | {'MET' if b is not None and b>=target else 'NOT MET'}")
    print(f"Planning + details + camera trials: {elapsed:.2f}s | stretch <= 600s | {'MET' if elapsed<=600 else 'NOT MET'}")
    print(f"Camera samples/full/accepted: {sampled}/{full}/{accepted}")
    print(f"REGRESSED FRAMES OR CUT CHECKS: {len(regressions)}")
    for item in regressions[:20]: print(" ",item)
    print("QUALITY:", "REVIEW REQUIRED" if regressions else "PROVISIONAL PASS (same-run V7.4)")
    print("CAMERA SEARCH:", "VERIFIED METRIC GAINS" if accepted else "BASELINE RETAINED")
    print("Inspect source-aligned motion; no perceptual guarantee.")
    if regressions: raise SystemExit(2)


if __name__=="__main__":
    main()
