"""Check V7.2 against the same-run V7.1 control, optionally an external V7.1 report."""
import argparse
import csv
import json
from pathlib import Path

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rows(root,scene):
    with (root/scene["directory"]/"frames.csv").open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

def number(v):
    return None if v is None or v=="" else float(v)

def equal(a,b):
    return a is None and b is None or a is not None and b is not None and abs(a-b)<=1e-8

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result",type=Path,help="V7.2 output directory")
    ap.add_argument("--baseline",type=Path,help="Optional independent V7.1 output directory")
    args=ap.parse_args()
    report=read(args.result/"report.json")
    if not report["complete"] or report["profile"]!="adaptive_v72":
        ap.error("Expected complete V7.2 output")
    baseline=None
    if args.baseline:
        baseline=read(args.baseline/"report.json")
        if baseline["profile"]!="adaptive_v71" or not baseline["complete"]:
            ap.error("Expected complete V7.1 output")
        for k in ("source_sha256","graph_sha256","fps","duration","camera_settings",
                  "max_thin","max_particles","stroke_budget"):
            if report[k]!=baseline[k]:
                ap.error("Incompatible reports: "+k)
        previous={s["start"]:s for s in baseline["scenes"]}
    problems=[]
    for s in report["scenes"]:
        current=rows(args.result,s)
        if len(current)!=s["frames"] or [int(r["frame"]) for r in current]!=list(range(s["frames"])):
            problems.append((s["start"],"frame count/order"))
            continue
        old=None
        if baseline:
            if s["start"] not in previous:
                problems.append((s["start"],"missing independent scene"))
                continue
            old=rows(args.baseline,previous[s["start"]])
            if len(old)!=len(current):
                problems.append((s["start"],"independent frame count"))
                continue
        bad=[]
        for i,r in enumerate(current):
            a,b=number(r["v71_all_f1_4"]),number(r["source_all_f1_4px"])
            x,y=number(r["v71_silhouette_f1_4"]),number(r["silhouette_f1_4px"])
            def worse(a,b):
                return (a is None and b is not None or
                        a is not None and (b is None or b+1e-9<a))
            if (worse(a,b) or worse(x,y) or int(r["blank_with_boundary"])>int(r["v71_blank"])
                or any(int(r[k+"_matched"])+int(r[k+"_shared"])<int(r["v71_"+k+"_matches"])
                       for k in ("particle","thin"))):
                bad.append(i)
            if old and (not equal(a,number(old[i]["source_all_f1_4px"])) or
                        not equal(x,number(old[i]["silhouette_f1_4px"])) or
                        not equal(number(r["timestamp"]),number(old[i]["timestamp"]))):
                problems.append((s["start"],f"independent control differs at frame {i}"))
        if bad:
            problems.append((s["start"],"regressed frames "+str(bad)))
        def fmt(v):
            return "n/a" if v is None else f"{v:.4f}"
        p=s["particle_matched"]+s["particle_shared"]
        t=s["thin_matched"]+s["thin_shared"]
        print(f"{s['start']:g}s | F1@4px {fmt(s['v71_source_all_f1_4px'])} -> "
              f"{fmt(s['source_all_f1_4px'])} | particles {p}/{s['particle_targets']} | "
              f"thin {t}/{s['thin_targets']} | recovered {s['recovery_kept']} | "
              f"tracked {s['tracked_particles_kept']} | camera {s['camera_accepted']}/{s['camera_trials']} | "
              f"regressed {len(bad)} | planning {s['planning_seconds']:.2f}s + "
              f"details {s['detail_seconds']:.2f}s + camera trials {s['camera_trial_seconds']:.2f}s")
    if problems:
        print("QUALITY: REVIEW REQUIRED",problems)
        raise SystemExit(2)
    print("QUALITY: PROVISIONAL PASS (same-run control)")
    print("Inspect source-aligned motion; guard metrics do not prove perceptual fidelity.")

if __name__=="__main__":
    main()
