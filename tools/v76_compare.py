"""Compare full V7.5 and V7.6 runs on matching scenes and exact source frames."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def load(root):
    report=json.loads((root/"report.json").read_text(encoding="utf-8"))
    if not report.get("complete"):
        raise ValueError(f"Incomplete report: {root}")
    scenes={}
    for scene in report["scenes"]:
        start=float(scene["start"])
        if start in scenes:
            raise ValueError(f"Duplicate scene {start}")
        with (root/scene["directory"]/"frames.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=scene["frames"] or [int(r["frame"]) for r in rows]!=list(range(len(rows))):
            raise ValueError(f"Missing or unordered frames: {root} {start}")
        scenes[start]=(scene,rows)
    return report,scenes


def number(row,key):
    v=row[key]
    if v in ("",None):
        return None
    n=float(v)
    if not math.isfinite(n):
        raise ValueError(f"Nonfinite {key}")
    return n


def delta_metric(old,new,key):
    pairs=[(number(a,key),number(b,key)) for a,b in zip(old,new)]
    # Both blank = no target and no drawn pixels. Skip equal blank pairs.
    # If only one is blank, the other emitted spurious pixels on that reference.
    pairs=[(1. if a is None else a,1. if b is None else b)
           for a,b in pairs if a is not None or b is not None]
    if not pairs:
        return dict(before=None,after=None,delta=None,improved=0,regressed=0,unchanged=0,frames=0)
    ds=[b-a for a,b in pairs]
    return dict(before=mean(a for a,_ in pairs),after=mean(b for _,b in pairs),
                delta=mean(ds),improved=sum(d>1e-9 for d in ds),
                regressed=sum(d< -1e-9 for d in ds),
                unchanged=sum(abs(d)<=1e-9 for d in ds),frames=len(ds))


def compare(before,after):
    old,baselines=load(before); new,candidates=load(after)
    if old.get("profile")!="geometry_v75" or new.get("profile")!="topology_v76":
        raise ValueError("Expected full geometry_v75 baseline and topology_v76 candidate")
    for k in ("source_sha256","graph_sha256","fps","duration","max_thin","max_particles",
              "stroke_budget","geometry_contours","geometry_budget","geometry_thin","thin_budget",
              "recovery_budget","edge_contours","edge_budget","edge_thin","edge_thin_budget",
              "guard_slack","feature_top","camera_settings","distance_only","edge_camera_probe"):
        if k not in old or k not in new or old[k]!=new[k]:
            raise ValueError(f"Benchmark mismatch: {k}")
    if not candidates or not set(candidates)<=set(baselines):
        raise ValueError("Candidate scenes must be a nonempty subset of baseline")
    metrics=("source_all_f1_2px","source_all_f1_4px","silhouette_f1_2px",
             "silhouette_f1_4px","thin_f1_4px","particle_f1_4px")
    result=[]; all_old=[]; all_new=[]
    def frame_complete(rows):
        return sum(int(r["primary_contours"])>0 and
                   int(r["primary_routed"])==int(r["primary_contours"]) for r in rows)
    for start,(s,rows) in sorted(candidates.items()):
        b,base=baselines[start]
        if len(base)!=len(rows):
            raise ValueError(f"Different frame counts at {start}")
        for x,y in zip(base,rows):
            if (abs(float(x["timestamp"])-float(y["timestamp"]))>1e-8 or
                    int(x["reference_pixels"])!=int(y["reference_pixels"])):
                raise ValueError(f"Source mismatch at {start} frame {x['frame']}")
        all_old.extend(base); all_new.extend(rows)
        result.append(dict(start=start,frames=len(rows),
                           planning_before=b["planning_seconds"],planning_after=s["planning_seconds"],
                           processing_before=sum(b[k] for k in ("extraction_seconds","planning_seconds","detail_seconds","render_seconds","edge_camera_probe_seconds")),
                           processing_after=sum(s[k] for k in ("extraction_seconds","planning_seconds","detail_seconds","render_seconds","edge_camera_probe_seconds")),
                           complete_before=frame_complete(base),complete_after=frame_complete(rows),
                           metrics={k:delta_metric(base,rows,k) for k in metrics}))
    def total(k,rows): return sum(int(r[k]) for r in rows)
    return dict(frames=len(all_new),scenes=result,
                setup_before=old["setup_seconds"],setup_after=new["setup_seconds"],
                planning_before=sum(s["planning_before"] for s in result),
                planning_after=sum(s["planning_after"] for s in result),
                processing_before=sum(s["processing_before"] for s in result),
                processing_after=sum(s["processing_after"] for s in result),
                complete_before=frame_complete(all_old),complete_after=frame_complete(all_new),
                closed_before=total("primary_closed_routed",all_old),
                closed_after=total("primary_closed_routed",all_new),
                closed_required_before=total("primary_closed_required",all_old),
                closed_required_after=total("primary_closed_required",all_new),
                blank_before=total("blank_with_boundary",all_old),blank_after=total("blank_with_boundary",all_new),
                guard_regressed_same_camera=total("v76_guard_regressed",all_new),
                metrics={k:delta_metric(all_old,all_new,k) for k in metrics})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=compare(args.baseline,args.candidate)
    payload=json.dumps(result,indent=2,allow_nan=False)
    print(payload)
    path=args.output or args.candidate/"comparison_v75_v76.json"
    path.write_text(payload,encoding="utf-8")


if __name__=="__main__":
    main()
