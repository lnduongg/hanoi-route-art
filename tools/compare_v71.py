"""Compare aligned V7.1 and V6.7 feature-lab reports using a shared source boundary."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def load(root, profile):
    report=json.loads((root/"report.json").read_text(encoding="utf-8"))
    if not report.get("complete") or report.get("stage")!="real_road_feature_routing" or report.get("profile")!=profile:
        raise ValueError(f"{root}: incomplete or incorrect benchmark profile")
    return report


def rows(root,scene):
    with (root/scene["directory"]/"frames.csv").open(encoding="utf-8",newline="") as f:
        data=list(csv.DictReader(f))
    if len(data)!=scene["frames"] or [int(r["frame"]) for r in data]!=list(range(len(data))):
        raise ValueError("Incomplete or unordered frame CSV")
    return data


def value(x):
    return None if x in ("",None) else float(x)


def fmt(x):
    return "n/a" if x is None else f"{x:.4f}"


def compare(broot,croot,regression=.02):
    base=load(broot,"legacy_v67")
    cand=load(croot,"adaptive_v71")
    for key in ("source_sha256","graph_sha256","fps","duration","camera_settings"):
        if key not in base or base[key]!=cand.get(key):
            raise ValueError("Mismatched benchmark input/settings: "+key)
    bs={s["start"]:s for s in base["scenes"]}
    cs={s["start"]:s for s in cand["scenes"]}
    if not bs or bs.keys()!=cs.keys() or len(bs)!=len(base["scenes"]) or len(cs)!=len(cand["scenes"]):
        raise ValueError("Different or duplicate scene starts")
    out=[]
    for start in sorted(bs):
        b,c=bs[start],cs[start]
        br,cr=rows(broot,b),rows(croot,c)
        if len(br)!=len(cr):
            raise ValueError("Different frame counts")
        for x,y in zip(br,cr):
            if (x["frame"]!=y["frame"] or abs(float(x["timestamp"])-float(y["timestamp"]))>1e-7
                    or int(x["reference_pixels"])!=int(y["reference_pixels"])):
                raise ValueError("Source frame alignment mismatch")
        def avg(rr,key):
            vv=[value(r[key]) for r in rr]
            vv=[v for v in vv if v is not None]
            return mean(vv) if vv else None
        m={"start":start,"frames":len(br)}
        for k in ("source_all_f1_2px","source_all_f1_4px","source_all_f1_6px",
                  "source_all_coverage_4px","source_all_precision_4px","silhouette_f1_4px"):
            a,d=avg(br,k),avg(cr,k)
            m[k]={"baseline":a,"candidate":d,"delta":None if a is None or d is None else d-a}
        for k in ("blank_with_boundary","planning_seconds","detail_seconds","primary_failed_frames","camera_changes"):
            m[k]={"baseline":b[k],"candidate":c[k]}
        m["candidate_thin"]={k:c["thin_"+k] for k in ("targets","matched","shared","unmatched","conflict","budget_skipped")}
        m["candidate_particles"]={k:c["particle_"+k] for k in ("targets","matched","shared","unmatched","conflict","budget_skipped")}
        m["candidate_particle_f1_4px"]=c["particle_f1_4px"]
        m["candidate_thin_f1_4px"]=c["thin_f1_4px"]
        pairs=[(value(x["source_all_f1_4px"]),value(y["source_all_f1_4px"])) for x,y in zip(br,cr)]
        m["regressed_frames_4px"]=sum(a is not None and d is not None and d<a-regression for a,d in pairs)
        m["baseline_blank_frames_recovered"]=sum(int(x["blank_with_boundary"])==1 and int(y["blank_with_boundary"])==0 for x,y in zip(br,cr))
        m["new_blank_frames"]=sum(int(x["blank_with_boundary"])==0 and int(y["blank_with_boundary"])==1 for x,y in zip(br,cr))
        delta=m["source_all_f1_4px"]["delta"]
        sd=m["silhouette_f1_4px"]["delta"]
        m["review_required"]=bool((delta is not None and delta<-regression) or (sd is not None and sd<-regression) or m["new_blank_frames"])
        out.append(m)
        print(f"{start:6g}s | all F1@4px {fmt(m['source_all_f1_4px']['baseline'])} -> {fmt(m['source_all_f1_4px']['candidate'])} | "
              f"silhouette {fmt(m['silhouette_f1_4px']['baseline'])} -> {fmt(m['silhouette_f1_4px']['candidate'])} | "
              f"blank {b['blank_with_boundary']} -> {c['blank_with_boundary']} | "
              f"particles {c['particle_matched']} new + {c['particle_shared']} shared / {c['particle_targets']} | "
              f"review={m['review_required']}")
    result={"stage":"real_road_comparison","provisional_scene_regression_tolerance":regression,
            "review_required":any(s["review_required"] for s in out),"scenes":out}
    print("REVIEW REQUIRED" if result["review_required"] else "PROVISIONAL SCENE CHECK PASS")
    print("A pass does not establish visual motion fidelity. Inspect both previews and per-frame regressions.")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",required=True,type=Path)
    p.add_argument("--candidate",required=True,type=Path)
    p.add_argument("--max-regression",type=float,default=.02)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if not math.isfinite(a.max_regression) or not 0<=a.max_regression<=1:
        p.error("Invalid regression threshold")
    result=compare(a.baseline,a.candidate,a.max_regression)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
