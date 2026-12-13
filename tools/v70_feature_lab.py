"""V7.0 multi-scene extraction diagnostics (no map or routing required)."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from v70_features import (WIDTH, HEIGHT, source_mask, extract, legacy_features,
                          target_raster, reference_boundary, agreement)

COLORS = {"silhouette": (255, 178, 96), "thin": (100, 230, 110),
          "particle": (65, 175, 255)}


def draw_targets(features):
    canvas=np.full((HEIGHT,WIDTH,3), (18,21,24), np.uint8)
    for f in features:
        p=np.rint(f.points).astype(np.int32)
        color=COLORS[f.kind]
        if len(p)==1:
            cv2.circle(canvas, tuple(p[0]), 1, color, -1)
        elif len(p)>1:
            cv2.polylines(canvas,[p],f.closed,color,1,cv2.LINE_AA)
    return canvas


def panel(mask, old, new, sec):
    source=cv2.cvtColor(mask*255, cv2.COLOR_GRAY2BGR)
    result=np.hstack([source,draw_targets(old),draw_targets(new)])
    result=cv2.copyMakeBorder(result,36,36,0,0,cv2.BORDER_CONSTANT,value=(21,24,27))
    for i,label in enumerate(("SOURCE  |  %.2f s"%sec,"V6.7  |  legacy targets",
                              "V7.0  |  adaptive targets")):
        cv2.putText(result,label,(i*WIDTH+12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,
                    (225,225,225),1,cv2.LINE_AA)
    cv2.putText(result,"Extraction only - not road routes",(12,HEIGHT+60),
                cv2.FONT_HERSHEY_SIMPLEX,.5,(190,190,190),1,cv2.LINE_AA)
    for x,kind in zip((2*WIDTH+12,2*WIDTH+172,2*WIDTH+300),COLORS):
        cv2.putText(result,kind,(x,HEIGHT+60),cv2.FONT_HERSHEY_SIMPLEX,.5,
                    COLORS[kind],1,cv2.LINE_AA)
    return result


def read_scene(cap,start,duration,fps):
    source_fps=float(cap.get(cv2.CAP_PROP_FPS))
    if source_fps<=0 or not np.isfinite(source_fps):
        raise ValueError("invalid source FPS")
    first=round(start*source_fps)
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
        raise RuntimeError("source seek failed")
    next_index=first
    frame=None
    for i in range(round(duration*fps)):
        sec=start+i/fps
        want=round(sec*source_fps)
        while next_index<=want:
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError(f"source ended at {sec:.3f}s")
            next_index+=1
        yield sec,frame


def average(rows,key):
    values=[r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def run_scene(cap,args,start,directory):
    directory.mkdir(parents=True,exist_ok=True)
    rows=[]
    temp=directory/"comparison.partial.mp4"
    preview=directory/"comparison.mp4"
    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*"mp4v"),
                           args.fps,(WIDTH*3,HEIGHT+72))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("could not open MP4 writer")
    start_time=perf_counter()
    try:
        for i,(sec,frame) in enumerate(read_scene(cap,start,args.duration,args.fps)):
            mask=source_mask(frame,args.threshold)
            old=legacy_features(mask)
            new,counts=extract(mask,args.min_pixels,args.particle_pixels,args.thin_width)
            ref=reference_boundary(mask)
            row={"frame":i,"source_time":sec,**counts,
                 "legacy_features":len(old),"adaptive_features":len(new),
                 "source_foreground_pixels":int(mask.sum())}
            for kind in COLORS:
                row[kind+"_targets"]=sum(f.kind==kind for f in new)
            for name,features in (("legacy",old),("adaptive",new)):
                raster=target_raster(features)
                for tol in (1,2,4):
                    score=agreement(ref,raster,tol)
                    for k in ("coverage","precision","f1"):
                        row[f"{name}_{k}_{tol}px"]=score[k]
                row[name+"_target_pixels"]=int(raster.sum())
            rows.append(row)
            view=panel(mask,old,new,sec)
            writer.write(view)
            if i in (0,round(args.duration*args.fps)//2,round(args.duration*args.fps)-1):
                if not cv2.imwrite(str(directory/f"frame_{i:04d}.png"),view):
                    raise RuntimeError("comparison image write failed")
    finally:
        writer.release()
    if not rows:
        raise RuntimeError("empty scene")
    # Validate the written preview before publishing.
    check=cv2.VideoCapture(str(temp))
    try:
        if not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT))!=len(rows):
            raise RuntimeError("preview frame count mismatch")
    finally:
        check.release()
    temp.replace(preview)
    with (directory/"frames.csv").open("w",newline="",encoding="utf-8") as f:
        writer_csv=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    summary={"start":start,"frames":len(rows),
             "legacy_blank_with_source":sum(r["legacy_target_pixels"]==0 and r["source_foreground_pixels"]>0 for r in rows),
             "adaptive_blank_with_source":sum(r["adaptive_target_pixels"]==0 and r["source_foreground_pixels"]>0 for r in rows),
             "elapsed_seconds":perf_counter()-start_time,"directory":directory.name}
    # A blank all-white frame has foreground but no internal contour: use the
    # shared boundary agreement to distinguish meaningful source targets.
    summary["legacy_blank_with_boundary"]=sum(r["legacy_target_pixels"]==0 and r["legacy_coverage_2px"]==0 for r in rows)
    summary["adaptive_blank_with_boundary"]=sum(r["adaptive_target_pixels"]==0 and r["adaptive_coverage_2px"]==0 for r in rows)
    for k in ("source_components","dropped_components","dropped_pixels","silhouette_targets",
              "thin_targets","particle_targets","legacy_features","adaptive_features"):
        summary[k]=sum(r[k] for r in rows)
    for k in rows[0]:
        if k.endswith(("1px","2px","4px")):
            summary[k]=average(rows,k)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video",required=True,type=Path)
    p.add_argument("--starts",nargs="+",type=float,default=[5,25,60,120,180])
    p.add_argument("--duration",type=float,default=2)
    p.add_argument("--fps",type=int,default=24)
    p.add_argument("--threshold",type=int,default=128)
    p.add_argument("--min-pixels",type=int,default=3)
    p.add_argument("--particle-pixels",type=int,default=65)
    p.add_argument("--thin-width",type=float,default=4.)
    p.add_argument("--output",type=Path,default=Path("output/v70_features"))
    args=p.parse_args()
    if (args.fps<=0 or not np.isfinite(args.duration) or args.duration<=0
        or round(args.duration*args.fps)<1 or any(not np.isfinite(s) or s<0 for s in args.starts)
        or not 1<=args.threshold<=255 or args.min_pixels<1
        or args.particle_pixels<args.min_pixels or not np.isfinite(args.thin_width)
        or args.thin_width<=0):
        p.error("invalid time, FPS or feature threshold")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("output directory is not empty; choose a new --output")
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        cap.release()
        raise SystemExit("cannot open source video")
    args.output.mkdir(parents=True,exist_ok=True)
    scenes=[]
    try:
        for i,start in enumerate(args.starts):
            directory=args.output/f"scene_{i+1:02d}_{start:g}s"
            summary=run_scene(cap,args,start,directory)
            scenes.append(summary)
            print(f"[{start:g}s] {summary['frames']} frames | "
                  f"F1@2px legacy={summary['legacy_f1_2px']} adaptive={summary['adaptive_f1_2px']} | "
                  f"particles={summary['particle_targets']} thin={summary['thin_targets']} | "
                  f"{summary['elapsed_seconds']:.2f}s",flush=True)
    finally:
        cap.release()
    report={"complete":True,"stage":"extraction_only","video":str(args.video),
            "duration":args.duration,"fps":args.fps,"threshold":args.threshold,
            "min_pixels":args.min_pixels,"particle_pixels":args.particle_pixels,
            "thin_width":args.thin_width,"scenes":scenes}
    (args.output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    with (args.output/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(scenes[0]))
        w.writeheader()
        w.writerows(scenes)
    print("[DONE] Extraction only; no real-road route quality claim.",flush=True)


if __name__=="__main__":
    main()
