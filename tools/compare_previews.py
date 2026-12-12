"""Compare aligned rendered previews and source frames without re-routing."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import cv2
import numpy as np


def read_run(path):
    with (path/"frames.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No frames in {path}")
    with (path/"timing.json").open(encoding="utf-8") as f:
        timing=json.load(f)
    return rows,timing


def stat(rows,key):
    values=[float(r[key]) for r in rows if r.get(key,"") not in ("",None)]
    return mean(values) if values else None


def active(rows):
    return [r for r in rows if r.get("blank","False").lower()!="true"]


def summarize(rows,timing):
    a=active(rows)
    return {
        "frames":len(rows),
        "nonblank_frames":len(a),
        "coverage":stat(a,"coverage"),
        "precision":stat(a,"precision"),
        "route_breaks":stat(a,"route_breaks"),
        "missing_contour_fraction":stat(a,"missing_contour_fraction"),
        "edge_retention":stat(a,"edge_retention"),
        "length_km":stat(a,"length_km"),
        "closed_completed":sum(int(r.get("closed_completed",0)) for r in a),
        "closed_contours":sum(int(r.get("closed_contours",0)) for r in a),
        "render_seconds":timing.get("render_seconds"),
        "total_seconds":timing.get("total_seconds"),
        "shape_accepted":timing.get("shape_accepted",0),
        "approx_reused":timing.get("approx_reused",0),
    }


def frame(cap,index):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,index):
        raise ValueError(f"Cannot seek to frame {index}")
    ok,img=cap.read()
    if not ok:
        raise ValueError(f"Cannot read frame {index}")
    return img


def tile(img,w,h,label):
    out=np.full((h,w,3),24,dtype=np.uint8)
    ih,iw=img.shape[:2]
    ratio=min(w/iw,(h-30)/ih)
    nw,nh=max(1,round(iw*ratio)),max(1,round(ih*ratio))
    x,y=(w-nw)//2,30+(h-30-nh)//2
    out[y:y+nh,x:x+nw]=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_AREA)
    cv2.putText(out,label,(12,21),cv2.FONT_HERSHEY_SIMPLEX,.56,(230,230,230),1,cv2.LINE_AA)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("output/benchmarks/v53"))
    p.add_argument("--frames",type=int,default=8)
    args=p.parse_args()
    if args.frames<1 or args.frames>24:
        p.error("--frames must be 1-24")
    a,ta=read_run(args.baseline)
    b,tb=read_run(args.candidate)
    if len(a)!=len(b) or any(x["frame"]!=y["frame"] or abs(float(x["timestamp"])-float(y["timestamp"]))>1e-6
                             for x,y in zip(a,b)):
        raise ValueError("Run timestamps differ; use identical source, start, duration and FPS")
    same=sum(x.get("canvas_id")==y.get("canvas_id") for x,y in zip(a,b))
    report={"baseline":summarize(a,ta),"candidate":summarize(b,tb),
            "same_canvas_frames":same,
            "note":"Retention excludes rows without previous routes; scene resets can change the sample set. Compare visual frames too."}
    print(json.dumps(report,indent=2))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    caps=[cv2.VideoCapture(str(path)) for path in (args.source,args.baseline/"preview.mp4",args.candidate/"preview.mp4")]
    try:
        if not all(c.isOpened() for c in caps):
            raise ValueError("Cannot open source or preview video")
        fps=caps[0].get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps<=0:
            raise ValueError("Invalid source FPS")
        # Evenly spaced samples plus the worst candidate coverage frames.
        indices=set(np.linspace(0,len(a)-1,min(args.frames,len(a)),dtype=int).tolist())
        poor=sorted((i for i,r in enumerate(b) if r.get("blank","False").lower()!="true"),
                    key=lambda i:float(b[i]["coverage"]))[:min(3,args.frames)]
        indices.update(poor)
        for i in sorted(indices):
            ts=float(a[i]["timestamp"])
            source=frame(caps[0],min(int(ts*fps),int(caps[0].get(cv2.CAP_PROP_FRAME_COUNT))-1))
            old,new=frame(caps[1],i),frame(caps[2],i)
            panels=[tile(source,480,380,f"Source | {ts:.3f}s"),
                    tile(old,640,380,f"Fast | coverage {float(a[i]['coverage'])*100:.1f}% | breaks {a[i]['route_breaks']}"),
                    tile(new,640,380,f"Candidate | coverage {float(b[i]['coverage'])*100:.1f}% | breaks {b[i]['route_breaks']}")]
            dest=args.output/f"frame_{i:05d}.png"
            if not cv2.imwrite(str(dest),np.hstack(panels)):
                raise RuntimeError(f"Cannot save {dest}")
    finally:
        for c in caps:
            c.release()


if __name__=="__main__":
    main()
