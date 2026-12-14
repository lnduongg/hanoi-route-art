"""Resumable production mode for V7.9.1, using the same benchmark solver."""
import hashlib
import json
import math
import shutil
import subprocess
from copy import copy
from pathlib import Path

import cv2
from v76_feature_lab import open_writer,sha256_file


def write_json(path,value):
    tmp=path.with_suffix(path.suffix+".partial")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def video_ok(path,n,fps):
    if not path.is_file(): return False
    cap=cv2.VideoCapture(str(path))
    try:
        return (cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n
                and abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.05)
    finally:
        cap.release()


def last_state(folder,n):
    with (folder/"routes.jsonl").open(encoding="utf-8") as f:
        last=None; count=0
        for line in f:
            row=json.loads(line)
            if row["frame"]!=count: raise ValueError("Checkpoint route order mismatch")
            last=row; count+=1
    if count!=n or last is None: raise ValueError("Checkpoint route count mismatch")
    camera=tuple(last["camera"])
    if len(camera)!=4 or not all(map(math.isfinite,camera)) or camera[2]<=0:
        raise ValueError("Checkpoint camera invalid")
    edges={(min(a,b),max(a,b)) for c in last["chains"] for a,b in zip(c,c[1:])}
    return camera,edges


def abandon(path):
    i=1
    while True:
        dst=path.with_name(path.name+f".abandoned{i}")
        if not dst.exists():
            path.rename(dst); return
        i+=1


def stitch(root,parts,source,fps,n):
    """Prefer stream-copy video plus source audio; portable silent fallback."""
    final=root/"bad_apple_hanoi.mp4"; tmp=root/"bad_apple_hanoi.partial.mp4"
    tmp.unlink(missing_ok=True)
    exe=shutil.which("ffmpeg")
    if exe:
        concat=root/"concat.txt"
        concat.write_text("".join("file '"+p.relative_to(root).as_posix()+"'\n" for p in parts),encoding="utf-8")
        base=[exe,"-hide_banner","-loglevel","error","-y","-f","concat","-safe","0","-i",str(concat)]
        variants=[
            (base+["-i",str(source.resolve()),"-map","0:v:0","-map","1:a:0?","-c:v","copy",
                   "-c:a","aac","-t",f"{n/fps:.9f}",str(tmp)],"source_audio_if_present"),
            (base+["-map","0:v:0","-c:v","copy","-an",str(tmp)],"video_only"),
        ]
        for command,mode in variants:
            try:
                subprocess.run(command,check=True)
                if video_ok(tmp,n,fps):
                    tmp.replace(final); return final,mode
            except (OSError,subprocess.CalledProcessError):
                pass
            tmp.unlink(missing_ok=True)
    w=open_writer(tmp,fps,(1280,720)); written=0
    try:
        for path in parts:
            cap=cv2.VideoCapture(str(path))
            try:
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    if frame.shape[:2]!=(720,1280): raise RuntimeError("Chunk resolution mismatch")
                    w.write(frame); written+=1
            finally:
                cap.release()
    finally:
        w.release()
    if written!=n or not video_ok(tmp,n,fps):
        raise RuntimeError("Final stitch frame count mismatch")
    tmp.replace(final)
    return final,"video_only"


def render_full(args,cap,total,roads,renderer,hashes,run_scene,setup,poi_source,poi_count):
    root=args.output.resolve()
    source_fps=float(cap.get(cv2.CAP_PROP_FPS))
    source_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n=math.floor(total*args.fps+1e-8)
    while n>0 and round((n-1)*source_fps/args.fps)>=source_frames: n-=1
    if n<=0: raise ValueError("Empty video")
    step=max(1,round(args.chunk_seconds*args.fps))
    signature=dict(profile="long_route_v791_full",source_sha256=hashes[0],graph_sha256=hashes[1],
                   frames=n,fps=args.fps,chunk_frames=step,block_seconds=args.block_seconds,
                   scales_km=args.scales_km,angles=args.angles,top=args.top,probes=args.probes,
                   max_routes=args.max_routes,corridor=args.corridor,anchor_step=args.anchor_step,
                   lookahead=args.lookahead,camera_slack=args.camera_slack,
                   reuse_min_f1=args.reuse_min_f1,reuse_min_f4=args.reuse_min_f4,
                   graph_pois=args.graph_pois,poi_source=poi_source,poi_count=poi_count,
                   poi_sha256=sha256_file(args.poi_csv) if args.poi_csv else None)
    signature["code_sha256"]={name:sha256_file(Path(__file__).with_name(name)) for name in (
        "v791_full.py","v791_long_lab.py","v791_routes.py","v791_navigation.py",
        "v77_direct.py","v63_global.py","v71_features_routing.py","v70_features.py")}
    stamp=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    manifest_path=root/"manifest.json"
    if manifest_path.exists():
        if not args.resume: raise ValueError("Use --full --resume for this output")
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("signature")!=signature or manifest.get("stamp")!=stamp:
            raise ValueError("Checkpoint input, settings, or code changed; use a new output folder")
    else:
        if any(root.iterdir()): raise ValueError("No valid manifest in existing output folder")
        manifest=dict(signature=signature,stamp=stamp,complete=False,chunks=[])
        write_json(manifest_path,manifest)
    if manifest.get("complete") and video_ok(root/"bad_apple_hanoi.mp4",n,args.fps):
        print("[DONE] Full video already exists",root/"bad_apple_hanoi.mp4",flush=True); return
    scenes=[]; parts=[]; camera=None; edges=set()
    for index,start in enumerate(range(0,n,step),1):
        count=min(step,n-start)
        folder=root/f"chunk_{index:04d}"; stage=root/f"chunk_{index:04d}.partial"
        if folder.exists():
            saved=json.loads((folder/"chunk_report.json").read_text(encoding="utf-8"))
            if (saved.get("stamp")!=stamp or saved.get("start_index")!=start
                    or saved["summary"]["frames"]!=count
                    or not video_ok(folder/"preview.mp4",count,args.fps)):
                raise ValueError(f"Invalid checkpoint {folder}; inspect before retrying")
            summary=saved["summary"]
            print(f"[RESUME] chunk {index} {start+count}/{n} frames",flush=True)
        else:
            if stage.exists(): abandon(stage)
            options=copy(args); options.duration=count/args.fps
            summary=run_scene(options,cap,total,start/args.fps,stage,roads,renderer,camera,edges)
            summary["directory"]=folder.name
            write_json(stage/"chunk_report.json",dict(stamp=stamp,start_index=start,summary=summary))
            stage.rename(folder)
        camera,edges=last_state(folder,count)
        scenes.append(summary); parts.append(folder/"preview.mp4")
        manifest.update(complete=False,chunks=scenes,completed_frames=start+count)
        write_json(manifest_path,manifest)
    final,audio=stitch(root,parts,args.video,args.fps,n)
    report=dict(complete=True,profile="long_route_v791_full",frames=n,fps=args.fps,
                source_sha256=hashes[0],graph_sha256=hashes[1],setup_seconds=setup,
                processing_seconds=sum(s["total_seconds"] for s in scenes),
                invalid_routes=sum(s["invalid_routes"] for s in scenes),
                blank_with_boundary=sum(s["blank_with_boundary"] for s in scenes),
                output=final.name,audio=audio,chunks=scenes)
    write_json(root/"report.json",report)
    manifest.update(complete=True,output=final.name,audio=audio)
    write_json(manifest_path,manifest)
    print("[DONE] Full render:",final,flush=True)
