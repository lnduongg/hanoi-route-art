"""Integrated district comparison, segment planning and preview video."""
import argparse
import csv
from dataclasses import dataclass, field
from collections import OrderedDict
import json
import math
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from PIL import Image, ImageDraw
from .config import OUTPUT_DIR, MASK_WIDTH, MASK_HEIGHT, CRS, load_preset
from .contour_engine import extract_visible_contours, visible_path_to_world
from .district_engine import DISTRICTS, load_districts, build_district, SOURCE_ID
from .map_layers import style_for, draw_background, draw_route, font
from .panel_renderer import compose
from .quality import quality, select_sequence
from .viewport import pad_bounds


@dataclass
class Project:
    districts: object
    contexts: list
    style: dict
    debug: bool
    failures: dict
    map_edges: object = None
    water: object = None
    cache_stamp: str | None = None
    backgrounds: object = field(default_factory=OrderedDict)
    minimaps: object = field(default_factory=OrderedDict)
    map_cache: str = 'off'


def _prepare_uncached(args):
    import geopandas as gpd
    from .map_engine import load_map, road_edges
    graph,city,_ = load_map(load_preset("full_hanoi"))
    if city is None:
        raise ValueError("Full Hanoi boundary cache is required; restore hanoi_full_walk_boundary.geojson")
    districts = load_districts(city,args.boundary_source)
    edges = road_edges(graph)
    style,water = prepare_layers(args)
    contexts,failures = [],{}
    wanted = set(args.districts or DISTRICTS)
    for row in districts.itertuples():
        if row.district_id not in wanted:
            continue
        try:
            district = build_district(row,graph,edges)
            if getattr(args,'engine','v2')=='v2':
                district.background = draw_background(edges,districts,pad_bounds(district.bounds),style,water)
            contexts.append(district)
        except ValueError as exc:
            failures[row.district_id] = str(exc)
            print(f"[WARNING] {row.district_id}: {exc}",flush=True)
    if not contexts:
        raise RuntimeError("No district has a usable connected graph and canvas")
    print(f"[DISTRICT] Ready: {len(contexts)}/{len(wanted)}; failed: {len(failures)}",flush=True)
    from .background_cache import fingerprint
    stamp = fingerprint(args.water) if getattr(args,"engine","v2") in ("v3","v4","v5") else None
    return Project(districts,contexts,style,args.style=="debug",failures,edges,water,stamp)


def prepare_layers(args):
    import geopandas as gpd
    style = style_for(args.style,no_road_labels=args.no_road_labels,no_boundaries=args.no_boundaries)
    water = None
    if args.water is not None:
        water = gpd.read_file(args.water).to_crs(CRS)
        if not water.geometry.is_valid.all():
            raise ValueError("Invalid water geometry")
    else:
        print("[MAP] No water polygon file supplied; water layer disabled",flush=True)
    return style,water


def prepare(args):
    if getattr(args,'engine',None)=='v5' and args.routing_profile in ('v52','v53') and not getattr(args,'no_map_cache',False):
        from .prepared_cache import load_or_prepare
        return load_or_prepare(args,_prepare_uncached)
    return _prepare_uncached(args)


def pixel_contours(frame,invert=False):
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) if frame.ndim==3 else frame
    h,w = gray.shape
    if invert:
        gray = 255-gray
    scale = min(MASK_WIDTH/w,MASK_HEIGHT/h)
    nw,nh = max(1,int(w*scale)),max(1,int(h*scale))
    x,y = (MASK_WIDTH-nw)//2,(MASK_HEIGHT-nh)//2
    resized = cv2.resize(gray,(nw,nh),interpolation=cv2.INTER_NEAREST)
    mask = np.zeros((MASK_HEIGHT,MASK_WIDTH),dtype=bool)
    mask[y:y+nh,x:x+nw] = resized>=128
    return extract_visible_contours(mask,(x,y,nw,nh))[0]


def evaluate(district,contours,previous=None,planning=False,routing_profile='quality',contour_cache=None):
    targets = [(visible_path_to_world(p,closed,district.bounds,(MASK_HEIGHT,MASK_WIDTH)),closed)
               for p,closed in contours]
    if getattr(district,"engine",None) in ("v4","v5"):
        from .camera import rotate_points, camera_quality
        from .global_routing import choose_global, missing_length
        angle = district.angle
        targets = [(rotate_points(p,district.bounds,angle),closed) for p,closed in targets]
        diagnostics = {}
        if district.engine=="v5":
            from .v5_engine import choose_v5
            result,diagnostics = choose_v5(district.router,targets,district.bounds,previous,angle,
                                           fast=planning,profile=routing_profile,contour_cache=contour_cache)
        else:
            result = choose_global(district.router,targets,district.bounds,previous,angle)
        metrics = camera_quality(targets,result,district.bounds,angle)
        metrics.update(diagnostics)
        total,missing = missing_length(targets,result,district.bounds)
        metrics.update(target_length_km=total/1000,missing_contour_km=missing/1000,
                       missing_contour_fraction=missing/total if total else 0.,
                       camera_angle_deg=angle)
        return targets,result,metrics
    if hasattr(district,"canvas_id"):
        from .adaptive import choose_route
        result = choose_route(district.router,targets,district.bounds,previous)
    else:
        result = district.router.route_paths(targets)
    return targets,result,quality(targets,result,district.bounds)


def render_frame(project,district,evaluation,time=0.,duration=None,history=()):
    targets,result,metrics = evaluation
    from .background_cache import get_background
    from .camera import rotate_evaluation
    draw_targets,draw_result = rotate_evaluation(targets,result,district.bounds,getattr(district,"angle",0))
    map_image = draw_route(get_background(project,district),draw_result,draw_targets,pad_bounds(district.bounds),
                           project.style,project.debug)
    locator = None
    if getattr(district,"engine",None)=="v5":
        from .panel_renderer import minimap
        key = (district.key,tuple(sorted(set(history))))
        if key not in project.minimaps:
            project.minimaps[key] = minimap(project.districts,district.key,history)
        project.minimaps.move_to_end(key)
        while len(project.minimaps)>24:
            project.minimaps.popitem(last=False)
        locator = project.minimaps[key]
    return compose(map_image,district,result,metrics,project.districts,
                   time=time,duration=duration,history=history,locator=locator)


def write_comparison(project, evaluations, directory, time=0.,duration=None):
    directory.mkdir(parents=True,exist_ok=True)
    rows,thumbs = [],[]
    for district, evaluation in zip(project.contexts,evaluations):
        _,result,metrics = evaluation
        row = {"district_id":district.key,"name":district.name,
               **metrics,"length_km":result.length/1000,"gaps":result.gaps,
               "segments":result.segments}
        if hasattr(district,"canvas_id"):
            row.update(canvas_id=district.canvas_id,canvas_width_km=(district.bounds[1]-district.bounds[0])/1000)
        rows.append(row)
        image = render_frame(project,district,evaluation,time,duration)
        image.save(directory/f"{district.key}.png")
        thumb = image.resize((480,270),Image.Resampling.LANCZOS)
        thumbs.append((row,thumb))
    ranked = sorted(rows,key=lambda row:-row["score"])
    with (directory/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(ranked)
    thumbs.sort(key=lambda item:-item[0]["score"])
    cols = min(3,len(thumbs))
    sheet = Image.new("RGB",(cols*480,math.ceil(len(thumbs)/cols)*300),"#101820")
    draw = ImageDraw.Draw(sheet)
    for i,(row,thumb) in enumerate(thumbs):
        x,y = i%cols*480,i//cols*300
        draw.text((x+8,y+4),f"{row['name']}  |  {row['score']:.1f}/100",
                  font=font(17,True),fill="#DCE6EE")
        sheet.paste(thumb,(x,y+30))
    sheet.save(directory/"comparison.png")
    (directory/"failures.json").write_text(json.dumps(project.failures,ensure_ascii=False,indent=2),
                                            encoding="utf-8")
    print(f"[COMPARE] Saved {directory/'comparison.png'} and scores.csv",flush=True)
    for row in ranked:
        print(f"[SCORE] {row['name']}: {row['score']:.1f} / 100",flush=True)


def compare_command(args):
    validate_engine_options(args)
    start = perf_counter()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    image = cv2.imdecode(np.fromfile(args.input,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Cannot read input image")
    project = prepare(args)
    contours = pixel_contours(image,args.invert)
    if args.engine in ("v3","v4","v5"):
        from .adaptive_pipeline import compare_adaptive
        project,evaluations = compare_adaptive(project,contours,args)
    else:
        evaluations = [evaluate(d,contours) for d in project.contexts]
    suffix = f"_{args.routing_profile}" if args.engine=="v5" else ""
    directory = OUTPUT_DIR/"districts"/f"{args.input.stem}_{args.style}_{args.engine}{suffix}"
    write_comparison(project,evaluations,directory)
    print(f"[DONE] Comparison in {perf_counter()-start:.1f}s",flush=True)


def read_video_frame(cap,index):
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
    ok,frame = cap.read()
    if not ok:
        raise RuntimeError(f"Cannot decode video frame {index}")
    return frame


def run_command(args):
    validate_engine_options(args)
    start_time = perf_counter()
    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    if args.switch_penalty is None:
        args.switch_penalty = 7. if args.engine=="v5" else 12.
    if args.audio:
        import shutil
        if not shutil.which("ffmpeg"):
            raise RuntimeError("--audio requires ffmpeg on PATH; omit --audio for silent preview")
    values = [args.start,args.duration,args.block_seconds,args.switch_penalty]
    if args.fps is not None:
        values.append(args.fps)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Preview options must be finite")
    if args.start<0 or args.duration<0 or (args.fps is not None and not 0<args.fps<=60) or args.block_seconds<=0 or args.switch_penalty<0:
        raise ValueError("Invalid preview interval, FPS, block or switching penalty")
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    temporary = None
    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open video")
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        source_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(source_fps) or source_fps<=0 or source_count<=0:
            raise ValueError("Video FPS/frame count unavailable")
        if args.fps is None:
            args.fps = min(60.,source_fps)
        duration = source_count/source_fps
        seconds = duration-args.start if args.duration==0 else min(args.duration,duration-args.start)
        count = int(math.floor(seconds*args.fps+1e-9))
        if count<1:
            raise ValueError("Preview range has no output frames")
        block_size = max(1,int(round(args.block_seconds*args.fps)))
        blocks = [(a,min(a+block_size,count)) for a in range(0,count,block_size)]
        project = prepare(args)
        prepared_at = perf_counter()
        suffix = f"_{args.routing_profile}" if args.engine=="v5" else ""
        directory = OUTPUT_DIR/"districts"/f"{args.video.stem}_{args.start:g}s_{count}f_{args.fps:g}fps_{args.style}_{args.engine}{suffix}"
        directory.mkdir(parents=True,exist_ok=True)
        def source_index(output_index):
            return min(source_count-1,int((args.start+output_index/args.fps)*source_fps))
        if args.engine in ("v3","v4","v5"):
            from .adaptive_pipeline import plan_adaptive
            def read_contours(index):
                return pixel_contours(read_video_frame(cap,source_index(index)),args.invert)
            if args.engine=="v5":
                from functools import lru_cache
                read_contours = lru_cache(maxsize=32)(read_contours)
            plan,planned_contexts,sample_rows = plan_adaptive(project,blocks,read_contours,args,directory,duration)
        else:
            sample_rows,scores = [],[]
            print(f"[PLAN] {len(blocks)} blocks, {len(project.contexts)} districts, {count} output frames",flush=True)
            for block,(a,b) in enumerate(blocks):
                sample_indices = sorted({a,b-1})
                sample_scores = []
                for sample_index in sample_indices:
                    timestamp = args.start+sample_index/args.fps
                    frame = read_video_frame(cap,source_index(sample_index))
                    contours = pixel_contours(frame,args.invert)
                    evaluations = [evaluate(d,contours) for d in project.contexts]
                    sample_scores.append([ev[2]["score"] for ev in evaluations])
                    for district,ev in zip(project.contexts,evaluations):
                        sample_rows.append({"block":block,"timestamp":timestamp,"district_id":district.key,**ev[2]})
                    if block==0 and sample_index==sample_indices[0]:
                        write_comparison(project,evaluations,directory/"first_frame",timestamp,duration)
                arr = np.asarray(sample_scores)
                scores.append((.65*arr.mean(axis=0)+.35*arr.min(axis=0)).tolist())
                print(f"[PLAN] Block {block+1}/{len(blocks)} scored",flush=True)
            chosen = select_sequence(scores,args.switch_penalty)
            keys = [d.key for d in project.contexts]
            plan = []
            for i,((a,b),j) in enumerate(zip(blocks,chosen)):
                plan.append({"start_frame":a,"end_frame_exclusive":b,
                             "start_seconds":args.start+a/args.fps,"end_seconds":args.start+b/args.fps,
                             "district_id":keys[j],"name":project.contexts[j].name,
                             "score":scores[i][j],"candidate_scores":dict(zip(keys,scores[i]))})
            planned_contexts = [project.contexts[j] for j in chosen]
        with (directory/"samples.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer_csv = csv.DictWriter(f,fieldnames=list(sample_rows[0]))
            writer_csv.writeheader()
            writer_csv.writerows(sample_rows)
        (directory/"plan.json").write_text(json.dumps({
            "boundary_source":SOURCE_ID,"source_fps":source_fps,"preview_fps":args.fps,
            "switch_penalty":args.switch_penalty,"engine":args.engine,"blocks":plan,"failed_districts":project.failures,
            "routing_profile":args.routing_profile if args.engine=="v5" else None,
            "planning_samples":args.samples,"candidate_canvases":args.canvases,
            "shortlist":args.shortlist,"no_rotation":args.no_rotation
        },ensure_ascii=False,indent=2),encoding="utf-8")
        print(f"[PLAN] Saved {directory/'plan.json'}",flush=True)
        planned_at = perf_counter()
        profile = dict(decode_seconds=0.,routing_seconds=0.,draw_seconds=0.,
                       encode_seconds=0.,audio_seconds=0.,reused_frames=0,scene_resets=0,
                       contours_reused=0,wide_retries=0,approx_reused=0,repaired_intervals=0,
                       shape_accepted=0)
        def save_timing(render_seconds):
            (directory/"timing.json").write_text(json.dumps({
                "engine":args.engine,"routing_profile":args.routing_profile if args.engine=="v5" else None,
                "map_cache":project.map_cache,
                "setup_seconds":prepared_at-start_time,
                "planning_seconds":planned_at-prepared_at,"render_seconds":render_seconds,
                "total_seconds":perf_counter()-start_time,"planned_frames":count,
                "rendered_frames":count if render_seconds is not None else 0,
                **(profile if args.engine=="v5" else {})
            },indent=2),encoding="utf-8")
        if args.plan_only:
            save_timing(None)
            return
        temporary = directory/"preview.tmp.mp4"
        destination = directory/"preview.mp4"
        temporary.unlink(missing_ok=True)
        writer = cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*"mp4v"),args.fps,(1920,1080))
        if not writer.isOpened():
            raise RuntimeError("MP4 video writer unavailable; comparison and plan were saved")
        history = []
        frame_rows = []
        decoded_index = -1
        decoded = None
        previous = None
        previous_camera = None
        last_contours,last_signature,last_evaluation = None,None,None
        contour_cache = {}
        from .adaptive import edge_key, overlap
        from .v5_engine import contour_change, contour_signature
        for block,((a,b),district) in enumerate(zip(blocks,planned_contexts)):
            camera = getattr(district,"canvas_id",district.key)
            if camera != previous_camera:
                previous = None
                last_signature,last_evaluation = None,None
                contour_cache.clear()
                if args.engine=="v5" and args.routing_profile in ("v52","v53"):
                    last_contours = None
            previous_camera = camera
            if not history or history[-1]!=district.name:
                history.append(district.name)
            print(f"[VIDEO] Block {block+1}/{len(blocks)}: {district.name} ({camera})",flush=True)
            for index in range(a,b):
                timestamp = args.start+index/args.fps
                phase = perf_counter()
                wanted = source_index(index)
                if decoded_index < 0 or wanted < decoded_index or wanted-decoded_index>8:
                    decoded = read_video_frame(cap,wanted)
                    decoded_index = wanted
                while decoded_index<wanted:
                    ok,decoded = cap.read()
                    if not ok:
                        raise RuntimeError(f"Cannot decode video frame {decoded_index+1}")
                    decoded_index += 1
                contours = pixel_contours(decoded,args.invert)
                profile["decode_seconds"] += perf_counter()-phase
                phase = perf_counter()
                change,reused = None,False
                if args.engine=="v5":
                    if last_contours is not None:
                        change = contour_change(last_contours,contours)
                        reset = change>=.65
                        if args.routing_profile in ("v52","v53"):
                            from .v52_engine import scene_reset
                            reset = scene_reset(last_contours,contours,change)
                        if reset:
                            previous = None
                            last_signature,last_evaluation = None,None
                            contour_cache.clear()
                            profile["scene_resets"] += 1
                    signature = contour_signature(contours)
                    if last_evaluation is not None and signature==last_signature:
                        t,r,m = last_evaluation
                        fresh = dict(m,contours_reused=len(t),wide_retries=0)
                        if args.routing_profile in ("v52","v53"):
                            fresh.update(approx_reused=0,repaired_intervals=0)
                        if args.routing_profile=="v53":
                            fresh["shape_accepted"] = 0
                        evaluation = (t,r,fresh)
                        reused = True
                        profile["reused_frames"] += 1
                    else:
                        evaluation = evaluate(district,contours,previous,
                                              routing_profile=args.routing_profile,
                                              contour_cache=contour_cache if args.routing_profile!="quality" else None)
                        profile["contours_reused"] += evaluation[2]["contours_reused"]
                        profile["wide_retries"] += evaluation[2]["wide_retries"]
                        profile["approx_reused"] += evaluation[2].get("approx_reused",0)
                        profile["repaired_intervals"] += evaluation[2].get("repaired_intervals",0)
                        profile["shape_accepted"] += evaluation[2].get("shape_accepted",0)
                    last_contours,last_signature,last_evaluation = contours,signature,evaluation
                else:
                    evaluation = evaluate(district,contours,previous)
                profile["routing_seconds"] += perf_counter()-phase
                _,result,metrics = evaluation
                row = {"frame":index,"timestamp":timestamp,"district_id":district.key,
                       **metrics,"length_km":result.length/1000,
                       "gaps":result.gaps,"segments":result.segments}
                if args.engine in ("v3","v4","v5"):
                    row.update(canvas_id=camera,edge_retention=(
                        overlap(result,{edge_key(line) for line in previous.lines})
                        if previous is not None and result.lines and previous.lines else None))
                    previous = result
                if args.engine=="v5":
                    row.update(source_change=change,route_reused=reused)
                frame_rows.append(row)
                phase = perf_counter()
                image = render_frame(project,district,evaluation,timestamp,duration,history)
                profile["draw_seconds"] += perf_counter()-phase
                phase = perf_counter()
                writer.write(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR))
                profile["encode_seconds"] += perf_counter()-phase
                if index%max(1,int(args.fps))==0:
                    print(f"[VIDEO] {index+1}/{count}, score {evaluation[2]['score']:.1f}",flush=True)
        writer.release()
        writer = None
        if not temporary.is_file() or temporary.stat().st_size==0:
            raise RuntimeError("Preview output missing")
        # Check that the completed container is decodable before publication.
        check = cv2.VideoCapture(str(temporary))
        try:
            ok,_ = check.read()
            actual = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
            if not ok or actual!=count:
                raise RuntimeError(f"Incomplete preview: {actual}/{count} frames")
        finally:
            check.release()
        with (directory/"frames.csv").open("w",encoding="utf-8-sig",newline="") as f:
            frame_csv = csv.DictWriter(f,fieldnames=list(frame_rows[0]))
            frame_csv.writeheader()
            frame_csv.writerows(frame_rows)
        temporary.replace(destination)
        temporary = None
        render_seconds = perf_counter()-planned_at
        save_timing(render_seconds)
        print(f"[DONE] Silent preview: {destination} ({perf_counter()-start_time:.1f}s)",flush=True)
        if args.audio:
            from .video_audio import mux_audio
            phase = perf_counter()
            audio_path = mux_audio(destination,args.video,args.start,count/args.fps)
            profile["audio_seconds"] = perf_counter()-phase
            save_timing(render_seconds)
            print(f"[DONE] Audio preview: {audio_path}",flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_engine_options(args):
    if args.routing_profile in ("v52","v53") and args.engine!="v5":
        raise ValueError("V5.2/V5.3 require --engine v5")
    if not 1<=args.canvases<=60 or not 0<=args.shortlist<=5 or not 1<=args.samples<=9:
        raise ValueError("Canvas count must be 1-60, shortlist 0-5, samples 1-9")


def add_district_commands(sub):
    root = sub.add_parser("district",help="historical district routing and previews")
    actions = root.add_subparsers(dest="district_action",required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--style",choices=("cinematic","debug"),default="cinematic")
    common.add_argument("--districts",nargs="+",choices=tuple(DISTRICTS),help="optional subset for testing")
    common.add_argument("--boundary-source",type=Path,help="local full-resolution geoBoundaries VNM ADM2 2020 GeoJSON")
    common.add_argument("--water",type=Path,help="optional real water polygon GeoJSON with CRS")
    common.add_argument("--no-road-labels",action="store_true")
    common.add_argument("--no-boundaries",action="store_true",help="hide main map boundaries, not panel locator")
    common.add_argument("--invert",action="store_true")
    common.add_argument("--engine",choices=("v2","v3","v4","v5"),default="v3")
    common.add_argument("--routing-profile",choices=("fast","balanced","quality","v52","v53"),default="balanced",
                        help="V5 only: fast, balanced, quality, v52, or v53 (Fast-first shape quality)")
    common.add_argument("--no-map-cache",action="store_true",help="V5.2/V5.3: bypass prepared graph cache")
    common.add_argument("--canvases",type=int,default=20,help="Candidate cameras per district (maximum)")
    common.add_argument("--shortlist",type=int,default=1,help="V3 extra candidates per district beyond the fixed camera")
    common.add_argument("--samples",type=int,default=3,help="V3/V4 sample frames per block")
    common.add_argument("--no-rotation",action="store_true",help="V4/V5: search north-up cameras only")
    compare = actions.add_parser("compare",parents=[common],help="render and rank one image in every district")
    compare.add_argument("--input",type=Path,required=True)
    compare.set_defaults(handler=compare_command)
    run = actions.add_parser("run",parents=[common],help="compare, plan and render a silent video preview")
    run.add_argument("--video",type=Path,required=True)
    run.add_argument("--start",type=float,default=0.)
    run.add_argument("--duration",type=float,default=12.,help="seconds; 0 means all remaining video")
    run.add_argument("--fps",type=float,default=None,help="output FPS; defaults to source FPS (max 60)")
    run.add_argument("--block-seconds",type=float,default=4.)
    run.add_argument("--switch-penalty",type=float,default=None,help="default: V5 7, earlier engines 12")
    run.add_argument("--audio",action="store_true",help="mux source audio with ffmpeg; retain silent preview too")
    run.add_argument("--plan-only",action="store_true",help="score blocks and save plan without video")
    run.add_argument("--skip-comparison",action="store_true",help="V3/V4/V5: skip first-frame images, still score all selected districts")
    run.set_defaults(handler=run_command)
