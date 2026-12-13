"""V6.9: resumable multi-scene benchmark and measured profile selection.

Run from the repository root. Existing engines and input files are read-only.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ENGINES = {"v66": "v66_fast.py", "v67": "v67_quality.py"}
QUALITY = ("coverage", "precision", "fine_f1")
EPS = 1e-8
ARTIFACTS = ("frames.csv", "metrics.json", "plan.json", "preview.mp4")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def number(row, name):
    value = float(row[name])
    if not math.isfinite(value):
        raise ValueError("Nonfinite metric: " + name)
    return value


def truth(value):
    if str(value).lower() not in ("true", "false"):
        raise ValueError("Invalid boolean")
    return str(value).lower() == "true"


def camera_signature(plan, count):
    signature = []
    cursor = 0
    for block in plan:
        lo, hi = block["start_frame"], block["end_frame"]
        camera = tuple(block["camera"])
        if lo != cursor or not lo < hi <= count or len(camera) != 4 or not all(
                math.isfinite(float(v)) for v in camera):
            raise ValueError("Invalid camera plan")
        signature.extend([(block["region"], camera)] * (hi - lo))
        cursor = hi
    if cursor != count:
        raise ValueError("Incomplete camera plan")
    return signature


def read_result(directory, start, count, fps):
    directory = Path(directory)
    with (directory / "frames.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    metrics = read_json(directory / "metrics.json")
    cameras = camera_signature(read_json(directory / "plan.json"), count)
    if len(rows) != count or metrics["frames"] != count:
        raise ValueError("Unexpected frame count")
    for i, row in enumerate(rows):
        if (int(row["frame"]) != i or abs(number(row, "timestamp") - (start + i / fps)) > 1e-6
                or row["region"] != cameras[i][0]):
            raise ValueError("Frame index, timestamp or camera mismatch")
        for k in QUALITY:
            if not 0 <= number(row, k) <= 1 + EPS:
                raise ValueError("Invalid quality metric")
        if not 0 <= int(row["routed"]) <= int(row["contours"]):
            raise ValueError("Invalid contour count")
        if not 0 <= int(row["closed_routed"]) <= int(row["closed_required"]) <= int(row["contours"]):
            raise ValueError("Invalid closure count")
        if not 0 <= number(row, "repeated_m") <= number(row, "length_m") + EPS:
            raise ValueError("Invalid road length")
        if row["edge_jaccard"] and not 0 <= number(row, "edge_jaccard") <= 1 + EPS:
            raise ValueError("Invalid temporal metric")
        truth(row["quality_passed"])
    valid = [r for r in rows if int(r["contours"])]
    expected = dict(nonblank=len(valid),
                    complete_frames=sum(int(r["routed"]) == int(r["contours"]) for r in valid),
                    failed_frames=sum(not truth(r["quality_passed"]) for r in valid),
                    missing_frames=sum(number(r, "length_m") == 0 for r in valid),
                    closed_required=sum(int(r["closed_required"]) for r in rows),
                    closed_routed=sum(int(r["closed_routed"]) for r in rows))
    for k, v in expected.items():
        if metrics[k] != v:
            raise ValueError("Summary mismatch: " + k)
    for k in QUALITY:
        expected_mean = mean(number(r, k) for r in valid) if valid else None
        if expected_mean is None:
            if metrics[k] is not None:
                raise ValueError("Blank scene summary mismatch")
        elif abs(number(metrics, k) - expected_mean) > EPS:
            raise ValueError("Summary mismatch: " + k)
    for k in ("length_m", "repeated_m"):
        if not math.isclose(number(metrics, k), sum(number(r, k) for r in rows),
                            rel_tol=1e-9, abs_tol=EPS):
            raise ValueError("Summary mismatch: " + k)
    for k in ("planning_seconds", "setup_seconds", "render_seconds"):
        if number(metrics, k) < 0:
            raise ValueError("Invalid runtime")
    jaccards = [number(r, "edge_jaccard") for r in rows if r["edge_jaccard"]]
    metrics["edge_jaccard_mean"] = mean(jaccards) if jaccards else None
    metrics["repeat_ratio"] = metrics["repeated_m"] / max(metrics["length_m"], EPS)
    return metrics, rows, cameras


def compare_profiles(fast, quality):
    """Choose a measured profile, never infer quality from road density."""
    fm, fr, fc = fast
    qm, qr, qc = quality
    if len(fr) != len(qr):
        raise ValueError("Different frame counts")
    if any(abs(number(a, "timestamp") - number(b, "timestamp")) > 1e-6
           or any(int(a[k]) != int(b[k]) for k in ("contours", "closed_required"))
           for a, b in zip(fr, qr)):
        raise ValueError("Source frames are not aligned")
    regressions = []
    quality_regressions = []
    for i, (a, b) in enumerate(zip(fr, qr)):
        if not int(a["contours"]):
            continue
        fields = (*QUALITY, "routed", "closed_routed")
        lost = [k for k in fields if number(a, k) + EPS < number(b, k)]
        if truth(b["quality_passed"]) and not truth(a["quality_passed"]):
            lost.append("quality_gate")
        if lost:
            regressions.append({"frame": i, "metrics": lost})
        lost_q = [k for k in fields if number(b, k) + EPS < number(a, k)]
        if truth(a["quality_passed"]) and not truth(b["quality_passed"]):
            lost_q.append("quality_gate")
        if lost_q:
            quality_regressions.append({"frame": i, "metrics": lost_q})
    def gates(m):
        return m["failed_frames"] == 0 and m["missing_frames"] == 0
    same_camera = fc == qc
    same_temporal = ((fm["edge_jaccard_mean"] is None and qm["edge_jaccard_mean"] is None)
                     or (fm["edge_jaccard_mean"] is not None and qm["edge_jaccard_mean"] is not None
                         and fm["edge_jaccard_mean"] + EPS >= qm["edge_jaccard_mean"]))
    fast_safe = (gates(fm) and same_camera and same_temporal and not regressions
                 and fm["repeat_ratio"] <= qm["repeat_ratio"] + EPS)
    selected = "v66" if fast_safe and fm["planning_seconds"] < qm["planning_seconds"] else "v67"
    chosen = fm if selected == "v66" else qm
    incomplete = chosen["nonblank"] - chosen["complete_frames"]
    closure_gap = chosen["closed_required"] - chosen["closed_routed"]
    # A quality gate is not the same as a complete, production-ready sequence.
    status = "PASS" if gates(chosen) and not incomplete and not closure_gap else "REVIEW"
    if not same_camera or quality_regressions:
        status = "REVIEW"
    return dict(selected=selected, status=status, identical_camera=same_camera,
                fast_safe=fast_safe, fast_regressions=regressions,
                quality_regressions=quality_regressions, incomplete_frames=incomplete,
                unclosed_contours=closure_gap, fast=fm, quality=qm,
                planning_ratio=fm["planning_seconds"] / max(qm["planning_seconds"], EPS))


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count < 1:
            raise ValueError("Cannot read video: " + str(path))
        return fps, count
    finally:
        cap.release()


def verify_video(path, count, fps):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 1e-3:
            raise ValueError("Invalid preview FPS")
        for i in range(count):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (720, 1280):
                raise ValueError("Invalid preview frame " + str(i))
        if cap.read()[0]:
            raise ValueError("Extra preview frames")
    finally:
        cap.release()


def fingerprint(args):
    import cv2
    from importlib.metadata import version, PackageNotFoundError
    files = {"graph": digest(args.graph), "video": digest(args.video)}
    if args.boundaries:
        files["boundaries"] = digest(args.boundaries)
    code = {p.name: digest(p) for p in sorted((ROOT / "tools").glob("v*.py"))}
    for name in ("pyproject.toml", "uv.lock"):
        p = ROOT / name
        if p.is_file():
            code[name] = digest(p)
    deps = {}
    for name in ("numpy", "scipy", "networkx", "shapely", "pyproj", "pillow",
                 "matplotlib", "geopandas"):
        try:
            deps[name] = version(name)
        except PackageNotFoundError:
            deps[name] = None
    return dict(schema=1, inputs=files, code=code, dependencies=deps,
                python=sys.version, opencv=cv2.__version__)


def artifact_hashes(directory):
    return {name: digest(directory / name) for name in ARTIFACTS}


def run_profile(args, directory, profile, start, count, identity):
    directory = Path(directory)
    signature = dict(identity=identity, profile=profile, start=start,
                     count=count, fps=args.fps, block_seconds=args.block_seconds)
    if not args.force and directory.is_dir():
        try:
            record = read_json(directory / "checkpoint.json")
            if record["signature"] == signature and record["artifacts"] == artifact_hashes(directory):
                result = read_result(directory, start, count, args.fps)
                verify_video(directory / "preview.mp4", count, args.fps)
                print("[CACHE]", directory, flush=True)
                return result
        except (OSError, ValueError, KeyError, TypeError):
            print("[CACHE INVALID]", directory, flush=True)
    directory.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=profile + "_partial_", dir=directory.parent))
    command = [sys.executable, str(ROOT / "tools" / ENGINES[profile]),
               "--graph", str(args.graph), "--video", str(args.video),
               "--start", str(start), "--duration", str(count / args.fps),
               "--fps", str(args.fps), "--block-seconds", str(args.block_seconds),
               "--output", str(work)]
    if args.boundaries:
        command += ["--boundaries", str(args.boundaries)]
    print("[RUN]", profile, start, "seconds", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    result = read_result(work, start, count, args.fps)
    verify_video(work / "preview.mp4", count, args.fps)
    atomic_json(work / "checkpoint.json", dict(signature=signature, artifacts=artifact_hashes(work)))
    if directory.exists():
        # Preserve stale output until a valid replacement is available.
        archive = Path(tempfile.mkdtemp(prefix=profile + "_old_", dir=directory.parent))
        archive.rmdir()
        os.replace(directory, archive)
    os.replace(work, directory)
    return result


def comparison_video(source, directory, rows, fps, selected):
    """Source / V6.6 / V6.7, silent, with the original frames time-aligned."""
    import cv2
    import numpy as np
    paths = [source, directory / "v66" / "preview.mp4", directory / "v67" / "preview.mp4"]
    caps = [cv2.VideoCapture(str(p)) for p in paths]
    temp = directory / "comparison.partial.mp4"
    output = directory / "comparison.mp4"
    writer = None
    try:
        sfps = caps[0].get(cv2.CAP_PROP_FPS)
        if not all(c.isOpened() for c in caps) or sfps <= 0:
            raise ValueError("Cannot open comparison inputs")
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 400))
        if not writer.isOpened():
            raise RuntimeError("Cannot open comparison writer")
        for row in rows:
            sec = number(row, "timestamp")
            caps[0].set(cv2.CAP_PROP_POS_FRAMES, round(sec * sfps))
            canvas = np.full((400, 1920, 3), 19, dtype=np.uint8)
            for i, (cap, name) in enumerate(zip(caps, ("Source", "V6.6", "V6.7"))):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Comparison decode failed at " + str(sec))
                h, w = frame.shape[:2]
                scale = min(640 / w, 360 / h)
                nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
                x, y = i * 640 + (640 - nw) // 2, 40 + (360 - nh) // 2
                canvas[y:y+nh, x:x+nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                label = name + (" / selected" if name.lower().replace(".", "") == selected else "")
                cv2.putText(canvas, label, (i * 640 + 12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (225, 225, 225), 1, cv2.LINE_AA)
            writer.write(canvas)
        writer.release()
        writer = None
        os.replace(temp, output)
    finally:
        if writer is not None:
            writer.release()
        for cap in caps:
            cap.release()
        temp.unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--boundaries", type=Path)
    ap.add_argument("--starts", nargs="+", type=float, default=[5, 25, 60, 120, 180])
    ap.add_argument("--duration", type=float, default=2)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--block-seconds", type=float, default=2)
    ap.add_argument("--output", type=Path, default=Path("output/v69_benchmark"))
    ap.add_argument("--force", action="store_true", help="Recompute completed profiles")
    ap.add_argument("--no-comparison", action="store_true")
    args = ap.parse_args(argv)
    if (not 1 <= args.fps <= 60 or not math.isfinite(args.duration) or args.duration <= 0
            or not math.isfinite(args.block_seconds) or args.block_seconds < .5
            or any(not math.isfinite(s) or s < 0 for s in args.starts)):
        ap.error("Invalid time or FPS settings")
    args.graph = args.graph.resolve()
    args.video = args.video.resolve()
    args.output = args.output.resolve()
    default = ROOT / "data/boundaries/hanoi_legacy_districts_2020.geojson"
    args.boundaries = args.boundaries.resolve() if args.boundaries else (default if default.is_file() else None)
    source_fps, source_count = video_info(args.video)
    count = round(args.duration * args.fps)
    if count < 1:
        ap.error("Duration produces no frames")
    starts = sorted(set(args.starts))
    if any(s + count / args.fps > source_count / source_fps + 1e-5
           or round((s + (count - 1) / args.fps) * source_fps) >= source_count for s in starts):
        ap.error("A scene exceeds the source video")
    identity = fingerprint(args)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    # No aggregate PASS is published until every requested scene has been evaluated.
    atomic_json(args.output / "report.json", dict(complete=False, requested=starts, scenes=[]))
    (args.output / "summary.csv").unlink(missing_ok=True)
    for index, start in enumerate(starts):
        key = hashlib.sha256(repr((start, count, args.fps)).encode()).hexdigest()[:10]
        directory = args.output / ("scene_" + key)
        fast = run_profile(args, directory / "v66", "v66", start, count, identity)
        quality = run_profile(args, directory / "v67", "v67", start, count, identity)
        result = compare_profiles(fast, quality)
        result.update(start=start, duration=count / args.fps, frames=count, directory=directory.name,
                      selected_preview=str(Path(directory.name) / result["selected"] / "preview.mp4"))
        if not args.no_comparison:
            comparison_video(args.video, directory, quality[1], args.fps, result["selected"])
        atomic_json(directory / "selection.json", result)
        results.append(result)
        atomic_json(args.output / "report.json", dict(complete=index == len(starts)-1,
                    requested=starts, scenes=results))
        print("[SCENE]", start, result["selected"], result["status"], flush=True)
    columns = ["start", "duration", "frames", "selected", "status", "identical_camera",
               "fast_safe", "incomplete_frames", "unclosed_contours", "planning_ratio",
               "v66_coverage", "v67_coverage", "v66_precision", "v67_precision",
               "v66_fine_f1", "v67_fine_f1", "v66_planning_seconds", "v67_planning_seconds",
               "selected_preview"]
    tmp = args.output / "summary.csv.tmp"
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for result in results:
            row = dict(result)
            for profile, name in (("v66", "fast"), ("v67", "quality")):
                for k in (*QUALITY, "planning_seconds"):
                    row[profile + "_" + k] = result[name][k]
            w.writerow(row)
    os.replace(tmp, args.output / "summary.csv")
    print("[DONE]", args.output, flush=True)
    print("Measured profile selection only; both engines were benchmarked. "
          "Independent scenes reset camera, temporal state and area history.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
