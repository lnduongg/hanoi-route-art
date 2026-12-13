"""Offline unit tests for V6.9 orchestration and selection."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import v69_benchmark as v69


def result(coverage=.95, precision=.90, fine=.80, routed=1, gate=True,
           planning=1., camera=(0., 0., 1000., 0.), temporal=.20,
           repeat=10., contours=1):
    row = dict(frame=0, timestamp=25., region="Full Hanoi",
               coverage=coverage, precision=precision, fine_f1=fine,
               contours=contours, routed=routed, closed_required=contours,
               closed_routed=routed, length_m=100. if contours else 0.,
               repeated_m=repeat if contours else 0., edge_jaccard="",
               quality_passed=str(gate))
    m = dict(frames=1, nonblank=int(bool(contours)),
             complete_frames=int(bool(contours) and contours == routed),
             failed_frames=int(bool(contours) and not gate), missing_frames=0,
             closed_required=contours, closed_routed=routed,
             length_m=row["length_m"], repeated_m=row["repeated_m"],
             repeat_ratio=repeat/100 if contours else 0.,
             edge_jaccard_mean=temporal, planning_seconds=planning,
             setup_seconds=1., render_seconds=.1)
    m.update({k: row[k] if contours else None for k in v69.QUALITY})
    return m, [row], [("Full Hanoi", camera)]


def write_fixture(directory, data):
    m, rows, cameras = data
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"frames.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory/"metrics.json").write_text(json.dumps(m), encoding="utf8")
    (directory/"plan.json").write_text(json.dumps([
        dict(start_frame=0, end_frame=len(rows), region=cameras[0][0],
             camera=cameras[0][1])]), encoding="utf8")
    (directory/"preview.mp4").write_bytes(b"fixture; video decoder mocked")


class SelectionTests(unittest.TestCase):
    def test_fast_identical_quality(self):
        r = v69.compare_profiles(result(planning=1), result(planning=2))
        self.assertEqual((r["selected"], r["status"]), ("v66", "PASS"))

    def test_fine_loss_even_with_faster_run(self):
        r = v69.compare_profiles(result(fine=.79), result(planning=3))
        self.assertEqual(r["selected"], "v67")
        self.assertEqual(r["fast_regressions"], [{"frame": 0, "metrics": ["fine_f1"]}])

    def test_camera_change_not_comparable(self):
        r = v69.compare_profiles(result(), result(camera=(1., 0., 1000., 0.)))
        self.assertEqual((r["selected"], r["status"]), ("v67", "REVIEW"))

    def test_gate_does_not_mean_complete(self):
        r = v69.compare_profiles(result(routed=0), result(routed=0))
        self.assertEqual(r["status"], "REVIEW")
        self.assertEqual(r["incomplete_frames"], 1)

    def test_temporal_or_repeat_loss(self):
        for fast in (result(temporal=.19), result(repeat=11)):
            with self.subTest(fast=fast):
                self.assertEqual(v69.compare_profiles(fast, result(planning=3))["selected"], "v67")

    def test_quality_regression_reported(self):
        r = v69.compare_profiles(result(), result(fine=.79, planning=3))
        self.assertEqual(r["selected"], "v66")
        self.assertEqual(r["status"], "REVIEW")
        self.assertEqual(len(r["quality_regressions"]), 1)

    def test_different_timestamps_rejected(self):
        a, b = result(), result()
        b[1][0]["timestamp"] = 25.1
        with self.assertRaises(ValueError):
            v69.compare_profiles(a, b)

    def test_blank_scene(self):
        a = result(contours=0, routed=0, temporal=None)
        b = result(contours=0, routed=0, temporal=None, planning=2)
        self.assertEqual(v69.compare_profiles(a, b)["selected"], "v66")

    def test_camera_plan_missing_frame(self):
        with self.assertRaises(ValueError):
            v69.camera_signature([dict(start_frame=0, end_frame=1,
                                       region="X", camera=[0, 0, 1, 0])], 2)


class CheckpointTests(unittest.TestCase):
    def test_reader_validates_timestamp_and_summary(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            write_fixture(p, result())
            self.assertEqual(v69.read_result(p, 25., 1, 24)[0]["complete_frames"], 1)
            with self.assertRaises(ValueError):
                v69.read_result(p, 24., 1, 24)
            m = v69.read_json(p/"metrics.json")
            m["complete_frames"] = 0
            v69.atomic_json(p/"metrics.json", m)
            with self.assertRaises(ValueError):
                v69.read_result(p, 25., 1, 24)

    def test_resume_and_invalidate_tampered_result(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            directory = p/"v66"
            args = SimpleNamespace(fps=24, block_seconds=2, force=False,
                                   graph=p/"graph.graphml", video=p/"video.mp4",
                                   boundaries=None)
            def child(cmd, **kw):
                write_fixture(Path(cmd[cmd.index("--output")+1]), result())
            with patch.object(v69.subprocess, "run", side_effect=child) as run, patch.object(v69, "verify_video"):
                v69.run_profile(args, directory, "v66", 25., 1, {"source": "a"})
                v69.run_profile(args, directory, "v66", 25., 1, {"source": "a"})
                self.assertEqual(run.call_count, 1)
                (directory/"preview.mp4").write_bytes(b"tampered")
                v69.run_profile(args, directory, "v66", 25., 1, {"source": "a"})
                self.assertEqual(run.call_count, 2)
                v69.run_profile(args, directory, "v66", 25., 1, {"source": "b"})
                self.assertEqual(run.call_count, 3)

    def test_failed_child_does_not_publish_checkpoint(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            args = SimpleNamespace(fps=24, block_seconds=2, force=False,
                                   graph=p/"graph.graphml", video=p/"video.mp4",
                                   boundaries=None)
            with patch.object(v69.subprocess, "run", side_effect=RuntimeError("test")):
                with self.assertRaises(RuntimeError):
                    v69.run_profile(args, p/"v66", "v66", 25., 1, {})
            self.assertFalse((p/"v66"/"checkpoint.json").exists())


if __name__ == "__main__":
    unittest.main()
