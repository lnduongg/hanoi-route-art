# V7.3 — Geometric Fidelity & Detail Routing

Experimental branch based on V7.2. The full Hanoi road graph, source extraction,
camera selection and existing V7.2 particle recovery are retained. The additional
camera topology trial is disabled; the V7.2 control and V7.3 use the same camera
and source frames.

## Changes

- Bounded layered dynamic programming for unmatched thin features, with up to
  four nearest junctions, multi-target directed search and two states per
  (start,end).
- Try a short road-only bridge on single incomplete closed contours, and a
  whole-contour layered reroute on the lowest-quality primary traces.
- Shape costs penalize lateral deviation and reverse progress; every accepted
  edge belongs to the original directed graph. No artificial connectors or
  smoothing are used.
- Keep independent V7.2 temporal state and per-frame fallback. Require no
  regression in boundary and silhouette F1 at 2px and 4px, no loss of accepted
  details, no new blank frames, non-regressive primary metrics, preservation
  of shared detail backing edges, and a bounded prior-edge overlap loss.
  Other V7.2 metrics retain the configured guard slack (default 0.005).
  This is a conservative heuristic, not global optimality or proof of motion
  accuracy. Some closure candidates can be rejected by the existing length
  and repeat-ratio guard.
- Comparison video columns: Source | V7.2 control | V7.3 all road paths.
- Log the geometry overhead and same-run baseline metrics for each scene.

## Run on Windows PowerShell

    git fetch origin
    git switch --track origin/feature/geometry-v73
    uv sync --locked
    uv run python -m unittest discover -s tests -p "test_v73_geometry.py" -v
    uv run python tools/v73_feature_lab.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v73_geometry
    uv run python tools/v73_check.py output/v73_geometry

If the branch already exists locally, use git switch feature/geometry-v73 and
git pull --ff-only instead. Choose a fresh output folder on repeated runs.
First smoke test: use --starts 5 180 --duration 1 and a different output folder.

Default budgets: one primary contour trial per frame, 8000 node expansions per
primary trial, up to eight missing thin feature trials per frame, 1600 expansions
per thin trial. The expansion budget does not bound all Python execution time.
Set --geometry-contours 0 --geometry-thin 0 for a V7.2-equivalent control run.
--camera-trials must be 0 in this experiment.

## Acceptance

Inspect report.json, summary.csv, frames.csv and comparison.mp4 in each scene.
Check v73_check.py output for regressions; stretch targets are 72% F1@2px,
88% F1@4px, 90% particles, 80% thin, 70% primary complete frames, 90% closed
contours and <=600s total planning + details + camera trials across the five
two-second clips. These targets are not guarantees; compare full timings on
the same machine. The control is V7.2 with camera trials disabled, not an
independent rerun of the earlier camera-trial benchmark. Do not render the
full source until the visual comparison and diverse scene benchmarks pass.
The frame guard is not a proof of perceptual temporal fidelity.
