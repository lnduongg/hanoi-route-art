# V6.8 — Selective Shape Refinement

Experimental branch, based on V6.7. V6.7 remains the quality reference;
V6.6 remains the performance reference. No change to source frame timing,
global camera selection, cartography, district boundaries or road data.
Do not merge until source-aligned benchmarks and visual playback are reviewed.

## What changed

- Prioritize incomplete open contours, with expanded endpoint hypotheses,
  both directed orientations and endpoint distance validation.
- Lazy layered DP skips unreachable source states and stops when no state
  survives. All edges still come from the road graph and the certified solver.
- Clean repeated subwalks before spending the more expensive search budget.
- Rank contours by coverage, precision, fine F1 and repeat error. Use bounded
  fixed-endpoint repair and adaptive whole-contour rerouting.
- Every accepted candidate must pass the V6.7 trace/frame quality and temporal
  guards relative to the V6.6 motion result and current selected result.
  These guards alone do NOT prove equality with the actual V6.7 output.
  The comparison script checks V6.7 frame-by-frame separately.

## Reproduce

From the repository root, after switching to feature/global-v68:

    uv run python -m unittest discover -s tests -p "test_v68_selective.py" -v
    uv run python tools/v68_selective.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v68_24fps
    uv run python tools/compare_v68.py --baseline output/v67_24fps --candidate output/v68_24fps --performance-baseline output/v66_24fps

Use the same graph, input, boundary/context options, FPS and planning options
as the reference runs. If those runs are missing, generate them with the
unchanged tools/v67_quality.py and tools/v66_fast.py. The comparison checks
timestamp, frame ID, contour counts and camera plan, not source file hashes.

Additional clips: starts 5, 60, 120; duration 2; FPS 24. Run both the baseline
and candidate with each start and unique output directories. Absolute runtime
depends on hardware, cache state and clip complexity.

## Defaults and diagnostics

- --shape-reroutes 2: adaptive full-contour searches per frame
- --shape-local 2: fixed-endpoint searches per frame
- --open-recovery 2: directed open recovery solves per frame
- --no-shape-refine: skip selective refinement for ablation

shape_accepted counts distinct improved contours per frame.
shape_cleaned, shape_local_accepted, shape_adaptive_accepted and
recovery_accepted count accepted stage operations; a contour may receive
multiple operations. dp_segments counts lazy DP transition searches
(including memo hits). dp_early_exits counts early termination.
recovery_remaining counts incomplete open contours, including missing ones.
shape_seconds includes only the downstream V6.8 refinement pass.

Strict promotion gate: identical cameras and frame alignment, no regressions
in per-frame coverage/precision/fine F1 or routed/closed-routed counts,
no missing/failed frames, no reduction in complete frames, no aggregate
repeat ratio increase and mean edge Jaccard drop no greater than 0.01.
Stretch goals for the 25-second clip: coverage >= 98.5%, precision >= 90%,
fine F1 >= 78%, all nonblank frames complete, repeat ratio <= 8%, planning
<= 170 seconds on the reference machine. These are targets, not measured
results. Visual review is still required.

Rollback: switch back to feature/global-v67 or run tools/v67_quality.py.
The main branch and reference engines are not modified.
