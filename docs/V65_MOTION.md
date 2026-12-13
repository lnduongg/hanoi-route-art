# V6.5 — Motion-aware routing

V6.4 is the measured baseline: 48 frames, 0.9850 coverage, 0.8794 precision,
0.7460 fine F1, 44 complete frames, 48/48 closed contours, zero missing/failed
frames, one camera change; planning 275.99 s, setup 9.01 s, render 3.27 s.
Same-camera edge Jaccard 0.1764; no whole-contour reuse was accepted.

## Run the aligned benchmark

From the repository root, on `feature/global-v65`:

```powershell
uv run python -m unittest discover -s tools -p "test_v6[45]*.py" -v
uv run python tools/v65_motion.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v65_24fps
uv run python tools/compare_v65.py --baseline output/v64_24fps --candidate output/v65_24fps
```

Substitute the actual V6.4 output directory if different. Use identical source,
camera arguments and warmed graph index. No new downloads or dependencies.
V6.4's script and existing outputs are not modified. This is a silent preview.

## What changed

- Exact segment-level memoization of directed local corridor queries, including
  the candidate node layers, ordered world-space endpoints, graph and
  tolerance. Identical segments can skip Dijkstra even when a larger contour
  differs. No coordinate quantization or approximate cache hits. The existing
  whole-contour memo is preserved. Segment cache defaults to 2048 entries and
  has a separate 250,000 path-node budget.
- After camera planning, match unambiguous complete contours across adjacent
  source frames using local symmetric overlap rather than whole-contour
  equality. Contour births/deaths need not invalidate other matches.
- Consider actual previous-frame road fragments between shared junction IDs,
  in the correct direction and order. For closed walks, align their cyclic
  start node rather than reversing edges. Reject unsupported or long detours.
  Re-measure against the current source contour, retain closure, and accept
  only when per-contour and per-frame quality and length guards pass and
  frame overlap improves. Use the previous *fresh* path for fragment reuse,
  not a chain of older approximations. V6.4's whole-contour reuse is a
  fallback. Reset at camera switches and nonconsecutive frames.
- Fresh route calculation is still mandatory for near (not exactly identical)
  fragments: this protects quality but is not itself a Dijkstra speedup.
  Only identical cached subproblems skip searches. This conservative first
  implementation may have low fragment reuse or a net slowdown when motion
  is large. Do not claim increased stability from a higher Jaccard alone.
- New per-frame and aggregate diagnostics: segment cache hits/search calls
  and search seconds; matched contours; candidate and locally accepted
  fragments; frame-level rejections; retained fragment count and frames.
  Cache counters include candidate-camera planning, whereas temporal reuse
  counters describe final displayed frames.

## Acceptance

Use the same 25–27 s clip and 24 FPS. Require no regression in complete or
closed contours, zero missing/failed frames, coverage/precision within 0.5
percentage points and fine F1 within 1 point of V6.4. Seek nonzero accepted
fragments and lower planning time without visible freezing or wobble. The
comparison's QUALITY flag tests only numerical fidelity; inspect the aligned
source and rendered motion. These are targets, not measured V6.5 results.

Ablation: add `--segment-cache-size 0` to disable only segment memoization;
`--no-temporal` disables all approximate reuse. Use distinct output directories
for each run. Compare routing seconds and search calls, not only total time,
because setup may depend on existing caches.

The English cartography, camera search, hard camera cuts, boundaries and
district locator remain unchanged. Cinematic camera transitions and UI
refinement are deferred until shape/motion quality has been accepted.

## Synthetic validation

An isolated local harness, using the V6.5 core with the V6.4 measurement
helpers and mocked camera planning, passed 10 checks covering directed
search, exact memoization, memory bounds, closure, ambiguous matches,
off-target detours, and chronological stabilization. This is not the
full repository test suite; run the committed tests after checkout.

A 51 x 51 bidirectional synthetic grid with 20 distinct L-shaped contours
sharing one straight segment (whole-contour memo disabled) produced identical
road walks with or without segment memoization. Local search calls fell from
450 to 141, with 309 exact segment hits. Measured wall time in this small
harness was 0.3522 s versus 0.1991 s. This is a deliberately favorable shared
segment fixture, not a prediction of real Bad Apple!! rendering performance.
Full Hanoi end-to-end acceptance is pending.
