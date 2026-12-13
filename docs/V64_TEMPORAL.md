# V6.4 — Temporal coherence and performance

Experimental successor to the accepted V6.3 global shape matcher. The V6.3
script, city index and English map/panel layout remain available unchanged.
This is not a release-quality full-video benchmark yet.

## Run

From the repository root after switching to feature/global-v64:

```powershell
uv run python -m unittest discover -s tools -p "test_v64_temporal.py" -v
uv run python tools/v64_temporal.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v64_24fps
uv run python tools/compare_v64.py --baseline output/v63_24fps --candidate output/v64_24fps
```

The existing V6.3 index cache under cache/v63_index is reused if its fingerprint
matches. The source video, graph and old outputs are not overwritten. The
baseline directory must be the actual 25–27 second, 24 FPS V6.3 run. Substitute
its real path if different. No new dependencies.

After checking the aligned comparison and the motion:

```powershell
uv run python tools/v64_temporal.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 12 --fps 24 --output output/v64_12s
```

Optional `--no-temporal` disables guarded prior-frame selection.
`--route-cache-size 0` disables exact path memoization. Keep camera search
settings equal to V6.3 for a meaningful benchmark.

## Changes

- Build directed weighted CSR corridors directly from selected global rows,
  remapping only the local column IDs. The corridor size, weights, Dijkstra
  and routing anchors are unchanged. No invented connections or reverse edges.
- Share exact contour-route results (including failed searches) between coarse
  and refined passes and consecutive blocks. Key includes graph identity,
  exact world-coordinate contour, closure and tolerance. Bound cache to 2048
  entries by default, 4000 nodes per path and 500,000 cached path nodes total.
- Stabilize only after camera selection, in chronological playback order.
  Require a unique match with the same open/closed status, original source
  geometry within 0.25 tolerance, no more than two retained frames, a valid
  complete directed walk, per-contour and per-frame quality close to the fresh
  candidate, and strictly improved whole-frame edge Jaccard. Reset on camera
  switch. Recompute coverage, precision, fine F1 and length for the current
  target, not the previous frame. Never reuse a partial contour.
- Keep global camera search and existing quality gates. Camera changes remain
  hard cuts; there is no camera interpolation yet. Approximate temporal
  retention is deliberately fresh-first, not a frame-skipping speedup.
- Record route calls, exact cache hits, routing seconds, retained contour count
  and same-camera edge Jaccard mean in metrics.json. frames.csv additionally
  reports temporal_reused_contours. Baseline length and repair diagnostics
  describe the freshly solved contour, even when a prior route is selected.
- Preserve the current map, locator, historic-area attribution and 1280x720
  English UI. No new graphical polish or audio behavior in this iteration.

## Validation

The V6.3 user baseline for 48 frames: 98.50% coverage, 87.94% precision,
74.60% fine F1, 44 complete frames, 48/48 closed contours, zero missing or
failed frames, one camera change. Planning: 444.54 s; setup: 76.72 s;
render: 3.24 s.

An isolated synthetic harness of the new core (including a mocked camera
selection) passed 9 tests. A 2,175,000-vertex synthetic grid with 8,694,100
directed edges gave identical results in 40/40 local-search queries;
0.1375 s reference versus 0.0780 s local (1.76x in this microbenchmark).
These are not real Hanoi end-to-end speed or quality results. The full
repository and 48-frame actual Hanoi run still need execution with the
commands above. The new regression suite is provided for that purpose.

Acceptance target: no missing/failed frames or closed/complete-frame
regression, coverage and precision within 0.5 percentage points and fine F1
within 1 point of the timestamp-aligned V6.3 baseline; aim for >=30% lower
planning time and improved same-camera overlap without visible lag. These are
targets, not measured V6.4 results. Review actual video before full export.
