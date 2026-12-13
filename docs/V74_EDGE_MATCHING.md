# V7.4 — Edge-first shape matching (experimental)

Base: feature/geometry-v73, 8a0aa377fbf5d78427069d3d013ba0e2c317e8ad.
V7.3 and main are unchanged. V7.4 runs V7.3 independently on the same
frames and camera, then proposes new geometry for difficult silhouettes
and unresolved thin features.

## Design

- A lazily reusable midpoint KD-tree indexes the actual graph subedges.
- Candidate directed edges are evaluated by distance, tangent alignment,
  and arc progress along the source contour.
- Bounded A* states contain a graph vertex and contour progress bin;
  successive candidates must use connected original directed graph edges.
  Closed candidates must return to their initial vertex and may not repeat
  undirected edges. Open candidates must reach the source endpoint vicinity.
- Final candidates are checked against the existing primary, source-aligned
  raster, detail-sharing and temporal guards. Rejected candidates retain
  the V7.3 result. The copied V7.3 control exposes its selected trace records
  without changing its routing rules.
- Existing full-Hanoi camera candidates are scored by distance and tangent
  support for silhouettes, thin strokes, and particles. The ranking is
  recorded in plan.json; it does not change the camera. This is a proxy,
  not a connected-feasibility proof or an independent global search.
- Particle routing is unchanged from the V7.3 control.

## Run

```powershell
git fetch origin
git switch -c feature/edge-v74 --track origin/feature/edge-v74
uv run python -m unittest discover -s tests -p "test_v74_edge_match.py" -v
uv run python tools/v74_feature_lab.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v74_edge
uv run python tools/compare_v74.py output/v74_edge/report.json
```

For a quick smoke run, use --starts 120 180 --duration 0.5 --output
output/v74_smoke instead. Output directory must be empty/new.

Default additional search: one primary contour per frame, at most 2400
expanded states per primary trial; four missing thin features per frame,
at most 1000 expanded states per thin trial. Options: --edge-contours,
--edge-budget, --edge-thin, --edge-thin-budget, --no-edge-camera-probe.

## Acceptance

Inspect comparison.mp4 (source / independent V7.3 / V7.4) at each scene,
report.json, summary.csv, per-frame frames.csv and camera rankings in
plan.json. Compare per-frame F1 at 2 and 4 px, completeness, closed
contours, matched details, new blanks and elapsed time. A guard pass with
zero improvements is not a successful quality upgrade. The 600-second
stretch budget includes planning, details and proxy time, excluding setup
and render, just as prior experimental reports separated these stages.

Stretch goals remain F1@2px .72, F1@4px .88, particles .90, thin .80,
primary complete .70, closed .90. No synthetic road links, no change to
the visual design or map extent, no claim of optimality or demonstrated
quality before the real-data run. Midpoint shortlist, finite progress
bins, search budgets and the extra index's RAM footprint can limit
results. Future camera selection must be measured separately with a
whole-block real-route guard.
