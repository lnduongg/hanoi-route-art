# V7.1 — Feature-Aware Routing (experimental)

V7.0 is an extraction-only result. V7.1 connects adaptive feature targets to the same real, directed road graph used by V6.7. No new map data or package dependencies are needed. V6.7 remains available unchanged.

## Design

- **Silhouette:** adaptive V7.0 silhouette contours go through the existing V6.7 global camera planner, motion reuse, certified segment search and shape refinement. The extra detail pass never edits these resulting paths.
- **Thin:** follow independent centerlines with bounded local graph searches and reject discontinuous, excessively long or poorly aligned walks. Cyclic thin targets require a real cycle. No unrestricted search fallback.
- **Particle:** match each small target to a short directed road fragment, not a point drawn at its source coordinates. Approximate open fragments are allowed for particle outlines. No synthetic connectors.
- All targets share one camera transform per frame. If an entire camera block has no silhouettes, screen the detail target positions across the available full-city road graph. For mixed blocks the silhouette planner still determines the camera, so detail placement is not necessarily optimal.
- Shared undirected edge fragments are counted separately and not drawn twice; partially overlapping candidates are recorded as conflicts. Different independent targets need not form a single continuous walk.

Default experimental budgets: 48 thin targets/frame, 600 local graph expansions/thin target, 256 particles/frame, up to 24 scored seed edges and 12 edges per particle fragment. Larger budgets are not automatically better. Unmatched, shared, conflicting and budget-skipped targets remain visible in the CSV. These are heuristic local approximations, not global optima. No temporal particle correspondence or production-length optimization yet.

## Run from repository root (PowerShell)

```powershell
uv sync --locked
uv run python -m unittest discover -s tools -p "test_v71_features_routing.py" -v
uv run python tools/v71_feature_lab.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 180 --duration 2 --fps 24 --output output/v71_180
```

If the diagnostic clip is satisfactory, run all five windows, then the independent legacy extraction baseline on the same inputs:

```powershell
uv run python tools/v71_feature_lab.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v71_routing
uv run python tools/v71_feature_lab.py --legacy --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v71_legacy
uv run python tools/compare_v71.py --baseline output/v71_legacy --candidate output/v71_routing --output output/v71_comparison.json
```

Each command requires a fresh output directory. Use --no-map-preview on both runs to omit map rendering when testing only source-aligned routing. Actual planning times may be substantial. Do not start a full-length render before inspecting the five windows.

## Evidence and acceptance

Each scene has comparison.mp4 (source / main routed geometry / combined routed geometry), preview.mp4 (map, unless disabled), frames.csv, plan.json, metrics.json, three diagnostic PNGs and optional three map PNGs. The run root has report.json and summary.csv only after every requested scene succeeds.

Source-space F1 at 2/4/6 px is calculated by projecting the **actual road paths** back to the common 480x360 source coordinate system, rasterizing without added connectors and measuring against the unfiltered reference boundary. It is not the V7.0 extraction F1 or the V6.7 world-distance fine_f1. The silhouette comparison uses the same adaptive silhouette target mask for both profiles; the legacy profile's main paths may also contain non-silhouette fragments. Detail-kind metrics use their own target mask and matched/shared route fragments; they are diagnostics, not a fair baseline-vs-candidate comparison on their own.

The comparison checks source and graph hashes, time alignment and camera settings. Its provisional review threshold is a 0.02 scene-average F1 drop or newly blank frames; per-frame regressions are reported separately. It does not guarantee unchanged main-shape quality or perceptual/temporal improvement. Inspect source-aligned videos and the map, especially the 180s scene. Do not expect extraction F1 near 1.0 on real roads. Preserve V6.7 until the new results are accepted.

No full real-Hanoi acceptance benchmark is claimed at this point.
