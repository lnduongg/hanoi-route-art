# District V5 — Continuous & Adaptive Engine (experimental)

Opt-in: `--engine v5`. V2, V3 and V4 remain available and V3 is still the default. Use the same local full-Hanoi GraphML and pinned 2020 district boundaries. No added Python dependencies.

## Routing
- Targeted, bounded directed Dijkstra stops when all reachable candidate destinations are settled or the search is exhausted. Batch KD-tree waypoint candidates; beam width 5 / 8 candidates for rendering, 2 / 4 for quick planning. Cost includes contour distance, snap distance, length mismatch, immediate reversal and missing-interval penalties. This remains heuristic; one label per road node can miss a cheaper feasible route under the length constraint.
- Repair runs of up to six missing intervals using neighboring real road anchors, with a corridor and distance budget. Never draw a geometric shortcut or connect distinct source contours. Try reverse routing and, when coverage is poor, the V4 beam. No guarantee that all contours can close on a given road network.
- Prefer exact previous road geometries (18% link cost discount) and near-equivalent routes with higher retention. Reset history on camera changes and large source-contour changes. Reuse exact repeated source contours only on the same camera. No invented interpolation.
- Existing fit score remains unchanged. New diagnostics: route_breaks counts adjacent emitted road geometries whose endpoints do not match, within each contour, including the closed seam; gaps counts missing waypoint intervals (including completely absent paths); closed_contours and closed_completed count requested and fully connected gap-free closed contours. Compare missing_contour_fraction and coverage as well as gaps; a fragmented contour can have high fit.

## Planning and rendering
- All selected districts participate in proxy screening; quick routing scores the shortlisted cameras. Full routing renders the selected camera and first-frame comparison winners. Planning scores are estimates and may rank differently from full routing.
- Adaptive DP default penalty 7 (V4 remains 12), reduced for same-district changes, low incumbent score with a meaningful gain, or large source-contour changes at block boundaries. Short final blocks receive proportional weight. Blocks remain fixed duration; no guaranteed district switch or exact scene-cut alignment.
- Minimap caches visited/current district highlighting; sidebar shows unique district count. Existing map styling, road labels, water input and attribution remain.
- Timing splits decoding, routing, drawing and video writer time (not all encode flush costs); total setup/planning/render remain. Audio is optional: install FFmpeg and pass `--audio` to mux the original audio at the requested start/duration into preview_audio.mp4, leaving preview.mp4 silent.

## Run (PowerShell)
```powershell
uv run python -m unittest tests.test_v5_engine -v
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 30 --fps 24 --engine v5
```
Output: output/districts/bad_apple_25s_720f_24fps_cinematic_v5/
Add `--plan-only` for planning, `--switch-penalty 6` for a lower switch penalty, or `--audio` if FFmpeg is available. For an unbiased comparison use identical time, FPS, districts and style.

## Validation and remaining work
Eight synthetic tests passed in an isolated harness using the exact V5 module and equivalent V4 data classes, resampling and edge helpers. Full integration, real Hanoi data, Windows and actual video speed/quality are not verified here. The fast planner, stronger temporal preference and minimap cache target performance but may trade off candidate quality. Persistent graph caching, parallel rendering, explicit scene-aligned block segmentation, automatic water extraction and more sophisticated spur pruning remain future work. Targets (85+ score, <10% missing, <3 gaps, <10 min/30s) are aspirational, not measured results.

## V5.1 — rendering profiles and English cartographic layout

The V5 engine defaults to `--routing-profile balanced`. Use `quality` to retain the original V5 routing search or `fast` to use one narrow beam per contour, without the redundant individual raster scoring. Balanced retries with a wide beam only when coverage is below 75% or the contour fit score is below 68. Fast and balanced reuse exact unchanged individual contours from the previous frame, with a cache reset on scene/camera changes. All rendered frames are still evaluated; no fabricated roads or interpolated geometry. Target interval edge costs are shared across beam origins, and immutable edge properties are memoized. Actual speed and quality changes require real-map benchmarks.

The default video panel is now English and neutral, with native Vietnamese place/road names, a compact locator, route length, experimental fit, visited count, and preserved map/boundary attribution. The cinematic style has less saturated roads and a muted blue route. The output directories have a profile suffix to preserve older benchmarks. First-frame comparison can be skipped without skipping district scoring.

Recommended quick check (24 fps, all 12 historical districts participate unless explicitly filtered):

```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24 --engine v5 --routing-profile fast --samples 2 --canvases 12 --skip-comparison
```

For full-quality testing use `--routing-profile quality --samples 3 --canvases 20`; omit `--skip-comparison` for the first-frame sheet. New `frames.csv` and `timing.json` fields include individual contour reuse and wide retries. Reducing `--fps` is optional, not implicit. The fast profile can lose shape fidelity; compare metrics and preview before adopting it for the final video.
