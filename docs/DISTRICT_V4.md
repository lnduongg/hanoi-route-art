# District V4 — bounded global contour routing

## Scope
V4 is opt-in (`--engine v4`); V2 and V3 remain available, and V3 remains the default. No extra dependencies or graph downloads are required if the existing map and boundary caches are intact.

### Routing
- Layered beam dynamic programming (beam width four, at most six road-node candidates per waypoint). States keep the previous path and the starting anchor for closed contours. Bounded Dijkstra searches all candidate destinations from one origin; edge costs penalize distance from the contour and length mismatch. Immediate reversals are discouraged. A limited lookahead widens the corridor only when needed.
- Missing intervals are explicit, penalized transitions and are never drawn. A second pass repairs consecutive missing intervals (up to four) between their own anchors using only real directed road edges within the corridor and detour budget. Different source contours are processed separately. Closed contours attempt to return to their initial road anchor.
- Compare the V4 beam result with the V3 route for each contour using the existing V2/V3 score; use the higher-scoring result (allow a <=0.75 point tradeoff for temporal consistency when coverage loss is <=0.5 percentage points and reported gaps do not increase). Beam search is approximate, not a globally optimal solver. Per-contour selection does not guarantee improved whole-frame score.
- Previous-frame exact road geometries receive a small (6%) cost discount and a tie-break; no interpolated/fake roads. This may reduce flicker but must be measured on actual video.

### Cameras
- For each V3 candidate canvas, test 0, -30, -15, +15, +30 degrees, keeping only rotations whose art rectangle fits within the district margin. At most 100 camera poses per district with the default 20 canvases; actual counts can be lower. Fast nearest-road proxy screening and detailed routing shortlist are still approximate. Default shortlist retains the base camera and one extra candidate per district (plus prior block winner). Increase --shortlist to 2 for a wider test.
- Targets rotate into original projected world coordinates for routing. For scoring and output, apply the inverse rotation to route and contour coordinates; render visible road/boundary/water geometries in that same camera space and regenerate labels. The minimap remains north-up. The panel shows the camera angle when nonzero. --no-rotation disables rotated poses.
- The map background cache is angle-aware. Existing cached backgrounds may rebuild once after the renderer code change; raw graph files are not changed.

### Diagnostics
`scores.csv`, `samples.csv`, and `frames.csv` include camera angle, target contour length, and estimated missing contour length/fraction. Missing length is estimated by length-weighted midpoint sampling of the original contour within the same geometric tolerance as 4 pixels in the padded score raster; it is not the exact raster coverage metric or the number of disconnected components. `plan.json` includes camera angle and bounds. `timing.json` reports setup, planning (including comparison renders), rendering/encoding and total time, including plan-only runs. The original score formula is unchanged; V4 gap counts can differ in meaning because they count unrepaired waypoint intervals, whereas V3 counts failed local routing attempts.

## Run
```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24 --engine v4
```
Output: output/districts/bad_apple_25s_144f_24fps_cinematic_v4/
Use --plan-only for a planning/first-frame check, --no-rotation to isolate routing, or --shortlist 2 for a wider slower camera search. V3 outputs remain separate. Output is still silent.

## Validation and limitations
Seven new synthetic unit tests passed locally in an isolated harness with the V3 router and equivalent resampling and quality code; six existing adaptive tests also passed. Tests cover real-road-only gaps, closed contours, bounded gap repair, independent contours, missing length, camera roundtrip and rotated geographic layers. The harness does not run full repository integration, actual Hanoi GraphML, video source or Windows dependency versions. CLI wiring was reviewed but actual video generation and performance still require a local run. No claim of 85+ mean score or 90% coverage yet. Beam routing and rotated candidate search may be expensive. Persistent graph caching, parallel rendering and audio integration remain future work.
