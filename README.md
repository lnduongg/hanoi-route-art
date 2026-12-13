# Hanoi Route Art

Real-world street networks as outline art. This engine converts image contours to connected walking routes using OpenStreetMap. It is a single-image prototype, not yet a complete video converter.

## Setup

Install Python 3.13 and uv. From the repository root:

```powershell
uv sync --locked
uv run python -m unittest discover -s tests -v
```

## Map presets

| Preset | Coverage | Drawing viewport |
|---|---|---|
| urban | 10 x 10 km around central Hanoi | 8 x 5.33 km |
| extended | 20 x 20 km around central Hanoi | 16 x 10.67 km |
| full_hanoi | Administrative OSM relation R1903516 | Fixed 3:2 interior art viewport, with full-city overview |

The existing urban GraphML is reused. The map command downloads only if a matching GraphML does not exist. The image command requires a saved map.

```powershell
uv run python main.py map --preset urban
uv run python main.py image --preset urban --input data/input/bad_apple_frame.png
uv run python main.py map --preset full_hanoi --no-render
uv run python main.py image --preset full_hanoi --input data/input/bad_apple_frame.png
```

Omit `--no-render` for a map preview. Full-city Overpass acquisition is large and may fail or exhaust RAM. Prefer offline acquisition for full Hanoi.

## Offline acquisition (recommended for full Hanoi)

Download the Vietnam PBF from [Geofabrik](https://download.geofabrik.de/asia/vietnam.html). Keep it under `data/maps/`. Also keep the previously downloaded `data/maps/hanoi_full_walk_boundary.geojson` (or supply a correct Hanoi administrative boundary using `--boundary`).

```powershell
uv run --with osmium==4.4.0 python main.py map --preset full_hanoi --source-pbf data/maps/vietnam-261211.osm.pbf --no-render
uv run python main.py image --preset full_hanoi --input data/input/bad_apple_frame.png
```

Replace the dated filename with your actual download. The first command may need Internet to install the temporary pyosmium dependency via uv. The extraction and graph import themselves do not use Overpass or Nominatim. The source PBF is read-only. The extractor streams node IDs within a padded boundary bounding box, selects highway ways touching these nodes, and uses pyosmium's BackReferenceWriter to restore all required referenced nodes. OSMnx then applies the walking filter, trims to the administrative polygon, retains the largest connected component, and simplifies the graph. Extremely long ways with no node inside the padded bounding box can be missed. This is a road-network extract, not a complete administrative OSM extract.

The local road PBF is cached under `data/maps/hanoi_full_walk_extract_<fingerprint>.osm.pbf`; the fingerprint is based on source path, size, mtime, and bounding box. The completed extract is reusable if graph import is interrupted. Outputs are published only after successful writes. Progress counts are not percentages. Actual extraction duration and RAM usage depend on the data and machine. If `hanoi_full_walk.graphml` already exists, use the image command directly or move that cache aside before reimporting.

For an existing small Hanoi-area PBF extract, skip the extraction pass:

```powershell
uv run --with osmium==4.4.0 python main.py map --preset full_hanoi --pbf data/maps/hanoi.osm.pbf --no-render
```

Both offline modes require a saved/local boundary and OSMnx 2.2+. Isolated roads are omitted. Contour pieces outside the administrative boundary are clipped; no artificial boundary lines are added. Far-from-road waypoints can be skipped; local loops and gaps remain possible.

Run the PBF fixture test with the optional dependency:

```powershell
uv run --with osmium==4.4.0 python -m unittest discover -s tests -v
```

Use `--invert` to reverse the foreground, or omit `--input` for a generated star. Urban and extended output: `output/<image_stem>_<preset>.png` and `output/<image_stem>_<preset>_debug.png`, at 1920 x 1280. Yellow lines appear only in debug images.

### Full Hanoi composition

The city boundary is irregular: mapping the entire video rectangle to its bounding box loses parts of the silhouette. The full_hanoi image command now finds a large, approximately maximal, fixed 3:2 art viewport completely inside the administrative polygon, with a 500 m margin and road-node occupancy used to break size ties. The viewport is independent of the image. Waypoint spacing and tolerance scale with the smaller canvas. The original graph, city overview and valid road routing are retained. The existing boundary GeoJSON is required.

```powershell
uv run python main.py image --preset full_hanoi --input data/input/bad_apple_frame.png
```

By default, the same computed routes are rendered twice:
- `output/bad_apple_frame_full_hanoi_fit.png` and `_fit_debug.png`: entire city.
- `output/bad_apple_frame_full_hanoi_fit_zoom.png` and `_fit_zoom_debug.png`: fixed zoom of the art viewport plus 12% padding.

The old outputs are preserved. Use `--view city` or `--view art` to save only the desired pair. The overview uses thinner, dimmer background roads. The inset rectangle is not drawn in any image. The art may occupy only part of the city overview; this is the unavoidable trade-off of fitting a rectangular canvas inside an irregular boundary without using neighboring provinces or distorting the image. Sparse roads and long detours can still affect accuracy, and extreme detours can extend outside the zoom. No new map download is required for an existing GraphML and boundary.

## District edition — integrated B.11–B.14 / early video preview

The new district commands reuse the saved full-Hanoi GraphML and city boundary. They use the 12 historical urban district regions as represented in the **2020** geoBoundaries VNM ADM2 dataset (boundary ID VNM-ADM2-81297802; source OCHA ROAP, Government of Viet Nam; CC BY 3.0 IGO). This is a historical artistic layout, not current administrative geography or a verified June 2025 snapshot. The pinned full-resolution GeoJSON is downloaded once (not Overpass), cached locally, and checked for exactly 12 valid, named, geographically consistent polygons. The actual download and district matching still require real-data acceptance. If download fails, download the pinned [GeoJSON](https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/VNM/ADM2/geoBoundaries-VNM-ADM2.geojson) and pass its local path with `--boundary-source`. Do not substitute a different dataset under the same attribution.

### One command: compare, plan and render

```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24
```

The engine extracts strict district subgraphs from the existing full-Hanoi graph in memory, chooses a fixed interior canvas with road-density scoring for each district, renders stable background maps with road names and district boundaries, scores two sampled frames per 4-second block in all usable districts, selects a sequence by dynamic programming (12-point switch penalty), and renders the chosen districts at the requested FPS. It outputs a silent 1920x1080 MP4 with a Vietnamese district panel, actual score and length, history and a district locator. This is a preview, not yet production audio/video export. The 4-second blocks are not detected scene cuts. A district may still score poorly on intermediate frames; selection is based on the two samples rather than every frame. Low scores remain visible.

Output: `output/districts/bad_apple_25s_144f_24fps_cinematic_v2/`:
- `first_frame/comparison.png`, individual district PNGs, `scores.csv`, `failures.json`;
- `samples.csv` and `plan.json` with actual candidate scores, selected blocks and failed districts;
- `preview.mp4` (silent, hard cuts at block transitions) and `frames.csv` with actual per-frame scores, coverage and gap counts.

Use `--duration 0` for the entire remaining source, but start with a short preview: setup and routing across 12 districts are not benchmarked and full video processing can take substantial time. `--plan-only` skips video rendering. `--fps 24` or `--fps 30` gives smoother motion; omitting FPS uses source FPS capped at 60. Sequential decoding avoids unnecessary seeks during rendering. V2 output folders use a suffix so prior results are preserved. Higher FPS increases the number of frames to route; `--block-seconds 4` and `--switch-penalty 12` are experimental defaults. Assumes constant source FPS and a decodable MP4. The original source video/audio is not included or modified.

### Optional comparison only

```powershell
uv run python main.py district compare --input data/input/bad_apple_frame.png
uv run python main.py district compare --input data/input/bad_apple_frame.png --style debug
```

Both commands support `--districts dong_da cau_giay hoan_kiem` for a subset, `--no-road-labels`, `--no-boundaries` (main map only), `--invert`, and `--water <local-polygon.geojson>`. Without the optional water file, water is not drawn or invented. The map uses actual walking-graph roads, not Google tiles or a complete car-road layer. Labels are chosen once per district camera, major/local roads are distinguished, shared boundaries are unioned, and the route is drawn above labels. The panel always attributes historical boundaries. Check Vietnamese glyphs on the actual system. Style TOML files can be edited without changing routing.

Strict routing excludes edges whose full geometry leaves the historical polygon. The largest strongly connected component is used. Continuity-first routing (v2) subdivides long simplified edges into smaller real geometry segments, shares nodes for exact reversed copies, and never connects crossing roads without original topology. The router anchors successive segments, tries up to five nearby nodes, then widens the corridor within a cap or bridges up to three waypoint intervals along the target contour. If no path is possible, it reports a gap instead of fabricating a connection. The score is now a coverage-weighted F2 of coverage and precision, multiplied by continuity and detour penalties. Scores from v1 are not directly comparable. They do not establish legal walkability or exact artistic accuracy. The entire art frame is kept in the safe canvas; viewport padding is fixed. Backgrounds are reused in memory within a command, not yet persisted across runs. District subgraphs are not written separately yet. No existing map/image command or local graph is overwritten.

Tests: `uv run python -m unittest discover -s tests -v`. See [integrated validation notes](docs/B11_B14_DISTRICT_INTEGRATION.md).

## Structure

- `configs/`: centralized map and routing presets.
- `src/hanoi_route_art/`: config, map, contour, routing, renderer, CLI.
- `tests/`: offline synthetic tests.
- Root prototype scripts remain for regression testing; no-argument `main.py` keeps the original urban behavior.
- `data/`, `cache/`, `output/`: ignored local data.

Larger presets evaluate edge costs lazily during Dijkstra; nearest-node lookup uses a reusable KD-tree. Spatial-corridor routing, video batching and temporal consistency are future milestones.

## Attribution

Map data: [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. Source imagery/audio is not included; process and publish only material you have permission to use. No source-code license has been selected.

## District V3 — adaptive camera preview

The district commands now default to V3 (use `--engine v2` for the previous fixed-camera solver). Up to 20 candidate canvases per district are screened using contour proximity before detailed routing; camera sequence planning uses three sampled frames per block, whole-contour forward/reverse alternatives, guarded backtrack cleanup, and a temporal tie-break. Backgrounds are cached lazily. See [V3 integration and limitations](docs/DISTRICT_V3.md).

```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24 --engine v3
```

Output: `output/districts/bad_apple_25s_144f_24fps_cinematic_v3/`. V2 output paths remain unchanged. Higher search budgets (`--canvases 30 --shortlist 2`) may improve quality but take longer; actual Hanoi performance is unverified. No new dependencies. The preview is silent.

## District V4 — experimental global contour routing

Use `--engine v4` to enable bounded beam search, repair of missing intervals, rotated cameras and length-weighted missing-contour diagnostics. V3 remains the default and is unchanged when selected explicitly. No new dependencies.

```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24 --engine v4
```

See [V4 design, tests and limitations](docs/DISTRICT_V4.md). Results are experimental; V4 may be slower and is not yet validated on the full Hanoi graph.

## Experimental district V5

Continuous/adaptive routing, fast camera planning, temporal reuse, detailed diagnostics and optional source audio. V4 is unchanged. See [V5 notes](docs/DISTRICT_V5.md).

```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 30 --fps 24 --engine v5
```

### V5.1 quick preview

English cartographic UI, selectable routing profiles, shared edge-cost cache and exact contour reuse. See [V5.1 notes](docs/DISTRICT_V5.md#v51--rendering-profiles-and-english-cartographic-layout).

```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24 --engine v5 --routing-profile fast --samples 2 --canvases 12 --skip-comparison
```

## V5.3 — experimental Fast-first shape quality

Use the `v53` routing profile to keep the Fast planner and try continuity-oriented
alternatives for difficult contours. Candidate routes cannot lose measured
coverage, increase route breaks or increase the missing-interval fraction
relative to the freshly computed Fast candidate on the same contour and history.
A small precision/detour tolerance permits useful real-road connectors.
This is a local selection guard, not a guarantee of improvement across the entire
video or relative to an independently rendered Fast sequence. No artificial
segments are drawn. Near-frame reuse is also checked against current source
coverage and continuity. The prepared-map cache, scene detection, English
cartographic UI and historical district geography are retained.

```powershell
uv sync --locked
uv run python -m unittest tests.test_v53_engine -v
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24 --engine v5 --routing-profile v53 --samples 2 --canvases 12 --skip-comparison
```

Output: `output/districts/bad_apple_25s_144f_24fps_cinematic_v5_v53/`.
The Fast, Balanced and V5.2 profiles remain available. V5.3 is opt-in; no new
dependencies or changes to local map data. The wide search may be slower than Fast.

To compare against the existing Fast run (identical time, FPS and source):

```powershell
uv run python tools/compare_previews.py --source data/input/bad_apple.mp4 --baseline output/districts/bad_apple_25s_144f_24fps_cinematic_v5_fast --candidate output/districts/bad_apple_25s_144f_24fps_cinematic_v5_v53
```

The benchmark saves `metrics.json` and timestamp-aligned triptych PNGs in
`output/benchmarks/v53/`, including frames with the poorest candidate coverage.
Inspect the image comparisons and video motion, not just the legacy fit score.
It reports matched camera frames and excludes blank source frames from its quality
averages. A different camera or scene reset can affect temporal measurements.
`shape_accepted` counts selected wide/reverse alternatives, not guaranteed repaired
gaps. `approx_reused` counts accepted near-contour reuse.

Quality targets are provisional: 85% coverage, at most 3 route breaks per frame,
at most 15% missing contour length, 60% edge retention, and 45 seconds or less
for six seconds of preview rendering (excluding map preparation and planning).
The 11 V5.3 synthetic tests passed in an isolated harness with the V5.3 module,
route search and equivalent Fast dispatch; raster quality was mocked in the
exact-reuse test. Full repository integration and Hanoi video metrics require
local validation with real map and source files. Do not render the full video
until the short comparison shows a visible improvement.

## V6.4 — global temporal coherence

The opt-in V6.4 script preserves V6.3 global camera search, road topology and
English cartography, while using local CSR corridors, bounded exact route
memoization and quality-guarded temporal stabilization.

```powershell
uv run python -m unittest discover -s tools -p "test_v64_temporal.py" -v
uv run python tools/v64_temporal.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v64_24fps
```

See [V6.4 validation, comparison and limitations](docs/V64_TEMPORAL.md).
V6.3 remains the accepted baseline until the aligned real-data run is verified.

## V6.5 — motion-aware routing (experimental)

V6.4 remains the measured baseline. V6.5 adds exact segment-level search
memoization and quality-guarded reuse of real-road fragments between
consecutive frames. The existing camera search and English map UI are retained.

```powershell
uv run python -m unittest discover -s tools -p "test_v6[45]*.py" -v
uv run python tools/v65_motion.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v65_24fps
uv run python tools/compare_v65.py --baseline output/v64_24fps --candidate output/v65_24fps
```

See [V6.5 validation and limitations](docs/V65_MOTION.md).


## V6.6 — Certified high-performance routing

See [V6.6 routing and benchmark instructions](docs/V66_PERFORMANCE.md). This experimental engine retains V6.5's global camera and motion quality guards while reducing directed segment search work. The 25–27 s full-Hanoi reference benchmark passed on V6.6: unchanged V6.5 quality with 154.16 s planning (1.84x faster). This is a two-second benchmark, not a full-length render.


## V6.7 — Advanced Shape Quality (experimental)

V6.6 is the measured baseline. V6.7 adds bounded adaptive contour sampling,
direction-aware routing, guarded loop cleanup and fixed-endpoint local
refinement after global camera selection. No map data or dependencies change.

```powershell
uv run python -m unittest discover -s tools -p "test_v6[4567]*.py" -v
uv run python tools/v67_quality.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v67_24fps
uv run python tools/compare_v67.py --baseline output/v66_24fps --candidate output/v67_24fps
```

See [V6.7 design, limits and acceptance](docs/V67_SHAPE_QUALITY.md).
The new quality targets still require a real-data benchmark.


## V6.9 — Multi-scene benchmark and adaptive selection

The standalone runner compares the existing V6.6 and V6.7 engines on aligned
source windows, saves validated resumable checkpoints and creates a diagnostic
Source / V6.6 / V6.7 preview. V6.7 remains the quality baseline. See
[V6.9 instructions and limitations](docs/V69_BENCHMARK.md).

```powershell
uv run python -m unittest discover -s tools -p "test_v69_benchmark.py" -v
uv run python tools/v69_benchmark.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 60 --duration 2 --fps 24 --output output/v69_benchmark
```

The first benchmark runs both engines; measured profile selection is not a
single-pass speedup. Full-length production rendering is not yet validated.


## V7.0 — Adaptive Contour Extraction (source feature lab)

V6.7 remains the routing baseline. The new standalone lab preserves small
particles and independent thin features and evaluates both extractors against
a shared unfiltered source boundary. No map, new dependency or production
routing changes. See [V7.0 design and verified results](docs/V70_ADAPTIVE_EXTRACTION.md).

```powershell
uv run python -m unittest discover -s tools -p "test_v70_features.py" -v
uv run python tools/v70_feature_lab.py --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v70_features
```

The comparisons show image-space targets, not actual road paths. Feature-aware
routing is the next milestone.


## V7.1 — Feature-aware road routing (experimental)

V6.7 remains the routing baseline. Adaptive silhouettes use the existing quality
planner; independent thin features and particles use bounded local road searches.
All rendered geometry follows actual graph edges. See [V7.1 instructions and
limitations](docs/V71_FEATURE_ROUTING.md).

```powershell
uv run python -m unittest discover -s tools -p "test_v71_features_routing.py" -v
uv run python tools/v71_feature_lab.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 180 --duration 2 --fps 24 --output output/v71_180
```

The source-aligned road benchmark and five-scene legacy comparison are required
before accepting this experimental version. No full-length speedup is claimed.
