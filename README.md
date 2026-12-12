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
| full_hanoi | Administrative OSM relation R1903516 | Full boundary, padded to 3:2 |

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

Use `--invert` to reverse the foreground, or omit `--input` for a generated star. Output: `output/<image_stem>_<preset>.png` and `output/<image_stem>_<preset>_debug.png`, at 1920 x 1280. Yellow lines appear only in debug images.

## Structure

- `configs/`: centralized map and routing presets.
- `src/hanoi_route_art/`: config, map, contour, routing, renderer, CLI.
- `tests/`: offline synthetic tests.
- Root prototype scripts remain for regression testing; no-argument `main.py` keeps the original urban behavior.
- `data/`, `cache/`, `output/`: ignored local data.

Larger presets evaluate edge costs lazily during Dijkstra; nearest-node lookup uses a reusable KD-tree. Spatial-corridor routing, video batching and temporal consistency are future milestones.

## Attribution

Map data: [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. Source imagery/audio is not included; process and publish only material you have permission to use. No source-code license has been selected.
