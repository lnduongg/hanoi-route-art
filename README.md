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

Omit `--no-render` for a map preview. Full-city Overpass acquisition is large and may fail or exhaust RAM. Retained HTTP responses can be reused. If a download fails, avoid repeatedly retrying. An alternative with OSMnx 2.2 is a local **Hanoi-area PBF extract**, not the entire Vietnam file:

```powershell
uv run python main.py map --preset full_hanoi --pbf data/maps/hanoi.osm.pbf --no-render
```

The PBF option fetches the Hanoi boundary unless a local correct boundary GeoJSON is supplied with `--boundary`. If the PBF importer requires an additional optional dependency, install it per OSMnx's documentation. Move an existing graph cache aside before importing a replacement. The largest connected walking network is retained, so isolated roads are omitted. City-wide downloads and PBF imports require real-data validation. Contour pieces outside the administrative boundary are clipped; no artificial boundary lines are added. Far-from-road waypoints can be skipped. Local loops and gaps remain possible.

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
