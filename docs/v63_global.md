# V6.3 — Global Shape Matching

V6.3 searches the complete supplied Hanoi road network. Historical districts are
display metadata only; neither screening nor routing clips to district boundaries.

## Run (PowerShell, repository root)

```powershell
uv run python -m unittest discover -s tools -p "test_v63_global.py" -v
uv run python tools/v63_global.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 4 --top 8 --samples 3 --refine 3 --output output/v63_smoke
uv run python tools/v63_global.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v63_24fps
```

The first invocation builds a compact directed CSR road graph from streamed GraphML
and caches it in `cache/v63_index` (identity includes the graph path, size, modification
time, spacing and index version). The raster and KD tree are rebuilt from cached
arrays. The default scale search is 3, 4.5, 6.5, 8.5, 12, 18, 24 km, and the default
angle grid is -30, -15, 0, 15, 30 degrees. Local refinement tests nearby centers,
scales and angles. These are camera scales, not route lengths. Use
`--scales-km 3 4.5 6.5 8.5 12` to restrict scale if a closer map view is desired.
This is a bounded approximate search, not a proof of the global optimum.

The V6.2 directed routing and full-frame quality gates remain in use. A previously
accepted camera is reused whenever all frames in the new block pass; a failing
block is split adaptively. This is not optical-flow tracking or animated camera
interpolation. Partial contours remain possible; no synthetic edge is inserted.
Use `--require-quality` to reject previews with failing nonblank frames.

The English V6.2 cartographic layout is retained. If the existing
`data/boundaries/hanoi_legacy_districts_2020.geojson` is available, it is loaded
automatically. Alternatively pass `--boundaries PATH` (must contain name_vi and
historical district geometries). The minimap highlights intersected districts;
the CSV records the active names. The existing 12-district file does not cover
every historical district; outside it, the UI falls back to Full Hanoi. This
does not limit the search.

## First real-data benchmark

Input: uploaded hanoi_full_walk.graphml and bad_apple.mp4, 25–27 s, 4 fps,
8 frames, top=8, samples=3, refine=3. All 8 frames passed the existing gate.
Coverage 98.37%, precision 89.99%, fine F1 81.05%, no missing frame,
0 camera changes, 9/9 required closed contours routed, 6/8 complete frames.
Cold setup 115.34 s, planning 69.95 s, rendering 2.36 s (test environment only).
Index: 2,156,467 densified vertices, 4,494,202 directed edges, ~96 MiB on disk.
Peak process RSS approximately 1.0 GiB. The old full GraphML loader exceeded
the test environment's memory limit. The new preview uses a 24 km scale; the
distance traced per frame is larger than V6.2, and the map is visually dense.
Only a 4 fps smoke test has been verified, not continuous 24 fps or the full video.
The historical district polygons were not present in the test environment;
the smoke preview uses the Full Hanoi fallback. The synthetic V6.3 tests
verify real directed curved edges, cache reuse, remote shape search and camera
retention. V6.2 regression suite also passes (12 tests combined).

Outputs: `preview.mp4` (silent), `frames.csv`, `plan.json`, `metrics.json`
and three sampled PNG frames. Input maps/videos, generated index and output
remain ignored by git.
