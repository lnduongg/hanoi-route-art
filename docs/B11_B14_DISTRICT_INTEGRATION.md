# B.11–B.14 integrated district prototype

Implementation is on feature/full-hanoi-engine; the original full_hanoi and urban commands are unchanged in behavior. This delivery groups district extraction, map styling, quality scoring, constrained candidate routing, block-based district planning, and a short silent preview into one workflow.

## Real-data acceptance
1. Run the unit tests (synthetic; optional pyosmium tests may skip unless installed).
2. Run the single district run command in README. It reuses the full graph; no Overpass requests.
3. Confirm the pinned boundary source downloads, parses, and matches all 12 historical district names. Source metadata verified: geoBoundaries VNM ADM2 2020, VNM-ADM2-81297802, CC BY 3.0 IGO. The actual geometry was not retrieved in the development environment; local validation is required. This is not a June 2025 snapshot.
4. Inspect first_frame/comparison.png and scores.csv. Inspect any failed_districts in plan.json, and check names/diacritics, label placement, route coverage and district outlines. No fake lines or boundary geometry should appear.
5. Play preview.mp4 (silent) and compare actual score/coverage, changes between blocks, and labels/camera stability. All frames in one block use the same district; small sampling cannot guarantee optimal intermediate frames.
6. If the result is visually acceptable, expand duration or FPS. Do not begin an expensive full-video render until short-preview quality is verified.

## Limits
- No actual Hanoi data or Bad Apple media in the development runtime, no local OSMnx integration benchmark.
- Optional water layer needs a separately sourced local polygon dataset; no water is fabricated. Only the existing walking network is used as background.
- Strict edge containment and corridor budgets may produce gaps, especially on bridges or long simplified edges; scoring reports these rather than drawing fictional routes.
- Fixed interior canvases are chosen by road-node density, not exhaustive optimization for every frame. 4-second blocks use two samples, not detected scene cuts. Score weights, corridor thresholds, and switching penalty are initial experimental settings.
- Per-run background and graph reuse in memory; no durable district graph/background cache or multiprocessing yet.
- Preview is a constant-frame-rate, silent MP4 using OpenCV. Audio muxing, production encoding, scene-cut detection, final transitions and full performance optimization remain future tasks.
- GeoBoundaries metadata: https://www.geoboundaries.org/api/current/gbOpen/VNM/ADM2/ ; attribution: Runfola et al. (2020), OCHA ROAP / Government of Viet Nam, CC BY 3.0 IGO. OSM walking data © OpenStreetMap contributors (ODbL).
