# District V3: adaptive camera and contour cleanup

V2 is preserved with --engine v2. V3 is the new default for district compare/run. No new dependencies or map data downloads required when existing full-Hanoi and boundary caches are present.

## Changes
- Up to 20 distinct, safe 3:2 canvases per historical district (up to 240 total); 70–130% of the V2 reference width, several centers, density filtering and duplicate suppression. Fewer candidates may fit. The base V2 canvas is always present.
- Fast shape-aware screening based on nearest subdivided road nodes for sampled contour points. This is a proxy, not a guaranteed routable fit. Each district routes the base canvas and the best extra candidate by default, plus its retained previous block winner. Shared topology/indexes avoid graph copies for every candidate; subdivision remains at the base district resolution.
- Route each contour in forward order; also try reverse if the initial score is below 92 or gaps remain. Choose using the unchanged V2 scoring formula. Remove exact consecutive reverse traversals only if coverage is preserved within 0.5 percentage points and the contour score does not decrease. This is a guarded local cleanup, not a globally optimal path solver.
- When a camera is unchanged, prefer candidates sharing prior-frame real-road segments within 1.5 score points and 1 percentage point of coverage of the best candidate, with no additional reported gaps. This is a tie-break, not optical flow or frame interpolation.
- Sample first, middle and last frame of each 4-second block; select camera IDs with sparse dynamic programming. Blank frames are excluded from the block mean unless all samples are blank. Changing camera in the same district costs 65% of the district-switch penalty. No unevaluated camera may be selected. Cameras remain fixed inside blocks.
- Render backgrounds lazily, retain up to 6 images in RAM and 48 cached PNGs on disk keyed by camera, style, source file metadata, renderer and font. Invalidate by clearing cache/district_v3_backgrounds if inputs changed without size/mtime change. Graph cache and routing parallelization remain future work.
- V3 outputs use _v3 suffix, include canvas IDs and width in scores.csv, bounds/candidate scores in plan.json, and same-camera edge retention in frames.csv. Edge retention is diagnostic, not an absolute flicker score; real motion also changes edges.
- No fabricated roads, artificial image borders, or UI redesign. Multiple separate contours are allowed; impossible gaps remain. Preview is still silent; higher FPS and extra routing alternatives can increase computation.

## Reproduce
```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24 --engine v3
```
Output: output/districts/bad_apple_25s_144f_24fps_cinematic_v3/
Use --canvases 30 --shortlist 2 for broader search (slower). For quick comparison without video use district compare --input data/input/bad_apple_frame.png --engine v3 (same source frame must be used for a fair V2/V3 comparison). Use --plan-only to inspect plan and first-frame comparisons without rendering video. V2 uses its original two samples per block. V3 results are not guaranteed superior; compare coverage, precision, score, gaps, and visual output.

## Validation
Six synthetic tests for candidate containment/determinism, proxy selection, exact reverse removal, coverage-safe cleanup, alternate direction, and sparse planning passed in a local isolated test harness with equivalent V2 resampling/quality functions. The full repo integration suite, true Hanoi graph, and performance are not verified in that harness. Run uv run python -m unittest discover -s tests -v locally. No claim of achieving the 90/85/98 targets yet.
