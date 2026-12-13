# V6.2 — Adaptive district preview (experimental)

V6.1 selected the highest-scoring fixed camera even when all candidates failed.
The real twelve-district run at 25–27 s had mean coverage 44.09%, precision
73.81%, 14/48 fully routed frames and four nonblank frames with no road art.

V6.2 keeps V6.1 unchanged and introduces a separate preview pipeline:
- Screen every supplied road region. Shortlist using raster road proximity,
  then test directed road topology; retain a previous camera only after
  checking every frame of the new block.
- Default per-frame quality gate: coverage >= 85%, precision >= 75%, fine
  F1 >= 0.40. These are diagnostic minimums, not visual quality targets.
  Failed blocks are divided until the minimum block length is reached.
  At that point the best evaluated diagnostic preview is explicitly marked
  below quality; --require-quality makes the command exit with status 2.
- Recover open subwalks when an entire contour cannot be matched. Every
  drawn segment must be a directed road edge. Partial contours never count
  as complete contours; disjoint walks are never connected by fake lines.
- Reuse the actual validated historical district graphs from V6.1. When the
  saved urban graph exists, include it as a separate Central Hanoi candidate.
  This is a limited cross-district network, not a full-city graph or a new
  administrative district. --no-cross-district disables this fallback.
- Cache routed frame results during planning and reuse them during rendering.
  Cache the current background, native road labels and district locator.
  Output has English UI, native Vietnamese names, historical district outlines,
  a locator map, source attribution and source-video time.
- The previous camera is retained when it passes. Edge Jaccard is still
  recorded, but path-level temporal regularization is not implemented.

## Run from the repository root (PowerShell)

```powershell
uv sync --locked
uv run python tools/test_v61_video.py -v
uv run python tools/test_v62_video.py -v
uv run python tools/v62_district_preview.py --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --block-seconds 2 --min-block-seconds 0.5 --top 5 --samples 7 --refine 2 --output output/v62_districts
```

To use only three historical areas first, add:
`--districts hoang_mai long_bien ha_dong`. Without this option all 12
historical districts are screened. The adapter automatically reuses
`cache/v61_district_graphs`. To use a different saved cross-district
graph, specify `--fallback-graph PATH`.

Direct saved-graph comparison:
```powershell
uv run python tools/v62_video.py --graph data/maps/hanoi_urban_walk_5000.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --top 5 --samples 7 --refine 2 --output output/v62_urban
```

## Read the results

- preview.mp4: silent diagnostic video (MP4V).
- frame_0000.png, midpoint and final frame: visual inspection.
- frames.csv: per-frame coverage/precision/fine F1, full and partial contour
  counts, road traversal length (including repeats), quality_passed, and
  edge_jaccard for consecutive frames using the same camera.
- plan.json: actual blocks, chosen region/camera, candidate count,
  quality_passed, coverage and precision floors, and failed-frame count.
- metrics.json: average quality, complete/partial counts, missing_frames,
  failed_frames, quality_passed, camera changes and timing breakdown.
  Planning now includes the selected frame routing work, so render_seconds
  alone is not comparable with V6.1; compare total runtime.

Nine new tests and seven existing V6.1 tests passed in the development
environment. The new tests cover validation of unsampled frames, hidden
nonblank frames, adaptive splitting, minimum-block failures, previous-camera
retention, rejection of artificial edges, partial recovery, and synthetic
district cartography. The actual twelve-district adapter is not yet validated
end-to-end here because the district boundary dataset and OSMnx are absent.
Full-video quality, speed, and path-level temporal consistency remain open.

## Measured saved urban graph smoke test

Source interval 25–27 s, 48 frames, 24 FPS, five camera candidates,
seven probes and two refined candidates, using the existing
hanoi_urban_walk_5000.graphml. The selected camera was unchanged from the
previous successful V6.1 urban test.

| Metric | V6.1 urban | V6.2 urban |
|---|---:|---:|
| Coverage | 97.72% | 97.66% |
| Precision | 86.27% | 86.46% |
| Fine F1 | 0.6878 | 0.6890 |
| Fully routed frames | 48/48 | 46/48 |
| Closed contours | 48/48 | 48/48 |
| Missing nonblank frames | 0 | 0 |
| Frames below V6.2 gate | 0 | 0 |
| Camera changes | 0 | 0 |
| Total setup + planning + render | 69.29 s | 98.07 s |

Two contours were replaced by partial walks with a better local shape
score; this reduced the number of fully routed frames, so the result is
not an unqualified improvement. Coverage floor was 94.97%, precision
floor 78.65%. All 48 frames passed the configured gate. The rendered
preview was inspected, including 25 s and 26 s. No boundary dataset was
supplied to this direct graph run; the locator and outlines are therefore
not present in this preview. V6.2 is slower in this comparison, because
the planning stage verifies candidate routes on every frame and performs
recovery. This test is not a twelve-district benchmark or a full-video
quality guarantee.
