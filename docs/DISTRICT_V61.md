# V6.1 shape and video preview (experimental)

The V6.1 lab retains V6's directed road topology. It removes closed subwalks
only when previously matched target samples remain matched at both tolerances
and precision does not decrease. It ranks camera candidates across multiple
sample frames, keeps the camera fixed within a block, and retains the previous
camera at block boundaries if it meets the quality margin. A missing contour
can try reverse traversal and a bounded wider search; acceptance is measured
at the original tolerance. No artificial connecting segments are drawn.

## Reproduce

From the repository root:

```powershell
uv sync --locked
uv run python tools/test_v61_video.py -v
uv run python tools/v61_video.py --graph data/maps/hanoi_urban_walk_5000.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --block-seconds 2 --top 5 --samples 7 --output output/v61_stable
```

The historical district adapter uses the existing V5 district boundary
validation and strict road subgraphs. It caches each extracted graph using a
fingerprint of input paths, file sizes and modification times. The boundary
source is the existing 2020 dataset. For a first district experiment:

```powershell
uv run python tools/v61_district_preview.py --districts long_bien ha_dong bac_tu_liem --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --block-seconds 2 --top 5 --samples 7 --output output/v61_districts
```

Omit the district list to consider all 12 historical districts. This may take
substantial memory and time; start with a subset. Use --rebuild if the cache
needs refreshing. Existing main and V5.3 commands remain unchanged.

Outputs: preview.mp4 (silent MP4V), three example frames, frames.csv,
plan.json and metrics.json. To convert the MP4V preview to H.264 if FFmpeg is
installed:

```powershell
ffmpeg -i output/v61_stable/preview.mp4 -c:v libx264 -crf 19 -pix_fmt yuv420p -movflags +faststart output/v61_stable/preview_h264.mp4
```

## Measured local experiments

All runs used the supplied source and saved real road graphs, 25–27 seconds,
48 output frames at 24 FPS. A complete frame means every extracted contour
was routed, not that the geometry is exact. Closed contour counts are across
frames. Coverage and precision are mean frame-level sample metrics, not
human ratings; fine F1 uses half the matching tolerance. Results from three
different camera configurations are not a controlled one-variable experiment.

| Run | Coverage | Precision | Complete frames | Closed contours | Camera changes | Render time |
|---|---:|---:|---:|---:|---:|---:|
| 1 s blocks, 3 samples, 3 candidates, two graph regions | 93.45% | 88.31% | 44/48 | 48/48 | 1 | 36.12 s |
| 2 s block, 3 samples, 4 candidates, urban graph | 73.46% | 81.06% | 27/48 | 45/48 | 0 | 27.19 s |
| 2 s block, 7 samples, 5 candidates, urban graph, repair enabled | 97.72% | 86.27% | 48/48 | 48/48 | 0 | 33.80 s |

The last run needed zero missing-contour fallback repairs: the improvement
came from finding a better camera, not demonstrated repair success on real
data. Fine F1 was 0.6878. Map setup took 19.26 s and planning 16.23 s, in
addition to render time. Guarded cleanup reduced cumulative repeated-road
length from 88.75 km to 86.27 km across all 48 frames (2.8%); this is a sum
over frames, not a single journey. Seven synthetic tests passed, including
cleanup guards, camera retention and missing-contour fallback acceptance.

## Limits

The 12-district adapter was syntax checked but not run end-to-end here:
the historical district boundary file was unavailable and OSMnx was not
installed in the test environment. Real-data validation used the two
existing overlapping urban/Hoan Kiem sample graphs, not a 12-district search.
The current preview has a temporary English sidebar; street labels, district
outlines and minimap from V5.3 are not yet integrated. Camera cuts may occur
between blocks; edge flicker within a fixed camera is still possible.
The 2-second result is not evidence of quality or speed across the entire
video. The preview does not include audio. Next priorities: longer
multi-district tests, better fine-detail precision, temporal edge stability
and cached sequential rendering.
