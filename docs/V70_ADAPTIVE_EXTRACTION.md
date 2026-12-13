# V7.0 — Adaptive Contour Extraction

V6.7 remains the stable routing baseline. V7.0 is an opt-in, offline source
feature lab, not a new road-routing engine. It inherits the V6.9 benchmark
branch and leaves existing commands, engines, map data and UI untouched.

## Run

From the repository root:

```powershell
uv sync --locked
uv run python -m unittest discover -s tools -p "test_v70_features.py" -v
uv run python tools/v70_feature_lab.py --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v70_features
```

No map loading or new dependencies are needed. Choose an empty/new output
directory. Each scene contains a silent Source / legacy targets / adaptive
targets comparison MP4, three PNGs and per-frame CSV. Root report.json and
summary.csv summarize all completed scenes. MP4 uses OpenCV's mp4v codec;
use an external player if VS Code cannot decode it.

## Design

- Threshold the same 480 x 360 image as V6; omit median blur.
- Use connected foreground components (8-connectivity). Components under
  3 pixels by default are dropped and counted, not silently excluded from the
  unfiltered reference. Small components are particle targets.
- Independently narrow elongated components are thinned and traced as
  paths, splitting at junctions. Silhouette outlines retain holes and omit
  artificial closure along image borders. Single-point particle targets
  are allowed. Coordinates use the V6 width-normalized, y-up convention.
- Default thresholds: 128 intensity, 3 minimum component pixels, 65 particle
  component pixels, 4 approximate thin width pixels. These are experimental
  and configurable in the lab. Legacy's contour-area cutoff is a different
  quantity from the new connected-component pixel count.
- Both extractors are measured against the same unfiltered source-boundary
  raster at 1, 2 and 4 pixel tolerances. Coverage and precision are symmetric
  distance agreements; F1 combines them. Blank/blank is excluded. This
  reference is not ground truth for road routing; a centerline can differ
  from the boundary intentionally.

## Verification (assistant-side uploaded source, OpenCV 4.13)

All 10 synthetic unit tests passed. The exact three Python files were run
from a local copy; Git blob hashes matched the branch. Five 2-second windows
at 24 fps, 240 frames in total, were tested using the user's source video.

| Start | Legacy coverage @2px | Adaptive coverage @2px |
|---|---:|---:|
| 5s | 96.90% | 99.91% |
| 25s | 99.19% | 99.98% |
| 60s | 94.72% | 99.87% |
| 120s | 97.95% | 99.96% |
| 180s | 42.26% | 96.66% |

13 frames with a nonempty source boundary and no legacy targets fell to
zero with adaptive extraction. Across these windows adaptive extraction
produced 2,349 particle targets and 270 thin-path targets. These are target
instances across frames, not unique objects or successfully routed features.
This is an extraction-only result; no claim is made that the new targets
can all be routed or that full-video performance has improved.

## Limits and next gate

Classification is component-level, so thin details attached to a broad
silhouette are not separated into their own skeletons. Inner boundaries are
retained, but dark holes are not independently classified by polarity.
Very small components can be intentional source details or compression
noise. Threshold choices and the resized reference can affect the score.
The source video is assumed to have a constant frame rate. Real-road
constraints may make short closed contours or point targets infeasible.

V7.1 must route features using the existing directed real-road graph,
with distinct budgets and objectives for silhouette, thin and particle
targets. Never draw a target as if it were an actual road. Keep a common
source reference, report unresolved features and compare aligned frames
and motion against V6.7 before accepting a new routing baseline.
