# V6 shape-matching lab (experimental)

This isolated experiment leaves V5.3 and the district/video CLI unchanged. It
searches 2,025 coarse camera transforms (five scales, five angles, 9 x 9
translations), shortlists up to six diverse candidates with a raster distance
field, preserves contour corners, and selects a globally consistent chain of
anchor candidates with dynamic programming. Directed shortest paths run on
local sparse matrices. Closed contours must return to their starting node.
Contours touching the source border are open; unrelated contours are never
joined. Infeasible contours are omitted rather than artificially connected.

## Reproduce

From the repository root (PowerShell):

```powershell
uv sync --locked
uv run python tools/test_v6_shape_lab.py -v
uv run python tools/v6_shape_lab.py --graph data/maps/hanoi_urban_walk_5000.graphml --video data/input/bad_apple.mp4 --seconds 25 26 28 --top 6
```

Outputs: `output/v6_lab/` contains the source, route and debug PNG for each
sampled time, plus metrics.json. Yellow lines in debug images are targets, not
roads. Local input data is not included in the repository.

## Real-data observations

The exact prototype passed four synthetic tests (closed square, directed
connectivity, crossing roads without a junction, open border contours) in the
local Python environment. It was also run on the supplied saved Hanoi GraphML
files and source video, not merely a synthetic street grid.

| Map | Time | F1 | Coverage | Precision | Routed contours | Closed contours |
|---|---:|---:|---:|---:|---:|---:|
| Hoan Kiem 1500 | 25 s | 0.3304 | 0.2101 | 0.7732 | 2/3 | 0/1 |
| Hoan Kiem 1500 | 26 s | 0.7791 | 0.8425 | 0.7246 | 4/4 | 2/2 |
| Hoan Kiem 1500 | 28 s | 0.8992 | 0.9349 | 0.8662 | 1/1 | 0 required |
| Urban 5000 | 25 s | 0.9471 | 0.9981 | 0.9011 | 3/3 | 1/1 |
| Urban 5000 | 26 s | 0.9667 | 0.9927 | 0.9421 | 4/4 | 2/2 |
| Urban 5000 | 28 s | 0.9657 | 1.0000 | 0.9336 | 1/1 | 0 required |

Urban setup took 16.93 s and expanded the graph to 230,038 nodes.
The three sample selection/routing times were 4.22, 3.83, 1.21 s,
excluding image rendering and initial map loading. These are machine-specific
observations. Coverage/precision count uniformly spaced contour/route samples
within a tolerance of 1.2% of camera width (minimum 12 m); F1 is their harmonic
mean. These scores are NOT directly comparable to V5.3's scoring function.

## Acceptance limits

Only three nonconsecutive frames have been evaluated. The full-city graph,
district clipping, scene-level camera consistency, high-detail contour
quality, and video encoding are not yet validated. The prototype assumes a
4:3 source, uses fixed threshold/area filters, can omit infeasible contours,
and does not yet penalize repeated edges or excessively long routes beyond its
distance/length routing cost. Some roads outside the saved graph are missing
from the background. The camera is chosen independently for each frame and
must not be used to render a full video directly. Full-city data may require
substantial memory; use the urban or Hoan Kiem preset initially.

Next: compare at a shared screen-space tolerance and measure repeated edges;
precompute district-specific camera candidates, evaluate a multi-frame scene
window, select stable cameras, then integrate with the existing English
cartographic renderer. Keep V5.3 as a baseline and avoid adding synthetic
links, background fill, or artificial closing lines.
