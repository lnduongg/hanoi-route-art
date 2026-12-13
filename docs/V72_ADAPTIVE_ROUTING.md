# V7.2 — Feature-aware adaptive routing (experiment)

V7.1 is the immutable control. This branch adds only experimental modules; the V7.1 runner and V6.7 silhouette engine are unchanged.

## Run

From the repository root, after switching to this branch:

```powershell
uv sync --locked
uv run python -m unittest discover -s tests -p "test_v72*.py" -v
uv run python tools/v72_feature_lab.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v72_benchmark
uv run python tools/v72_compare.py output/v72_benchmark
```

Optional: append `--baseline output/<existing-v71-directory>` to the compare command to verify the independent V7.1 control (matching source/graph hashes, reported camera settings and feature budgets).

For a fast detail-only ablation, use `--camera-trials 0` with a new output directory. For additional camera trials, use `--camera-trials 2` with a new output directory. Neither mode guarantees improvement. Default: one full topology trial per eligible scene.

## Changes

- Balance source silhouette, thin stroke and particle samples in a whole-map camera proposal search. Keep the existing multi-scale and rotation configuration; rerank proposals in source-pixel units.
- Validate alternate cameras with the actual V6.7 planner and V7.2 detail routes. Compare every frame against the V7.1-camera result; require strict non-regression of all and silhouette F1@4px, no lost matched details or new blank frames, primary routing completion protection and at most 0.005 slack on other pixel metrics (configurable up to 0.01).
- Preserve V7.1 detail routes first. Retry only unmatched or conflicting details, with bounded alternative thin-stroke starts and short particle fragments. Directed edges must exist; no artificial connectors. Partial edge conflicts remain rejected. Shared fragments are not drawn twice.
- Track unambiguous nearby particles only in consecutive frames at the same camera; revalidate geometry for every candidate, cap carried age at two. This is conservative recovery, not full optical-flow tracking.
- Record the internal V7.1 control in each CSV row, recovery attempts/kept/rejected and tracking counts, independent timing for camera trials, and source-aligned comparison MP4s.

## Scope and limits

Alternate camera search is enabled only for a single-batch scene whose baseline uses one camera; default two-second benchmark scenes fit this scope. Multi-shot or longer scenes retain V7.1 camera planning and use detail recovery only. This avoids introducing extra camera cuts during this experiment. Candidate selection is heuristic, not proof of the global optimum, and strict frame guards may reject all alternate cameras. Additional search may cost more time.

Do not merge based on a provisional pass alone. Inspect source-aligned motion at 5, 25, 60, 120 and 180 seconds, review per-frame regressions and compare speed. Desired targets (mean F1@4px 0.90, particle coverage 95%, thin match rate 80% at 180s) are stretch goals, not guaranteed acceptance criteria. 
