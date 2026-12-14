# V7.5 — Geometry-aware global camera search

Experimental branch based on V7.4. The full indexed road graph remains the
search domain. No district restriction or artificial road connectors.

## Test and benchmark

From the repository root:

```powershell
uv run python -m unittest discover -s tests -v
uv run python tools/v75_feature_lab.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 25 180 --duration 2 --fps 24 --output output/v75_smoke
uv run python tools/compare_v75.py output/v75_smoke/report.json
uv run python tools/v75_feature_lab.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v75_benchmark
uv run python tools/compare_v75.py output/v75_benchmark/report.json
```

Use a new output directory for each retry. Optional baseline-only ablation:
`--v75-trials 0`. Default trial budget: two candidate cameras, five sampled
frames each, one complete trial for the best improving sample.

## Design

1. Keep the original V7.4 camera planning and its full directed-road,
   geometry and detail results as the independent control.
2. Reuse the global shortlist. If too few proposals exist, run the existing
   full-extent feature-aware search. Rank by road-subedge distance and
   tangent alignment. Proxy scores cannot prove connectivity.
3. Route representative frames of the two highest-ranked alternatives using
   the exact V7.4 stack. Keep candidates showing a sample objective gain.
4. Route the entire contiguous camera run with the most promising candidate.
   Reuse fresh pre-temporal geometry caches where available; never reuse
   sparse final paths as if they were temporally refined. Recompute detail
   and motion decisions in chronological order.
5. Accept only verified gains under the per-frame source-space fidelity,
   blank, thin/particle match, primary closure/completeness and within-run
   edge-overlap guard. Otherwise preserve the untouched V7.4 control.

Adjacent baseline blocks with the same camera are merged. In longer streaming
runs, groups crossing uncertain batch boundaries are locked to baseline to
avoid introducing extra cuts. This intentionally limits camera experiments
outside short scenes; a whole-video camera optimizer is not implemented.

## Output

- `comparison.mp4`: source / V7.4 control / V7.5.
- `preview.mp4`: real road geometry on the map, unchanged UI style.
- `plan.json`: baseline camera, ranked proxies, sample/full scores, guard
  reason, selected camera and elapsed trial time.
- `frames.csv`: source-aligned metrics and same-run V7.4 control columns.
- `report.json`: camera trial counts and quality/time metrics.

The minimum improvement threshold (.001 F1 or more feature matches without
F1 loss) and trial caps are experimental defaults. The strict guard may reject
every alternative. Trial work adds runtime; the 600 s benchmark stretch
target is not guaranteed. Review source-aligned motion and per-frame metrics
before merging. The result covers only the actual supplied graph extent.
