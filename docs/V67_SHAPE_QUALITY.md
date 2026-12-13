# V6.7 — Advanced Shape Quality

V6.6 is the measured baseline: 48 frames (25–27 s, 24 FPS), coverage
0.984944, precision 0.879943, fine F1 0.746727, 44 complete frames,
48/48 closed contours, zero missing/failed frames, planning 154.162 s,
and repeated length 249725.375 / 2376058.882 m (10.51%).
The new engine is opt-in; V6.6 remains available on the original branch.

## Run on Windows

From the repository root (retain the existing map, video and index cache):

```powershell
git fetch origin
git switch --track origin/feature/global-v67
uv run python -m unittest discover -s tools -p "test_v6[4567]*.py" -v
uv run python tools/v67_quality.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v67_24fps
uv run python tools/compare_v67.py --baseline output/v66_24fps --candidate output/v67_24fps
```

If the branch already exists locally, use `git switch feature/global-v67`.
Use the actual V6.6 output directory and identical camera, graph, source,
FPS and timing options. The result is a silent 1280x720 preview. The
English UI and historical district locator remain unchanged.

## Design

Only after V6.6 has planned the camera and selected its motion-aware
walks, try alternatives on selected traces. The baseline motion state
is independent of the refinement so camera planning does not change.

- Adaptive sampling: lower contour simplification tolerance (0.18 vs
  0.4 times tolerance), denser samples near corners (0.85 vs 1.6 times
  tolerance, subject to a minimum of 12 m). Use five separated candidates
  per anchor and a tighter corridor cost.
- Shape-aware routing: use the existing certified search and re-rank the
  returned paths by direction and lateral deviation; this is not an
  exact shortest path under the added direction cost.
- Cleanup: consider removing returning walks at the same real graph node,
  only if original contour quality and topology are maintained.
- Local refinement: target high-error stretches near approximately
  straight ordered contour arcs, with fixed graph endpoints. Try bounded
  certified rerouting and evaluate against the whole contour.
- Recovery: prioritize incomplete traces for alternate full routing.

The current source target is never replaced by a previous frame or a
smoothed proxy for scoring. The final frame guard rejects loss of
coverage, precision, fine F1, full or closed contours, and increases
in repeated length fraction; length growth is capped at 10% for a
nonempty baseline. It also prevents a frame-local drop of more than
0.03 in edge Jaccard against the preceding refined frame when the camera
is identical. This is not a guarantee of aggregate temporal improvement.
Routes use only existing directed graph edges, not artificial connectors.

Default budgets: 2 adaptive whole-contour attempts and 3 local searches
per frame, plus bounded loop cleanup. `--shape-reroutes 0 --shape-local 0`
isolates cleanup. `--no-shape-refine` disables all new shape changes while
retaining V6.6 behavior. Higher budgets may cost more planning time and
are not recommended until the initial benchmark passes.

## Acceptance

The comparison checks exact timestamps, contour counts, camera plan,
zero missing/failed frames, nonregressive per-frame quality and
completion, and aggregate repeat fraction. It reports measurable shape
improvement separately from regression acceptance. Stretch targets on
the 48-frame reference clip: precision >= 92%, fine F1 >= 80%, complete
48/48, repeat ratio <= 7%, planning <= 200 s. These are goals, not claims.

Metrics `shape_reroutes`, `shape_local_searches`, `shape_accepted`,
`shape_cleaned`, `shape_local_accepted`, `shape_adaptive_accepted`,
`shape_completed`, and `shape_rejected` describe the new pass.
The motion reuse counters still describe the V6.6 selection before
refinement; final edge Jaccard is measured from the displayed walks.
Segment search counters include both planning and refinement. Inspect
source-aligned motion and the sampled preview images, not only metrics.

The synthetic regression suite covers directed routing, adaptive corner
sampling, reverse-motion cost, guarded loop removal, completeness, frame
guards, and the disabled-refinement integration path. Full repository
tests and real Hanoi video acceptance must be run on checkout.
No new dependency or map data format is introduced.

After the 25–27 s comparison, use other scenes (e.g. 5–7, 60–62, 120–122 s)
with paired V6.6 and V6.7 outputs and identical settings. Do not start a
full video render until the visual and temporal results are acceptable.
