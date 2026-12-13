# V6.9 — Multi-scene benchmark and adaptive profile selection

V6.9 branches from V6.7, not V6.8. It preserves the V6.6 and V6.7 solvers,
full-Hanoi camera search, real-road topology and English cartography.
It is a benchmark/controller, not yet the production V7 engine.

## Windows commands

Keep your existing local GraphML, historical district boundary, video and
index cache. From the repository root:

```powershell
git fetch origin
git switch --track origin/feature/global-v69
uv run python -m unittest discover -s tools -p "test_v69_benchmark.py" -v
```

If the branch already exists locally, use `git switch feature/global-v69`.

Start with two new windows (96 source frames, 192 profile-frame evaluations):

```powershell
uv run python tools/v69_benchmark.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 60 --duration 2 --fps 24 --output output/v69_benchmark
```

Then run the five-window suite, keeping the same output directory:

```powershell
uv run python tools/v69_benchmark.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --starts 5 25 60 120 180 --duration 2 --fps 24 --output output/v69_benchmark
```

Times are representative sampling windows, not automatically detected scene
cuts or a verified categorization of the source. The 25-second reference
window provides continuity with the earlier benchmark. Both engines use
the same source time, FPS, graph and block duration. The runner uses the
engines' nearest source-frame sampling convention and assumes CFR input.
Use other time windows with `--starts` if visual inspection warrants it.

## Results

- `report.json`: atomic progress report, per-scene decisions and both engines'
  measured metrics, frame-local regressions and completion counts.
- `summary.csv`: compact summary of the completed requested suite.
- `scene_<id>/v66/` and `scene_<id>/v67/`: original engine previews, frame
  CSVs, metrics, plans and validated checkpoints. Scene IDs are deterministic
  hashes of start/count/FPS; the report maps them to timestamps.
- `scene_<id>/comparison.mp4`: silent side-by-side Source / V6.6 / V6.7 with
  the selected profile labeled. No source frames or audio are added to Git.
- `scene_<id>/selection.json`: chosen preview path, guard results and metrics.

The runner chooses V6.6 only when its measured planning time is lower and
its frame-local coverage, precision, fine F1, routed/closed counts, quality
gate, same-camera temporal mean and aggregate repeated-length ratio do not
regress versus V6.7. Otherwise it retains V6.7. If a camera plan differs or
the selected output has incomplete contours, unclosed contours, missing or
failed frames, or V6.7 regresses versus V6.6, the scene is marked REVIEW.
A passing comparison is not a perceptual guarantee; examine the triptych
and source-aligned motion.

This is **measured profile selection**: both engines are run before selection.
It is not an online complexity predictor, nor does it save total computation
on the first benchmark. The resulting report is evidence for a future
single-pass adaptive policy. No change has been made to the map-render UI.

## Resume / cache

Reissue the same command after interruption. Each completed engine/window
is cached independently. Cache hits require matching graph/video/boundary
content hashes, engine source hashes, dependency versions, FPS and timing
settings, matching artifact SHA-256 hashes and a valid frame/plan/metrics
and preview decode check. Existing graph index caches are reused by the
underlying engines. A partially processed engine is rerun from the start
of that window; intermediate individual routing frames are not checkpointed.
Stale complete outputs are archived when replaced by validated new ones.
Failed partial directories are retained for diagnosis. Use `--force` to
repeat the benchmark instead of reusing completed outputs, or
`--no-comparison` to skip the diagnostic triptych. Do not run simultaneous
writers into the same output directory.

Independent windows reset previous-camera state, temporal reuse and area
history. The output is not a stitched full-length production video. Do not
render the full video yet: first review the multi-scene results and use them
to design the adaptive production policy. No speedup or quality target
is asserted until the real-data benchmark has run.

The unit tests use synthetic metrics and mocked child processes/preview
validation for checkpoint tests. Actual Hanoi performance and output video
quality require local testing. Use source material you have permission
to process/publish.
