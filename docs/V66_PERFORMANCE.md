# V6.6 — Certified high-performance routing

V6.5 measured baseline: 48 frames (25–27 s, 24 FPS), planning 283.258 s,
coverage 0.9849, precision 0.8799, fine F1 0.7467, 44 complete frames,
48/48 closed contours, zero missing/failed frames, 105 reused fragments.
Segment searches consumed 229.669 s across 51,682 misses (546 hits).

## Run on Windows

From the repo root after checking out `feature/global-v66`:

```powershell
uv run python -m unittest discover -s tools -p "test_v6[456]*.py" -v
uv run python tools/v66_fast.py --graph data/maps/hanoi_full_walk.graphml --video data/input/bad_apple.mp4 --start 25 --duration 2 --fps 24 --output output/v66_24fps
uv run python tools/compare_v66.py --baseline output/v65_24fps --candidate output/v66_24fps
```

Use the exact V6.5 output directory and the same camera options, resolution,
FPS, video and graph. Warm the existing prepared graph index for fair timing.
No new dependency, map download, index format, UI, motion, or camera changes.
Existing V6.5 scripts retain their default solver. The preview is silent.

Ablation (optional): run the same V6.6 command with `--full-search` and a
different output path to use the original V6.5 local search. Use
`--corridor-factor 1.5`, `2.0` or `2.5` to benchmark different initial
radii. The default 2.5 was selected on two smaller real graph fixtures.

## Algorithm

For each segment search, first restrict to a narrower induced subgraph that
includes candidate endpoints, preserving the original directed road edges
and weights. Compute Dijkstra distances from each source. Every route that
leaves this subgraph must traverse a first outgoing boundary arc. Its cost
is at least the shortest internal distance to that arc's tail plus the arc
weight; subsequent weights are nonnegative. If every requested distance is
strictly smaller than the minimum such exit cost (with numerical margin),
the narrow result is an exact shortest path within the original full
corridor. If no exit is reachable, even missing destinations are certified.
Otherwise re-run only the uncertified sources on the original V6.5 solver.
Do not add straight-line shortcuts. Equal-cost paths within the narrow graph
can have different tie-breaking, so the full video quality guard remains
necessary. This uses SciPy and NumPy only.

The segment cache and motion-aware reuse remain unchanged; an optional
solver injection is added to SegmentMemo. Do not parallelize camera
evaluation yet: isolate the performance change and preserve planning order.
Metrics include certified/fallback source counts, narrow/full search calls,
and their durations. Counters include candidate-camera planning, not only
displayed frames.

## Validation and acceptance

Isolated local checks using the V6.4 local_search reference passed four
unit tests covering directed reachability, an outside detour, disconnection,
and 100 randomized directed-grid queries. The committed suite also adds a
segment-memo integration test; run the full suite on checkout.

In a local Linux harness, 400 deterministic synthetic segment queries on
the supplied real Hoan Kiem 1500 graph (20,929 densified nodes, 46,304
directed edges) took 1.449 s baseline vs 0.739 s certified (1.96x).
On the supplied urban 5000 graph (230,038 nodes, 500,114 directed edges)
the repeated measurement was 1.838 s vs 0.849 s (2.17x). Tolerances
40/72/114/216 m and the V6.5 six-candidate rule were used; all destination
sets, costs (within floating point tolerance) and path node sequences
matched the reference on both fixtures. These are routing microbenchmarks,
not full Hanoi video benchmarks or predictions of exact wall time on Windows.
The full graph and video acceptance benchmark has not been run in this change.

Acceptance: zero missing/failed frames, no loss of complete or closed
contours; coverage/precision within 0.5 points and fine F1 within 1 point of
V6.5. Seek lower total planning time (goal 100–180 s, not guaranteed),
retain temporal reuse, and inspect source-aligned motion. QUALITY and
PERFORMANCE are reported independently. If the full benchmark regresses,
use the original V6.5 backend and compare diagnostic counts before tuning.
