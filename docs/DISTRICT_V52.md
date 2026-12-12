# V5.2 — coherent routing (experimental)

V5.1 remains intact. Opt in with --engine v5 --routing-profile v52.
No new dependencies. All paths and repairs use directed OSM edges.

- Uniform arc-length sampling retains original contour bends in search corridors.
  Three beam states and six road candidates for rendering; two/four for planning.
  A tighter distance cost and stronger reversal penalty discourage detours.
- Repair missing runs with real road anchors, including a wrapped closed seam.
  Reject excessive detours, and do not connect separate source contours.
- Exact cyclic contour reuse and tightly gated near-contour reuse: only gap-free
  routes with at least 90% coverage and precision and 88 fit on the CURRENT target.
  Large source changes or blank transitions reset the previous route; ordinary
  motion does not. Camera changes clear history.
- Planning uses the V5.2 narrow search, a lower-tail sample score and a break penalty.
  The per-frame fit metric is unchanged. Sampling remains configurable.
- SQLite cache stores projected road geometry, district canvases and subdivided
  directed graphs; rebuild the lightweight KD-tree on load. Cache key includes
  source file metadata, code hashes, dependency versions and district subset.
  A cold run writes to cache/district_v52_prepared; subsequent runs should report
  a hit. Cache is local, not tracked; use --no-map-cache to bypass it or delete
  that directory to rebuild. No pickle. First-run disk use and actual warm speed
  require measurement.
- Cinematic V5.2 panel hides experimental fit; debug and CSV still report it.
  English interface and Vietnamese names remain unchanged.

## Benchmark (PowerShell)

    uv run python -m unittest tests.test_v5_engine tests.test_v5_profiles tests.test_v52_engine -v
    uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24 --engine v5 --routing-profile v52 --samples 2 --canvases 12 --skip-comparison

Run the same command twice for cold/warm cache comparison. The profile suffix
keeps the old fast and balanced output folders intact; copy the first timing.json
before the warm run overwrites it. Then try --samples 5 --canvases 20 on a longer
clip to evaluate district switching. Use --style debug to inspect original contours.

Review timing.json, frames.csv, plan.json and preview.mp4. New fields:
map_cache, approx_reused, repaired_intervals. wide_retries counts fallback attempts
for V5.2 (not wider beams). gaps now counts arc-length intervals, so compare
route_breaks, coverage, precision, missing_contour_fraction and closed_completed
before interpreting raw gaps. No guarantee of a closed route or increased fit on
sparse road networks. Full Hanoi/Windows benchmark is required before selecting
this profile for the final video.
