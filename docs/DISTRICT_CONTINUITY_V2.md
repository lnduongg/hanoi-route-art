# District continuity v2

The user's 16-second preview was verified as exactly 80 frames at 5 FPS (1920x1080). The initial comparison at 25s had Long Bien 75.16% coverage, 17/160 gap events; all 12 districts loaded. The prior narrow corridor rejected entire simplified edges even if useful parts were close to the target. V2 subdivides real directed road geometry, keeps the preceding node, allows bounded corridor expansion and short lookahead, uses edge samples in canvas selection, and reduces scores for missing coverage. It does not artificially draw across gaps or connect intersecting geometries without graph connectivity. Some contours and impossible road connections remain naturally disjoint.

Run:
```powershell
uv run python main.py district run --video data/input/bad_apple.mp4 --start 25 --duration 6 --fps 24
```
Output: output/districts/bad_apple_25s_144f_24fps_cinematic_v2/. Compare coverage, precision, gap counts, visual shapes, and frames.csv to v1. Scores have changed formula; length now uses projected geometry lengths on subdivided routes. Do not claim complete continuity or a speedup on real data before testing. Native FPS is the default, not 5 FPS. Higher FPS means more routing work, not faster processing. Source audio mux, scene-aware switching, cross-frame route optimization, and persistent cache remain unimplemented.

Five synthetic routing tests passed locally with equivalent resampling logic; full repository suite and actual Hanoi GraphML are not available in that runtime. Run unittest discovery in the project environment. No existing GraphML or PBF needs rebuilding. No new dependencies.
