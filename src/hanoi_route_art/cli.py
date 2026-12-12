"""Commands for map preparation and single-frame rendering."""
import argparse
from pathlib import Path
from time import perf_counter
from .config import PRESETS, OUTPUT_DIR, load_preset


def map_command(args):
    from .map_engine import load_map, road_edges
    preset = load_preset(args.preset)
    graph, _, bounds = load_map(
        preset, download=True, pbf=args.pbf, source_pbf=args.source_pbf,
        boundary_file=args.boundary, prepare_only=args.no_render
    )
    if not args.no_render:
        from .renderer import render
        render(road_edges(graph),[],[],bounds,OUTPUT_DIR/f"{preset.key}_map.png")


def image_command(args):
    import networkx as nx
    from dataclasses import replace
    from .viewport import fit_art_bounds, pad_bounds
    from .contour_engine import DEFAULT_IMAGE, create_demo_image, read_paths, resample_contour
    from .map_engine import load_map, road_edges
    from .routing_engine import FastContourRouter
    from .renderer import render
    start = perf_counter()
    preset = load_preset(args.preset)
    image = args.input or DEFAULT_IMAGE
    if args.input is None:
        create_demo_image()
    if not image.is_file():
        raise FileNotFoundError(image)
    graph,boundary,bounds = load_map(preset)
    edges = road_edges(graph)
    art_bounds = bounds
    full_city = preset.key == "full_hanoi"
    if full_city:
        if boundary is None:
            raise ValueError(
                f"Full Hanoi art fitting needs {preset.boundary_path}; restore the saved boundary"
            )
        print("[LAYOUT] Searching for a fixed interior art viewport...", flush=True)
        art_bounds = fit_art_bounds(
            boundary, [(data["x"],data["y"]) for _,data in graph.nodes(data=True)]
        )
        scale = (art_bounds[1]-art_bounds[0])/(bounds[1]-bounds[0])
        # Keep approximately the same image-space routing resolution.
        preset = replace(preset, spacing_m=max(180.,preset.spacing_m*scale),
                         tolerance_m=max(50.,preset.tolerance_m*scale))
        print(f"[LAYOUT] Art viewport: {(art_bounds[1]-art_bounds[0])/1000:.2f} x "
              f"{(art_bounds[3]-art_bounds[2])/1000:.2f} km")
        print(f"[LAYOUT] Spacing: {preset.spacing_m:.1f} m | "
              f"Tolerance: {preset.tolerance_m:.1f} m")
    elif args.view not in (None, "city"):
        raise ValueError("--view art/both is only available with full_hanoi")
    targets,original,removed = read_paths(image,art_bounds,boundary,args.invert)
    router = FastContourRouter(graph,edges,preset) if targets else None
    setup = perf_counter()
    geometries,debug_targets = [],[]
    total = 0.
    closed_count = open_count = skipped = far = 0
    for i,(points,closed) in enumerate(targets,1):
        debug_targets.append(points)
        waypoints = resample_contour(points,preset.spacing_m)
        runs,rejected = router.snap_runs(waypoints,closed)
        far += rejected
        if not runs:
            skipped += 1
        for way,nodes,expect_closed in runs:
            try:
                route,lines,length = router.route(way,nodes,expect_closed)
            except nx.NetworkXNoPath:
                print(f"[WARNING] Contour {i}: no connected route; skipped")
                skipped += 1
                continue
            if not route:
                skipped += 1
                continue
            geometries.extend(lines)
            total += length
            if expect_closed:
                closed_count += 1
            else:
                open_count += 1
        print(f"[ROUTE] Contour {i}/{len(targets)}")
    routing = perf_counter()
    stem = f"{image.stem}_{preset.key}"
    if full_city:
        view = args.view or "both"
        if view in ("both","city"):
            render(edges,geometries,debug_targets,bounds,
                   OUTPUT_DIR/f"{stem}_fit.png",OUTPUT_DIR/f"{stem}_fit_debug.png",
                   road_width=0.18,road_alpha=0.35,route_color="#60a5fa",route_width=2.6)
        if view in ("both","art"):
            render(edges,geometries,debug_targets,pad_bounds(art_bounds),
                   OUTPUT_DIR/f"{stem}_fit_zoom.png",OUTPUT_DIR/f"{stem}_fit_zoom_debug.png",
                   road_width=0.30,road_alpha=0.55,route_color="#60a5fa",route_width=2.6)
    else:
        render(edges,geometries,debug_targets,bounds,
               OUTPUT_DIR/f"{stem}.png",OUTPUT_DIR/f"{stem}_debug.png")
    end = perf_counter()
    print(f"[CONTOUR] Removed frame-border segments: {removed}")
    print(f"[CONTOUR] Image contours: {original}; target paths after clipping: {len(targets)}")
    print(f"[ROUTE] Valid closed: {closed_count}; valid open: {open_count}; skipped paths: {skipped}")
    print(f"[ROUTE] Waypoints too far from roads: {far}")
    print(f"[ROUTE] Total length: {total/1000:.3f} km")
    print(f"[PERFORMANCE] Setup: {setup-start:.3f}s | Routing: {routing-setup:.3f}s | Render: {end-routing:.3f}s | Total: {end-start:.3f}s")
    if original and not geometries:
        print("[WARNING] No route geometry rendered; inspect debug image and preset")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Hanoi Route Art engine")
    sub = parser.add_subparsers(dest="command",required=True)
    pmap = sub.add_parser("map",help="prepare a map and optional preview")
    pmap.add_argument("--preset",choices=PRESETS,default="urban")
    source = pmap.add_mutually_exclusive_group()
    source.add_argument("--pbf",type=Path,help="already-extracted Hanoi-area PBF (full_hanoi only)")
    source.add_argument("--source-pbf",type=Path,help="regional/country PBF to extract locally (full_hanoi only)")
    pmap.add_argument("--boundary",type=Path,help="local Hanoi boundary GeoJSON, with either PBF option")
    pmap.add_argument("--no-render",action="store_true")
    pmap.set_defaults(handler=map_command)
    pimage = sub.add_parser("image",help="render contours from a single image")
    pimage.add_argument("--preset",choices=PRESETS,default="urban")
    pimage.add_argument("--input",type=Path,help="image path; defaults to generated star")
    pimage.add_argument("--invert",action="store_true")
    pimage.add_argument("--view",choices=("both","city","art"),
                        help="full_hanoi output: both (default), city overview, or art zoom")
    pimage.set_defaults(handler=image_command)
    from .district_cli import add_district_commands
    add_district_commands(sub)
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
        parser.exit(1,f"[ERROR] {exc}\n")


if __name__ == "__main__":
    main()
