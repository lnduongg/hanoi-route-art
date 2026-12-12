"""Cache walking graphs and preserve a stable geographic viewport."""
from pathlib import Path
from .config import MAP_DIR, CACHE_DIR, OUTPUT_DIR, NETWORK_TYPE, CRS, MASK_WIDTH, MASK_HEIGHT


def fit_bounds(extent, aspect=MASK_WIDTH / MASK_HEIGHT, padding=1.04, fixed_width=None):
    xmin, ymin, xmax, ymax = extent
    if aspect <= 0 or xmax <= xmin or ymax <= ymin or padding <= 0:
        raise ValueError("Invalid viewport extent")
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    if fixed_width is not None:
        width = fixed_width
    else:
        width = max((xmax - xmin) * padding, (ymax - ymin) * padding * aspect)
    height = width / aspect
    return cx-width/2, cx+width/2, cy-height/2, cy+height/2


def initialize():
    import osmnx as ox
    for path in (MAP_DIR, CACHE_DIR, OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = CACHE_DIR
    ox.settings.log_console = True


def checked_polygon(frame):
    polygon = frame.geometry.union_all()
    if polygon.is_empty or not polygon.is_valid or polygon.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("Expected a valid administrative Polygon or MultiPolygon")
    return polygon


def boundary_for(preset, download, boundary_file=None):
    import geopandas as gpd
    import osmnx as ox
    if boundary_file is not None:
        frame = gpd.read_file(boundary_file).to_crs("EPSG:4326")
    elif preset.boundary_path.exists():
        frame = gpd.read_file(preset.boundary_path).to_crs("EPSG:4326")
    elif download:
        frame = ox.geocoder.geocode_to_gdf(preset.boundary_osmid, by_osmid=True).to_crs("EPSG:4326")
        checked_polygon(frame)
        # Store only geometry, not nested geocoder metadata.
        frame[["geometry"]].to_file(preset.boundary_path, driver="GeoJSON")
    else:
        return None, None
    return frame, checked_polygon(frame)


def load_map(preset, *, download=False, pbf=None, source_pbf=None, boundary_file=None, prepare_only=False):
    import osmnx as ox
    initialize()
    if pbf is not None and source_pbf is not None:
        raise ValueError("Use either --pbf or --source-pbf, not both")
    offline = pbf is not None or source_pbf is not None
    if (offline or boundary_file is not None) and not preset.boundary_osmid:
        raise ValueError("PBF and boundary options are only for full_hanoi")
    if boundary_file is not None and not offline:
        raise ValueError("--boundary requires --pbf or --source-pbf")
    for path in (pbf, source_pbf, boundary_file):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(path)
    if preset.graph_path.exists():
        if offline or boundary_file is not None:
            raise ValueError("Map cache already exists; move it aside before importing a new source")
        print(f"[MAP] Loading saved map: {preset.graph_path}")
        graph = ox.io.load_graphml(filepath=preset.graph_path)
        frame = boundary_for(preset, False)[0] if preset.boundary_osmid else None
        if preset.boundary_osmid and frame is None:
            print("[WARNING] Boundary cache missing; using road extent without boundary clipping")
    else:
        if not download:
            raise FileNotFoundError(f"{preset.graph_path} missing. Run the map command for {preset.key} first.")
        frame = None
        if preset.boundary_osmid:
            # Offline mode never fetches a boundary or calls Overpass.
            frame, polygon = boundary_for(preset, not offline, boundary_file)
            if offline:
                if polygon is None:
                    raise FileNotFoundError(
                        f"Offline mode needs {preset.boundary_path} or --boundary <Hanoi GeoJSON>"
                    )
                if not hasattr(ox.graph, "graph_from_pbf"):
                    raise RuntimeError("PBF import requires OSMnx 2.2 or newer")
                if source_pbf is not None:
                    from .offline_map import extract_highways
                    pbf = extract_highways(source_pbf, polygon.bounds, MAP_DIR, preset.name)
                print(f"[MAP] Importing local PBF: {pbf}", flush=True)
                graph = ox.graph.graph_from_pbf(pbf, network_type=NETWORK_TYPE,
                                                simplify=False, retain_all=True)
                if graph.number_of_edges() == 0:
                    raise RuntimeError("No walkable roads in PBF")
                print("[MAP] Trimming graph to Hanoi administrative polygon...", flush=True)
                graph = ox.truncate.truncate_graph_polygon(graph, polygon)
                if graph.number_of_edges() == 0:
                    raise RuntimeError("No walkable roads inside Hanoi boundary")
                print("[MAP] Retaining largest component and simplifying...", flush=True)
                graph = ox.truncate.largest_component(graph, strongly=False)
                graph = ox.simplification.simplify_graph(graph)
                if boundary_file is not None and Path(boundary_file).resolve() != preset.boundary_path.resolve():
                    frame[["geometry"]].to_file(preset.boundary_path, driver="GeoJSON")
            else:
                print("[MAP] Large Hanoi relation download via Overpass; may take substantial time/RAM")
                previous = ox.settings.max_query_area_size
                try:
                    ox.settings.max_query_area_size = min(previous, 250_000_000)
                    graph = ox.graph.graph_from_polygon(polygon, network_type=NETWORK_TYPE,
                                                       simplify=True, retain_all=False)
                finally:
                    ox.settings.max_query_area_size = previous
        else:
            graph = ox.graph.graph_from_point(preset.center, dist=preset.distance_m,
                                              dist_type="bbox", network_type=NETWORK_TYPE,
                                              simplify=True, retain_all=False)
        if graph.number_of_edges() == 0:
            raise RuntimeError("No walkable road edges found")
        print("[MAP] Saving GraphML (large graphs may take time)...", flush=True)
        temp = preset.graph_path.with_suffix(".tmp.graphml")
        try:
            ox.io.save_graphml(graph, filepath=temp)
            temp.replace(preset.graph_path)
        finally:
            temp.unlink(missing_ok=True)
        print(f"[MAP] Saved: {preset.graph_path}")
    if graph.number_of_edges() == 0:
        raise RuntimeError("Empty road graph")
    print(f"[MAP] {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} directed edges")
    if prepare_only:
        print("[MAP] Preparation complete; projection deferred to rendering.", flush=True)
        return graph, None, None
    graph = ox.projection.project_graph(graph, to_crs=CRS)
    polygon = checked_polygon(frame.to_crs(CRS)) if frame is not None else None
    if polygon is None:
        xs = [d["x"] for _, d in graph.nodes(data=True)]
        ys = [d["y"] for _, d in graph.nodes(data=True)]
        extent = min(xs), min(ys), max(xs), max(ys)
    else:
        extent = polygon.bounds
    bounds = fit_bounds(extent, padding=preset.padding, fixed_width=preset.viewport_width_m)
    print(f"[VIEWPORT] {(bounds[1]-bounds[0])/1000:.2f} x {(bounds[3]-bounds[2])/1000:.2f} km")
    ox.settings.log_console = False
    return graph, polygon, bounds


def road_edges(graph):
    import osmnx as ox
    return ox.convert.graph_to_gdfs(graph, nodes=False, fill_edge_geometry=True)
