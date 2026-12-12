
import argparse
import math
import networkx as nx
from pathlib import Path

from main import (
    initialize,
    load_or_download_map,
    OUTPUT_DIR
)

from image_test import (
    create_demo_image,
    load_mask,
    create_map_bounds,
    add_roads,
    DEFAULT_IMAGE
)

import cv2
import numpy as np
import osmnx as ox
import matplotlib.pyplot as plt

from shapely.geometry import LineString
from matplotlib.collections import LineCollection


# ==========================================
# CONFIGURATION
# ==========================================

WAYPOINT_SPACING = 180.0
CONTOUR_TOLERANCE = 50.0
CONTOUR_SIMPLIFY = 2.0
MIN_CONTOUR_AREA = 40.0

BACKGROUND_COLOR = "#10151c"
ROAD_COLOR = "#46515e"
ROUTE_COLOR = "#4285f4"
AVOID_DEAD_ENDS = True

# ==========================================
# CONTOUR EXTRACTION
# ==========================================

def extract_contours(mask):

    if mask.all() or not mask.any():
        return []

    binary = mask.astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    results = []

    for contour in contours:

        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue

        simplified = cv2.approxPolyDP(
            contour,
            CONTOUR_SIMPLIFY,
            True
        )

        points = simplified.reshape(-1, 2)

        if len(points) >= 3:
            results.append(points)

    print(f"[CONTOUR] Found {len(results)} contours")

    return results


# ==========================================
# PIXEL TO WORLD COORDINATES
# ==========================================

def contour_to_world(contour, bounds, mask_shape):

    left, right, bottom, top = bounds
    height, width = mask_shape

    x = left + (
        (contour[:, 0] + 0.5) / width
    ) * (right - left)

    y = top - (
        (contour[:, 1] + 0.5) / height
    ) * (top - bottom)

    points = np.column_stack((x, y))

    # Close the contour.
    points = np.vstack((points, points[0]))

    return points


# ==========================================
# WAYPOINT GENERATION
# ==========================================

def resample_contour(points):

    result = [points[0]]

    for start, end in zip(points, points[1:]):

        distance = np.linalg.norm(end - start)

        count = max(
            1,
            math.ceil(distance / WAYPOINT_SPACING)
        )

        for i in range(1, count + 1):

            point = start + (
                end - start
            ) * (i / count)

            result.append(point)

    return np.asarray(result)


# ==========================================
# WEIGHTED CONTOUR ROUTING
# ==========================================

def create_snap_graph(graph):

    if not AVOID_DEAD_ENDS:
        return graph

    # Create a simple undirected graph.
    simple_graph = nx.Graph(graph)

    simple_graph.remove_edges_from(
        list(nx.selfloop_edges(simple_graph))
    )

    # Remove dead-end branches recursively.
    core = nx.k_core(simple_graph, k=2)

    if core.number_of_nodes() == 0:
        return graph

    snap_graph = graph.subgraph(core.nodes).copy()

    print("\n========== SNAP GRAPH ==========")
    print(f"Original nodes: {graph.number_of_nodes():,}")
    print(f"Available nodes: {snap_graph.number_of_nodes():,}")
    print(
        f"Excluded nodes: "
        f"{graph.number_of_nodes() - snap_graph.number_of_nodes():,}"
    )
    print("================================")

    return snap_graph

def generate_contour_route(
    graph,
    waypoints,
    edges,
    samples,
    lengths,
    snap_graph
):

    nodes = ox.distance.nearest_nodes(
        snap_graph,
        X=waypoints[:, 0],
        Y=waypoints[:, 1]
    )

    full_route = [int(nodes[0])]
    geometries = []
    total_length = 0.0

    segment_count = len(nodes) - 1

    for i in range(segment_count):

        origin = int(nodes[i])
        destination = int(nodes[i + 1])

        if origin == destination:
            continue

        target = LineString([
            waypoints[i],
            waypoints[i + 1]
        ])

        distances = np.mean(
            [
                sample.distance(target).to_numpy()
                for sample in samples
            ],
            axis=0
        )

        costs = lengths * (
            1.0 +
            (distances / CONTOUR_TOLERANCE) ** 2
        )

        for (u, v, key), cost in zip(
            edges.index,
            costs
        ):

            graph.edges[u, v, key][
                "contour_cost"
            ] = float(cost)

        route = ox.routing.shortest_path(
            graph,
            origin,
            destination,
            weight="contour_cost"
        )

        if route is None:
            raise RuntimeError(
                f"No valid route for segment {i + 1}"
            )

        route_edges = ox.routing.route_to_gdf(
            graph,
            route,
            weight="contour_cost"
        )

        geometries.extend(
            route_edges.geometry.tolist()
        )

        total_length += route_edges["length"].sum()

        if full_route[-1] != route[0]:
            raise RuntimeError("Disconnected route")

        full_route.extend(route[1:])

        print(
            f"[ROUTE] Segment "
            f"{i + 1}/{segment_count}"
        )

    if len(full_route) < 2:
        print("[WARNING] Contour too small for road network")
        return [], [], 0.0

    continuous = all(
        graph.has_edge(u, v)
        for u, v in zip(full_route, full_route[1:])
    )

    closed = full_route[0] == full_route[-1]

    if not continuous or not closed:
        raise RuntimeError("Contour validation failed")

    print(f"[ROUTE] Continuous: {continuous}")
    print(f"[ROUTE] Closed contour: {closed}")
    print(f"[ROUTE] Length: {total_length / 1000:.3f} km")

    return full_route, geometries, total_length


# ==========================================
# RENDERING
# ==========================================

def render_contours(
    edges,
    geometries,
    targets,
    bounds
):

    left, right, bottom, top = bounds

    fig = plt.figure(
        figsize=(12, 8),
        facecolor=BACKGROUND_COLOR
    )

    ax = fig.add_axes([0, 0, 1, 1])

    ax.set_facecolor(BACKGROUND_COLOR)
    ax.set_aspect("equal")
    ax.set_axis_off()

    add_roads(
        ax,
        edges,
        ROAD_COLOR,
        0.65,
        1
    )

    # Draw actual route geometries.
    route_lines = [
        np.asarray(line.coords)
        for line in geometries
        if line.geom_type == "LineString"
        and not line.is_empty
    ]

    collection = LineCollection(
        route_lines,
        colors=ROUTE_COLOR,
        linewidths=2.5,
        capstyle="round",
        joinstyle="round",
        zorder=3
    )

    ax.add_collection(collection)

    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)

    fig.text(
        0.985,
        0.015,
        "Map data: OpenStreetMap contributors",
        color="#9ca3af",
        fontsize=8,
        ha="right"
    )

    clean_path = OUTPUT_DIR / "contour_route.png"

    fig.savefig(
        clean_path,
        dpi=160,
        facecolor=BACKGROUND_COLOR
    )

    # Draw original target outlines for debugging.
    for points in targets:

        ax.plot(
            points[:, 0],
            points[:, 1],
            color="#f59e0b",
            linestyle="--",
            linewidth=1.5,
            zorder=4
        )

    debug_path = OUTPUT_DIR / "contour_route_debug.png"

    fig.savefig(
        debug_path,
        dpi=160,
        facecolor=BACKGROUND_COLOR
    )

    plt.close(fig)

    print(f"[RENDER] Saved: {clean_path}")
    print(f"[RENDER] Saved: {debug_path}")


# ==========================================
# ENTRY POINT
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default=str(DEFAULT_IMAGE)
    )

    parser.add_argument(
        "--invert",
        action="store_true"
    )

    args = parser.parse_args()

    print("====================================")
    print("         HANOI ROUTE ART")
    print("        Contour Routing v0.1")
    print("====================================")

    initialize()
    create_demo_image()

    mask = load_mask(
        Path(args.image),
        invert=args.invert
    )

    graph = load_or_download_map()
    graph = ox.projection.project_graph(graph)
    snap_graph = create_snap_graph(graph)
    ox.settings.log_console = False

    edges = ox.convert.graph_to_gdfs(
        graph,
        nodes=False,
        fill_edge_geometry=True
    )

    bounds = create_map_bounds(graph)

    contours = extract_contours(mask)

    # Precompute road samples.
    samples = [
        edges.geometry.interpolate(
            fraction,
            normalized=True
        )
        for fraction in (0.1, 0.3, 0.5, 0.7, 0.9)
    ]

    lengths = edges["length"].to_numpy(dtype=float)

    all_geometries = []
    targets = []

    total_length = 0.0
    valid_routes = 0

    for i, contour in enumerate(contours, start=1):

        print(f"\n[CONTOUR] Processing {i}/{len(contours)}")

        points = contour_to_world(
            contour,
            bounds,
            mask.shape
        )

        waypoints = resample_contour(points)

        print(f"[CONTOUR] Waypoints: {len(waypoints)}")

        route, geometries, length = generate_contour_route(
            graph,
            waypoints,
            edges,
            samples,
            lengths,
            snap_graph
        )

        targets.append(points)

        if route:
            valid_routes += 1
            all_geometries.extend(geometries)
            total_length += length

    print("\n========== STATISTICS ==========")
    print(f"Target contours: {len(contours)}")
    print(f"Valid closed routes: {valid_routes}")
    print(f"Total length: {total_length / 1000:.3f} km")
    print("================================")

    render_contours(
        edges,
        all_geometries,
        targets,
        bounds
    )

    print("\n[SUCCESS] Contour generation completed!")


if __name__ == "__main__":
    main()
