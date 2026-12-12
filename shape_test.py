
from main import initialize, load_or_download_map, OUTPUT_DIR

import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox

from shapely.geometry import LineString


# ==========================================
# CONFIGURATION
# ==========================================

SHAPE_TOLERANCE = 80.0

SHAPE_IMAGE_PATH = OUTPUT_DIR / "shape_h.png"
DEBUG_IMAGE_PATH = OUTPUT_DIR / "shape_h_debug.png"

# Relative position inside the map
SHAPE_LEFT = 0.30
SHAPE_RIGHT = 0.62
SHAPE_BOTTOM = 0.14
SHAPE_TOP = 0.38


# ==========================================
# TARGET SHAPE
# ==========================================

def create_target_shape(graph):
    xs = [data["x"] for _, data in graph.nodes(data=True)]
    ys = [data["y"] for _, data in graph.nodes(data=True)]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    width = xmax - xmin
    height = ymax - ymin

    left = xmin + width * SHAPE_LEFT
    right = xmin + width * SHAPE_RIGHT

    bottom = ymin + height * SHAPE_BOTTOM
    top = ymin + height * SHAPE_TOP
    middle = (bottom + top) / 2

    points = {
        "TL": (left, top),
        "ML": (left, middle),
        "BL": (left, bottom),
        "TR": (right, top),
        "MR": (right, middle),
        "BR": (right, bottom),
    }

    # Continuous traversal of the letter H.
    # Some strokes must be visited twice.
    sequence = [
        "TL",
        "ML",
        "BL",
        "ML",
        "MR",
        "TR",
        "MR",
        "BR",
    ]

    return points, sequence


# ==========================================
# SNAP TARGET POINTS TO REAL ROADS
# ==========================================

def snap_waypoints(graph, points):
    names = list(points)

    node_ids = ox.distance.nearest_nodes(
        graph,
        X=[points[name][0] for name in names],
        Y=[points[name][1] for name in names]
    )

    snapped = dict(zip(names, node_ids))

    if len(set(snapped.values())) != len(points):
        raise RuntimeError(
            "Some waypoints share the same road node."
        )

    for name, node in snapped.items():
        print(f"[WAYPOINT] {name}: {node}")

    return snapped


# ==========================================
# SHAPE WEIGHTED ROUTING
# ==========================================

def generate_shape_route(graph, points, sequence):

    snapped = snap_waypoints(graph, points)

    edges = ox.convert.graph_to_gdfs(
        graph,
        nodes=False,
        fill_edge_geometry=True
    )

    # Sample each real road geometry at
    # three positions along its length.
    samples = [
        edges.geometry.interpolate(
            fraction,
            normalized=True
        )
        for fraction in (0.2, 0.5, 0.8)
    ]

    lengths = edges["length"].to_numpy(dtype=float)

    full_route = []
    route_geometries = []
    total_length = 0.0

    segment_count = len(sequence) - 1

    for i in range(segment_count):

        start = sequence[i]
        end = sequence[i + 1]

        print(
            f"[ROUTE] Segment {i + 1}/{segment_count}: "
            f"{start} -> {end}"
        )

        target_line = LineString([
            points[start],
            points[end]
        ])

        distances = np.mean(
            [
                sample.distance(target_line).to_numpy()
                for sample in samples
            ],
            axis=0
        )

        costs = lengths * (
            1.0 + (distances / SHAPE_TOLERANCE) ** 2
        )

        # Assign a custom routing cost to every edge.
        for (u, v, key), cost in zip(edges.index, costs):
            graph.edges[u, v, key]["shape_cost"] = float(cost)

        origin = snapped[start]
        destination = snapped[end]

        segment_route = ox.routing.shortest_path(
            graph,
            origin,
            destination,
            weight="shape_cost"
        )

        if segment_route is None:
            raise RuntimeError(
                f"No valid route: {start} -> {end}"
            )

        # Extract actual road geometries before
        # changing costs for the next segment.
        segment_edges = ox.routing.route_to_gdf(
            graph,
            segment_route,
            weight="shape_cost"
        )

        route_geometries.extend(
            segment_edges.geometry.tolist()
        )

        total_length += segment_edges["length"].sum()

        if not full_route:
            full_route.extend(segment_route)
        else:
            if full_route[-1] != segment_route[0]:
                raise RuntimeError("Disconnected route.")

            full_route.extend(segment_route[1:])

    # Verify that every consecutive node pair
    # is connected by an actual directed edge.
    is_continuous = all(
        graph.has_edge(u, v)
        for u, v in zip(full_route, full_route[1:])
    )

    if not is_continuous:
        raise RuntimeError("Route continuity check failed.")

    print("\n========== SHAPE STATISTICS ==========")
    print("Target shape: H")
    print(f"Route nodes: {len(full_route)}")
    print(f"Edge traversals: {len(full_route) - 1}")
    print(f"Route length: {total_length / 1000:.3f} km")
    print(f"Continuous route: {is_continuous}")
    print("======================================")

    return full_route, route_geometries


# ==========================================
# RENDERING
# ==========================================

def render_shape(graph, route, geometries, points, sequence, image_path=SHAPE_IMAGE_PATH, debug_path=DEBUG_IMAGE_PATH):

    fig, ax = ox.plot.plot_graph(
        graph,
        figsize=(10, 10),
        bgcolor="#10151c",
        node_size=0,
        edge_color="#46515e",
        edge_linewidth=0.7,
        show=False,
        close=False
    )

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    # Render the real road geometries.
    for geometry in geometries:
        x, y = geometry.xy

        ax.plot(
            x,
            y,
            color="#4285f4",
            linewidth=3,
            solid_capstyle="round",
            zorder=3
        )

    start = graph.nodes[route[0]]
    end = graph.nodes[route[-1]]

    ax.scatter(
        start["x"], start["y"],
        s=90,
        color="#22c55e",
        edgecolors="white",
        zorder=5
    )

    ax.scatter(
        end["x"], end["y"],
        s=90,
        color="#ef4444",
        edgecolors="white",
        zorder=5
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    fig.text(
        0.98,
        0.015,
        "Map data: OpenStreetMap contributors",
        color="#9ca3af",
        fontsize=8,
        ha="right"
    )

    # Save clean result.
    fig.savefig(
        image_path,
        dpi=200,
        facecolor=fig.get_facecolor()
    )

    # Draw the ideal target shape for comparison.
    target_x = [points[name][0] for name in sequence]
    target_y = [points[name][1] for name in sequence]

    ax.plot(
        target_x,
        target_y,
        color="#f59e0b",
        linestyle="--",
        linewidth=1.5,
        zorder=4
    )

    for name, (x, y) in points.items():
        ax.scatter(
            x, y,
            s=25,
            color="#f59e0b",
            zorder=6
        )

        ax.annotate(
            name,
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            color="#f59e0b",
            fontsize=8,
            zorder=7
        )

    # Save diagnostic version.
    fig.savefig(
        debug_path,
        dpi=200,
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    print(f"[RENDER] Saved: {image_path}")
    print(f"[RENDER] Saved: {debug_path}")


# ==========================================
# ENTRY POINT
# ==========================================

def main():
    print("====================================")
    print("         HANOI ROUTE ART")
    print("         Shape Routing v0.1")
    print("====================================")

    initialize()

    graph = load_or_download_map()

    # Use projected coordinates measured in meters.
    graph = ox.projection.project_graph(graph)

    points, sequence = create_target_shape(graph)

    route, geometries = generate_shape_route(
        graph,
        points,
        sequence
    )

    render_shape(
        graph,
        route,
        geometries,
        points,
        sequence
    )

    print("\n[SUCCESS] Shape generation completed!")


if __name__ == "__main__":
    main()
