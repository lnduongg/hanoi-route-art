"""Faster contour routing using the existing Hanoi Route Art prototypes."""

import argparse
from pathlib import Path
from time import perf_counter

# Import main first: it configures Matplotlib's non-interactive backend.
from main import initialize, load_or_download_map, OUTPUT_DIR
from image_test import (
    DEFAULT_IMAGE, create_demo_image, load_mask, create_map_bounds, add_roads,
)
from contour_test import (
    create_snap_graph, extract_contours, contour_to_world, resample_contour,
    CONTOUR_TOLERANCE, BACKGROUND_COLOR, ROAD_COLOR, ROUTE_COLOR,
)

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
import osmnx as ox


class FastContourRouter:
    """Reuse road geometries and calculate the original cost in NumPy."""

    def __init__(self, graph, snap_graph, edges):
        self.graph = graph
        self.snap_graph = snap_graph
        self.lengths = edges["length"].to_numpy(dtype=float)
        self.geometries = edges.geometry.tolist()

        if not graph.is_multigraph() or not graph.is_directed():
            raise TypeError("Expected an OSMnx directed MultiDiGraph.")
        if not np.isfinite(self.lengths).all() or (self.lengths < 0).any():
            raise ValueError("Road lengths must be finite and non-negative.")
        if CONTOUR_TOLERANCE <= 0:
            raise ValueError("CONTOUR_TOLERANCE must be positive.")

        # Assign each directed edge a permanent row index just once.
        for i, (u, v, key) in enumerate(edges.index):
            graph.edges[u, v, key]["_fast_row"] = i

        # Match the five sampling fractions used in contour_test.py.
        sample_xy = []
        for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
            sample = edges.geometry.interpolate(fraction, normalized=True)
            sample_xy.append(np.column_stack((sample.x, sample.y)))

        samples = np.stack(sample_xy, axis=1)
        self.sample_x = np.ascontiguousarray(samples[:, :, 0])
        self.sample_y = np.ascontiguousarray(samples[:, :, 1])
        if not np.isfinite(samples).all():
            raise ValueError("Road samples contain invalid coordinates.")

    def segment_costs(self, start, end):
        # Euclidean distance from every sampled point to the finite segment.
        dx, dy = end - start
        denom = dx * dx + dy * dy
        px = self.sample_x - start[0]
        py = self.sample_y - start[1]
        if denom > 0:
            t = np.clip((px * dx + py * dy) / denom, 0.0, 1.0)
            distances = np.hypot(px - t * dx, py - t * dy)
        else:
            distances = np.hypot(px, py)

        mean_distance = distances.mean(axis=1)
        return self.lengths * (1.0 + (mean_distance / CONTOUR_TOLERANCE) ** 2)

    @staticmethod
    def best_row(parallel_edges, costs):
        return min(
            (data["_fast_row"] for data in parallel_edges.values()),
            key=lambda i: costs[i],
        )

    def route(self, waypoints):
        nodes = ox.distance.nearest_nodes(
            self.snap_graph, X=waypoints[:, 0], Y=waypoints[:, 1]
        )
        nodes = [int(node) for node in nodes]
        full_route = [nodes[0]]
        geometries = []
        total_length = 0.0
        segment_count = len(nodes) - 1

        for i in range(segment_count):
            origin, destination = nodes[i:i + 2]
            if origin == destination:
                continue

            costs = self.segment_costs(waypoints[i], waypoints[i + 1])

            # NetworkX passes all parallel edges for a MultiDiGraph pair.
            # Select the cheapest real directed edge for this segment.
            def weight(u, v, parallel_edges):
                return float(costs[self.best_row(parallel_edges, costs)])

            try:
                _, segment = nx.bidirectional_dijkstra(
                    self.graph, origin, destination, weight=weight
                )
            except nx.NetworkXNoPath as exc:
                raise RuntimeError(f"No valid route for segment {i + 1}") from exc

            if full_route[-1] != segment[0]:
                raise RuntimeError("Disconnected route")

            for u, v in zip(segment, segment[1:]):
                row = self.best_row(self.graph[u][v], costs)
                geometries.append(self.geometries[row])
                total_length += float(self.lengths[row])

            full_route.extend(segment[1:])

            if (i + 1) % 20 == 0 or i == segment_count - 1:
                print(f"[ROUTE] Segment {i + 1}/{segment_count}")

        if len(full_route) < 2:
            print("[WARNING] Contour too small for road network")
            return [], [], 0.0

        continuous = all(
            self.graph.has_edge(u, v)
            for u, v in zip(full_route, full_route[1:])
        )
        closed = full_route[0] == full_route[-1]
        if not continuous or not closed:
            raise RuntimeError("Contour validation failed")

        print(f"[ROUTE] Continuous: {continuous}")
        print(f"[ROUTE] Closed contour: {closed}")
        print(f"[ROUTE] Length: {total_length / 1000:.3f} km")
        return full_route, geometries, total_length


def render_fast(edges, geometries, targets, bounds):
    left, right, bottom, top = bounds
    fig = plt.figure(figsize=(12, 8), facecolor=BACKGROUND_COLOR)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BACKGROUND_COLOR)
    ax.set_aspect("equal")
    ax.set_axis_off()

    add_roads(ax, edges, ROAD_COLOR, 0.65, 1)
    lines = [np.asarray(line.coords) for line in geometries
             if line.geom_type == "LineString" and not line.is_empty]
    ax.add_collection(LineCollection(
        lines, colors=ROUTE_COLOR, linewidths=2.5,
        capstyle="round", joinstyle="round", zorder=3,
    ))
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    fig.text(0.985, 0.015, "Map data: OpenStreetMap contributors",
             color="#9ca3af", fontsize=8, ha="right")

    clean_path = OUTPUT_DIR / "contour_fast.png"
    debug_path = OUTPUT_DIR / "contour_fast_debug.png"
    fig.savefig(clean_path, dpi=160, facecolor=BACKGROUND_COLOR)
    for points in targets:
        ax.plot(points[:, 0], points[:, 1], color="#f59e0b",
                linestyle="--", linewidth=1.5, zorder=4)
    fig.savefig(debug_path, dpi=160, facecolor=BACKGROUND_COLOR)
    plt.close(fig)
    print(f"[RENDER] Saved: {clean_path}")
    print(f"[RENDER] Saved: {debug_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--invert", action="store_true")
    args = parser.parse_args()

    start = perf_counter()
    print("HANOI ROUTE ART | Fast Contour Routing v0.1")
    initialize()
    create_demo_image()
    mask = load_mask(Path(args.image), invert=args.invert)

    graph = load_or_download_map()
    graph = ox.projection.project_graph(graph)
    ox.settings.log_console = False
    snap_graph = create_snap_graph(graph)
    edges = ox.convert.graph_to_gdfs(graph, nodes=False, fill_edge_geometry=True)
    bounds = create_map_bounds(graph)
    router = FastContourRouter(graph, snap_graph, edges)
    setup_end = perf_counter()

    contours = extract_contours(mask)
    all_geometries, targets = [], []
    total_length = 0.0
    valid_routes = 0
    for i, contour in enumerate(contours, start=1):
        print(f"\n[CONTOUR] Processing {i}/{len(contours)}")
        points = contour_to_world(contour, bounds, mask.shape)
        waypoints = resample_contour(points)
        targets.append(points)
        print(f"[CONTOUR] Waypoints: {len(waypoints)}")
        route, geometries, length = router.route(waypoints)
        if route:
            all_geometries.extend(geometries)
            total_length += length
            valid_routes += 1

    routing_end = perf_counter()
    render_fast(edges, all_geometries, targets, bounds)
    render_end = perf_counter()

    print("\n========== STATISTICS ==========")
    print(f"Target contours: {len(contours)}")
    print(f"Valid closed routes: {valid_routes}")
    print(f"Total length: {total_length / 1000:.3f} km")
    print("\n========== PERFORMANCE ==========")
    print(f"Setup:   {setup_end - start:.3f} s")
    print(f"Routing: {routing_end - setup_end:.3f} s")
    print(f"Render:  {render_end - routing_end:.3f} s")
    print(f"Total:   {render_end - start:.3f} s")
    print("=================================")
    print("[SUCCESS] Fast contour generation completed!")


if __name__ == "__main__":
    main()
