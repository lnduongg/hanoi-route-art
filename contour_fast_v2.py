"""Hanoi Route Art: fast routing of visible contours without artificial frame borders."""

import argparse
from pathlib import Path
from time import perf_counter

# Import main first: it configures Matplotlib's non-interactive backend.
from main import initialize, load_or_download_map, OUTPUT_DIR
from image_test import (
    DEFAULT_IMAGE, create_demo_image, load_mask, create_map_bounds, add_roads,
)
from contour_test import (
    create_snap_graph, contour_to_world, resample_contour,
    CONTOUR_TOLERANCE, CONTOUR_SIMPLIFY, MIN_CONTOUR_AREA,
    BACKGROUND_COLOR, ROAD_COLOR, ROUTE_COLOR,
)

import cv2
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
import osmnx as ox


# Ignore tiny open paths after removing artificial frame-border segments.
MIN_OPEN_LENGTH = 8.0  # pixels in the resized mask


def content_rectangle(image_path, mask_shape):
    """Recover the active image rectangle, excluding load_mask's padding."""
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8),
                         cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read input image: {image_path}")
    height, width = image.shape
    mask_height, mask_width = mask_shape
    scale = min(mask_width / width, mask_height / height)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    x = (mask_width - new_width) // 2
    y = (mask_height - new_height) // 2
    return x, y, new_width, new_height


def split_frame_border(points, width, height):
    """Split a closed pixel contour at edges along the true image perimeter."""
    if len(points) < 2:
        return [], 0
    next_points = np.roll(points, -1, axis=0)
    x, y = points.T
    nx_, ny_ = next_points.T
    border = (((x == 0) & (nx_ == 0)) |
              ((x == width - 1) & (nx_ == width - 1)) |
              ((y == 0) & (ny_ == 0)) |
              ((y == height - 1) & (ny_ == height - 1)))
    if not border.any():
        return [(points, True)], 0

    # Start immediately after a removed edge, so a visible run never wraps
    # around the arbitrary starting point chosen by OpenCV.
    start = (int(np.flatnonzero(border)[0]) + 1) % len(points)
    current = [points[start]]
    runs = []
    for offset in range(len(points)):
        i = (start + offset) % len(points)
        j = (i + 1) % len(points)
        if border[i]:
            if len(current) >= 2:
                runs.append((np.asarray(current), False))
            current = [points[j]]
        else:
            current.append(points[j])
    if len(current) >= 2:
        runs.append((np.asarray(current), False))
    return runs, int(border.sum())


def extract_visible_contours(mask, rectangle):
    """Return (pixel path, is_closed) pairs; ignore image and padding borders."""
    x, y, width, height = rectangle
    if width < 2 or height < 2:
        return [], 0
    binary = mask[y:y + height, x:x + width].astype(np.uint8) * 255
    if not binary.any() or (binary == 255).all():
        return [], 0
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    paths = []
    removed = 0
    for contour in contours:
        points = contour.reshape(-1, 2)
        runs, count = split_frame_border(points, width, height)
        removed += count
        for run, closed in runs:
            cv_path = run.reshape(-1, 1, 2).astype(np.int32)
            if closed:
                if cv2.contourArea(cv_path) < MIN_CONTOUR_AREA:
                    continue
            elif cv2.arcLength(cv_path, False) < MIN_OPEN_LENGTH:
                continue
            simplified = cv2.approxPolyDP(cv_path, CONTOUR_SIMPLIFY, closed)
            result = simplified.reshape(-1, 2)
            if len(result) < (3 if closed else 2):
                continue
            # Restore the offset within the full padded mask.
            paths.append((result + np.array([x, y]), closed))
    return paths, removed


def visible_path_to_world(contour, closed, bounds, mask_shape):
    # The original helper appends the first point to close every path.
    # Do not append it for an open path: that would recreate the frame border.
    points = contour_to_world(contour, bounds, mask_shape)
    return points if closed else points[:-1]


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

    def route(self, waypoints, expect_closed=True):
        if len(waypoints) < 2:
            return [], [], 0.0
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
        if not continuous or (expect_closed and not closed):
            raise RuntimeError("Contour validation failed")

        print(f"[ROUTE] Continuous: {continuous}")
        print(f"[ROUTE] Target type: {'closed' if expect_closed else 'open'}")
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

    clean_path = OUTPUT_DIR / "contour_fast_v2.png"
    debug_path = OUTPUT_DIR / "contour_fast_v2_debug.png"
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
    print("HANOI ROUTE ART | Fast Contour Routing v0.2 | No Frame Border")
    initialize()
    create_demo_image()
    image_path = Path(args.image)
    mask = load_mask(image_path, invert=args.invert)
    rectangle = content_rectangle(image_path, mask.shape)

    graph = load_or_download_map()
    graph = ox.projection.project_graph(graph)
    ox.settings.log_console = False
    snap_graph = create_snap_graph(graph)
    edges = ox.convert.graph_to_gdfs(graph, nodes=False, fill_edge_geometry=True)
    bounds = create_map_bounds(graph)
    router = FastContourRouter(graph, snap_graph, edges)
    setup_end = perf_counter()

    contours, removed = extract_visible_contours(mask, rectangle)
    print(f"[CONTOUR] Removed frame-border pixel segments: {removed}")
    all_geometries, targets = [], []
    total_length = 0.0
    valid_closed = 0
    valid_open = 0
    for i, (contour, closed) in enumerate(contours, start=1):
        kind = "closed" if closed else "open"
        print(f"\n[CONTOUR] Processing {i}/{len(contours)} ({kind})")
        points = visible_path_to_world(contour, closed, bounds, mask.shape)
        waypoints = resample_contour(points)
        targets.append(points)
        print(f"[CONTOUR] Waypoints: {len(waypoints)}")
        route, geometries, length = router.route(waypoints, expect_closed=closed)
        if route:
            all_geometries.extend(geometries)
            total_length += length
            if closed:
                valid_closed += 1
            else:
                valid_open += 1

    routing_end = perf_counter()
    render_fast(edges, all_geometries, targets, bounds)
    render_end = perf_counter()

    print("\n========== STATISTICS ==========")
    print(f"Target contours: {len(contours)}")
    print(f"Target closed contours: {sum(closed for _, closed in contours)}")
    print(f"Target open contours: {sum(not closed for _, closed in contours)}")
    print(f"Valid closed routes: {valid_closed}")
    print(f"Valid routes for open contours: {valid_open}")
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
