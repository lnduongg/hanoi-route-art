
import argparse
import math

from main import (
    PROJECT_ROOT,
    OUTPUT_DIR,
    initialize,
    load_or_download_map
)

import cv2
import numpy as np
import networkx as nx
import osmnx as ox
import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection


# ==========================================
# CONFIGURATION
# ==========================================

INPUT_DIR = PROJECT_ROOT / "data" / "input"
DEFAULT_IMAGE = INPUT_DIR / "test_star.png"

MASK_WIDTH = 480
MASK_HEIGHT = 320

WORLD_WIDTH = 8000.0
WORLD_HEIGHT = WORLD_WIDTH * MASK_HEIGHT / MASK_WIDTH

CENTER_X = 0.50
CENTER_Y = 0.50

SAMPLE_STEP = 10.0
MIN_OVERLAP = 0.60

BACKGROUND_COLOR = "#10151c"
ROAD_COLOR = "#46515e"
SELECTED_COLOR = "#4285f4"


# ==========================================
# TEST IMAGE GENERATION
# ==========================================

def create_demo_image():

    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    if DEFAULT_IMAGE.exists():
        return

    image = np.zeros(
        (MASK_HEIGHT, MASK_WIDTH),
        dtype=np.uint8
    )

    cx = MASK_WIDTH / 2
    cy = MASK_HEIGHT / 2

    points = []

    for i in range(10):

        angle = -math.pi / 2 + i * math.pi / 5
        radius = 135 if i % 2 == 0 else 65

        x = cx + radius * math.cos(angle)
        y = cy + radius * math.sin(angle)

        points.append([int(x), int(y)])

    cv2.fillPoly(
        image,
        [np.array(points, dtype=np.int32)],
        255
    )

    if not cv2.imwrite(str(DEFAULT_IMAGE), image):
        raise RuntimeError("Cannot save demo image.")

    print(f"[INPUT] Created: {DEFAULT_IMAGE}")


# ==========================================
# IMAGE PROCESSING
# ==========================================

def load_mask(image_path, invert=False):

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    image = cv2.imdecode(
        np.fromfile(image_path, dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise RuntimeError("Cannot read input image.")

    if invert:
        image = 255 - image

    height, width = image.shape

    # Preserve the original aspect ratio.
    scale = min(
        MASK_WIDTH / width,
        MASK_HEIGHT / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = np.zeros(
        (MASK_HEIGHT, MASK_WIDTH),
        dtype=np.uint8
    )

    x = (MASK_WIDTH - new_width) // 2
    y = (MASK_HEIGHT - new_height) // 2

    canvas[
        y:y + new_height,
        x:x + new_width
    ] = resized

    return canvas >= 128


# ==========================================
# MAP VIEWPORT
# ==========================================

def create_map_bounds(graph):

    xs = [d["x"] for _, d in graph.nodes(data=True)]
    ys = [d["y"] for _, d in graph.nodes(data=True)]

    cx = min(xs) + (max(xs) - min(xs)) * CENTER_X
    cy = min(ys) + (max(ys) - min(ys)) * CENTER_Y

    return (
        cx - WORLD_WIDTH / 2,
        cx + WORLD_WIDTH / 2,
        cy - WORLD_HEIGHT / 2,
        cy + WORLD_HEIGHT / 2
    )


# ==========================================
# ROAD SAMPLE LOOKUP
# ==========================================

def build_lookup(edges, bounds):

    left, right, bottom, top = bounds

    edge_ids = []
    rows = []
    cols = []

    totals = np.zeros(len(edges), dtype=np.int64)

    print("[MAP] Sampling road geometries...")

    for i, line in enumerate(edges.geometry):

        if line.is_empty or line.length <= 0:
            continue

        if line.geom_type != "LineString":
            continue

        count = max(
            1,
            math.ceil(line.length / SAMPLE_STEP)
        )

        totals[i] = count

        for k in range(count):

            point = line.interpolate(
                (k + 0.5) / count,
                normalized=True
            )

            col = math.floor(
                (point.x - left)
                / (right - left)
                * MASK_WIDTH
            )

            row = math.floor(
                (top - point.y)
                / (top - bottom)
                * MASK_HEIGHT
            )

            if (
                0 <= row < MASK_HEIGHT
                and 0 <= col < MASK_WIDTH
            ):

                edge_ids.append(i)
                rows.append(row)
                cols.append(col)

    print(f"[MAP] Valid samples: {len(edge_ids):,}")

    return (
        np.asarray(edge_ids, dtype=np.int64),
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        totals
    )


# ==========================================
# EDGE SELECTION
# ==========================================

def select_edges(edges, mask, lookup):

    edge_ids, rows, cols, totals = lookup

    # Check which road samples are inside
    # the white region of the source image.
    hits = mask[rows, cols]

    hit_counts = np.bincount(
        edge_ids[hits],
        minlength=len(edges)
    )

    scores = hit_counts / np.maximum(totals, 1)

    selected = edges[scores >= MIN_OVERLAP].copy()

    return selected, scores


# ==========================================
# RENDERING
# ==========================================

def add_roads(ax, edges, color, width, zorder):

    lines = [
        np.asarray(line.coords)
        for line in edges.geometry
        if not line.is_empty
        and line.geom_type == "LineString"
    ]

    collection = LineCollection(
        lines,
        colors=color,
        linewidths=width,
        capstyle="round",
        joinstyle="round",
        zorder=zorder
    )

    ax.add_collection(collection)


def render_result(edges, selected, mask, bounds):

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
        ax, edges,
        ROAD_COLOR, 0.65, 1
    )

    add_roads(
        ax, selected,
        SELECTED_COLOR, 2.2, 3
    )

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

    clean_path = OUTPUT_DIR / "image_road_mask.png"

    fig.savefig(
        clean_path,
        dpi=160,
        facecolor=BACKGROUND_COLOR
    )

    # Debug overlay showing the target image.
    overlay = np.zeros(
        (MASK_HEIGHT, MASK_WIDTH, 4),
        dtype=np.float32
    )

    overlay[mask] = (1.0, 0.65, 0.0, 0.25)

    ax.imshow(
        overlay,
        extent=(left, right, bottom, top),
        origin="upper",
        interpolation="nearest",
        zorder=2
    )

    debug_path = OUTPUT_DIR / "image_road_debug.png"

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
        type=str,
        default=str(DEFAULT_IMAGE)
    )

    parser.add_argument(
        "--invert",
        action="store_true"
    )

    args = parser.parse_args()

    print("====================================")
    print("         HANOI ROUTE ART")
    print("       Image Road Mask v0.1")
    print("====================================")

    initialize()
    create_demo_image()

    mask = load_mask(
        Path(args.image),
        invert=args.invert
    )

    graph = load_or_download_map()
    graph = ox.projection.project_graph(graph)
    graph = ox.convert.to_undirected(graph)

    edges = ox.convert.graph_to_gdfs(
        graph,
        nodes=False,
        fill_edge_geometry=True
    )

    bounds = create_map_bounds(graph)

    lookup = build_lookup(edges, bounds)

    selected, scores = select_edges(
        edges,
        mask,
        lookup
    )

    selected_graph = graph.edge_subgraph(
        selected.index.tolist()
    )

    components = nx.number_connected_components(
        selected_graph
    )

    print("\n========== IMAGE STATISTICS ==========")
    print(f"Image size: {MASK_WIDTH} x {MASK_HEIGHT}")
    print(f"Total road edges: {len(edges):,}")
    print(f"Selected road edges: {len(selected):,}")
    print(f"Connected components: {components}")
    print(f"Selected length: {selected['length'].sum() / 1000:.2f} km")
    print("======================================")

    render_result(
        edges,
        selected,
        mask,
        bounds
    )

    print("\n[SUCCESS] Image road generation completed!")


if __name__ == "__main__":
    from pathlib import Path

    main()
