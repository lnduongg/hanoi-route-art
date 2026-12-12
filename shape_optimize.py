
import math
import io

from contextlib import redirect_stdout
from itertools import product

import osmnx as ox

from shapely.geometry import LineString
from shapely.ops import unary_union

from main import (
    initialize,
    load_or_download_map,
    OUTPUT_DIR
)

from shape_test import (
    generate_shape_route,
    render_shape
)


# ==========================================
# CONFIGURATION
# ==========================================

SHAPE_WIDTH = 650.0
SHAPE_HEIGHT = 800.0

CENTER_X_VALUES = [0.36, 0.48, 0.60]
CENTER_Y_VALUES = [0.24, 0.32]
ROTATION_VALUES = [-15, 0, 15]

SAMPLE_DISTANCE = 20.0

SEQUENCE = [
    "TL", "ML", "BL", "ML",
    "MR", "TR", "MR", "BR"
]


# ==========================================
# TARGET GENERATION
# ==========================================

def create_candidate(graph, center_x, center_y, angle):

    xs = [d["x"] for _, d in graph.nodes(data=True)]
    ys = [d["y"] for _, d in graph.nodes(data=True)]

    cx = min(xs) + (max(xs) - min(xs)) * center_x
    cy = min(ys) + (max(ys) - min(ys)) * center_y

    w = SHAPE_WIDTH / 2
    h = SHAPE_HEIGHT / 2

    local_points = {
        "TL": (-w, h),
        "ML": (-w, 0),
        "BL": (-w, -h),
        "TR": (w, h),
        "MR": (w, 0),
        "BR": (w, -h),
    }

    radians = math.radians(angle)
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)

    points = {}

    for name, (x, y) in local_points.items():

        rotated_x = x * cos_a - y * sin_a
        rotated_y = x * sin_a + y * cos_a

        points[name] = (
            cx + rotated_x,
            cy + rotated_y
        )

    return points


# ==========================================
# GEOMETRY EVALUATION
# ==========================================

def mean_distance(lines, reference):

    total_error = 0.0
    total_length = 0.0

    for line in lines:

        if line.length == 0:
            continue

        count = max(
            1,
            math.ceil(line.length / SAMPLE_DISTANCE)
        )

        weight = line.length / count

        for i in range(count):

            point = line.interpolate(
                (i + 0.5) / count,
                normalized=True
            )

            total_error += point.distance(reference) * weight

        total_length += line.length

    if total_length == 0:
        return float("inf")

    return total_error / total_length


def evaluate_route(geometries, points):

    target_lines = [
        LineString([points["TL"], points["BL"]]),
        LineString([points["TR"], points["BR"]]),
        LineString([points["ML"], points["MR"]])
    ]

    target = unary_union(target_lines)

    # Remove repeated road geometries.
    actual = unary_union(geometries)

    if actual.is_empty:
        return float("inf")

    if actual.geom_type == "LineString":
        actual_lines = [actual]
    else:
        actual_lines = [
            g for g in actual.geoms
            if g.geom_type == "LineString"
        ]

    route_error = mean_distance(
        actual_lines,
        target
    )

    coverage_error = mean_distance(
        target_lines,
        actual
    )

    return (route_error + coverage_error) / 2


# ==========================================
# OPTIMIZATION
# ==========================================

def optimize_shape(graph):

    candidates = list(product(
        CENTER_X_VALUES,
        CENTER_Y_VALUES,
        ROTATION_VALUES
    ))

    best = None

    for index, (cx, cy, angle) in enumerate(
        candidates, start=1
    ):

        points = create_candidate(
            graph, cx, cy, angle
        )

        try:

            # Keep terminal output compact.
            with redirect_stdout(io.StringIO()):

                route, geometries = generate_shape_route(
                    graph,
                    points,
                    SEQUENCE
                )

            score = evaluate_route(
                geometries,
                points
            )

        except RuntimeError as error:

            print(
                f"[{index}/{len(candidates)}] "
                f"Skipped: {error}"
            )

            continue

        print(
            f"[{index}/{len(candidates)}] "
            f"X={cx:.2f} "
            f"Y={cy:.2f} "
            f"Angle={angle:+d} "
            f"Error={score:.2f} m"
        )

        if math.isfinite(score) and (
            best is None or score < best["score"]
        ):

            best = {
                "score": score,
                "route": route,
                "geometries": geometries,
                "points": points,
                "center_x": cx,
                "center_y": cy,
                "angle": angle
            }

            print("    [BEST] New best candidate!")

    if best is None:
        raise RuntimeError("No valid candidate found.")

    return best


# ==========================================
# ENTRY POINT
# ==========================================

def main():

    print("====================================")
    print("         HANOI ROUTE ART")
    print("        Shape Optimizer v0.1")
    print("====================================")

    initialize()

    graph = load_or_download_map()
    graph = ox.projection.project_graph(graph)

    ox.settings.log_console = False

    best = optimize_shape(graph)

    print("\n========== BEST RESULT ==========")
    print(f"Center X: {best['center_x']}")
    print(f"Center Y: {best['center_y']}")
    print(f"Rotation: {best['angle']} degrees")
    print(f"Mean error: {best['score']:.2f} m")
    print("=================================")

    render_shape(
        graph,
        best["route"],
        best["geometries"],
        best["points"],
        SEQUENCE,
        image_path=OUTPUT_DIR / "shape_h_optimized.png",
        debug_path=OUTPUT_DIR / "shape_h_optimized_debug.png"
    )

    print("\n[SUCCESS] Optimization completed!")


if __name__ == "__main__":
    main()
