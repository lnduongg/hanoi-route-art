
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import osmnx as ox


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

MAP_DIR = PROJECT_ROOT / "data" / "maps"
CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"

MAP_NAME = "hanoi_urban_walk_5000"

CENTER_POINT = (21.0200, 105.8300)
MAP_DISTANCE = 5000
NETWORK_TYPE = "walk"

GRAPH_PATH = MAP_DIR / f"{MAP_NAME}.graphml"
IMAGE_PATH = OUTPUT_DIR / f"{MAP_NAME}.png"


# ==========================================
# INITIALIZATION
# ==========================================

def initialize():
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ox.settings.use_cache = True
    ox.settings.cache_folder = CACHE_DIR
    ox.settings.log_console = True


# ==========================================
# MAP DOWNLOADING AND LOADING
# ==========================================

def load_or_download_map():
    if GRAPH_PATH.exists():
        print("\n[MAP] Loading saved map...")

        graph = ox.io.load_graphml(
            filepath=GRAPH_PATH
        )

    else:
        print("\n[MAP] Downloading Hanoi street network...")

        graph = ox.graph.graph_from_point(
            CENTER_POINT,
            dist=MAP_DISTANCE,
            dist_type="bbox",
            network_type=NETWORK_TYPE,
            simplify=True,
            retain_all=False
        )

        ox.io.save_graphml(
            graph,
            filepath=GRAPH_PATH
        )

        print(f"[MAP] Saved to: {GRAPH_PATH}")

    return graph


# ==========================================
# GRAPH STATISTICS
# ==========================================

def print_graph_statistics(graph):
    undirected_graph = ox.convert.to_undirected(graph)

    total_length = sum(
        edge_data["length"]
        for _, _, edge_data in
        undirected_graph.edges(data=True)
    ) / 1000

    approximate_area = (MAP_DISTANCE * 2 / 1000) ** 2
    road_density = total_length / approximate_area

    print("\n========== MAP STATISTICS ==========")
    print(f"Map: {MAP_NAME}")
    print(f"Network type: {NETWORK_TYPE}")
    print(f"Nodes: {graph.number_of_nodes():,}")
    print(f"Directed edges: {graph.number_of_edges():,}")
    print(f"Undirected edges: {undirected_graph.number_of_edges():,}")
    print(f"Road length: {total_length:.2f} km")
    print(f"Approx. area: {approximate_area:.2f} km2")
    print(f"Approx. density: {road_density:.2f} km/km2")
    print("====================================")


# ==========================================
# MAP RENDERING
# ==========================================

def render_map(graph):
    print("\n[RENDER] Projecting map coordinates...")

    projected_graph = ox.projection.project_graph(graph)

    print("[RENDER] Rendering street network...")

    fig, ax = ox.plot.plot_graph(
        projected_graph,
        figsize=(10, 10),
        bgcolor="#10151c",
        node_size=0,
        edge_color="#e6edf3",
        edge_linewidth=0.8,
        show=False,
        close=False
    )

    fig.text(
        0.98,
        0.015,
        "Map data: OpenStreetMap contributors",
        color="#9ca3af",
        fontsize=8,
        ha="right"
    )

    fig.savefig(
        IMAGE_PATH,
        dpi=200,
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    print(f"[RENDER] Image saved to: {IMAGE_PATH}")


# ==========================================
# ENTRY POINT
# ==========================================

def main():
    print("====================================")
    print("         HANOI ROUTE ART")
    print("       First Map Render v0.1")
    print("====================================")

    initialize()

    graph = load_or_download_map()

    print_graph_statistics(graph)

    render_map(graph)

    print("\n[SUCCESS] Map generation completed!")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        from src.hanoi_route_art.cli import main as engine_main
        engine_main()
    else:
        main()
