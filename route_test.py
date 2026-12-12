
from main import initialize, load_or_download_map, OUTPUT_DIR

import matplotlib.pyplot as plt
import osmnx as ox


# ==========================================
# ROUTE CONFIGURATION
# ==========================================

# Coordinates: (latitude, longitude)

START_POINT = (21.0350, 105.8490)
END_POINT = (21.0215, 105.8570)

ROUTE_IMAGE_PATH = OUTPUT_DIR / "first_route.png"


# ==========================================
# ROUTE GENERATION
# ==========================================

def generate_route(graph):
    print("\n[ROUTE] Finding nearest nodes...")

    origin = ox.distance.nearest_nodes(
        graph,
        X=START_POINT[1],
        Y=START_POINT[0]
    )

    destination = ox.distance.nearest_nodes(
        graph,
        X=END_POINT[1],
        Y=END_POINT[0]
    )

    print(f"[ROUTE] Origin node: {origin}")
    print(f"[ROUTE] Destination node: {destination}")

    print("[ROUTE] Calculating shortest path...")

    route = ox.routing.shortest_path(
        graph,
        origin,
        destination,
        weight="length"
    )

    if route is None or len(route) < 2:
        raise RuntimeError("No valid route found.")

    return route


# ==========================================
# ROUTE RENDERING
# ==========================================

def render_route(graph, route):
    print("\n[RENDER] Projecting graph...")

    projected_graph = ox.projection.project_graph(graph)

    route_edges = ox.routing.route_to_gdf(
        projected_graph,
        route,
        weight="length"
    )

    total_length = route_edges["length"].sum()

    print("\n========== ROUTE STATISTICS ==========")
    print(f"Route nodes: {len(route)}")
    print(f"Route edges: {len(route_edges)}")
    print(f"Route length: {total_length:.2f} m")
    print(f"Route length: {total_length / 1000:.3f} km")
    print("======================================")

    fig, ax = ox.plot.plot_graph(
        projected_graph,
        figsize=(10, 10),
        bgcolor="#10151c",
        node_size=0,
        edge_color="#46515e",
        edge_linewidth=0.7,
        show=False,
        close=False
    )

    # Draw route using actual road geometry
    route_edges.plot(
        ax=ax,
        color="#4285f4",
        linewidth=3,
        zorder=3
    )

    start_node = projected_graph.nodes[route[0]]
    end_node = projected_graph.nodes[route[-1]]

    # Start marker
    ax.scatter(
        start_node["x"],
        start_node["y"],
        s=90,
        color="#22c55e",
        edgecolors="white",
        linewidths=1.5,
        zorder=5
    )

    # Destination marker
    ax.scatter(
        end_node["x"],
        end_node["y"],
        s=90,
        color="#ef4444",
        edgecolors="white",
        linewidths=1.5,
        zorder=5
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
        ROUTE_IMAGE_PATH,
        dpi=200,
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    print(f"\n[RENDER] Saved to: {ROUTE_IMAGE_PATH}")


# ==========================================
# ENTRY POINT
# ==========================================

def main():
    print("====================================")
    print("         HANOI ROUTE ART")
    print("       First Route Generation")
    print("====================================")

    initialize()

    graph = load_or_download_map()

    route = generate_route(graph)

    render_route(graph, route)

    print("\n[SUCCESS] Route generation completed!")


if __name__ == "__main__":
    main()
