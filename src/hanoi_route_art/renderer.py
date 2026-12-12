"""Render the map and real road geometry; optional diagnostic target overlay."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from .config import BACKGROUND_COLOR, ROAD_COLOR, ROUTE_COLOR


def add_lines(ax, geometries, color, width, zorder, alpha=1.0):
    lines = [np.asarray(line.coords) for line in geometries
             if not line.is_empty and line.geom_type == "LineString"]
    ax.add_collection(LineCollection(lines, colors=color, linewidths=width,
                      capstyle="round", joinstyle="round", zorder=zorder, alpha=alpha))


def render(edges, geometries, targets, bounds, clean_path, debug_path=None, *,
           road_width=0.65, road_alpha=1.0, route_color=ROUTE_COLOR, route_width=2.5):
    left,right,bottom,top = bounds
    fig = plt.figure(figsize=(12,8),facecolor=BACKGROUND_COLOR)
    try:
        ax = fig.add_axes([0,0,1,1])
        ax.set_facecolor(BACKGROUND_COLOR)
        ax.set_aspect("equal")
        ax.set_axis_off()
        add_lines(ax,edges.geometry,ROAD_COLOR,road_width,1,alpha=road_alpha)
        add_lines(ax,geometries,route_color,route_width,3)
        ax.set_xlim(left,right)
        ax.set_ylim(bottom,top)
        fig.text(0.985,0.015,"Map data: OpenStreetMap contributors",color="#9ca3af",fontsize=8,ha="right")
        clean_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(clean_path,dpi=160,facecolor=BACKGROUND_COLOR)
        print(f"[RENDER] Saved: {clean_path}")
        if debug_path is not None:
            for points in targets:
                ax.plot(points[:,0],points[:,1],color="#f59e0b",linestyle="--",linewidth=1.5,zorder=4)
            fig.savefig(debug_path,dpi=160,facecolor=BACKGROUND_COLOR)
            print(f"[RENDER] Saved: {debug_path}")
    finally:
        plt.close(fig)
