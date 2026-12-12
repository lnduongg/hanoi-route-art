"""Shared configuration for map, contour and routing engines."""
from dataclasses import dataclass
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[2]
MAP_DIR = ROOT / "data" / "maps"
INPUT_DIR = ROOT / "data" / "input"
CACHE_DIR = ROOT / "cache"
OUTPUT_DIR = ROOT / "output"
PRESETS = ("urban", "extended", "full_hanoi")
MASK_WIDTH, MASK_HEIGHT = 480, 320
CONTOUR_SIMPLIFY = 2.0
MIN_CONTOUR_AREA = 40.0
MIN_OPEN_LENGTH = 8.0
NETWORK_TYPE = "walk"
CRS = "EPSG:32648"
BACKGROUND_COLOR = "#10151c"
ROAD_COLOR = "#46515e"
ROUTE_COLOR = "#4285f4"


@dataclass(frozen=True)
class Preset:
    key: str
    name: str
    center: tuple[float, float] | None
    distance_m: float | None
    viewport_width_m: float | None
    boundary_osmid: str | None
    padding: float
    spacing_m: float
    tolerance_m: float
    avoid_dead_ends: bool
    lazy_costs: bool
    max_snap_m: float | None

    @property
    def graph_path(self):
        return MAP_DIR / f"{self.name}.graphml"

    @property
    def boundary_path(self):
        return MAP_DIR / f"{self.name}_boundary.geojson"


def load_preset(key):
    if key not in PRESETS:
        raise ValueError(f"Unknown preset: {key}")
    with (ROOT / "configs" / f"{key}.toml").open("rb") as handle:
        data = tomllib.load(handle)
    m, r = data["map"], data["route"]
    center = tuple(m["center"]) if "center" in m else None
    p = Preset(key, m["name"], center, m.get("distance_m"),
               m.get("viewport_width_m"), m.get("boundary_osmid"),
               m.get("padding", 1.04), r["spacing_m"], r["tolerance_m"],
               r.get("avoid_dead_ends", True), r.get("lazy_costs", False),
               r.get("max_snap_m"))
    for value in (p.spacing_m, p.tolerance_m, p.padding, p.distance_m,
                  p.viewport_width_m, p.max_snap_m):
        if value is not None and value <= 0:
            raise ValueError("Preset distances and tolerances must be positive")
    if p.boundary_osmid is None and (p.center is None or p.distance_m is None):
        raise ValueError("Rectangular presets need a center and distance")
    return p
