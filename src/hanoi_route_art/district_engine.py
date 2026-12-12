"""Historical district boundaries and strict real-road subgraphs."""
from dataclasses import dataclass, replace
from pathlib import Path
import re
import unicodedata
import urllib.request
import networkx as nx
import numpy as np
import geopandas as gpd
from shapely import covers
from shapely.geometry import box
from scipy.spatial import cKDTree
from .config import ROOT, CRS, load_preset
from .viewport import fit_art_bounds, pad_bounds

DISTRICTS = {
    "hoan_kiem": "Hoàn Kiếm", "ba_dinh": "Ba Đình", "dong_da": "Đống Đa",
    "hai_ba_trung": "Hai Bà Trưng", "cau_giay": "Cầu Giấy",
    "thanh_xuan": "Thanh Xuân", "tay_ho": "Tây Hồ", "hoang_mai": "Hoàng Mai",
    "long_bien": "Long Biên", "ha_dong": "Hà Đông",
    "nam_tu_liem": "Nam Từ Liêm", "bac_tu_liem": "Bắc Từ Liêm",
}
BOUNDARY_DIR = ROOT / "data" / "boundaries"
SOURCE_FILE = BOUNDARY_DIR / "geoboundaries_vnm_adm2_2020.geojson"
DISTRICT_FILE = BOUNDARY_DIR / "hanoi_legacy_districts_2020.geojson"
SOURCE_URL = ("https://github.com/wmgeolab/geoBoundaries/raw/9469f09/"
              "releaseData/gbOpen/VNM/ADM2/geoBoundaries-VNM-ADM2.geojson")
SOURCE_ID = "VNM-ADM2-81297802"
SOURCE_CREDIT = "geoBoundaries / OCHA ROAP, Government of Viet Nam (2020)"
SOURCE_LICENSE = "CC BY 3.0 IGO"


def slug(value):
    s = unicodedata.normalize("NFKD", str(value).lower().replace("đ", "d"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    words = re.findall(r"[a-z0-9]+", s)
    words = [w for w in words if w not in ("quan", "district", "huyen")]
    return "_".join(words)


def download_boundaries(destination=SOURCE_FILE):
    destination = Path(destination)
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    print("[BOUNDARY] Downloading pinned geoBoundaries ADM2 (2020)...", flush=True)
    try:
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "HanoiRouteArt/0.2"})
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as f:
            while chunk := response.read(1024 * 1024):
                f.write(chunk)
        # Reject an HTML response, Git LFS pointer or incomplete GeoJSON before publication.
        frame = gpd.read_file(tmp)
        if "shapeName" not in frame or len(frame) < 600:
            raise ValueError("Unexpected national ADM2 dataset")
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    return destination


def select_districts(frame, city):
    if frame.crs is None or "shapeName" not in frame:
        raise ValueError("Expected geoBoundaries ADM2 GeoJSON with CRS and shapeName")
    frame = frame.to_crs(CRS)
    selected = []
    for key, name in DISTRICTS.items():
        matches = frame[frame["shapeName"].map(slug) == key]
        inside = []
        for _, row in matches.iterrows():
            geom = row.geometry
            if (geom is not None and not geom.is_empty and geom.is_valid
                    and geom.geom_type in ("Polygon", "MultiPolygon")
                    and city.covers(geom.representative_point())
                    and geom.intersection(city).area / geom.area >= 0.90):
                inside.append(geom)
        if len(inside) != 1:
            raise ValueError(f"Expected exactly one valid 2020 boundary for {name}; found {len(inside)}")
        selected.append({"district_id": key, "name_vi": name, "geometry": inside[0],
                         "boundary_epoch": "2020", "source": SOURCE_CREDIT,
                         "source_id": SOURCE_ID, "license": SOURCE_LICENSE})
    result = gpd.GeoDataFrame(selected, crs=CRS)
    validate_districts(result, city)
    return result


def validate_districts(frame, city):
    required = {"district_id","name_vi","boundary_epoch","source","source_id","license"}
    if frame.crs is None or not required.issubset(frame.columns):
        raise ValueError("District boundary metadata or CRS missing")
    if len(frame) != len(DISTRICTS) or set(frame.district_id) != set(DISTRICTS):
        raise ValueError("District dataset must contain exactly the 12 historical areas")
    if set(frame.boundary_epoch) != {"2020"} or set(frame.source_id) != {SOURCE_ID}:
        raise ValueError("District dataset is not the expected 2020 source")
    if set(frame.license) != {SOURCE_LICENSE} or set(frame.source) != {SOURCE_CREDIT}:
        raise ValueError("Unexpected district boundary attribution")
    projected = frame.to_crs(CRS)
    rows = list(projected.itertuples())
    for i, a in enumerate(rows):
        geom = a.geometry
        if (a.name_vi != DISTRICTS[a.district_id] or geom is None or geom.is_empty
                or not geom.is_valid or geom.geom_type not in ("Polygon","MultiPolygon")
                or geom.area <= 0 or not city.covers(geom.representative_point())
                or geom.intersection(city).area / geom.area < 0.90):
            raise ValueError(f"Invalid or misplaced district: {a.district_id}")
        for b in rows[:i]:
            if geom.intersection(b.geometry).area > 0.01 * min(geom.area,b.geometry.area):
                raise ValueError(f"Overlapping district boundaries: {a.district_id}, {b.district_id}")
    return projected


def load_districts(city, source=None):
    if source is None and DISTRICT_FILE.exists():
        return validate_districts(gpd.read_file(DISTRICT_FILE), city)
    source = Path(source) if source is not None else download_boundaries()
    result = select_districts(gpd.read_file(source), city)
    DISTRICT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = DISTRICT_FILE.with_name("districts.tmp.geojson")
    try:
        result.to_crs("EPSG:4326").to_file(tmp, driver="GeoJSON", index=False)
        tmp.replace(DISTRICT_FILE)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"[BOUNDARY] Validated {len(result)} historical districts: {DISTRICT_FILE}", flush=True)
    return result


def strict_subgraph(graph, edges, polygon):
    # Use entire original geometries, not invented clipped edges or only endpoint checks.
    positions = edges.sindex.query(polygon, predicate="intersects")
    subset = edges.iloc[np.asarray(positions,dtype=int)]
    subset = subset.loc[np.asarray(covers(polygon, subset.geometry.array))]
    if subset.empty:
        raise ValueError("No road edges entirely inside district")
    sub = graph.edge_subgraph(list(subset.index)).copy()
    # A strongly connected component guarantees paths in both directions.
    component = max(nx.strongly_connected_components(sub), key=len)
    sub = sub.subgraph(component).copy()
    if sub.number_of_edges() == 0:
        raise ValueError("No connected walking roads inside district")
    subset = subset.loc[subset.index.isin(list(sub.edges(keys=True)))]
    return sub, subset


def choose_canvas(polygon, node_xy):
    """Fixed 3:2 interior canvas, choosing dense subareas at several scales."""
    nodes = np.asarray(node_xy,dtype=float).reshape(-1,2)
    if not len(nodes):
        raise ValueError("No nodes available for canvas")
    largest = fit_art_bounds(polygon, nodes, margin_m=25., grid_size=90)
    l,r,b,t = largest
    w,h = r-l,t-b
    tree = cKDTree(nodes)
    xmin,ymin,xmax,ymax = polygon.bounds
    best,best_score = largest,-1.
    # Test fixed sizes/centers, favor road density without collapsing to a tiny canvas.
    gx,gy = np.meshgrid(np.linspace(.06,.94,20),np.linspace(.06,.94,14))
    offsets = np.column_stack((gx.ravel()-.5,gy.ravel()-.5))
    safe = polygon.buffer(-25.)
    for factor in (1.,.85,.70):
        ww,hh = w*factor,h*factor
        centers = [((l+r)/2,(b+t)/2)]
        if xmax-xmin >= ww and ymax-ymin >= hh:
            centers += [(x,y) for x in np.linspace(xmin+ww/2,xmax-ww/2,7)
                        for y in np.linspace(ymin+hh/2,ymax-hh/2,7)]
        for x,y in centers:
            candidate = (x-ww/2,x+ww/2,y-hh/2,y+hh/2)
            if not safe.covers(box(candidate[0],candidate[2],candidate[1],candidate[3])):
                continue
            distance,_ = tree.query(offsets*np.array([ww,hh])+[x,y])
            # Distances in source-image pixels, not raw meters.
            px = distance*480/ww
            score = .6*np.mean(px <= 6.) + .3*np.mean(np.exp(-px/5.)) + .1*factor
            if score > best_score:
                best,best_score = candidate,float(score)
    return best


@dataclass
class District:
    key: str
    name: str
    polygon: object
    graph: object
    edges: object
    bounds: tuple
    preset: object
    router: object
    background: object = None


def build_district(row, graph, edges):
    from .continuous_routing import ContinuousRouter
    sub, subset = strict_subgraph(graph, edges, row.geometry)
    # Judge road coverage using both intersections and the real interior of edges.
    samples = [np.asarray([(d["x"],d["y"]) for _,d in sub.nodes(data=True)])]
    for fraction in (.2,.4,.6,.8):
        points = subset.geometry.interpolate(fraction,normalized=True)
        samples.append(np.column_stack((points.x,points.y)))
    bounds = choose_canvas(row.geometry,np.concatenate(samples))
    width = bounds[1]-bounds[0]
    p = replace(load_preset("urban"), spacing_m=max(12.,width*0.0225),
                tolerance_m=max(5.,width*0.00625), lazy_costs=True,
                max_snap_m=max(20.,width*0.035))
    router = ContinuousRouter(sub, subset, p)
    print(f"[DISTRICT] {row.district_id}: {len(sub):,} nodes; "
          f"{sub.number_of_edges():,} edges; canvas {width/1000:.2f} km", flush=True)
    return District(row.district_id,row.name_vi,row.geometry,sub,subset,bounds,p,router)
