"""Find a fixed, aspect-preserving art canvas inside a city boundary."""
import numpy as np
from shapely import contains_xy
from shapely.geometry import box
from shapely.prepared import prep


def _window_sums(mask, height, width):
    integral = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (integral[height:, width:] - integral[:-height, width:]
            - integral[height:, :-width] + integral[:-height, :-width])


def fit_art_bounds(boundary, node_xy, *, margin_m=500.0, grid_size=180):
    """Approximate the largest 3:2 interior rectangle; verify exact containment.

    Road-node cell occupancy breaks size ties. The result depends only on the
    map, not on a frame, so consecutive frames share the same placement.
    Bounds are (left, right, bottom, top) in projected meters.
    """
    if boundary is None or boundary.is_empty:
        raise ValueError("Full Hanoi art fitting requires the cached boundary GeoJSON")
    if margin_m < 0 or grid_size < 6:
        raise ValueError("Invalid art viewport search parameters")
    safe = boundary.buffer(-margin_m) if margin_m else boundary
    if safe.is_empty:
        raise ValueError("No interior area remains after applying the art margin")
    xmin, ymin, xmax, ymax = safe.bounds
    step = max(xmax-xmin, ymax-ymin) / grid_size
    if step <= 0:
        raise ValueError("Empty boundary extent")
    cols = int(np.floor((xmax-xmin)/step + 1e-9))
    rows = int(np.floor((ymax-ymin)/step + 1e-9))
    xs = xmin + (np.arange(cols)+0.5)*step
    ys = ymin + (np.arange(rows)+0.5)*step
    inside = contains_xy(safe, xs[None,:], ys[:,None])
    occupied = np.zeros((rows,cols), dtype=bool)
    nodes = np.asarray(node_xy, dtype=float).reshape(-1,2)
    if len(nodes):
        ix = np.floor((nodes[:,0]-xmin)/step).astype(np.int64)
        iy = np.floor((nodes[:,1]-ymin)/step).astype(np.int64)
        valid = (ix>=0)&(ix<cols)&(iy>=0)&(iy<rows)
        occupied[iy[valid],ix[valid]] = True
    prepared = prep(safe)
    for scale in range(min(cols//3, rows//2), 0, -1):
        w,h = 3*scale,2*scale
        rr,cc = np.nonzero(_window_sums(inside,h,w)==w*h)
        if not len(rr):
            continue
        score = _window_sums(occupied,h,w)[rr,cc]
        distance = (cc+w/2-cols/2)**2+(rr+h/2-rows/2)**2
        # Prefer larger road coverage, then central placement, then stable order.
        for i in np.lexsort((cc,rr,distance,-score)):
            left = xmin+cc[i]*step
            right = left+w*step
            bottom = ymin+rr[i]*step
            top = bottom+h*step
            if prepared.covers(box(left,bottom,right,top)):
                return tuple(map(float,(left,right,bottom,top)))
    raise ValueError("No safe 3:2 art rectangle found; reduce margin or increase grid size")


def pad_bounds(bounds, factor=1.12):
    if factor < 1:
        raise ValueError("Padding factor must be at least one")
    left,right,bottom,top = bounds
    cx,cy = (left+right)/2,(bottom+top)/2
    hw,hh = (right-left)*factor/2,(top-bottom)*factor/2
    return cx-hw,cx+hw,cy-hh,cy+hh
