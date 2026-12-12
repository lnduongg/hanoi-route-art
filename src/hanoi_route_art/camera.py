"""Rotated real-road cameras. Geometry stays in world coordinates for routing."""
from copy import copy
from dataclasses import replace
import numpy as np
from shapely.affinity import rotate
from shapely.geometry import box
from .continuous_routing import ContinuousResult
from .quality import quality
from .adaptive import make_pool, proxy
from .viewport import pad_bounds


def center(bounds):
    l,r,b,t = bounds
    return ((l+r)/2,(b+t)/2)


def rotate_points(points,bounds,angle):
    if not angle:
        return np.asarray(points,dtype=float)
    a = np.deg2rad(angle)
    matrix = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    c = np.asarray(center(bounds))
    return (np.asarray(points)-c)@matrix.T+c


def rotate_evaluation(targets,result,bounds,angle):
    if not angle:
        return targets,result
    c = center(bounds)
    targets = [(rotate_points(p,bounds,-angle),closed) for p,closed in targets]
    lines = [rotate(g,-angle,origin=c) for g in result.lines]
    return targets,ContinuousResult(lines,result.length,result.gaps,result.segments)


def camera_quality(targets,result,bounds,angle=0.):
    a,b = rotate_evaluation(targets,result,bounds,angle)
    return quality(a,b,bounds)


def camera_pool(district,limit,angles):
    pool = []
    safe = district.polygon.buffer(-25.)
    for view in make_pool(district,limit):
        view.engine = 'v4'
        view.angle = 0
        pool.append(view)
        l,r,b,t = view.bounds
        for angle in angles:
            if not angle or not safe.covers(rotate(box(l,b,r,t),angle,origin=center(view.bounds))):
                continue
            candidate = replace(view)
            candidate.engine = 'v4'
            candidate.angle = angle
            candidate.canvas_id = f'{view.canvas_id}@{angle:+g}'
            pool.append(candidate)
    return pool


def camera_proxy(view,samples):
    angle = getattr(view,'angle',0)
    if not angle:
        return proxy(view,samples)
    l,r,b,t = view.bounds
    values = []
    for xy in samples:
        if not len(xy): continue
        world = np.column_stack((l+(xy[:,0]+.5)/480*(r-l),t-(xy[:,1]+.5)/320*(t-b)))
        dist,_ = view.router.tree.query(rotate_points(world,view.bounds,angle))
        px = dist*480/(r-l)/1.12
        values.append(float(.7*np.mean(px<=4)+.3*np.mean(np.exp(-px/4))))
    return .7*np.mean(values)+.3*min(values) if values else 0.


def rotated_layers(edges,districts,water,bounds,angle):
    """Rotate only visible geographic geometries, then regenerate readable labels."""
    l,r,b,t = pad_bounds(bounds)
    c = center(bounds)
    region = rotate(box(l,b,r,t),angle,origin=c)
    def convert(frame):
        if frame is None: return None
        subset = frame.iloc[frame.sindex.query(region,predicate='intersects')].copy()
        return subset.set_geometry(subset.geometry.map(lambda g:rotate(g,-angle,origin=c)))
    return convert(edges),convert(districts),convert(water)
