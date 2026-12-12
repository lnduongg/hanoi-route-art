"""Pixel-normalized fit metrics and stable segment-level district selection."""
import cv2
import numpy as np
from shapely.geometry import LineString, box
from .viewport import pad_bounds


def world_to_pixels(coords, bounds, width, height):
    left,right,bottom,top = bounds
    points = np.asarray(coords,dtype=float)
    x = (points[:,0]-left)/(right-left)*width-.5
    y = (top-points[:,1])/(top-bottom)*height-.5
    return np.rint(np.column_stack((x,y))).astype(np.int32)


def raster_lines(lines,bounds,width=480,height=320):
    mask = np.zeros((height,width),np.uint8)
    for line in lines:
        points = world_to_pixels(line.coords,bounds,width,height)
        if len(points)>1:
            cv2.polylines(mask,[points],False,1,1,lineType=cv2.LINE_8)
    return mask


def quality(targets,result,bounds,tolerance_px=4.):
    target = [LineString(p) for p,_ in targets]
    bounds = pad_bounds(bounds)
    a,b = raster_lines(target,bounds),raster_lines(result.lines,bounds)
    if not a.any():
        return {"score":100. if not b.any() else 0., "coverage":1., "precision":float(not b.any()),
                "detour":1., "continuity":1., "blank":True}
    if not b.any():
        return {"score":0., "coverage":0., "precision":0., "detour":0., "continuity":0., "blank":False}
    da = cv2.distanceTransform(1-a,cv2.DIST_L2,5)
    db = cv2.distanceTransform(1-b,cv2.DIST_L2,5)
    coverage = float(np.mean(db[a.astype(bool)] <= tolerance_px))
    precision = float(np.mean(da[b.astype(bool)] <= tolerance_px))
    l,r,bot,top = bounds
    viewport = box(l,bot,r,top)
    geometric_length = sum(line.length for line in result.lines)
    visible = sum(line.intersection(viewport).length for line in result.lines)
    precision *= min(1.,visible/max(geometric_length,1e-9))
    detour = min(1.,sum(line.length for line in target)/max(result.length,1e-9))
    continuity = max(0.,1.-result.gaps/max(result.segments,1))
    # A high precision on a small fragment must not compensate for missing art.
    f2 = 5*coverage*precision/(4*precision+coverage) if coverage+precision else 0.
    score = 100*f2*(.8+.2*continuity)*(.85+.15*detour)
    return {"score":score,"coverage":coverage,"precision":precision,"detour":detour,
            "continuity":continuity,"blank":False}


def select_sequence(scores, switching_penalty=12.):
    """DP over fixed-duration blocks; scores in [0,100], one district per block."""
    a = np.asarray(scores,dtype=float)
    if a.ndim!=2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite block-by-district score matrix")
    if switching_penalty<0 or np.any((a<0)|(a>100)):
        raise ValueError("Invalid score or switching penalty")
    n,k = a.shape
    values = a[0].copy()
    prev = np.zeros((n,k),dtype=int)
    for i in range(1,n):
        new = np.empty(k)
        for j in range(k):
            options = values-switching_penalty
            options[j] = values[j]
            # Prefer remaining in current district on exact ties.
            winner = j if options[j]>=options.max() else int(np.argmax(options))
            prev[i,j] = winner
            new[j] = options[winner]+a[i,j]
        values = new
    path = [int(np.argmax(values))]
    for i in range(n-1,0,-1):
        path.append(int(prev[i,path[-1]]))
    return path[::-1]
