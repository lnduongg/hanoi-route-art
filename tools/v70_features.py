"""V7.0 source feature extraction. Targets, NOT road routes.

Coordinates follow V6's 480x360 canvas and width-normalized, y-up convention.
No median blur: small foreground components and thin lines survive thresholding.
"""
from dataclasses import dataclass
import cv2
import numpy as np

WIDTH, HEIGHT = 480, 360

@dataclass
class Feature:
    kind: str
    points: np.ndarray  # pixel coordinates, x/y
    closed: bool
    component: int

    def normalized(self):
        return (self.points - [239.5, 179.5]) * [1/480, -1/480]


def source_mask(frame, threshold=128):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return (gray >= threshold).astype(np.uint8)


def border_runs(points):
    """Remove only artificial image-border closure, retaining interior runs."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(p) < 2:
        return []
    border = ((p[:, 0] == 0) | (p[:, 0] == WIDTH-1) |
              (p[:, 1] == 0) | (p[:, 1] == HEIGHT-1))
    keep = ~(border & np.roll(border, -1))
    if keep.all():
        return [(np.vstack([p, p[0]]), True)]
    start = (int(np.flatnonzero(~keep)[0]) + 1) % len(p)
    p, keep = np.roll(p, -start, axis=0), np.roll(keep, -start)
    runs, begin = [], 0
    for i, valid in enumerate(keep):
        if not valid:
            if i > begin:
                runs.append((p[begin:i+1], False))
            begin = i+1
    return runs


def thin_skeleton(mask):
    """Zhang-Suen thinning on a padded component ROI (no contrib dependency)."""
    a = np.pad(mask.astype(bool), 1)
    while True:
        changed = False
        for phase in (0, 1):
            p = a[1:-1, 1:-1]
            n = [a[:-2,1:-1], a[:-2,2:], a[1:-1,2:], a[2:,2:],
                 a[2:,1:-1], a[2:,:-2], a[1:-1,:-2], a[:-2,:-2]]
            count = np.sum(n, axis=0)
            transitions = np.sum([~n[i] & n[(i+1)%8] for i in range(8)], axis=0)
            if phase == 0:
                guard = ~(n[0]&n[2]&n[4]) & ~(n[2]&n[4]&n[6])
            else:
                guard = ~(n[0]&n[2]&n[6]) & ~(n[0]&n[4]&n[6])
            remove = p & (count >= 2) & (count <= 6) & (transitions == 1) & guard
            if remove.any():
                p[remove] = False
                changed = True
        if not changed:
            return a[1:-1, 1:-1]


def skeleton_paths(mask):
    """Trace skeleton graph edges exactly once, splitting at junctions."""
    nodes = {(int(x), int(y)) for y, x in np.argwhere(mask)}
    adj = {}
    for x,y in sorted(nodes):
        nbr = []
        for dx,dy in ((-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)):
            q = (x+dx, y+dy)
            if q not in nodes:
                continue
            # A diagonal must not shortcut an existing orthogonal corner.
            if dx and dy and ((x+dx,y) in nodes or (x,y+dy) in nodes):
                continue
            nbr.append(q)
        adj[(x,y)] = sorted(nbr)
    seen = set()
    def key(a,b):
        return tuple(sorted((a,b)))
    def walk(a,b):
        path=[a,b]
        seen.add(key(a,b))
        while len(adj[b]) == 2:
            nxt = next(q for q in adj[b] if q != a)
            k = key(b,nxt)
            if k in seen:
                break
            seen.add(k)
            path.append(nxt)
            a,b=b,nxt
        return np.asarray(path,dtype=float), path[0] == path[-1]
    out=[]
    for a in adj:
        if len(adj[a]) != 2:
            for b in adj[a]:
                if key(a,b) not in seen:
                    out.append(walk(a,b))
    for a in adj:
        for b in adj[a]:
            if key(a,b) not in seen:
                out.append(walk(a,b))
    return out


def extract(mask, min_pixels=3, particle_pixels=65, thin_width=4.0):
    """Classify independent connected components; preserve inner boundaries.

    Thin classification is conservative: the entire component must be narrow
    and elongated. Attached thin details remain silhouette boundaries in V7.0.
    A particle can be a small outline or a single target point.
    """
    if mask.shape != (HEIGHT,WIDTH):
        raise ValueError("expected 480x360 source mask")
    if min_pixels < 1 or particle_pixels < min_pixels or thin_width <= 0:
        raise ValueError("invalid feature thresholds")
    mask=(mask != 0).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    features=[]
    counts={"source_components": count-1, "dropped_components":0,
            "dropped_pixels":0, "silhouette_components":0,
            "thin_components":0, "particle_components":0,
            "border_only_components":0}
    for i in range(1,count):
        x,y,w,h,area = map(int,stats[i])
        if area < min_pixels:
            counts["dropped_components"] += 1
            counts["dropped_pixels"] += area
            continue
        roi=(labels[y:y+h,x:x+w] == i).astype(np.uint8)
        dist=cv2.distanceTransform(np.pad(roi,1),cv2.DIST_L2,5)[1:-1,1:-1]
        width=2*float(dist.max())-1
        # Per-component width and elongation; area alone cannot detect thin lines.
        thin=(max(w,h)>=8 and max(w,h)>=2.5*max(width,1) and width<=thin_width)
        kind="thin" if thin else ("particle" if area<=particle_pixels else "silhouette")
        counts[kind+"_components"] += 1
        before=len(features)
        if thin:
            for p,closed in skeleton_paths(thin_skeleton(roi)):
                features.append(Feature(kind,p+[x,y],closed,i))
            if len(features)>before:
                continue
        raw,_=cv2.findContours(roi,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        for c in raw:
            p=c[:,0].astype(float)+[x,y]
            for q,closed in border_runs(p):
                if len(q)>=3:
                    features.append(Feature(kind,q,closed,i))
        if len(features)==before:
            if kind=="particle":
                features.append(Feature(kind,centers[i].reshape(1,2),False,i))
            else:
                counts["border_only_components"] += 1
    return features,counts


def legacy_features(mask):
    """Exact V6 extraction rules on the same thresholded reference mask."""
    blurred=cv2.medianBlur((mask!=0).astype(np.uint8)*255,3)
    raw,_=cv2.findContours(blurred,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    out=[]
    for c in raw:
        if cv2.contourArea(c)<65:
            continue
        for p,closed in border_runs(c[:,0]):
            if closed or len(p)>=6:
                out.append(Feature("silhouette",p,closed,0))
    return out


def target_raster(features):
    out=np.zeros((HEIGHT,WIDTH),np.uint8)
    for f in features:
        p=np.rint(f.points).astype(np.int32)
        if len(p)==1:
            x,y=p[0]
            if 0<=x<WIDTH and 0<=y<HEIGHT:
                out[y,x]=1
        elif len(p)>1:
            cv2.polylines(out,[p],f.closed,1,1)
    return out


def reference_boundary(mask):
    """Unfiltered source contours, omitting artificial frame-edge closure."""
    raw,_=cv2.findContours((mask!=0).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    out=np.zeros((HEIGHT,WIDTH),np.uint8)
    for c in raw:
        p=c[:,0]
        for q,closed in border_runs(p):
            cv2.polylines(out,[q.astype(np.int32)],closed,1,1)
        if len(p)==1:
            x,y=p[0]
            out[y,x]=1
    return out


def agreement(reference,target,tolerance=2.0):
    """Symmetric pixel-distance agreement on a shared reference.

    This evaluates extraction only, not road routing. Centerlines can differ
    from a boundary by design. Blank/blank is reported as None, not 100%.
    """
    r,t=reference.astype(bool),target.astype(bool)
    if not r.any() and not t.any():
        return {"reference_pixels":0,"target_pixels":0,"coverage":None,
                "precision":None,"f1":None}
    def nearby(src,dst):
        if not src.any() or not dst.any():
            return 0.0
        d=cv2.distanceTransform((~dst).astype(np.uint8),cv2.DIST_L2,5)
        return float(np.mean(d[src]<=tolerance))
    c,p=nearby(r,t),nearby(t,r)
    return {"reference_pixels":int(r.sum()),"target_pixels":int(t.sum()),
            "coverage":c,"precision":p,"f1":2*c*p/(c+p) if c+p else 0.0}
