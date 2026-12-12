"""Adaptive fixed cameras and contour-level route alternatives on real roads."""
from copy import copy
from dataclasses import replace
import numpy as np
from shapely.geometry import box
from shapely.prepared import prep
from .continuous_routing import ContinuousResult
from .contour_engine import resample_contour
from .quality import quality


def candidate_bounds(polygon, base, tree, limit=20):
    if limit < 1:
        raise ValueError('Canvas limit must be positive')
    base = tuple(base)
    l,r,b,t = base
    w,h = r-l,t-b
    safe = prep(polygon.buffer(-25.))
    xmin,ymin,xmax,ymax = polygon.bounds
    gx,gy = np.meshgrid(np.linspace(-.45,.45,16),np.linspace(-.45,.45,11))
    grid = np.column_stack((gx.ravel(),gy.ravel()))
    ranked = []
    for factor in (.70,.85,1.,1.15,1.30):
        ww,hh = w*factor,h*factor
        if xmax-xmin < ww or ymax-ymin < hh:
            continue
        for x in np.linspace(xmin+ww/2,xmax-ww/2,7):
            for y in np.linspace(ymin+hh/2,ymax-hh/2,7):
                bounds = (float(x-ww/2),float(x+ww/2),float(y-hh/2),float(y+hh/2))
                if not safe.covers(box(bounds[0],bounds[2],bounds[1],bounds[3])):
                    continue
                dist,_ = tree.query(grid*[ww,hh]+[x,y])
                px = dist*480/ww
                value = .65*np.mean(px<=6)+.30*np.mean(np.exp(-px/5))+.05*min(factor,1.)
                ranked.append((float(value),bounds))
    selected = [base]
    for _,bounds in sorted(ranked,key=lambda row:(-row[0],row[1])):
        if len(selected)>=limit:
            break
        l,r,b,t = bounds
        # Suppress near-duplicates, not genuinely different scales or centers.
        if any(abs((l+r-a-c)/2)<.15*min(r-l,c-a) and
               abs((b+t-d-e)/2)<.15*min(t-b,e-d) and
               abs(np.log((r-l)/(c-a)))<.12 for a,c,d,e in selected):
            continue
        selected.append(bounds)
    return selected


def make_pool(district, limit):
    pool = []
    for i,bounds in enumerate(candidate_bounds(district.polygon,district.bounds,district.router.tree,limit)):
        router = copy(district.router)  # graph and spatial index shared, not copied
        router.spacing = max(12.,(bounds[1]-bounds[0])*.0225)
        view = replace(district,bounds=bounds,router=router,background=None)
        view.canvas_id = f'{district.key}:{i:02d}'
        pool.append(view)
    return pool


def sample_pixels(contours):
    parts = []
    for points,closed in contours:
        points = np.asarray(points,dtype=float)
        if closed:
            points = np.vstack((points,points[0]))
        if len(points)>1:
            parts.append(resample_contour(points,3.))
    if not parts:
        return np.empty((0,2))
    xy = np.concatenate(parts)
    if len(xy)>1600:
        xy = xy[np.linspace(0,len(xy)-1,1600,dtype=int)]
    return xy


def proxy(view, samples, mask_width=480, mask_height=320):
    l,r,b,t = view.bounds
    values = []
    for xy in samples:
        if not len(xy):
            continue
        world = np.column_stack((l+(xy[:,0]+.5)/mask_width*(r-l),
                                 t-(xy[:,1]+.5)/mask_height*(t-b)))
        dist,_ = view.router.tree.query(world)
        px = dist*480/(r-l)/1.12
        values.append(float(.7*np.mean(px<=4.)+.3*np.mean(np.exp(-px/4.))))
    return .7*np.mean(values)+.3*min(values) if values else 0.


def shortlist(pool, samples, count, retain=None):
    # Keep the fixed V2 camera as a control and the previous block winner.
    ranked = sorted(pool[1:],key=lambda d:(-proxy(d,samples),d.canvas_id))
    chosen = {d.canvas_id:d for d in [pool[0],*ranked[:count]]}
    if retain is not None:
        chosen[retain.canvas_id] = retain
    return list(chosen.values())


def edge_key(line):
    xy = tuple(line.coords)
    return min(xy,xy[::-1])


def cancel_backtracks(result):
    stack = []
    for line in result.lines:
        xy = tuple(line.coords)
        if stack and tuple(stack[-1].coords)==xy[::-1]:
            stack.pop()
        else:
            stack.append(line)
    return ContinuousResult(stack,sum(line.length for line in stack),result.gaps,result.segments)


def overlap(result, previous):
    total = sum(line.length for line in result.lines)
    return sum(line.length for line in result.lines if edge_key(line) in previous)/max(total,1e-9)


def choose_route(router, targets, bounds, previous=None, angle=0.):
    """Choose whole-contour alternatives; reject cleanup that removes wanted art."""
    if angle:
        from .camera import camera_quality
        measure = lambda t,r,b: camera_quality(t,r,b,angle)
    else:
        measure = quality
    old = {edge_key(line) for line in previous.lines} if previous is not None else set()
    lines,length,gaps,segments = [],0.,0,0
    for points,closed in targets:
        target = [(points,closed)]
        forward = router.route_paths(target)
        first_score = measure(target,forward,bounds)
        raw = [(forward,first_score)]
        if first_score['score']<92 or forward.gaps:
            reverse = router.route_paths([(points[::-1].copy(),closed)])
            raw.append((reverse,measure(target,reverse,bounds)))
        options = []
        for route,metrics in raw:
            options.append((route,metrics))
            clean = cancel_backtracks(route)
            if clean.lines and len(clean.lines)<len(route.lines):
                cm = measure(target,clean,bounds)
                if cm['coverage']+0.005>=metrics['coverage'] and cm['score']>=metrics['score']:
                    options.append((clean,cm))
        best,bm = max(options,key=lambda x:(x[1]['score'],x[1]['coverage'],-x[0].length))
        if old:
            near = [(r,m) for r,m in options if m['score']>=bm['score']-1.5
                    and m['coverage']>=bm['coverage']-.01 and r.gaps<=best.gaps]
            best,bm = max(near,key=lambda x:(overlap(x[0],old),x[1]['score'],-x[0].length))
        lines.extend(best.lines)
        length += best.length
        gaps += best.gaps
        segments += best.segments
    return ContinuousResult(lines,length,gaps,segments)


def select_sparse_sequence(blocks, penalty):
    """Only scored cameras may be selected. Prefer a stable camera, not just district."""
    if not blocks or any(not row for row in blocks) or penalty<0:
        raise ValueError('Empty camera scores or negative switching penalty')
    values = dict(blocks[0])
    parents = []
    for row in blocks[1:]:
        next_values, parent = {},{}
        for key,score in row.items():
            def objective(old):
                cost = 0. if old==key else penalty*(.65 if old.split(':')[0]==key.split(':')[0] else 1.)
                return values[old]-cost
            best = max(values,key=lambda old:(objective(old),old==key,old))
            next_values[key] = score+objective(best)
            parent[key] = best
        values = next_values
        parents.append(parent)
    path = [min(values,key=lambda key:(-values[key],key))]
    for row in reversed(parents):
        path.append(row[path[-1]])
    return path[::-1]
