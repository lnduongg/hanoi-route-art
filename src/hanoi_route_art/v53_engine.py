"""V5.3: Fast-first, guarded contour alternatives and temporal stability."""
from dataclasses import dataclass
import numpy as np
from shapely.geometry import LineString
from .continuous_routing import ContinuousResult
from .adaptive import edge_key
from .camera import camera_quality
from .v52_engine import canonical_key


@dataclass
class Candidate:
    result: ContinuousResult
    metrics: dict
    broken: int
    retention: float = 0.
    origin: str = "fast"

    @property
    def missing(self):
        return self.result.gaps / max(1, self.result.segments)

    def complete(self, closed):
        return bool(closed and self.result.lines and not self.broken and not self.result.gaps)


@dataclass
class Cached:
    points: object
    closed: bool
    result: ContinuousResult


def edge_lengths(result):
    return {edge_key(g): g.length for g in result.lines}


def retention(result, old):
    # Length-weighted Jaccard on unique edges: shorter routes cannot win merely
    # by deleting new edges. Old is restricted to the matching source contour.
    current = edge_lengths(result)
    union = current.keys() | old.keys()
    return sum(current[k] for k in current.keys() & old.keys()) / max(
        1e-9, sum(current[k] if k in current else old[k] for k in union))


def acceptable(base, option, closed):
    """Never trade baseline coverage or connectivity for a higher fit score."""
    a, b = base.metrics, option.metrics
    eps = 1e-9
    return (bool(option.result.lines) and
            b["coverage"] + eps >= a["coverage"] and
            option.broken <= base.broken and option.missing <= base.missing + eps and
            (not base.complete(closed) or option.complete(closed)) and
            b["precision"] >= max(0., a["precision"] - .04) and
            b["detour"] >= max(0., a["detour"] - .08))


def preference(c, closed):
    # Coverage and continuity first, modest temporal tie-break; no fit score.
    m = c.metrics
    return (m["coverage"] + .08 * (1. - c.missing)
            - .015 * min(c.broken, 6) + .035 * c.complete(closed)
            + .045 * c.retention + .015 * m["precision"])


def select(base, options, closed):
    eligible = [base] + [c for c in options if acceptable(base, c, closed)]
    return max(eligible, key=lambda c: (preference(c, closed), -c.broken,
                                       -c.missing, c.metrics["coverage"], c.metrics["precision"]))


def source_line(points, closed):
    p = np.asarray(points, dtype=float)
    if closed and not np.array_equal(p[0], p[-1]):
        p = np.vstack((p, p[0]))
    return LineString(p)


def match_previous(router, points, closed, entries):
    """Match only a nearby, similarly sized contour; consume it once per frame."""
    target = source_line(points, closed)
    limit = .45 * router.spacing
    best = None
    for key, item in entries.items():
        if item.closed != closed or not item.result.lines:
            continue
        before = source_line(item.points, closed)
        if target.length <= 1e-9 or not .85 <= before.length / target.length <= 1.15:
            continue
        if max(abs(a-b) for a,b in zip(before.bounds,target.bounds)) > limit:
            continue
        d = target.hausdorff_distance(before)
        if d > limit:
            continue
        if not closed and max(np.linalg.norm(item.points[0]-points[0]),
                              np.linalg.norm(item.points[-1]-points[-1])) > limit:
            continue
        if best is None or d < best[0]:
            best = d, key, item
    return best


def choose_v53(router, targets, bounds, previous=None, angle=0., planning=False, contour_cache=None):
    from .v5_engine import route_contour, breaks, choose_v5
    if planning:
        result, diag = choose_v5(router, targets, bounds, previous, angle, fast=True, profile="fast")
        diag.update(approx_reused=0, repaired_intervals=0, shape_accepted=0)
        return result, diag
    old = {edge_key(g) for g in previous.lines} if previous is not None else set()
    lines, length, gaps, segments = [], 0., 0, 0
    diag = dict(route_breaks=0, closed_contours=0, closed_completed=0,
                contours_reused=0, wide_retries=0, approx_reused=0,
                repaired_intervals=0, shape_accepted=0)
    available = dict(contour_cache or {})
    next_cache = {}
    for points, closed in targets:
        points = np.asarray(points, dtype=float)
        if len(points) < 2 or source_line(points, closed).length <= 1e-9:
            continue
        key = canonical_key(points, closed)
        exact = available.pop(key, None)
        if exact is not None:
            result = exact.result
            diag["contours_reused"] += 1
        else:
            match = match_previous(router, points, closed, available)
            item = None
            if match is not None:
                _, matched_key, item = match
                available.pop(matched_key)
            local_old = edge_lengths(item.result) if item is not None else {}
            def candidate(route, origin):
                return Candidate(route, camera_quality([(points, closed)], route, bounds, angle),
                                 breaks(route, closed), retention(route, local_old), origin)
            base = candidate(route_contour(router, points, closed, old, fast=True), "fast")
            options = []
            # Reuse is an alternative, never an unconditional replacement.
            if item is not None:
                prior = item.result
                if not prior.gaps or prior.segments == base.result.segments:
                    route = ContinuousResult(prior.lines, prior.length, prior.gaps, base.result.segments)
                    options.append(candidate(route, "temporal"))
            if base.broken or base.missing > .10 or base.metrics["coverage"] < .85 or (closed and not base.complete(closed)):
                route = route_contour(router, points, closed, old, shape_first=True)
                options.append(candidate(route, "wide"))
                diag["wide_retries"] += 1
                best = select(base, options, closed)
                # Try the opposite traversal only for genuinely difficult shapes.
                if best.broken >= 2 or best.missing > .20 or best.metrics["coverage"] < .70:
                    route = route_contour(router, points[::-1].copy(), closed, old, shape_first=True)
                    options.append(candidate(route, "reverse"))
                    diag["wide_retries"] += 1
            chosen = select(base, options, closed)
            result = chosen.result
            diag["approx_reused"] += int(chosen.origin == "temporal")
            diag["contours_reused"] += int(chosen.origin == "temporal")
            diag["shape_accepted"] += int(chosen.origin in ("wide", "reverse"))
        broken = breaks(result, closed)
        diag["route_breaks"] += broken
        diag["closed_contours"] += int(closed)
        diag["closed_completed"] += int(closed and bool(result.lines) and not broken and not result.gaps)
        next_cache[key] = Cached(points.copy(), closed, result)
        lines.extend(result.lines)
        length += result.length
        gaps += result.gaps
        segments += result.segments
    if contour_cache is not None:
        contour_cache.clear()
        contour_cache.update(next_cache)
    return ContinuousResult(lines, length, gaps, segments), diag
