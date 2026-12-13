"""V6.8: selective real-road refinement and directed open-contour recovery.

The V6.6 certified solver and V6.7 camera/quality guards are unchanged.
Selection is experimental: compare against a matching V6.7 run before promotion.
"""
import csv
import json
from time import perf_counter

import numpy as np

import v65_motion as motion
import v66_fast as fast
import v67_quality as quality
from v6_shape_lab import transform
from v62_video import main as video_main
from v63_global import GlobalCartography
from v64_temporal import trace_quality


COUNTERS = (
    'shape_reroutes', 'shape_local_searches', 'shape_accepted',
    'shape_cleaned', 'shape_local_accepted', 'shape_adaptive_accepted',
    'shape_completed', 'shape_rejected', 'shape_skipped',
    'recovery_attempts', 'recovery_accepted', 'recovery_endpoint_rejected',
    'recovery_remaining', 'dp_segments', 'dp_early_exits',
)


def solve_layers(roads, anchors, layers, closed, tol, search, counters):
    """Run layered DP lazily: only solve transitions from reachable nodes.

    All start hypotheses for a closed contour share the segment search.
    Keep V6.7's direction and anchor costs; no invented connections.
    """
    if len(anchors) < 2 or len(anchors) != len(layers) or any(not x for x in layers):
        return None
    if closed:
        layers = list(layers)
        layers[-1] = layers[0]
    groups = {
        start: {u: (float(np.linalg.norm(roads.xy[u] - anchors[0])), [u])
                for u in layers[0] if start is None or u == start}
        for start in (layers[0] if closed else [None])
    }
    for i, (a, b) in enumerate(zip(anchors[:-1], anchors[1:])):
        reachable = {u for states in groups.values() for u in states}
        sources = [u for u in layers[i] if u in reachable]
        if not sources:
            counters['dp_early_exits'] += 1
            return None
        counters['dp_segments'] += 1
        found = search(roads, sources, layers[i+1], a, b, tol)
        trans = {u: {v: (cost + quality.direction_cost(roads, path, a, b), path)
                     for v, (cost, path) in row.items()}
                 for u, row in found.items()}
        next_groups = {}
        for start, states in groups.items():
            nxt = {}
            for u, (cost, chain) in states.items():
                for v, (delta, path) in trans.get(u, {}).items():
                    value = cost + delta + 2. * np.linalg.norm(roads.xy[v] - b)
                    if v not in nxt or value < nxt[v][0]:
                        nxt[v] = (value, chain + path[1:])
            if nxt:
                next_groups[start] = nxt
        groups = next_groups
        if not groups:
            counters['dp_early_exits'] += 1
            return None
    best = None
    for start, states in groups.items():
        sol = states.get(start) if closed else min(states.values(), key=lambda x: x[0])
        if (sol and quality.valid_chain(roads, sol[1], closed)
                and (best is None or sol[0] < best[0])):
            best = sol
    return best[1] if best else None


def node_layers(roads, anchors, tol, closed, recover=False):
    if not len(roads.xy):
        return []
    layers = []
    for j, a in enumerate(anchors):
        endpoint = recover and not closed and j in (0, len(anchors)-1)
        radius = tol * 1.35 if endpoint else max(tol * (4. if recover else 3.5), 30.)
        cap = 10 if endpoint else (7 if recover else 5)
        separation = max(tol * (.20 if endpoint else .50), 5. if endpoint else 8.)
        ds, ids = roads.tree.query(a, k=min(96 if recover else 60, len(roads.xy)))
        chosen = []
        for d, u in zip(np.atleast_1d(ds), np.atleast_1d(ids)):
            if d > radius:
                break
            if all(np.linalg.norm(roads.xy[u] - roads.xy[v]) >= separation for v in chosen):
                chosen.append(int(u))
            if len(chosen) == cap:
                break
        if not chosen:
            return []
        layers.append(chosen)
    if closed:
        layers[-1] = layers[0]
    return layers


def solve_contour(roads, q, closed, tol, search, counters, recover=False):
    anchors = quality.adaptive_anchors(q, closed, tol)
    if len(anchors) < 2:
        return None
    layers = node_layers(roads, anchors, tol, closed, recover)
    if not layers:
        counters['dp_early_exits'] += 1
        return None
    return solve_layers(roads, anchors, layers, closed,
                        tol * (1.05 if recover else .85), search, counters)


def endpoint_error(roads, target, chain):
    """Orientation-independent endpoint error, not a fabricated snap."""
    if len(target) < 2 or not chain:
        return float('inf')
    a, b = roads.xy[chain[0]], roads.xy[chain[-1]]
    x, y = target[0], target[-1]
    return float(min(max(np.linalg.norm(a-x), np.linalg.norm(b-y)),
                     max(np.linalg.norm(a-y), np.linalg.norm(b-x))))


def risk(t, tol):
    cov, prec, fine = trace_quality(t.stats, tol)
    ratio = t.stats[3] / max(t.stats[2], 1e-9)
    # Missing contours first. Among full contours, prioritize large visible
    # errors rather than spending equal search budgets on each tiny detail.
    return (not t.full, .30*(1-cov)+.30*(1-prec)+.40*(1-fine)+.30*ratio,
            len(t.target))


def needs_local(t, tol):
    _, prec, fine = trace_quality(t.stats, tol)
    return t.full and (fine < .84 or prec < .93)


def needs_adaptive(t, tol):
    cov, prec, fine = trace_quality(t.stats, tol)
    return not t.full or cov < .96 or prec < .92 or fine < .84


def recovery_candidates(roads, t, q, tol, search, counters, limit):
    """Try both directed orientations with more endpoint hypotheses.

    A full recovery must reach both source endpoints and pass the original
    tolerance quality checks; a collection of disconnected fragments is
    never marked full.
    """
    if t.full or t.closed or len(q) < 2 or limit <= 0:
        return
    for shape in (q, q[::-1]):
        if limit <= 0:
            break
        limit -= 1
        counters['recovery_attempts'] += 1
        chain = solve_contour(roads, shape, False, tol, search, counters, recover=True)
        if chain is None:
            continue
        if endpoint_error(roads, t.target, chain) > 1.35*tol:
            counters['recovery_endpoint_rejected'] += 1
            continue
        alt = quality.candidate_trace(roads, t, chain, tol)
        if alt is not None and trace_quality(alt.stats, tol)[0] >= .88:
            yield quality.clean_loops(roads, alt, tol)


class SelectivePlanner(quality.QualityPlanner):
    def __init__(self, *a, recovery_budget, **kw):
        super().__init__(*a, **kw)
        self.recovery_budget = recovery_budget

    def plan(self, a, b, previous=None, hints=()):
        # Bypass only V6.7's unconditional refinement, not its V6.6 motion
        # pass or the inherited global camera planner.
        blocks = motion.MotionPlanner.plan(self, a, b, previous, hints)
        if self.depth:
            return blocks
        for lo, hi, cam, _, _ in blocks:
            r, c = cam
            roads = self.regions[r][1]
            tol = max(c[2]*.012, 12.)
            for i in range(lo, hi):
                started = perf_counter()
                key = (cam, i)
                base = self.final[key]
                chosen = base
                original = self.selected_records.pop(key)
                selected = list(original)
                counts = dict.fromkeys(COUNTERS, 0)
                improved = set()
                prior = self.quality_state.get('keys') if (
                    self.quality_state.get('camera') == cam
                    and self.quality_state.get('index') == i-1) else None

                def commit(j, alt, mode):
                    nonlocal chosen, selected
                    if alt is None or alt is selected[j]:
                        return False
                    old = selected[j]
                    if not quality.accept_trace(old, alt, tol):
                        counts['shape_rejected'] += 1
                        return False
                    if alt.full and not old.full and not alt.closed:
                        if endpoint_error(roads, old.target, alt.chains[0]) > 1.35*tol:
                            counts['recovery_endpoint_rejected'] += 1
                            return False
                    trial = list(selected)
                    trial[j] = alt
                    candidate = quality.frame_metrics(roads, trial, base[0], tol)
                    if not (quality.frame_guard(chosen, candidate, self.gate, prior)
                            and quality.frame_guard(base, candidate, self.gate, prior)):
                        counts['shape_rejected'] += 1
                        return False
                    selected, chosen = trial, candidate
                    improved.add(j)
                    counts[mode] += 1
                    counts['shape_completed'] += int(alt.full and not old.full)
                    return True

                if self.enabled:
                    order = sorted(range(len(original)),
                                   key=lambda j: risk(original[j], tol), reverse=True)
                    # Pass 1: inexpensive loop cleanup before any graph search.
                    for j in order:
                        t = selected[j]
                        if t.stats[3] > 0:
                            commit(j, quality.clean_loops(roads, t, tol), 'shape_cleaned')

                    # Pass 2: incomplete open contours receive the first budget.
                    for j in order:
                        t = selected[j]
                        if t.full or t.closed:
                            continue
                        remaining = self.recovery_budget-counts['recovery_attempts']
                        if remaining <= 0:
                            break
                        p, _ = self.frames[i][j]
                        q = transform(p, c)
                        for alt in recovery_candidates(roads, t, q, tol,
                                                       self.memo.segments, counts, remaining):
                            if commit(j, alt, 'recovery_accepted'):
                                break

                    # Pass 3: selective fixed-endpoint repair, then expensive
                    # whole-contour solves only when errors still warrant them.
                    order = sorted(order, key=lambda j: risk(selected[j], tol), reverse=True)
                    for j in order:
                        t = selected[j]
                        if not t.full and not t.closed:
                            # Already handled by the dedicated recovery pass.
                            continue
                        before = trace_quality(t.stats, tol)
                        remaining = self.local_budget-counts['shape_local_searches']
                        if remaining > 0 and needs_local(t, tol):
                            options, calls = quality.local_options(
                                roads, t, tol, self.memo.segments, min(remaining, 1))
                            counts['shape_local_searches'] += calls
                            for alt in sorted(options, key=lambda x: -quality.merit(x, tol)):
                                if commit(j, alt, 'shape_local_accepted'):
                                    break
                        t = selected[j]
                        after = trace_quality(t.stats, tol)
                        # A significant local improvement on an otherwise good
                        # trace is a reason to skip the expensive global solve.
                        good_local = (t.full and after[0] >= .98 and after[1] >= .92
                                      and after[2] >= .80 and after[2]-before[2] >= .012)
                        if (counts['shape_reroutes'] >= self.reroutes
                                or not needs_adaptive(t, tol) or good_local):
                            counts['shape_skipped'] += 1
                            continue
                        p, closed = self.frames[i][j]
                        q = transform(p, c)
                        counts['shape_reroutes'] += 1
                        chain = solve_contour(roads, q if t.full else q[::-1],
                                              closed, tol, self.memo.segments, counts)
                        alt = quality.candidate_trace(roads, t, chain, tol)
                        if alt is not None:
                            commit(j, quality.clean_loops(roads, alt, tol),
                                   'shape_adaptive_accepted')

                counts['shape_accepted'] = len(improved)
                counts['recovery_remaining'] = sum(not t.full and not t.closed for t in selected)
                m, paths, keys = chosen
                self.final[key] = (dict(m, **counts, shape_seconds=perf_counter()-started),
                                   paths, keys)
                self.quality_state.update(camera=cam, index=i, keys=keys)
            print('[V68]', lo, hi, 'refined contours',
                  sum(self.final[(cam, i)][0]['shape_accepted'] for i in range(lo, hi)),
                  'open remaining',
                  sum(self.final[(cam, i)][0]['recovery_remaining'] for i in range(lo, hi)),
                  flush=True)
        return blocks


def configure(ap):
    original = fast.configure(ap)
    ap.add_argument('--shape-reroutes', type=int, default=2)
    ap.add_argument('--shape-local', type=int, default=2)
    ap.add_argument('--open-recovery', type=int, default=2,
                    help='Maximum directed recovery solves per frame')
    ap.add_argument('--no-shape-refine', action='store_true')
    baseline_state, quality_state = {}, {}
    def factories(args):
        roads_factory, _ = original(args)
        if not (0 <= args.shape_reroutes <= 6 and 0 <= args.shape_local <= 12
                and 0 <= args.open_recovery <= 6):
            ap.error('Shape budgets: reroutes 0-6, local 0-12, open recovery 0-6')
        scales = sorted(set(s*1000 for s in args.scales_km))
        angles = sorted(set(args.angles))
        return roads_factory, lambda *a: SelectivePlanner(
            *a, scales=scales, angles=angles, memo=motion.configure.memo,
            state=baseline_state, temporal=not args.no_temporal,
            quality_state=quality_state, reroutes=args.shape_reroutes,
            local_budget=args.shape_local, enabled=not args.no_shape_refine,
            recovery_budget=args.open_recovery)
    return factories


def main():
    video_main(graph_name='Full Hanoi', default_output='output/v68',
               cartography_factory=GlobalCartography, configure=configure, version='V6.8')
    motion.report(version='V68')
    directory = motion.configure.output
    with (directory/'frames.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    path = directory/'metrics.json'
    m = json.loads(path.read_text(encoding='utf8'))
    m.update({k: sum(int(r[k]) for r in rows) for k in COUNTERS})
    m['shape_seconds'] = sum(float(r['shape_seconds']) for r in rows)
    m['repeat_ratio'] = m['repeated_m']/max(m['length_m'], 1e-9)
    search = fast.configure.search
    m.update(search_backend='certified' if search else 'v65_full',
             corridor_factor=fast.configure.factor if search else None)
    if search:
        m.update(search.diagnostics())
    path.write_text(json.dumps(m, indent=2), encoding='utf8')
    print('[V68 QUALITY]', {k: m[k] for k in (*COUNTERS, 'shape_seconds', 'repeat_ratio')},
          flush=True)


if __name__ == '__main__':
    main()
