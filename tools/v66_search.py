"""Exact, certified narrow-corridor routing over directed CSR roads."""
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from v64_temporal import local_search


def deviation(xy, a, ab, den):
    diff = xy - a
    return np.linalg.norm(diff - np.clip(diff @ ab / den, 0, 1)[:, None] * ab, axis=1)


def locate(nodes, ids):
    ids = np.asarray(ids, dtype=np.int64)
    pos = np.searchsorted(nodes, ids)
    valid = pos < len(nodes)
    valid[valid] = nodes[pos[valid]] == ids[valid]
    return pos, valid


def narrow_graph(roads, a, b, ab, den, half, radius, tol):
    """Return induced directed CSR and all outgoing boundary arcs."""
    nodes = np.asarray(roads.tree.query_ball_point((a+b)/2, radius+half,
                                                  return_sorted=True), dtype=np.int64)
    dev = deviation(roads.xy[nodes], a, ab, den)
    keep = dev <= radius
    nodes, dev = nodes[keep], dev[keep]
    m = roads.matrix
    starts = m.indptr[nodes].astype(np.int64)
    counts = m.indptr[nodes+1].astype(np.int64)-starts
    prefix = np.cumsum(counts, dtype=np.int64)-counts
    row = np.repeat(np.arange(len(nodes)), counts)
    pos = np.arange(int(counts.sum()), dtype=np.int64)+np.repeat(starts-prefix, counts)
    dst = m.indices[pos]
    col, inside = locate(nodes, dst)
    r, c = row[inside], col[inside]
    weights = m.data[pos[inside]]*(1+2.5*((dev[r]+dev[c])/(2*tol))**2)
    ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=len(nodes)), dtype=np.int64)]
    graph = csr_matrix((weights, c, ptr), shape=(len(nodes),len(nodes)))
    # Include even exits beyond the full corridor: conservative, never optimistic.
    erow = row[~inside]
    edev = deviation(roads.xy[dst[~inside]], a, ab, den)
    ecost = m.data[pos[~inside]]*(1+2.5*((dev[erow]+edev)/(2*tol))**2)
    return nodes, graph, erow, ecost


class CertifiedSearch:
    """Try a narrower corridor, fall back per source if an escape can compete.

    For every path leaving the induced subgraph, its first exit has cost at
    least d(source, exit_tail) + weight(exit_edge). All later costs are >= 0.
    Only accept a source when all its requested distances are strictly below
    that lower bound (or no exit is reachable). Equal-cost paths *inside*
    the narrow corridor may have different tie-breaking from the full graph.
    """
    def __init__(self, factor=2.5):
        self.factor = factor
        self.calls = self.narrow_calls = self.full_calls = 0
        self.certified_sources = self.fallback_sources = 0
        self.narrow_seconds = self.full_seconds = 0.

    def full(self, roads, sources, targets, a, b, tol):
        self.full_calls += 1
        self.fallback_sources += len(sources)
        t = perf_counter()
        try:
            return local_search(roads, sources, targets, a, b, tol)
        finally:
            self.full_seconds += perf_counter()-t

    def __call__(self, roads, sources, targets, a, b, tol):
        self.calls += 1
        out = {u:{} for u in sources}
        if not sources or not targets:
            return out
        ab = b-a; den = max(float(ab@ab), 1e-9); half = np.linalg.norm(ab)/2
        limit = max(5*tol, 5*half)
        endpoint_dev = deviation(roads.xy[list(sources)+list(targets)], a, ab, den)
        radius = max(self.factor*tol, float(endpoint_dev.max())+.1*tol)
        # Avoid paying for two similarly sized graphs.
        if radius >= .72*limit:
            return self.full(roads,sources,targets,a,b,tol)
        self.narrow_calls += 1
        t = perf_counter()
        nodes, graph, erow, ecost = narrow_graph(roads,a,b,ab,den,half,radius,tol)
        src, svalid = locate(nodes,sources); dst, dvalid = locate(nodes,targets)
        if not svalid.all() or not dvalid.all():
            self.narrow_seconds += perf_counter()-t
            return self.full(roads,sources,targets,a,b,tol)
        dist, prev = dijkstra(graph, directed=True, indices=src, return_predecessors=True)
        fallback = []
        for i,u in enumerate(sources):
            best = dist[i,dst]
            lower = float(np.min(dist[i,erow]+ecost)) if len(erow) else np.inf
            # Leave margin for floating point error. Inf is certified only
            # when no exit can be reached, so unreachable paths stay absent.
            if np.isfinite(lower) and not np.all(best < lower-1e-9*max(1.,abs(lower))):
                fallback.append(u)
                continue
            self.certified_sources += 1
            for v,j,cost in zip(targets,dst,best):
                if not np.isfinite(cost):
                    continue
                chain = [v]; j = int(j)
                while j != src[i]:
                    j = int(prev[i,j]); chain.append(int(nodes[j]))
                out[u][v] = (float(cost), chain[::-1])
        self.narrow_seconds += perf_counter()-t
        if fallback:
            out.update(self.full(roads,fallback,targets,a,b,tol))
        return out

    def diagnostics(self):
        return dict(certified_search_calls=self.calls, narrow_search_calls=self.narrow_calls,
                    full_fallback_calls=self.full_calls, certified_sources=self.certified_sources,
                    fallback_sources=self.fallback_sources, narrow_search_seconds=self.narrow_seconds,
                    full_fallback_seconds=self.full_seconds)
