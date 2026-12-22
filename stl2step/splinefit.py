"""Least squares fitting of C1 cubic splines with as few nodes as possible.

A spline is stored as node array: position (d columns), derivative (d columns)
and knot value (last column).  A closed spline repeats its first node.
"""

import math

import numpy as np


def basis(s):
    """Cubic Hermite basis: value at both ends, slope at both ends."""
    s2, s3 = s * s, s * s * s
    return 2 * s3 - 3 * s2 + 1, 3 * s2 - 2 * s3, s3 - 2 * s2 + s, s3 - s2


def evaluate(nodes, u):
    """Points of the spline at the knot values ``u``."""
    d = (nodes.shape[1] - 1) // 2
    k = nodes[:, -1]
    i = np.clip(np.searchsorted(k, u, "right") - 1, 0, len(k) - 2)
    h = k[i + 1] - k[i]
    a, b, c, e = (w[:, None] for w in basis((u - k[i]) / h))
    p, t = nodes[:, :d], nodes[:, d : 2 * d]
    return a * p[i] + b * p[i + 1] + h[:, None] * (c * t[i] + e * t[i + 1])


def slope(nodes, u):
    """Derivative of the spline."""
    d = (nodes.shape[1] - 1) // 2
    k = nodes[:, -1]
    i = np.clip(np.searchsorted(k, u, "right") - 1, 0, len(k) - 2)
    h = (k[i + 1] - k[i])[:, None]
    s = ((u - k[i]) / h[:, 0])[:, None]
    p, t = nodes[:, :d], nodes[:, d : 2 * d]
    return (
        (6 * s**2 - 6 * s) / h * (p[i] - p[i + 1])
        + (3 * s**2 - 4 * s + 1) * t[i]
        + (3 * s**2 - 2 * s) * t[i + 1]
    )


def _solve(pts, u, knots, closed, fix_ends):
    n, d = len(knots), pts.shape[1]
    i = np.clip(np.searchsorted(knots, u, "right") - 1, 0, n - 2)
    h = knots[i + 1] - knots[i]
    a, b, c, e = basis((u - knots[i]) / h)
    m = n - 1 if closed else n
    row = np.arange(len(u))
    mat = np.zeros((len(u), 2 * m))
    np.add.at(mat, (row, i % m), a)
    np.add.at(mat, (row, (i + 1) % m), b)
    np.add.at(mat, (row, m + i % m), h * c)
    np.add.at(mat, (row, m + (i + 1) % m), h * e)
    rhs = pts
    # weak regularisation keeps intervals without data well behaved
    mean = (knots[-1] - knots[0]) / (n - 1)
    reg = np.zeros((m if closed else m - 1, 2 * m))
    for r in range(len(reg)):
        w = 1e-5 * math.sqrt(len(u))
        reg[r, m + r] += w * mean
        reg[r, m + (r + 1) % m] -= w * mean
    mat = np.vstack((mat, reg))
    rhs = np.vstack((rhs, np.zeros((len(reg), d))))
    x = np.empty((2 * m, d))
    if fix_ends and not closed:
        free = np.ones(2 * m, dtype=bool)
        free[[0, m - 1]] = False
        ends = pts[[0, -1]]
        rhs = rhs - mat[:, [0, m - 1]] @ ends
        x[[0, m - 1]] = ends
        x[free] = np.linalg.lstsq(mat[:, free], rhs, rcond=1e-12)[0]
    else:
        x = np.linalg.lstsq(mat, rhs, rcond=1e-12)[0]
    idx = np.arange(n) % m
    return np.column_stack((x[idx], x[m + idx], knots))


def fit(pts, closed, tol, max_nodes=80, fix_ends=True, distinct=None):
    """Fit ordered points; returns the nodes or None.

    ``pts`` of a closed curve repeat the first point at the end.  The knots
    are refined where the error exceeds ``tol``; ``distinct`` limits the
    number of nodes to what the data can support.
    """
    pts = np.asarray(pts, dtype=np.float64)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    u = np.append(0.0, np.cumsum(step))
    if u[-1] <= 0:
        return None
    if distinct is None:
        distinct = int((step > 1e-6 * u[-1]).sum()) + 1
    limit = min(max_nodes, max(2, distinct // 2 + 1))
    knots = np.linspace(0, u[-1], min(limit, 5 if closed else 2))
    while True:
        w = u
        for _ in range(4):
            nodes = _solve(pts, w, knots, closed, fix_ends)
            r = pts - evaluate(nodes, w)
            err = np.linalg.norm(r, axis=1)
            t = slope(nodes, w)
            # move the parameters to the foot points
            new = w + (r * t).sum(axis=1) / ((t * t).sum(axis=1) + 1e-300)
            new = np.clip(new, knots[0], knots[-1])
            new[0], new[-1] = knots[0], knots[-1]
            tang = t / (np.linalg.norm(t, axis=1)[:, None] + 1e-300)
            dist = np.linalg.norm(r - (r * tang).sum(axis=1)[:, None] * tang, axis=1)
            if min(err.max(), dist.max()) <= 0.7 * tol:
                break
            w = new
        if dist.max() <= tol and err.max() <= 5 * tol:
            return nodes
        if len(knots) >= limit:
            return None
        seg = np.clip(np.searchsorted(knots, w, "right") - 1, 0, len(knots) - 2)
        worst = np.zeros(len(knots) - 1)
        np.maximum.at(worst, seg, dist)
        split = np.nonzero(worst > tol)[0]
        if not len(split):
            split = [int(err.argmax() * 0 + worst.argmax())]
        room = limit - len(knots)
        split = sorted(split, key=lambda q: -worst[q])[:room]
        knots = np.sort(np.append(knots, [(knots[q] + knots[q + 1]) / 2 for q in split]))


def order_points(q, limit=400):
    """Sort scattered 2D points lying on one simple curve.

    Thins the points to cells, connects them with a minimum spanning tree and
    requires the tree to be a single path.  Returns the sorted points, whether
    the curve is closed and the number of distinct positions, or None.
    """
    span = np.linalg.norm(np.ptp(q, axis=0))
    if span <= 0:
        return None
    # one representative per cell (the point closest to the cell mean)
    cell = span / limit
    key = np.floor((q - q.min(axis=0)) / cell).astype(np.int64)
    _, lab = np.unique(key, axis=0, return_inverse=True)
    lab = lab.reshape(-1)
    cnt = np.bincount(lab)
    c = np.stack([np.bincount(lab, q[:, k]) / cnt for k in range(2)], axis=1)
    k = len(c)
    if k < 4 or k > 6 * limit:
        return None
    # Prim's algorithm
    dist = np.linalg.norm(c - c[0], axis=1)
    par = np.zeros(k, dtype=np.int64)
    seen = np.zeros(k, dtype=bool)
    seen[0] = True
    nb = [[] for _ in range(k)]
    edge = []
    for _ in range(k - 1):
        d = np.where(seen, np.inf, dist)
        i = int(d.argmin())
        seen[i] = True
        nb[i].append(int(par[i]))
        nb[par[i]].append(i)
        edge.append(d[i])
        new = np.linalg.norm(c - c[i], axis=1)
        closer = new < dist
        par[closer & ~seen] = i
        dist = np.minimum(dist, new)

    def far(s):
        prev = {s: -1}
        todo, last = [(s, 0.0)], (0.0, s)
        while todo:
            i, a = todo.pop()
            last = max(last, (a, i))
            for j in nb[i]:
                if j not in prev:
                    prev[j] = i
                    todo.append((j, a + np.linalg.norm(c[i] - c[j])))
        return last[1], prev

    a, _ = far(0)
    b, prev = far(a)
    path = [b]
    while prev[path[-1]] >= 0:
        path.append(prev[path[-1]])
    # everything off the longest path must be a tiny spur
    on = np.zeros(k, dtype=bool)
    on[path] = True
    p = c[path]
    if not on.all():
        off = c[~on]
        gap = np.sqrt(((off[:, None] - p[None]) ** 2).sum(axis=2).min(axis=1))
        if gap.max() > 3 * cell:
            return None
    closed = len(path) > 5 and np.linalg.norm(p[0] - p[-1]) <= 1.8 * max(edge)
    ring = np.vstack((p, p[:1])) if closed else p
    # sort all points along the polyline
    seg = np.diff(ring, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    acc = np.append(0, np.cumsum(ln))
    pos = np.empty(len(q))
    for s0 in range(0, len(q), 2000):
        w = q[s0 : s0 + 2000]
        r = w[:, None] - ring[None, :-1]
        s = (r * seg[None]).sum(axis=2) / ln[None] ** 2
        if not closed:
            lo = np.zeros(len(ln))
            hi = np.ones(len(ln))
            lo[0], hi[-1] = -np.inf, np.inf
            s = np.clip(s, lo, hi)
        else:
            s = np.clip(s, 0, 1)
        d = ((r - s[:, :, None] * seg[None]) ** 2).sum(axis=2)
        i = d.argmin(axis=1)
        pos[s0 : s0 + 2000] = acc[i] + s[np.arange(len(w)), i] * ln[i]
    o = np.argsort(pos, kind="stable")
    return q[o], closed, k
