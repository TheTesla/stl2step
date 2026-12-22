"""Indexed triangle mesh: welding, repair and topology."""

from dataclasses import dataclass

import numpy as np

from stl2step._accel import njit


@dataclass
class Mesh:
    """Indexed mesh with consistent orientation.

    ``adj[i, k]`` is the triangle across edge ``k`` (from corner ``k`` to
    ``k + 1``) of triangle ``i`` or -1 for open and non-manifold edges.
    ``body`` labels the connected components.
    """

    v: np.ndarray
    t: np.ndarray
    adj: np.ndarray
    body: np.ndarray

    @property
    def size(self):
        """Length of the bounding box diagonal."""
        return float(np.linalg.norm(np.ptp(self.v, axis=0)))

    @property
    def closed(self):
        """True if every edge joins exactly two triangles."""
        return bool((self.adj >= 0).all())

    def volume(self):
        """Enclosed (signed) volume."""
        a, b, c = self.v[self.t].transpose(1, 0, 2)
        return float(np.einsum("ij,ij->", a - self.v[0], np.cross(b - self.v[0], c - self.v[0])) / 6)

    def area(self):
        """Total surface area."""
        a, b, c = self.v[self.t].transpose(1, 0, 2)
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def weld(triangles, eps):
    """Merge vertices closer than ``eps``; returns vertices and indices."""
    pts = triangles.reshape(-1, 3) + 0.0  # turns -0.0 into 0.0
    v, idx = np.unique(pts, axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    if eps > 0 and len(v):
        parent = _weld_close(v, np.floor((v - v.min(axis=0)) / eps).astype(np.int64), eps)
        roots, new = np.unique(parent, return_inverse=True)
        v, idx = v[roots], new[idx]
    return v, idx.reshape(-1, 3).astype(np.int64)


@njit
def _weld_close(v, cell, eps):
    """Union of all vertices closer than ``eps`` (sweep over sorted x)."""
    # v is sorted by x because it comes from np.unique
    n = len(v)
    parent = np.arange(n)
    for i in range(n):
        j = i + 1
        while j < n and v[j, 0] - v[i, 0] <= eps:
            if abs(cell[j, 1] - cell[i, 1]) <= 1 and abs(cell[j, 2] - cell[i, 2]) <= 1:
                d = (v[j, 0] - v[i, 0]) ** 2 + (v[j, 1] - v[i, 1]) ** 2 + (v[j, 2] - v[i, 2]) ** 2
                if d <= eps * eps:
                    a, b = i, j
                    while parent[a] != a:
                        a = parent[a]
                    while parent[b] != b:
                        b = parent[b]
                    parent[max(a, b)] = min(a, b)
            j += 1
    for i in range(n):
        a = i
        while parent[a] != a:
            a = parent[a]
        parent[i] = a
    return parent


def adjacency(t):
    """Neighbour triangle per edge; -1 where an edge has not two triangles."""
    n = len(t)
    a = t.reshape(-1)
    b = t[:, [1, 2, 0]].reshape(-1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((hi, lo))
    lo, hi = lo[order], hi[order]
    same = np.append((lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1]), False)
    prev = np.append(False, same[:-1])
    after = np.append(same[1:], False)
    first = np.nonzero(same & ~prev & ~after)[0]  # groups of exactly two
    adj = np.full(3 * n, -1, dtype=np.int64)
    adj[order[first]] = order[first + 1] // 3
    adj[order[first + 1]] = order[first] // 3
    return adj.reshape(n, 3)


def flip_degenerate(v, t, eps):
    """Remove triangles of (almost) zero height by flipping their long edge.

    STL exporters fill T-junctions with such slivers.  They carry no normal
    and would disturb the segmentation.
    """
    t = t.copy()
    for _ in range(20):
        p = v[t]
        e = np.linalg.norm(p[:, [1, 2, 0]] - p, axis=2)
        k = e.argmax(axis=1)
        area2 = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        bad = np.nonzero(area2 <= eps * e.max(axis=1))[0]
        if not len(bad):
            break
        adj = adjacency(t)
        touched = set()
        changed = False
        for i in bad:
            j = adj[i, k[i]]
            if j < 0 or i in touched or j in touched:
                continue
            a, c, b = (t[i, (k[i] + q) % 3] for q in range(3))  # long edge a-c
            d = [x for x in t[j] if x not in (a, c)]
            if len(d) != 1 or d[0] == b:
                continue
            d = d[0]
            t[i], t[j] = (a, d, b), (d, c, b)
            touched.update((i, j))
            changed = True
        if not changed:
            break
    return t


@njit
def _orient(t, adj):
    """Flip triangles in place until neighbours agree; returns body labels."""
    n = len(t)
    body = np.full(n, -1, dtype=np.int64)
    stack = np.empty(n, dtype=np.int64)
    count = 0
    flipped = 0
    for s in range(n):
        if body[s] >= 0:
            continue
        body[s] = count
        stack[0] = s
        top = 1
        while top > 0:
            top -= 1
            i = stack[top]
            for k in range(3):
                j = adj[i, k]
                if j < 0 or body[j] >= 0:
                    continue
                a, b = t[i, k], t[i, (k + 1) % 3]
                for q in range(3):
                    if t[j, q] == a and t[j, (q + 1) % 3] == b:
                        # same direction: neighbour is reversed
                        t[j, 1], t[j, 2] = t[j, 2], t[j, 1]
                        adj[j, 0], adj[j, 2] = adj[j, 2], adj[j, 0]
                        flipped += 1
                        break
                body[j] = count
                stack[top] = j
                top += 1
        count += 1
    return body, count, flipped


def inside(point, v, t):
    """Is ``point`` inside the closed triangle set?  (generalised winding)"""
    p = v[t] - point
    n = np.linalg.norm(p, axis=2)
    a, b, c = p.transpose(1, 0, 2)
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (
        n.prod(axis=1)
        + np.einsum("ij,ij->i", a, b) * n[:, 2]
        + np.einsum("ij,ij->i", b, c) * n[:, 0]
        + np.einsum("ij,ij->i", c, a) * n[:, 1]
    )
    return abs(2 * np.arctan2(num, den).sum()) > 2 * np.pi


def build(triangles, eps):
    """Weld, repair and orient a triangle soup.

    Bodies are oriented outwards; a body lying inside an odd number of others
    is a cavity and is oriented inwards.
    """
    v, t = weld(triangles, eps)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    if not len(t):
        raise ValueError("the mesh contains no valid triangles")
    # identical triangles (any orientation) are duplicates
    _, keep = np.unique(np.sort(t, axis=1), axis=0, return_index=True)
    t = flip_degenerate(v, t[np.sort(keep)], eps)
    adj = adjacency(t)
    body, count, _ = _orient(t, adj)

    shells = []
    for b in range(count):
        sel = np.nonzero(body == b)[0]
        if (adj[sel] >= 0).all():
            shells.append((b, sel, v[t[sel]]))
    for b, sel, _ in shells:
        p = v[t[sel[0], 0]]
        lo, hi = v[t[sel]].min(axis=(0, 1)), v[t[sel]].max(axis=(0, 1))
        depth = 0
        for o, other, q in shells:
            if o != b and (q.min(axis=(0, 1)) <= lo).all() and (q.max(axis=(0, 1)) >= hi).all():
                depth += inside(p, v, t[other])
        a, bb, c = (v[t[sel]] - p).transpose(1, 0, 2)
        vol = np.einsum("ij,ij->", a, np.cross(bb, c))
        if (vol > 0) == (depth % 2 == 1):
            t[sel] = t[sel][:, [0, 2, 1]]
            adj[sel] = adj[sel][:, [2, 1, 0]]
    return Mesh(v, t, adj, body)
