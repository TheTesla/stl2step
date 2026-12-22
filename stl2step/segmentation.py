"""Hierarchical segmentation of the mesh into analytic surfaces.

The kinds compete in the fixed order "special to general"
(:data:`stl2step.geometry.KIND_NAMES`): a more general surface replaces a more
special one only if it explains clearly more triangles.  That is why the two
rings of a cylinder never turn into a sphere, although all their vertices lie
on one, and why the flat facets of a tessellated cylinder do not stay planes.

Stages (see ``docs/en/algorithm.md``):

1. :func:`find_facets` - exactly coplanar, connected triangles.
2. :func:`lock_planes` - large facets with five or more corners are planes.
3. :func:`segment` - fits whole smooth patches, then grows from local seeds.
"""

import math

import numpy as np

from stl2step._accel import njit
from stl2step.geometry import (
    CONE,
    CYLINDER,
    ELL_CYLINDER,
    ELLIPSOID,
    PLANE,
    SPHERE,
    TORUS,
    evaluate,
    fit_plane,
    initial,
    refine,
    set_frame,
    valid,
)

#: A more general kind must explain this factor more triangles to win.
GAIN = 1.15
#: At most this many vertices enter a least squares fit.
MAX_FIT_POINTS = 1500


@njit
def triangle_data(v, t):
    """Unit normals, areas, smallest heights and centroids of all triangles."""
    n = len(t)
    nrm = np.zeros((n, 3))
    area = np.zeros(n)
    height = np.zeros(n)
    cen = np.zeros((n, 3))
    for i in range(n):
        a, b, c = v[t[i, 0]], v[t[i, 1]], v[t[i, 2]]
        x = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
        y = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2])
        z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        d = math.sqrt(x * x + y * y + z * z)
        lmax = 0.0
        for k in range(3):
            p, q = v[t[i, k]], v[t[i, (k + 1) % 3]]
            lmax = max(
                lmax, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
            )
        if d > 0.0:
            nrm[i, 0], nrm[i, 1], nrm[i, 2] = x / d, y / d, z / d
            height[i] = d / math.sqrt(lmax)
        area[i] = 0.5 * d
        for k in range(3):
            cen[i, k] = (a[k] + b[k] + c[k]) / 3.0
    return nrm, area, height, cen


@njit
def find_facets(v, t, adj, nrm, area, height, noise):
    """Label connected coplanar triangles; returns the facet id per triangle."""
    n = len(t)
    facet = np.full(n, -1, dtype=np.int64)
    stack = np.empty(n, dtype=np.int64)
    count = 0
    # largest triangles first: their normals are the most precise ones
    for s in np.argsort(-area):
        if facet[s] >= 0:
            continue
        facet[s] = count
        stack[0] = s
        top = 1
        o = v[t[s, 0]]
        while top > 0:
            top -= 1
            i = stack[top]
            for k in range(3):
                j = adj[i, k]
                if j < 0 or facet[j] >= 0:
                    continue
                ang = min(0.35, 0.0015 + 2.0 * noise / (height[j] + 1e-300))
                cs = nrm[s, 0] * nrm[j, 0] + nrm[s, 1] * nrm[j, 1] + nrm[s, 2] * nrm[j, 2]
                if cs < math.cos(ang):
                    continue
                ok = True
                for q in range(3):
                    p = v[t[j, q]]
                    d = 0.0
                    for a in range(3):
                        d += (p[a] - o[a]) * nrm[s, a]
                    if abs(d) > noise:
                        ok = False
                if ok:
                    facet[j] = count
                    stack[top] = j
                    top += 1
        count += 1
    return facet, count


@njit
def _hull_corners(x, y, eps):
    """Number of corners of the 2D convex hull (straight within ``eps``)."""
    n = len(x)
    # an odd angle keeps typical edges away from the sweep direction, where
    # rounding noise would spoil the order
    x, y = 0.8138 * x + 0.5812 * y, 0.8138 * y - 0.5812 * x
    order = np.argsort(x)
    hull = np.empty(2 * n + 2, dtype=np.int64)
    c = 0
    for part in range(2):
        base = c
        for r in range(n):
            i = order[r] if part == 0 else order[n - 1 - r]
            while c - base >= 2:
                a, b = hull[c - 2], hull[c - 1]
                ux, uy = x[i] - x[a], y[i] - y[a]
                cr = ux * (y[b] - y[a]) - uy * (x[b] - x[a])
                if cr >= -eps * math.sqrt(ux * ux + uy * uy):
                    c -= 1
                else:
                    break
            hull[c] = i
            c += 1
        c -= 1  # the last point starts the other half
    return c


@njit
def lock_planes(v, t, adj, nrm, area, facet, count, order, start, noise, max_angle):
    """Flag facets that are certainly planes and never part of a curved surface.

    A facet of a tessellated cylinder or cone touches the surface only along
    two lines, one of a doubly curved surface is about as large as its smooth
    neighbours.  So a facet is locked if its convex hull has five or more
    corners and it is clearly larger than the triangles around it.
    """
    locked = np.zeros(count, dtype=np.bool_)
    c_max = math.cos(1.05 * max_angle)
    for f in range(count):
        lo, hi = start[f], start[f + 1]
        if hi - lo < 3:
            continue
        s = order[lo]
        ax = np.zeros(3)
        ax[np.argmin(np.abs(nrm[s]))] = 1.0
        ex = np.cross(nrm[s], ax)
        ex /= math.sqrt((ex**2).sum())
        ey = np.cross(nrm[s], ex)
        x = np.empty(3 * (hi - lo))
        y = np.empty(3 * (hi - lo))
        total = 0.0
        around = 0.0
        smooth = 0
        for r in range(lo, hi):
            i = order[r]
            total += area[i]
            for k in range(3):
                p = v[t[i, k]] - v[t[s, 0]]
                x[3 * (r - lo) + k] = (p * ex).sum()
                y[3 * (r - lo) + k] = (p * ey).sum()
                j = adj[i, k]
                if j >= 0 and facet[j] != f and (nrm[i] * nrm[j]).sum() > c_max:
                    around += area[j]
                    smooth += 1
        if smooth and total * smooth < 4.0 * around:
            continue
        locked[f] = _hull_corners(x, y, 2.0 * noise) >= 5
    return locked


@njit
def is_member(kind, m, sgn, v, t, nrm, height, i, tol, max_angle):
    """Does triangle ``i`` belong to the surface?

    All vertices must be within ``tol``, the triangle normal must fit the
    surface normal and the triangle must not span more than ``max_angle``.
    """
    n0 = np.zeros((3, 3))
    for k in range(3):
        p = v[t[i, k]]
        d, x, y, z = evaluate(kind, m, p[0], p[1], p[2])
        if not abs(d) <= tol:
            return False
        n0[k, 0], n0[k, 1], n0[k, 2] = x, y, z
    slack = math.asin(min(1.0, 2.0 * tol / (height[i] + 1e-300)))
    lim = min(0.55 * max_angle + slack, 1.2)
    if kind == PLANE:
        lim = min(0.02 + slack, 1.2)
    mx = n0[0, 0] + n0[1, 0] + n0[2, 0]
    my = n0[0, 1] + n0[1, 1] + n0[2, 1]
    mz = n0[0, 2] + n0[1, 2] + n0[2, 2]
    q = math.sqrt(mx * mx + my * my + mz * mz) + 1e-300
    cs = sgn * (mx * nrm[i, 0] + my * nrm[i, 1] + mz * nrm[i, 2]) / q
    if cs < math.cos(lim):
        return False
    if kind != PLANE:
        c_span = math.cos(1.08 * max_angle)
        for a in range(3):
            b = (a + 1) % 3
            if n0[a, 0] * n0[b, 0] + n0[a, 1] * n0[b, 1] + n0[a, 2] * n0[b, 2] < c_span:
                return False
    return True


@njit
def _points(v, t, tris, n, vmark, stamp):
    """Unique vertices of the first ``n`` triangles, thinned for fitting."""
    out = np.empty((3 * n, 3))
    c = 0
    for r in range(n):
        for k in range(3):
            p = t[tris[r], k]
            if vmark[p] != stamp:
                vmark[p] = stamp
                out[c] = v[p]
                c += 1
    return out[:c]


@njit
def _thin(pts):
    if len(pts) <= MAX_FIT_POINTS:
        return pts
    step = len(pts) // MAX_FIT_POINTS + 1
    return pts[::step].copy()


@njit
def _max_dist(kind, m, pts):
    worst = 0.0
    for i in range(len(pts)):
        d = abs(evaluate(kind, m, pts[i, 0], pts[i, 1], pts[i, 2])[0])
        if not d <= worst:
            worst = d
    return worst


@njit
def _orientation(kind, m, nrm, area, cen, tris, n):
    """+1 if the mesh normals agree with the model normals, else -1."""
    s = 0.0
    for r in range(n):
        i = tris[r]
        _, x, y, z = evaluate(kind, m, cen[i, 0], cen[i, 1], cen[i, 2])
        s += area[i] * (x * nrm[i, 0] + y * nrm[i, 1] + z * nrm[i, 2])
    return 1.0 if s >= 0.0 else -1.0


@njit
def fit_patch(kind, v, t, nrm, area, cen, tris, n, tol, size, vmark, ctr):
    """Fit ``kind`` to a patch.  Returns success flag, model and orientation."""
    ctr[0] += 1
    pts = _points(v, t, tris, n, vmark, ctr[0])
    best = np.zeros(15)
    if len(pts) < 4:
        return False, best, 1.0
    few = _thin(pts)
    step = n // MAX_FIT_POINTS + 1
    c2 = np.empty(((n + step - 1) // step, 3))
    n2 = np.empty_like(c2)
    for r in range(len(c2)):
        c2[r] = cen[tris[r * step]]
        n2[r] = nrm[tris[r * step]]
    for variant in range(2 if kind == TORUS else 1):
        m = initial(kind, few, c2, n2, variant)
        if not math.isfinite(m[12]) or not valid(kind, m, 5.0 * size):
            continue
        if kind != PLANE:
            # exact tessellations start (almost) exactly on the surface
            extent = math.sqrt(((few - few[0]) ** 2).sum(axis=1).max())
            if _max_dist(kind, m, few) > max(20.0 * tol, 0.05 * extent):
                continue
            m = refine(kind, m, few, size, 25, tol)
        if valid(kind, m, size) and _max_dist(kind, m, pts) <= tol:
            return True, m, _orientation(kind, m, nrm, area, cen, tris, n)
    return False, best, 1.0


@njit
def flood(kind, m, sgn, seed, v, t, adj, nrm, height, free, tol, max_angle, mark, ctr):
    """All free members of the surface connected to triangle ``seed``."""
    ctr[1] += 1
    cur = ctr[1]
    out = np.empty(64, dtype=np.int64)
    if not (free[seed] and is_member(kind, m, sgn, v, t, nrm, height, seed, tol, max_angle)):
        return out[:0]
    out[0] = seed
    mark[seed] = cur
    n = 1
    head = 0
    while head < n:
        i = out[head]
        head += 1
        for k in range(3):
            j = adj[i, k]
            if j < 0 or mark[j] == cur or not free[j]:
                continue
            if is_member(kind, m, sgn, v, t, nrm, height, j, tol, max_angle):
                mark[j] = cur
                if n == len(out):
                    new = np.empty(2 * n, dtype=np.int64)
                    new[:n] = out
                    out = new
                out[n] = j
                n += 1
    return out[:n]


@njit
def grow(kind, m, sgn, seed, v, t, adj, nrm, area, height, cen, free, tol, size,
         max_angle, mark, vmark, ctr):
    """Alternate between flooding and refitting until the patch is stable."""
    tris = flood(kind, m, sgn, seed, v, t, adj, nrm, height, free, tol, max_angle, mark, ctr)
    for _ in range(12):
        n = len(tris)
        if n < 3:
            break
        ctr[0] += 1
        pts = _points(v, t, tris, n, vmark, ctr[0])
        few = _thin(pts)
        m2 = fit_plane(few) if kind == PLANE else refine(kind, m, few, size, 15, tol)
        if not valid(kind, m2, size):
            break
        s2 = _orientation(kind, m2, nrm, area, cen, tris, n)
        t2 = flood(kind, m2, s2, seed, v, t, adj, nrm, height, free, tol, max_angle, mark, ctr)
        if len(t2) < n:
            break
        m, sgn, tris = m2, s2, t2
        if len(t2) == n:
            break
    return tris, m, sgn


@njit
def _distinct(x, gap, period):
    """Number of clusters in ``x`` and the ratio largest/smallest spacing."""
    x = np.sort(x)
    c = 1
    last = x[0]
    dmin, dmax = np.inf, 0.0
    first = x[0]
    for i in range(1, len(x)):
        if x[i] - last > gap:
            c += 1
            dmin, dmax = min(dmin, x[i] - last), max(dmax, x[i] - last)
            last = x[i]
    if period > 0.0 and c > 1:
        # drop the widest gap of an open arc
        w = first + period - last
        if w <= gap:
            c -= 1
        else:
            dmax2 = 0.0
            seen = False
            last = x[0]
            for i in range(1, len(x)):
                if x[i] - last > gap:
                    d = x[i] - last
                    if d == dmax and not seen:
                        seen = True
                    else:
                        dmax2 = max(dmax2, d)
                    last = x[i]
            if w < dmax:
                dmin, dmax = min(dmin, w), max(dmax2, w)
    return c, dmax / dmin if c > 2 else 1.0


@njit
def has_evidence(kind, m, v, t, tris, tol, vmark, ctr):
    """Is the patch over-determined enough to justify a surface of ``kind``?

    A few points always fit *some* general surface (for example any three
    coaxial rings lie on a torus), so the number of distinct positions in each
    parameter direction must exceed the degrees of freedom.
    """
    ctr[0] += 1
    n = len(tris)
    pts = _points(v, t, tris, n, vmark, ctr[0])
    if kind == PLANE:
        return True
    if n < 3:
        return False
    if kind == SPHERE:
        return len(pts) >= 7
    q = np.zeros((3, len(pts)))
    for i in range(len(pts)):
        for r in range(3):
            for k in range(3):
                q[r, i] += (pts[i, k] - m[k]) * m[3 + 3 * r + k]
    if kind == ELLIPSOID:
        if len(pts) < 14:
            return False
        for r in range(3):
            g = max(3.0 * tol, 1e-3 * m[12 + r])
            if _distinct(q[r], g, 0.0)[0] < 5 or _distinct(np.abs(q[r]), g, 0.0)[0] < 3:
                return False
        return True
    rho = np.sqrt(q[0] ** 2 + q[1] ** 2)
    ref = m[12]
    if kind == ELL_CYLINDER:
        ref = max(m[12], m[13])
    elif kind == CONE:
        ref = rho.max()
    u = np.arctan2(q[1], q[0])
    if kind == CONE:
        far = rho > 0.05 * ref  # the apex has no angle
        u = u[far]
        if len(u) < 3:
            return False
    cu, ratio = _distinct(u, max(3.0 * tol / ref, 1e-3), 2 * math.pi)
    if kind == ELL_CYLINDER:
        return cu >= 8
    if kind == TORUS:
        w = np.arctan2(q[2], rho - m[12])
        cv, rv = _distinct(w, max(3.0 * tol / m[13], 1e-3), 2 * math.pi)
        return cu >= 4 and (cv >= 5 or (cv == 4 and rv < 1.05))
    return cu >= 5 or (cu == 4 and ratio < 1.05)


@njit
def _strip(f, g, half, nrm, t, adj, facet, first, order, start, max_angle, out):
    """Collect a strip of facets running through ``f`` and its neighbour ``g``."""
    n = 0
    for r in range(start[f], start[f + 1]):
        out[n] = order[r]
        n += 1
    c_max = math.cos(1.05 * max_angle)
    nf = nrm[first[f]]
    ng = nrm[first[g]]
    turn = np.cross(nf, ng)
    turn /= math.sqrt((turn**2).sum()) + 1e-300
    for side in range(2):
        prev, cur = f, g
        if side == 1:
            prev, cur = f, -1
        for step in range(half):
            if cur < 0:
                # best continuation of ``prev`` that keeps turning the same way
                base = f if step == 0 else prev
                best = 0.9
                for r in range(start[base], start[base + 1]):
                    i = order[r]
                    for k in range(3):
                        j = adj[i, k]
                        if j < 0 or facet[j] == base:
                            continue
                        h = facet[j]
                        a, b = nrm[first[base]], nrm[first[h]]
                        if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < c_max:
                            continue
                        w = np.cross(a, b)
                        l = math.sqrt((w**2).sum()) + 1e-300
                        s = (w[0] * turn[0] + w[1] * turn[1] + w[2] * turn[2]) / l
                        if side == 1:
                            s = -s
                        if s > best:
                            best = s
                            cur = h
                if cur < 0:
                    break
            if n + start[cur + 1] - start[cur] > len(out):
                break
            for r in range(start[cur], start[cur + 1]):
                out[n] = order[r]
                n += 1
            prev, cur = cur, -1
    return n


@njit
def _ball(s, limit, t, free, vt, vs, mark, ctr, out):
    """Breadth first patch of whole vertex rings around triangle ``s``."""
    ctr[1] += 1
    cur = ctr[1]
    mark[s] = cur
    out[0] = s
    n = 1
    lo = 0
    while n < limit:
        hi = n
        for r in range(lo, hi):
            for k in range(3):
                p = t[out[r], k]
                for w in range(vs[p], vs[p + 1]):
                    j = vt[w]
                    if mark[j] != cur and free[j] and n < len(out):
                        mark[j] = cur
                        out[n] = j
                        n += 1
        if n == hi:
            break
        lo = hi
    return n


@njit
def _csr(labels, count):
    """Members of every label as (order, start) arrays."""
    start = np.zeros(count + 1, dtype=np.int64)
    for x in labels:
        start[x + 1] += 1
    for i in range(count):
        start[i + 1] += start[i]
    order = np.empty(len(labels), dtype=np.int64)
    pos = start.copy()
    for i in range(len(labels)):
        order[pos[labels[i]]] = i
        pos[labels[i]] += 1
    return order, start


@njit
def best_candidate(s, pas, loose, v, t, adj, nrm, area, height, cen, free, tol, size,
                   max_angle, enabled, facet, first, order, start, vt, vs, mark, vmark, ctr):
    """Let all kinds compete for the patch around seed triangle ``s``.

    Returns kind (-1: nothing found), model, orientation and triangles.
    """
    nk = ELLIPSOID + 1
    counts = np.zeros(nk, dtype=np.int64)
    ms = np.zeros((nk, 15))
    sgs = np.ones(nk)
    lists = [np.empty(0, dtype=np.int64) for _ in range(nk)]
    patch = np.empty(400, dtype=np.int64)
    f = facet[s]

    # doubly curved: whole vertex neighbourhoods of growing size
    hit = False
    for limit in (2, 12, 40, 100, 250):
        if limit > 40 and not loose:
            break
        n = _ball(s, limit, t, free, vt, vs, mark, ctr, patch)
        for kind in (CYLINDER, CONE, SPHERE, TORUS, ELLIPSOID):
            if not enabled[kind] or counts[kind] or (kind == ELLIPSOID and n < 12):
                continue
            if kind <= CONE and (pas == 0 or n < 4):
                continue
            ok, m, sg = fit_patch(kind, v, t, nrm, area, cen, patch, n, tol, size, vmark, ctr)
            if ok:
                tris, m, sg = grow(kind, m, sg, s, v, t, adj, nrm, area, height, cen, free,
                                   tol, size, max_angle, mark, vmark, ctr)
                if has_evidence(kind, m, v, t, tris, tol, vmark, ctr):
                    counts[kind], sgs[kind] = len(tris), sg
                    ms[kind] = m
                    lists[kind] = tris
                    hit = True
        if hit:
            break
    if pas == 0 and not hit:
        return -1, ms[0], 1.0, lists[0]

    # singly curved: strips of facets across every smooth edge of the facet
    c_max = math.cos(1.05 * max_angle)
    tried = 0
    for r in range(start[f], start[f + 1]):
        i = order[r]
        for k in range(3):
            j = adj[i, k]
            if j < 0 or facet[j] == f or not free[j] or tried >= 8:
                continue
            g = first[facet[j]]
            if (nrm[s] * nrm[g]).sum() < c_max:
                continue
            tried += 1
            for half in (4, 2, 1):
                n = _strip(f, facet[j], half, nrm, t, adj, facet, first, order, start,
                           max_angle, patch)
                for kind in (CYLINDER, CONE, ELL_CYLINDER):
                    if not enabled[kind] or (kind == ELL_CYLINDER and half < 4):
                        continue
                    ok, m, sg = fit_patch(kind, v, t, nrm, area, cen, patch, n, tol, size,
                                          vmark, ctr)
                    if not ok:
                        continue
                    tris, m, sg = grow(kind, m, sg, s, v, t, adj, nrm, area, height, cen,
                                       free, tol, size, max_angle, mark, vmark, ctr)
                    if len(tris) > counts[kind] and has_evidence(
                        kind, m, v, t, tris, tol, vmark, ctr
                    ):
                        counts[kind], sgs[kind] = len(tris), sg
                        ms[kind] = m
                        lists[kind] = tris

    if loose:
        m = np.zeros(15)
        for k in range(3):
            m[k] = cen[s, k]
        set_frame(m, nrm[s, 0], nrm[s, 1], nrm[s, 2])
        tris, m, sg = grow(PLANE, m, 1.0, s, v, t, adj, nrm, area, height, cen, free,
                           tol, size, max_angle, mark, vmark, ctr)
        counts[PLANE], sgs[PLANE] = len(tris), sg
        ms[PLANE] = m
        lists[PLANE] = tris

    best = -1
    for kind in range(nk):
        if counts[kind] and (best < 0 or counts[kind] > GAIN * counts[best]):
            best = kind
    if best == PLANE and (pas == 0 or counts[PLANE] < 2):
        best = -1
    k = max(best, 0)
    return best, ms[k], sgs[k], lists[k]


@njit
def segment(v, t, adj, nrm, area, height, cen, noise, tol, size, max_angle, enabled):
    """Assign every triangle to a surface.

    ``enabled`` is a bool per kind.  Returns the region per triangle (-1 for
    triangles left over), kinds, models and orientations of the regions and
    the facet label per triangle.
    """
    nt = len(t)
    region = np.full(nt, -1, dtype=np.int64)
    kinds = np.empty(nt, dtype=np.int64)
    models = np.empty((nt, 15))
    signs = np.empty(nt)
    nr = 0
    facet, nf = find_facets(v, t, adj, nrm, area, height, noise)
    order, start = _csr(facet, nf)
    first = np.empty(nf, dtype=np.int64)
    for f in range(nf):
        first[f] = order[start[f]]
        for r in range(start[f], start[f + 1]):
            if area[order[r]] > area[first[f]]:
                first[f] = order[r]
    locked = lock_planes(v, t, adj, nrm, area, facet, nf, order, start, noise, max_angle)
    free = np.ones(nt, dtype=np.bool_)
    mark = np.zeros(nt, dtype=np.int64)
    vmark = np.zeros(len(v), dtype=np.int64)
    ctr = np.zeros(2, dtype=np.int64)
    buf = np.empty(max(nt, 1), dtype=np.int64)

    # triangles around every vertex (compressed rows)
    vs = np.zeros(len(v) + 1, dtype=np.int64)
    for i in range(nt):
        for k in range(3):
            vs[t[i, k] + 1] += 1
    for i in range(len(v)):
        vs[i + 1] += vs[i]
    pos = vs.copy()
    vt = np.empty(3 * nt, dtype=np.int64)
    for i in range(nt):
        for k in range(3):
            vt[pos[t[i, k]]] = i
            pos[t[i, k]] += 1

    # --- stage 1: unambiguous planes ---------------------------------------
    for f in range(nf):
        if locked[f]:
            tris = order[start[f] : start[f + 1]]
            ctr[0] += 1
            m = fit_plane(_points(v, t, tris, len(tris), vmark, ctr[0]))
            sg = _orientation(PLANE, m, nrm, area, cen, tris, len(tris))
            for i in tris:
                region[i] = nr
                free[i] = False
            kinds[nr], signs[nr] = PLANE, sg
            models[nr] = m
            nr += 1

    # --- stage 2: whole smooth patches -------------------------------------
    c_max = math.cos(1.05 * max_angle)
    ctr[1] += 1
    done = np.zeros(nt, dtype=np.bool_)
    for s in range(nt):
        if not free[s] or done[s]:
            continue
        buf[0] = s
        done[s] = True
        n = 1
        head = 0
        while head < n:
            i = buf[head]
            head += 1
            for k in range(3):
                j = adj[i, k]
                if j < 0 or done[j] or not free[j]:
                    continue
                if (nrm[i] * nrm[j]).sum() >= c_max:
                    done[j] = True
                    buf[n] = j
                    n += 1
        if n < 4:
            continue
        for kind in range(ELLIPSOID + 1):
            if not enabled[kind]:
                continue
            ok, m, sg = fit_patch(kind, v, t, nrm, area, cen, buf, n, tol, size, vmark, ctr)
            if not ok:
                continue
            tris = flood(kind, m, sg, buf[0], v, t, adj, nrm, height, free, tol,
                         max_angle, mark, ctr)
            if len(tris) >= n and has_evidence(kind, m, v, t, tris, tol, vmark, ctr):
                for i in tris:
                    region[i] = nr
                    free[i] = False
                kinds[nr], signs[nr] = kind, sg
                models[nr] = m
                nr += 1
                break

    # --- stage 3: competition of local seeds -------------------------------
    # Pass 0 only accepts winners of a doubly curved hypothesis, because a
    # single band of a torus or sphere is a perfect cone on its own.  Pass 1
    # accepts everything.
    loose = tol > 4.0 * noise
    by_area = np.argsort(-area)
    for pas in range(2):
        for s in by_area:
            if not free[s] or first[facet[s]] != s:
                continue
            kind, m, sg, tris = best_candidate(
                s, pas, loose, v, t, adj, nrm, area, height, cen, free, tol, size,
                max_angle, enabled, facet, first, order, start, vt, vs, mark, vmark, ctr
            )
            if kind < 0:
                continue
            for i in tris:
                region[i] = nr
                free[i] = False
            kinds[nr], signs[nr] = kind, sg
            models[nr] = m
            nr += 1
    return region, kinds[:nr].copy(), models[:nr].copy(), signs[:nr].copy(), facet


@njit
def flatten(v, t, adj, nrm, area, height, cen, free, facet, noise, tol, size,
            max_angle, region, nr):
    """Turn everything still free into planes (stage 5).

    With a tolerance clearly above the noise neighbouring facets are merged as
    long as they stay within the tolerance.
    """
    nt = len(t)
    kinds = np.empty(nt, dtype=np.int64)
    models = np.empty((nt, 15))
    signs = np.empty(nt)
    mark = np.zeros(nt, dtype=np.int64)
    vmark = np.zeros(len(v), dtype=np.int64)
    ctr = np.zeros(2, dtype=np.int64)
    order, start = _csr(facet, facet.max() + 1 if nt else 0)
    loose = tol > 4.0 * noise
    c = 0
    for s in np.argsort(-area):
        if not free[s]:
            continue
        f = facet[s]
        n = 0
        tris = np.empty(start[f + 1] - start[f], dtype=np.int64)
        for r in range(start[f], start[f + 1]):
            if free[order[r]]:
                tris[n] = order[r]
                n += 1
        tris = tris[:n]
        ctr[0] += 1
        m = fit_plane(_points(v, t, tris, n, vmark, ctr[0]))
        sg = _orientation(PLANE, m, nrm, area, cen, tris, n)
        if loose:
            t2, m2, s2 = grow(PLANE, m, sg, s, v, t, adj, nrm, area, height, cen, free,
                              tol, size, max_angle, mark, vmark, ctr)
            if len(t2) > n:
                tris, m, sg = t2, m2, s2
        for i in tris:
            region[i] = nr + c
            free[i] = False
        kinds[c], signs[c] = PLANE, sg
        models[c] = m
        c += 1
    return kinds[:c].copy(), models[:c].copy(), signs[:c].copy()
