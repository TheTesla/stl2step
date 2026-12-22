"""Surface objects used after the segmentation, including swept surfaces.

The segmentation kernels only know the closed form kinds.  Patches that remain
afterwards are tested here for being a general *extrusion* or *surface of
revolution*; both are described by a planar profile curve (C1 cubic spline).
"""

import math

import numpy as np

from stl2step import geometry as geo
from stl2step._accel import njit
from stl2step.geometry import EXTRUSION, KIND_NAMES, PLANE, REVOLUTION
from stl2step.mesh import _weld_close


@njit
def profile_eval(prof, x, y):
    """Signed distance and normal of (x, y) to a cubic Hermite spline.

    ``prof`` holds one node per row: position, unit tangent.  A closed profile
    repeats its first node.  The normal points to the right of the curve.
    """
    n = len(prof) - 1
    best, seg, par = np.inf, 0, 0.0
    for i in range(n):
        ax, ay = prof[i, 0], prof[i, 1]
        dx, dy = prof[i + 1, 0] - ax, prof[i + 1, 1] - ay
        s = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)
        s = min(1.0, max(0.0, s))
        d = (x - ax - s * dx) ** 2 + (y - ay - s * dy) ** 2
        if d < best:
            best, seg, par = d, i, s
    a, b = prof[seg], prof[seg + 1]
    h = math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)
    px = py = tx = ty = 0.0
    for _ in range(12):
        s = par
        h0, h1 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h2, h3 = 3 * s**2 - 2 * s**3, s**3 - s**2
        d0, d1, d3 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, 3 * s**2 - 2 * s
        px = h0 * a[0] + h1 * h * a[2] + h2 * b[0] + h3 * h * b[2]
        py = h0 * a[1] + h1 * h * a[3] + h2 * b[1] + h3 * h * b[3]
        tx = d0 * a[0] + d1 * h * a[2] - d0 * b[0] + d3 * h * b[2]
        ty = d0 * a[1] + d1 * h * a[3] - d0 * b[1] + d3 * h * b[3]
        step = ((x - px) * tx + (y - py) * ty) / (tx * tx + ty * ty + 1e-300)
        new = min(1.0, max(0.0, s + step))
        if abs(new - s) < 1e-13:
            break
        par = new
    q = math.sqrt(tx * tx + ty * ty) + 1e-300
    nx, ny = ty / q, -tx / q
    return (x - px) * nx + (y - py) * ny, nx, ny


class Surface:
    """One recognised surface.

    ``sign`` is +1 if the material side agrees with the natural normal of the
    model.  ``profile`` is only set for extrusions and revolutions; it lives in
    the local x/y plane (extrusion) or in the rho/z half plane (revolution).
    """

    def __init__(self, kind, model, sign, profile=None):
        self.kind = int(kind)
        self.m = np.array(model, dtype=np.float64)
        self.sign = float(sign)
        self.profile = profile

    @property
    def name(self):
        """Human readable kind."""
        return KIND_NAMES[self.kind]

    @property
    def curved(self):
        """False for planes."""
        return self.kind != PLANE

    def evaluate(self, p):
        """Signed distance and natural unit normal at a point."""
        m = self.m
        if self.kind < EXTRUSION:
            r = geo.evaluate(self.kind, m, p[0], p[1], p[2])
            return r[0], np.array(r[1:])
        x, y, z = m[3:12].reshape(3, 3) @ (p - m[:3])
        if self.kind == EXTRUSION:
            d, a, b = profile_eval(self.profile, x, y)
            return d, a * m[3:6] + b * m[6:9]
        rho = math.hypot(x, y) + 1e-300
        d, a, b = profile_eval(self.profile, rho, z)
        return d, a * (x * m[3:6] + y * m[6:9]) / rho + b * m[9:12]

    def distances(self, pts):
        """Absolute distances of many points."""
        if self.kind == PLANE:
            return np.abs((pts - self.m[:3]) @ self.m[9:12])
        return np.array([abs(self.evaluate(p)[0]) for p in pts])

    def local(self, pts):
        """Points in the local frame."""
        return (pts - self.m[:3]) @ self.m[3:12].reshape(3, 3).T


def bessel_tangents(p, closed):
    """Unit tangents of a point sequence (parabola through three points)."""
    p = np.asarray(p, dtype=np.float64)
    d = np.diff(p, axis=0)
    h = np.linalg.norm(d, axis=1)
    s = d / h[:, None]
    t = np.empty_like(p)
    t[1:-1] = (s[:-1] * h[1:, None] + s[1:] * h[:-1, None]) / (h[:-1] + h[1:])[:, None]
    if closed:
        t[0] = t[-1] = (s[-1] * h[0] + s[0] * h[-1]) / (h[0] + h[-1])
    elif len(p) > 2:
        t[0], t[-1] = 2 * s[0] - t[1], 2 * s[-1] - t[-2]
    else:
        t[0] = t[-1] = s[0]
    return t / np.linalg.norm(t, axis=1)[:, None]


@njit
def _smooth_patch(seed, d, eps, t, adj, nrm, height, noise, free, c_max):
    """Free triangles connected smoothly to ``seed`` with normals across ``d``.

    A zero vector ``d`` disables the normal condition.
    """
    n = len(t)
    seen = np.zeros(n, dtype=np.bool_)
    out = np.empty(n, dtype=np.int64)
    out[0] = seed
    seen[seed] = True
    c, head = 1, 0
    while head < c:
        i = out[head]
        head += 1
        for k in range(3):
            j = adj[i, k]
            if j < 0 or seen[j] or not free[j]:
                continue
            dot = nrm[i, 0] * nrm[j, 0] + nrm[i, 1] * nrm[j, 1] + nrm[i, 2] * nrm[j, 2]
            if dot < c_max:
                continue
            w = abs(nrm[j, 0] * d[0] + nrm[j, 1] * d[1] + nrm[j, 2] * d[2])
            if w > eps + 2 * noise / (height[j] + 1e-300):
                continue
            seen[j] = True
            out[c] = j
            c += 1
    return out[:c].copy()


def _profile(q, tri, tol, min_nodes, max_angle):
    """Ordered profile through the projected vertices ``q`` or None.

    ``tri`` indexes ``q``.  The edges of the triangles must project to one
    simple open or closed polyline.
    """
    order = np.lexsort((q[:, 1], q[:, 0]))
    p3 = np.column_stack((q[order], np.zeros(len(q))))
    cell = np.floor((p3 - p3.min(axis=0)) / tol).astype(np.int64)
    root = _weld_close(p3, cell, tol)
    label = np.empty(len(q), dtype=np.int64)
    label[order] = np.unique(root, return_inverse=True)[1]
    k = label.max() + 1
    if k < min_nodes or k > len(q) / 2:
        return None
    node = np.stack([np.bincount(label, q[:, c]) / np.bincount(label) for c in range(2)], axis=1)
    if np.linalg.norm(q - node[label], axis=1).max() > tol:
        return None
    e = np.sort(np.concatenate([label[tri[:, [a, (a + 1) % 3]]] for a in range(3)]), axis=1)
    e = np.unique(e[e[:, 0] != e[:, 1]], axis=0)
    nb = [[] for _ in range(k)]
    for a, b in e:
        nb[a].append(b)
        nb[b].append(a)
    if max(map(len, nb)) > 2 or len(e) not in (k - 1, k):
        return None
    ends = [i for i in range(k) if len(nb[i]) == 1]
    closed = not ends
    path = [ends[0] if ends else 0]
    prev = -1
    while True:
        step = [x for x in nb[path[-1]] if x != prev]
        if not step or (len(path) > 1 and step[0] == path[0]):
            break
        prev = path[-1]
        path.append(step[0])
    if len(path) != k:
        return None
    if closed:
        path.append(path[0])
    p = node[path]
    d = np.diff(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    turn = (d[1:] * d[:-1]).sum(axis=1)
    if closed:
        turn = np.append(turn, d[0] @ d[-1])
    if turn.min() < math.cos(1.05 * max_angle):
        return None
    return np.column_stack((p, bessel_tangents(p, closed)))


def _finish(kind, m, prof, tris, nrm, area, cen):
    s = Surface(kind, m, 1.0, prof)
    dots = [s.evaluate(cen[i])[1] @ nrm[i] * area[i] for i in tris]
    # every triangle has to agree with the surface normal
    if min(abs(x) / area[i] for x, i in zip(dots, tris)) < 0.8:
        return None
    if min(dots) * max(dots) < 0:
        return None
    s.sign = 1.0 if dots[0] > 0 else -1.0
    return s


def find_swept(mesh, nrm, area, height, cen, free, facet, noise, tol, max_angle, enabled):
    """Find general extrusions and surfaces of revolution in the free triangles.

    Yields ``(surface, triangles)`` and clears ``free`` for them.
    """
    v, t, adj = mesh.v, mesh.t, mesh.adj
    c_max = math.cos(1.05 * max_angle)
    todo = free.copy()
    for seed in np.argsort(-area, kind="stable"):
        if not (free[seed] and todo[seed]):
            continue
        patch = _smooth_patch(seed, np.zeros(3), 1.0, t, adj, nrm, height, noise, free, c_max)
        if len(np.unique(facet[patch])) < 6:
            todo[patch] = False
            continue
        found = None
        if enabled[REVOLUTION]:
            for which in (0, 1):
                step = len(patch) // 2000 + 1
                p, d = geo.rotation_axis(cen[patch[::step]], nrm[patch[::step]], which)
                m = np.zeros(15)
                m[:3] = p
                geo.set_frame(m, *d)
                idx, tri = np.unique(t[patch], return_inverse=True)
                q = (v[idx] - p) @ m[3:12].reshape(3, 3).T
                rho = np.hypot(q[:, 0], q[:, 1])
                prof = _profile(
                    np.column_stack((rho, q[:, 2])), tri.reshape(-1, 3), tol, 5, max_angle
                )
                if prof is not None:
                    found = _finish(REVOLUTION, m, prof, patch, nrm, area, cen)
                if found:
                    break
        if not found and enabled[EXTRUSION]:
            for k in range(3):
                j = adj[seed, k]
                if j < 0 or facet[j] == facet[seed]:
                    continue
                d = np.cross(nrm[seed], nrm[j])
                if np.linalg.norm(d) < 1e-4:
                    continue
                d /= np.linalg.norm(d)
                if abs(d[np.abs(d).argmax()]) > 1 - 1e-6:
                    d = np.round(d)
                part = _smooth_patch(seed, d, 1e-4, t, adj, nrm, height, noise, free, c_max)
                if len(np.unique(facet[part])) < 6:
                    continue
                m = np.zeros(15)
                m[:3] = v[t[part]].reshape(-1, 3).mean(axis=0)
                geo.set_frame(m, *d)
                idx, tri = np.unique(t[part], return_inverse=True)
                q = (v[idx] - m[:3]) @ m[3:12].reshape(3, 3).T
                prof = _profile(q[:, :2], tri.reshape(-1, 3), tol, 7, max_angle)
                if prof is not None:
                    found = _finish(EXTRUSION, m, prof, part, nrm, area, cen)
                if found:
                    patch = part
                    break
        if found:
            free[patch] = False
            yield found, patch
        else:
            todo[facet == facet[seed]] = False


def _try(surface, model, pts, limit):
    new = Surface(surface.kind, model, surface.sign, surface.profile)
    return new.distances(pts).max() <= limit


def _round_nice(x, tol):
    """Shortest decimal number within ``tol`` of ``x``."""
    for digits in range(-3, 12):
        r = round(x, digits)
        if abs(r - x) <= tol:
            return r + 0.0
    return x


def beautify(surface, pts, tol, noise):
    """Snap axes and dimensions to round values where the fit allows it.

    CAD models are full of axis parallel directions and round dimensions.  A
    snapped model is only accepted while all ``pts`` stay within the limit.
    """
    if surface.kind >= EXTRUSION:
        return surface
    if len(pts) > 1500:
        pts = pts[:: len(pts) // 1500 + 1]
    limit = max(surface.distances(pts).max() * 1.2, min(tol, 4 * noise))
    m = surface.m.copy()
    axes = [9] if surface.kind not in (geo.ELL_CYLINDER, geo.ELLIPSOID) else [9, 3]
    if surface.kind != geo.SPHERE:
        frame = m.copy()
        for a in axes:
            d = frame[a : a + 3]
            k = np.abs(d).argmax()
            if 1e-15 < 1 - abs(d[k]) < 1e-5:
                e = np.zeros(3)
                e[k] = np.sign(d[k])
                if a == 9:
                    old = frame[3:6].copy()
                    geo.set_frame(frame, *e)
                    if len(axes) == 2:
                        x = old - (old @ e) * e
                        frame[3:6] = x / np.linalg.norm(x)
                        frame[6:9] = np.cross(e, frame[3:6])
                elif abs(e @ frame[9:12]) < 1e-9:
                    frame[3:6] = e
                    frame[6:9] = np.cross(frame[9:12], e)
        if _try(surface, frame, pts, limit):
            m = frame
    step = max(limit, noise)
    for idx in ([0, 1, 2], [12], [13], [14]):
        new = m.copy()
        for i in idx:
            if i == 13 and surface.kind == geo.CONE:
                new[i] = math.radians(_round_nice(math.degrees(m[i]), 0.02))
            elif i < 3 or m[i]:
                new[i] = _round_nice(m[i], step)
        if _try(surface, new, pts, limit):
            m = new
    return Surface(surface.kind, m, surface.sign)


def unify(surfaces, points, tol):
    """Let separate patches of the same surface share one identical model."""
    seen = {}
    for i, s in enumerate(surfaces):
        if s.kind >= EXTRUSION:
            continue
        axis = np.abs(s.m[9:12]) if s.kind != geo.SPHERE else np.zeros(3)
        if s.kind == PLANE:
            key = (0, *np.round(axis, 3), round(abs(s.m[:3] @ s.m[9:12]), 1))
        else:
            key = (s.kind, *np.round(axis, 2), *np.round(s.m[12:15], 1))
        for o in seen.setdefault(key, [])[:50]:
            if o.distances(points[i]).max() <= tol:
                flip = 1.0
                if s.kind == PLANE and s.m[9:12] @ o.m[9:12] < 0:
                    flip = -1.0
                surfaces[i] = Surface(s.kind, o.m, s.sign * flip)
                break
        else:
            seen[key].append(s)
