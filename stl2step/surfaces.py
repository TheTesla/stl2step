"""Surface objects used after the segmentation, including swept surfaces.

The segmentation kernels only know the closed form kinds.  The general kinds
are described by splines:

* extrusion, helical: profile in the local x/y plane, moved along z; for the
  helical kind ``m[12]`` is the rotation per unit of z,
* revolution: profile in the rho/z half plane,
* freeform: height field over the local x/y plane.
"""

import math

import numpy as np

from stl2step import geometry as geo
from stl2step import splinefit
from stl2step._accel import njit
from stl2step.geometry import (
    EXTRUSION,
    FREEFORM,
    HELICAL,
    KIND_NAMES,
    PLANE,
    REVOLUTION,
)


@njit
def profile_eval(prof, x, y):
    """Signed distance and normal of (x, y) to a planar cubic spline.

    ``prof`` is a node array of :mod:`stl2step.splinefit`.  The normal points
    to the right of the curve.
    """
    n = len(prof) - 1
    best, seg, par = np.inf, 0, 0.0
    # coarse search on four chords per segment, then Newton
    for i in range(n):
        a, b = prof[i], prof[i + 1]
        h = b[4] - a[4]
        qx, qy = a[0], a[1]
        for j in range(1, 5):
            s = 0.25 * j
            h0, h1 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
            h2, h3 = 3 * s**2 - 2 * s**3, s**3 - s**2
            rx = h0 * a[0] + h1 * h * a[2] + h2 * b[0] + h3 * h * b[2]
            ry = h0 * a[1] + h1 * h * a[3] + h2 * b[1] + h3 * h * b[3]
            dx, dy = rx - qx, ry - qy
            w = ((x - qx) * dx + (y - qy) * dy) / (dx * dx + dy * dy + 1e-300)
            w = min(1.0, max(0.0, w))
            d = (x - qx - w * dx) ** 2 + (y - qy - w * dy) ** 2
            if d < best:
                best, seg, par = d, i, s - 0.25 + 0.25 * w
            qx, qy = rx, ry
    a, b = prof[seg], prof[seg + 1]
    h = b[4] - a[4]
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
    ex, ey = x - px, y - py
    d = ex * nx + ey * ny
    along = ex * -ny + ey * nx
    if abs(along) > 1e-6 * (abs(tx) + abs(ty)) and (seg == 0 or seg == n - 1):
        # beyond the end of an open profile: distance grows, tangent plane kept
        full = math.sqrt(ex * ex + ey * ey)
        d = full if d >= 0 else -full
    return d, nx, ny


@njit
def height_eval(net, box, x, y):
    """Value and gradient of a bicubic B-spline height field.

    ``net`` holds the control heights of a uniform cubic B-spline over ``box``
    (x0, y0, width of one cell in x and y).
    """
    nu, nv = net.shape[0] - 3, net.shape[1] - 3
    a, b = (x - box[0]) / box[2], (y - box[1]) / box[3]
    i, j = min(max(int(math.floor(a)), 0), nu - 1), min(max(int(math.floor(b)), 0), nv - 1)
    s, t = a - i, b - j
    f = fx = fy = 0.0
    for p in range(4):
        wp, dp = _cubic(p, s)
        for q in range(4):
            wq, dq = _cubic(q, t)
            c = net[i + p, j + q]
            f += wp * wq * c
            fx += dp * wq * c
            fy += wp * dq * c
    return f, fx / box[2], fy / box[3]


@njit
def _cubic(k, s):
    """Uniform cubic B-spline weight ``k`` and its derivative."""
    if k == 0:
        return (1 - s) ** 3 / 6, -((1 - s) ** 2) / 2
    if k == 1:
        return (3 * s**3 - 6 * s**2 + 4) / 6, (3 * s**2 - 4 * s) / 2
    if k == 2:
        return (-3 * s**3 + 3 * s**2 + 3 * s + 1) / 6, (-3 * s**2 + 2 * s + 1) / 2
    return s**3 / 6, s**2 / 2


@njit
def general_eval(kind, m, prof, net, box, px, py, pz):
    """Signed distance and unit normal for the spline based kinds."""
    dx, dy, dz = px - m[0], py - m[1], pz - m[2]
    x = dx * m[3] + dy * m[4] + dz * m[5]
    y = dx * m[6] + dy * m[7] + dz * m[8]
    z = dx * m[9] + dy * m[10] + dz * m[11]
    if kind == EXTRUSION:
        d, a, b = profile_eval(prof, x, y)
        c = 0.0
    elif kind == REVOLUTION:
        rho = math.sqrt(x * x + y * y) + 1e-300
        d, r, c = profile_eval(prof, rho, z)
        a, b = r * x / rho, r * y / rho
    elif kind == HELICAL:
        w = m[12] * z
        cs, sn = math.cos(w), math.sin(w)
        qx, qy = cs * x + sn * y, cs * y - sn * x
        d, u, v = profile_eval(prof, qx, qy)
        c = m[12] * (u * qy - v * qx)
        g = math.sqrt(1.0 + c * c)
        d, c = d / g, c / g
        a, b = (cs * u - sn * v) / g, (sn * u + cs * v) / g
    else:
        f, fx, fy = height_eval(net, box, x, y)
        g = math.sqrt(1.0 + fx * fx + fy * fy)
        d, a, b, c = (z - f) / g, -fx / g, -fy / g, 1.0 / g
    return (
        d,
        a * m[3] + b * m[6] + c * m[9],
        a * m[4] + b * m[7] + c * m[10],
        a * m[5] + b * m[8] + c * m[11],
    )


@njit
def _many(kind, m, prof, net, box, pts):
    out = np.empty((len(pts), 4))
    for i in range(len(pts)):
        if kind < EXTRUSION:
            r = geo.evaluate(kind, m, pts[i, 0], pts[i, 1], pts[i, 2])
        else:
            r = general_eval(kind, m, prof, net, box, pts[i, 0], pts[i, 1], pts[i, 2])
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = r
    return out


_NO_PROFILE = np.zeros((2, 5))
_NO_NET = np.zeros((4, 4))
_NO_BOX = np.ones(4)


class Surface:
    """One recognised surface.

    ``sign`` is +1 if the outward side of the mesh agrees with the natural
    normal of the model.
    """

    def __init__(self, kind, model, sign, profile=None, net=None, box=None):
        self.kind = int(kind)
        self.m = np.array(model, dtype=np.float64)
        self.sign = float(sign)
        self.profile = _NO_PROFILE if profile is None else np.ascontiguousarray(profile)
        self.net = _NO_NET if net is None else np.ascontiguousarray(net)
        self.box = _NO_BOX if box is None else np.asarray(box, dtype=np.float64)

    @property
    def name(self):
        """Human readable kind."""
        return KIND_NAMES[self.kind]

    @property
    def curved(self):
        """False for planes."""
        return self.kind != PLANE

    @property
    def closed_profile(self):
        """Does the profile curve return to its start?"""
        return bool(np.linalg.norm(self.profile[0, :2] - self.profile[-1, :2]) < 1e-9)

    def evaluate(self, p):
        """Signed distance and natural unit normal at a point."""
        if self.kind < EXTRUSION:
            r = geo.evaluate(self.kind, self.m, p[0], p[1], p[2])
        else:
            r = general_eval(
                self.kind, self.m, self.profile, self.net, self.box, p[0], p[1], p[2]
            )
        return r[0], np.array(r[1:])

    def evaluate_many(self, pts):
        """Array of (distance, normal) rows."""
        return _many(
            self.kind, self.m, self.profile, self.net, self.box, np.ascontiguousarray(pts)
        )

    def distances(self, pts):
        """Absolute distances of many points."""
        return np.abs(self.evaluate_many(pts)[:, 0])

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


# --------------------------------------------------------------------------
# kinematic surfaces: invariant under a translation, rotation or screw motion
# --------------------------------------------------------------------------
def section_points(kind, m, pts):
    """Move points along the motion into the profile plane."""
    q = (pts - m[:3]) @ m[3:12].reshape(3, 3).T
    if kind == REVOLUTION:
        return np.column_stack((np.hypot(q[:, 0], q[:, 1]), q[:, 2]))
    if kind == HELICAL:
        w = m[12] * q[:, 2]
        c, s = np.cos(w), np.sin(w)
        return np.column_stack((c * q[:, 0] + s * q[:, 1], c * q[:, 1] - s * q[:, 0]))
    return q[:, :2]


@njit
def grow_kinematic(seed, p0, d, h, trans, cen, tn, adj, free, c_max, sin_max):
    """Triangles connected to ``seed`` whose normals are across the motion."""
    n = len(cen)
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
            nx, ny, nz = tn[j, 0], tn[j, 1], tn[j, 2]
            if tn[i, 0] * nx + tn[i, 1] * ny + tn[i, 2] * nz < c_max:
                continue
            vx, vy, vz = d[0], d[1], d[2]
            if not trans:
                x, y, z = cen[j, 0] - p0[0], cen[j, 1] - p0[1], cen[j, 2] - p0[2]
                vx, vy, vz = (
                    h * d[0] + d[1] * z - d[2] * y,
                    h * d[1] + d[2] * x - d[0] * z,
                    h * d[2] + d[0] * y - d[1] * x,
                )
            dot = abs(vx * nx + vy * ny + vz * nz)
            if dot > sin_max * math.sqrt(vx * vx + vy * vy + vz * vz):
                continue
            seen[j] = True
            out[c] = j
            c += 1
    return out[:c].copy()


@njit
def ball(seed, limit, adj, free, tn, c_max):
    """Smoothly connected free triangles around ``seed``, breadth first."""
    n = len(adj)
    seen = set()
    seen.add(seed)
    out = np.empty(min(limit + 3, n), dtype=np.int64)
    out[0] = seed
    c, head = 1, 0
    while head < c and c < limit:
        i = out[head]
        head += 1
        for k in range(3):
            j = adj[i, k]
            if j < 0 or not free[j] or j in seen or c >= len(out):
                continue
            if tn[i, 0] * tn[j, 0] + tn[i, 1] * tn[j, 1] + tn[i, 2] * tn[j, 2] < c_max:
                continue
            seen.add(j)
            out[c] = j
            c += 1
    return out[:c].copy()


def smooth_normals(mesh, nrm, area, max_angle):
    """Triangle normals averaged over the three smooth neighbours."""
    out = nrm * area[:, None]
    for k in range(3):
        j = mesh.adj[:, k]
        ok = (j >= 0) & ((nrm * nrm[j]).sum(axis=1) > math.cos(max_angle))
        out[ok] += (nrm * area[:, None])[j[ok]]
    return out / (np.linalg.norm(out, axis=1)[:, None] + 1e-300)


def fit_profile(kind, m, pts, tol):
    """Profile spline of a kinematic surface from its vertices, or None."""
    q = section_points(kind, m, pts)
    if len(q) > 6000:
        q = q[:: len(q) // 6000 + 1]
    got = splinefit.order_points(q)
    if got is None:
        return None
    q, closed, distinct = got
    if distinct < 5:
        return None
    if closed:
        q = np.vstack((q, q[:1]))
    # neighbours that nearly coincide only add noise to the chord length
    keep = [0]
    gap = np.linalg.norm(np.ptp(q, axis=0)) / 1500
    for i in range(1, len(q) - 1):
        if np.linalg.norm(q[i] - q[keep[-1]]) > gap:
            keep.append(i)
    q = q[[*keep, len(q) - 1]]
    prof = splinefit.fit(q, closed, 0.8 * tol, 60, False, distinct)
    if prof is None and tol > 0:
        # few exact rings: interpolate them
        if len(q) <= 200 and distinct >= len(q) - 1:
            t = bessel_tangents(q, closed)
            k = np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
            prof = np.column_stack((q, t, k))
    if prof is not None and not closed:
        prof = _extended(prof, kind == REVOLUTION)
    return prof


def _extended(prof, keep_positive):
    """Prolong an open profile a little so that contours stay inside."""
    d = 0.02 * (prof[-1, 4] - prof[0, 4])
    first, last = prof[0].copy(), prof[-1].copy()
    first[:2] -= d * first[2:4]
    last[:2] += d * last[2:4]
    first[4] -= d
    last[4] += d
    rows = [prof]
    if not (keep_positive and first[0] <= 0):
        rows.insert(0, first[None])
    if not (keep_positive and last[0] <= 0):
        rows.append(last[None])
    return np.vstack(rows)


def kinematic_candidates(mesh, nrm, area, cen, free, tol, max_angle, enabled, min_tris=12):
    """Yield (surface, triangles) for extrusions, revolutions and helicoids.

    Seeds are smooth patches of different size.  Every patch proposes motions;
    each is grown, refitted and finally checked against its fitted profile.
    """
    c_max = math.cos(1.05 * max_angle)
    tn = smooth_normals(mesh, nrm, area, max_angle)
    todo = free.copy()
    size = mesh.size
    tries = 0
    for seed in np.argsort(-area, kind="stable"):
        if not todo[seed] or tries > 150:
            continue
        tries += 1
        best = None
        for limit in (10**9, 600, 80):
            patch = ball(seed, min(limit, len(todo)), mesh.adj, todo, nrm, c_max)
            if len(patch) < min_tris:
                break
            if limit != 10**9 and len(patch) < limit:
                continue  # already covered by the larger patch
            for cand in _motions(patch, cen, tn, area, size, enabled):
                got = _grow_motion(
                    seed, *cand, mesh, nrm, tn, area, cen, todo, tol, c_max, max_angle, size
                )
                if got and (best is None or len(got[1]) > 1.1 * len(best[1])):
                    best = got
            if best:
                break
        if best and len(best[1]) >= min_tris:
            todo[best[1]] = False
            yield best
        else:
            todo[ball(seed, 40, mesh.adj, todo, nrm, c_max)] = False


def _snap(d):
    k = np.abs(d).argmax()
    if abs(d[k]) > 1 - 2e-5:
        e = np.zeros(3)
        e[k] = np.sign(d[k])
        return e
    return d


def _motions(tris, cen, tn, area, size, enabled):
    """Candidate motions (kind, point, direction, pitch) of a patch."""
    step = len(tris) // 3000 + 1
    sel = tris[::step]
    c, n = cen[sel], tn[sel]
    w, v = np.linalg.eigh((n * area[sel, None]).T @ n)
    if enabled[EXTRUSION] and w[0] < 0.003 * w[1]:
        yield EXTRUSION, c.mean(axis=0), _snap(v[:, 0]), 0.0
    if w[1] < 0.003 * w[2]:
        return  # nearly flat: axes are arbitrary
    for which in (0, 1):
        p, d, h = geo.motion_axis(np.ascontiguousarray(c), np.ascontiguousarray(n), which)
        if not np.isfinite(p).all() or np.abs(p - c.mean(axis=0)).max() > 5 * size:
            continue
        if enabled[REVOLUTION] and abs(h) < 0.02 * size:
            yield REVOLUTION, p, _snap(d), 0.0
        if enabled[HELICAL] and 1e-3 * size < abs(h) < 5 * size:
            yield HELICAL, p, _snap(d), h


def _refit_motion(kind, tris, cen, tn, area):
    step = len(tris) // 4000 + 1
    c, n = np.ascontiguousarray(cen[tris[::step]]), np.ascontiguousarray(tn[tris[::step]])
    if kind == EXTRUSION:
        _, v = np.linalg.eigh((n * area[tris[::step], None]).T @ n)
        return c.mean(axis=0), _snap(v[:, 0]), 0.0
    best = None
    for which in (0, 1):
        p, d, h = geo.motion_axis(c, n, which)
        if kind == REVOLUTION:
            h = 0.0
        vel = h * d + np.cross(d, c - p)
        err = np.abs((vel * n).sum(axis=1)) / (np.linalg.norm(vel, axis=1) + 1e-300)
        if best is None or err.mean() < 0.7 * best[0]:
            best = err.mean(), p, _snap(d), h
    return best[1:]


def _polish(kind, m, pts, tol):
    """Refine axis and pitch by minimising the scatter around the profile.

    The motion estimated from facet normals is slightly inaccurate; vertices
    are exact.  Gauss-Newton on the distances to the current profile.
    """
    prof = None
    if len(pts) > 2500:
        pts = pts[:: len(pts) // 2500 + 1]
    for relax in (30.0, 8.0, 2.0, 1.0, 1.0):
        new = fit_profile(kind, m, pts, relax * tol)
        if new is None:
            if prof is None:
                continue
            break
        prof = new
        for _ in range(3):
            s = Surface(kind, m, 1.0, prof)
            e = s.evaluate_many(pts)
            r = pts - m[:3]
            jac = np.column_stack((-e[:, 1:], -np.cross(r, e[:, 1:])))
            if kind == HELICAL:
                z = r @ m[9:12]
                jac = np.column_stack((jac, -z * (np.cross(m[9:12], r) * e[:, 1:]).sum(axis=1)))
            sc = np.linalg.norm(jac, axis=0) + 1e-12
            dx = np.linalg.lstsq(jac / sc, -e[:, 0], rcond=1e-3)[0] / sc
            step = np.zeros(6)
            step[:6] = dx[:6]
            m2 = geo._step(PLANE, m, step, 1.0)
            if kind == HELICAL:
                m2[12] = m[12] + dx[6]
            if (Surface(kind, m2, 1.0, prof).distances(pts) ** 2).sum() >= (e[:, 0] ** 2).sum():
                break
            m = m2
    return m


def _grow_motion(seed, kind, p, d, h, mesh, nrm, tn, area, cen, free, tol, c_max, max_angle, size):
    last = 0
    for sin_max in (0.12, 0.07, 0.05, 0.05):
        tris = grow_kinematic(
            seed, p, d, h, kind == EXTRUSION, cen, tn, mesh.adj, free, c_max, sin_max
        )
        if len(tris) < 12 or len(tris) < 0.3 * last:
            return None
        last = len(tris)
        p, d, h = _refit_motion(kind, tris, cen, tn, area)
    m = np.zeros(15)
    m[:3] = p
    geo.set_frame(m, *d)
    if kind == HELICAL:
        if abs(h) < 1e-4 * size:
            return None
        m[12] = 1.0 / h
    pts = mesh.v[np.unique(mesh.t[tris])]
    if kind == REVOLUTION:
        q = section_points(kind, m, pts)
        m[:3] += q[:, 1].mean() * m[9:12]
    m = _polish(kind, m, pts, tol)
    # keep what really fits, refit, then grow over everything that fits
    prof = None
    for relax in (4.0, 1.5, 1.0):
        prof = fit_profile(kind, m, pts, relax * tol)
        if prof is None:
            continue
        s = Surface(kind, m, 1.0, prof)
        tris = _members(s, seed, mesh, nrm, cen, free, relax * tol, max_angle)
        if tris is None or len(tris) < 12:
            return None
        pts = mesh.v[np.unique(mesh.t[tris])]
    if prof is None:
        return None
    s = Surface(kind, m, 1.0, prof)
    e = s.evaluate_many(cen[tris])
    s.sign = 1.0 if ((e[:, 1:] * nrm[tris]).sum(axis=1) * area[tris]).sum() >= 0 else -1.0
    # reject profiles along which the points hardly move (needs a real sweep)
    q = section_points(kind, m, pts)
    if len(pts) < 2.0 * min(len(np.unique(np.round(q / (4 * tol)), axis=0)), len(prof)):
        return None
    return s, tris


@njit
def _connected(seed, adj, ok):
    out = np.empty(len(ok), dtype=np.int64)
    seen = np.zeros(len(ok), dtype=np.bool_)
    out[0] = seed
    seen[seed] = True
    c, head = 1, 0
    while head < c:
        i = out[head]
        head += 1
        for k in range(3):
            j = adj[i, k]
            if j >= 0 and ok[j] and not seen[j]:
                seen[j] = True
                out[c] = j
                c += 1
    return out[:c].copy()


def members_mask(s, mesh, nrm, cen, free, tol, max_angle, idx=None):
    """Free triangles lying on surface ``s`` (distance and normal), as mask."""
    if idx is None:
        idx = np.nonzero(free)[0]
    vid, inv = np.unique(mesh.t[idx], return_inverse=True)
    near = s.distances(mesh.v[vid]) <= tol
    good = near[inv.reshape(-1, 3)].all(axis=1)
    idx = idx[good]
    e = s.evaluate_many(cen[idx])
    dot = (e[:, 1:] * nrm[idx]).sum(axis=1)
    ok = np.zeros(len(mesh.t), dtype=bool)
    limit = math.cos(max(0.6 * max_angle, 0.45))
    side = s.sign if s.sign else 1.0
    ok[idx[side * dot > limit]] = True
    return ok


def _members(s, seed, mesh, nrm, cen, free, tol, max_angle):
    idx = np.nonzero(free)[0]
    both = []
    for sign in (1.0, -1.0):
        s.sign = sign
        ok = members_mask(s, mesh, nrm, cen, free, tol, max_angle, idx)
        if ok[seed]:
            both.append(_connected(seed, mesh.adj, ok))
    return max(both, key=len) if both else None


# --------------------------------------------------------------------------
# freeform height fields
# --------------------------------------------------------------------------
def _basis_rows(a, n):
    i = np.clip(np.floor(a).astype(np.int64), 0, n - 1)
    s = a - i
    w = np.stack(
        [
            (1 - s) ** 3 / 6,
            (3 * s**3 - 6 * s**2 + 4) / 6,
            (-3 * s**3 + 3 * s**2 + 3 * s + 1) / 6,
            s**3 / 6,
        ],
        axis=1,
    )
    return i, w


@njit
def _normal_matrix(i, wi, j, wj, z, nu, nv, smooth):
    """Banded normal equations of the height field fit (dense band storage)."""
    n = nu * nv
    band = 3 * nv + 4
    a = np.zeros((n, band))
    b = np.zeros(n)
    for r in range(len(z)):
        for p in range(4):
            for q in range(4):
                c = (i[r] + p) * nv + j[r] + q
                w = wi[r, p] * wj[r, q]
                b[c] += w * z[r]
                for p2 in range(4):
                    for q2 in range(4):
                        c2 = (i[r] + p2) * nv + j[r] + q2
                        if c2 >= c:
                            a[c, c2 - c] += w * wi[r, p2] * wj[r, q2]
    # thin plate like smoothing: second differences in both directions
    for p in range(nu):
        for q in range(nv):
            c = p * nv + q
            for stride, ok in ((nv, p + 2 < nu), (1, q + 2 < nv)):
                if ok:
                    for x, wx in ((0, 1.0), (1, -2.0), (2, 1.0)):
                        for y, wy in ((0, 1.0), (1, -2.0), (2, 1.0)):
                            if y >= x:
                                a[c + x * stride, (y - x) * stride] += smooth * wx * wy
            a[c, 0] += 1e-9 * smooth
    return a, b


@njit
def _band_solve(a, b):
    """Cholesky solution of a symmetric positive definite band system."""
    n, w = a.shape
    for i in range(n):
        for k in range(1, min(w, i + 1)):
            f = a[i - k, k]
            if f != 0.0:
                for q in range(w - k):
                    a[i, q] -= f * a[i - k, q + k]
                b[i] -= f * b[i - k]
        d = a[i, 0]
        if not d > 0.0:
            return False
        d = math.sqrt(d)
        for q in range(w):
            a[i, q] /= d
        b[i] /= d
    for i in range(n - 1, -1, -1):
        s = b[i]
        for q in range(1, min(w, n - i)):
            s -= a[i, q] * b[i + q]
        b[i] = s / a[i, 0]
    return True


def fit_height_field(pts, normal, tol, max_cells=24):
    """Bicubic height field over the plane across ``normal``, or None."""
    m = np.zeros(15)
    m[:3] = pts.mean(axis=0)
    geo.set_frame(m, *normal)
    q = (pts - m[:3]) @ m[3:12].reshape(3, 3).T
    # turn the frame along the principal direction: smaller parameter box
    _, v = np.linalg.eigh(np.cov(q[:, :2].T))
    c, s = v[0, 1], v[1, 1]
    x, y = m[3:6].copy(), m[6:9].copy()
    m[3:6], m[6:9] = c * x + s * y, c * y - s * x
    q = (pts - m[:3]) @ m[3:12].reshape(3, 3).T
    lo, hi = q[:, :2].min(axis=0), q[:, :2].max(axis=0)
    pad = 0.02 * (hi - lo).max() + 5 * tol
    lo, hi = lo - pad, hi + pad
    ext = hi - lo
    cells = 1
    while cells <= max_cells:
        h = ext.max() / cells
        nu, nv = (max(1, int(math.ceil(e / h - 1e-9))) for e in ext)
        if (nu + 3) * (nv + 3) > 1.2 * len(pts) + 16:
            return None
        box = np.array([lo[0], lo[1], ext[0] / nu, ext[1] / nv])
        i, wi = _basis_rows((q[:, 0] - lo[0]) / box[2], nu)
        j, wj = _basis_rows((q[:, 1] - lo[1]) / box[3], nv)
        # the smoothing weight must stay far below the data
        smooth = 1e-5 * len(pts) / ((nu + 3) * (nv + 3))
        a, b = _normal_matrix(i, wi, j, wj, q[:, 2], nu + 3, nv + 3, smooth)
        if _band_solve(a, b):
            surf = Surface(FREEFORM, m, 1.0, net=b.reshape(nu + 3, nv + 3), box=box)
            if surf.distances(pts).max() <= tol:
                return surf
        cells = cells + 1 if cells < 4 else int(cells * 1.35)
    return None


def freeform_patches(mesh, nrm, area, cen, free, tol, max_angle, min_tris=8):
    """Cover free triangles with height fields; yields (surface, triangles).

    A patch is grown while the normals stay within a cone, then fitted; if the
    fit fails the patch is halved.
    """
    c_max = math.cos(1.05 * max_angle)
    todo = free.copy()
    for seed in np.argsort(-area, kind="stable"):
        if not todo[seed]:
            continue
        axis = nrm[seed]
        for _ in range(3):
            ok = todo & (nrm @ axis > math.cos(math.radians(55)))
            ok[seed] = True
            tris = _smooth_connected(seed, mesh.adj, ok, nrm, c_max)
            a = (nrm[tris] * area[tris, None]).sum(axis=0)
            a /= np.linalg.norm(a)
            if a @ axis > 0.999 or a @ nrm[seed] < 0.6:
                break
            axis = a
        while len(tris) >= min_tris:
            axis = (nrm[tris] * area[tris, None]).sum(axis=0)
            axis /= np.linalg.norm(axis)
            surf = None
            if (nrm[tris] @ axis).min() > 0.35:
                surf = fit_height_field(mesh.v[np.unique(mesh.t[tris])], axis, tol)
            if surf is not None:
                todo[tris] = False
                yield surf, tris
                break
            # halve: keep the connected part on the seed's side
            c = cen[tris]
            _, v = np.linalg.eigh(np.cov(c.T))
            pos = (c - np.median(c, axis=0)) @ v[:, 2]
            mine = pos[0] >= 0
            half = tris[(pos >= 0) == mine]
            ok = np.zeros(len(todo), dtype=bool)
            ok[half] = True
            new = _smooth_connected(seed, mesh.adj, ok, nrm, c_max)
            if len(new) >= len(tris):
                break
            tris = new
        else:
            todo[seed] = False
        todo[seed] = False


@njit
def _smooth_connected(seed, adj, ok, nrm, c_max):
    out = np.empty(len(ok), dtype=np.int64)
    seen = np.zeros(len(ok), dtype=np.bool_)
    out[0] = seed
    seen[seed] = True
    c, head = 1, 0
    while head < c:
        i = out[head]
        head += 1
        for k in range(3):
            j = adj[i, k]
            if j >= 0 and ok[j] and not seen[j]:
                d = nrm[i, 0] * nrm[j, 0] + nrm[i, 1] * nrm[j, 1] + nrm[i, 2] * nrm[j, 2]
                if d < c_max:
                    continue
                seen[j] = True
                out[c] = j
                c += 1
    return out[:c].copy()


# --------------------------------------------------------------------------
# clean-up of recognised models
# --------------------------------------------------------------------------
def _try(surface, model, pts, limit):
    return Surface(surface.kind, model, surface.sign).distances(pts).max() <= limit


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
