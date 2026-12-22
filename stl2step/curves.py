"""Contour curves: line, circle, ellipse, cubic spline and their fitting."""

import math

import numpy as np

from stl2step import geometry as geo
from stl2step import splinefit
from stl2step.surfaces import bessel_tangents


class Line:
    """Straight segment."""

    kind = "line"

    def __init__(self, a, b):
        self.a, self.b = np.asarray(a), np.asarray(b)

    def at(self, s):
        """Point at parameter ``s`` in 0..1."""
        return self.a + (self.b - self.a) * s

    def distances(self, pts):
        """Distance of the points to the infinite line."""
        d = self.b - self.a
        d = d / np.linalg.norm(d)
        r = pts - self.a
        return np.linalg.norm(r - np.outer(r @ d, d), axis=1)


class Conic:
    """Circle or ellipse arc, traversed counter-clockwise around ``z``."""

    def __init__(self, c, x, z, a, b, u0=0.0, u1=2 * math.pi):
        self.c, self.x, self.z = np.asarray(c), np.asarray(x), np.asarray(z)
        self.y = np.cross(z, x)
        self.a, self.b, self.u0, self.u1 = float(a), float(b), u0, u1
        self.kind = "circle" if a == b else "ellipse"

    def at(self, s):
        """Point at parameter ``s`` in 0..1."""
        u = self.u0 + (self.u1 - self.u0) * s
        return self.c + self.a * math.cos(u) * self.x + self.b * math.sin(u) * self.y

    def local(self, pts):
        """Points in the frame of the conic."""
        r = pts - self.c
        return r @ self.x, r @ self.y, r @ self.z

    def distances(self, pts):
        """Distance of the points to the full conic (first order)."""
        x, y, z = self.local(pts)
        f = (x / self.a) ** 2 + (y / self.b) ** 2 - 1
        g = 2 * np.hypot(x / self.a**2, y / self.b**2) + 1e-300
        return np.hypot(f / g, z)

    def angles(self, pts):
        """Curve parameter of the points."""
        x, y, _ = self.local(pts)
        return np.arctan2(y / self.b, x / self.a)


class Spline:
    """C1 cubic spline: nodes, derivatives and knots (default: chord length)."""

    kind = "spline"

    def __init__(self, p, t, knots=None):
        self.p, self.t = np.asarray(p), np.asarray(t)
        if knots is None:
            self.h = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
        else:
            self.h = np.diff(knots)

    @classmethod
    def fitted(cls, pts, closed, tol):
        """Spline with few nodes through ordered points, or None."""
        nodes = splinefit.fit(pts, closed, tol)
        if nodes is None:
            return None
        d = pts.shape[1]
        return cls(nodes[:, :d], nodes[:, d : 2 * d], nodes[:, -1])

    def at(self, s):
        """Point at parameter ``s`` in 0..1."""
        k = np.append(0, np.cumsum(self.h))
        u = s * k[-1]
        i = min(int(np.searchsorted(k, u, "right")) - 1, len(self.h) - 1)
        h = self.h[i]
        w = (u - k[i]) / h
        return (
            (2 * w**3 - 3 * w**2 + 1) * self.p[i]
            + (w**3 - 2 * w**2 + w) * h * self.t[i]
            + (3 * w**2 - 2 * w**3) * self.p[i + 1]
            + (w**3 - w**2) * h * self.t[i + 1]
        )

    def bspline(self):
        """Control points, knots and multiplicities (degree 3)."""
        ctrl = [self.p[0]]
        for i, h in enumerate(self.h):
            ctrl.append(self.p[i] + self.t[i] * h / 3)
            ctrl.append(self.p[i + 1] - self.t[i + 1] * h / 3)
        ctrl.append(self.p[-1])
        n = len(self.h)
        return np.array(ctrl), np.append(0, np.cumsum(self.h)), [4] + [2] * (n - 1) + [4]


def plane_frame(pts):
    """Centroid and local axes (x, y in the plane, z normal) of the points."""
    m = geo.fit_plane(np.ascontiguousarray(pts))
    return m[:3], m[3:6], m[6:9], m[9:12]


def _oriented(c, x, z, a, b, pts, closed):
    """Conic through ``pts`` with orientation and range taken from them.

    None if the points do not advance monotonically.
    """
    for sign in (1, -1):
        con = Conic(c, x, z * sign, a, b)
        u = con.angles(pts)
        d = np.diff(u)
        d -= 2 * math.pi * np.round(d / (2 * math.pi))
        if (d > 0).all():
            total = d.sum()
            if closed:
                if abs(total - 2 * math.pi) > 0.2:
                    return None
                total = 2 * math.pi
            elif total > 2 * math.pi - 1e-6:
                return None
            con.u0, con.u1 = u[0], u[0] + total
            con.step = d.max()
            return con
    return None


def fit_circle(pts, tol, closed):
    """Circle through the points or None if one is further away than ``tol``."""
    c, x, y, z = plane_frame(pts)
    r = pts - c
    if np.abs(r @ z).max() > tol:
        return None
    cx, cy, rad = geo.circle2d(r @ x, r @ y)
    extent = np.linalg.norm(np.ptp(pts, axis=0))
    if not (math.isfinite(rad) and tol < rad < 100 * extent):
        return None
    con = _oriented(c + cx * x + cy * y, x, z, rad, rad, pts, closed)
    if con is None or con.distances(pts).max() > tol:
        return None
    return con


def fit_ellipse(pts, tol, closed):
    """Ellipse through the points or None."""
    if len(pts) < 6:
        return None
    c, x, y, z = plane_frame(pts)
    r = pts - c
    if np.abs(r @ z).max() > tol:
        return None
    cx, cy, a, b, ang = geo.ellipse2d(r @ x, r @ y)
    extent = np.linalg.norm(np.ptp(pts, axis=0))
    if not (math.isfinite(a) and math.isfinite(b) and 2 * tol < b <= a < 20 * extent):
        return None
    ax = math.cos(ang) * x + math.sin(ang) * y
    con = _oriented(c + cx * x + cy * y, ax, z, a, b, pts, closed)
    if con is None or con.distances(pts).max() > tol:
        return None
    return con


def fit_line(pts, tol):
    """Line from the first to the last point or None."""
    if np.linalg.norm(pts[-1] - pts[0]) < 1e-12:
        return None
    ln = Line(pts[0], pts[-1])
    if len(pts) > 2:
        s = (pts - ln.a) @ (ln.b - ln.a)
        if ln.distances(pts).max() > tol or (np.diff(s) <= 0).any():
            return None
    return ln


def _longest(pts, i, need, fit):
    """Largest ``j`` for which ``fit(pts[i:j+1])`` succeeds (gallop, bisect)."""
    n = len(pts) - 1
    j = i + need - 1
    if j > n:
        return None, i
    cur = fit(pts[i : j + 1])
    if cur is None:
        return None, i
    step, bad = 1, n + 1
    while j < n:
        k = min(j + step, n, bad - 1)
        if k <= j:
            break
        new = fit(pts[i : k + 1])
        if new is None:
            bad, step = k, max(1, (k - j) // 2)
            if k == j + 1:
                break
        else:
            cur, j = new, k
            if bad > n:
                step *= 2
    return cur, j


def compose(pts, closed, tol, max_angle):
    """Split a polyline into lines, arcs, elliptic arcs and splines.

    This is the general "composite contour" used wherever the neighbouring
    surfaces do not determine the curve, e.g. for the outline of a sheet.
    Returns a list of curves in order.
    """
    pts = np.asarray(pts)
    if closed:
        for fit in (fit_circle, fit_ellipse):
            con = fit(pts, tol, True) if len(pts) > 7 else None
            if con is not None and con.step < 1.1 * max_angle:
                return [con]
        # start at a sharp corner, otherwise where the longest primitive ends
        ring = pts[:-1]
        d = np.diff(np.vstack((ring[-1:], pts)), axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        turn = (d[1:] * d[:-1]).sum(axis=1)
        k = int(turn.argmin())
        if turn[k] > math.cos(max_angle):
            size = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            k = int(size.argmax())  # a long edge is a line
        pts = np.vstack((ring[k:], ring[:k], ring[k : k + 1]))

    def circle(p):
        c = fit_circle(p, tol, False)
        return c if c is not None and c.step < 1.1 * max_angle else None

    def ellipse(p):
        c = fit_ellipse(p, tol, False)
        return c if c is not None and c.step < 1.1 * max_angle else None

    raw = []
    i, n = 0, len(pts) - 1
    while i < n:
        best, end = _longest(pts, i, 2, lambda p: fit_line(p, tol))
        if best is None:  # duplicate points, cannot happen on a welded mesh
            i += 1
            continue
        for need, fit in ((5, circle), (8, ellipse)):
            cur, j = _longest(pts, i, need, fit)
            if cur is not None and j - i > 1.15 * (end - i):
                best, end = cur, j
        raw.append((best, i, end))
        i = end
    # runs of single segments that turn smoothly are a free-form curve
    out = []
    k = 0
    while k < len(raw):
        e = k
        while e < len(raw) and raw[e][2] - raw[e][1] == 1:
            if e > k:
                a = raw[e - 1][0].b - raw[e - 1][0].a
                b = raw[e][0].b - raw[e][0].a
                if a @ b < math.cos(max_angle) * np.linalg.norm(a) * np.linalg.norm(b):
                    break
            e += 1
        if e - k >= 4:
            p = pts[raw[k][1] : raw[e - 1][2] + 1]
            out.append(Spline.fitted(p, False, tol) or Spline(p, bessel_tangents(p, False)))
            k = e
        else:
            for q in raw[k : max(e, k + 1)]:
                out.append(q[0])
            k = max(e, k + 1)
    return out
