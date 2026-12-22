"""Boundary representation: contours between regions, loops and faces.

Neighbouring faces share their edges and vertices, so a closed mesh yields a
watertight STEP solid.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from stl2step import geometry as geo
from stl2step.curves import (
    Conic,
    Line,
    Spline,
    compose,
    fit_circle,
    fit_ellipse,
    fit_line,
)
from stl2step.surfaces import bessel_tangents


@dataclass
class Edge:
    """Curve between two vertices; ``v0 == v1`` for closed curves."""

    v0: int
    v1: int
    curve: object


@dataclass
class Face:
    """Surface index and loops of ``(edge index, forward)``."""

    surface: int
    loops: list
    body: int


@dataclass
class Brep:
    """Complete result: surfaces, shared vertices and edges, faces."""

    surfaces: list
    vertices: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    faces: list = field(default_factory=list)


def project(p, surfaces, noise):
    """Move ``p`` onto the common intersection of several surfaces.

    Newton iteration with the smallest possible displacement.  Returns the
    point and the largest remaining distance.
    """
    q = p.copy()
    worst = math.inf
    best = p
    for _ in range(15):
        ev = [s.evaluate(q) for s in surfaces]
        w = max(abs(e[0]) for e in ev)
        if w < worst:
            worst, best = w, q
        elif w > 0.9 * worst:
            break
        if w <= 0.01 * noise:
            break
        a = np.array([e[1] for e in ev])
        b = -np.array([e[0] for e in ev])
        if len(ev) == 2:
            # closed form of the pseudo inverse, tangential case damped
            c = a[0] @ a[1]
            det = 1 - c * c
            if det < 1e-3:
                q = q + 0.5 * (b[0] * a[0] + b[1] * a[1])
            else:
                l0, l1 = (b[0] - c * b[1]) / det, (b[1] - c * b[0]) / det
                q = q + l0 * a[0] + l1 * a[1]
        else:
            q = q + np.linalg.lstsq(a, b, rcond=0.03)[0]
    return best, worst


class Builder:
    """Derives the boundary representation from a segmented mesh."""

    def __init__(self, mesh, region, surfaces, tol, noise, max_angle):
        self.mesh, self.region, self.surfaces = mesh, region, surfaces
        self.tol, self.noise, self.max_angle = tol, noise, max_angle
        # a contour may leave its surfaces by this much
        self.edge_tol = max(2.0 * tol, 4.0 * noise)
        self.brep = Brep(surfaces)
        self.vertex_of = {}
        self.stats = {}

    # -- vertices ----------------------------------------------------------
    def _vertex(self, i):
        """STEP vertex of a mesh vertex, moved onto all adjacent surfaces."""
        if i not in self.vertex_of:
            p = self.mesh.v[i]
            around = [self.surfaces[r] for r in sorted(self.around[i])]
            if self.fuzzy or any(s.curved for s in around):
                q, _ = project(p, around, self.noise)
                if np.linalg.norm(q - p) <= 5 * self.tol:
                    p = q
            self.vertex_of[i] = self._add_vertex(p)
        return self.vertex_of[i]

    def _add_vertex(self, p):
        self.brep.vertices.append(p)
        return len(self.brep.vertices) - 1

    # -- contours ----------------------------------------------------------
    def _on_surfaces(self, curve, around, n):
        """Does the curve stay on its surfaces between the mesh vertices?"""
        around = [s for s in around if s.curved or curve.kind != "line"]
        if not around:
            return True
        m = min(2 * n + 1, 25)
        for k in range(m):
            p = curve.at((k + 0.5) / m)
            if any(abs(s.evaluate(p)[0]) > self.edge_tol for s in around):
                return False
        return True

    def _refined(self, pts, around, closed):
        """Extra points on the exact intersection, and tangents; or None."""
        out, tangent = [], []
        for i in range(len(pts)):
            subs = (0.0, 0.25, 0.5, 0.75) if i + 1 < len(pts) else (0.0,)
            for s in subs:
                if s == 0.0:
                    q = pts[i]
                else:
                    a = pts[i] + (pts[i + 1] - pts[i]) * s
                    q, rest = project(a, around, self.noise)
                    seg = np.linalg.norm(pts[i + 1] - pts[i])
                    if rest > self.tol or np.linalg.norm(q - a) > 0.4 * seg:
                        return None
                out.append(q)
        out = np.array(out)
        step = np.linalg.norm(np.diff(out, axis=0), axis=1)
        if step.min() < 0.02 * step.max():
            keep = np.append(True, step > 0.02 * step.max())
            keep[-1] = True
            out = out[keep]
        bez = bessel_tangents(out, closed)
        for q, b in zip(out, bez):
            t = b
            if len(around) == 2:
                x = np.cross(around[0].evaluate(q)[1], around[1].evaluate(q)[1])
                n = np.linalg.norm(x)
                if n > 0.05 and abs(x @ b) > 0.97 * n:
                    t = x / n * np.sign(x @ b)
            tangent.append(t)
        return out, np.array(tangent)

    def _rotational(self, pts, around, closed):
        """Circles implied by axes: around the axis or along a torus tube."""
        z_axis = []
        for s in around:
            if s.kind in (geo.CYLINDER, geo.CONE, geo.TORUS, geo.REVOLUTION):
                z_axis.append((s.m[:3], s.m[9:12]))
        for s in around:
            if s.kind == geo.SPHERE:
                for o in around:
                    if o.kind in (geo.PLANE, geo.CYLINDER):
                        z_axis.append((s.m[:3], o.m[9:12]))
            if s.kind == geo.TORUS:
                q = pts.mean(axis=0) - s.m[:3]
                q = q - (q @ s.m[9:12]) * s.m[9:12]
                if np.linalg.norm(q) > 0.2 * s.m[12]:
                    q = q / np.linalg.norm(q)
                    z_axis.append((s.m[:3] + q * s.m[12], np.cross(q, s.m[9:12])))
        for c, z in z_axis:
            h = (pts - c) @ z
            r = np.linalg.norm(pts - c - np.outer(h, z), axis=1)
            if np.ptp(h) > 2 * self.tol or np.ptp(r) > 2 * self.tol or r.min() < 10 * self.tol:
                continue
            c = c + h.mean() * z
            x = pts[0] - c
            x = x - (x @ z) * z
            x = x / np.linalg.norm(x)
            for sign in (1, -1):
                con = Conic(c, x, z * sign, r.mean(), r.mean())
                d = np.diff(con.angles(pts))
                d -= 2 * math.pi * np.round(d / (2 * math.pi))
                if (d > 0).all() and d.max() < 1.6 * self.max_angle:
                    con.u0 = 0.0
                    con.u1 = 2 * math.pi if closed else d.sum()
                    yield con

    def _fit_chain(self, pts, around, closed):
        """List of curves for one contour, most special description first."""
        tol = self.edge_tol
        n = len(pts) - 1
        curved = any(s.curved for s in around)
        if not closed:
            ln = fit_line(pts, tol)
            if ln is not None and self._on_surfaces(ln, around, n):
                return [ln]
        if curved:
            for con in self._rotational(pts, around, closed):
                if self._on_surfaces(con, around, n):
                    return [con]
            tries = [pts]
            fine = self._refined(pts, around, closed)
            if fine is not None:
                tries.append(fine[0])
            for fit, need in ((fit_circle, 4), (fit_ellipse, 6)):
                for p in tries:
                    if len(p) < need:
                        continue
                    con = fit(p, tol, closed)
                    if (
                        con is not None
                        and con.step < 1.6 * self.max_angle
                        and self._on_surfaces(con, around, n)
                    ):
                        return [con]
            if fine is not None:
                return self._split_spline(*fine, closed)
        return compose(pts, closed, tol, self.max_angle)

    def _split_spline(self, p, t, closed):
        """One spline, or several if the intersection curve has corners."""
        d = np.diff(p, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        cuts = [
            i + 1
            for i in range(len(d) - 1)
            if d[i] @ d[i + 1] < math.cos(1.3 * self.max_angle)
        ]
        if not cuts:
            return [Spline.fitted(p, closed, 0.5 * self.tol) or Spline(p, t)]
        cuts = [0, *cuts, len(p) - 1]
        out = []
        for a, b in zip(cuts, cuts[1:]):
            q = p[a : b + 1]
            if len(q) > 2:
                cur = Spline.fitted(q, False, 0.5 * self.tol)
                out.append(cur or Spline(q, bessel_tangents(q, False)))
            else:
                out.append(Line(q[0], q[1]))
        return out

    def _chains(self):
        """Maximal vertex sequences bordering the same set of regions."""
        t, adj, region = self.mesh.t, self.mesh.adj, self.region
        other = np.where(adj >= 0, region[adj], -1)
        half = np.argwhere(other != region[:, None])
        sig = {}
        for i, k in half:
            a, b = int(t[i, k]), int(t[i, (k + 1) % 3])
            sig.setdefault((min(a, b), max(a, b)), []).append(int(region[i]))
        sig = {e: tuple(sorted(r)) for e, r in sig.items()}
        at = {}
        for e in sig:
            at.setdefault(e[0], []).append(e)
            at.setdefault(e[1], []).append(e)
        self.around = {
            p: {r for e in es for r in sig[e]} for p, es in at.items()
        }
        node = {
            p for p, es in at.items() if len(es) != 2 or sig[es[0]] != sig[es[1]]
        }
        used = set()
        chains = []

        def walk(p, e):
            seq = [p]
            while True:
                used.add(e)
                p = e[0] if e[1] == p else e[1]
                seq.append(p)
                if p in node or p == seq[0]:
                    return seq
                e = at[p][0] if at[p][1] == e else at[p][1]

        for p in sorted(node):
            for e in at[p]:
                if e not in used:
                    chains.append((walk(p, e), sig[e], False))
        for e in sig:
            if e not in used:
                chains.append((walk(e[0], e), sig[e], True))
        return half, chains

    def build(self):
        """Construct all edges and faces."""
        self.fuzzy = self.tol > 4 * self.noise
        half, chains = self._chains()
        v = self.mesh.v
        where = {}  # directed mesh edge -> (chain, forward) at chain starts
        parts = []
        for c, (seq, sig, ring) in enumerate(chains):
            around = [self.surfaces[r] for r in dict.fromkeys(sig)]
            curved = any(s.curved for s in around)
            if len(seq) == 2 and not curved:
                # by far the most frequent case in unrecognised areas
                a, b = self._vertex(seq[0]), self._vertex(seq[1])
                vs = self.brep.vertices
                parts.append([self._add_edge(a, b, Line(vs[a], vs[b]))])
            else:
                pts = v[seq].copy()
                if ring:
                    ends = None
                else:
                    ends = self._vertex(seq[0]), self._vertex(seq[-1])
                    pts[0] = self.brep.vertices[ends[0]]
                    pts[-1] = self.brep.vertices[ends[1]]
                if curved or self.fuzzy:
                    for k in range(0 if ring else 1, len(seq) - 1):
                        q, _ = project(pts[k], around, self.noise)
                        if np.linalg.norm(q - pts[k]) <= 5 * self.tol:
                            pts[k] = q
                    if ring:
                        pts[-1] = pts[0]
                closed = seq[0] == seq[-1]
                curves = self._fit_chain(pts, around, closed)
                parts.append(self._add_chain(curves, ends))
            where[seq[0], seq[1]] = (c, True)
            where[seq[-1], seq[-2]] = (c, False)
        self._faces(half, where, parts)
        return self.brep

    def _add_edge(self, a, b, curve):
        self.brep.edges.append(Edge(a, b, curve))
        self.stats[curve.kind] = self.stats.get(curve.kind, 0) + 1
        return len(self.brep.edges) - 1

    def _add_chain(self, curves, ends):
        first = self._add_vertex(curves[0].at(0.0)) if ends is None else ends[0]
        last = first if ends is None else ends[1]
        out = []
        a = first
        for i, c in enumerate(curves):
            b = last if i == len(curves) - 1 else self._add_vertex(c.at(1.0))
            out.append(self._add_edge(a, b, c))
            a = b
        return out

    def _faces(self, half, where, parts):
        """Walk around every region and collect its loops."""
        t, adj, region = self.mesh.t, self.mesh.adj, self.region
        todo = {(int(i), int(k)) for i, k in half}
        loops = {}
        for i0, k0 in half:
            start = (int(i0), int(k0))
            if start not in todo:
                continue
            loop = []
            i, k = start
            while True:
                todo.discard((i, k))
                a, b = int(t[i, k]), int(t[i, (k + 1) % 3])
                hit = where.get((a, b))
                if hit:
                    c, fwd = hit
                    seq = [(e, fwd) for e in parts[c]]
                    loop.extend(seq if fwd else reversed(seq))
                # rotate around vertex b inside the region
                k = (k + 1) % 3
                while adj[i, k] >= 0 and region[adj[i, k]] == region[i]:
                    j = adj[i, k]
                    k = int(np.nonzero(t[j] == b)[0][0])
                    i = int(j)
                if (i, k) == start or (i, k) not in todo:
                    break
            loops.setdefault(int(region[start[0]]), []).append(loop)
        body = np.zeros(len(self.surfaces), dtype=np.int64)
        body[region] = self.mesh.body
        for r in range(len(self.surfaces)):
            self.brep.faces.append(Face(r, loops.get(r, []), int(body[r])))
