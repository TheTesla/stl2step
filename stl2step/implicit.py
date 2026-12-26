"""Search for user defined parametric implicit geometries in a mesh.

A geometry is a function of one argument ``p = (x, y, z, par)``, the convention
of xyzcad.  Two styles are understood and told apart by the returned type:

* **signed**, as in fuzzyometry: a number that is negative inside, zero on the
  surface and positive outside.  It need not be an exact distance.
* **boolean**, as in xyzcad models: true inside.

Example::

    from stl2step import convert_file
    from stl2step.implicit import Shape, search

    def rod(p):
        x, y, z, (r,) = p
        return (x**2 + y**2) ** 0.5 - r

    _, result = convert_file("part.stl")
    for m in search(result, [Shape(rod, r=(1, 20))], tolerance=0.01):
        print(m.shape.name, m.params, m.origin, m.axis, len(m.triangles))

:func:`search` fits parameters and pose and trims the geometry to the matching
triangles.  :func:`compose` combines matches and the surfaces of the converter
to a solid, :meth:`Solid.source` writes it as an xyzcad style module.
"""

import inspect
import itertools
import textwrap
from dataclasses import dataclass, field

import numpy as np

from stl2step import _core

__all__ = ["Choice", "Match", "Shape", "Solid", "Term", "compose", "from_surface", "search"]


class Choice(tuple):
    """Discrete parameter, for example a number of teeth: ``Choice(range(5, 9))``."""

    def __new__(cls, values):
        return super().__new__(cls, tuple(values))


class Shape:
    """Parametric implicit geometry.

    Every keyword describes one entry of ``par`` in the given order:

    * ``r=5``               fixed,
    * ``r=(1, 20)``         fitted within these bounds,
    * ``r=(1, 5, 20)``      fitted, lower bound, start, upper bound,
    * ``z=Choice([7, 9])``  every value is tried.

    ``pose`` lists the free movements out of ``"xyz"`` (translations) and
    ``"abc"`` (rotations about the own x, y and z axis).  Use ``pose=""`` if the
    geometry is already defined in the coordinates of the mesh.
    """

    def __init__(self, function, name=None, pose="xyzabc", **params):
        if set(pose) - set("xyzabc"):
            raise ValueError("pose may only contain the letters xyzabc")
        self.function = function
        self.name = name or getattr(function, "__name__", "shape")
        self.pose = pose
        self.names = tuple(params)
        self.choices, self.lower, self.start, self.upper = [], [], [], []
        for key, v in params.items():
            if isinstance(v, Choice):
                if not v:
                    raise ValueError(f"{key}: no values to choose from")
                self.choices.append(v)
                v = (v[0],) * 3
            elif isinstance(v, (tuple, list)):
                if len(v) not in (2, 3) or sorted(v) != list(v) or v[0] == v[-1]:
                    raise ValueError(f"{key}: expected (low, high) or (low, start, high)")
                self.choices.append(None)
                v = (v[0], 0.5 * (v[0] + v[1]), v[1]) if len(v) == 2 else v
            else:
                self.choices.append((v,))
                v = (v,) * 3
            for store, value in zip((self.lower, self.start, self.upper), v):
                store.append(value)
        self._many = None

    def __repr__(self):
        return f"Shape({self.name}, {', '.join(self.names)})"

    @property
    def free(self):
        """Indices of the continuously fitted parameters."""
        return [i for i, c in enumerate(self.choices) if c is None]

    @property
    def combinations(self):
        """Number of combinations of the discrete parameters."""
        return int(np.prod([len(c) for c in self.choices if c is not None], initial=1))

    def evaluate(self, points, par):
        """Values at the points (n, 3) of the local frame."""
        points = np.asarray(points, dtype=float)
        par = tuple(par)
        if self._many is None:
            self._many = _vectorise(self.function, points[:4], par)
        return self._many(points, par)

    def starts(self, count):
        """Parameter vectors to begin with: all choices times spread values."""
        fixed = [c if c is not None else (None,) for c in self.choices]
        free = self.free
        for combo in itertools.product(*fixed):
            for k in range(count if free else 1):
                v = list(combo)
                for j, i in enumerate(free):
                    # the given start first, then a Halton sequence
                    f = _halton(k, _PRIMES[j % len(_PRIMES)])
                    lo, hi = self.lower[i], self.upper[i]
                    v[i] = self.start[i] if k == 0 else lo + f * (hi - lo)
                yield v


_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)


def _halton(i, base):
    f, r = 1.0, 0.0
    while i:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def _vectorise(function, probe, par):
    """Function of many points; prefers array code, then numba, then a loop."""

    def loop(pts, par):
        return np.array([function((x, y, z, par)) for x, y, z in pts.tolist()])

    want = loop(probe, par)

    def arrays(pts, par):
        with np.errstate(all="ignore"):
            r = np.asarray(function((pts[:, 0], pts[:, 1], pts[:, 2], par)))
        return np.broadcast_to(r, len(pts)) if r.ndim == 0 else r

    if not hasattr(function, "py_func"):
        try:
            got = arrays(probe, par)
            if got.shape == want.shape and np.allclose(got, want, equal_nan=True):
                return arrays
        except (TypeError, ValueError, IndexError):
            pass
        return loop
    # compiled by numba already, so the loop can be compiled as well
    from numba import njit

    @njit
    def many(pts, par):
        first = function((pts[0, 0], pts[0, 1], pts[0, 2], par))
        out = np.empty(len(pts), dtype=type(first))
        for i in range(len(pts)):
            out[i] = function((pts[i, 0], pts[i, 1], pts[i, 2], par))
        return out

    try:
        many(probe, par)
    except Exception:  # numba raises many different types
        return loop
    return many


def _rotation(w):
    """Rotation matrix of a rotation vector."""
    a = np.linalg.norm(w)
    if a < 1e-14:
        return np.eye(3)
    x, y, z = np.asarray(w) / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def _frame(axis):
    """Rotation whose third column is ``axis``."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.eye(3)[np.argmin(np.abs(z))]
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def _distances(shape, par, rot, org, pts, nrm, reach):
    """Signed distances of the points to the surface, limited to ``reach``.

    Also returns the surface normals (signed style) or None.
    """
    q = (pts - org) @ rot
    f = shape.evaluate(q, par)
    if f.dtype == bool:
        return _along_normals(shape, par, q, nrm @ rot, f, reach), None
    h = 1e-5 * max(reach, 1e-6) + 1e-7 * np.abs(q).max(initial=1.0)
    g = np.empty_like(q)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        g[:, k] = (shape.evaluate(q + e, par) - shape.evaluate(q - e, par)) / (2 * h)
    n = np.linalg.norm(g, axis=1)
    good = np.isfinite(f) & np.isfinite(n) & (n > 1e-9)
    d = np.where(good, np.where(good, f, 0) / np.where(good, n, 1), reach)
    g = np.where(good[:, None], g, 0) / np.where(good, n, 1)[:, None]
    return np.clip(d, -reach, reach), g @ rot.T


def _along_normals(shape, par, q, n, inside, reach):
    """Distance of a boolean geometry: where does the normal leave it?

    Positive if the point is outside.  Only the nearest change of the state
    within ``reach`` counts.
    """
    out = np.where(inside, -reach, reach)
    todo = np.ones(len(q), bool)
    lo = np.zeros(len(q))
    hi = np.full(len(q), np.nan)
    for s in np.linspace(0, 1, 9)[1:] ** 1.5 * reach:
        for sign in (1, -1):
            i = np.flatnonzero(todo)
            if not len(i):
                break
            change = shape.evaluate(q[i] + sign * s * n[i], par) != inside[i]
            hi[i[change]] = sign * s
            todo[i[change]] = False
        lo[todo] = s
    i = np.flatnonzero(~todo)
    a, b = lo[i] * np.sign(hi[i]), hi[i]
    for _ in range(20):
        mid = 0.5 * (a + b)
        if not len(i):
            break
        same = shape.evaluate(q[i] + mid[:, None] * n[i], par) == inside[i]
        a, b = np.where(same, mid, a), np.where(same, b, mid)
    size = np.abs(0.5 * (a + b))
    out[i] = np.where(inside[i], -size, size)
    return out


@dataclass
class Match:
    """A geometry found in the mesh.

    ``x = rotation @ q + origin`` maps the local coordinates ``q`` of the
    geometry to the mesh.  ``triangles`` are the indices of the mesh triangles
    it was trimmed to.  ``outward`` is false if the material is outside, as for
    a tapped hole.
    """

    shape: Shape
    values: list
    rotation: np.ndarray
    origin: np.ndarray
    triangles: np.ndarray = field(default=None, repr=False)
    area: float = 0.0
    rms: float = np.inf
    deviation: float = np.inf
    outward: bool = True

    @property
    def params(self):
        """Fitted parameters by name."""
        return dict(zip(self.shape.names, self.values))

    @property
    def axis(self):
        """Direction of the own z axis."""
        return self.rotation[:, 2]

    def evaluate(self, points):
        """Values of the geometry at points of the mesh coordinates."""
        return self.shape.evaluate((np.asarray(points) - self.origin) @ self.rotation, self.values)

    def contains(self, points):
        """True inside the geometry."""
        f = self.evaluate(points)
        return f if f.dtype == bool else f < 0

    def trimmed(self, mesh):
        """Triangles (n, 3, 3) of the mesh that belong to the geometry."""
        return mesh.triangles[self.triangles]


@dataclass
class _Samples:
    pts: np.ndarray
    nrm: np.ndarray


def _fit(m, s, tolerance, reach, iterations=40):
    """Robust Levenberg-Marquardt fit with shrinking influence radius."""
    shape = m.shape
    free = shape.free
    low, high = np.array(shape.lower, float), np.array(shape.upper, float)
    span = (high - low)[free]
    size = np.linalg.norm(np.ptp(s.pts, axis=0))
    moves = ["xyzabc".index(c) for c in shape.pose]
    unit = np.r_[span, [size if k < 3 else 1.0 for k in moves]]
    par, rot, org = list(m.values), m.rotation, np.asarray(m.origin, float)
    if not len(unit):
        return m

    def moved(step):
        v = list(par)
        for i, d in zip(free, step):
            v[i] = float(np.clip(v[i] + d, low[i], high[i]))
        w = np.zeros(6)
        w[moves] = step[len(free) :]
        return v, rot @ _rotation(w[3:]), org + rot @ w[:3]

    def residual(state):
        d, g = _distances(shape, *state, s.pts, s.nrm, reach)
        if g is not None:
            # a surface with another direction is no match even if it is near
            d = np.where(np.abs((g * s.nrm).sum(axis=1)) > 0.5, d, np.copysign(reach, d))
        return d

    scale = 0.4 * reach
    lam = 1e-3
    r = residual((par, rot, org))
    for _ in range(iterations):
        w = 1 / (1 + (r / scale) ** 2)
        cost = np.minimum(r**2, 9 * scale**2).sum()
        jac = np.empty((len(r), len(unit)))
        for k, u in enumerate(unit):
            e = np.zeros(len(unit))
            e[k] = 1e-5 * u
            jac[:, k] = (residual(moved(e)) - residual(moved(-e))) / 2e-5
        # jumps between branches say nothing about the slope
        jac[np.abs(jac).max(axis=1) > 1e3 * max(size, 1)] = 0
        a = (jac * w[:, None] ** 2).T @ jac
        b = -(jac * w[:, None] ** 2).T @ r
        better = False
        for _ in range(6):
            damp = np.diag(lam * np.diag(a) + 1e-9 * np.trace(a) + 1e-300)
            step = np.linalg.solve(a + damp, b) * unit
            state = moved(step)
            new = residual(state)
            if np.minimum(new**2, 9 * scale**2).sum() < cost:
                better = True
                break
            lam = min(lam * 8, 1e6)
        if better:
            small = np.abs(step / unit).max() < 1e-9
            (par, rot, org), r = state, new
            lam = max(lam / 5, 1e-9)
        else:
            small = True
        if small and scale <= tolerance:
            break
        scale = max(0.6 * min(scale, 3 * np.median(np.abs(r)) + tolerance), 0.7 * tolerance)
    return Match(shape, par, rot, org, rms=float(np.sqrt(np.mean(np.minimum(r**2, reach**2)))))


def _score(m, s, tolerance, reach):
    """Share of the samples on the geometry."""
    d, g = _distances(m.shape, m.values, m.rotation, m.origin, s.pts, s.nrm, reach)
    ok = np.abs(d) <= tolerance
    if g is not None:
        ok &= np.abs((g * s.nrm).sum(axis=1)) > 0.8
    return float(ok.mean())


def _trim(m, mesh, geo, free, tolerance):
    """Assign the triangles on the geometry; returns False if there are none."""
    nrm, area, cen, width = geo
    # Chords of curved surfaces deviate in the middle of large triangles, their
    # corners do not.
    used, back = np.unique(mesh.t, return_inverse=True)
    vn = np.zeros((len(used), 3))
    for k in range(3):
        np.add.at(vn, back.reshape(-1, 3)[:, k], nrm * area[:, None])
    vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-300
    d, _ = _distances(m.shape, m.values, m.rotation, m.origin, mesh.v[used], vn, 10 * tolerance)
    near = (np.abs(d) <= tolerance)[back.reshape(-1, 3)].all(axis=1) & free
    dc, g = _distances(
        m.shape, m.values, m.rotation, m.origin, cen, nrm, 10 * tolerance + 0.3 * width.max()
    )
    near &= np.abs(dc) <= tolerance + 0.3 * width
    if g is None:
        # which side is the material on?
        eps = 0.5 * tolerance + 1e-9 * mesh.size
        inside = m.contains(cen - (np.abs(dc) + eps)[:, None] * nrm)
        side = np.where(inside, 1.0, -1.0)
    else:
        side = (g * nrm).sum(axis=1)
        near &= np.abs(side) > 0.7
    if not near.any():
        return False
    m.outward = bool((side[near] * area[near]).sum() > 0)
    near &= (side > 0) == m.outward
    m.triangles = np.flatnonzero(near)
    m.area = float(area[near].sum())
    v = np.isin(used, mesh.t[near])
    m.deviation = float(np.abs(d[v]).max(initial=0.0))
    m.rms = float(np.sqrt(np.mean(d[v] ** 2))) if v.any() else 0.0
    return True


def _seeds(result, free, area):
    """Poses worth trying and the triangles to begin the fit with."""
    mesh, region = result.mesh, result.region
    weight = np.bincount(region[free], area[free], len(result.surfaces))
    everything = np.flatnonzero(free)
    pose = [(np.eye(3), np.zeros(3))]
    centre = 0.5 * (mesh.v.max(axis=0) + mesh.v.min(axis=0))
    pose.append((np.eye(3), centre))
    axes = []
    for i in np.argsort(-weight)[:40]:
        s = result.surfaces[i]
        if weight[i] <= 0 or s.kind in ("freeform", "blend"):
            continue
        own = np.flatnonzero(free & (region == i))
        z, c = np.array(s.axis), np.array(s.origin)
        if s.kind == "plane":
            continue
        known = any(
            np.linalg.norm(np.cross(z, a)) < 1e-3 and np.linalg.norm(np.cross(c - b, a)) < 1e-3
            for a, b in axes
        )
        if not known and len(axes) < 6:
            axes.append((z, c))
            pose += [(_frame(z), c), (_frame(-z), c)]
        if len(own) >= 12:
            yield own, [(_frame(z), c), (_frame(-z), c)]
    yield everything, pose


def search(
    result, shapes, tolerance=None, min_share=0.02, starts=12, samples=400, limit=50, seed=0
):
    """Find geometries in the mesh of a :class:`stl2step.Result`.

    Returns a list of :class:`Match`, the largest first.  No triangle is
    assigned twice.

    tolerance: largest distance of a vertex, default: three times the
               tolerance of the conversion
    min_share: matches with a smaller share of the surface area are dropped
    starts:    number of parameter vectors to try per pose and choice
    samples:   points per trial fit; the final fits use eight times as many
    """
    mesh = result.mesh
    tol = tolerance or 3 * result.report.tolerance
    tri = mesh.triangles
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice = np.linalg.norm(cross, axis=1)
    nrm, area = cross / (twice[:, None] + 1e-300), 0.5 * twice
    width = np.sqrt(twice)
    cen = tri.mean(axis=1)
    rng = np.random.default_rng(seed)
    free = area > 0
    out = []

    def draw(ids, n):
        ids = rng.choice(ids, n, p=area[ids] / area[ids].sum())
        # corners lie on the surface, points within the triangle only nearly
        pts = mesh.v[mesh.t[ids, rng.integers(0, 3, n)]]
        return _Samples(pts, nrm[ids])

    while len(out) < limit:
        best = None
        for ids, poses in _seeds(result, free, area):
            if area[ids].sum() < min_share * area.sum():
                continue
            s = draw(ids, samples)
            reach = 0.08 * np.linalg.norm(np.ptp(s.pts, axis=0)) + 10 * tol
            for shape in shapes:
                trial = []
                for rot, org in poses if shape.pose else [(np.eye(3), np.zeros(3))]:
                    for par in shape.starts(starts):
                        m = Match(shape, par, rot, org)
                        d, _ = _distances(shape, par, rot, org, s.pts, s.nrm, reach)
                        trial.append((float(np.minimum(np.abs(d), reach).mean()), len(trial), m))
                trial.sort()
                for _, _, m in trial[: max(6, 2 * shape.combinations)]:
                    m = _fit(m, s, tol, reach, 25)
                    good = _score(m, s, 2 * tol, reach) * area[ids].sum()
                    if best is None or good > 1.02 * best[0]:
                        best = (good, m, ids)
            # a whole region explained: no need to try all the others
            if best and best[0] > 0.8 * area[ids].sum() and len(ids) < free.sum():
                break
        if best is None or best[0] < 0.5 * min_share * area.sum():
            break
        m, ids = best[1], best[2]
        found = False
        for wide in (4.0, 2.0, 1.0):
            m = _fit(m, draw(ids, 8 * samples), tol, 20 * tol, 20)
            if not _trim(m, mesh, (nrm, area, cen, width), free, wide * tol):
                found = False
                break
            found = True
            ids = m.triangles
        if not found or m.area < min_share * area.sum():
            # do not run into the same dead end again
            free[best[2]] = False
            if not free.any():
                break
            continue
        free[m.triangles] = False
        out.append(m)
    return sorted(out, key=lambda m: -m.area)


# --- recognised surfaces as implicit functions -----------------------------


def plane(p):
    """Half space below the own xy plane."""
    x, y, z, par = p
    return z


def cylinder(p):
    """Endless cylinder about the own z axis."""
    x, y, z, (r,) = p
    return (x**2 + y**2) ** 0.5 - r


def cone(p):
    """Cone about z with the radius ``r`` at z = 0 and the slope ``k``."""
    x, y, z, (r, k) = p
    return ((x**2 + y**2) ** 0.5 - r - k * z) / (1 + k**2) ** 0.5


def sphere(p):
    """Sphere about the own origin."""
    x, y, z, (r,) = p
    return (x**2 + y**2 + z**2) ** 0.5 - r


def torus(p):
    """Torus about the own z axis."""
    x, y, z, (r, t) = p
    return (((x**2 + y**2) ** 0.5 - r) ** 2 + z**2) ** 0.5 - t


def elliptic_cylinder(p):
    """Endless cylinder with the half axes a and b."""
    x, y, z, (a, b) = p
    return ((x / a) ** 2 + (y / b) ** 2) ** 0.5 - 1


def ellipsoid(p):
    """Ellipsoid with the half axes a, b and c."""
    x, y, z, (a, b, c) = p
    return ((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2) ** 0.5 - 1


def from_surface(surface, triangles=None):
    """Match of a surface recognised by the converter, None if not possible."""
    a, b, c = surface.parameters
    kinds = {
        "plane": (plane, {}),
        "cylinder": (cylinder, {"r": a}),
        "cone": (cone, {"r": a, "k": float(np.tan(b))}),
        "sphere": (sphere, {"r": a}),
        "torus": (torus, {"r": a, "t": b}),
        "elliptic cylinder": (elliptic_cylinder, {"a": a, "b": b}),
        "ellipsoid": (ellipsoid, {"a": a, "b": b, "c": c}),
    }
    if surface.kind not in kinds:
        return None
    f, par = kinds[surface.kind]
    z, x = np.array(surface.axis), np.array(surface.x_axis)
    rot = np.column_stack([x, np.cross(z, x), z])
    m = Match(Shape(f, **par), list(par.values()), rot, np.array(surface.origin))
    m.triangles = triangles
    m.outward = surface.outward
    return m


# --- solids ----------------------------------------------------------------


@dataclass
class Term:
    """Intersection of geometries that is added to or removed from a solid.

    ``factors`` holds ``(inside, match)``; the outside is meant if ``inside``
    is false.
    """

    add: bool
    factors: list


@dataclass
class Solid:
    """Boolean combination of geometries, evaluated from the first to the last.

    ``agreement`` is the share of random points in the bounding box for which
    the solid and the mesh agree.
    """

    terms: list
    agreement: float

    def contains(self, points):
        """True inside the solid."""
        points = np.asarray(points, float)
        state = np.zeros(len(points), bool)
        for t in self.terms:
            hit = np.ones(len(points), bool)
            for inside, m in t.factors:
                hit &= m.contains(points) == inside
            state = state | hit if t.add else state & ~hit
        return state

    def source(self, name="model_function"):
        """Python module with an xyzcad style function ``f(p) -> bool``."""
        text = [
            '"""Implicit model written by stl2step.implicit."""',
            "",
            "import numpy as np",
            "from numba import njit",
        ]
        matches, names = [], {}
        for t in self.terms:
            for _, m in t.factors:
                if not any(m is o for o in matches):
                    matches.append(m)
        imports, code = {}, {}
        for m in matches:
            _collect(m.shape.function, imports, code)
        for m in matches:
            f = _plain_function(m.shape.function)
            names[f] = f.__name__
        text += sorted(imports.values())
        for body in code.values():
            text += ["", "", "@njit", body]
        text += ["", "", "@njit", f"def {name}(p):", "    x, y, z, par = p"]
        for i, m in enumerate(matches):
            local = [f"({v} - ({float(o)!r}))" for v, o in zip("xyz", m.origin)]
            q = [
                " + ".join(f"({float(m.rotation[j, k])!r}) * {local[j]}" for j in range(3))
                for k in range(3)
            ]
            par = "".join(f"{v.item() if hasattr(v, 'item') else v!r}, " for v in m.values)
            label = ", ".join(f"{k}={v:.6g}" for k, v in m.params.items())
            text.append(f"    # {m.shape.name} {label}".rstrip())
            text += [f"    q{'xyz'[k]} = {q[k]}" for k in range(3)]
            function = names[_plain_function(m.shape.function)]
            text.append(f"    f = {function}((qx, qy, qz, ({par or '0.0, '})))")
            boolean = m.evaluate(np.zeros((1, 3))).dtype == bool
            text.append(f"    s{i} = f" if boolean else f"    s{i} = f < 0")
        text.append("    s = False")
        for t in self.terms:
            number = [next(i for i, o in enumerate(matches) if o is m) for _, m in t.factors]
            hit = " and ".join(
                f"s{i}" if inside else f"not s{i}" for i, (inside, _) in zip(number, t.factors)
            )
            text.append(f"    s = s or ({hit})" if t.add else f"    s = s and not ({hit})")
        return "\n".join([*text, "    return s", ""])


def _collect(function, imports, code):
    """Source of a function and of everything it uses, helpers first."""
    f = _plain_function(function)
    if f.__name__ in code:
        if code[f.__name__] != _source(f):
            raise ValueError(f"two different functions are called {f.__name__}")
        return
    if f.__name__ == "<lambda>":
        raise ValueError("the source of a lambda function can not be written")
    if f.__closure__:
        raise ValueError(f"{f.__name__} uses variables of an enclosing function")
    for name in _names(f.__code__):
        if name not in f.__globals__:
            continue
        value = f.__globals__[name]
        inner = _plain_function(value)
        if inspect.ismodule(value):
            if value.__name__ != "numpy" or name != "np":
                imports[name] = f"import {value.__name__} as {name}"
        elif inspect.isfunction(inner):
            if inner.__module__ == f.__module__:
                if inner is not f:
                    _collect(inner, imports, code)
            else:
                imports[name] = f"from {inner.__module__} import {inner.__name__} as {name}"
        elif isinstance(value, (int, float, str, tuple)):
            imports[name] = f"{name} = {value!r}"
    code[f.__name__] = _source(f)


def _names(c):
    """Global names used by a code object and the ones nested in it."""
    out = list(c.co_names)
    for k in c.co_consts:
        if inspect.iscode(k):
            out += _names(k)
    return out


def _source(f):
    """Source text without decorators."""
    text = textwrap.dedent(inspect.getsource(f))
    return text[text.index(f"def {f.__name__}(") :].rstrip()


def _plain_function(f):
    """The Python function behind a numba function."""
    return getattr(f, "py_func", f)


def compose(result, matches=(), samples=40000, max_terms=60, seed=0):
    """Combine geometries to a solid that agrees with the mesh.

    Uses the matches and all analytic surfaces of the converter that cover the
    remaining triangles.  Intersections are added and removed, each time the
    one that repairs most of the wrong points.  The result is a proposal: check
    :attr:`Solid.agreement`.
    """
    mesh = result.mesh
    if not mesh.closed:
        raise ValueError("only closed meshes have an inside")
    covered = np.zeros(len(mesh.t), bool)
    for m in matches:
        covered[m.triangles] = True
    parts = list(matches)
    for i, s in enumerate(result.surfaces):
        own = np.flatnonzero((result.region == i) & ~covered)
        m = from_surface(s, own) if len(own) else None
        if m:
            parts.append(m)
    if not parts:
        return Solid([], 0.0)
    rng = np.random.default_rng(seed)
    lo, hi = mesh.v.min(axis=0), mesh.v.max(axis=0)
    pad = 0.05 * (hi - lo)
    box = rng.uniform(lo - pad, hi + pad, (samples, 3))
    # small features need points as well: some on both sides of every triangle
    tri = mesh.triangles
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-300
    ids = np.concatenate(
        [rng.choice(np.flatnonzero(result.region == i), 100) for i in np.unique(result.region)]
    )
    w = rng.dirichlet((1, 1, 1), len(ids))
    off = rng.uniform(-0.02, 0.02, len(ids)) * mesh.size
    near = (tri[ids] * w[:, :, None]).sum(axis=1) + off[:, None] * nrm[ids]
    pts = np.concatenate([box, near])
    soup = np.ascontiguousarray(tri).tobytes()
    want = np.frombuffer(_core.inside(pts.tobytes(), soup), np.uint8).astype(bool)
    has = np.array([m.contains(pts) for m in parts])
    literals = np.concatenate([has, ~has])
    # the search works on a part of the points, the matrix products dominate
    some = rng.permutation(len(pts))[:12000]
    lit = literals[:, some].astype(np.float32)
    want_some = want[some]
    state = np.zeros(len(pts), bool)
    terms = []
    while len(terms) < max_terms:
        best = (0.0, None, None)
        now = state[some]
        for add in (True, False):
            # value of including a point in the term
            value = np.where(want_some == add, 1, -1) * (now != add)
            for k in range(len(lit)):
                used, rest = [k], (value * lit[k]).astype(np.float32)
                gain = rest.sum()
                while len(used) < 12:
                    each = lit @ rest
                    n = int(np.argmax(each))
                    if each[n] <= gain:
                        break
                    used.append(n)
                    gain, rest = each[n], rest * lit[n]
                if gain > best[0] + 0.5:
                    best = (float(gain), add, used)
        _, add, used = best
        if used is None or best[0] < 5e-4 * len(some):
            break
        # earlier factors may have become superfluous
        for k in list(used):
            others = [n for n in used if n != k]
            value = np.where(want_some == add, 1, -1) * (now != add)
            if others and (value * lit[others].all(axis=0)).sum() >= best[0]:
                used = others
        hit = literals[used].all(axis=0)
        state = state | hit if add else state & ~hit
        terms.append(Term(add, [(k < len(parts), parts[k % len(parts)]) for k in used]))
    return Solid(terms, float((state == want)[:samples].mean()))
