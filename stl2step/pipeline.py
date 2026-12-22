"""The complete conversion: triangles in, STEP text and report out."""

import math
import os
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from stl2step import geometry as geo
from stl2step import mesh as meshlib
from stl2step import segmentation, stepwriter, stlio, surfaces
from stl2step.brep import Builder


@dataclass
class Options:
    """Conversion settings.

    ``tolerance`` is the largest accepted deviation in file units.  None means
    "exact": only the rounding noise of the STL file is tolerated.  Larger
    values merge small details into fewer and more meaningful surfaces.
    ``max_angle`` (degrees) is the largest step between neighbouring facets
    that still counts as the tessellation of a smooth surface.
    """

    tolerance: float = None
    max_angle: float = 31.0
    kinds: tuple = geo.KIND_NAMES
    construction: bool = True

    def __post_init__(self):
        if self.tolerance is not None and not self.tolerance > 0:
            raise ValueError("tolerance must be positive")
        if not 0 < self.max_angle < 90:
            raise ValueError("max_angle must be between 0 and 90 degrees")
        unknown = set(self.kinds) - set(geo.KIND_NAMES)
        if unknown:
            raise ValueError(f"unknown surface kinds: {', '.join(sorted(unknown))}")


@dataclass
class Report:
    """What was found and how well it fits the mesh."""

    triangles: int = 0
    closed: bool = False
    volume: float = 0.0
    area: float = 0.0
    tolerance: float = 0.0
    surfaces: dict = field(default_factory=dict)
    single_triangles: int = 0
    curves: dict = field(default_factory=dict)
    max_deviation: float = 0.0
    seconds: dict = field(default_factory=dict)


@dataclass
class Result:
    """STEP text, report and the intermediate models."""

    step: str
    report: Report
    mesh: object
    region: np.ndarray
    surfaces: list
    brep: object


def construction_geometry(surfs, points, tol):
    """Axes of rotational surfaces and centres of spheres and ellipsoids.

    Coaxial surfaces share one axis covering all of them with a little
    overhang, as on a technical drawing.
    """
    axes, centres = [], []
    for s, p in zip(surfs, points):
        c, z = s.m[:3], s.m[9:12]
        if s.kind in (geo.SPHERE, geo.ELLIPSOID):
            if not any(np.linalg.norm(c - q) <= 2 * tol for _, q in centres):
                centres.append((f"centre of {stepwriter.describe(s)}", c))
            if s.kind == geo.SPHERE:
                continue
        if s.kind in (geo.PLANE, geo.EXTRUSION):
            continue
        h = (p - c) @ z
        lo, hi = c + h.min() * z, c + h.max() * z
        for a in axes:
            o, d = a[1], a[2]
            if all(np.linalg.norm(q - o - ((q - o) @ d) * d) <= 2 * tol for q in (lo, hi)):
                a[0].append(stepwriter.describe(s))
                hs = [a[3], a[4], (lo - o) @ d, (hi - o) @ d]
                a[3], a[4] = min(hs), max(hs)
                break
        else:
            axes.append([[stepwriter.describe(s)], c, z, h.min(), h.max()])
    out = []
    for names, o, d, lo, hi in axes:
        over = 0.1 * (hi - lo) + 10 * tol
        label = "axis of " + ", ".join(list(dict.fromkeys(names))[:4])
        out.append(("axis", label, o + (lo - over) * d, o + (hi + over) * d))
    return out + [("point", label, c) for label, c in centres]


def convert(triangles, options=None, name="part"):
    """Convert triangles (n, 3, 3) into a :class:`Result`."""
    opt = options or Options()
    times = {}
    clock = time.perf_counter()

    def lap(key):
        nonlocal clock
        now = time.perf_counter()
        times[key] = now - clock
        clock = now

    triangles = np.asarray(triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
        raise ValueError("expected a non-empty array of shape (n, 3, 3)")
    flat = triangles.reshape(-1, 3)
    diag = float(np.linalg.norm(np.ptp(flat, axis=0)))
    # float32 coordinates and 6 digit ASCII files carry this rounding error
    noise = 3e-7 * max(diag, 0.5 * float(np.abs(flat).max()))
    tol = 10 * noise if opt.tolerance is None else max(opt.tolerance, noise)
    angle = math.radians(opt.max_angle)
    enabled = np.array([k in opt.kinds for k in geo.KIND_NAMES])

    m = meshlib.build(triangles, noise)
    nrm, area, height, cen = segmentation.triangle_data(m.v, m.t)
    lap("mesh")

    # in exact mode "loose" merging has to stay off: tol <= 4 noise inside
    seg_noise = noise if opt.tolerance is not None else tol / 4
    region, kinds, models, signs, facet = segmentation.segment(
        m.v, m.t, m.adj, nrm, area, height, cen, seg_noise, tol, m.size, angle,
        enabled[: geo.ELLIPSOID + 1],
    )
    surfs = [surfaces.Surface(*a) for a in zip(kinds, models, signs)]
    free = region < 0
    if enabled[geo.EXTRUSION] or enabled[geo.REVOLUTION]:
        for s, tris in surfaces.find_swept(
            m, nrm, area, height, cen, free, facet, seg_noise, tol, angle, enabled
        ):
            region[tris] = len(surfs)
            surfs.append(s)
    kinds, models, signs = segmentation.flatten(
        m.v, m.t, m.adj, nrm, area, height, cen, free, facet, seg_noise, tol, m.size,
        angle, region, len(surfs),
    )
    surfs += [surfaces.Surface(*a) for a in zip(kinds, models, signs)]
    order = np.argsort(region, kind="stable")
    cuts = np.searchsorted(region[order], np.arange(1, len(surfs)))
    groups = np.split(order, cuts)
    points = [m.v[np.unique(m.t[g])] for g in groups]
    lap("segmentation")

    few = [i for i, g in enumerate(groups) if len(g) > 1]
    nice = [surfs[i] for i in few]
    for k, i in enumerate(few):
        nice[k] = surfaces.beautify(nice[k], points[i], tol, noise)
    surfaces.unify(nice, [points[i] for i in few], tol)
    for k, i in enumerate(few):
        surfs[i] = nice[k]
    for s, p in zip(surfs, points):
        if s.kind == geo.CONE:
            # reference radius at the narrow end, always positive
            h = ((p - s.m[:3]) @ s.m[9:12]).min()
            r = s.m[12] + h * math.tan(s.m[13])
            if r < 0:
                h, r = -s.m[12] / math.tan(s.m[13]), 0.0
            s.m[:3] += h * s.m[9:12]
            s.m[12] = r
    builder = Builder(m, region, surfs, tol, noise, angle)
    brep = builder.build()
    lap("contours")

    extra = construction_geometry(surfs, points, tol) if opt.construction else []
    step = stepwriter.write_step(brep, m, extra, tol, name)
    lap("step")

    rep = Report(
        triangles=len(m.t),
        closed=m.closed,
        volume=m.volume(),
        area=m.area(),
        tolerance=tol,
        surfaces=dict(Counter(s.name for s in surfs)),
        single_triangles=sum(
            len(g) == 1 and surfs[i].kind == geo.PLANE for i, g in enumerate(groups)
        ),
        curves=dict(builder.stats),
        max_deviation=max(float(s.distances(p).max()) for s, p in zip(surfs, points)),
        seconds=times,
    )
    return Result(step, rep, m, region, surfs, brep)


def convert_file(src, dst=None, options=None):
    """Convert an STL file; returns the output path and the :class:`Result`."""
    src = os.fspath(src)
    stem = os.path.splitext(src)[0]
    dst = os.fspath(dst) if dst else stem + ".step"
    result = convert(stlio.read_stl(src), options, os.path.basename(stem))
    with open(dst, "w", encoding="ascii") as f:
        f.write(result.step)
    return dst, result
