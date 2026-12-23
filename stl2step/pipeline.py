"""Python interface of the Rust converter."""

import datetime
import os
from dataclasses import dataclass, field

import numpy as np

from stl2step import _core, stlio
from stl2step.mesh import Mesh

#: All surface kinds, the most special first.
KINDS = tuple(_core.kinds())


@dataclass
class Options:
    """Conversion settings.

    tolerance:    largest accepted deviation in file units.  ``None`` accepts
                  only the rounding noise of the file, except for smooth areas
                  without any recognisable surface; those get a tolerance
                  derived from the facet size.
    max_angle:    largest angle (degrees) between facets of one smooth surface.
    kinds:        surface kinds to look for, see :data:`KINDS`.
    construction: also write axes, centre points and directions.
    """

    tolerance: float = None
    max_angle: float = 31.0
    kinds: tuple = KINDS
    construction: bool = True

    def __post_init__(self):
        if self.tolerance is not None and not self.tolerance > 0:
            raise ValueError("tolerance must be positive")
        if not 0 < self.max_angle < 90:
            raise ValueError("max_angle must be between 0 and 90 degrees")
        self.kinds = tuple(self.kinds)
        unknown = set(self.kinds) - set(KINDS)
        if unknown:
            raise ValueError(f"unknown surface kind: {', '.join(sorted(unknown))}")


@dataclass
class Report:
    """What was found and how well it fits."""

    triangles: int
    closed: bool
    volume: float
    area: float
    tolerance: float
    surfaces: dict
    curves: dict
    single_triangles: int
    max_deviation: float
    seconds: dict = field(default_factory=dict)

    @property
    def faces(self):
        """Number of STEP faces."""
        return sum(self.surfaces.values())


@dataclass
class Surface:
    """One recognised surface in its local frame.

    ``parameters`` are radii and half angles depending on ``kind``; the
    readable form is ``label``.
    """

    kind: str
    label: str
    origin: list
    axis: list
    x_axis: list
    parameters: list
    outward: bool


@dataclass
class Pattern:
    """Regular arrangement of surfaces.

    ``kind`` is ``thread``, ``cyclic profile``, ``circular`` or ``linear``,
    ``count`` the number of starts, teeth or elements, ``values`` holds named
    measures and ``surfaces`` indices into ``Result.surfaces``.
    """

    kind: str
    label: str
    count: int
    origin: list
    axis: list
    values: dict
    surfaces: list


@dataclass
class Result:
    """STEP text, report and the segmented mesh.

    ``region[i]`` is the index in ``surfaces`` of the i-th mesh triangle.
    """

    step: str
    report: Report
    mesh: Mesh
    region: np.ndarray
    surfaces: list
    patterns: list = field(default_factory=list)


def time_stamp():
    """Current time, or ``SOURCE_DATE_EPOCH`` for reproducible files."""
    now = os.environ.get("SOURCE_DATE_EPOCH")
    utc = datetime.timezone.utc
    t = datetime.datetime.fromtimestamp(int(now), utc) if now else datetime.datetime.now(utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def convert(triangles, options=None, name="part"):
    """Convert triangles (n, 3, 3) and return a :class:`Result`."""
    tri = np.ascontiguousarray(triangles, dtype=np.float64)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri):
        raise ValueError("triangles must have the shape (n, 3, 3) with n > 0")
    if not np.isfinite(tri).all():
        raise ValueError("triangles contain non-finite coordinates")
    o = options or Options()
    r = _core.convert(
        tri.tobytes(), o.tolerance, o.max_angle, list(o.kinds), o.construction, name, time_stamp()
    )

    def ints(key, *shape):
        return np.frombuffer(r[key], np.int64).reshape(-1, *shape)

    mesh = Mesh(
        np.frombuffer(r["vertices"]).reshape(-1, 3),
        ints("triangles", 3),
        ints("adjacency", 3),
        ints("body"),
    )
    surfaces = [Surface(**s) for s in r["surfaces"]]
    patterns = [Pattern(**p) for p in r["patterns"]]
    return Result(r["step"], Report(**r["report"]), mesh, ints("region"), surfaces, patterns)


def convert_file(src, dst=None, options=None):
    """Convert an STL file; returns the path of the STEP file and the result."""
    src = os.fspath(src)
    stem = os.path.splitext(src)[0]
    dst = os.fspath(dst) if dst is not None else stem + ".step"
    result = convert(stlio.read_stl(src), options, os.path.basename(stem))
    with open(dst, "w", encoding="ascii", newline="\n") as f:
        f.write(result.step)
    return dst, result
