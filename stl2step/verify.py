"""Independent check of a STEP file against the original STL mesh.

The STEP file is read back with OpenCASCADE (``pip install stl2step[verify]``),
so writer errors are found as well.  Compared are volume, surface area and the
distance of points in both directions:

* vertices and triangle centroids of the STL to the STEP faces,
* points of the STEP faces to the STL triangles.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from stl2step._accel import njit


@dataclass
class Limits:
    """Thresholds.  None: derived from the mesh and the tolerance."""

    volume: float = None
    area: float = None
    distance: float = None


@dataclass
class Verification:
    """Measured values, limits and the list of violated checks."""

    valid: bool
    solids: int
    faces: int
    volume: float
    area: float
    mesh_volume: float
    mesh_area: float
    vertex_distance: float
    centroid_distance: float
    back_distance: float
    limits: Limits
    problems: list = field(default_factory=list)

    @property
    def ok(self):
        """True if nothing is wrong."""
        return not self.problems


@njit
def _closest(p, a, b, c):
    """Squared distance of point p to triangle abc."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(), (ac * ap).sum()
    if d1 <= 0 and d2 <= 0:
        return (ap * ap).sum()
    bp = p - b
    d3, d4 = (ab * bp).sum(), (ac * bp).sum()
    if d3 >= 0 and d4 <= d3:
        return (bp * bp).sum()
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        q = ap - ab * (d1 / (d1 - d3))
        return (q * q).sum()
    cp = p - c
    d5, d6 = (ab * cp).sum(), (ac * cp).sum()
    if d6 >= 0 and d5 <= d6:
        return (cp * cp).sum()
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        q = ap - ac * (d2 / (d2 - d6))
        return (q * q).sum()
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        q = bp - (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        return (q * q).sum()
    s = 1.0 / (va + vb + vc)
    q = ap - ab * (vb * s) - ac * (vc * s)
    return (q * q).sum()


@njit
def mesh_distance(points, tri):
    """Distance of every point to the triangles (bounding sphere pruning)."""
    n = len(tri)
    cen = np.empty((n, 3))
    rad = np.empty(n)
    for i in range(n):
        for k in range(3):
            cen[i, k] = (tri[i, 0, k] + tri[i, 1, k] + tri[i, 2, k]) / 3
        rad[i] = 0.0
        for q in range(3):
            d = 0.0
            for k in range(3):
                d += (tri[i, q, k] - cen[i, k]) ** 2
            rad[i] = max(rad[i], math.sqrt(d))
    out = np.empty(len(points))
    dist = np.empty(n)
    for j in range(len(points)):
        p = points[j]
        best = np.inf
        for i in range(n):
            d = 0.0
            for k in range(3):
                d += (p[k] - cen[i, k]) ** 2
            dist[i] = math.sqrt(d)
            best = min(best, dist[i])
        for i in range(n):
            if dist[i] - rad[i] < best:
                best = min(best, math.sqrt(_closest(p, tri[i, 0], tri[i, 1], tri[i, 2])))
        out[j] = best
    return out


def read_step(path):
    """Read a STEP file with OpenCASCADE and return the shape."""
    try:
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader
    except ImportError as e:
        raise RuntimeError(
            "verification needs OpenCASCADE: pip install stl2step[verify]"
        ) from e
    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"{path}: OpenCASCADE cannot read the file")
    r.TransferRoots()
    return r.OneShape()


def _explore(shape, what):
    from OCP.TopExp import TopExp_Explorer

    ex = TopExp_Explorer(shape, what)
    while ex.More():
        yield ex.Current()
        ex.Next()


def _to_face(shape):
    from OCP.TopoDS import TopoDS

    # static methods lost their suffix in newer OCP releases
    return (TopoDS.Face_s if hasattr(TopoDS, "Face_s") else TopoDS.Face)(shape)


def compare(step_path, mesh, tolerance, limits=None, samples=1500, seed=0):
    """Compare a STEP file with the welded :class:`stl2step.mesh.Mesh`.

    Default limits: STL vertices must be within a small multiple of
    ``tolerance`` of the STEP faces.  Between the vertices the mesh is flat
    while the STEP surface is curved; this chord height is estimated from the
    dihedral angles and allowed for in the other limits.
    """
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.gp import gp_Pnt
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound, TopoDS_Face

    shape = read_step(step_path)
    faces = list(_explore(shape, TopAbs_FACE))
    only = TopoDS_Compound()
    bld = BRep_Builder()
    bld.MakeCompound(only)
    for f in faces:
        bld.Add(only, f)
    solids = list(_explore(shape, TopAbs_SOLID))

    # A fine tessellation is the reference.  The analytic integration and the
    # extremum search of OpenCASCADE are more precise, but both fail silently
    # on some spline surfaces, so they only count where the two agree.
    fine = max(3e-5 * mesh.size, 0.2 * tolerance)
    BRepMesh_IncrementalMesh(shape, fine, False, 0.1, True)

    def measure(function, shapes, *flags):
        exact = rough = 0.0
        for x in shapes:
            g = GProp_GProps()
            function(x, g, 1e-6)
            exact += g.Mass()
            g = GProp_GProps()
            function(x, g, *flags)
            rough += g.Mass()
        return exact if abs(exact - rough) <= 5e-4 * abs(rough) else rough

    vol = measure(BRepGProp.VolumeProperties_s, solids, False, False, True)
    area = measure(BRepGProp.SurfaceProperties_s, [only], False, True)

    nodes, elements, count = [], [], 0
    for f in faces:
        loc = TopLoc_Location()
        tr = BRep_Tool.Triangulation_s(f if isinstance(f, TopoDS_Face) else _to_face(f), loc)
        if tr is None:
            continue
        for i in range(1, tr.NbNodes() + 1):
            q = tr.Node(i).Transformed(loc.Transformation())
            nodes.append((q.X(), q.Y(), q.Z()))
        for i in range(1, tr.NbTriangles() + 1):
            elements.append([count + k - 1 for k in tr.Triangle(i).Get()])
        count = len(nodes)
    nodes = np.array(nodes) if nodes else np.zeros((0, 3))
    step_tri = nodes[np.array(elements)] if elements else np.zeros((0, 3, 3))

    rng = np.random.default_rng(seed)

    def sample(pts):
        if len(pts) > samples:
            pts = pts[rng.choice(len(pts), samples, replace=False)]
        return np.ascontiguousarray(pts)

    def dist(pts):
        pts = sample(pts)
        if not len(step_tri):
            return math.inf
        # both values are upper bounds of the true distance
        out = mesh_distance(pts, step_tri)
        for i in np.flatnonzero(out > tolerance):
            d = BRepExtrema_DistShapeShape(
                BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, pts[i]))).Vertex(), only
            )
            if d.IsDone():
                out[i] = min(out[i], d.Value())
        return float(out.max())

    tri = mesh.v[mesh.t]
    d_vert = dist(mesh.v[np.unique(mesh.t)])
    d_cen = dist(tri.mean(axis=1))
    pts = sample(nodes)
    back = float(mesh_distance(pts, tri).max()) if len(pts) else math.inf

    sag = chord_height(mesh)
    lim = limits or Limits()
    mv, ma = abs(mesh.volume()), mesh.area()
    lim = Limits(
        volume=lim.volume if lim.volume is not None else ma * (sag + 2 * tolerance) + 1e-6 * mv,
        area=lim.area if lim.area is not None else ma * (0.02 + 20 * tolerance / mesh.size),
        distance=lim.distance if lim.distance is not None else 3 * tolerance,
    )
    out = Verification(
        BRepCheck_Analyzer(shape).IsValid(), len(solids), len(faces), vol, area,
        mesh.volume(), ma, d_vert, d_cen, back, lim,
    )
    p = out.problems
    if not out.valid:
        p.append("OpenCASCADE reports an invalid shape")
    if mesh.closed and not solids:
        p.append("mesh is closed but the STEP file contains no solid")
    if mesh.closed and abs(vol - mesh.volume()) > lim.volume:
        p.append(f"volume differs by {vol - mesh.volume():.6g} (limit {lim.volume:.3g})")
    if abs(area - ma) > lim.area:
        p.append(f"area differs by {area - ma:.6g} (limit {lim.area:.3g})")
    if d_vert > lim.distance:
        p.append(f"STL vertex {d_vert:.3g} away from STEP (limit {lim.distance:.3g})")
    far = lim.distance + 1.8 * sag
    if d_cen > far:
        p.append(f"STL centroid {d_cen:.3g} away from STEP (limit {far:.3g})")
    if back > far:
        p.append(f"STEP point {back:.3g} away from STL (limit {far:.3g})")
    return out


def chord_height(mesh, max_angle=math.radians(32)):
    """Estimated largest gap between the flat facets and the true surface.

    A chord of length l between tangents turning by a has the height l a / 8.
    """
    tri = mesh.v[mesh.t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    i, k = np.nonzero(mesh.adj >= 0)
    j = mesh.adj[i, k]
    ang = np.arccos(np.clip((n[i] * n[j]).sum(axis=1), -1, 1))
    smooth = (ang < max_angle) & (ang > 1e-4)
    if not smooth.any():
        return 0.0
    i, k, ang = i[smooth], k[smooth], ang[smooth]
    # width of the triangle across the common edge
    e = tri[i, (k + 1) % 3] - tri[i, k]
    w = np.linalg.norm(np.cross(e, tri[i, (k + 2) % 3] - tri[i, k]), axis=1)
    w /= np.linalg.norm(e, axis=1)
    return float((w * ang).max() / 8)
