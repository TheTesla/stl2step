"""Independent check of a STEP file against the original STL mesh.

The STEP file is read back with OpenCASCADE (``pip install stl2step[verify]``),
so writer errors are found as well.  Compared are volume, surface area and the
distance of points in both directions:

* vertices and triangle centroids of the STL to the STEP faces,
* points of the STEP faces to the STL triangles.
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np

from stl2step import _core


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


def mesh_distance(points, tri):
    """Distance of every point (n, 3) to the nearest triangle (m, 3, 3)."""
    p, t = (np.ascontiguousarray(a, dtype=np.float64).tobytes() for a in (points, tri))
    return np.frombuffer(_core.distance(p, t)).copy()


def read_step(path):
    """Read a STEP file with OpenCASCADE and return the shape."""
    try:
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader
    except ImportError as e:
        raise RuntimeError("verification needs OpenCASCADE: pip install stl2step[verify]") from e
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


def _refine(value, uv, xyz, tri, limit, rounds=6, most=2_000_000):
    """Divide the triangles of a tessellated face until they follow its surface.

    ``value(u, v)`` evaluates the surface.  OpenCASCADE does not keep to the
    requested deflection inside of large or strongly curved faces.  An edge is
    halved in the parameter plane while the surface is more than ``limit`` away
    from the chord.  Returns points and triangles.
    """
    done = np.zeros(0, dtype=np.int64)  # keys of edges that are fine
    for _ in range(rounds):
        if len(tri) > most:
            break
        ends = np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        keys, index = np.unique(ends[:, 0] * (1 << 32) + ends[:, 1], return_inverse=True)
        a, b = keys >> 32, keys & 0xFFFFFFFF
        new = np.flatnonzero(~np.isin(keys, done))
        a, b = a[new], b[new]
        off = np.zeros(len(new), dtype=bool)
        # where a curve turns from left to right its middle lies on the chord
        for x in (0.25, 0.75, 0.5):
            mid = (1 - x) * uv[a] + x * uv[b]
            at = np.array([value(u, v) for u, v in mid.tolist()]).reshape(-1, 3)
            off |= np.linalg.norm(at - (1 - x) * xyz[a] - x * xyz[b], axis=1) > limit
        done = np.union1d(done, keys[new[~off]])
        if not off.any():
            break
        node = np.full(len(keys), -1)
        node[new[off]] = len(uv) + np.arange(off.sum())
        uv, xyz = np.concatenate([uv, mid[off]]), np.concatenate([xyz, at[off]])
        m = node[index.reshape(-1, 3)]
        n = (m >= 0).sum(axis=1)
        out = [tri[n == 0]]
        # turned so that the divided edges come first
        for k in range(3):
            i, j, h = k, (k + 1) % 3, (k + 2) % 3
            s = (n == 1) & (m[:, i] >= 0)
            p, q = tri[s], m[s]
            out += [np.c_[p[:, i], q[:, i], p[:, h]], np.c_[q[:, i], p[:, j], p[:, h]]]
            s = (n == 2) & (m[:, h] < 0)
            p, q = tri[s], m[s]
            out += [
                np.c_[q[:, i], p[:, j], q[:, j]],
                np.c_[p[:, i], q[:, i], q[:, j]],
                np.c_[p[:, i], q[:, j], p[:, h]],
            ]
        p, q = tri[n == 3], m[n == 3]
        out += [np.c_[p[:, k], q[:, k], q[:, k - 1]] for k in range(3)] + [q]
        tri = np.concatenate(out)
    return xyz, tri


def compare(step_path, mesh, tolerance, limits=None, samples=1500, seed=0, patience=30.0):
    """Compare a STEP file with the welded :class:`stl2step.mesh.Mesh`.

    Default limits: STL vertices must be within a small multiple of
    ``tolerance`` of the STEP faces.  Between the vertices the mesh is flat
    while the STEP surface is curved; this chord height is estimated from the
    dihedral angles and allowed for in the other limits.  ``patience`` limits
    the seconds spent on each exact distance search.
    """
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.gp import gp_Pnt
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound, TopoDS_Face

    shape = read_step(step_path)
    # before the tessellation, which changes the shape
    valid = BRepCheck_Analyzer(shape).IsValid()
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
    # Coarser angles than 0.1 make it lose parts of narrow spline faces.
    fine = max(3e-5 * mesh.size, 0.2 * tolerance)
    BRepMesh_IncrementalMesh(shape, fine, False, 0.1, True)

    # a face that lost its contour is shown as an endless sheet
    endless = sum(not any(True for _ in _explore(f, TopAbs_EDGE)) for f in faces)
    unmeshed = 0
    nodes, elements, count = [], [], 0
    turned = np.array([[1, 0, 2]])
    for f in faces:
        loc = TopLoc_Location()
        f = f if isinstance(f, TopoDS_Face) else _to_face(f)
        tr = BRep_Tool.Triangulation_s(f, loc)
        if tr is None:
            unmeshed += 1
            continue
        move, ids = loc.Transformation(), range(1, tr.NbNodes() + 1)
        xyz = np.array([tr.Node(i).Transformed(move).Coord() for i in ids])
        tri = np.array([tr.Triangle(i).Get() for i in range(1, tr.NbTriangles() + 1)]) - 1
        if tr.HasUVNodes():
            uv = np.array([tr.UVNode(i).Coord() for i in ids])
            surface = BRepAdaptor_Surface(f)
            xyz, tri = _refine(lambda u, v, s=surface: s.Value(u, v).Coord(), uv, xyz, tri, fine)
        if f.Orientation() == TopAbs_REVERSED:
            tri = np.take_along_axis(tri, np.repeat(turned, len(tri), axis=0), axis=1)
        nodes.append(xyz)
        elements.append(tri + count)
        count += len(xyz)
    nodes = np.concatenate(nodes) if nodes else np.zeros((0, 3))
    step_tri = nodes[np.concatenate(elements)] if elements else np.zeros((0, 3, 3))

    def measure(function, shape, rough):
        g = GProp_GProps()
        function(shape, g, 1e-6)
        return g.Mass() if abs(g.Mass() - rough) <= 5e-4 * abs(rough) else rough

    # faces of solids are oriented, so the divergence theorem applies
    a, b, c = (step_tri - (nodes.mean(axis=0) if len(nodes) else 0.0)).transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    vol = float((a * normal).sum()) / 6 if solids else 0.0
    area = float(np.linalg.norm(normal, axis=1).sum()) / 2
    if solids and not unmeshed:
        vol = measure(BRepGProp.VolumeProperties_s, shape, vol)
    area = measure(BRepGProp.SurfaceProperties_s, only, area)

    rng = np.random.default_rng(seed)

    def sample(pts):
        if len(pts) > samples:
            pts = pts[rng.choice(len(pts), samples, replace=False)]
        return np.ascontiguousarray(pts)

    def dist(pts):
        pts = sample(pts)
        if not len(step_tri):
            return math.inf
        # Both values are upper bounds of the true distance.  Only the maximum
        # matters, so the slow exact search begins with the worst point and
        # ends as soon as the maximum is exact.  Out of time, the value stays an
        # upper bound: the check may fail wrongly but never pass wrongly.
        end = time.monotonic() + patience
        out = mesh_distance(pts, step_tri)
        exact = out <= tolerance
        for _ in range(len(out)):
            i = int(out.argmax())
            if exact[i] or time.monotonic() > end:
                break
            exact[i] = True
            d = BRepExtrema_DistShapeShape(
                BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, pts[i]))).Vertex(), only
            )
            if d.IsDone():
                out[i] = min(out[i], d.Value())
        return float(out.max())

    tri = mesh.triangles
    d_vert = dist(mesh.v[np.unique(mesh.t)])
    d_cen = dist(tri.mean(axis=1))
    pts = sample(nodes)
    back = float(mesh_distance(pts, tri).max()) if len(pts) else math.inf

    gaps = chord_heights(mesh)
    sag = float(gaps.max(initial=0.0))
    tri_area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    chords = float((gaps * tri_area).sum())
    lim = limits or Limits()
    mv, ma = abs(mesh.volume()), mesh.area()
    lim = Limits(
        volume=lim.volume
        if lim.volume is not None
        # however coarse the mesh is, the volume is off by one percent at most
        else min(1.5 * chords + 2 * ma * tolerance + 1e-6 * mv, 0.01 * mv),
        area=lim.area if lim.area is not None else ma * (0.02 + 20 * tolerance / mesh.size),
        distance=lim.distance if lim.distance is not None else 3 * tolerance,
    )
    out = Verification(
        valid,
        len(solids),
        len(faces),
        vol,
        area,
        mesh.volume(),
        ma,
        d_vert,
        d_cen,
        back,
        lim,
    )
    p = out.problems
    if not out.valid:
        p.append("OpenCASCADE reports an invalid shape")
    if endless:
        p.append(f"{endless} faces without contour")
    if unmeshed > endless:
        p.append(f"{unmeshed - endless} faces cannot be displayed")
    if len(nodes):
        beyond = np.maximum(mesh.v.min(axis=0) - nodes, nodes - mesh.v.max(axis=0)).max()
        if beyond > lim.distance + 1.8 * sag:
            p.append(f"STEP faces reach {beyond:.3g} beyond the part")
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


def chord_heights(mesh, max_angle=0.56):
    """Estimated gap between every flat facet and the true surface.

    A chord of length l between tangents turning by a has the height l a / 8.
    """
    tri = mesh.triangles
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    i, k = np.nonzero(mesh.adj >= 0)
    ang = np.arccos(np.clip((n[i] * n[mesh.adj[i, k]]).sum(axis=1), -1, 1))
    smooth = (ang < max_angle) & (ang > 1e-4)
    i, k, ang = i[smooth], k[smooth], ang[smooth]
    # width of the triangle across the common edge
    e = tri[i, (k + 1) % 3] - tri[i, k]
    w = np.linalg.norm(np.cross(e, tri[i, (k + 2) % 3] - tri[i, k]), axis=1)
    w /= np.linalg.norm(e, axis=1)
    out = np.zeros(len(tri))
    np.maximum.at(out, i, w * ang / 8)
    return out
