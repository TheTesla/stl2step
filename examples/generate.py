#!/usr/bin/env python3
"""Generate the example STL files with OpenCASCADE.

Every part is built as exact CAD model and tessellated, so the perfect answer
(surface types, volume) is known.  Usage::

    pip install cadquery-ocp
    python3 examples/generate.py [output directory]
"""

import json
import math
import pathlib
import sys

from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_GTransform,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCP.BRepTools import BRepTools
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.gp import (
    gp_Ax1,
    gp_Ax2,
    gp_Dir,
    gp_Elips,
    gp_GTrsf,
    gp_Mat,
    gp_Pnt,
    gp_Trsf,
    gp_Vec,
    gp_XYZ,
)
from OCP.GProp import GProp_GProps
from OCP.StlAPI import StlAPI_Writer
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS


def _cast(name, shape):
    # static methods lost their "_s" suffix in newer OCP releases
    return (getattr(TopoDS, name + "_s", None) or getattr(TopoDS, name))(shape)


def ax(p=(0, 0, 0), d=(0, 0, 1)):
    return gp_Ax2(gp_Pnt(*p), gp_Dir(*d))


def box(x, y, z, at=(0, 0, 0)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*at), x, y, z).Shape()


def cyl(r, h, at=(0, 0, 0), d=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(ax(at, d), r, h).Shape()


def cone(r0, r1, h, at=(0, 0, 0), d=(0, 0, 1)):
    return BRepPrimAPI_MakeCone(ax(at, d), r0, r1, h).Shape()


def ball(r, at=(0, 0, 0)):
    return BRepPrimAPI_MakeSphere(ax(at), r).Shape()


def torus(big, small, at=(0, 0, 0), d=(0, 0, 1)):
    return BRepPrimAPI_MakeTorus(ax(at, d), big, small).Shape()


def fuse(a, *more):
    for b in more:
        a = BRepAlgoAPI_Fuse(a, b).Shape()
    return a


def cut(a, *more):
    for b in more:
        a = BRepAlgoAPI_Cut(a, b).Shape()
    return a


def common(a, b):
    return BRepAlgoAPI_Common(a, b).Shape()


def edges(shape):
    """All distinct edges."""
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    out = []
    while ex.More():
        e = _cast("Edge", ex.Current())
        if not any(e.IsSame(o) for o in out):
            out.append(e)
        ex.Next()
    return out


def ends(e):
    """Start, middle and end point of an edge."""
    c = BRepAdaptor_Curve(e)
    a, b = c.FirstParameter(), c.LastParameter()
    return [(p.X(), p.Y(), p.Z()) for p in (c.Value(a), c.Value(0.5 * (a + b)), c.Value(b))]


def fillet(shape, r, select=lambda pts: True):
    mk = BRepFilletAPI_MakeFillet(shape)
    for e in edges(shape):
        if select(ends(e)):
            mk.Add(r, e)
    return mk.Shape()


def chamfer(shape, d, select=lambda pts: True):
    mk = BRepFilletAPI_MakeChamfer(shape)
    for e in edges(shape):
        if select(ends(e)):
            mk.Add(d, e)
    return mk.Shape()


def rotated(shape, deg, d=(0, 0, 1), at=(0, 0, 0)):
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(*at), gp_Dir(*d)), math.radians(deg))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def spline(pts, closed=False):
    arr = TColgp_HArray1OfPnt(1, len(pts))
    for i, p in enumerate(pts):
        arr.SetValue(i + 1, gp_Pnt(*p))
    it = GeomAPI_Interpolate(arr, closed, 1e-7)
    it.Perform()
    return BRepBuilderAPI_MakeEdge(it.Curve()).Edge()


def segment(a, b):
    return BRepBuilderAPI_MakeEdge(gp_Pnt(*a), gp_Pnt(*b)).Edge()


def face(*edge_list):
    mk = BRepBuilderAPI_MakeWire()
    for e in edge_list:
        mk.Add(e)
    return BRepBuilderAPI_MakeFace(mk.Wire()).Face()


def ellipse_face(a, b, at=(0, 0, 0)):
    return face(BRepBuilderAPI_MakeEdge(gp_Elips(ax(at), a, b)).Edge())


def prism(f, h):
    return BRepPrimAPI_MakePrism(f, gp_Vec(0, 0, h)).Shape()


# --------------------------------------------------------------------------
# single features
# --------------------------------------------------------------------------
def slanted_cylinder():
    """Cylinder cut by an oblique plane: elliptic contour."""
    return cut(cyl(8, 40), rotated(box(60, 60, 30, (-30, -30, 25)), 30, (1, 0, 0), (0, 0, 25)))


def ellipsoid():
    """Triaxial ellipsoid."""
    g = gp_GTrsf(gp_Mat(12, 0, 0, 0, 8, 0, 0, 0, 5), gp_XYZ(3, 2, 1))
    return BRepBuilderAPI_GTransform(ball(1), g, True).Shape()


def torus_ring():
    """Complete torus."""
    return torus(20, 5)


def elliptic_plate():
    """Plate with elliptic outline and elliptic hole."""
    return cut(prism(ellipse_face(30, 18), 6), prism(ellipse_face(12, 6, (0, 0, -1)), 8))


def countersunk_plate():
    """Plate with counterbored and countersunk holes."""
    p = box(60, 40, 10)
    for x in (12, 48):
        p = cut(p, cyl(3, 12, (x, 12, -1)), cone(3, 7, 4, (x, 12, 6.001)))
        p = cut(p, cyl(2.5, 12, (x, 30, -1)), cyl(5, 5, (x, 30, 6)))
    return p


def half_ball_pin():
    """Pin with hemispherical tip and conical end."""
    return fuse(cyl(5, 30), ball(5, (0, 0, 30)), cone(2, 5, 4, (0, 0, -4)))


def hollow_sphere():
    """Sphere with a concentric cavity (solid with void)."""
    return cut(ball(10), ball(7))


def two_bodies():
    """Two separate solids in one file."""
    return cut(box(40, 20, 10), box(10, 30, 20, (15, -5, -5)), cyl(3, 20, (7, 10, -5)))


# --------------------------------------------------------------------------
# complex parts
# --------------------------------------------------------------------------
def rounded_box():
    """Box with all edges filleted: planes, cylinders and spheres."""
    return fillet(box(30, 20, 12), 3)


def pipe_tee():
    """Pipe tee: cylinder-cylinder intersections are free space curves."""
    outer = fuse(cyl(10, 60), cyl(7, 30, (0, 0, 30), (1, 0, 0)))
    return cut(outer, cyl(8, 62, (0, 0, -1)), cyl(5, 32, (0, 0, 30), (1, 0, 0)))


def flange():
    """Flange with hub, fillet, bolt circle and countersinks."""
    f = fuse(cyl(40, 8), cyl(18, 30))
    f = fillet(f, 4, lambda p: all(abs(q[2] - 8) < 1e-6 and math.hypot(*q[:2]) < 19 for q in p))
    f = chamfer(f, 1.5, lambda p: all(abs(q[2] - 30) < 1e-6 for q in p))
    f = cut(f, cyl(12, 40, (0, 0, -1)))
    for i in range(6):
        a = math.radians(60 * i)
        x, y = 30 * math.cos(a), 30 * math.sin(a)
        f = cut(f, cyl(3.3, 10, (x, y, -1)), cone(3.3, 6.3, 3, (x, y, 5.001)))
    return f


def dice():
    """Rounded die (cube common sphere) with spherical pips."""
    d = common(box(20, 20, 20, (-10, -10, -10)), ball(14))
    s = 5
    pips = {
        (0, 0, 1): [(0, 0)],
        (0, 0, -1): [(x, y) for x in (-s, 0, s) for y in (-s, s)],
        (1, 0, 0): [(-s, -s), (s, s)],
        (-1, 0, 0): [(x, y) for x in (-s, s) for y in (-s, s)] + [(0, 0)],
        (0, 1, 0): [(-s, -s), (0, 0), (s, s)],
        (0, -1, 0): [(x, y) for x in (-s, s) for y in (-s, s)],
    }
    for n, spots in pips.items():
        k = [abs(c) for c in n].index(1)
        for a, b in spots:
            q = [a, b]
            q.insert(k, 11.0 * n[k])
            d = cut(d, ball(2, q))
    return d


def bearing_block():
    """Bearing housing: bore, base slots, fillets, oil hole."""
    b = fuse(box(80, 30, 10, (-40, -15, 0)), cyl(20, 30, (0, 15, 30), (0, -1, 0)))
    b = fuse(b, box(40, 30, 30, (-20, -15, 0)))
    b = cut(b, cyl(12, 40, (0, 20, 30), (0, -1, 0)), cyl(15, 6, (0, 15.0, 30), (0, -1, 0)))
    for x in (-31, 31):
        b = cut(
            b, cyl(3.5, 20, (x, -4, -5)), cyl(3.5, 20, (x, 4, -5)), box(7, 8, 20, (x - 3.5, -4, -5))
        )
    b = cut(b, cyl(2, 30, (0, 0, 35)))
    return fillet(
        b, 3, lambda p: all(abs(q[2] - 10) < 1e-6 and abs(abs(q[0]) - 20) < 1e-6 for q in p)
    )


def cross_drilled_ball():
    """Ball with three crossing bores and a flat."""
    b = ball(15)
    for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        b = cut(b, cyl(4, 40, tuple(-20 * c for c in d), d))
    return cut(b, box(40, 40, 10, (-20, -20, -23)))


def vase():
    """Turned free-form profile: general surface of revolution."""
    pts = [(10, 0, 0), (16, 0, 10), (14, 0, 22), (7, 0, 34), (8, 0, 42), (11, 0, 48)]
    f = face(
        segment((0, 0, 0), pts[0]),
        spline(pts),
        segment(pts[-1], (0, 0, 48)),
        segment((0, 0, 48), (0, 0, 0)),
    )
    return BRepPrimAPI_MakeRevol(f, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()


def cam():
    """Cam disc with closed free-form outline and keyed bore."""
    n = 12
    pts = [
        (
            (20 + 5 * math.cos(t) + 2 * math.cos(2 * t)) * math.cos(t),
            (20 + 5 * math.cos(t) + 2 * math.cos(2 * t)) * math.sin(t),
            0,
        )
        for t in (2 * math.pi * i / n for i in range(n))
    ]
    c = prism(face(spline(pts, True)), 8)
    return cut(c, cyl(6, 10, (0, 0, -1)), box(4, 8, 10, (-2, 0, -1)))


def manifold_block():
    """Valve block: many crossing bores, steps, chamfers and a dome."""
    b = chamfer(box(70, 50, 40), 2, lambda p: abs(p[0][2] - p[2][2]) > 30)
    b = cut(b, cyl(8, 72, (-1, 25, 20), (1, 0, 0)))
    b = cut(b, cyl(12, 10, (-1, 25, 20), (1, 0, 0)), cone(12, 8, 4, (9, 25, 20), (1, 0, 0)))
    for x in (20, 45):
        b = cut(b, cyl(5, 30, (x, 25, 20)), cyl(8, 8, (x, 25, 33)))
        b = cut(b, cyl(3, 30, (x, -1, 20), (0, 1, 0)), cone(5, 3, 3, (x, 0, 20), (0, 1, 0)))
    b = fuse(b, common(ball(12, (35, 25, -4)), box(70, 50, 20, (0, 0, -20))))
    for x, y in ((8, 8), (62, 8), (8, 42), (62, 42)):
        b = cut(b, cyl(2.5, 60, (x, y, -10)))
    return b


def bottle_knob():
    """Knob: sphere, grip flutes (cylinders), torus fillet, inclined bore."""
    k = fuse(cyl(16, 14), common(ball(24, (0, 0, -4)), cyl(16, 40)))
    for i in range(8):
        a = math.radians(45 * i)
        k = cut(k, cyl(4, 50, (18 * math.cos(a), 18 * math.sin(a), -10)))
    k = fuse(k, torus(9, 2, (0, 0, 0)))
    return cut(k, rotated(cyl(3, 60, (0, 0, -30)), 20, (0, 1, 0)))


EXAMPLES = [
    slanted_cylinder,
    ellipsoid,
    torus_ring,
    elliptic_plate,
    countersunk_plate,
    half_ball_pin,
    hollow_sphere,
    two_bodies,
    rounded_box,
    pipe_tee,
    flange,
    dice,
    bearing_block,
    cross_drilled_ball,
    vase,
    cam,
    manifold_block,
    bottle_knob,
]


def exact(shape):
    """Volume, area and number of faces of the CAD model."""

    def measure(function, *flags):
        a, b = GProp_GProps(), GProp_GProps()
        function(shape, a, 1e-7)
        function(shape, b, *flags)
        # the analytic integration fails silently on some spline surfaces
        good = abs(a.Mass() - b.Mass()) < 1e-3 * abs(b.Mass())
        return abs(a.Mass() if good else b.Mass())

    BRepMesh_IncrementalMesh(shape, 0.003, False, 0.06, True)
    vol = measure(BRepGProp.VolumeProperties_s, False, False, True)
    area = measure(BRepGProp.SurfaceProperties_s, False, True)
    n = 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        n += 1
        ex.Next()
    return {"volume": vol, "area": area, "faces": n}


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent / "stl")
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for make in EXAMPLES:
        shape = make()
        info[make.__name__] = {"description": make.__doc__, **exact(shape)}
        BRepTools.Clean_s(shape)
        BRepMesh_IncrementalMesh(shape, 0.02, False, math.radians(12), False)
        w = StlAPI_Writer()
        w.ASCIIMode = False
        w.Write(shape, str(out / f"{make.__name__}.stl"))
        print(make.__name__, info[make.__name__])
    (out / "expected.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    main()
