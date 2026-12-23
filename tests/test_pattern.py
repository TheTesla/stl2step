"""Threads, circular and linear patterns and their sketches."""

import numpy as np
import pytest

from examples.implicit_screw import screw_mesh, tilted
from stl2step import Options, convert
from tests.conftest import EXAMPLES


def patterns(result, kind):
    return [p for p in result.patterns if p.kind == kind]


def test_thread():
    r = convert(tilted(screw_mesh()))
    (p,) = patterns(r, "thread")
    assert p.values["lead"] == pytest.approx(5, abs=1e-3)
    assert p.values["pitch"] == pytest.approx(5, abs=1e-3)
    assert p.values["major_diameter"] == pytest.approx(13, abs=1e-2)
    assert p.values["minor_diameter"] == pytest.approx(11, abs=1e-2)
    assert p.count == 1
    assert "external right-hand" in p.label
    assert "radial sketch of" in r.step and "axial sketch of" in r.step


def test_mirrored_thread_is_left_handed():
    tri = screw_mesh() * [-1, 1, 1]
    (p,) = patterns(convert(tri[:, ::-1]), "thread")
    assert p.values["lead"] == pytest.approx(-5, abs=1e-3)
    assert "left-hand" in p.label


def test_holes_of_the_flange(convert_once):
    _, r = convert_once(EXAMPLES / "flange.stl")
    (p,) = [p for p in patterns(r, "circular") if p.surfaces]
    assert p.count == 6
    assert p.values["pitch_diameter"] == pytest.approx(60, abs=1e-3)
    assert {r.surfaces[i].kind for i in p.surfaces} == {"cylinder", "cone"}


def test_pips_of_the_dice(convert_once):
    _, r = convert_once(EXAMPLES / "dice.stl")
    assert patterns(r, "linear")
    assert all(p.count == 3 for p in patterns(r, "linear"))


def test_parts_without_pattern(convert_once):
    for name in ("cam", "vase", "ellipsoid"):
        assert convert_once(EXAMPLES / f"{name}.stl")[1].patterns == []


def test_sketches_are_optional():
    r = convert(screw_mesh(), Options(construction=False))
    assert patterns(r, "thread")
    assert "sketch" not in r.step


def test_sketches_lie_on_the_thread(tmp_path):
    pytest.importorskip("OCP")
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from stl2step.verify import mesh_distance, read_step

    r = convert(screw_mesh())
    (tmp_path / "a.step").write_text(r.step)
    ex = TopExp_Explorer(read_step(tmp_path / "a.step"), TopAbs_EDGE, TopAbs_FACE)
    curved = 0
    while ex.More():
        c = BRepAdaptor_Curve(TopoDS.Edge_s(ex.Current()))
        q = [c.Value(t) for t in np.linspace(c.FirstParameter(), c.LastParameter(), 200)]
        q = np.array([(p.X(), p.Y(), p.Z()) for p in q])
        if np.linalg.norm(q - q[0], axis=1).max() > 1 and "BSpline" in str(c.GetType()):
            curved += 1
            assert mesh_distance(np.ascontiguousarray(q), r.mesh.triangles).max() < 0.02
        ex.Next()
    assert curved == 2
