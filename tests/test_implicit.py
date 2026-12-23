"""Search for user defined implicit geometries."""

import sys

import numpy as np
import pytest

from stl2step import convert
from stl2step.implicit import Choice, Shape, compose, search
from tests.conftest import EXAMPLES, ROOT, box

sys.path.insert(0, str(ROOT / "examples"))
from implicit_screw import screw_mesh, tilted, wavy_thread, wavy_thread_bool  # noqa: E402


def rod(p):
    x, y, z, (r,) = p
    return (x**2 + y**2) ** 0.5 - r


def bool_rod(p):
    x, y, z, (r,) = p
    return x * x + y * y < r * r


def test_rods_of_the_flange(convert_once):
    _, r = convert_once(EXAMPLES / "flange.stl")
    found = search(r, [Shape(rod, r=(1, 60))])
    got = {round(m.params["r"], 4): m.outward for m in found}
    assert got == {40.0: True, 18.0: True, 12.0: False}
    for m in found:
        assert abs(m.axis[2]) == pytest.approx(1)
        assert m.deviation < 1e-4
        assert m.trimmed(r.mesh).shape == (len(m.triangles), 3, 3)
    used = np.concatenate([m.triangles for m in found])
    assert len(used) == len(set(used))


def test_boolean_geometry(convert_once):
    _, r = convert_once(EXAMPLES / "slanted_cylinder.stl")
    (m,) = search(r, [Shape(bool_rod, r=(1, 20))], starts=4, samples=150)
    want = next(s for s in r.surfaces if s.kind == "cylinder")
    assert m.params["r"] == pytest.approx(want.parameters[0], abs=1e-4)


def test_tilted_thread_and_exported_model():
    r = convert(tilted(screw_mesh(n=48, m=80)))
    shape = Shape(wavy_thread, radius=(3, 10), depth=(0.1, 1), lead=(3, 8))
    (m,) = search(r, [shape], tolerance=0.01, starts=8)
    assert m.params == pytest.approx({"radius": 6, "depth": 0.5, "lead": 5}, abs=1e-3)
    assert len(m.triangles) == 2 * 48 * 80
    solid = compose(r, [m])
    assert solid.agreement > 0.998
    text = solid.source().replace("from numba import njit", "njit = lambda f: f")
    space = {}
    exec(text, space)
    pts = np.random.default_rng(0).uniform(-10, 20, (300, 3))
    got = [space["model_function"]((*p, ())) for p in pts]
    assert (np.array(got) == solid.contains(pts)).all()


def test_helpers_are_exported():
    r = convert(screw_mesh(n=24, m=40))
    shape = Shape(wavy_thread_bool, pose="", radius=6, depth=0.5, lead=5)
    (m,) = search(r, [shape], tolerance=0.01)
    text = compose(r, [m]).source()
    assert text.index("def wavy_thread(") < text.index("def wavy_thread_bool(")


def test_discrete_parameters():
    def star(p):
        x, y, z, (r, n) = p
        return (x**2 + y**2) ** 0.5 - r - 0.5 * np.cos(n * np.arctan2(y, x))

    a = np.linspace(0, 2 * np.pi, 181)[:-1]
    rad = 8 + 0.5 * np.cos(7 * a)
    low = np.stack([rad * np.cos(a), rad * np.sin(a), 0 * a], axis=1)
    high = low + [0, 0, 5]
    low1, high1 = np.roll(low, -1, axis=0), np.roll(high, -1, axis=0)
    side = [np.stack([low, low1, high1], 1), np.stack([low, high1, high], 1)]
    mid = np.zeros_like(low)
    caps = [np.stack([mid, low1, low], 1), np.stack([mid + [0, 0, 5], high, high1], 1)]
    r = convert(np.concatenate(side + caps))
    (m,) = search(r, [Shape(star, r=(5, 12), n=Choice(range(5, 10)))], tolerance=0.01, starts=4)
    assert m.params["n"] == 7
    assert m.params["r"] == pytest.approx(8, abs=1e-3)


def test_box_becomes_one_intersection():
    solid = compose(convert(box()))
    assert solid.agreement > 0.999
    assert len(solid.terms) == 1 and len(solid.terms[0].factors) == 6


@pytest.mark.parametrize("bad", [{"r": (3, 1)}, {"r": Choice([])}, {"r": (1, 1)}])
def test_wrong_parameters(bad):
    with pytest.raises(ValueError):
        Shape(rod, **bad)


def test_wrong_pose():
    with pytest.raises(ValueError):
        Shape(rod, pose="xq", r=1)
