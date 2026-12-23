"""Conversion results without OpenCASCADE."""

import re

import numpy as np
import pytest

import stl2step
from examples import implicit_screw
from stl2step import Options, convert, stlio
from tests.conftest import EXAMPLES, RESOURCES, box

NAMES = sorted(f.stem for f in EXAMPLES.glob("*.stl"))
PLANAR = ["simple_poly", "hole_poly", "multi_poly", "multi_hole_multi_poly"]


@pytest.mark.parametrize("name", NAMES)
def test_example_is_recognised_completely(name, expected, convert_once):
    _, r = convert_once(EXAMPLES / f"{name}.stl")
    assert r.report.closed
    assert r.report.single_triangles == 0
    assert "freeform" not in r.report.surfaces
    # a CAD kernel may split one surface into several faces, not vice versa
    assert r.report.faces <= expected[name]["faces"]
    assert r.report.max_deviation <= 3 * r.report.tolerance


def test_radii_are_exact(convert_once):
    _, r = convert_once(EXAMPLES / "flange.stl")
    radii = {round(s.parameters[0], 4) for s in r.surfaces if s.kind == "cylinder"}
    assert radii == {3.3, 12.0, 18.0, 40.0}


@pytest.mark.parametrize(
    "name", ["simple_poly", "hole_poly", "multi_poly", "multi_hole_multi_poly"]
)
def test_planar_parts_need_planes_only(name, convert_once):
    _, r = convert_once(RESOURCES / f"{name}.stl")
    assert set(r.report.surfaces) == {"plane"}
    assert r.report.faces < r.report.triangles / 1.9


def test_box():
    r = convert(box())
    assert r.report.surfaces == {"plane": 6}
    assert r.report.curves == {"line": 12}
    assert r.report.volume == pytest.approx(6)
    assert np.bincount(r.region).tolist() == [2] * 6


def test_orientation_is_repaired():
    tri = box()
    tri[3] = tri[3][::-1]
    r = convert(tri)
    assert r.report.closed and r.report.volume == pytest.approx(6)
    assert convert(box()[:, ::-1]).report.volume == pytest.approx(6)


def test_references_of_the_step_file_are_complete(convert_once):
    for name in ("bottle_knob", "vase"):
        text = convert_once(EXAMPLES / f"{name}.stl")[1].step
        defined = re.findall(r"^#(\d+)\s*=", text, re.M)
        assert len(defined) == len(set(defined))
        data = re.sub(r"'(?:[^']|'')*'", "", text)
        assert set(re.findall(r"#(\d+)", data)) == set(defined)
        assert text.startswith("ISO-10303-21;")
        assert text.rstrip().endswith("END-ISO-10303-21;")


def test_construction_geometry_is_optional():
    tri = stlio.read_stl(EXAMPLES / "half_ball_pin.stl")
    full = convert(tri).step
    bare = convert(tri, Options(construction=False)).step
    assert "GEOMETRIC_CURVE_SET" in full or "GEOMETRIC_SET" in full
    assert "GEOMETRIC_CURVE_SET" not in bare and "GEOMETRIC_SET" not in bare


def test_kinds_can_be_restricted():
    tri = stlio.read_stl(EXAMPLES / "half_ball_pin.stl")
    r = convert(tri, Options(kinds=("plane", "cylinder")))
    assert set(r.report.surfaces) <= {"plane", "cylinder"}
    assert r.report.surfaces["cylinder"] == 1


def test_tolerance_gives_fewer_faces_on_noisy_parts():
    tri = stlio.read_stl(EXAMPLES / "half_ball_pin.stl")
    v, index = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    v = v + np.random.default_rng(0).normal(0, 0.003, v.shape)
    noisy = v[index].reshape(-1, 3, 3)
    fine = convert(noisy, Options(tolerance=0.001)).report
    coarse = convert(noisy, Options(tolerance=0.02)).report
    assert coarse.faces < fine.faces / 10
    assert coarse.faces <= 8


def test_moved_and_scaled_parts_give_the_same_surfaces():
    tri = stlio.read_stl(EXAMPLES / "flange.stl")
    c, s = np.cos(0.3), np.sin(0.3)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, c, -s], [0, s, c]]
    )
    want = convert(tri).report.surfaces
    moved = ((tri @ rot.T) * 0.01 + [1, 2, 3]).astype(np.float32)
    assert convert(moved).report.surfaces == want


def test_result_does_not_depend_on_the_run(monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    tri = stlio.read_stl(EXAMPLES / "cam.stl")
    assert convert(tri).step == convert(tri).step


@pytest.mark.parametrize(
    "bad",
    [np.zeros((0, 3, 3)), np.zeros((3, 3)), np.full((1, 3, 3), np.nan), np.zeros((4, 3, 3))],
)
def test_useless_input_is_rejected(bad):
    with pytest.raises(ValueError):
        convert(bad)


@pytest.mark.parametrize("bad", [{"tolerance": 0}, {"max_angle": 90}, {"kinds": ("cube",)}])
def test_useless_options_are_rejected(bad):
    with pytest.raises(ValueError):
        Options(**bad)


def test_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", stl2step.__version__)


def test_dented_thread_leaves_no_face_without_contour():
    """Single facets inside a thread once became planes without a contour."""
    tri = implicit_screw.tilted(implicit_screw.screw_mesh())
    rng = np.random.default_rng(2)
    v, index = np.unique(tri.reshape(-1, 3).round(9), axis=0, return_inverse=True)
    k = rng.choice(len(v), 60, replace=False)
    v[k] += rng.normal(size=(60, 3)) * 0.03 / 1.7
    r = convert(v[index.reshape(-1)].reshape(-1, 3, 3), Options(tolerance=0.005))
    # closed curves: only the two rims, each seen from both of its faces
    ends = dict(re.findall(r"#(\d+)=EDGE_CURVE\('',(#\d+,#\d+),", r.step))
    closed = {k for k, e in ends.items() if len(set(e.split(","))) == 1}
    oriented = re.findall(r"ORIENTED_EDGE\('',\*,\*,#(\d+),", r.step)
    assert sum(e in closed for e in oriented) <= 4
