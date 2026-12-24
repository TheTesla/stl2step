"""STL against STEP, read back with OpenCASCADE."""

import json

import numpy as np
import pytest

from tests.conftest import EXAMPLES, RESOURCES

pytest.importorskip("OCP")

from stl2step import cli, verify  # noqa: E402

NAMES = sorted(json.loads((EXAMPLES / "expected.json").read_text()))


@pytest.mark.parametrize("name", NAMES)
def test_example_agrees_with_mesh_and_true_measures(name, expected, convert_once):
    path, r = convert_once(EXAMPLES / f"{name}.stl")
    v = verify.compare(path, r.mesh, r.report.tolerance, samples=300)
    assert v.ok, v.problems
    # The STEP file must be better than the mesh it was made from.
    assert v.volume == pytest.approx(expected[name]["volume"], rel=2e-4)
    assert v.area == pytest.approx(expected[name]["area"], rel=1.5e-3)


@pytest.mark.parametrize("name", ["simple_poly", "hole_poly", "multi_hole_multi_poly"])
def test_planar_parts(name, convert_once):
    path, r = convert_once(RESOURCES / f"{name}.stl")
    v = verify.compare(path, r.mesh, r.report.tolerance, samples=300)
    assert v.ok, v.problems
    assert v.volume == pytest.approx(r.mesh.volume(), rel=1e-5)


def test_verification_notices_a_wrong_mesh(convert_once):
    path, r = convert_once(EXAMPLES / "flange.stl")
    r.mesh.v = r.mesh.v * [1, 1, 1.05]
    try:
        v = verify.compare(path, r.mesh, r.report.tolerance, samples=300)
    finally:
        r.mesh.v = r.mesh.v / [1, 1, 1.05]
    assert not v.ok
    assert any("volume" in p for p in v.problems)
    assert any("vertex" in p for p in v.problems)


def test_limits_on_the_command_line(tmp_path, capsys):
    args = [str(EXAMPLES / "slanted_cylinder.stl"), "-o", str(tmp_path / "a.step"), "--verify"]
    assert cli.main(args) == 0
    # the mesh of a cylinder never has the volume of the cylinder
    assert cli.main([*args, "--max-volume-error", "0.0001"]) == 2
    assert "volume" in capsys.readouterr().err


def test_distance_to_triangles():
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    pts = np.array([[0.2, 0.2, 3], [-1, 0, 0], [2, 0, 0], [1, 1, 0]], float)
    assert np.allclose(verify.mesh_distance(pts, tri), [3, 1, 1, 0.5**0.5])


def test_refined_tessellation_follows_the_surface():
    # a quarter of a cylinder, first described by two triangles
    uv = np.array([[0.0, 0.0], [np.pi / 2, 0.0], [np.pi / 2, 1.0], [0.0, 1.0]])

    def value(u, v):
        return np.cos(u), np.sin(u), v

    xyz = np.array([value(*q) for q in uv])
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    p, t = verify._refine(value, uv, xyz, tri, 1e-4)
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert abs(np.linalg.norm(n, axis=1).sum() / 2 - np.pi / 2) < 1e-3
    assert (np.einsum("ij,ij->i", n[:, :2], p[t].mean(axis=1)[:, :2]) > 0).all()
    assert np.hypot(*p[t].mean(axis=1)[:, :2].T).min() > 1 - 5e-4
