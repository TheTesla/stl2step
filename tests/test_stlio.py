"""Reading and writing STL files."""

import numpy as np
import pytest

from stl2step import stlio
from tests.conftest import box


def test_binary_round_trip(tmp_path):
    stlio.write_stl(tmp_path / "a.stl", box())
    assert np.allclose(stlio.read_stl(tmp_path / "a.stl"), box())


def test_ascii(tmp_path):
    text = "solid x\n"
    for t in box():
        text += "facet normal 0 0 0\nouter loop\n"
        text += "".join("vertex {:e} {:g} {:.3f}\n".format(*p) for p in t)
        text += "endloop\nendfacet\n"
    (tmp_path / "a.stl").write_text(text + "endsolid x\n")
    assert np.allclose(stlio.read_stl(tmp_path / "a.stl"), box())


def test_binary_file_that_begins_with_solid(tmp_path):
    stlio.write_stl(tmp_path / "a.stl", box())
    data = (tmp_path / "a.stl").read_bytes()
    (tmp_path / "b.stl").write_bytes(b"solid".ljust(80) + data[80:])
    assert np.allclose(stlio.read_stl(tmp_path / "b.stl"), box())


@pytest.mark.parametrize("data", [b"", b"solid empty\nendsolid", b"\0" * 84, b"x" * 200])
def test_garbage(tmp_path, data):
    (tmp_path / "a.stl").write_bytes(data)
    with pytest.raises(stlio.StlError):
        stlio.read_stl(tmp_path / "a.stl")
