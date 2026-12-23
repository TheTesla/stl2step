"""Command line interface."""

import pytest

from stl2step import cli, stlio
from tests.conftest import EXAMPLES, box


def test_default_output(tmp_path, capsys):
    stlio.write_stl(tmp_path / "part.stl", box())
    assert cli.main([str(tmp_path / "part.stl")]) == 0
    assert (tmp_path / "part.step").exists()
    assert "plane" in capsys.readouterr().out


def test_several_files_into_a_directory(tmp_path, capsys):
    files = [str(EXAMPLES / f"{n}.stl") for n in ("two_bodies", "slanted_cylinder")]
    assert cli.main([*files, "-q", "-o", str(tmp_path / "new")]) == 0
    assert sorted(p.name for p in (tmp_path / "new").iterdir()) == [
        "slanted_cylinder.step",
        "two_bodies.step",
    ]
    assert not capsys.readouterr().out


def test_missing_file_is_reported(tmp_path, capsys):
    assert cli.main([str(tmp_path / "none.stl")]) == 1
    assert "none.stl" in capsys.readouterr().err


def test_wrong_kind(capsys):
    with pytest.raises(SystemExit):
        cli.main(["x.stl", "--only", "cube"])
    assert "cube" in capsys.readouterr().err
