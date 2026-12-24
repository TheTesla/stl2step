# SPDX-FileCopyrightText: 2025 Stefan Helmert <stefan@entroserv.de>
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import shutil
import subprocess

import pytest


def test_simple(tmp_path):
    stl_names = ["simple_poly", "hole_poly", "multi_poly", "multi_hole_multi_poly"]
    for name in stl_names:
        # the result is written beside the input, so work on a copy
        stl = shutil.copy(f"tests/resources/{name}.stl", tmp_path)
        rv = subprocess.run(
            ["python3", "-m", "stl2step", str(stl)],
            stderr=subprocess.PIPE,
        )
        lines = rv.stderr.decode(errors="ignore").split("\n")
        assert len(lines) == 1
        assert len(lines[0]) == 0
        assert (tmp_path / f"{name}.step").exists()
