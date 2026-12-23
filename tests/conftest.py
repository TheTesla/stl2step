"""Shared paths and helpers."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
EXAMPLES = ROOT / "examples" / "stl"
RESOURCES = ROOT / "tests" / "resources"


@pytest.fixture(scope="session")
def expected():
    """True measures of the examples, written by examples/generate.py."""
    return json.loads((EXAMPLES / "expected.json").read_text())


@pytest.fixture(scope="session")
def convert_once(tmp_path_factory):
    """Convert a file only once per session."""
    from stl2step import Options, convert_file

    done = {}
    folder = tmp_path_factory.mktemp("step")

    def run(path, **options):
        key = (str(path), tuple(sorted(options.items())))
        if key not in done:
            dst = folder / f"{len(done)}.step"
            done[key] = convert_file(path, dst, Options(**options))
        return done[key]

    return run


def box(size=(1.0, 2.0, 3.0), origin=(0.0, 0.0, 0.0)):
    """Twelve triangles of a box."""
    v = np.array([[i & 1, i >> 1 & 1, i >> 2] for i in range(8)]) * size + origin
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return np.array([[v[q[a]] for a in t] for q in quads for t in ((0, 1, 2), (0, 2, 3))])
