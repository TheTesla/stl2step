"""Reading and writing STL files (binary and ASCII) with numpy only."""

import re

import numpy as np

_BINARY = np.dtype([("normal", "<f4", 3), ("vectors", "<f4", (3, 3)), ("attr", "<u2")])
_NUMBER = rb"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_VERTEX = re.compile(rb"vertex\s+(%s)\s+(%s)\s+(%s)" % ((_NUMBER,) * 3), re.IGNORECASE)


class StlError(ValueError):
    """The file is not a usable STL file."""


def read_stl(path):
    """Return the triangles of an STL file as ``float64`` array (n, 3, 3)."""
    with open(path, "rb") as f:
        data = f.read()
    # Many binary files start with "solid", so the size decides, not the text.
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if n and len(data) >= 84 + 50 * n:
            tri = np.frombuffer(data, _BINARY, n, 84)["vectors"].astype(np.float64)
            if not data.lstrip()[:5].lower() == b"solid" or len(data) == 84 + 50 * n:
                return _check(tri, path)
    if data.lstrip()[:5].lower() == b"solid":
        found = _VERTEX.findall(data)
        if found and len(found) % 3 == 0:
            return _check(np.array(found).astype(np.float64).reshape(-1, 3, 3), path)
    raise StlError(f"{path}: not a valid STL file, or it contains no triangles")


def _check(triangles, path):
    if not np.isfinite(triangles).all():
        raise StlError(f"{path}: file contains non-finite coordinates")
    return triangles


def write_stl(path, triangles):
    """Write triangles (n, 3, 3) as binary STL."""
    triangles = np.asarray(triangles, dtype=np.float64)
    rec = np.zeros(len(triangles), _BINARY)
    nrm = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(nrm, axis=1, keepdims=True)
    rec["normal"] = nrm / np.where(length > 0, length, 1)
    rec["vectors"] = triangles
    with open(path, "wb") as f:
        f.write(b"binary STL written by stl2step".ljust(80))
        f.write(len(rec).to_bytes(4, "little"))
        f.write(rec.tobytes())
