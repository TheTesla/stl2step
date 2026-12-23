"""STL -> implicit geometry: find a user defined thread in a mesh.

    python examples/implicit_screw.py

A wavy screw is meshed, tilted and moved.  Two user defined geometries, one
signed (fuzzyometry style) and one boolean (xyzcad style), are searched in the
mesh and the model is written as an xyzcad module.
"""

import math

import numpy as np

from stl2step import convert
from stl2step.implicit import Shape, compose, search


def wavy_thread(p):
    """Signed: negative inside.  par = mean radius, depth, lead."""
    x, y, z, (radius, depth, lead) = p
    r = (x**2 + y**2) ** 0.5
    return r - radius - depth * np.cos(np.arctan2(y, x) - 2 * np.pi * z / lead)


def wavy_thread_bool(p):
    """Boolean: true inside."""
    return wavy_thread(p) < 0


def screw_mesh(radius=6.0, depth=0.5, lead=5.0, length=20.0, n=96, m=160):
    """Triangles of the screw between two end planes."""
    a = 2 * math.pi * np.arange(n) / n
    z = np.linspace(0, length, m + 1)
    a, z = np.meshgrid(a, z)
    r = radius + depth * np.cos(a - 2 * np.pi * z / lead)
    v = np.stack([r * np.cos(a), r * np.sin(a), z], axis=-1)
    p, q = v[:-1], v[1:]
    p1, q1 = np.roll(p, -1, axis=1), np.roll(q, -1, axis=1)
    side = [np.stack([p, p1, q1], axis=2), np.stack([p, q1, q], axis=2)]
    low, high = np.zeros((n, 3)), np.tile([0.0, 0.0, length], (n, 1))
    caps = [
        np.stack([low, np.roll(v[0], -1, axis=0), v[0]], axis=1),
        np.stack([high, v[-1], np.roll(v[-1], -1, axis=0)], axis=1),
    ]
    return np.concatenate([s.reshape(-1, 3, 3) for s in [*side, *caps]])


def tilted(tri):
    """Move the part, so that nothing is aligned with the axes."""
    c, s = math.cos(0.4), math.sin(0.4)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return tri @ rot.T + [10, -5, 3]


def main():
    """Run the example."""
    result = convert(tilted(screw_mesh()))
    print("recognised:", [s.label or s.kind for s in result.surfaces])
    for function in (wavy_thread, wavy_thread_bool):
        shape = Shape(function, radius=(3, 10), depth=(0.1, 1), lead=(3, 8))
        found = search(result, [shape], tolerance=0.01)
        for m in found:
            par = ", ".join(f"{k} = {v:.5f}" for k, v in m.params.items())
            print(f"{m.shape.name}: {par}, axis {m.axis.round(4)}, {len(m.triangles)} triangles")
    solid = compose(result, found)
    print(f"solid agrees with the mesh at {solid.agreement:.2%} of the points\n")
    print(solid.source())


if __name__ == "__main__":
    main()
