# Implicit geometries

`stl2step.implicit` searches a mesh for geometries you define as functions, and
turns a mesh into an implicit model.

## Defining a geometry

A function takes one argument `p = (x, y, z, par)`, as in xyzcad. The type of
the result decides the style:

* a number, negative inside and zero on the surface (fuzzyometry, SDF). It need
  not be an exact distance;
* a bool, true inside (xyzcad).

```python
import numpy as np
from stl2step import convert_file
from stl2step.implicit import Choice, Shape, compose, search

def thread(p):
    x, y, z, (radius, depth, lead) = p
    r = (x**2 + y**2) ** 0.5
    return r - radius - depth * np.cos(np.arctan2(y, x) - 2 * np.pi * z / lead)

shape = Shape(thread, radius=(3, 10), depth=(0.1, 1), lead=5)
```

| Parameter | Meaning |
|---|---|
| `lead=5` | fixed |
| `radius=(3, 10)` | fitted within the bounds |
| `radius=(3, 6, 10)` | fitted, begins at 6 |
| `teeth=Choice(range(7, 12))` | every value is tried |

`pose` names the free movements, by default all: `"xyz"` translations, `"abc"`
rotations about the own axes. `pose=""` keeps the geometry where it is.

Functions compiled with numba and functions that accept arrays are fast. Others
are called point by point. Boolean functions need about 20 evaluations per
point and are slower than signed ones.

## Searching

```python
_, result = convert_file("screw.stl")
for m in search(result, [shape], tolerance=0.01):
    print(m.params, m.origin, m.axis, m.rms, m.deviation, m.outward)
    piece = m.trimmed(result.mesh)      # triangles of the trimmed geometry
```

Start poses come from the axes the converter has recognised. The fit is robust,
the geometry may cover only a part of the mesh. `outward` is false if the
material lies outside, as in a tapped hole. `min_share` (2 % of the area) sets
the smallest match, `starts` the number of start values.

## A complete model

```python
solid = compose(result, found)          # matches plus recognised surfaces
print(solid.agreement)                  # share of points where both agree
open("model.py", "w").write(solid.source())
```

The module contains `model_function(p) -> bool` for xyzcad, including the
helper functions of your geometry. The boolean combination is found by a greedy
search and is a proposal; check `agreement`. Swept and freeform surfaces of the
converter are not converted, cover them with geometries of your own.

A complete example: [`examples/implicit_screw.py`](../../examples/implicit_screw.py).
