<!--
SPDX-FileCopyrightText: 2025 Stefan Helmert <stefan@entroserv.de>

SPDX-License-Identifier: AGPL-3.0-or-later
-->

# stl2step – reverse engineering of STL meshes into STEP

*[Deutsche Fassung](README.de.md)*

Most converters write every STL triangle as a STEP face. `stl2step` finds out
which surfaces the triangles came from and writes those: a flange with 9172
triangles becomes 20 faces (planes, cylinders, cones, a torus) with exact radii.

![STL mesh with 28425 triangles beside the STEP faces found in it](docs/images/spirobrixx_cube.png)

*A hard case, `tests/resources/spirobrixx_cube.stl`: 28425 triangles become 1580
faces. Walls, rounded edges and corners are recognised; the twisted holes still
fall into 901 freeform patches and 544 single triangles, and this part does not
pass the verification yet.*

* **Surfaces**, the most special first: plane, cylinder, cone, sphere, torus,
  elliptic cylinder, ellipsoid, extrusion, revolution, helical surface
  (threads), freeform (B-spline)
* **Contours** in the same order: line, circle, ellipse, composites, spline
* **Patterns**: threads with lead, starts and hand, tooth counts, circular and
  linear arrays
* **Construction geometry**: axes, centre points, radial and axial sketches of
  threads, pitch circles
* **Tolerance** that trades small deviations for fewer, more meaningful faces
* **Verification** against the STL with OpenCASCADE: volume, area, distances
* **Implicit geometry**: finds your own parametric functions (xyzcad or
  fuzzyometry style) in a mesh and exports an xyzcad model
* Fast core in Rust, usable as Python package, command line tool and crate

## Installation

The package contains Rust code. From a checkout, with a
[Rust toolchain](https://rustup.rs):

```bash
pip install .            # converter
pip install '.[verify]'  # with verification by OpenCASCADE
```

## Usage

```bash
stl2step part.stl                       # writes part.step
stl2step part.stl -t 0.05 --verify      # accept 0.05 mm, check the result
```

```python
from stl2step import Options, convert_file

path, result = convert_file("part.stl", options=Options(tolerance=0.05))
print(result.report.surfaces)           # {'plane': 3, 'cylinder': 9, ...}
```

## Documentation

* [Usage](docs/en/usage.md) – options, tolerance, verification, limits
* [How it works](docs/en/algorithm.md) – every step with formulas and thresholds
* [Implicit geometries](docs/en/implicit.md)
* [Development](docs/en/development.md) – structure, tests, benchmark
* [Paper](docs/paper/paper.md) – method, measurements, state of the art

## Status

Meshes exported from CAD systems are recognised completely in all
[examples](examples/stl). Iso-surface meshes with rounded, blended shapes work
to a varying degree: threads and planes are found exactly, blends become
freeform patches, many parts exceed a distance limit locally, and OpenCASCADE
still reports invalid faces for some. Of 17 such parts two pass the verification. See [the measurements](docs/paper/paper.md#4-results) and use `--verify`.

## Author and license

Stefan Helmert <stefan@entroserv.de>, AGPL-3.0-or-later
