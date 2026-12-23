# Usage

```bash
stl2step [options] part.stl [more.stl ...]
```

| Option | Meaning |
|---|---|
| `-o PATH` | output file, or directory for several inputs |
| `-t MM` | largest accepted deviation |
| `-a DEG` | largest angle between facets of one smooth surface (31) |
| `--only KINDS` | comma separated surface kinds, e.g. `plane,cylinder` |
| `--no-construction` | no axes, centre points and sketches |
| `--verify` | read the STEP file back and compare it with the mesh |
| `--max-volume-error %`, `--max-area-error %`, `--max-distance MM` | limits for `--verify` |
| `-q` | errors only |

Exit codes: 0 success, 1 unreadable input or failed conversion, 2 failed
verification or wrong arguments.

The Rust program (`cargo run --release -- part.stl`) has the same options
without the verification.

## Tolerance

Genuine surfaces fit within the rounding noise of the file, whatever tolerance
is set. They are therefore searched first and exactly; the tolerance only
applies to the remaining triangles.

* **Without `-t`** only rounding noise is accepted. If smooth areas remain
  without a recognisable surface, a tolerance is derived from the facet size
  (chord height) and used for those areas. The report shows the value.
* **With `-t`** set it to the size of the details you want to lose, for scans a
  little above the noise. Larger values give fewer faces and shorter files.

If neighbouring facets of a coarse curved surface enclose more than 31 degrees,
raise `-a`; lower it if shallow edges are smoothed over.

## Verification

`--verify` needs `pip install 'stl2step[verify]'`. Compared are

* volume and surface area,
* the distance of STL vertices and triangle centres to the STEP faces,
* the distance of points on the STEP faces to the STL triangles,
* the validity of the shape according to OpenCASCADE.

The mesh itself deviates from the true shape, because its triangles are chords
of curved surfaces. The default limits allow for this estimated chord height.

## Python

```python
from stl2step import Options, convert
from stl2step.stlio import read_stl

result = convert(read_stl("part.stl"), Options(tolerance=0.01))
result.step       # text of the STEP file
result.report     # counts, deviation, time per stage
result.surfaces   # kind, label, origin, axis, parameters
result.region     # surface index per triangle of result.mesh
result.patterns   # threads, toothed profiles, circular and linear arrays
```

## Patterns

The command line and `result.patterns` report regular structures:

```text
pattern: external right-hand thread, lead 6, 1 start, pitch 6, diameter 18.277/11.832
pattern: 6x around an axis, diameter 60: cylinder R3.3, cone 90deg
```

| Field | Meaning |
|---|---|
| `kind` | `thread`, `cyclic profile`, `circular`, `linear` |
| `count` | starts, teeth or elements |
| `origin`, `axis` | axis, or first element and direction |
| `values` | e.g. `lead` (negative: left-handed), `pitch`, `major_diameter`, `minor_diameter`, `pitch_diameter`, `distance` |
| `surfaces` | indices into `result.surfaces`; empty if the mesh repeats but its surfaces do not |

The STEP file contains the radial and the axial sketch of each recognised thread
as named curves, also pitch circles and rows. A CAD system can sweep the axial
sketch along a helix with the reported lead. A lead is also reported as "screw
symmetry" if the thread itself was not recognised as a surface; there is no
sketch then.

## Limits

* STL carries no unit; millimetres are written.
* A surface is found only if the mesh shows it: two facets of a cylinder are
  two planes.
* Blends without a common motion become freeform patches. Meshes that truncate
  sharp edges leave single triangles along them.
* Open meshes give a surface model, not a solid.
