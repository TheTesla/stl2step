# How it works

The converter goes from the special to the general, for surfaces and for
contours. Entry point: `convert` in `crates/stl2step/src/pipeline.rs`.

1. **Mesh** (`mesh.rs`): weld vertices, repair orientation, find neighbours and
   bodies, estimate vertex accurate normals.
2. **Special surfaces, exactly** (`segment.rs`): large planes first, then
   cylinder, cone, sphere, torus, elliptic cylinder and ellipsoid. Candidates
   grow from seed triangles and are refined by least squares. The tolerance is
   ten times the rounding noise of the file.
3. **Swept surfaces** (`general.rs`): the normals of extrusions, revolutions
   and helical surfaces belong to a linear line complex. Local patches propose
   motions, the mesh votes. The points are then moved along the motion into one
   plane, where a spline describes the profile. A strict fit comes first; a
   robust one follows for meshes with stray vertices.
4. **Tolerant stage**, only if smooth areas remain or a tolerance is set:
   accidental patches are dissolved, neighbouring facets are merged as long as
   the description gets shorter (minimum description length, `merge.rs`),
   sweeps are searched again, truncated creases are closed. The stiffest
   freeform surface within the tolerance is used.
5. **Contours** (`brep.rs`, `curve.rs`): points between two regions are moved
   onto the intersection of both surfaces, then line, circle, ellipse,
   composite and spline are tried. Contours that cross are built again with
   less freedom.
6. **STEP** (`step.rs`): AP214 file with solids, shared edges and construction
   geometry. No CAD kernel is involved.

## Rules that matter

* *Exact before tolerant.* A genuine cylinder fits a thousand times better than
  the user tolerance. Fitting everything loosely gives arbitrary ellipsoids.
* *Evidence.* Surfaces with many parameters fit small patches by accident.
  They need natural borders and enough triangles.
* *Shorter is better.* A surface replaces others only if it takes fewer numbers
  than the faces it replaces.
* *Every point lies on its surface.* Triangles whose border cannot be moved
  onto their surface are released again.
