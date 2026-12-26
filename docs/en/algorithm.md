# How it works

The converter goes from the special to the general, for surfaces and for
contours. This page describes every step with its formulas and thresholds.
Entry point: `convert` in `crates/stl2step/src/pipeline.rs`.

1. [Mesh](#1-mesh)
2. [Special surfaces, exactly](#2-special-surfaces)
3. [Swept surfaces](#3-swept-surfaces)
4. [Tolerant stage](#4-tolerant-stage)
5. [Contours](#5-contours)
6. [Patterns](#6-patterns)
7. [STEP](#7-step)
8. [Verification](#8-verification)

Rules behind all of them:

* *Exact before tolerant.* A genuine cylinder fits a thousand times better than
  the user tolerance. Fitting everything loosely gives arbitrary ellipsoids.
* *Evidence.* Surfaces with many parameters fit small patches by accident.
  They need enough distinct positions and natural borders.
* *Shorter is better.* A surface replaces others only if it takes fewer numbers
  than the faces it replaces.
* *Every contour lies on its surfaces.* Where that fails, facets are kept.

## Symbols

| Symbol | Meaning | Value |
|---|---|---|
| ε | rounding noise | 3·10⁻⁷ · max(diagonal of the bounding box, half of the largest coordinate) |
| t | tolerance | exact stage: 10 ε, or the user tolerance if smaller; tolerant stage: see [4](#4-tolerant-stage) |
| α | largest angle between facets of a smooth surface | 31°, option `-a` |
| **n**ᵢ, Aᵢ, hᵢ | normal, area and smallest height of triangle i | |
| *smooth edge* | angle between the two facets | ≤ 1.05 α |

A *facet* is a connected set of coplanar triangles (within 2 ε). A *patch* or
*region* is a set of triangles with one surface.

## 1 Mesh

`mesh.rs`

* Vertices closer than ε are welded, using a grid.
* Triangles of zero height (≤ ε) have no normal. Their longest edge is flipped,
  repeatedly, until they are gone.
* Neighbours are found by sorting the edges. Edges with more than two triangles
  count as open.
* The orientation is spread from triangle to triangle. Each body is then
  oriented by the sign of its volume; a body inside an odd number of others is
  a cavity and faces inwards.
* Each triangle also gets a normal averaged over its smooth neighbours. It
  approximates the normal of the surface better than the facet normal and is
  used for the motions in step 3.

## 2 Special surfaces

`segment.rs`, `surface.rs`. Order of the kinds: plane, cylinder, cone, sphere,
torus, elliptic cylinder, ellipsoid.

**Certain planes.** A facet is a plane without competition if

* its convex hull has at least five corners (facets of cylinders and cones have
  three or four),
* its area is at least four times the mean area of its smooth neighbours,
* its vertices do not all lie on two parallel border lines,
* and the curvature of its surroundings would be visible on it: the sagitta
  *mean curvature · area / 8* must be at least 20 ε.

**Whole patches.** For every connected smooth area the kinds are tried in the
order above. The first one that contains all triangles and has evidence wins.

**Competition.** The remaining triangles serve as seeds, largest first, 64 at a
time in parallel. For each seed

1. neighbourhoods of 2, 12 and 40 triangles are fitted with cylinder, cone,
   sphere, torus and ellipsoid; strips of facets on both sides of the seed with
   cylinder, cone and elliptic cylinder;
2. each fit grows: triangles are added by flooding, the surface is fitted
   again, until nothing changes (at most 12 rounds);
3. the largest result wins, but a more general kind must cover 1.15 times as
   many triangles as a more special one.

Doubly curved kinds go first, because one band of a torus is a perfect cone on
its own.

**Fit.** An algebraic solution gives the start values (axis from the normals,
circle or quadric by linear least squares). Levenberg–Marquardt then minimises
Σ d(**p**)² over the rigid motion and the shape parameters. d is the signed
distance; for elliptic surfaces and helicoids it is F/|∇F|. At most 1500 points
take part, but all of them must lie within t.

**Membership.** A triangle belongs to a surface if

* its three vertices lie within t,
* its normal differs from the one of the surface by less than 1.3 α (at most
  0.7 rad), for planes by less than 0.02 rad, plus asin(2t / hᵢ) for flat
  triangles,
* and the surface turns by less than 1.08 α between its vertices.

**Evidence.** Any three coaxial rings lie on a torus. So the number of
*distinct* positions is counted, not the number of points:

| Kind | Condition |
|---|---|
| cylinder, cone | 5 angles, or 4 with equal spacing |
| sphere | 7 points |
| torus | 4 angles around the axis, and 5 around the tube or 4 with equal spacing |
| elliptic cylinder | 11 angles |
| ellipsoid | 14 points, 5 positions along each axis, 3 of different magnitude |

## 3 Swept surfaces

`general.rs`. An extrusion, a surface of revolution and a helical surface are
all moved into themselves by a rigid motion.

**Finding the motion.** A point **p** moves with the velocity **m** + **d** × **p**.
The surface is swept if this velocity is tangential everywhere:

> **n**·**m** + (**p** × **n**)·**d** = 0

This is linear in the six unknowns (a *linear line complex*). With
**q**ᵢ = **p**ᵢ × **n**ᵢ and the sums C = Σ **n** **n**ᵀ, B = Σ **q** **n**ᵀ,
A = Σ **q** **q**ᵀ, eliminating **m** = −C⁻¹Bᵀ**d** leaves a 3 × 3 eigenvalue
problem:

> (A − B C⁻¹ Bᵀ) **d** = λ **d**

**d** of the smallest λ is the axis, **d** × **m** a point on it and
**d**·**m** the translation per radian. Zero translation is a revolution. An
extrusion needs no axis; it shows in the normals alone: the smallest
eigenvalue of C is less than 0.003 of the middle one.

**Voting.** 24 seeds propose motions from neighbourhoods of 150, 1000 and 6000
triangles, plus one from the whole mesh. For each motion only the triangles
stay for which the sine between surface and velocity is below 0.3, then 0.2 …
0.02, with a new estimate each time. The limit is then lowered to 2.2 times the
median error, down to 0.002: genuine members gather at zero, blends spread
evenly. At most eight different motions remain, most votes first.

**Profile.** Moving all points along the motion into one plane gives the
profile: (x, y) for extrusions, (√(x²+y²), z) for revolutions, and for helical
surfaces with w radians per millimetre

> x′ = x cos wz + y sin wz,  y′ = y cos wz − x sin wz.

Several profiles may share a motion, such as thread and bore of a hollow screw.
The plane is divided into cells of 1/90 of its extent; cells filled less than
20 % of the usual amount are ignored, connected cells form one *branch*.

The points of a branch are put into order and described by a cubic Hermite
spline. It starts with 2 nodes (5 if closed) and is halved where a point is
farther than 0.8 t. A strict fit comes first. It is accepted if the points
repeat in rings, as in CAD meshes. Otherwise a robust fit follows: points
farther than four times the local median from their neighbours are dropped, and
the stiffest of several splines within the tolerance is taken.

**Refinement.** An error of the lead grows with the distance. So motion and
profile are improved alternately on a slice of 3 %, then 10 %, 30 % and 90 % of
the points.

**Acceptance.** At least 12 triangles, helical surfaces 60; in the tolerant
stage 250 for helical surfaces and 80 for revolutions. Each profile position
must occur twice on average, otherwise any patch would qualify.

### Iso-surface meshes

`pipeline.rs`, `blend.rs`, `pair.rs`. A mesh rendered from an implicit model has
a grid of width g. Its vertices are exact, its edges are cut off, and nothing is
known between the vertices. These steps only run if such a grid is found.

1. **Common axes and corners.** Axes known from certain surfaces are tried on
   the remaining triangles as cylinder, cone and torus. Where the axes of three
   equal fillets meet there is a sphere.
2. **Sharpening.** Triangles across an edge go to the surface they are nearest
   to, measured at the centroid and at the borders to the neighbours.
3. **Completing.** The profile of a sweep is prolonged step by step as long as
   vertices confirm it, up to a closed profile. The nodes may not become twice as
   dense; that would be the sign of a corner. New vertices may be a quarter of a
   cell beside the prolonged profile, but only where nothing is known yet:
   elsewhere they would be those of a rounding that leads away tangentially. A
   profile that has just closed cuts across the gap and is fitted again there.
4. **Elsewhere.** A certain surface may go on behind whatever interrupts it: a
   thread between two flats consists of separate patches. Axis and lead of a
   sweep follow from one patch only as exactly as this one reaches, so patches
   within 16 t, 8 t, 4 t and 2 t take part in a new fit. What gains at least a
   quarter in other places is no guess any more and never dissolved.

   Teeth, lobes and flutes repeat within one profile. The vertices of every
   tooth lie in other places, so all of them turned on top of each other tell the
   profile many times more precisely. The number of parts is the largest one for
   which every turn meets the profile again; the centre follows from the
   deviations of the turned copies.
5. **Roundings between two surfaces.** The heights *a* and *b* over two known
   surfaces serve as coordinates. A fillet of radius r is

   > (a + r)² + (b + r)² = r²

   however its edge winds through space. Each vertex therefore gives a radius,
   r = −(a + b) + √(2ab), and the most frequent one counts. Heights over a wavy
   profile can be meant along the radius or square to it; the measure is taken
   for which more vertices agree on one radius within 3 %.

   A rounding need not be a rolling ball. The distance l from the centre is a
   bicubic field over the way along the edge and the angle
   θ = atan2(b + r, a + r). The field starts with cells of 4 r and is refined by
   0.7 while this describes more vertices, but never below the spacing of the
   vertices. Cells that are too small meet every vertex and nothing in between, so
   a refined field must predict a fifth of the vertices it was not told: at most
   5 % of them, plus two standard deviations, may miss it. The first field, which
   has no coarser one to be compared with, needs the majority. Up to 40 % of them may be left out, since a third surface can take
   part at the ends. Threads repeat after their lead and closed profiles after a
   part of a turn; all repetitions are fitted as one. If fewer than half of the
   triangles fit, it is no rounding of this kind.
6. **Blends around an axis** take what is left: a field over the angle around the
   axis of a known surface and the angle around a spine that may follow a wave.

## 4 Tolerant stage

`pipeline.rs`, `merge.rs`. It runs if a tolerance is given or if smooth areas of
at least 20 facets remain. In the second case t is the 90 % quantile of the
chord height *angle · distance / 8* between neighbouring facets: describing a
surface more precisely than its facets do is pointless. t must exceed 12 ε.

The steps in their order:

1. **Dissolve.** Curved patches that end in the middle of an unrecognised smooth
   area are accidental. They are released if more than 30 % of their border is
   of that kind (2 % below 40 triangles). Large patches (300 triangles, sweeps
   60) are safe.
2. **Merge.** Every facet starts as a plane. Two neighbours are merged if a
   common plane, or a common freeform surface, needs fewer numbers than both
   before (*minimum description length*). A face costs 18 for topology and
   contours, plus its parameters: plane 6, cylinder 8, cone 9, sphere 7, torus
   10, elliptic cylinder 11, ellipsoid 13, sweeps 10 + 4 per node, freeform
   10 + number of control heights. The most profitable independent pairs are
   merged in each round. Finally the special kinds are tried on each result.
3. **Freeform** surfaces are bicubic B-spline height fields over the mean plane.
   The grid is refined until all points lie within t. Of three levels of
   smoothing the stiffest that fits is taken; ripples would otherwise appear
   where data are missing. About two points per unknown are required.
4. **Sweeps** are searched again as in step 3 with t.
5. **Absorb.** A surface takes over smaller neighbours that lie on it entirely.
6. **Specialise.** Extrusions of 200 triangles or more are often walls with
   rounded edges. Peaks in the histogram of their normals (180 bins) become
   planes; what lies between, away from the normals of all planes by more than
   23°, is tried as cylinder. The split is accepted if planes and cylinders
   cover 35 % of the area.
7. **Creases.** Iso-surface meshes truncate sharp edges. A triangle there goes
   to one of the adjacent surfaces if these surfaces intersect within 0.7 of its
   mean edge length. The contour is later moved onto that intersection.
8. **Crumbs.** Regions of up to 6 triangles join the neighbour with the longest
   common border within 4 t (12 t if there is only one). Triangles with two
   neighbours of another region join it within t.
9. **Islands.** Small areas (1 %) enclosed by a surface of 2000 triangles or more
   join it if they lie within 6 t of it, even planes recognised exactly. Narrow
   strips along a profile are flat by chance, and their contours nearly touch
   themselves.
10. **Release.** Triangles whose border cannot be moved to within 8 t of their
   surface become planes again.

At the end axes and dimensions are rounded to the shortest decimal number within
the error of the fit, and patches of the same surface share one model.

Without the tolerant stage (everything recognised, or t too small) the remaining
smooth areas are only covered with freeform patches, which are halved until they
fit, and all other triangles become planes.

## 5 Contours

`brep.rs`, `curve.rs`

**Vertices.** A contour is a sequence of mesh vertices between the same two
regions; it ends where a third region begins. Each point moves to the
intersection of its surfaces. Newton steps of least displacement solve

> (Σ **n**ₖ**n**ₖᵀ + 10⁻⁴ I) Δ**p** = −Σ dₖ **n**ₖ

The damping matters only where the surfaces touch tangentially. A point that
would have to move farther than one mean edge length stays.

**Curves.** The first of these that keeps all points and stays on both surfaces
is used:

1. line,
2. circle about an axis known from the surfaces,
3. between planes: composite of lines, arcs, elliptic arcs and splines. The
   longest line from the current point competes with the longest arc and
   elliptic arc, which must reach 1.15 times as far,
4. any circle, any ellipse,
5. spline through additional points on the intersection, cut at corners above
   1.3 α.

Where the surfaces touch tangentially (normals within 14° on more than half of
the points) the contour of the mesh is jagged and its position hardly defined.
There it may move sideways by up to 0.6 edge lengths to become a simpler curve.

A rounding ends where it touches its side. The two surfaces have the same
tangent plane there and their intersection says nothing, but the line is known:
the height over the side is greatest at tan(θ − θ₀) = l′/l, with θ₀ = 0 or 90°.
Contour points go to the nearest point of that line. Its direction has no sign,
so neighbouring points agree on one. Points where the contour runs back and forth
are left out, unless a gap would remain.

**Repair.** Contours of one face must not cross, and must not leave their
surface by more than 8 t. Those that do are built again with less freedom:
without smoothing, then as polyline on the intersection, then as mesh edges.
The test samples every curve more finely towards its ends (six halvings of the
last step), because two independently fitted curves tend to cross once more right
beside an acute corner.
The same happens where a contour turns back onto itself; a corner that slid along
nearly tangential surfaces first returns to its place in the mesh.
At the end edges shorter than 3 t are contracted to a point, up to 6 t where
the contour folds back, because CAD kernels see a crossing there. Pairs of edges
that run to a point and straight back within 3 t are joined.

What still fails is a crossing, a needle thinner than the tolerance zones of its
edges, or a distance of 25 t (5 t for special surfaces of up to 60 triangles). The
triangles next to it go to a neighbour they fit within 4 t, otherwise they become
planes, and the construction is repeated, at most five times. From the second
time on, failing surfaces of up to 60 triangles are given up entirely.
Taking surfaces apart does not always help, so the round with the fewest crossing
contours counts, and among equal ones that with the fewest faces.

On iso-surface meshes nothing smaller than a cell can be judged: deviations of
the contour and strips beside all surfaces are defects only if they are wider.
For crumbs of up to 60 triangles the limit is also half the ratio of area and
circumference, about a quarter of their width.

## 6 Patterns

`pattern.rs`. Patterns do not change the surfaces. They tell which of them belong
together and by which rule they repeat.

**Threads.** Helical surfaces with the same axis and lead belong to one thread.

* Lead L = 2π / w; a positive sign means right-handed.
* Starts: the largest n ≤ 12 for which a shift by L / n along the axis maps 70 %
  of the thread onto itself. The pitch is L / n.
* External or internal: sign of the mean radial normal.
* The *radial sketch* is the cross section at half height. The *axial sketch*
  is the line in a plane through the axis. Following the cross section with
  polar coordinates (r, φ), it is (r, z) with

  > z = (φ₀ − φ) / w

  Rotating and shifting either sketch along the axis produces the thread. Both
  are written into the STEP file as named curves.

**Cyclic profiles.** A closed extrusion profile is turned about its centroid by
360°/n. The largest n ≤ 200 for which it stays within 3 t is the number of
teeth.

**Symmetries of the mesh.** Knurls and gears of iso-surface meshes break into
patches that are never equal. So the mesh itself is tested: 2800 points evenly
spread over the area are moved about each main axis, and their distance to the
mesh is measured with a search tree. A point fits below max(3 t, 0.08 · mean
edge length).

* Points that also fit under arbitrary small rotations carry no information and
  are removed. At least 20 % of the rest must agree with a result.
* Rotations by 360°/n for n = 2 … 180. Among those with 90 % of the best score
  the largest n counts. Half the angle must not fit as well.
* Screw motions: for a turn of 0.35 rad the shift is searched, then refined with
  turns up to 2.57 rad.

**Arrays.** Surfaces of the same kind, dimensions and area (5 %) are compared.
Three or more at equal angles around a recognised axis form a circular array;
gaps are allowed up to half of the positions. Three or more at equal distances
form a row. The STEP file gets the pitch circle or the line.

## 7 STEP

`step.rs` writes AP214 text without a CAD kernel.

* Solids (`MANIFOLD_SOLID_BREP`) for closed bodies, also with cavities; surface
  models otherwise. Neighbouring faces share their edges.
* Plane, cylinder, cone, sphere and torus are written as such, elliptic
  cylinders, extrusions and revolutions as swept surfaces, ellipsoids as
  rational B-splines, helical and freeform surfaces as B-splines.
* A helical face is described by cross section × height. If it leaves a gap of
  0.3 rad around the axis, such as a thread with flats, it is described by
  axial sketch × angle instead. Its contour would otherwise cross the seam of
  the closed cross section once per turn.
* The seams of rotational surfaces are turned into gaps of the face. If a pole of
  a sphere lies on the border of the face, the sphere gets another axis.
* Construction geometry: axes, centres, sketches, pitch circles and rows, as a
  named `GEOMETRIC_CURVE_SET`.

## 8 Verification

`stl2step/verify.py`. OpenCASCADE reads the file back and meshes it. Compared are
volume, area, the distances in both directions and validity. Every face
must have a contour, must be displayable and must not reach beyond the part.
The limits follow from the chord height of the mesh, see
[Usage](usage.md#verification).

## Origin of the ideas

The line complex, primitive growing and description length are known methods; the
[paper](../paper/paper.md) names the sources.
