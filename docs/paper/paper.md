# From triangles to exact surfaces: kernel-free reverse engineering of meshes into STEP and implicit models

Stefan Helmert

*Working paper. Not peer reviewed. All measurements were made with this
repository and can be repeated with `benchmarks/run.py`; the reference parts
are not public.*

## Abstract

Triangle meshes carry the shape of a part but not its description. We present
a method that recovers a boundary representation from a mesh and writes it as
STEP. Surfaces are searched from the special to the general: planes, quadrics
and tori first, then surfaces swept by a translation, rotation or screw motion,
then freeform patches. Two ideas keep the result meaningful. Genuine surfaces
are searched at the rounding noise of the file before any tolerance applies,
and a surface replaces others only if this shortens the description. The same
recognised axes seed a search for user-defined implicit geometries, given as
signed or boolean functions, so that a mesh can also be turned into an implicit
model. All 18 CAD meshes pass a comparison with the original; of 16 iso-surface
parts only one passes, seven are invalid for a CAD kernel and six could not be
verified in time.

## 1 Introduction

STL files are exchanged widely, but editing, tolerancing and machining need
surfaces with parameters. Reverse engineering has treated the way back as a
sequence of segmentation, surface fitting and boundary construction for decades
[1, 2]. A converter that writes one planar face per triangle is valid STEP but
of no use for that purpose.

Meshes come in two kinds that need different treatment. *CAD meshes* have
vertices exactly on the surfaces, in few regular rings. *Iso-surface meshes*,
produced from implicit models by marching cubes [3] or dual contouring [4],
have scattered vertices, truncated edges and stray points. Our reference set
is of the second kind and consists of threaded, knurled and geared parts.

Our contributions are

1. a two-stage search, exact and then tolerant, that separates genuine surfaces
   from approximations;
2. a treatment of extrusions, revolutions and helical surfaces that detects the
   motion on the whole mesh and splits its profile into branches;
3. a parametrisation for partial threads without repeated seam crossings;
4. a search for parametric implicit geometries of both signed and boolean type,
   with a proposal for their boolean combination;
5. an open implementation without a CAD kernel, and measurements that include
   the cases that fail.

## 2 Related work

**Boundary reconstruction.** Várady et al. [1] and Benkő et al. [2] describe
the classical process and algorithms. Bénière et al. [5] present a process from
3D meshes to CAD models. Mesh2Brep [6] extracts primitives by estimating the
distribution of the noise and uses constraints such as tangency to obtain
correct intersections; it addresses smoothly blended regions, which remain a
weak point of our method.

**Primitive detection.** RANSAC [7] was applied to planes, spheres, cylinders,
cones and tori by Schnabel et al. [8]. Attene et al. [9] cluster mesh faces
hierarchically by fitting planes, spheres and cylinders. Variational shape
approximation [10] and its extension to quadrics [11] optimise a partition.
A survey is given in [12].

**Motions.** Pottmann and Randrup [13] approximate rotational and helical
surfaces with line geometry; this was extended to shape understanding [14] and
to line elements, with PCA and RANSAC for segmentation [15]. Our detection of
motions rests on the same property: the normals of such a surface belong to a
linear line complex.

**Learning.** SPFN [16] and ParSeNet [17] fit primitives and spline patches to
point clouds. ComplexGen [18] predicts vertices, edges and faces together and
restores validity by optimisation. Point2CAD [19] combines analytic with neural
surfaces. They are trained and compared on data sets such as ABC [20].

**Constructive and implicit models.** InverseCSG [21] recovers CSG trees by
program synthesis. We take the shapes from the user instead of a fixed set and
only search the combination.

**Tools.** The open source program breptile [22] converts meshes into STEP. By
its documentation it fits planes, cylinders and spheres; cones, tori, fillets
and freeform surfaces remain facets.

We did not run any of these methods on our parts. The comparison in Table 1 is
one of published capabilities, not of quality or speed.

**Table 1.** Surface types as stated in the abstracts or documentation of the
cited work. A dash means that the source we could read does not state it.

| Method | Input | Quadrics, torus | Swept, helical | Freeform | Result |
|---|---|---|---|---|---|
| Schnabel et al. [8] | points | plane, sphere, cylinder, cone, torus | – | – | shapes and remaining points |
| Attene et al. [9] | mesh | plane, sphere, cylinder (prototype) | – | – | cluster hierarchy |
| Hofer et al. [15] | 3D data | cylinder, cone | rotational, helical, spiral | – | segmentation |
| ComplexGen [18] | points | – | – | – | B-rep |
| Mesh2Brep [6] | mesh | primitives | – | – | B-rep solid |
| breptile 0.2.1 [22] | mesh | plane, cylinder, sphere | – | facets | STEP |
| this work | mesh | plane, cylinder, cone, sphere, torus, elliptic cylinder, ellipsoid | extrusion, revolution, helical | B-spline | STEP, implicit model |

## 3 Method

### 3.1 Exact stage

STL stores single precision coordinates. From the size of the part we estimate
the rounding noise ε and accept a surface only within 10 ε. Regions
grow from seed triangles, are refined by least squares and must show evidence:
the number of distinct positions in each parameter direction has to exceed the
degrees of freedom, because any three coaxial rings lie on a torus.

### 3.2 Swept surfaces

For a point **p** with normal **n** on a surface swept by the motion with
velocity **c** + **ω** × **p**, the condition **n**·(**c** + **ω** × **p**) = 0
is linear in the motion. Local patches propose solutions as eigenvectors, and
the whole mesh votes. A zero **ω** gives an extrusion, a velocity along the axis
a helical surface, otherwise a revolution. The points are moved along the motion
into a plane. Since several profiles may share a motion, the plane is rasterised
and split into branches; each is described by a spline. A strict fit is
tried first and kept only if the points repeat in rings, as in CAD meshes.
Otherwise a robust fit drops stray points and picks the stiffest spline within
the tolerance.

### 3.3 Tolerant stage

If smooth areas remain, the tolerance is set by the user or derived from the
chord height of the facets. Neighbouring facets are merged as long as the total
number of parameters decreases, in the sense of the minimum description length
[23]. Freeform patches are height fields with the stiffest surface within the
tolerance. Truncated creases are closed if both surfaces meet nearby. An
extrusion that is really a wall with rounded edges is split into planes and
cylinders. This lengthens the description, but it is what a designer expects,
and we give it priority. All steps and thresholds are listed in
[docs/en/algorithm.md](../en/algorithm.md).

### 3.4 Contours

A contour point is moved to the intersection of the adjacent surfaces. The
contour is then described by the first of line, circle, ellipse, composite and
spline that stays on both surfaces. Contours that cross each other are built
again with less freedom. Where a contour still cannot be drawn, the triangles
next to it become planar faces: a locally coarse result is preferred to an
invalid one.

### 3.5 Partial threads

A helical surface is commonly described by its cross section and the height.
If flats cut the thread, a strip remains that covers a small angle but many
turns, and crosses the seam of the closed cross section once per turn. In one
reference part this led to a volume error of 6 %. We describe such faces by
their meridian line, repeated along the axis, and the angle. No seam is
crossed.

### 3.6 Patterns

Recognised surfaces are searched for regular structures. A thread is reported
with lead, number of starts, hand and diameters, and with the two sketches that
generate it: the cross section, and the line in a plane through the axis. For a
cross section in polar coordinates (r, φ) turning with w radians per unit of
height, the axial line is (r, (φ₀ − φ)/w). Knurls and gears of iso-surface
meshes fall into patches that are never equal. There we test the mesh itself:
points spread over the surface are rotated by 360°/n, and the largest n that
maps the structured points onto the mesh is reported. Equal surfaces at equal
angles or distances form arrays.

### 3.7 Implicit geometries

The user gives functions f(x, y, z, parameters), signed or boolean. For signed
functions the residual is f/|∇f|; for boolean ones the surface is located by
bisection along the mesh normal. Pose and parameters are fitted with a robust
Levenberg–Marquardt method whose scale shrinks. Start poses are the axes and
centres recognised before. Triangles that agree with the result are assigned
to it and form the trimmed geometry. A greedy search combines the matches into a
boolean expression, written as source code.

## 4 Results

Each STEP file was read back and meshed with OpenCASCADE, then compared with the
STL in volume, area and distances in both directions. The limits follow from the
chord height of the mesh. The machine (16 threads) was running other jobs, so
the times are upper estimates. Conversion and verification together had 600 s.

**CAD meshes.** All 18 examples are recognised without single triangles, are
valid and stay within the limits. Each took less than 2.5 s.

**Iso-surface meshes.** Of 16 reference parts only one, a plain block, passes.
Two more are valid but slightly exceed a distance limit. Seven are rejected by
OpenCASCADE, in most cases because of a few faces; for one of them (valve_screw)
the measured area is wrong by 33 %. For six parts the verification did not
finish in time, so nothing is claimed about their accuracy. The number of faces
is 23 to 856 times smaller than the number of triangles, the block aside. The
STEP file is nevertheless larger than the binary STL for five parts, because
freeform patches and their contours need many numbers.

**Table 2.** CAD meshes (`examples/stl`).

| part | triangles | faces | single | time / s | STEP/STL | ΔV/V | ΔA/A | vertex dist. / mm | tolerance / mm | valid | within limits |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|---|
| bearing_block | 2052 | 24 | 0 | 0.87 | 0.281 | -6.2e-05 | 5.5e-05 | 0.00026 | 0.0003 | yes | yes |
| bottle_knob | 10108 | 29 | 0 | 0.56 | 0.103 | 6.3e-04 | 3.2e-04 | 0.00015 | 0.00015 | yes | yes |
| cam | 1938 | 7 | 0 | 0.66 | 0.316 | 4.6e-04 | 4.0e-04 | 0.00017 | 0.00018 | yes | yes |
| countersunk_plate | 2212 | 16 | 0 | 0.49 | 0.138 | -1.9e-04 | -5.1e-06 | 0.00022 | 0.00022 | yes | yes |
| cross_drilled_ball | 6626 | 8 | 0 | 0.16 | 0.040 | 1.9e-03 | 5.6e-04 | 0.00015 | 0.00015 | yes | yes |
| dice | 13548 | 28 | 0 | 0.14 | 0.032 | 2.4e-04 | 8.1e-04 | 0.0001 | 0.0001 | yes | yes |
| ellipsoid | 10616 | 1 | 0 | 0.09 | 0.008 | 2.0e-03 | 7.6e-04 | 9.1e-05 | 9.2e-05 | yes | yes |
| elliptic_plate | 788 | 4 | 0 | 0.05 | 0.121 | 4.5e-04 | 3.1e-04 | 0.0002 | 0.00021 | yes | yes |
| flange | 9172 | 20 | 0 | 0.40 | 0.045 | 1.1e-04 | 2.2e-04 | 0.00035 | 0.00035 | yes | yes |
| half_ball_pin | 1814 | 4 | 0 | 0.10 | 0.048 | 2.3e-03 | 8.7e-04 | 0.00012 | 0.00012 | yes | yes |
| hollow_sphere | 8516 | 2 | 0 | 0.08 | 0.007 | 2.2e-03 | 1.8e-03 | 0.0001 | 0.0001 | yes | yes |
| manifold_block | 7808 | 28 | 0 | 1.05 | 0.110 | -1.8e-04 | 9.9e-05 | 0.0003 | 0.00031 | yes | yes |
| pipe_tee | 1136 | 7 | 0 | 0.19 | 0.303 | 6.9e-04 | 3.3e-04 | 0.00022 | 0.00022 | yes | yes |
| rounded_box | 2396 | 26 | 0 | 0.83 | 0.188 | 4.6e-04 | 4.0e-04 | 9.2e-05 | 0.00011 | yes | yes |
| slanted_cylinder | 280 | 3 | 0 | 0.04 | 0.261 | 1.1e-03 | 6.0e-04 | 7.4e-05 | 0.00011 | yes | yes |
| torus_ring | 13440 | 1 | 0 | 0.13 | 0.004 | 2.4e-03 | 7.9e-04 | 0.00021 | 0.00021 | yes | yes |
| two_bodies | 268 | 13 | 0 | 0.10 | 0.745 | -9.0e-05 | -6.3e-06 | 2.1e-07 | 0.00014 | yes | yes |
| vase | 13306 | 3 | 0 | 2.34 | 0.012 | 6.9e-04 | 3.5e-04 | 0.0002 | 0.0002 | yes | yes |

**Table 3.** Iso-surface meshes of the reference set.

| part | triangles | faces | single | time / s | STEP/STL | ΔV/V | ΔA/A | vertex dist. / mm | tolerance / mm | valid | within limits |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|---|
| block | 12 | 6 | 0 | 0.01 | 7.225 | 0.0e+00 | 0.0e+00 | 0 | 0.0003 | yes | yes |
| spirogear | 3424 | 149 | 115 | 5.28 | 1.747 | -3.3e-03 | 4.0e-03 | 0.017 | 0.0052 | yes | no |
| spec_clamp | 8956 | 53 | 27 | 30.90 | 0.551 | -5.5e-03 | -3.3e-03 | 0.012 | 0.0041 | yes | no |
| clamp | 35605 | 1108 | 399 | 27.48 | 1.978 | – | 6.7e-03 | 0.052 | 0.017 | no | no |
| nut_knurl | 42220 | 566 | 220 | 74.95 | 1.121 | 3.0e-03 | 1.0e-02 | 0.028 | 0.0064 | no | no |
| nut_closed | 171656 | 875 | 173 | 165.89 | 0.607 | – | – | – | 0.0046 | not verified | – |
| nut_special | 90756 | 684 | 84 | 55.45 | 0.814 | 2.5e-03 | 2.9e-03 | 0.027 | 0.0057 | no | no |
| screwgear | 76544 | 542 | 127 | 55.39 | 0.679 | – | – | – | 0.0061 | not verified | – |
| screw_flat | 105144 | 619 | 353 | 47.96 | 0.912 | -5.5e-05 | 1.2e-03 | 0.014 | 0.0051 | no | no |
| screw_flat_4 | 103708 | 805 | 488 | 83.42 | 1.244 | – | – | – | 0.0058 | not verified | – |
| screw_headless | 118822 | 206 | 46 | 32.46 | 0.336 | – | – | – | 0.0055 | not verified | – |
| screw_knurl | 138080 | 789 | 430 | 68.60 | 0.447 | – | – | – | 0.0055 | not verified | – |
| screw_special | 137808 | 161 | 30 | 48.15 | 0.198 | – | – | – | 0.0056 | not verified | – |
| valve_screw | 263510 | 1019 | 194 | 152.71 | 0.546 | – | 3.3e-01 | 0.032 | 0.005 | no | no |
| screwbar | 203548 | 794 | 5 | 50.33 | 0.735 | – | -2.2e-03 | 0.0073 | 0.0041 | no | no |
| thin_screwbar | 270732 | 643 | 9 | 85.18 | 0.478 | -2.7e-03 | -8.8e-04 | 0.0071 | 0.0049 | no | no |

## 5 Limits

* Blends without a common motion become many freeform patches. Constraint-based
  methods [6] address exactly this.
* Truncated sharp edges leave single triangles.
* The boolean combination is greedy and only a proposal; swept and freeform
  faces are not transferred to the implicit model.
* The reference parts come from one design family and one author. They do not
  replace a test on a public data set such as ABC [20], which we have not done.

## 6 Conclusion

Searching exactly first and tolerantly afterwards recovers CAD meshes completely,
and recovers threads with lead, starts and sketches from iso-surface meshes. For
iso-surface parts as a whole the goal is not reached: the results are compact,
but most of them contain faces that a CAD kernel rejects. Robust contours of
narrow faces and constraint-based blends are the next steps.

## References

Bibliographic data of [1]–[21] and [23] were checked against Crossref. Of [5]
only the bibliographic data and of [6] only the abstract were accessible to us.

1. T. Várady, R. R. Martin, J. Cox. Reverse engineering of geometric models—an introduction. *Computer-Aided Design* 29(4), 255–268, 1997. doi:10.1016/S0010-4485(96)00054-1
2. P. Benkő, R. R. Martin, T. Várady. Algorithms for reverse engineering boundary representation models. *Computer-Aided Design* 33(11), 839–851, 2001. doi:10.1016/S0010-4485(01)00100-2
3. W. E. Lorensen, H. E. Cline. Marching cubes: A high resolution 3D surface construction algorithm. *Proc. SIGGRAPH*, 163–169, 1987. doi:10.1145/37401.37422
4. T. Ju, F. Losasso, S. Schaefer, J. Warren. Dual contouring of Hermite data. *Proc. SIGGRAPH*, 339–346, 2002. doi:10.1145/566570.566586
5. R. Bénière, G. Subsol, G. Gesquière, F. Le Breton, W. Puech. A comprehensive process of reverse engineering from 3D meshes to CAD models. *Computer-Aided Design* 45(11), 1382–1393, 2013. doi:10.1016/j.cad.2013.06.004
6. Z. Shen, M. Zhao, D.-M. Yan, W. Wang. Mesh2Brep: B-Rep reconstruction via robust primitive fitting and intersection-aware constraints. *IEEE Trans. Visualization and Computer Graphics* 31(10), 6661–6676, 2025. doi:10.1109/TVCG.2025.3525844
7. M. A. Fischler, R. C. Bolles. Random sample consensus. *Communications of the ACM* 24(6), 381–395, 1981. doi:10.1145/358669.358692
8. R. Schnabel, R. Wahl, R. Klein. Efficient RANSAC for point-cloud shape detection. *Computer Graphics Forum* 26(2), 214–226, 2007. doi:10.1111/j.1467-8659.2007.01016.x
9. M. Attene, B. Falcidieno, M. Spagnuolo. Hierarchical mesh segmentation based on fitting primitives. *The Visual Computer* 22(3), 181–193, 2006. doi:10.1007/s00371-006-0375-x
10. D. Cohen-Steiner, P. Alliez, M. Desbrun. Variational shape approximation. *ACM Trans. Graphics* 23(3), 905–914, 2004. doi:10.1145/1015706.1015817
11. D.-M. Yan, W. Wang, Y. Liu, Z. Yang. Variational mesh segmentation via quadric surface fitting. *Computer-Aided Design* 44(11), 1072–1082, 2012. doi:10.1016/j.cad.2012.04.005
12. A. Kaiser, J. A. Ybanez Zepeda, T. Boubekeur. A survey of simple geometric primitives detection methods for captured 3D data. *Computer Graphics Forum* 38(1), 167–196, 2018. doi:10.1111/cgf.13451
13. H. Pottmann, T. Randrup. Rotational and helical surface approximation for reverse engineering. *Computing* 60(4), 307–322, 1998. doi:10.1007/BF02684378
14. H. Pottmann, M. Hofer, B. Odehnal, J. Wallner. Line geometry for 3D shape understanding and reconstruction. *Lecture Notes in Computer Science*, 297–309, 2004. doi:10.1007/978-3-540-24670-1_23
15. M. Hofer, B. Odehnal, H. Pottmann, T. Steiner, J. Wallner. 3D shape recognition and reconstruction based on line element geometry. *Proc. ICCV*, 1532–1538, 2005. doi:10.1109/ICCV.2005.2
16. L. Li, M. Sung, A. Dubrovina, L. Yi, L. Guibas. Supervised fitting of geometric primitives to 3D point clouds. *Proc. CVPR*, 2647–2655, 2019. doi:10.1109/CVPR.2019.00276
17. G. Sharma, D. Liu, S. Maji, E. Kalogerakis, S. Chaudhuri, R. Měch. ParSeNet: A parametric surface fitting network for 3D point clouds. *Lecture Notes in Computer Science*, 261–276, 2020. doi:10.1007/978-3-030-58571-6_16
18. H. Guo, S. Liu, H. Pan, Y. Liu, X. Tong, B. Guo. ComplexGen: CAD reconstruction by B-rep chain complex generation. *ACM Trans. Graphics* 41(4), 1–18, 2022. doi:10.1145/3528223.3530078
19. Y. Liu, A. Obukhov, J. D. Wegner, K. Schindler. Point2CAD: Reverse engineering CAD models from 3D point clouds. *Proc. CVPR*, 3763–3772, 2024. doi:10.1109/CVPR52733.2024.00361
20. S. Koch, A. Matveev, Z. Jiang, F. Williams, A. Artemov, E. Burnaev, M. Alexa, D. Zorin, D. Panozzo. ABC: A big CAD model dataset for geometric deep learning. *Proc. CVPR*, 9593–9603, 2019. doi:10.1109/CVPR.2019.00983
21. T. Du, J. P. Inala, Y. Pu, A. Spielberg, A. Schulz, D. Rus, A. Solar-Lezama, W. Matusik. InverseCSG: automatic conversion of 3D models to CSG trees. *ACM Trans. Graphics* 37(6), 1–16, 2018. doi:10.1145/3272127.3275006
22. breptile 0.2.1, software documentation, 2026. https://github.com/David-Feldt/breptile
23. J. Rissanen. Modeling by shortest data description. *Automatica* 14(5), 465–471, 1978. doi:10.1016/0005-1098(78)90005-5
