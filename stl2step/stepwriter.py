"""Compact STEP (ISO 10303-21, AP214) writer without a CAD kernel."""

import datetime
import math
import os

import numpy as np

from stl2step import geometry as geo
from stl2step._version import __version__
from stl2step.curves import Conic, Spline


def real(x):
    """STEP real literal with 12 significant digits."""
    s = f"{float(x):.12G}"
    if s == "-0":
        s = "0"
    if "E" in s:
        a, b = s.split("E")
        return f"{a if '.' in a else a + '.'}E{int(b)}"
    return s if "." in s else s + "."


def text(s):
    """STEP string literal; non ASCII characters use the X2 encoding."""
    out = []
    for ch in s:
        if ch == "'":
            out.append("''")
        elif ch == "\\":
            out.append("\\\\")
        elif 32 <= ord(ch) < 127:
            out.append(ch)
        else:
            out.append("\\X2\\" + ch.encode("utf-16-be").hex().upper() + "\\X0\\")
    return "'" + "".join(out) + "'"


def refs(ids):
    """List of entity references."""
    return "(" + ",".join(f"#{i}" for i in ids) + ")"


def _clamp(n):
    """Matrix from uniform cubic control points to clamped ones, ``n`` spans."""
    m = np.eye(n + 3)
    m[0, :3] = 1 / 6, 4 / 6, 1 / 6
    m[1, :3] = 0, 2 / 3, 1 / 3
    m[-1, :] = m[-2, :] = 0
    m[-1, -3:] = 1 / 6, 4 / 6, 1 / 6
    m[-2, -3:] = 1 / 3, 2 / 3, 0
    return m


class StepWriter:
    """Collects entities; identical ones are written only once."""

    def __init__(self, tol=1e-3):
        self.tol = tol
        self.lines = []
        self.known = {}

    def add(self, body):
        """Entity number of ``body``, creating the entity if necessary."""
        n = self.known.get(body)
        if n is None:
            self.lines.append(body)
            n = self.known[body] = len(self.lines)
        return n

    def unique(self, body):
        """Like :meth:`add` but never shares the entity (topology)."""
        self.lines.append(body)
        return len(self.lines)

    # -- geometry ----------------------------------------------------------
    def point(self, p, name="''"):
        """CARTESIAN_POINT"""
        return self.add(f"CARTESIAN_POINT({name},({','.join(real(x) for x in p)}))")

    def direction(self, d):
        """DIRECTION"""
        d = [0.0 if abs(x) < 1e-15 else x for x in d]
        return self.add(f"DIRECTION('',({','.join(real(x) for x in d)}))")

    def placement(self, c, z, x):
        """AXIS2_PLACEMENT_3D"""
        return self.add(
            f"AXIS2_PLACEMENT_3D('',#{self.point(c)},#{self.direction(z)},#{self.direction(x)})"
        )

    def line(self, a, b):
        """LINE through two points"""
        d = np.asarray(b) - a
        d = d / np.linalg.norm(d)
        vec = self.add(f"VECTOR('',#{self.direction(d)},1.)")
        return self.add(f"LINE('',#{self.point(a)},#{vec})")

    def curve(self, c):
        """Any curve object of :mod:`stl2step.curves`"""
        if c.kind == "line":
            return self.line(c.a, c.b)
        if c.kind == "circle":
            return self.add(f"CIRCLE('',#{self.placement(c.c, c.z, c.x)},{real(c.a)})")
        if c.kind == "ellipse":
            return self.add(
                f"ELLIPSE('',#{self.placement(c.c, c.z, c.x)},{real(c.a)},{real(c.b)})"
            )
        ctrl, knots, mult = c.bspline()
        closed = ".T." if np.linalg.norm(ctrl[0] - ctrl[-1]) < 1e-12 else ".F."
        return self.add(
            f"B_SPLINE_CURVE_WITH_KNOTS('',3,{refs([self.point(p) for p in ctrl])},"
            f".UNSPECIFIED.,{closed},.F.,({','.join(map(str, mult))}),"
            f"({','.join(real(k) for k in knots)}),.UNSPECIFIED.)"
        )

    def surface(self, s, span=(0.0, 1.0)):
        """Any :class:`stl2step.surfaces.Surface`; ``span`` limits local z"""
        m = s.m
        c, x, y, z = m[:3], m[3:6], m[6:9], m[9:12]
        if s.kind < geo.ELL_CYLINDER:
            pos = self.placement(c, z, x)
            arg = {
                geo.PLANE: ("PLANE", ()),
                geo.CYLINDER: ("CYLINDRICAL_SURFACE", (m[12],)),
                geo.CONE: ("CONICAL_SURFACE", (m[12], m[13])),
                geo.SPHERE: ("SPHERICAL_SURFACE", (m[12],)),
                geo.TORUS: ("TOROIDAL_SURFACE", (m[12], m[13])),
            }[s.kind]
            return self.add(f"{arg[0]}('',#{pos}{''.join(',' + real(v) for v in arg[1])})")
        if s.kind == geo.ELLIPSOID:
            return self._ellipsoid(c, x, y, z, m[12:15])
        if s.kind == geo.ELL_CYLINDER:
            if m[12] >= m[13]:
                con = Conic(c, x, z, m[12], m[13])
            else:
                con = Conic(c, y, z, m[13], m[12])
            return self._extrude(self.curve(con), z)
        if s.kind == geo.FREEFORM:
            return self._height_field(s)
        if s.kind == geo.HELICAL:
            return self._helical(s, span)
        p, t, k = s.profile[:, :2], s.profile[:, 2:4], s.profile[:, 4]
        if s.kind == geo.EXTRUSION:
            frame = np.array([x, y])
            return self._extrude(self.curve(Spline(c + p @ frame, t @ frame, k)), z)
        frame = np.array([x, z])
        cur = self.curve(Spline(c + p @ frame, t @ frame, k))
        ax = self.add(f"AXIS1_PLACEMENT('',#{self.point(c)},#{self.direction(z)})")
        return self.add(f"SURFACE_OF_REVOLUTION('',#{cur},#{ax})")

    def _bspline_surface(self, net, ku, mu, kv, mv, closed_u=False):
        """Bicubic B-spline surface from a control net (nu, nv, 3)."""
        rows = [refs([self.point(p) for p in row]) for row in net]
        return self.add(
            f"B_SPLINE_SURFACE_WITH_KNOTS('',3,3,({','.join(rows)}),.UNSPECIFIED.,"
            f"{'.T.' if closed_u else '.F.'},.F.,.F.,({','.join(map(str, mu))}),"
            f"({','.join(map(str, mv))}),({','.join(map(real, ku))}),"
            f"({','.join(map(real, kv))}),.UNSPECIFIED.)"
        )

    def _height_field(self, s):
        """Uniform height field converted to clamped knots."""
        n, m = s.net.shape[0] - 3, s.net.shape[1] - 3
        cu, cv = _clamp(n), _clamp(m)
        gx = s.box[0] + (np.arange(n + 3) - 1) * s.box[2]
        gy = s.box[1] + (np.arange(m + 3) - 1) * s.box[3]
        loc = np.stack(
            np.broadcast_arrays(gx[:, None], gy[None, :], s.net), axis=-1
        )
        loc = np.einsum("ai,bj,ijk->abk", cu, cv, loc)
        net = s.m[:3] + loc @ s.m[3:12].reshape(3, 3)
        return self._bspline_surface(
            net, range(n + 1), [4] + [1] * (n - 1) + [4],
            range(m + 1), [4] + [1] * (m - 1) + [4],
        )

    def _helical(self, s, span):
        """Screw motion of a profile; rotation by C1 cubic splines in z."""
        ctrl, ku, mu = Spline(s.profile[:, :2], s.profile[:, 2:4], s.profile[:, 4]).bspline()
        w = s.m[12]
        lo, hi = span
        rmax = np.linalg.norm(ctrl, axis=1).max()
        # cubic Hermite interpolation of the unit circle: error a^4 / 384
        step = min(0.8, (384 * self.tol / 3 / rmax) ** 0.25)
        n = max(1, int(math.ceil(abs(w) * (hi - lo) / step)))
        kv = np.linspace(lo, hi, n + 1)
        a = w * kv
        p = np.column_stack((np.cos(a), np.sin(a), kv))
        t = np.column_stack((-w * np.sin(a), w * np.cos(a), np.ones(n + 1)))
        motion, _, mv = Spline(p, t, kv).bspline()
        cs, sn, zz = motion.T
        x, y = ctrl.T
        loc = np.stack(
            (
                np.outer(x, cs) - np.outer(y, sn),
                np.outer(x, sn) + np.outer(y, cs),
                np.broadcast_to(zz, (len(x), len(zz))),
            ),
            axis=-1,
        )
        net = s.m[:3] + loc @ s.m[3:12].reshape(3, 3)
        return self._bspline_surface(net, ku, mu, kv, mv, s.closed_profile)

    def _extrude(self, cur, z):
        vec = self.add(f"VECTOR('',#{self.direction(z)},1.)")
        return self.add(f"SURFACE_OF_LINEAR_EXTRUSION('',#{cur},#{vec})")

    def _ellipsoid(self, c, x, y, z, r):
        """STEP has no ellipsoid: exact rational quadratic B-spline surface."""
        w = math.sqrt(0.5)
        ring = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)]
        mer = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1)]
        rows, weights = [], []
        for i, (a, b) in enumerate(ring):
            pts = [
                c + a * q * r[0] * x + b * q * r[1] * y + h * r[2] * z for q, h in mer
            ]
            rows.append(refs([self.point(p) for p in pts]))
            weights.append(
                "(" + ",".join(real((w if i % 2 else 1) * (w if j % 2 else 1)) for j in range(5)) + ")"
            )
        return self.add(
            f"(BOUNDED_SURFACE()B_SPLINE_SURFACE(2,2,({','.join(rows)}),.UNSPECIFIED.,.T.,.F.,.F.)"
            "B_SPLINE_SURFACE_WITH_KNOTS((3,2,2,2,3),(3,2,3),(0.,1.,2.,3.,4.),(0.,1.,2.),"
            ".UNSPECIFIED.)GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE("
            f"({','.join(weights)}))REPRESENTATION_ITEM('')SURFACE())"
        )


def _seam_loops(s):
    """Edge loop curves for faces covering a whole closed surface."""
    m = s.m
    c, x, y, z = m[:3], m[3:6], m[6:9], m[9:12]
    if s.kind == geo.TORUS:
        big = Conic(c, x, z, m[12] + m[13], m[12] + m[13])
        small = Conic(c + m[12] * x, x, -y, m[13], m[13])
        return [(big, True), (small, True), (big, False), (small, False)]
    a, b = (m[12], m[12]) if s.kind == geo.SPHERE else (m[12], m[14])
    # half meridian from the south pole to the north pole
    if a >= b:
        con = Conic(c, x, -y, a, b, -math.pi / 2, math.pi / 2)
    else:
        con = Conic(c, z, y, b, a, -math.pi, 0.0)
        con = Conic(c, -z, -y, b, a, 0.0, math.pi)
    return [(con, True), (con, False)]


def describe(s):
    """Face name with the characteristic dimensions."""

    def f(x):
        return f"{x:.6g}"

    m = s.m
    if s.kind == geo.CYLINDER:
        return f"cylinder R{f(m[12])}"
    if s.kind == geo.CONE:
        return f"cone {f(2 * math.degrees(m[13]))}deg"
    if s.kind == geo.SPHERE:
        return f"sphere R{f(m[12])}"
    if s.kind == geo.TORUS:
        return f"torus R{f(m[12])} r{f(m[13])}"
    if s.kind == geo.ELL_CYLINDER:
        return f"elliptic cylinder {f(m[12])}x{f(m[13])}"
    if s.kind == geo.ELLIPSOID:
        return f"ellipsoid {f(m[12])}x{f(m[13])}x{f(m[14])}"
    if s.kind == geo.HELICAL:
        return f"helical lead {f(2 * math.pi / m[12])}"
    return s.name


def write_step(brep, mesh, construction, tol, name, spans):
    """Return the STEP file as string.

    ``construction`` is a list of ``("axis", label, p, q)`` and
    ``("point", label, p)`` tuples, written as supplemental wireframe geometry.
    """
    w = StepWriter(tol)
    vertex = {}

    def vert(i):
        if i not in vertex:
            vertex[i] = w.unique(f"VERTEX_POINT('',#{w.point(brep.vertices[i])})")
        return vertex[i]

    edge = {}

    def oriented(i, forward):
        if i not in edge:
            e = brep.edges[i]
            edge[i] = w.unique(
                f"EDGE_CURVE('',#{vert(e.v0)},#{vert(e.v1)},#{w.curve(e.curve)},.T.)"
            )
        return w.unique(f"ORIENTED_EDGE('',*,*,#{edge[i]},{'.T.' if forward else '.F.'})")

    shells = {}
    for f in brep.faces:
        s = brep.surfaces[f.surface]
        bounds = []
        sizes = []
        for loop in f.loops:
            ids = [oriented(i, fw) for i, fw in loop]
            lp = w.unique(f"EDGE_LOOP('',{refs(ids)})")
            bounds.append(lp)
            pts = np.array([brep.edges[i].curve.at(q) for i, _ in loop for q in (0, 0.33, 0.66)])
            sizes.append(np.linalg.norm(np.ptp(pts, axis=0)))
        if not bounds and s.kind in (geo.SPHERE, geo.TORUS, geo.ELLIPSOID):
            ids, made = [], {}
            for con, fw in _seam_loops(s):
                if id(con) not in made:
                    a, b = (
                        w.add(f"VERTEX_POINT('',#{w.point(con.at(q))})") for q in (0.0, 1.0)
                    )
                    if s.kind == geo.TORUS:
                        b = a
                    made[id(con)] = w.unique(f"EDGE_CURVE('',#{a},#{b},#{w.curve(con)},.T.)")
                ids.append(
                    w.unique(f"ORIENTED_EDGE('',*,*,#{made[id(con)]},{'.T.' if fw else '.F.'})")
                )
            bounds = [w.unique(f"EDGE_LOOP('',{refs(ids)})")]
            sizes = [1.0]
        outer = int(np.argmax(sizes)) if s.kind == geo.PLANE and sizes else -1
        fb = [
            w.unique(f"FACE_{'OUTER_' if i == outer else ''}BOUND('',#{b},.T.)")
            for i, b in enumerate(bounds)
        ]
        label = "" if s.kind == geo.PLANE else describe(s)
        shells.setdefault(f.body, []).append(
            w.unique(
                f"ADVANCED_FACE({text(label)},{refs(fb)},#{w.surface(s, spans[f.surface])},"
                f"{'.T.' if s.sign > 0 else '.F.'})"
            )
        )

    # -- solids, cavities and open shells ----------------------------------
    from stl2step.mesh import inside

    items, solids, voids, opened = [], [], [], []
    for b, faces in shells.items():
        sel = mesh.body == b
        tri = mesh.t[sel]
        if (mesh.adj[sel] >= 0).all():
            p = mesh.v[tri] - mesh.v[tri[0, 0]]
            vol = np.einsum("ij,ij->", p[:, 0], np.cross(p[:, 1], p[:, 2]))
            (solids if vol > 0 else voids).append((b, faces, tri, abs(vol)))
        else:
            opened.append(w.unique(f"OPEN_SHELL('',{refs(faces)})"))
    holes = {}
    for b, faces, tri, _ in voids:
        p = mesh.v[tri[0, 0]]
        owner = [s for s in solids if inside(p, mesh.v, s[2])]
        if owner:
            holes.setdefault(min(owner, key=lambda s: s[3])[0], []).append(faces)
    for b, faces, _, _ in solids:
        outer = w.unique(f"CLOSED_SHELL('',{refs(faces)})")
        if b in holes:
            inner = []
            for h in holes[b]:
                # void shells keep their orientation (normals into the cavity)
                sh = w.unique(f"CLOSED_SHELL('',{refs(h)})")
                inner.append(w.unique(f"ORIENTED_CLOSED_SHELL('',*,#{sh},.T.)"))
            items.append(w.unique(f"BREP_WITH_VOIDS({text(name)},#{outer},{refs(inner)})"))
        else:
            items.append(w.unique(f"MANIFOLD_SOLID_BREP({text(name)},#{outer})"))

    # -- units, product structure ------------------------------------------
    unit = w.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
    rad = w.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    ster = w.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
    unc = w.add(
        f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({real(tol)}),#{unit},"
        "'distance_accuracy_value','maximum model space distance')"
    )
    ctx = w.add(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT("
        f"(#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{unit},#{rad},#{ster}))"
        "REPRESENTATION_CONTEXT('',''))"
    )
    origin = w.placement((0, 0, 0), (0, 0, 1), (1, 0, 0))
    app = w.add(
        "APPLICATION_CONTEXT('core data for automotive mechanical design processes')"
    )
    w.add(
        "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',"
        f"2000,#{app})"
    )
    pc = w.add(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
    prod = w.add(f"PRODUCT({text(name)},{text(name)},'',(#{pc}))")
    w.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))")
    form = w.add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pdc = w.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
    pd = w.add(f"PRODUCT_DEFINITION('design','',#{form},#{pdc})")
    pds = w.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")

    reps = []
    if items:
        reps.append(
            w.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',{refs([origin, *items])},#{ctx})")
        )
    if opened:
        model = w.add(f"SHELL_BASED_SURFACE_MODEL({text(name)},{refs(opened)})")
        reps.append(
            w.add(f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#{origin},#{model}),#{ctx})")
        )
    if construction:
        ids = []
        for kind, label, p, *q in construction:
            if kind == "point":
                ids.append(w.unique(f"CARTESIAN_POINT({text(label)},({','.join(map(real, p))}))"))
            else:
                a, b = w.point(p), w.point(q[0])
                ln = w.line(p, q[0])
                length = float(np.linalg.norm(q[0] - p))
                ids.append(
                    w.unique(
                        f"TRIMMED_CURVE({text(label)},#{ln},(#{a},PARAMETER_VALUE(0.)),"
                        f"(#{b},PARAMETER_VALUE({real(length)})),.T.,.PARAMETER.)"
                    )
                )
        cset = w.add(f"GEOMETRIC_CURVE_SET('construction geometry',{refs(ids)})")
        reps.append(
            w.add(
                "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION("
                f"'construction geometry',(#{origin},#{cset}),#{ctx})"
            )
        )
    if len(reps) == 1:
        main = reps[0]
    else:
        main = w.add(f"SHAPE_REPRESENTATION({text(name)},(#{origin}),#{ctx})")
        for r in reps:
            w.add(f"SHAPE_REPRESENTATION_RELATIONSHIP('','',#{main},#{r})")
    w.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{main})")

    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    now = (
        datetime.datetime.fromtimestamp(int(epoch), datetime.timezone.utc)
        if epoch
        else datetime.datetime.now()
    )
    head = (
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('reverse engineered from STL'),'2;1');\n"
        f"FILE_NAME({text(name)},'{now:%Y-%m-%dT%H:%M:%S}',(''),(''),"
        f"'stl2step {__version__}','stl2step','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
    )
    body = "".join(f"#{i + 1}={b};\n" for i, b in enumerate(w.lines))
    return head + body + "ENDSEC;\nEND-ISO-10303-21;\n"
