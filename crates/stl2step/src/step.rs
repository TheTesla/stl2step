//! Compact STEP (ISO 10303-21, AP214) writer without a CAD kernel.

use rayon::prelude::*;
use crate::brep::Brep;
use crate::curve::Curve;
use crate::linalg::{v3, V3};
use crate::mesh::{inside, volume, Mesh, NONE};
use crate::spline::{Node, Spline};
use crate::surface::{Surface, *};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt::Write;

/// Supplemental geometry for the CAD user.
pub enum Extra {
    Axis { label: String, a: V3, b: V3 },
    Point { label: String, p: V3 },
    Curve { label: String, c: Spline<3> },
    Circle { label: String, c: V3, z: V3, x: V3, r: f64 },
}

/// STEP real literal with 12 significant digits.
fn real(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return "0.".into();
    }
    let s = format!("{x:.11e}");
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    if (-5..12).contains(&e) {
        let s = format!("{:.*}", (11 - e).max(0) as usize, x);
        return if s.contains('.') { s.trim_end_matches('0').to_string() } else { s + "." };
    }
    let m = m.trim_end_matches('0');
    format!("{m}E{e}")
}

/// STEP string literal; non ASCII characters use the X2 encoding.
fn text(s: &str) -> String {
    let mut o = String::from("'");
    for ch in s.chars() {
        match ch {
            '\'' => o.push_str("''"),
            '\\' => o.push_str("\\\\"),
            ' '..='~' => o.push(ch),
            _ => {
                o.push_str("\\X2\\");
                ch.encode_utf16(&mut [0; 2]).iter().for_each(|u| write!(o, "{u:04X}").unwrap());
                o.push_str("\\X0\\");
            }
        }
    }
    o.push('\'');
    o
}

fn refs(ids: impl IntoIterator<Item = usize>) -> String {
    let v: Vec<String> = ids.into_iter().map(|i| format!("#{i}")).collect();
    format!("({})", v.join(","))
}

fn reals(x: &[f64]) -> String {
    x.iter().map(|&x| real(x)).collect::<Vec<_>>().join(",")
}

fn flag(b: bool) -> &'static str {
    if b {
        ".T."
    } else {
        ".F."
    }
}

/// Collects entities; identical geometry is written only once.
struct Writer {
    lines: Vec<String>,
    known: HashMap<String, usize>,
    tol: f64,
}

impl Writer {
    fn unique(&mut self, body: String) -> usize {
        self.lines.push(body);
        self.lines.len()
    }

    fn add(&mut self, body: String) -> usize {
        if let Some(&n) = self.known.get(&body) {
            return n;
        }
        let n = self.unique(body.clone());
        self.known.insert(body, n);
        n
    }

    fn point(&mut self, p: V3) -> usize {
        self.add(format!("CARTESIAN_POINT('',({}))", reals(&p.0)))
    }

    fn direction(&mut self, d: V3) -> usize {
        let d = d.0.map(|x| if x.abs() < 1e-14 { 0.0 } else { x });
        self.add(format!("DIRECTION('',({}))", reals(&d)))
    }

    fn placement(&mut self, c: V3, z: V3, x: V3) -> usize {
        let (c, z, x) = (self.point(c), self.direction(z), self.direction(x));
        self.add(format!("AXIS2_PLACEMENT_3D('',#{c},#{z},#{x})"))
    }

    fn line(&mut self, a: V3, b: V3) -> usize {
        let d = self.direction((b - a).unit());
        let v = self.add(format!("VECTOR('',#{d},1.)"));
        let p = self.point(a);
        self.add(format!("LINE('',#{p},#{v})"))
    }

    fn conic(&mut self, c: V3, x: V3, z: V3, a: f64, b: f64) -> usize {
        // the first semi axis of a STEP ellipse need not be the larger one,
        // but several readers insist on it
        let (x, a, b) = if a >= b { (x, a, b) } else { (z.cross(x), b, a) };
        let p = self.placement(c, z, x);
        if a == b {
            self.add(format!("CIRCLE('',#{p},{})", real(a)))
        } else {
            self.add(format!("ELLIPSE('',#{p},{},{})", real(a), real(b)))
        }
    }

    fn spline(&mut self, s: &Spline<3>) -> usize {
        let (c, k, m) = s.bspline();
        let c: Vec<usize> = c.into_iter().map(|p| self.point(V3(p))).collect();
        let m: Vec<String> = m.iter().map(|m| m.to_string()).collect();
        self.add(format!(
            "B_SPLINE_CURVE_WITH_KNOTS('',3,{},.UNSPECIFIED.,{},.F.,({}),({}),.UNSPECIFIED.)",
            refs(c),
            flag(s.closed),
            m.join(","),
            reals(&k)
        ))
    }

    fn curve(&mut self, c: &Curve) -> usize {
        match c {
            Curve::Line { a, b } => self.line(*a, *b),
            Curve::Conic { c, x, z, a, b, .. } => self.conic(*c, *x, *z, *a, *b),
            Curve::Spline(s) => self.spline(s),
        }
    }

    /// Named curve between two parameters.
    fn trimmed(&mut self, label: &str, curve: usize, [a, b]: [f64; 2]) -> usize {
        let (a, b) = (real(a), real(b));
        self.unique(format!(
            "TRIMMED_CURVE({},#{curve},(PARAMETER_VALUE({a})),(PARAMETER_VALUE({b})),.T.,.PARAMETER.)",
            text(label)
        ))
    }

    fn extrude(&mut self, curve: usize, z: V3) -> usize {
        let d = self.direction(z);
        let v = self.add(format!("VECTOR('',#{d},1.)"));
        self.add(format!("SURFACE_OF_LINEAR_EXTRUSION('',#{curve},#{v})"))
    }

    /// `span` limits helical surfaces.
    fn surface(&mut self, s: &Surface, span: &Span) -> usize {
        let simple = match s.kind {
            Plane => Some(("PLANE", 0)),
            Cylinder => Some(("CYLINDRICAL_SURFACE", 1)),
            Cone => Some(("CONICAL_SURFACE", 2)),
            Sphere => Some(("SPHERICAL_SURFACE", 1)),
            Torus => Some(("TOROIDAL_SURFACE", 2)),
            _ => None,
        };
        if let Some((name, n)) = simple {
            let p = self.placement(s.c, s.z, s.x);
            let par: String = s.s[..n].iter().map(|&x| format!(",{}", real(x))).collect();
            return self.add(format!("{name}('',#{p}{par})"));
        }
        // planar profile placed in space
        let place = |x: V3, y: V3| -> Spline<3> {
            let p = s.profile.as_ref().unwrap();
            let map = |q: [f64; 2]| x * q[0] + y * q[1];
            Spline {
                closed: p.closed,
                nodes: p.nodes.iter().map(|n| Node { p: (s.c + map(n.p)).0, t: map(n.t).0, u: n.u }).collect(),
            }
        };
        match s.kind {
            EllipticCylinder => {
                let c = self.conic(s.c, s.x, s.z, s.s[0], s.s[1]);
                self.extrude(c, s.z)
            }
            Ellipsoid => self.ellipsoid(s),
            Extrusion => {
                let c = self.spline(&place(s.x, s.y));
                self.extrude(c, s.z)
            }
            Revolution => {
                let c = self.spline(&place(s.x, s.z));
                let (p, d) = (self.point(s.c), self.direction(s.z));
                let a = self.add(format!("AXIS1_PLACEMENT('',#{p},#{d})"));
                self.add(format!("SURFACE_OF_REVOLUTION('',#{c},#{a})"))
            }
            Helical => match span.turn.and_then(|t| meridian(s, t, span.pitch)) {
                Some(line) => self.strip(s, &line, span.turn.unwrap()),
                None => self.helical(s, span.z),
            },
            Blend => self.blend(s),
            _ => self.height_field(s),
        }
    }

    /// Bicubic B-spline surface; `net` is indexed `[u][v]`.
    fn bicubic(&mut self, net: &[Vec<V3>], u: (&[f64], &[usize]), v: (&[f64], &[usize]), closed: [bool; 2]) -> usize {
        let rows: Vec<String> =
            net.iter().map(|r| refs(r.iter().map(|&p| self.point(p)).collect::<Vec<_>>())).collect();
        let ints = |m: &[usize]| m.iter().map(|m| m.to_string()).collect::<Vec<_>>().join(",");
        self.add(format!(
            "B_SPLINE_SURFACE_WITH_KNOTS('',3,3,({}),.UNSPECIFIED.,{},{},.F.,({}),({}),({}),({}),.UNSPECIFIED.)",
            rows.join(","),
            flag(closed[0]),
            flag(closed[1]),
            ints(u.1),
            ints(v.1),
            reals(u.0),
            reals(v.0)
        ))
    }

    /// Uniform height field converted to clamped knots.
    fn height_field(&mut self, s: &Surface) -> usize {
        let f = s.field.as_ref().unwrap();
        let [nu, nv] = f.cells;
        // clamped control point i as combination of three uniform ones
        let clamp = |i: usize, n: usize| -> [(usize, f64); 3] {
            let last = n + 2;
            match i {
                0 => [(0, 1.0 / 6.0), (1, 4.0 / 6.0), (2, 1.0 / 6.0)],
                1 => [(1, 2.0 / 3.0), (2, 1.0 / 3.0), (0, 0.0)],
                _ if i == last => [(last, 1.0 / 6.0), (last - 1, 4.0 / 6.0), (last - 2, 1.0 / 6.0)],
                _ if i == last - 1 => [(last - 1, 2.0 / 3.0), (last - 2, 1.0 / 3.0), (0, 0.0)],
                _ => [(i, 1.0), (0, 0.0), (0, 0.0)],
            }
        };
        let mut net = vec![vec![V3::ZERO; nv + 3]; nu + 3];
        for (i, row) in net.iter_mut().enumerate() {
            for (j, p) in row.iter_mut().enumerate() {
                let mut q = V3::ZERO;
                for (a, wa) in clamp(i, nu) {
                    for (b, wb) in clamp(j, nv) {
                        let x = f.origin[0] + (a as f64 - 1.0) * f.step[0];
                        let y = f.origin[1] + (b as f64 - 1.0) * f.step[1];
                        q += v3(x, y, f.net[a * (nv + 3) + b]) * (wa * wb);
                    }
                }
                *p = s.world(q);
            }
        }
        let knots = |n: usize| -> (Vec<f64>, Vec<usize>) {
            let mut m = vec![1; n + 1];
            m[0] = 4;
            m[n] = 4;
            ((0..=n).map(|i| i as f64).collect(), m)
        };
        let (ku, kv) = (knots(nu), knots(nv));
        self.bicubic(&net, (&ku.0, &ku.1), (&kv.0, &kv.1), [false; 2])
    }

    /// Nodes in both directions of a rounding, only as dense as cubics between
    /// them need to follow it.  A narrow bend in one place does not divide the
    /// others.
    fn division(&self, s: &Surface) -> [Vec<f64>; 2] {
        let f = s.field.as_ref().unwrap();
        [0, 1].map(|k| {
            let o = 1 - k;
            let across: Vec<f64> = (0..f.cells[o])
                .step_by(f.cells[o] / 40 + 1)
                .map(|i| f.origin[o] + f.step[o] * (i as f64 + 0.5))
                .chain([f.origin[o], f.origin[o] + f.step[o] * f.cells[o] as f64])
                .collect();
            let at = |x: f64, y: f64| if k == 0 { between(s, x, y) } else { between(s, y, x) };
            let step = 1e-3 * f.step[k];
            let end = |x: f64| -> Vec<(V3, V3)> { across.iter().map(|&y| (at(x, y), diff(&|x| at(x, y), x, step))).collect() };
            let good = |a: f64, b: f64, p: &[(V3, V3)], q: &[(V3, V3)]| {
                let h = b - a;
                p.iter().zip(q).zip(&across).all(|((p, q), &y)| {
                    [0.25f64, 0.5, 0.75].iter().all(|&x| {
                        let (l, w) = (1.0 - x, x * (1.0 - x));
                        let cubic = p.0 * (l * l * (1.0 + 2.0 * x)) + q.0 * (x * x * (1.0 + 2.0 * l)) + (p.1 * l - q.1 * x) * (w * h);
                        (cubic - at(a + h * x, y)).norm() <= self.tol
                    })
                })
            };
            // pieces of some cells, halved down to a sixteenth of a cell
            let n = f.cells[k].div_ceil(8);
            let start = |i: usize| f.origin[k] + f.step[k] * (f.cells[k] * i) as f64 / n as f64;
            let mut nodes: Vec<f64> = (0..n)
                .into_par_iter()
                .flat_map_iter(|i| {
                    let (a, b) = (start(i), start(i + 1));
                    let mut todo = vec![(b, end(b))];
                    let mut from = (a, end(a));
                    let mut out = Vec::new();
                    while let Some((b, q)) = todo.pop() {
                        if b - from.0 > 0.07 * f.step[k] && !good(from.0, b, &from.1, &q) {
                            let mid = 0.5 * (from.0 + b);
                            todo.push((b, q));
                            todo.push((mid, end(mid)));
                        } else {
                            out.push(from.0);
                            from = (b, q);
                        }
                    }
                    out
                })
                .collect();
            nodes.push(start(n));
            nodes
        })
    }

    /// Freeform surface around an axis: piecewise cubic interpolation of points
    /// and tangents.  The angles are divided until the error of the circles
    /// (fourth power of the angle / 384) is small.
    fn blend(&mut self, s: &Surface) -> usize {
        let f = s.field.as_ref().unwrap();
        let wide = s.profile.iter().flat_map(|c| &c.nodes).map(|n| n.p[0].abs()).fold(0.0, f64::max);
        let rmax = s.s[0].abs() + wide + f.net.iter().fold(0.0, |a: f64, &b| a.max(b));
        let most = (384.0 * self.tol / 3.0 / rmax).powf(0.25).min(0.8);
        let nodes = |k: usize| -> Vec<f64> {
            let mut part = (f.step[k] / most).ceil().max(1.0) as usize;
            if let (0, Some(c)) = (k, &s.profile) {
                // the spine is a cubic between its own nodes
                part = part.max((2.0 * f.step[0] / (c.nodes[1].u - c.nodes[0].u)).ceil() as usize);
            }
            let n = f.cells[k] * part;
            (0..=n).map(|i| f.origin[k] + f.step[k] * i as f64 / part as f64).collect()
        };
        let [us, vs] = if s.pair.is_some() { self.division(s) } else { [nodes(0), nodes(1)] };
        let at = |u: f64, v: f64| {
            let (l, (su, cu), (sv, cv)) = (f.eval(u, v).0, u.sin_cos(), (v + s.s[1]).sin_cos());
            let c = s.spine(u).0;
            let r = c[0] + l * cv;
            s.world(v3(r * cu, r * su, c[1] + l * sv))
        };
        let (hu, hv) = (1e-3 * f.step[0], 1e-3 * f.step[1]);
        let line = |g: &dyn Fn(f64) -> V3| -> Spline<3> {
            Spline { closed: f.closed, nodes: us.iter().map(|&u| Node { p: g(u).0, t: diff(g, u, hu).0, u }).collect() }
        };
        let lines: Vec<(Spline<3>, Spline<3>)> = if let Some(pair) = &s.pair {
            vs.par_iter()
                .map(|&v| {
                    let mut last = None;
                    let ahead = |u: f64| {
                        let [p, a, b] = pair.place(s, [u, v], last);
                        last = Some(p);
                        let twist = diff(&|v| pair.place(s, [u, v], last)[1], v, hv);
                        (Node { p: p.0, t: a.0, u }, Node { p: b.0, t: twist.0, u })
                    };
                    let (p, d) = us.iter().copied().map(ahead).unzip();
                    (Spline { closed: f.closed, nodes: p }, Spline { closed: f.closed, nodes: d })
                })
                .collect()
        } else {
            vs.iter().map(|&v| (line(&|u| at(u, v)), line(&|u| diff(&|v| at(u, v), v, hv)))).collect()
        };
        let (_, ku, mu) = lines[0].0.bspline();
        let ctrl: Vec<(Vec<[f64; 3]>, Vec<[f64; 3]>)> = lines.iter().map(|(a, b)| (a.bspline().0, b.bspline().0)).collect();
        let mut mv = Vec::new();
        let net: Vec<Vec<V3>> = (0..ctrl[0].0.len())
            .map(|i| {
                let nodes = ctrl.iter().zip(&vs).map(|((p, t), &u)| Node { p: p[i], t: t[i], u }).collect();
                let (c, _, m) = Spline { closed: false, nodes }.bspline();
                mv = m;
                c.into_iter().map(V3).collect()
            })
            .collect();
        // The long direction comes second: OpenCASCADE integrates along the first
        // one with a fixed number of points, however often the surface waves.
        let net: Vec<Vec<V3>> = (0..net[0].len()).map(|j| net.iter().map(|r| r[j]).collect()).collect();
        self.bicubic(&net, (&vs, &mv), (&ku, &mu), [false, f.closed])
    }

    /// Meridian line (radius, height) under a screw motion between two angles.
    fn strip(&mut self, s: &Surface, line: &Spline<2>, turn: [f64; 2]) -> usize {
        let (c, ku, mu) = line.bspline();
        let w = s.s[0];
        let rmax = c.iter().map(|c| c[0]).fold(0.0, f64::max);
        let h = (turn[1] - turn[0]) / w;
        let (a, b) = (h.min(0.0), h.max(0.0));
        let (mc, kv, mv) = self.screw(w, turn[0], [a, b], rmax).bspline();
        let net: Vec<Vec<V3>> = c
            .iter()
            .map(|c| mc.iter().map(|m| s.world(v3(c[0] * m[0], c[0] * m[1], c[1] + m[2]))).collect())
            .collect();
        self.bicubic(&net, (&ku, &mu), (&kv, &mv), [false; 2])
    }

    /// Cosine and sine of `start + w * z` and `z` itself over a range of z.
    fn screw(&self, w: f64, start: f64, range: [f64; 2], rmax: f64) -> Spline<3> {
        // cubic Hermite interpolation of the unit circle: error a^4 / 384
        let step = (384.0 * self.tol / 3.0 / rmax).powf(0.25).min(0.8);
        let n = ((w.abs() * (range[1] - range[0]) / step).ceil() as usize).max(1);
        Spline {
            closed: false,
            nodes: (0..=n)
                .map(|i| {
                    let z = range[0] + (range[1] - range[0]) * i as f64 / n as f64;
                    let (sn, cs) = (start + w * z).sin_cos();
                    Node { p: [cs, sn, z], t: [-w * sn, w * cs, 1.0], u: z }
                })
                .collect(),
        }
    }

    /// Screw motion of the profile; the rotation is a C1 cubic spline in z.
    fn helical(&mut self, s: &Surface, span: [f64; 2]) -> usize {
        let p = s.profile.as_ref().unwrap();
        let (c, ku, mu) = p.bspline();
        let w = s.s[0];
        let rmax = c.iter().map(|c| c[0].hypot(c[1])).fold(0.0, f64::max);
        let motion = self.screw(w, 0.0, span, rmax);
        let (mc, kv, mv) = motion.bspline();
        let net: Vec<Vec<V3>> = c
            .iter()
            .map(|c| {
                mc.iter()
                    .map(|m| s.world(v3(c[0] * m[0] - c[1] * m[1], c[0] * m[1] + c[1] * m[0], m[2])))
                    .collect()
            })
            .collect();
        self.bicubic(&net, (&ku, &mu), (&kv, &mv), [p.closed, false])
    }

    /// STEP has no ellipsoid: exact rational quadratic B-spline surface.
    fn ellipsoid(&mut self, s: &Surface) -> usize {
        let ring = [(1., 0.), (1., 1.), (0., 1.), (-1., 1.), (-1., 0.), (-1., -1.), (0., -1.), (1., -1.), (1., 0.)];
        let mer = [(0., -1.), (1., -1.), (1., 0.), (1., 1.), (0., 1.)];
        let w = |i: usize| if i % 2 == 1 { 0.5f64.sqrt() } else { 1.0 };
        let (mut rows, mut weights) = (Vec::new(), Vec::new());
        for (i, (a, b)) in ring.iter().enumerate() {
            let p: Vec<usize> = mer
                .iter()
                .map(|(q, h)| self.point(s.world(v3(a * q * s.s[0], b * q * s.s[1], h * s.s[2]))))
                .collect();
            rows.push(refs(p));
            weights.push(format!("({})", reals(&[0, 1, 2, 3, 4].map(|j| w(i) * w(j)))));
        }
        self.add(format!(
            "(BOUNDED_SURFACE()B_SPLINE_SURFACE(2,2,({}),.UNSPECIFIED.,.T.,.F.,.F.)\
             B_SPLINE_SURFACE_WITH_KNOTS((3,2,2,2,3),(3,2,3),(0.,1.,2.,3.,4.),(0.,1.,2.),.UNSPECIFIED.)\
             GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(({}))REPRESENTATION_ITEM('')SURFACE())",
            rows.join(","),
            weights.join(",")
        ))
    }

    /// Seam loop for a face covering a whole closed surface.
    fn seam(&mut self, s: &Surface) -> String {
        let [a, b, c] = s.s;
        let conic = |c, x, z, a, b| Curve::Conic { c, x, z, a, b, u0: 0.0, u1: 2.0 * PI };
        let (curves, order): (Vec<Curve>, &[(usize, bool)]) = match s.kind {
            Torus => (
                vec![conic(s.c, s.x, s.z, a + b, a + b), conic(s.c + s.x * a, s.x, -s.y, b, b)],
                &[(0, true), (1, true), (0, false), (1, false)],
            ),
            k => {
                // half meridian from the south pole to the north pole
                let h = if k == Sphere { a } else { c };
                let mut m = conic(s.c, -s.z, -s.y, h, a);
                if let Curve::Conic { u1, .. } = &mut m {
                    *u1 = PI;
                }
                (vec![m], &[(0, true), (0, false)])
            }
        };
        let edges: Vec<usize> = curves
            .iter()
            .map(|c| {
                let ends = [c.at(0.0), if s.kind == Torus { c.at(0.0) } else { c.at(1.0) }];
                let v = ends.map(|p| {
                    let p = self.point(p);
                    self.add(format!("VERTEX_POINT('',#{p})"))
                });
                let g = self.curve(c);
                self.unique(format!("EDGE_CURVE('',#{},#{},#{g},.T.)", v[0], v[1]))
            })
            .collect();
        let o: Vec<usize> = order
            .iter()
            .map(|&(i, f)| self.unique(format!("ORIENTED_EDGE('',*,*,#{},{})", edges[i], flag(f))))
            .collect();
        refs(o)
    }
}

/// Point of a rounding between two surfaces.
fn between(s: &Surface, u: f64, v: f64) -> V3 {
    let (g, l) = (s.pair.as_ref().unwrap(), s.field.as_ref().unwrap().eval(u, v).0);
    g.point(s, [u, v], l)
}

/// Derivative by finite differences.
fn diff(g: &dyn Fn(f64) -> V3, x: f64, h: f64) -> V3 {
    (g(x + h) * 8.0 - g(x - h) * 8.0 - g(x + 2.0 * h) + g(x - 2.0 * h)) / (12.0 * h)
}

/// Face name with the characteristic dimensions.
pub fn describe(s: &Surface) -> String {
    let f = |x: f64| {
        let d = (4 - x.abs().max(1e-9).log10().floor() as i32).clamp(0, 9) as usize;
        let t = format!("{x:.d$}");
        if t.contains('.') {
            t.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            t
        }
    };
    let [a, b, c] = s.s;
    match s.kind {
        Plane => String::new(),
        Cylinder | Sphere => format!("{} R{}", s.kind.name(), f(a)),
        Cone => format!("cone {}deg", f(2.0 * b.to_degrees())),
        Torus => format!("torus R{} r{}", f(a), f(b)),
        EllipticCylinder => format!("elliptic cylinder {}x{}", f(a), f(b)),
        Ellipsoid => format!("ellipsoid {}x{}x{}", f(a), f(b), f(c)),
        Helical => format!("helical lead {}", f(2.0 * PI / a)),
        _ => s.kind.name().into(),
    }
}

/// Extent of a surface.
pub struct Span {
    /// Range along the local z axis.
    z: [f64; 2],
    /// Range of the angle, for helical surfaces that leave a gap.
    turn: Option<[f64; 2]>,
    /// Range of the height after turning back to the first angle.
    pitch: [f64; 2],
}

impl Span {
    pub fn new(s: &Surface, points: &[V3], tol: f64) -> Span {
        let wide = |r: [f64; 2]| {
            let pad = 0.02 * (r[1] - r[0]) + 5.0 * tol;
            [r[0] - pad, r[1] + pad]
        };
        let none = [f64::INFINITY, f64::NEG_INFINITY];
        let grow = |r: [f64; 2], x: f64| [r[0].min(x), r[1].max(x)];
        let local: Vec<V3> = points.iter().map(|&p| s.local(p)).collect();
        let mut out = Span { z: wide(local.iter().fold(none, |r, q| grow(r, q[2]))), turn: None, pitch: none };
        if s.kind != Helical || local.is_empty() || !s.profile.as_ref().is_some_and(|p| p.closed) {
            return out;
        }
        let mut angle: Vec<f64> = local.iter().map(|q| q[1].atan2(q[0])).collect();
        angle.sort_by(f64::total_cmp);
        angle.push(angle[0] + 2.0 * PI);
        let gap = (1..angle.len()).max_by(|&a, &b| (angle[a] - angle[a - 1]).total_cmp(&(angle[b] - angle[b - 1]))).unwrap();
        let width = angle[gap] - angle[gap - 1];
        if width < 0.3 {
            return out;
        }
        let pad = 0.1 * width;
        let turn = [angle[gap] - pad, angle[gap - 1] + 2.0 * PI + pad];
        out.pitch = wide(local.iter().fold(none, |r, q| {
            let a = (q[1].atan2(q[0]) - turn[0]).rem_euclid(2.0 * PI);
            grow(r, q[2] - a / s.s[0])
        }));
        out.turn = Some(turn);
        out
    }
}

/// Line (radius, height) in which a helical surface cuts the half plane at the
/// angle `turn[0]`, repeated over the heights `pitch`.
///
/// A narrow strip of a thread would cross the seam of the closed cross section
/// once per turn; along this line it does not.
fn meridian(s: &Surface, turn: [f64; 2], pitch: [f64; 2]) -> Option<Spline<2>> {
    let w = s.s[0];
    let nodes = crate::pattern::meridian(s, turn[0])?.nodes;
    let (first, last) = (nodes[0], nodes[nodes.len() - 1]);
    let (rise, du) = (last.p[1] - first.p[1], last.u - first.u);
    // the section has to run around the axis once
    if ((rise * w).abs() - 2.0 * PI).abs() > 1e-3 {
        return None;
    }
    let low = nodes.iter().map(|n| n.p[1]).fold(f64::INFINITY, f64::min);
    let high = nodes.iter().map(|n| n.p[1]).fold(f64::NEG_INFINITY, f64::max);
    let from = ((pitch[0] - high) / rise.abs()).floor() as i64;
    let to = ((pitch[1] - low) / rise.abs()).ceil() as i64;
    let mut out: Vec<Node<2>> = Vec::new();
    for j in 0..=(to - from) {
        let turns = if rise > 0.0 { from + j } else { to - j } as f64;
        let turns = turns * rise.signum();
        for n in &nodes[usize::from(j > 0)..] {
            out.push(Node { p: [n.p[0], n.p[1] + turns * rise], t: n.t, u: n.u + j as f64 * du });
        }
    }
    // cut what lies beyond the face on both ends
    let beyond = |n: &Node<2>| n.p[1] < pitch[0] || n.p[1] > pitch[1];
    let a = out.iter().position(|n| !beyond(n))?.saturating_sub(1);
    let b = (out.iter().rposition(|n| !beyond(n))? + 1).min(out.len() - 1);
    Some(Spline { nodes: out[a..=b].to_vec(), closed: false })
}

/// Returns the complete STEP file.  `spans` holds the extent of every
/// surface, `time` the ISO time stamp for the header.
pub fn write(
    brep: &Brep,
    surf: &[Surface],
    m: &Mesh,
    extra: &[Extra],
    tol: f64,
    name: &str,
    spans: &[Span],
    time: &str,
) -> String {
    let mut w = Writer { lines: Vec::new(), known: HashMap::new(), tol };
    let mut vertex: Vec<usize> = vec![0; brep.vertices.len()];
    let mut edge: Vec<usize> = vec![0; brep.edges.len()];
    let mut shells: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut shell_of: HashMap<u32, usize> = HashMap::new();
    for f in &brep.faces {
        let s = &surf[f.surface];
        let mut bounds = Vec::new();
        let mut outer = (0, -1.0);
        for lp in &f.loops {
            let mut ids = Vec::with_capacity(lp.len());
            let (mut lo, mut hi) = (V3([f64::INFINITY; 3]), V3([f64::NEG_INFINITY; 3]));
            for &(e, fwd) in lp {
                let ed = &brep.edges[e];
                if edge[e] == 0 {
                    for v in ed.ends {
                        if vertex[v] == 0 {
                            let p = w.point(brep.vertices[v]);
                            vertex[v] = w.unique(format!("VERTEX_POINT('',#{p})"));
                        }
                    }
                    let c = w.curve(&ed.curve);
                    let [a, b] = ed.ends.map(|v| vertex[v]);
                    edge[e] = w.unique(format!("EDGE_CURVE('',#{a},#{b},#{c},.T.)"));
                }
                for q in [0.0, 0.33, 0.66] {
                    lo = lo.min(ed.curve.at(q));
                    hi = hi.max(ed.curve.at(q));
                }
                ids.push(w.unique(format!("ORIENTED_EDGE('',*,*,#{},{})", edge[e], flag(fwd))));
            }
            if (hi - lo).norm() > outer.1 {
                outer = (bounds.len(), (hi - lo).norm());
            }
            bounds.push(refs(ids));
        }
        if bounds.is_empty() && matches!(s.kind, Sphere | Torus | Ellipsoid) {
            bounds.push(w.seam(s));
        }
        let fb: Vec<usize> = bounds
            .into_iter()
            .enumerate()
            .map(|(i, b)| {
                let l = w.unique(format!("EDGE_LOOP('',{b})"));
                let kind = if s.kind == Plane && i == outer.0 { "FACE_OUTER_BOUND" } else { "FACE_BOUND" };
                w.unique(format!("{kind}('',#{l},.T.)"))
            })
            .collect();
        let g = w.surface(s, &spans[f.surface]);
        // the parameters of a blend are swapped, which turns its normal
        let same = (s.sign > 0.0) != (s.kind == Blend);
        let id = w.unique(format!("ADVANCED_FACE({},{},#{g},{})", text(&describe(s)), refs(fb), flag(same)));
        let k = *shell_of.entry(f.body).or_insert_with(|| {
            shells.push((f.body, Vec::new()));
            shells.len() - 1
        });
        shells[k].1.push(id);
    }

    // solids, cavities and open shells
    let mut tris: HashMap<u32, (Vec<[u32; 3]>, bool)> = HashMap::new();
    for (i, t) in m.t.iter().enumerate() {
        let e = tris.entry(m.body[i]).or_insert((Vec::new(), true));
        e.0.push(*t);
        e.1 &= m.adj[i].iter().all(|&j| j != NONE);
    }
    let (mut solids, mut voids, mut open) = (Vec::new(), Vec::new(), Vec::new());
    for (b, faces) in shells {
        let (t, closed) = &tris[&b];
        if *closed {
            let v = volume(&m.v, t, m.v[t[0][0] as usize]);
            if v > 0.0 { &mut solids } else { &mut voids }.push((faces, t, v.abs()));
        } else {
            open.push(w.unique(format!("OPEN_SHELL('',{})", refs(faces))));
        }
    }
    let mut holes: Vec<Vec<usize>> = vec![Vec::new(); solids.len()];
    for (faces, t, _) in voids {
        let p = m.v[t[0][0] as usize];
        let owner = (0..solids.len())
            .filter(|&i| inside(p, &m.v, solids[i].1))
            .min_by(|&a, &b| solids[a].2.total_cmp(&solids[b].2));
        if let Some(o) = owner {
            let s = w.unique(format!("CLOSED_SHELL('',{})", refs(faces)));
            holes[o].push(w.unique(format!("ORIENTED_CLOSED_SHELL('',*,#{s},.T.)")));
        }
    }
    let label = text(name);
    let mut items = Vec::new();
    for ((faces, _, _), h) in solids.into_iter().zip(holes) {
        let o = w.unique(format!("CLOSED_SHELL('',{})", refs(faces)));
        items.push(if h.is_empty() {
            w.unique(format!("MANIFOLD_SOLID_BREP({label},#{o})"))
        } else {
            w.unique(format!("BREP_WITH_VOIDS({label},#{o},{})", refs(h)))
        });
    }

    // units and product structure
    let mm = w.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))".into());
    let rad = w.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))".into());
    let ster = w.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())".into());
    let unc = w.add(format!(
        "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({}),#{mm},'distance_accuracy_value','')",
        real(tol)
    ));
    let ctx = w.add(format!(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))\
         GLOBAL_UNIT_ASSIGNED_CONTEXT((#{mm},#{rad},#{ster}))REPRESENTATION_CONTEXT('',''))"
    ));
    let origin = w.placement(V3::ZERO, V3::Z, v3(1.0, 0.0, 0.0));
    let app = w.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')".into());
    w.add(format!("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app})"));
    let pc = w.add(format!("PRODUCT_CONTEXT('',#{app},'mechanical')"));
    let prod = w.add(format!("PRODUCT({label},{label},'',(#{pc}))"));
    w.add(format!("PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))"));
    let form = w.add(format!("PRODUCT_DEFINITION_FORMATION('','',#{prod})"));
    let pdc = w.add(format!("PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')"));
    let pd = w.add(format!("PRODUCT_DEFINITION('design','',#{form},#{pdc})"));
    let pds = w.add(format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"));

    let mut reps = Vec::new();
    if !items.is_empty() {
        items.insert(0, origin);
        reps.push(w.add(format!("ADVANCED_BREP_SHAPE_REPRESENTATION('',{},#{ctx})", refs(items))));
    }
    if !open.is_empty() {
        let s = w.add(format!("SHELL_BASED_SURFACE_MODEL({label},{})", refs(open)));
        reps.push(w.add(format!("MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#{origin},#{s}),#{ctx})")));
    }
    if !extra.is_empty() {
        let ids: Vec<usize> = extra
            .iter()
            .map(|e| match e {
                Extra::Point { label, p } => w.unique(format!("CARTESIAN_POINT({},({}))", text(label), reals(&p.0))),
                Extra::Curve { label, c } => {
                    let (a, b) = (c.nodes[0].u, c.nodes[c.nodes.len() - 1].u);
                    let g = w.spline(c);
                    w.trimmed(label, g, [a, b])
                }
                Extra::Circle { label, c, z, x, r } => {
                    let g = w.conic(*c, *x, *z, *r, *r);
                    w.trimmed(label, g, [0.0, 2.0 * PI])
                }
                Extra::Axis { label, a, b } => {
                    let (l, pa, pb) = (w.line(*a, *b), w.point(*a), w.point(*b));
                    w.unique(format!(
                        "TRIMMED_CURVE({},#{l},(#{pa},PARAMETER_VALUE(0.)),(#{pb},PARAMETER_VALUE({})),.T.,.PARAMETER.)",
                        text(label),
                        real((*b - *a).norm())
                    ))
                }
            })
            .collect();
        let g = w.add(format!("GEOMETRIC_CURVE_SET('construction geometry',{})", refs(ids)));
        reps.push(w.add(format!(
            "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION('construction geometry',(#{origin},#{g}),#{ctx})"
        )));
    }
    let main = if reps.len() == 1 {
        reps[0]
    } else {
        let r = w.add(format!("SHAPE_REPRESENTATION({label},(#{origin}),#{ctx})"));
        for x in reps {
            w.add(format!("SHAPE_REPRESENTATION_RELATIONSHIP('','',#{r},#{x})"));
        }
        r
    };
    w.add(format!("SHAPE_DEFINITION_REPRESENTATION(#{pds},#{main})"));

    let mut out = format!(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('reverse engineered from STL'),'2;1');\n\
         FILE_NAME({label},'{time}',(''),(''),'stl2step {}','stl2step','');\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));\nENDSEC;\nDATA;\n",
        env!("CARGO_PKG_VERSION")
    );
    for (i, l) in w.lines.iter().enumerate() {
        writeln!(out, "#{}={l};", i + 1).unwrap();
    }
    out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    out
}
