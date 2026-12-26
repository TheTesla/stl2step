//! Surface models: signed distance, normal, initial guess and fitting.

use crate::linalg::{solve, v3, Sym3, V3};
use crate::pair::Pair;
use crate::spline::Spline;
use std::sync::Arc;

/// Surface kinds from special to general; the order is the priority.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum Kind {
    Plane,
    Cylinder,
    Cone,
    Sphere,
    Torus,
    EllipticCylinder,
    Ellipsoid,
    Extrusion,
    Revolution,
    Helical,
    Blend,
    Freeform,
}

pub use Kind::*;

impl Kind {
    pub const ALL: [Kind; 12] = [
        Plane, Cylinder, Cone, Sphere, Torus, EllipticCylinder, Ellipsoid, Extrusion, Revolution, Helical,
        Blend, Freeform,
    ];

    pub fn name(self) -> &'static str {
        [
            "plane", "cylinder", "cone", "sphere", "torus", "elliptic cylinder", "ellipsoid", "extrusion",
            "revolution", "helical", "blend", "freeform",
        ][self as usize]
    }

    /// Number of shape parameters.
    pub fn shapes(self) -> usize {
        [0, 1, 2, 1, 2, 2, 3, 0, 0, 1, 0, 0][self as usize]
    }
}

/// Uniform bicubic B-spline height field over the local x/y plane.
#[derive(Clone, Debug)]
pub struct HeightField {
    /// Control heights, row major, `(cells + 3)` in both directions.
    pub net: Vec<f64>,
    pub cells: [usize; 2],
    pub origin: [f64; 2],
    pub step: [f64; 2],
    /// The first direction is an angle all around; the last three rows repeat
    /// the first ones.
    pub closed: bool,
    /// Number of equal parts one after the other along the first direction.
    pub repeat: usize,
}

/// Weights of the uniform cubic B-spline.
#[inline]
pub fn cubic(s: f64) -> [f64; 4] {
    let r = 1.0 - s;
    [
        r * r * r / 6.0,
        (3.0 * s * s * s - 6.0 * s * s + 4.0) / 6.0,
        (-3.0 * s * s * s + 3.0 * s * s + 3.0 * s + 1.0) / 6.0,
        s * s * s / 6.0,
    ]
}

#[inline]
fn dcubic(s: f64) -> [f64; 4] {
    let r = 1.0 - s;
    [-r * r / 2.0, (3.0 * s * s - 4.0 * s) / 2.0, (-3.0 * s * s + 2.0 * s + 1.0) / 2.0, s * s / 2.0]
}

impl HeightField {
    /// Adds cells until `[lo, hi]` is covered.  The new cells continue the
    /// polynomials at the border, so the surface itself does not change.
    pub fn cover(&mut self, lo: [f64; 2], hi: [f64; 2]) {
        const MAX: f64 = 8.0;
        for k in usize::from(self.closed)..2 {
            let end = self.origin[k] + self.step[k] * self.cells[k] as f64;
            let before = ((self.origin[k] - lo[k]) / self.step[k]).ceil().clamp(0.0, MAX) as usize;
            let after = ((hi[k] - end) / self.step[k]).ceil().clamp(0.0, MAX) as usize;
            if before + after == 0 {
                continue;
            }
            let (n, other) = (self.cells[k] + 3, self.cells[1 - k] + 3);
            let len = n + before + after;
            let place = |i: usize, o: usize, row: usize| if k == 0 { i * row + o } else { o * row + i };
            let (old_row, new_row) = if k == 0 { (other, other) } else { (n, len) };
            let mut net = vec![0.0; len * other];
            for o in 0..other {
                let mut c = vec![0.0; len];
                (0..n).for_each(|i| c[before + i] = self.net[place(i, o, old_row)]);
                // vanishing fourth differences
                for i in (0..before).rev() {
                    c[i] = 4.0 * c[i + 1] - 6.0 * c[i + 2] + 4.0 * c[i + 3] - c[i + 4];
                }
                for i in before + n..len {
                    c[i] = 4.0 * c[i - 1] - 6.0 * c[i - 2] + 4.0 * c[i - 3] - c[i - 4];
                }
                (0..len).for_each(|i| net[place(i, o, new_row)] = c[i]);
            }
            self.net = net;
            self.origin[k] -= before as f64 * self.step[k];
            self.cells[k] += before + after;
        }
    }

    /// Cell and local parameter along direction `k`.
    #[inline]
    pub fn locate(&self, k: usize, x: f64) -> (usize, f64) {
        let mut a = (x - self.origin[k]) / self.step[k];
        if self.closed && k == 0 {
            a = a.rem_euclid(self.cells[0] as f64);
        }
        let i = (a.floor().max(0.0) as usize).min(self.cells[k] - 1);
        (i, a - i as f64)
    }

    /// Value and first derivatives.
    pub fn eval(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let ((i, s), (j, t)) = (self.locate(0, x), self.locate(1, y));
        let (wu, du, wv, dv) = (cubic(s), dcubic(s), cubic(t), dcubic(t));
        let row = self.cells[1] + 3;
        let (mut f, mut fx, mut fy) = (0.0, 0.0, 0.0);
        for p in 0..4 {
            for q in 0..4 {
                let c = self.net[(i + p) * row + j + q];
                f += wu[p] * wv[q] * c;
                fx += du[p] * wv[q] * c;
                fy += wu[p] * dv[q] * c;
            }
        }
        (f, fx / self.step[0], fy / self.step[1])
    }
}

/// Angle of a direction, relative to `mid`.
#[inline]
fn around(e: f64, z: f64, mid: f64) -> f64 {
    let (sn, cs) = mid.sin_cos();
    (z * cs - e * sn).atan2(e * cs + z * sn)
}

/// One surface: local frame, shape parameters and optional splines.
///
/// Shape parameters: cylinder and sphere radius; cone radius at `c` and half
/// angle (radius grows along +z); torus radii; semi axes; for helical
/// surfaces the rotation per unit of z; for blends the mean radius of the spine
/// and the mean angle around it.
#[derive(Clone, Debug)]
pub struct Surface {
    pub kind: Kind,
    pub c: V3,
    pub x: V3,
    pub y: V3,
    pub z: V3,
    pub s: [f64; 3],
    /// +1 if the outward side of the mesh agrees with the natural normal.
    pub sign: f64,
    /// Profile of extrusions (x/y), helicoids (x/y) and revolutions (rho/z);
    /// for blends the spine: radius and height, added to the mean ones, over the
    /// angle around the axis.
    pub profile: Option<Arc<Spline<2>>>,
    pub field: Option<Arc<HeightField>>,
    /// Surfaces beside a blend that take the place of the spine.  Then the
    /// parameters are the radius and the mean angle between them.
    pub pair: Option<Arc<Pair>>,
    /// How far the vertices of the mesh are off, if that is more than the
    /// tolerance.
    pub slack: f64,
}

const TINY: f64 = 1e-300;

impl Surface {
    pub fn new(kind: Kind, c: V3, z: V3) -> Surface {
        let mut s = Surface {
            kind, c, x: V3::ZERO, y: V3::ZERO, z: V3::Z, s: [0.0; 3], sign: 1.0, profile: None, field: None,
            pair: None, slack: 0.0,
        };
        s.set_axis(z);
        s
    }

    /// Sets the z axis; x and y become arbitrary perpendicular axes.
    pub fn set_axis(&mut self, z: V3) {
        self.z = z.unit();
        self.x = self.z.perpendicular();
        self.y = self.z.cross(self.x);
    }

    #[inline]
    pub fn local(&self, p: V3) -> V3 {
        let d = p - self.c;
        v3(d.dot(self.x), d.dot(self.y), d.dot(self.z))
    }

    #[inline]
    pub fn world(&self, q: V3) -> V3 {
        self.c + self.x * q[0] + self.y * q[1] + self.z * q[2]
    }

    /// Arguments of the height field.
    pub fn params(&self, p: V3) -> [f64; 2] {
        if let Some(g) = &self.pair {
            let q = g.coordinates(self, p);
            return [q[0], q[1]];
        }
        let q = self.local(p);
        if self.kind == Blend {
            let u = q[1].atan2(q[0]);
            let c = self.spine(u).0;
            [u, around(q[0].hypot(q[1]) - c[0], q[2] - c[1], self.s[1])]
        } else {
            [q[0], q[1]]
        }
    }

    /// Radius and height of the spine of a blend at an angle, with derivatives.
    #[inline]
    pub fn spine(&self, u: f64) -> ([f64; 2], [f64; 2]) {
        match &self.profile {
            Some(c) => {
                let (p, t) = c.value(u);
                ([self.s[0] + p[0], p[1]], t)
            }
            None => ([self.s[0], 0.0], [0.0; 2]),
        }
    }

    /// Distance and normal in local coordinates.  Exact except for the
    /// elliptic, helical and freeform kinds, which use `F / |grad F|`.
    #[inline]
    fn local_eval(&self, q: V3) -> (f64, V3) {
        let [x, y, z] = q.0;
        let [a, b, c] = self.s;
        match self.kind {
            Plane => (z, V3::Z),
            Cylinder => {
                let r = (x * x + y * y).sqrt() + TINY;
                (r - a, v3(x / r, y / r, 0.0))
            }
            Cone => {
                let r = (x * x + y * y).sqrt() + TINY;
                let (sn, cs) = b.sin_cos();
                ((r - a) * cs - z * sn, v3(x / r * cs, y / r * cs, -sn))
            }
            Sphere => {
                let r = q.norm() + TINY;
                (r - a, q / r)
            }
            Torus => {
                let r = (x * x + y * y).sqrt() + TINY;
                let e = r - a;
                let d = (e * e + z * z).sqrt() + TINY;
                (d - b, v3(x / r * e / d, y / r * e / d, z / d))
            }
            EllipticCylinder | Ellipsoid => {
                let ic = if self.kind == Ellipsoid { 1.0 / (c * c) } else { 0.0 };
                let g = v3(x / (a * a), y / (b * b), z * ic);
                let l = g.norm() + TINY;
                (0.5 * (q.dot(g) - 1.0) / l, g / l)
            }
            Extrusion => {
                let (d, u, v) = self.profile.as_ref().unwrap().distance(x, y);
                (d, v3(u, v, 0.0))
            }
            Revolution => {
                let r = (x * x + y * y).sqrt() + TINY;
                let (d, u, v) = self.profile.as_ref().unwrap().distance(r, z);
                (d, v3(u * x / r, u * y / r, v))
            }
            Helical => {
                let (sn, cs) = (a * z).sin_cos();
                let (qx, qy) = (cs * x + sn * y, cs * y - sn * x);
                let (d, u, v) = self.profile.as_ref().unwrap().distance(qx, qy);
                let w = a * (u * qy - v * qx);
                let g = (1.0 + w * w).sqrt();
                (d / g, v3((cs * u - sn * v) / g, (sn * u + cs * v) / g, w / g))
            }
            Blend => {
                let r = (x * x + y * y).sqrt() + TINY;
                let u = y.atan2(x);
                let (c, dc) = self.spine(u);
                let (e, z) = (r - c[0], z - c[1]);
                let l = (e * e + z * z).sqrt() + TINY;
                let (f, fu, fv) = self.field.as_ref().unwrap().eval(u, around(e, z, b));
                // the spine moves below the point while the angle changes
                let shift = (e * dc[0] + z * dc[1]) / l + fv * (z * dc[0] - e * dc[1]) / (l * l);
                let (gu, gv) = ((fu + shift) / r, fv / l);
                let g = (1.0 + gu * gu + gv * gv).sqrt();
                // across the axis, along it and around it
                let (o, h) = ((e / l + gv * z / l) / g, (z / l - gv * e / l) / g);
                let t = -gu / g;
                ((l - f) / g, v3(o * x / r - t * y / r, o * y / r + t * x / r, h))
            }
            Freeform => {
                let (f, fx, fy) = self.field.as_ref().unwrap().eval(x, y);
                let g = (1.0 + fx * fx + fy * fy).sqrt();
                ((z - f) / g, v3(-fx / g, -fy / g, 1.0 / g))
            }
        }
    }

    /// Signed distance and unit normal (natural side) at a point.
    #[inline]
    pub fn eval(&self, p: V3) -> (f64, V3) {
        if let Some(g) = &self.pair {
            return g.eval(self, p);
        }
        let (d, n) = self.local_eval(self.local(p));
        (d, self.x * n[0] + self.y * n[1] + self.z * n[2])
    }

    #[inline]
    pub fn dist(&self, p: V3) -> f64 {
        self.eval(p).0.abs()
    }

    /// Largest distance of the points; NaN counts as infinite.
    pub fn max_dist(&self, pts: &[V3]) -> f64 {
        let mut w = 0.0;
        for &p in pts {
            let d = self.dist(p);
            if !(d <= w) {
                w = if d.is_nan() { f64::INFINITY } else { d };
            }
        }
        w
    }

    pub fn curved(&self) -> bool {
        self.kind != Plane
    }

    /// Sanity limits for the parameters.
    pub fn valid(&self, size: f64) -> bool {
        let fin = self.c.is_finite() && self.z.is_finite() && self.s.iter().all(|x| x.is_finite());
        let (lim, lo) = (20.0 * size, 1e-7 * size);
        let [a, b, _] = self.s;
        fin && match self.kind {
            Plane => true,
            Cone => (0.005..1.565).contains(&b.abs()) && a.abs() < lim,
            Torus => lo < b && b < a && a < lim,
            // extremely long ellipsoids imitate other surfaces
            Ellipsoid | EllipticCylinder => {
                self.s[..self.kind.shapes()].iter().all(|&s| lo < s && s < 2.0 * size)
            }
            k => self.s[..k.shapes()].iter().all(|&s| lo < s && s < lim),
        }
    }

    fn cost(&self, pts: &[V3]) -> f64 {
        pts.iter().map(|&p| self.eval(p).0.powi(2)).sum()
    }

    /// Rigid motion (translation, rotation vector) plus shape increments.
    pub fn moved(&self, d: &[f64], size: f64) -> Surface {
        let mut o = self.clone();
        o.c += v3(d[0], d[1], d[2]) * size;
        let w = v3(d[3], d[4], d[5]);
        let l = w.norm();
        if l > 0.0 {
            let u = w / l;
            let (s, c) = l.min(0.5).sin_cos();
            let rot = |v: V3| v * c + u.cross(v) * s + u * (u.dot(v) * (1.0 - c));
            o.z = rot(self.z).unit();
            let y = rot(self.y);
            o.y = (y - o.z * y.dot(o.z)).unit();
            o.x = o.y.cross(o.z);
        }
        for k in 0..self.kind.shapes() {
            let angle = (self.kind == Cone && k == 1) || self.kind == Helical;
            o.s[k] += d[6 + k] * if angle { 1.0 } else { size };
        }
        o
    }

    /// Derivatives of the distance with respect to the increments of
    /// [`Surface::moved`].
    pub fn gradient(&self, p: V3, size: f64) -> (f64, [f64; 9]) {
        let q = self.local(p);
        let (d, l) = self.local_eval(q);
        let n = self.x * l[0] + self.y * l[1] + self.z * l[2];
        let t = (p - self.c).cross(n);
        let mut r = [0.0; 9];
        for k in 0..3 {
            r[k] = -n[k] * size;
            r[3 + k] = -t[k];
        }
        let [a, b, c] = self.s;
        match self.kind {
            Cylinder | Sphere => r[6] = -size,
            Cone => {
                let (sn, cs) = b.sin_cos();
                r[6] = -cs * size;
                r[7] = -((q[0] * q[0] + q[1] * q[1]).sqrt() - a) * sn - q[2] * cs;
            }
            Torus => {
                let e = (q[0] * q[0] + q[1] * q[1]).sqrt() - a;
                r[6] = -e / ((e * e + q[2] * q[2]).sqrt() + TINY) * size;
                r[7] = -size;
            }
            EllipticCylinder | Ellipsoid => {
                r[6] = -l[0] * q[0] / a * size;
                r[7] = -l[1] * q[1] / b * size;
                if self.kind == Ellipsoid {
                    r[8] = -l[2] * q[2] / c * size;
                }
            }
            Helical => r[6] = q[2] * (l[0] * q[1] - l[1] * q[0]),
            _ => {}
        }
        (d, r)
    }

    /// Levenberg-Marquardt fit of all closed form parameters.  Gives up early
    /// if the points stay far (compared to `tol`) from the surface.
    pub fn refine(mut self, pts: &[V3], size: f64, max_iter: usize, tol: f64) -> Surface {
        let n = 6 + self.kind.shapes();
        let mut lam = 1e-4;
        let mut cost = self.cost(pts);
        let floor = pts.len() as f64 * (1e-14 * size).powi(2);
        let hopeless = pts.len() as f64 * tol * tol;
        for it in 0..max_iter {
            if !(cost > floor) || !cost.is_finite() {
                break;
            }
            let mut a = [0.0; 81];
            let mut b = [0.0; 9];
            for &p in pts {
                let (d, r) = self.gradient(p, size);
                for i in 0..n {
                    b[i] -= r[i] * d;
                    for j in i..n {
                        a[i * n + j] += r[i] * r[j];
                    }
                }
            }
            let mut tr = 0.0;
            for i in 0..n {
                tr += a[i * n + i];
                for j in 0..i {
                    a[i * n + j] = a[j * n + i];
                }
            }
            let mut better = None;
            for _ in 0..8 {
                let mut m = a;
                for i in 0..n {
                    m[i * n + i] += lam * a[i * n + i] + 1e-13 * tr + TINY;
                }
                let mut d = b;
                if solve(&mut m[..n * n], &mut d[..n]) {
                    let s = self.moved(&d, size);
                    let c = s.cost(pts);
                    if c < cost {
                        better = Some((s, c));
                        break;
                    }
                }
                lam = f64::max(lam * 8.0, 1e-9);
            }
            let Some((s, c)) = better else { break };
            let stop = c > cost * (1.0 - 1e-6) || (it >= 2 && c > hopeless && c > 0.3 * cost);
            self = s;
            cost = c;
            lam *= 0.05;
            if stop {
                break;
            }
        }
        if self.kind == Cone && self.s[1] < 0.0 {
            self.s[1] = -self.s[1];
            self.y = -self.y;
            self.z = -self.z;
        }
        self
    }

    /// Initial guess from vertices and triangle centroids/normals.
    pub fn initial(kind: Kind, pts: &[V3], cen: &[V3], nrm: &[V3], variant: usize) -> Option<Surface> {
        let s = match kind {
            Plane => plane(pts),
            Sphere => sphere(pts)?,
            Ellipsoid => ellipsoid(pts)?,
            Torus => {
                let (p, d, _) = motion_axis(cen, nrm, variant)?;
                let mut s = Surface::new(kind, p, d);
                let q: Vec<[f64; 2]> = pts
                    .iter()
                    .map(|&p| {
                        let q = s.local(p);
                        [q[0].hypot(q[1]), q[2]]
                    })
                    .collect();
                let (r0, z0, r) = circle2d(&q)?;
                s.c += s.z * z0;
                s.s = [r0, r, 0.0];
                s
            }
            Cylinder | Cone | EllipticCylinder => {
                let mean = nrm.iter().fold(V3::ZERO, |a, &b| a + b) / nrm.len() as f64;
                let mut cov = Sym3::default();
                nrm.iter().for_each(|&n| cov.add(n - mean, 1.0));
                let c = pts.iter().fold(V3::ZERO, |a, &b| a + b) / pts.len() as f64;
                let mut s = Surface::new(kind, c, cov.eigen().1[0]);
                let q: Vec<V3> = pts.iter().map(|&p| s.local(p)).collect();
                let flat: Vec<[f64; 2]> = q.iter().map(|q| [q[0], q[1]]).collect();
                match kind {
                    Cylinder => {
                        let (x, y, r) = circle2d(&flat)?;
                        s.c = s.world(v3(x, y, 0.0));
                        s.s[0] = r;
                    }
                    EllipticCylinder => {
                        let (x, y, a, b, ang) = ellipse2d(&flat)?;
                        s.c = s.world(v3(x, y, 0.0));
                        let (sn, cs) = ang.sin_cos();
                        (s.x, s.y) = (s.x * cs + s.y * sn, s.y * cs - s.x * sn);
                        s.s = [a, b, 0.0];
                    }
                    _ => {
                        // projected normal lines of a cone all meet in the axis
                        let (mut a, mut b) = ([0.0; 4], [0.0; 2]);
                        for (&p, &n) in cen.iter().zip(nrm) {
                            let p = s.local(p);
                            let (u, v) = (n.dot(s.x), n.dot(s.y));
                            let o = u * p[1] - v * p[0];
                            a[0] += v * v;
                            a[1] -= u * v;
                            a[3] += u * u;
                            b[0] -= v * o;
                            b[1] += u * o;
                        }
                        a[2] = a[1];
                        if !solve(&mut a, &mut b) {
                            return None;
                        }
                        let k = q.len() as f64;
                        let rho: Vec<f64> = q.iter().map(|q| (q[0] - b[0]).hypot(q[1] - b[1])).collect();
                        let mr = rho.iter().sum::<f64>() / k;
                        let mz = q.iter().map(|q| q[2]).sum::<f64>() / k;
                        let sxx: f64 = q.iter().map(|q| (q[2] - mz).powi(2)).sum();
                        let sxy: f64 = q.iter().zip(&rho).map(|(q, r)| (q[2] - mz) * (r - mr)).sum();
                        let slope = sxy / (sxx + TINY);
                        s.c = s.world(v3(b[0], b[1], 0.0));
                        s.s = [mr - slope * mz, slope.atan(), 0.0];
                    }
                }
                s
            }
            _ => return None,
        };
        s.s.iter().all(|x| x.is_finite()).then_some(s)
    }
}

/// Total least squares plane.
pub fn plane(pts: &[V3]) -> Surface {
    let c = pts.iter().fold(V3::ZERO, |a, &b| a + b) / pts.len() as f64;
    let mut cov = Sym3::default();
    pts.iter().for_each(|&p| cov.add(p - c, 1.0));
    Surface::new(Plane, c, cov.eigen().1[0])
}

/// Algebraic circle fit: centre x, y and radius.
pub fn circle2d(q: &[[f64; 2]]) -> Option<(f64, f64, f64)> {
    let (mx, my, s) = scale2(q);
    let (mut a, mut b) = ([0.0; 9], [0.0; 3]);
    for p in q {
        let r = [(p[0] - mx) / s, (p[1] - my) / s, 1.0];
        let f = r[0] * r[0] + r[1] * r[1];
        accumulate(&mut a, &mut b, &r, f);
    }
    solve(&mut a, &mut b).then(|| {
        let (u, v) = (0.5 * b[0], 0.5 * b[1]);
        (mx + u * s, my + v * s, (b[2] + u * u + v * v).max(0.0).sqrt() * s)
    })
}

fn scale2(q: &[[f64; 2]]) -> (f64, f64, f64) {
    let n = q.len() as f64;
    let mx = q.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = q.iter().map(|p| p[1]).sum::<f64>() / n;
    let s = q.iter().map(|p| (p[0] - mx).powi(2) + (p[1] - my).powi(2)).sum::<f64>();
    (mx, my, (s / n).sqrt() + TINY)
}

fn accumulate(a: &mut [f64], b: &mut [f64], r: &[f64], f: f64) {
    let n = r.len();
    for i in 0..n {
        b[i] += r[i] * f;
        for j in 0..n {
            a[i * n + j] += r[i] * r[j];
        }
    }
}

/// Algebraic ellipse fit: centre, semi axes a >= b, direction of a.
pub fn ellipse2d(q: &[[f64; 2]]) -> Option<(f64, f64, f64, f64, f64)> {
    let (mx, my, s) = scale2(q);
    let (mut a, mut b) = ([0.0; 25], [0.0; 5]);
    for p in q {
        let (u, v) = ((p[0] - mx) / s, (p[1] - my) / s);
        // conic with unit trace
        let r = [0.5 * (u * u - v * v), u * v, u, v, 1.0];
        accumulate(&mut a, &mut b, &r, -0.5 * (u * u + v * v));
    }
    if !solve(&mut a, &mut b) {
        return None;
    }
    let (ca, cc, cb) = (0.5 * (1.0 + b[0]), 0.5 * (1.0 - b[0]), b[1]);
    let det = 4.0 * ca * cc - cb * cb;
    if !(det > 1e-9) {
        return None;
    }
    let cx = (cb * b[3] - 2.0 * cc * b[2]) / det;
    let cy = (cb * b[2] - 2.0 * ca * b[3]) / det;
    let f = b[4] + 0.5 * (b[2] * cx + b[3] * cy);
    let w = ((ca - cc).powi(2) + cb * cb).sqrt();
    let (l1, l2) = (0.5 * (ca + cc - w), 0.5 * (ca + cc + w));
    (l1 > 0.0 && f < 0.0).then(|| {
        (mx + cx * s, my + cy * s, (-f / l1).sqrt() * s, (-f / l2).sqrt() * s, 0.5 * (-cb).atan2(cc - ca))
    })
}

fn scale3(pts: &[V3]) -> (V3, f64) {
    let c = pts.iter().fold(V3::ZERO, |a, &b| a + b) / pts.len() as f64;
    let s = pts.iter().map(|&p| (p - c).norm2()).sum::<f64>() / pts.len() as f64;
    (c, s.sqrt() + TINY)
}

fn sphere(pts: &[V3]) -> Option<Surface> {
    let (c, s) = scale3(pts);
    let (mut a, mut b) = ([0.0; 16], [0.0; 4]);
    for &p in pts {
        let q = (p - c) / s;
        accumulate(&mut a, &mut b, &[q[0], q[1], q[2], 1.0], q.norm2());
    }
    if !solve(&mut a, &mut b) {
        return None;
    }
    let h = v3(b[0], b[1], b[2]) * 0.5;
    let mut o = Surface::new(Sphere, c + h * s, V3::Z);
    o.s[0] = (b[3] + h.norm2()).max(0.0).sqrt() * s;
    Some(o)
}

fn ellipsoid(pts: &[V3]) -> Option<Surface> {
    let (c, s) = scale3(pts);
    let (mut a, mut b) = ([0.0; 81], [0.0; 9]);
    for &p in pts {
        let [x, y, z] = ((p - c) / s).0;
        // quadric with trace 3
        let r = [
            x * x - z * z, y * y - z * z, 2.0 * x * y, 2.0 * x * z, 2.0 * y * z, 2.0 * x, 2.0 * y, 2.0 * z, 1.0,
        ];
        accumulate(&mut a, &mut b, &r, -3.0 * z * z);
    }
    if !solve(&mut a, &mut b) {
        return None;
    }
    let q = Sym3([[b[0], b[2], b[3]], [b[2], b[1], b[4]], [b[3], b[4], 3.0 - b[0] - b[1]]]);
    let (w, v) = q.eigen();
    if !(w[0] > 1e-6) {
        return None;
    }
    let g = v3(b[5], b[6], b[7]);
    let mut f = b[8];
    let mut cl = V3::ZERO;
    for k in 0..3 {
        let t = v[k].dot(g);
        f -= t * t / w[k];
        cl -= v[k] * (t / w[k]);
    }
    if !(f < 0.0) {
        return None;
    }
    let mut o = Surface::new(Ellipsoid, c + cl * s, v[2]);
    o.x = v[0];
    o.y = o.z.cross(o.x);
    o.s = w.map(|w| (-f / w).sqrt() * s);
    Some(o)
}

/// Rigid motion that moves the surface in itself.
///
/// The normals of a helical surface belong to a linear line complex
/// `n.m + (p x n).d = 0`; for a surface of revolution the pitch vanishes.
/// `which` selects the best or second best solution.  Returns a point of the
/// axis, its direction and the translation per radian.
pub fn motion_axis(cen: &[V3], nrm: &[V3], which: usize) -> Option<(V3, V3, f64)> {
    let (o, s) = scale3(cen);
    let mut aa = Sym3::default();
    let mut cc = Sym3::default();
    let mut bb = [[0.0; 3]; 3];
    for (&p, &n) in cen.iter().zip(nrm) {
        let q = ((p - o) / s).cross(n);
        aa.add(q, 1.0);
        cc.add(n, 1.0);
        for i in 0..3 {
            for j in 0..3 {
                bb[i][j] += q[i] * n[j];
            }
        }
    }
    // eliminate the moment vector: m = -C^-1 B^T d
    let mut x = [[0.0; 3]; 3];
    for i in 0..3 {
        let mut c: Vec<f64> = cc.0.iter().flatten().copied().collect();
        for j in 0..3 {
            c[4 * j] += 1e-14 * cen.len() as f64;
        }
        let mut r = bb[i];
        if !solve(&mut c, &mut r) {
            return None;
        }
        for j in 0..3 {
            x[j][i] = r[j];
        }
    }
    let mut red = aa;
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                red.0[i][j] -= 0.5 * (bb[i][k] * x[k][j] + bb[j][k] * x[k][i]);
            }
        }
    }
    let d = red.eigen().1[which];
    let m = V3(std::array::from_fn(|i| -(0..3).map(|j| x[i][j] * d[j]).sum::<f64>()));
    Some((o + d.cross(m) * s, d, d.dot(m) * s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covering_more_does_not_change_the_height_field() {
        let cells = [3, 5];
        let net = (0..6 * 8).map(|i| ((i * 37 % 11) as f64).sin()).collect();
        let f = HeightField { net, cells, origin: [1.0, -2.0], step: [0.5, 0.25], closed: false, repeat: 1 };
        let mut g = f.clone();
        g.cover([0.2, -2.6], [3.4, 0.1]);
        assert!(g.cells[0] > 3 && g.cells[1] > 5);
        for (x, y) in [(1.1, -1.9), (2.4, -0.8), (0.3, -2.5), (3.3, 0.05), (1.7, -2.3)] {
            let (a, b) = (f.eval(x, y), g.eval(x, y));
            assert!((a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-8 && (a.2 - b.2).abs() < 1e-8);
        }
    }
}
