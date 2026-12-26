//! Contour curves and their fitting, from special to general: line, circle,
//! ellipse, composite contours and cubic splines.

use crate::linalg::V3;
use crate::spline::Spline;
use crate::surface::{circle2d, ellipse2d, plane};
use std::f64::consts::PI;

/// Curve piece between two vertices.
#[derive(Clone, Debug)]
pub enum Curve {
    Line { a: V3, b: V3 },
    /// Circle or ellipse arc, counter-clockwise around `z` from `u0` to `u1`.
    Conic { c: V3, x: V3, z: V3, a: f64, b: f64, u0: f64, u1: f64 },
    Spline(Spline<3>),
}

pub use Curve::Line;

impl Curve {
    pub fn name(&self) -> &'static str {
        match self {
            Line { .. } => "line",
            Curve::Conic { a, b, .. } if a == b => "circle",
            Curve::Conic { .. } => "ellipse",
            Curve::Spline(_) => "spline",
        }
    }

    /// Point at `s` in 0..1.
    pub fn at(&self, s: f64) -> V3 {
        match self {
            Line { a, b } => *a + (*b - *a) * s,
            Curve::Conic { c, x, z, a, b, u0, u1 } => {
                let (sn, cs) = (u0 + (u1 - u0) * s).sin_cos();
                *c + *x * (a * cs) + z.cross(*x) * (b * sn)
            }
            Curve::Spline(p) => V3(p.at(s)),
        }
    }

    /// Points along the curve in at least `n` steps, dense enough to follow
    /// its windings.
    pub fn sample(&self, n: usize) -> Vec<V3> {
        let n = match self {
            Line { .. } => n,
            Curve::Conic { u0, u1, .. } => n.max(((u1 - u0).abs() / 0.3).ceil() as usize),
            Curve::Spline(p) => n.max(4 * p.nodes.len()),
        };
        (0..=n).map(|i| self.at(i as f64 / n as f64)).collect()
    }
}

/// Full conic used while fitting.
struct Conic {
    c: V3,
    x: V3,
    z: V3,
    a: f64,
    b: f64,
}

impl Conic {
    fn angle(&self, p: V3) -> f64 {
        let r = p - self.c;
        (r.dot(self.z.cross(self.x)) / self.b).atan2(r.dot(self.x) / self.a)
    }

    fn dist(&self, p: V3) -> f64 {
        let r = p - self.c;
        let (x, y) = (r.dot(self.x), r.dot(self.z.cross(self.x)));
        let f = (x / self.a).powi(2) + (y / self.b).powi(2) - 1.0;
        let g = 2.0 * (x / (self.a * self.a)).hypot(y / (self.b * self.b)) + 1e-300;
        (f / g).hypot(r.dot(self.z))
    }

    /// Arc through the points if they advance steadily; `back` is the
    /// accepted backward step (jagged contours).
    fn arc(mut self, pts: &[V3], closed: bool, max_step: f64, back: f64) -> Option<Curve> {
        for _ in 0..2 {
            let mut total = 0.0;
            let mut ok = true;
            for w in pts.windows(2) {
                let mut d = self.angle(w[1]) - self.angle(w[0]);
                d -= 2.0 * PI * (d / (2.0 * PI)).round();
                ok &= d > -back / self.a && d < max_step;
                total += d;
            }
            if ok && total > 0.0 {
                let u0 = self.angle(pts[0]);
                if closed {
                    if (total - 2.0 * PI).abs() > 0.2 {
                        return None;
                    }
                    total = 2.0 * PI;
                } else if total > 2.0 * PI - 1e-6 {
                    return None;
                }
                let Conic { c, x, z, a, b } = self;
                return Some(Curve::Conic { c, x, z, a, b, u0, u1: u0 + total });
            }
            self.z = -self.z;
        }
        None
    }
}

/// How exactly the points determine the curve.
#[derive(Clone, Copy)]
pub struct Fit {
    /// Accepted distance of the points from the curve.
    pub tol: f64,
    /// Accepted backward step between neighbouring points.
    pub back: f64,
    /// Largest angle between neighbouring points of an arc.
    pub step: f64,
}

fn extent(p: &[V3]) -> f64 {
    let (mut lo, mut hi) = (p[0], p[0]);
    for &q in p {
        lo = lo.min(q);
        hi = hi.max(q);
    }
    (hi - lo).norm()
}

pub fn line(p: &[V3], f: Fit) -> Option<Curve> {
    let (a, b) = (p[0], p[p.len() - 1]);
    let l = (b - a).norm();
    if !(l > 1e-12) {
        return None;
    }
    let d = (b - a) / l;
    let off = |q: V3| (q - a - d * (q - a).dot(d)).norm();
    (p.iter().all(|&q| off(q) <= f.tol) && p.windows(2).all(|w| (w[1] - w[0]).dot(d) > -f.back))
        .then_some(Line { a, b })
}

fn planar(p: &[V3], tol: f64) -> Option<(crate::surface::Surface, Vec<[f64; 2]>)> {
    let s = plane(p);
    let q: Vec<V3> = p.iter().map(|&p| s.local(p)).collect();
    q.iter().all(|q| q[2].abs() <= tol).then(|| (s, q.iter().map(|q| [q[0], q[1]]).collect()))
}

pub fn circle(p: &[V3], f: Fit, closed: bool) -> Option<Curve> {
    let (s, q) = planar(p, f.tol)?;
    let (x, y, r) = circle2d(&q)?;
    if !(r > f.tol && r < 100.0 * extent(p)) {
        return None;
    }
    let k = Conic { c: s.c + s.x * x + s.y * y, x: s.x, z: s.z, a: r, b: r };
    p.iter().all(|&q| k.dist(q) <= f.tol).then(|| k.arc(p, closed, f.step, f.back)).flatten()
}

pub fn ellipse(p: &[V3], f: Fit, closed: bool) -> Option<Curve> {
    if p.len() < 6 {
        return None;
    }
    let (s, q) = planar(p, f.tol)?;
    let (x, y, a, b, ang) = ellipse2d(&q)?;
    if !(b > 2.0 * f.tol && a < 20.0 * extent(p)) {
        return None;
    }
    let k = Conic { c: s.c + s.x * x + s.y * y, x: s.x * ang.cos() + s.y * ang.sin(), z: s.z, a, b };
    p.iter().all(|&q| k.dist(q) <= f.tol).then(|| k.arc(p, closed, f.step, f.back)).flatten()
}

/// Circle around a known axis.
pub fn circle_about(c: V3, z: V3, p: &[V3], f: Fit, closed: bool) -> Option<Curve> {
    let n = p.len() as f64;
    let h = p.iter().map(|&q| (q - c).dot(z)).sum::<f64>() / n;
    let c = c + z * h;
    let radius = |q: V3| (q - c - z * (q - c).dot(z)).norm();
    let r = p.iter().map(|&q| radius(q)).sum::<f64>() / n;
    if r < 10.0 * f.tol || p.iter().any(|&q| (q - c).dot(z).abs() > f.tol || (radius(q) - r).abs() > f.tol) {
        return None;
    }
    let x = p[0] - c;
    let x = (x - z * x.dot(z)).unit();
    Conic { c, x, z, a: r, b: r }.arc(p, closed, f.step, f.back)
}

/// Spline with few nodes; interpolates if the tolerance cannot be met.
pub fn spline(p: &[V3], closed: bool, tol: f64) -> Curve {
    let q: Vec<[f64; 3]> = p.iter().map(|p| p.0).collect();
    Curve::Spline(Spline::fit(&q, closed, tol, 80, true, false, q.len()).unwrap_or_else(|| Spline::interpolate(&q, closed)))
}

/// Largest `j` for which `fit(p[i..=j])` succeeds (gallop, then bisect).
fn longest(p: &[V3], i: usize, need: usize, fit: impl Fn(&[V3]) -> Option<Curve>) -> Option<(Curve, usize)> {
    let n = p.len() - 1;
    let mut j = i + need - 1;
    if j > n {
        return None;
    }
    let mut cur = fit(&p[i..=j])?;
    let (mut step, mut bad) = (1, n + 1);
    while j + 1 < bad && j < n {
        let k = (j + step).min(n).min(bad - 1);
        match fit(&p[i..=k]) {
            Some(c) => {
                cur = c;
                j = k;
                step = if bad > n { step * 2 } else { ((bad - j) / 2).max(1) };
            }
            None => {
                bad = k;
                step = ((bad - j) / 2).max(1);
            }
        }
    }
    Some((cur, j))
}

/// Splits a polyline into lines, arcs, elliptic arcs and splines.
///
/// This composite contour is used wherever the neighbouring surfaces do not
/// determine the curve, e.g. for the outline of a sheet.
pub fn compose(p: &[V3], closed: bool, f: Fit, max_angle: f64) -> Vec<Curve> {
    let mut ring;
    let mut p = p;
    if closed {
        if p.len() > 7 {
            if let Some(c) = circle(p, f, true).or_else(|| ellipse(p, f, true)) {
                return vec![c];
            }
        }
        // start at the sharpest corner, otherwise at the longest edge
        let n = p.len() - 1;
        let dir = |i: usize| (p[i % n + 1] - p[i % n]).unit();
        let turn = |i: usize| dir(i + n - 1).dot(dir(i));
        let mut k = (0..n).min_by(|&a, &b| turn(a).total_cmp(&turn(b))).unwrap();
        if turn(k) > max_angle.cos() {
            let len = |i: usize| (p[i + 1] - p[i]).norm();
            k = (0..n).max_by(|&a, &b| len(a).total_cmp(&len(b))).unwrap();
        }
        ring = p[k..n].to_vec();
        ring.extend(&p[..=k]);
        p = &ring;
    }
    let n = p.len() - 1;
    let mut raw: Vec<(Curve, usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        let Some((mut best, mut end)) = longest(p, i, 2, |q| line(q, f)) else {
            i += 1;
            continue;
        };
        for (need, ell) in [(5, false), (8, true)] {
            let r = longest(p, i, need, |q| if ell { ellipse(q, f, false) } else { circle(q, f, false) });
            if let Some((c, j)) = r {
                if (j - i) as f64 > 1.15 * (end - i) as f64 {
                    (best, end) = (c, j);
                }
            }
        }
        raw.push((best, i, end));
        i = end;
    }
    // runs of single segments that turn smoothly are a freeform curve
    let mut out = Vec::new();
    let mut k = 0;
    while k < raw.len() {
        let mut e = k;
        while e < raw.len() && raw[e].2 - raw[e].1 == 1 {
            let d = |r: &(Curve, usize, usize)| (p[r.2] - p[r.1]).unit();
            if e > k && d(&raw[e - 1]).dot(d(&raw[e])) < max_angle.cos() {
                break;
            }
            e += 1;
        }
        if e >= k + 4 {
            out.push(spline(&p[raw[k].1..=raw[e - 1].2], false, f.tol));
            k = e;
        } else {
            e = e.max(k + 1);
            out.extend(raw[k..e].iter().map(|r| r.0.clone()));
            k = e;
        }
    }
    out
}
