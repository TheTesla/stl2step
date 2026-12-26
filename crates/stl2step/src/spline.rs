//! C1 cubic splines: evaluation, least squares fitting with few nodes and
//! ordering of scattered profile points.

use crate::linalg::cholesky;

/// Spline node: position, derivative with respect to the knot value, knot.
#[derive(Clone, Copy, Debug)]
pub struct Node<const D: usize> {
    pub p: [f64; D],
    pub t: [f64; D],
    pub u: f64,
}

/// C1 cubic spline.  A closed spline repeats its first node at the end.
#[derive(Clone, Debug)]
pub struct Spline<const D: usize> {
    pub nodes: Vec<Node<D>>,
    pub closed: bool,
}

#[inline]
fn basis(s: f64) -> [f64; 4] {
    let (s2, s3) = (s * s, s * s * s);
    [2.0 * s3 - 3.0 * s2 + 1.0, 3.0 * s2 - 2.0 * s3, s3 - 2.0 * s2 + s, s3 - s2]
}

#[inline]
fn dbasis(s: f64) -> [f64; 4] {
    let s2 = s * s;
    [6.0 * (s2 - s), 6.0 * (s - s2), 3.0 * s2 - 4.0 * s + 1.0, 3.0 * s2 - 2.0 * s]
}

pub fn dist<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    (0..D).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

impl<const D: usize> Spline<D> {
    /// Value on segment `i` at local parameter `s`.
    #[inline]
    pub fn point(&self, i: usize, s: f64) -> [f64; D] {
        let (a, b) = (&self.nodes[i], &self.nodes[i + 1]);
        let h = b.u - a.u;
        let w = basis(s);
        std::array::from_fn(|k| w[0] * a.p[k] + w[1] * b.p[k] + h * (w[2] * a.t[k] + w[3] * b.t[k]))
    }

    /// Derivative with respect to the local parameter `s`.
    #[inline]
    pub fn slope(&self, i: usize, s: f64) -> [f64; D] {
        let (a, b) = (&self.nodes[i], &self.nodes[i + 1]);
        let h = b.u - a.u;
        let w = dbasis(s);
        std::array::from_fn(|k| w[0] * a.p[k] + w[1] * b.p[k] + h * (w[2] * a.t[k] + w[3] * b.t[k]))
    }

    fn locate(&self, u: f64) -> (usize, f64) {
        let n = self.nodes.len();
        let i = self.nodes[1..n - 1].partition_point(|q| q.u <= u);
        (i, (u - self.nodes[i].u) / (self.nodes[i + 1].u - self.nodes[i].u))
    }

    /// Value and derivative at a parameter; a closed spline is periodic.
    pub fn value(&self, u: f64) -> ([f64; D], [f64; D]) {
        let (a, b) = (self.nodes[0].u, self.nodes[self.nodes.len() - 1].u);
        let u = if self.closed { a + (u - a).rem_euclid(b - a) } else { u.clamp(a, b) };
        let (i, s) = self.locate(u);
        let h = self.nodes[i + 1].u - self.nodes[i].u;
        (self.point(i, s), self.slope(i, s).map(|t| t / h))
    }

    /// Value at the fraction `f` (0..1) of the knot range.
    pub fn at(&self, f: f64) -> [f64; D] {
        let (a, b) = (self.nodes[0].u, self.nodes[self.nodes.len() - 1].u);
        let (i, s) = self.locate(a + (b - a) * f);
        self.point(i, s)
    }

    /// Interpolates ordered points with parabolic (Bessel) tangents.
    pub fn interpolate(p: &[[f64; D]], closed: bool) -> Spline<D> {
        let n = p.len();
        let h: Vec<f64> = p.windows(2).map(|w| dist(&w[0], &w[1]).max(1e-300)).collect();
        let sl = |i: usize| -> [f64; D] { std::array::from_fn(|k| (p[i + 1][k] - p[i][k]) / h[i]) };
        let mix = |a: usize, b: usize| -> [f64; D] {
            let (x, y) = (sl(a), sl(b));
            std::array::from_fn(|k| (x[k] * h[b] + y[k] * h[a]) / (h[a] + h[b]))
        };
        let mut u = 0.0;
        let mut nodes = Vec::with_capacity(n);
        for i in 0..n {
            let t = if n == 2 {
                sl(0)
            } else if i == 0 || i == n - 1 {
                if closed {
                    mix(n - 2, 0)
                } else if i == 0 {
                    let (s, m) = (sl(0), mix(0, 1));
                    std::array::from_fn(|k| 2.0 * s[k] - m[k])
                } else {
                    let (s, m) = (sl(n - 2), mix(n - 3, n - 2));
                    std::array::from_fn(|k| 2.0 * s[k] - m[k])
                }
            } else {
                mix(i - 1, i)
            };
            nodes.push(Node { p: p[i], t, u });
            if i + 1 < n {
                u += h[i];
            }
        }
        Spline { nodes, closed }
    }

    /// Control points and knots with multiplicities as B-spline of degree 3.
    pub fn bspline(&self) -> (Vec<[f64; D]>, Vec<f64>, Vec<usize>) {
        let n = self.nodes.len();
        let mut c = vec![self.nodes[0].p];
        for w in self.nodes.windows(2) {
            let h = (w[1].u - w[0].u) / 3.0;
            c.push(std::array::from_fn(|k| w[0].p[k] + h * w[0].t[k]));
            c.push(std::array::from_fn(|k| w[1].p[k] - h * w[1].t[k]));
        }
        c.push(self.nodes[n - 1].p);
        let mut m = vec![2; n];
        m[0] = 4;
        m[n - 1] = 4;
        (c, self.nodes.iter().map(|q| q.u).collect(), m)
    }

    fn solve(pts: &[[f64; D]], u: &[f64], knots: &[f64], closed: bool, fix: bool, smooth: f64) -> Option<Spline<D>> {
        let n = knots.len();
        let m = if closed { n - 1 } else { n };
        let dim = 2 * m;
        let mut a = vec![0.0; dim * dim];
        let mut b = vec![[0.0; D]; dim];
        let mut i = 0;
        for (p, &u) in pts.iter().zip(u) {
            while i > 0 && u < knots[i] {
                i -= 1;
            }
            while i + 2 < n && u >= knots[i + 1] {
                i += 1;
            }
            let h = knots[i + 1] - knots[i];
            let w = basis((u - knots[i]) / h);
            let col = [2 * i, 2 * ((i + 1) % m), 2 * i + 1, 2 * ((i + 1) % m) + 1];
            let val = [w[0], w[1], h * w[2], h * w[3]];
            for x in 0..4 {
                for y in 0..4 {
                    a[col[x] * dim + col[y]] += val[x] * val[y];
                }
                for k in 0..D {
                    b[col[x]][k] += val[x] * p[k];
                }
            }
        }
        // weak smoothing keeps intervals without data well behaved
        let mean = (knots[n - 1] - knots[0]) / (n - 1) as f64;
        let w = smooth * pts.len() as f64;
        for i in 0..n - 1 {
            let j = (i + 1) % m;
            // difference of the end slopes and of slope and chord
            let h = knots[i + 1] - knots[i];
            for (c, v) in [
                ([2 * i + 1, 2 * j + 1, 2 * i, 2 * j], [mean, -mean, 0.0, 0.0]),
                ([2 * i + 1, 2 * j + 1, 2 * i, 2 * j], [mean / 2.0, mean / 2.0, mean / h, -mean / h]),
            ] {
                for x in 0..4 {
                    for y in 0..4 {
                        a[c[x] * dim + c[y]] += w * v[x] * v[y];
                    }
                }
            }
        }
        if fix && !closed {
            let big = 1e7 * pts.len() as f64;
            for (c, p) in [(0, pts[0]), (dim - 2, pts[pts.len() - 1])] {
                a[c * dim + c] += big;
                for k in 0..D {
                    b[c][k] += big * p[k];
                }
            }
        }
        if !cholesky(&mut a, &mut b) {
            return None;
        }
        let nodes = (0..n).map(|i| Node { p: b[2 * (i % m)], t: b[2 * (i % m) + 1], u: knots[i] }).collect();
        Some(Spline { nodes, closed })
    }

    /// Fits ordered points within `tol` using as few nodes as possible.
    ///
    /// Knots are halved where the error is too large.  `distinct` limits the
    /// number of nodes to what the data can support.  With `robust`,
    /// single points off a densely covered interval are ignored: they
    /// are defects of the mesh and would only cause hooks.
    pub fn fit(pts: &[[f64; D]], closed: bool, tol: f64, max_nodes: usize, fix: bool, robust: bool, distinct: usize) -> Option<Spline<D>> {
        let mut u = vec![0.0];
        for w in pts.windows(2) {
            u.push(u[u.len() - 1] + dist(&w[0], &w[1]));
        }
        let total = u[u.len() - 1];
        if !(total > 0.0) {
            return None;
        }
        let mut pts = pts.to_vec();
        let mut spare = if robust { pts.len() / 30 } else { 0 };
        let limit = max_nodes.min((distinct / 2 + 1).max(2));
        let start = limit.min(if closed { 5 } else { 2 });
        let mut knots: Vec<f64> = (0..start).map(|i| total * i as f64 / (start - 1) as f64).collect();
        loop {
            let mut w = u.clone();
            let mut best: Option<(Spline<D>, Vec<f64>, f64, Vec<(usize, bool)>)> = None;
            // The stiffest curve within the tolerance: without data in between,
            // a weakly smoothed one may form hooks.
            for smooth in if robust { [1e-5, 1e-7, 1e-10, 1e-10] } else { [1e-10; 4] } {
                let s = Self::solve(&pts, &w, &knots, closed, fix, smooth)?;
                let n = knots.len();
                let mut err = vec![0.0; n - 1];
                let mut worst: f64 = 0.0;
                let mut place = Vec::with_capacity(pts.len());
                for (p, w) in pts.iter().zip(w.iter_mut()) {
                    let (i, a) = s.locate(*w);
                    let (q, t) = (s.point(i, a), s.slope(i, a));
                    let r: [f64; D] = std::array::from_fn(|k| p[k] - q[k]);
                    let tt: f64 = t.iter().map(|x| x * x).sum::<f64>() + 1e-300;
                    let along = (0..D).map(|k| r[k] * t[k]).sum::<f64>() / tt;
                    let d = (0..D).map(|k| (r[k] - along * t[k]).powi(2)).sum::<f64>().sqrt();
                    err[i] = f64::max(err[i], d);
                    place.push((i, d > tol));
                    worst = worst.max(d);
                    *w = (*w + along.clamp(-0.5, 0.5) * (knots[i + 1] - knots[i])).clamp(0.0, total);
                }
                if best.as_ref().is_none_or(|b| worst < b.2) {
                    best = Some((s, err, worst, place));
                }
                if worst <= tol {
                    break;
                }
            }
            let (s, err, worst, place) = best?;
            if worst <= tol {
                return Some(s);
            }
            let mut count = vec![[0usize; 2]; err.len()];
            place.iter().for_each(|&(i, off)| count[i][off as usize] += 1);
            let stray = |i: usize| count[i][1] > 0 && count[i][1] <= 2 && count[i][0] >= 6 * count[i][1];
            let drop: Vec<bool> = place.iter().map(|&(i, off)| off && stray(i)).collect();
            let n = drop.iter().filter(|&&d| d).count();
            if n > 0 && n <= spare {
                spare -= n;
                let mut k = drop.iter();
                pts.retain(|_| !k.next().unwrap());
                let mut k = drop.iter();
                u.retain(|_| !k.next().unwrap());
                continue;
            }
            let room = limit.saturating_sub(knots.len());
            if room == 0 || !worst.is_finite() {
                return None;
            }
            let mut split: Vec<usize> = (0..err.len()).filter(|&i| err[i] > tol).collect();
            split.sort_by(|&a, &b| err[b].total_cmp(&err[a]));
            split.truncate(room);
            let more: Vec<f64> = split.iter().map(|&i| 0.5 * (knots[i] + knots[i + 1])).collect();
            knots.extend(more);
            knots.sort_by(f64::total_cmp);
        }
    }
}

impl Spline<2> {
    /// Parameter of the closest point.
    pub fn foot(&self, x: f64, y: f64) -> f64 {
        let (i, s) = self.nearest(x, y);
        self.nodes[i].u + s * (self.nodes[i + 1].u - self.nodes[i].u)
    }

    /// Segment and position (0..1) of the closest point.
    fn nearest(&self, x: f64, y: f64) -> (usize, f64) {
        let n = self.nodes.len() - 1;
        let (mut best, mut seg, mut par) = (f64::INFINITY, 0, 0.0);
        for i in 0..n {
            // skip segments that are certainly further away
            let (a, b) = (&self.nodes[i], &self.nodes[i + 1]);
            let h = b.u - a.u;
            let r = 0.75 * h * (1.0 + a.t[0].abs().max(a.t[1].abs()).max(b.t[0].abs()).max(b.t[1].abs()));
            let far = ((x - a.p[0]).powi(2) + (y - a.p[1]).powi(2)).sqrt() - 2.0 * r;
            if far > 0.0 && far * far > best {
                continue;
            }
            let mut q = a.p;
            for j in 1..=4 {
                let s = 0.25 * j as f64;
                let e = self.point(i, s);
                let (dx, dy) = (e[0] - q[0], e[1] - q[1]);
                let w = (((x - q[0]) * dx + (y - q[1]) * dy) / (dx * dx + dy * dy + 1e-300)).clamp(0.0, 1.0);
                let d = (x - q[0] - w * dx).powi(2) + (y - q[1] - w * dy).powi(2);
                if d < best {
                    (best, seg, par) = (d, i, s - 0.25 + 0.25 * w);
                }
                q = e;
            }
        }
        let mut p = self.point(seg, par);
        let mut t = self.slope(seg, par);
        for _ in 0..12 {
            let step = ((x - p[0]) * t[0] + (y - p[1]) * t[1]) / (t[0] * t[0] + t[1] * t[1] + 1e-300);
            let new = (par + step).clamp(0.0, 1.0);
            if (new - par).abs() < 1e-13 {
                break;
            }
            par = new;
            p = self.point(seg, par);
            t = self.slope(seg, par);
        }
        (seg, par)
    }

    /// Signed distance and unit normal (to the right of the curve).
    pub fn distance(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let n = self.nodes.len() - 1;
        let (seg, par) = self.nearest(x, y);
        let (p, t) = (self.point(seg, par), self.slope(seg, par));
        let l = (t[0] * t[0] + t[1] * t[1]).sqrt() + 1e-300;
        let (nx, ny) = (t[1] / l, -t[0] / l);
        let (ex, ey) = (x - p[0], y - p[1]);
        let d = ex * nx + ey * ny;
        let beyond = !self.closed && ((seg == 0 && par == 0.0) || (seg == n - 1 && par == 1.0));
        if beyond {
            // past the end of an open profile the distance keeps growing
            let full = (ex * ex + ey * ey).sqrt();
            return (if d >= 0.0 { full } else { -full }, nx, ny);
        }
        (d, nx, ny)
    }

    /// Prolongs an open profile straight on until no point lies beyond its ends.
    pub fn cover(&mut self, pts: &[[f64; 2]], pad: f64) {
        for front in [false, true] {
            let n = self.nodes.len();
            let q = self.nodes[if front { 0 } else { n - 1 }];
            let out = if front { [-q.t[0], -q.t[1]] } else { [q.t[0], q.t[1]] };
            let v = out[0].hypot(out[1]);
            let far = pts
                .iter()
                .filter(|p| {
                    let u = self.foot(p[0], p[1]);
                    let end = if front { self.nodes[0].u } else { self.nodes[n - 1].u };
                    (u - end).abs() <= 1e-9 * (self.nodes[n - 1].u - self.nodes[0].u)
                })
                .map(|p| ((p[0] - q.p[0]) * out[0] + (p[1] - q.p[1]) * out[1]) / v)
                .fold(0.0, f64::max);
            if far <= 0.0 || v <= 0.0 {
                continue;
            }
            let d = (far + pad) / v;
            let node = Node {
                p: std::array::from_fn(|k| if k < 2 { q.p[k] + d * out[k] } else { q.p[k] }),
                t: q.t,
                u: if front { q.u - d } else { q.u + d },
            };
            self.nodes.insert(if front { 0 } else { n }, node);
        }
    }

    /// Continues both ends of an open curve by `len`, following their
    /// curvature.  With `polar` radius and angle are continued: the section of
    /// a straight thread flank is a spiral, which stays exact that way.
    pub fn prolong(&mut self, len: f64, polar: bool, keep_positive: bool) {
        if !self.closed && self.nodes.len() > 4 {
            // straight ends added by `extend` say nothing about the curvature
            let n = self.nodes.len() - 1;
            if self.nodes[n].t == self.nodes[n - 1].t {
                self.nodes.pop();
            }
            if self.nodes[0].t == self.nodes[1].t {
                self.nodes.remove(0);
            }
        }
        let whole = self.nodes[self.nodes.len() - 1].u - self.nodes[0].u;
        let back = len.min(0.25 * whole);
        if self.closed || !(back > 0.0) {
            return;
        }
        for end in [true, false] {
            let n = self.nodes.len() - 1;
            let (u, dir) = if end { (self.nodes[n].u, -1.0) } else { (self.nodes[0].u, 1.0) };
            let first = if end { self.nodes[n].p } else { self.nodes[0].p };
            let start = first[1].atan2(first[0]);
            let point = |d: f64| -> [f64; 2] {
                let (i, a) = self.locate(u + dir * d);
                let p = self.point(i, a);
                if !polar {
                    return p;
                }
                let (sn, cs) = start.sin_cos();
                [p[0].hypot(p[1]), (p[1] * cs - p[0] * sn).atan2(p[0] * cs + p[1] * sn)]
            };
            let (p, q, r) = (point(0.0), point(back), point(2.0 * back));
            // parabola through three points, d counts outwards
            let slope: [f64; 2] = std::array::from_fn(|k| (3.0 * p[k] - 4.0 * q[k] + r[k]) / (2.0 * back));
            let bend: [f64; 2] = std::array::from_fn(|k| (p[k] - 2.0 * q[k] + r[k]) / (back * back));
            const PIECES: usize = 6;
            for i in 1..=PIECES {
                let d = len * i as f64 / PIECES as f64;
                let mut p: [f64; 2] = std::array::from_fn(|k| p[k] + slope[k] * d + 0.5 * bend[k] * d * d);
                let mut t: [f64; 2] = std::array::from_fn(|k| slope[k] + bend[k] * d);
                if (polar || keep_positive) && p[0] <= 0.0 {
                    break;
                }
                if polar {
                    let (sn, cs) = (start + p[1]).sin_cos();
                    t = [t[0] * cs - p[0] * t[1] * sn, t[0] * sn + p[0] * t[1] * cs];
                    p = [p[0] * cs, p[0] * sn];
                }
                let q = Node { u: u - dir * d, p, t: t.map(|t| -dir * t) };
                if end { self.nodes.push(q) } else { self.nodes.insert(0, q) }
            }
        }
    }

    /// Prolongs an open profile so that contours stay on the surface.
    pub fn extend(&mut self, keep_positive: bool) {
        let n = self.nodes.len();
        let d = 0.02 * (self.nodes[n - 1].u - self.nodes[0].u);
        // the far end first, inserting at the front shifts the indices
        for (at, sign) in [(n - 1, 1.0), (0, -1.0)] {
            let mut q = self.nodes[at];
            q.p = std::array::from_fn(|k| q.p[k] + sign * d * q.t[k]);
            q.u += sign * d;
            if keep_positive && q.p[0] <= 0.0 {
                continue;
            }
            if at == 0 {
                self.nodes.insert(0, q);
            } else {
                self.nodes.push(q);
            }
        }
    }
}

/// Do the ends of a chain of points run smoothly into each other?  Then the
/// curve is closed and points are only missing in between.
fn facing(p: &[[f64; 2]]) -> bool {
    let n = p.len();
    let k = (n / 20).clamp(3, 8);
    if n < 8 * k {
        return false;
    }
    let dir = |a: [f64; 2], b: [f64; 2]| {
        let l = dist(&a, &b).max(1e-300);
        [(b[0] - a[0]) / l, (b[1] - a[1]) / l]
    };
    let (end, over, start) = (dir(p[n - 1 - k], p[n - 1]), dir(p[n - 1], p[0]), dir(p[0], p[k]));
    let along = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1] > 0.9;
    along(end, over) && along(over, start)
}

/// Sorts scattered 2D points lying on one simple curve.
///
/// The points are thinned to cells and connected with a minimum spanning tree,
/// which has to be a single path.  Returns the sorted points, whether the
/// curve is closed and the number of distinct positions.
pub fn order_points(q: &[[f64; 2]], cells: usize) -> Option<(Vec<[f64; 2]>, bool, usize)> {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in q {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let cell = dist(&lo, &hi) / cells as f64;
    if !(cell > 0.0) {
        return None;
    }
    let mut map = std::collections::BTreeMap::<[i32; 2], [f64; 3]>::new();
    for p in q {
        let e = map.entry([0, 1].map(|k| ((p[k] - lo[k]) / cell) as i32)).or_default();
        *e = [e[0] + p[0], e[1] + p[1], e[2] + 1.0];
    }
    let c: Vec<[f64; 2]> = map.values().map(|e| [e[0] / e[2], e[1] / e[2]]).collect();
    let k = c.len();
    if k < 4 || k > 6 * cells {
        return None;
    }
    // Prim's algorithm
    let mut far: Vec<f64> = c.iter().map(|p| dist(p, &c[0])).collect();
    let mut par = vec![0usize; k];
    let mut seen = vec![false; k];
    seen[0] = true;
    let mut nb = vec![Vec::new(); k];
    let mut longest: f64 = 0.0;
    for _ in 1..k {
        let i = (0..k).filter(|&i| !seen[i]).min_by(|&a, &b| far[a].total_cmp(&far[b]))?;
        seen[i] = true;
        nb[i].push(par[i]);
        nb[par[i]].push(i);
        longest = longest.max(far[i]);
        for j in 0..k {
            let d = dist(&c[i], &c[j]);
            if !seen[j] && d < far[j] {
                far[j] = d;
                par[j] = i;
            }
        }
    }
    let farthest = |s: usize| {
        let mut prev = vec![usize::MAX; k];
        let mut todo = vec![(s, s, 0.0)];
        let mut last = (s, 0.0);
        while let Some((i, from, d)) = todo.pop() {
            if d > last.1 {
                last = (i, d);
            }
            for &j in &nb[i] {
                if j != from {
                    prev[j] = i;
                    todo.push((j, i, d + dist(&c[i], &c[j])));
                }
            }
        }
        (last.0, prev)
    };
    let (a, _) = farthest(0);
    let (b, prev) = farthest(a);
    let mut path = vec![b];
    while prev[path[path.len() - 1]] != usize::MAX {
        path.push(prev[path[path.len() - 1]]);
    }
    let mut on = vec![false; k];
    path.iter().for_each(|&i| on[i] = true);
    let mut p: Vec<[f64; 2]> = path.iter().map(|&i| c[i]).collect();
    // everything beside the longest path must be a tiny spur
    if (0..k).any(|i| !on[i] && p.iter().all(|e| dist(e, &c[i]) > 3.0 * cell)) {
        return None;
    }
    let gap = dist(&p[0], &p[p.len() - 1]);
    let closed = p.len() > 5 && (gap <= 1.8 * longest || gap <= 8.0 * longest && facing(&p));
    if closed {
        p.push(p[0]);
    }
    let mut acc = vec![0.0];
    for w in p.windows(2) {
        acc.push(acc[acc.len() - 1] + dist(&w[0], &w[1]));
    }
    let segs = p.len() - 1;
    let mut out: Vec<(f64, [f64; 2])> = q
        .iter()
        .map(|x| {
            let mut best = (f64::INFINITY, 0.0);
            for i in 0..segs {
                let l = (acc[i + 1] - acc[i]).max(1e-300);
                let d = [(p[i + 1][0] - p[i][0]) / l, (p[i + 1][1] - p[i][1]) / l];
                let r = [x[0] - p[i][0], x[1] - p[i][1]];
                let mut s = r[0] * d[0] + r[1] * d[1];
                if closed || i > 0 {
                    s = s.max(0.0);
                }
                if closed || i + 1 < segs {
                    s = s.min(l);
                }
                let e = (r[0] - s * d[0]).powi(2) + (r[1] - s * d[1]).powi(2);
                if e < best.0 {
                    best = (e, acc[i] + s);
                }
            }
            (best.1, *x)
        })
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some((out.into_iter().map(|e| e.1).collect(), closed, k))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_keeps_nodes_sorted_and_curve_unchanged() {
        let q: Vec<[f64; 2]> = (0..30).map(|i| [0.1 * i as f64, (0.1 * i as f64).sin()]).collect();
        let a = Spline::interpolate(&q, false);
        let mut b = a.clone();
        b.extend(false);
        assert_eq!(b.nodes.len(), a.nodes.len() + 2);
        assert!(b.nodes.windows(2).all(|w| w[0].u < w[1].u));
        assert_eq!(b.nodes[1].p, a.nodes[0].p);
        assert_eq!(b.nodes[a.nodes.len()].p, a.nodes[a.nodes.len() - 1].p);
    }
}
