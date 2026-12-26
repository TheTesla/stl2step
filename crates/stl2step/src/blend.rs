//! Freeform surfaces that run around an axis.
//!
//! A height field over a plane cannot close around a part: a fillet along a
//! lobed handle would fall into many patches.  Here the height is measured from
//! a circle around the axis, the spine: `rho = f(phi, theta)` with the angle
//! `phi` around the axis and `theta` around the spine.  A torus has a constant
//! height, so fillets need few cells.

use crate::general::{cost, mean_normal, FACET};
use crate::linalg::{band_solve, solve, V3};
use crate::mesh::{Mesh, NONE};
use crate::segment::{Facets, Params, Patch};
use crate::spline::{Node, Spline};
use crate::surface::{cubic, HeightField, Surface, *};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::Arc;

/// Steepest slope against the direction of the height, as for height fields
/// over a plane.
const STEEP: f64 = 0.35;

/// Point (radius, height) that the normals of a patch pass most closely.
fn spine(s: &Surface, m: &Mesh, tris: &[u32]) -> Option<[f64; 2]> {
    let mut a = [0.0; 4];
    let mut b = [0.0; 2];
    let (mut mid, mut dir, mut sum) = ([0.0; 2], [0.0; 2], 0.0);
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for &i in tris {
        let (q, n, w) = (s.local(m.centroid[i as usize]), m.normal[i as usize], m.area[i as usize]);
        let r = q[0].hypot(q[1]).max(1e-300);
        let p = [r, q[2]];
        let n = [(n.dot(s.x) * q[0] + n.dot(s.y) * q[1]) / r, n.dot(s.z)];
        let l = n[0] * n[0] + n[1] * n[1];
        // distance of a point from the normal line, squared
        let k = [l - n[0] * n[0], -n[0] * n[1], -n[0] * n[1], l - n[1] * n[1]];
        for c in 0..2 {
            for d in 0..2 {
                a[2 * c + d] += w * k[2 * c + d];
                b[c] += w * k[2 * c + d] * p[d];
            }
            mid[c] += w * p[c];
            dir[c] += w * n[c];
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
        sum += w;
    }
    // parallel normals do not meet: the spine stays within ten times the extent
    let size = (hi[0] - lo[0]).hypot(hi[1] - lo[1]);
    let far = dir[0].hypot(dir[1]).max(1e-300);
    let weak = 1e-4 * sum;
    for c in 0..2 {
        a[3 * c] += weak;
        b[c] += weak * (mid[c] / sum - 10.0 * size * dir[c] / far);
    }
    solve(&mut a, &mut b).then_some(b)
}

/// Number of equal waves around the axis, the most likely first.
///
/// Knurls, gears and lobes repeat.  The waves of a repeating shape show up in a
/// single harmonic and its multiples; every number that divides it is possible.
/// Whether the shape really repeats is decided by the fit: then all waves
/// together describe one, with many times the points.
fn repeats(q: &[[f64; 4]], tol: f64) -> Vec<usize> {
    // height without its mean course around the spine
    let mut a = [0.0; 9];
    let mut b = [0.0; 3];
    let near = |q: &&[f64; 4]| q[3] >= 1.0;
    for q in q.iter().filter(near) {
        let r = [1.0, q[1], q[1] * q[1]];
        for i in 0..3 {
            b[i] += r[i] * q[2];
            (0..3).for_each(|j| a[3 * i + j] += r[i] * r[j]);
        }
    }
    if !solve(&mut a, &mut b) {
        return vec![1];
    }
    let rest: Vec<(f64, f64)> =
        q.iter().filter(near).map(|q| (q[0], q[2] - b[0] - b[1] * q[1] - b[2] * q[1] * q[1])).collect();
    let n = rest.len() as f64;
    let wave = |k: usize| {
        let (c, s) = rest.iter().fold((0.0, 0.0), |(c, s), (u, r)| {
            let (sn, cs) = (k as f64 * u).sin_cos();
            (c + r * cs, s + r * sn)
        });
        2.0 * c.hypot(s) / n
    };
    // a wave needs a few vertices
    let most = (rest.len() / 40).clamp(1, 400);
    let size: Vec<f64> = (1..=most).into_par_iter().map(wave).collect();
    let Some(top) = (0..most).max_by(|&i, &j| size[i].total_cmp(&size[j])) else { return vec![1] };
    let mut out = vec![1];
    if size[top] > 3.0 * tol {
        out = (1..=top + 1).rev().filter(|d| (top + 1) % d == 0).take(4).collect();
        if out[out.len() - 1] != 1 {
            out.push(1);
        }
    }
    out
}

/// Spine that follows the patch around the axis: in every half plane through
/// the axis the point that the normals pass most closely.
///
/// Uniform cubic B-splines for radius and height, relative to the mean spine of
/// `s`.  It only has to be smooth, the heights are measured from it.
fn winding(s: &Surface, m: &Mesh, tris: &[u32], origin: f64, ext: f64, cells: usize, closed: bool, n: usize) -> Option<Spline<2>> {
    let width = ext / cells as f64;
    let dim = if closed { cells } else { cells + 3 };
    let at = |i: usize| if closed { i % cells } else { i };
    let (mut a, mut b) = (vec![0.0; 4 * dim * dim], vec![0.0; 2 * dim]);
    let mut sum = 0.0;
    for &i in tris {
        let (q, nr, w) = (s.local(m.centroid[i as usize]), m.normal[i as usize], m.area[i as usize]);
        let r = q[0].hypot(q[1]).max(1e-300);
        let nr = [(nr.dot(s.x) * q[0] + nr.dot(s.y) * q[1]) / r, nr.dot(s.z)];
        let u = (q[1].atan2(q[0]) - origin).rem_euclid(if closed { ext } else { 2.0 * PI });
        let c = ((u / width).max(0.0) as usize).min(cells - 1);
        let f = cubic((u / width - c as f64).clamp(0.0, 1.0));
        // the spine lies on the normal line
        let (row, rhs) = ([nr[1], -nr[0]], nr[1] * (r - s.s[0]) - nr[0] * q[2]);
        for x in 0..8 {
            let (cx, wx) = (2 * at(c + x / 2) + x % 2, w * f[x / 2] * row[x % 2]);
            b[cx] += wx * rhs;
            for y in 0..8 {
                a[cx * 2 * dim + 2 * at(c + y / 2) + y % 2] += wx * f[y / 2] * row[y % 2];
            }
        }
        sum += w;
    }
    let (weak, stiff) = (1e-3 * sum / dim as f64, 1e-2 * sum / dim as f64);
    for c in 0..dim {
        for k in 0..2 {
            a[(2 * c + k) * (2 * dim + 1)] += weak;
            if !closed && c + 2 >= dim || dim < 3 {
                continue;
            }
            for (x, wx) in [(0, 1.0), (1, -2.0), (2, 1.0)] {
                for (y, wy) in [(0, 1.0), (1, -2.0), (2, 1.0)] {
                    a[(2 * at(c + x) + k) * 2 * dim + 2 * at(c + y) + k] += stiff * wx * wy;
                }
            }
        }
    }
    if !solve(&mut a, &mut b) {
        return None;
    }
    let total = cells * n;
    let node = |i: usize| {
        let c = |j: usize, k: usize| b[2 * at(i % if closed { cells } else { usize::MAX } + j) + k];
        Node {
            p: [0, 1].map(|k| (c(0, k) + 4.0 * c(1, k) + c(2, k)) / 6.0),
            t: [0, 1].map(|k| (c(2, k) - c(0, k)) / (2.0 * width)),
            u: origin + i as f64 * width,
        }
    };
    Some(Spline { nodes: (0..=total).map(node).collect(), closed })
}

/// Fits the surface to a patch around the axis of `about`.
fn fit(m: &Mesh, tris: &[u32], extra: &[V3], about: &Surface, tol: f64) -> Option<Surface> {
    // Triangles on the border reach over to the neighbour, so their outer
    // vertices only support the border weakly.
    let member: std::collections::HashSet<u32> = tris.iter().copied().collect();
    let inner = m.inner(tris, |j| member.contains(&(j as u32)));
    let pts = if inner.len() >= 16 { inner } else { m.points(tris) };
    let mut s = Surface::new(Blend, about.c, about.z);
    let [a, z0] = spine(&s, m, tris)?;
    s.c += s.z * z0;
    s.s[0] = a;
    // the largest gap decides whether the patch closes around the axis
    let turn = |s: &Surface, p: V3| {
        let q = s.local(p);
        q[1].atan2(q[0])
    };
    let mut phi: Vec<f64> = pts.iter().map(|&p| turn(&s, p)).collect();
    phi.sort_unstable_by(f64::total_cmp);
    phi.push(phi[0] + 2.0 * PI);
    let gap = (1..phi.len()).max_by(|&i, &j| (phi[i] - phi[i - 1]).total_cmp(&(phi[j] - phi[j - 1])))?;
    let wide = tris.iter().map(|&i| {
        let t = m.tri(i as usize).map(|p| turn(&s, p));
        (0..3).map(|k| (t[(k + 1) % 3] - t[k]).rem_euclid(2.0 * PI)).map(|d| d.min(2.0 * PI - d)).fold(0.0, f64::max)
    });
    let closed = phi[gap] - phi[gap - 1] <= wide.fold(0.0, f64::max);
    if !closed {
        // the angle jumps in the middle of the gap
        let (sn, cs) = (0.5 * (phi[gap] + phi[gap - 1]) + PI).sin_cos();
        let (x, y) = (s.x, s.y);
        (s.x, s.y) = (x * cs + y * sn, y * cs - x * sn);
    }
    if let Some(t) = around(&s, m, tris, &pts, extra, tol, closed, false) {
        return Some(t);
    }
    // the border runs in waves or in a spiral around the axis
    around(&s, m, tris, &pts, extra, tol, closed, true)
}

/// Heights around the spine, which is a circle or follows the patch.
#[allow(clippy::too_many_arguments)]
fn around(
    start: &Surface,
    m: &Mesh,
    tris: &[u32],
    all: &[V3],
    extra: &[V3],
    tol: f64,
    closed: bool,
    follow: bool,
) -> Option<Surface> {
    let mut s = start.clone();
    let own = all.len();
    let angle = |s: &Surface, p: V3| {
        let q = s.local(p);
        q[1].atan2(q[0])
    };
    let (ulo, uhi) = all.iter().map(|&p| angle(&s, p)).fold((f64::MAX, f64::MIN), |(l, h), u| (l.min(u), h.max(u)));
    let radius = all.iter().map(|&p| s.local(p)).map(|q| q[0].hypot(q[1])).sum::<f64>() / own as f64;
    // a circle, or a spine that is detailed enough to show whether it repeats
    let rough = if !follow { 0 } else { (own / 12).clamp(8, 100) };
    let (from, length) = if closed { (-PI, 2.0 * PI) } else { (ulo, uhi - ulo) };
    let set = |s: &mut Surface, cells: usize, n: usize| -> Option<()> {
        s.profile = None;
        if cells > 0 {
            s.profile = Some(Arc::new(winding(s, m, tris, from, length / n as f64, cells, closed, n)?));
        }
        // directions of the height, seen from the spine
        let ray = |s: &Surface, p: V3| {
            let q = s.local(p);
            let r = q[0].hypot(q[1]).max(1e-300);
            let c = s.spine(q[1].atan2(q[0])).0;
            let (e, z) = (r - c[0], q[2] - c[1]);
            let l = e.hypot(z).max(1e-300);
            ((s.x * (q[0] / r) + s.y * (q[1] / r)) * (e / l) + s.z * (z / l), [e / l, z / l])
        };
        let part = |i: u32| (ray(s, m.centroid[i as usize]).0.dot(m.normal[i as usize]), m.area[i as usize]);
        let side: f64 = tris.iter().map(|&i| part(i)).map(|(d, a)| d * a).sum();
        let sign = side.signum();
        // a few triangles may be turned by defects of the mesh, the vertices
        // tell whether they matter
        let (steep, whole) = tris
            .iter()
            .filter(|&&i| m.height[i as usize] > 2.0 * tol)
            .map(|&i| part(i))
            .fold((0.0, 0.0), |(b, w), (d, a)| (if d * sign < STEEP { b + a } else { b }, w + a));
        if steep > 0.002 * whole {
            return None;
        }
        let mean = all.iter().map(|&p| ray(s, p).1).fold([0.0; 2], |c, d| [c[0] + d[0], c[1] + d[1]]);
        s.sign = sign;
        s.s[1] = mean[1].atan2(mean[0]);
        Some(())
    };
    let heights = |s: &Surface| -> Vec<[f64; 4]> {
        (all.iter().map(|&p| (p, 1.0)).chain(extra.iter().map(|&p| (p, 1e-4))))
            .map(|(p, w)| {
                let ([u, v], q) = (s.params(p), s.local(p));
                let c = s.spine(u).0;
                [u, v, (q[0].hypot(q[1]) - c[0]).hypot(q[2] - c[1]), w]
            })
            .collect()
    };
    set(&mut s, rough, 1)?;
    let turns = if closed && follow { repeats(&heights(&start_like(start, &s)), tol) } else { vec![1] };
    let step = tris.iter().map(|&i| m.area[i as usize]).sum::<f64>() / tris.len() as f64;
    let step = (4.0 * step / 3f64.sqrt()).sqrt();
    for n in turns {
        if follow && set(&mut s, (rough / n).max(8), n).is_none() {
            continue;
        }
        let mut h = f64::INFINITY;
        loop {
            let q = heights(&s);
            let (vlo, vhi) = q.iter().fold((f64::MAX, f64::MIN), |(l, h), q| (l.min(q[1]), h.max(q[1])));
            let rho = q[..own].iter().map(|q| q[2]).sum::<f64>() / own as f64;
            let pad = 5.0 * tol + 0.01 * (vhi - vlo) * rho;
            let (origin, ext) = if closed {
                ([-PI, vlo - pad / rho], [2.0 * PI / n as f64, vhi - vlo + 2.0 * pad / rho])
            } else {
                let pad_u = pad / radius;
                ([ulo - pad_u, vlo - pad / rho], [uhi - ulo + 2.0 * pad_u, vhi - vlo + 2.0 * pad / rho])
            };
            h = if h.is_finite() { 0.75 * h } else { (ext[0] * radius).max(ext[1] * rho) };
            let cells = [
                ((ext[0] * radius / h).ceil() as usize).max(if closed { 4 } else { 1 }),
                ((ext[1] * rho / h).ceil() as usize).max(1),
            ];
            // as many unknowns as points would only reproduce the noise
            let unknowns = (cells[0] + if closed { 0 } else { 3 }) * (cells[1] + 3);
            if 5 * unknowns > 4 * (own + 16) {
                break;
            }
            let (mut q, mut pts) = (heights(&s), all.to_vec());
            let mut e = field(&mut s, &q, &pts, closed, cells, origin, ext, tol, n);
            for _ in 0..8 {
                let Some(off) = strays(&s, &pts, tol, step) else { break };
                let mut keep = off.iter().map(|o| !o).chain(std::iter::repeat(true));
                q.retain(|_| keep.next().unwrap());
                let mut keep = off.iter().map(|o| !o);
                pts.retain(|_| keep.next().unwrap());
                e = field(&mut s, &q, &pts, closed, cells, origin, ext, tol, n);
            }
            if e <= tol {
                s.slack = e;
                return Some(s);
            }
        }
    }
    None
}

/// The circle of `start` with the angles of `s`: waves of the spine show up in
/// the heights measured from there.
fn start_like(start: &Surface, s: &Surface) -> Surface {
    let mut t = start.clone();
    (t.sign, t.s[1]) = (s.sign, s.s[1]);
    t
}

/// Points at single defects of the mesh, if those explain all the points beside
/// the surface.
///
/// A defect pulls the fitted surface along, so points around it are off as
/// well; only the peaks of the distance are defects.  They have to be few,
/// lower than a quarter of a triangle side `step` and narrower than the mesh
/// resolves: single points or single rows, but no feature of some width and no
/// misfit along the border.
fn strays(s: &Surface, pts: &[V3], tol: f64, step: f64) -> Option<Vec<bool>> {
    let d: Vec<f64> = pts.par_iter().map(|&p| s.dist(p)).collect();
    let bad: Vec<usize> = (0..pts.len()).filter(|&i| d[i] > tol).collect();
    if bad.is_empty() || 50 * bad.len() > pts.len() {
        return None;
    }
    let near = |i: usize, j: usize| (pts[i] - pts[j]).norm() <= 2.0 * step;
    let peak = |i: usize| bad.iter().all(|&j| 2.0 * d[i] >= d[j] || !near(i, j));
    let peaks: Vec<usize> = bad.iter().copied().filter(|&i| peak(i)).collect();
    let single = |i: usize| {
        let row = peaks.iter().filter(|&&j| near(i, j)).count();
        d[i] <= 0.25 * step && 2 * row <= (0..pts.len()).filter(|&j| near(i, j)).count()
    };
    let mut off = vec![false; pts.len()];
    peaks.iter().for_each(|&i| off[i] = true);
    (100 * peaks.len() <= pts.len() && peaks.iter().all(|&i| single(i))).then_some(off)
}

/// Least squares heights for given cells; returns the largest distance.
///
/// A closed field covers `ext` and repeats `n` times around the axis.
#[allow(clippy::too_many_arguments)]
fn field(
    s: &mut Surface,
    q: &[[f64; 4]],
    pts: &[V3],
    closed: bool,
    cells: [usize; 2],
    origin: [f64; 2],
    ext: [f64; 2],
    tol: f64,
    n: usize,
) -> f64 {
    // A closed field is fitted with some cells repeated on both ends and then
    // cut: the influence of an end fades within a few cells.
    let over = if closed { 5 } else { 0 };
    let step = [ext[0] / cells[0] as f64, ext[1] / cells[1] as f64];
    let long = [cells[0] + 2 * over, cells[1]];
    let start = [origin[0] - over as f64 * step[0], origin[1]];
    let row = cells[1] + 3;
    let dim = (long[0] + 3) * row;
    let w = 3 * row + 4;
    let base = HeightField { net: vec![0.0; dim], cells: long, origin: start, step, closed: false, repeat: 1 };
    let (mut a, mut b) = (vec![0.0; dim * w], vec![0.0; dim]);
    let end = start[0] + step[0] * long[0] as f64;
    for p in q {
        let at = if closed { origin[0] + (p[0] - origin[0]).rem_euclid(ext[0]) } else { p[0] };
        for k in if closed { -2..=2 } else { 0..=0 } {
            let x = at + k as f64 * ext[0];
            if closed && !(start[0]..=end).contains(&x) {
                continue;
            }
            let ((i, u), (j, v)) = (base.locate(0, x), base.locate(1, p[1]));
            let (wu, wv) = (cubic(u), cubic(v));
            for x in 0..16 {
                let (cx, wx) = ((i + x / 4) * row + j + x % 4, p[3] * wu[x / 4] * wv[x % 4]);
                b[cx] += wx * p[2];
                for y in x..16 {
                    let cy = (i + y / 4) * row + j + y % 4;
                    a[cx * w + cy - cx] += wx * wu[y / 4] * wv[y % 4];
                }
            }
        }
    }
    let mut best = (f64::INFINITY, None);
    for stiff in [1e-2, 1e-4, 1e-6] {
        let (mut a, mut b) = (a.clone(), b.clone());
        let eps = stiff * q.len() as f64 / dim as f64;
        for c in 0..dim {
            a[c * w] += 1e-6 * eps;
            for (stride, ok) in [(row, c / row + 2 < long[0] + 3), (1, c % row + 2 < row)] {
                if ok {
                    for (x, wx) in [(0, 1.0), (1, -2.0), (2, 1.0)] {
                        for (y, wy) in [(0, 1.0), (1, -2.0), (2, 1.0)] {
                            if y >= x {
                                a[(c + x * stride) * w + (y - x) * stride] += eps * wx * wy;
                            }
                        }
                    }
                }
            }
        }
        if !band_solve(&mut a, w, &mut b) {
            continue;
        }
        let net = if closed {
            (0..(n * cells[0] + 3) * row).map(|c| b[(c / row % cells[0] + over) * row + c % row]).collect()
        } else {
            b
        };
        s.field = Some(Arc::new(HeightField { net, cells: [n * cells[0], cells[1]], origin, step, closed, repeat: n }));
        let e = s.max_dist(pts);
        if e < best.0 {
            best = (e, s.field.clone());
        }
        if e <= tol {
            break;
        }
    }
    s.field = best.1;
    if s.field.is_some() { best.0 } else { f64::INFINITY }
}

/// Field of a rounding between two surfaces: the distance from the centre over
/// the way along the edge and the angle.
///
/// `own` are the vertices with their coordinates and whether they are inside of
/// the patch.  Those on the border only support it weakly.  Vertices where
/// another surface takes part are left out, as long as they are few.  If the
/// rounding repeats after a `period`, all repetitions describe one together.
/// `even`: the radius is the same everywhere.
#[allow(clippy::too_many_arguments)]
pub fn heights(s: Surface, own: &[(V3, [f64; 3], bool)], closed: bool, period: Option<f64>, even: bool, area: f64, tol: f64) -> Option<Surface> {
    let r = s.s[0];
    let range = |k: usize| own.iter().fold((f64::MAX, f64::MIN), |(l, h), q| (l.min(q.1[k]), h.max(q.1[k])));
    let ((ulo, uhi), (vlo, vhi)) = (range(0), range(1));
    let (pad_u, pad_v) = (0.01 * (uhi - ulo), 0.02 * (vhi - vlo));
    let long = area / (r * (vhi - vlo)).max(1e-300);
    let v = [vlo - pad_v, vhi - vlo + 2.0 * pad_v];
    // no finer than the vertices
    let least = (area / own.len().max(1) as f64).sqrt();
    let Some(l) = period.filter(|l| closed || uhi - ulo > 1.2 * l) else {
        let u = if closed { [-PI, 2.0 * PI] } else { [ulo - pad_u, uhi - ulo + 2.0 * pad_u] };
        return resolved(s, own, closed, [u[0], v[0]], [u[1], v[1]], long, least, even, tol);
    };
    let start = if closed { -PI } else { ulo };
    // repetitions have their vertices in different places
    let least = if uhi - ulo > 4.0 * l { 0.5 * least } else { least };
    let mut s = resolved(s, own, true, [start, v[0]], [l, v[1]], long * l / (uhi - ulo), least, even, tol)?;
    // one after the other as often as needed
    let f = s.field.take()?;
    let row = f.cells[1] + 3;
    let before = if closed { 0.0 } else { (pad_u / f.step[0]).ceil() };
    let turns = (2.0 * PI / l).round() as usize;
    let count = if closed { turns * f.cells[0] } else { ((uhi + pad_u - ulo) / f.step[0] + before).ceil() as usize };
    let at = |i: usize| (i as i64 - before as i64).rem_euclid(f.cells[0] as i64) as usize;
    let net = (0..count + 3).flat_map(|i| (0..row).map(move |j| (i, j))).map(|(i, j)| f.net[at(i) * row + j]).collect();
    let origin = [f.origin[0] - before * f.step[0], f.origin[1]];
    s.field = Some(Arc::new(HeightField { net, cells: [count, f.cells[1]], origin, step: f.step, closed, repeat: count.div_ceil(f.cells[0]) }));
    Some(s)
}

/// The field with as few cells as possible, none smaller than `least`.
#[allow(clippy::too_many_arguments)]
fn resolved(mut s: Surface, own: &[(V3, [f64; 3], bool)], closed: bool, origin: [f64; 2], ext: [f64; 2], long: f64, least: f64, even: bool, tol: f64) -> Option<Surface> {
    let r = s.s[0];
    let count = own.iter().filter(|q| q.2).count();
    let mut h = (4.0 * r).min(long);
    // the finest field is no use if a coarser one leaves out as few
    let mut best: Option<(usize, Surface)> = None;
    loop {
        let cells = [((long / h).ceil() as usize).max(if closed { 4 } else { 1 }), ((ext[1] * r / h).ceil() as usize).max(1)];
        let unknowns = (cells[0] + if closed { 0 } else { 3 }) * (cells[1] + 3);
        if h < least || 5 * unknowns > 4 * (count + 16) {
            return best.map(|b| b.1);
        }
        let mut keep: Vec<bool> = vec![true; own.len()];
        for round in 0..12 {
            let used = || own.iter().zip(&keep).filter(|x| *x.1).map(|x| x.0);
            let mut q: Vec<[f64; 4]> = used().map(|q| [q.1[0], q.1[1], q.1[2], if q.2 { 1.0 } else { 1e-4 }]).collect();
            // Hardly any vertex tells where the rounding ends.  It touches its
            // sides there, so its distance from the centre is the radius if that
            // is the same everywhere.
            for v in [-0.25 * PI, 0.25 * PI] {
                if even && (origin[1]..=origin[1] + ext[1]).contains(&v) {
                    q.extend(used().map(|q| [q.1[0], v, r, 1e-2]));
                }
            }
            let pts: Vec<V3> = used().filter(|q| q.2).map(|q| q.0).collect();
            if 10 * pts.len() < 6 * count {
                break;
            }
            let e = field(&mut s, &q, &pts, closed, cells, origin, ext, tol, 1);
            if e <= tol {
                s.slack = e;
                // Cells that are too small meet every vertex and nothing in
                // between.  So the field has to predict vertices it does not know.
                let (known, asked): (Vec<_>, Vec<_>) = q.iter().zip(used()).enumerate().partition(|x| x.0 % 5 != 0 || !x.1.1.2);
                let mut part: Vec<[f64; 4]> = known.into_iter().map(|x| *x.1.0).collect();
                part.extend(&q[used().count()..]);
                let asked: Vec<V3> = asked.into_iter().map(|x| x.1.1.0).collect();
                let mut t = s.clone();
                field(&mut t, &part, &asked, closed, cells, origin, ext, tol, 1);
                let missed = if t.field.is_some() { asked.iter().filter(|&&q| t.dist(q) > 2.0 * tol).count() } else { asked.len() };
                // A refinement has to be justified, with two standard deviations
                // for small samples.  The first field has no better one to be
                // compared with; there the majority counts.
                let few = 0.05 * asked.len() as f64;
                let limit = if best.is_some() { few + 2.0 * few.sqrt() } else { 0.5 * asked.len() as f64 };
                if missed as f64 > limit {
                    return best.map(|b| b.1);
                }
                let left = count - pts.len();
                if left == 0 {
                    return Some(s);
                }
                if best.as_ref().is_none_or(|b| 5 * left < 4 * b.0) {
                    best = Some((left, s.clone()));
                }
                break;
            }
            let d: Vec<f64> = own.par_iter().map(|q| s.dist(q.0)).collect();
            let bad = d.iter().zip(own).filter(|x| x.1.2 && *x.0 > tol).count();
            // a few vertices far off spoil the first fits for all the others
            if round == 2 && 10 * bad > 4 * count {
                break;
            }
            let worst = d.iter().zip(own).zip(&keep).filter(|x| *x.1 && x.0.1.2).map(|x| *x.0.0).fold(0.0, f64::max);
            let limit = tol.max(0.2 * worst);
            keep.iter_mut().zip(&d).for_each(|(k, d)| *k = *d <= limit);
        }
        h *= 0.7;
    }
}

/// Patches around the axes of known surfaces.
pub fn blends(m: &Mesh, fac: &Facets, axes: &[Surface], free: &[bool], p: &Params) -> Vec<Patch> {
    if !p.enabled[Freeform as usize] || axes.is_empty() {
        return Vec::new();
    }
    let c_max = (1.05 * p.max_angle).cos();
    crate::segment::smooth_components(m, free, p.max_angle)
        .into_par_iter()
        .filter_map(|tris| {
            // a height field over a plane is simpler
            let n = mean_normal(m, &tris);
            if tris.len() < 16 || tris.iter().all(|&i| m.normal[i as usize].dot(n) > STEEP) {
                return None;
            }
            let mut extra = m.vertex_ids(&tris);
            for &i in &tris {
                for j in m.adj[i as usize] {
                    if j != NONE && m.normal[i as usize].dot(m.normal[j as usize]) > c_max {
                        extra.extend(m.t[j as usize]);
                    }
                }
            }
            extra.sort_unstable();
            extra.dedup();
            let extra: Vec<V3> = extra.into_iter().map(|i| m.v[i as usize]).collect();
            // The facets are off by their chord height.  A tenth of that is all
            // the vertices can tell about the surface between them.
            let mut chord: Vec<f64> = tris.iter().map(|&i| m.chord_at(i as usize)).collect();
            let mid = chord.len() / 2;
            let tol = p.tol.max(0.1 * *chord.select_nth_unstable_by(mid, f64::total_cmp).1);
            let s = axes.iter().find_map(|a| fit(m, &tris, &extra, a, tol));
            s.filter(|s| cost(s) < FACET * fac.count(&tris)).map(|s| (s, tris))
        })
        .collect()
}
