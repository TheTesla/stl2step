//! General surfaces: sweeps along rigid motions and freeform height fields.

use crate::linalg::{band_solve, solve, Sym3, V3};
use crate::mesh::{Mesh, NONE};
use crate::segment::{by_area, has_evidence, is_member, orientation, Facets, Params, Patch};
use crate::spline::{order_points, Spline};
use crate::surface::{cubic, motion_axis, HeightField, Surface, *};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

/// Moves points along the motion into the profile plane.
fn section(s: &Surface, pts: &[V3]) -> Vec<[f64; 2]> {
    pts.iter()
        .map(|&p| {
            let q = s.local(p);
            match s.kind {
                Revolution => [q[0].hypot(q[1]), q[2]],
                Helical => {
                    let (sn, cs) = (s.s[0] * q[2]).sin_cos();
                    [cs * q[0] + sn * q[1], cs * q[1] - sn * q[0]]
                }
                _ => [q[0], q[1]],
            }
        })
        .collect()
}

/// Improves the motion of a swept surface with a free profile.
///
/// Fitting profile and motion in turns converges slowly, because the profile
/// takes over a part of the misalignment.  Here the profile is eliminated: any
/// distance that depends on the position along the profile only may be
/// corrected by the profile, so just the disagreement of points with the same
/// position counts (variable projection).  Too few points per position leave
/// no choice but the alternation.
fn aligned(mut s: Surface, pts: &[V3], size: f64, rounds: usize) -> Surface {
    const BIN: usize = 12;
    let Some(prof) = s.profile.clone() else { return s };
    let n = 6 + s.kind.shapes();
    if pts.len() < 20 * BIN {
        return s.refine(pts, size, rounds, 0.0);
    }
    // rows: position, distance, derivatives; the linear trend along each bin
    // of the profile is taken out
    let rows = |s: &Surface| -> Vec<[f64; 10]> {
        let q = section(s, pts);
        let mut r: Vec<(f64, [f64; 10])> = (0..pts.len())
            .into_par_iter()
            .map(|i| {
                let (d, g) = s.gradient(pts[i], size);
                let mut r = [0.0; 10];
                r[0] = d;
                r[1..].copy_from_slice(&g);
                (prof.foot(q[i][0], q[i][1]), r)
            })
            .collect();
        r.sort_by(|a, b| a.0.total_cmp(&b.0));
        for b in r.chunks_mut(BIN) {
            let k = b.len() as f64;
            let u = b.iter().map(|e| e.0).sum::<f64>() / k;
            let uu = b.iter().map(|e| (e.0 - u).powi(2)).sum::<f64>();
            for c in 0..10 {
                let mean = b.iter().map(|e| e.1[c]).sum::<f64>() / k;
                let slope = b.iter().map(|e| (e.0 - u) * e.1[c]).sum::<f64>() / (uu + 1e-300);
                b.iter_mut().for_each(|e| e.1[c] -= mean + slope * (e.0 - u));
            }
        }
        r.into_iter().map(|e| e.1).collect()
    };
    let cost = |r: &[[f64; 10]]| r.iter().map(|r| r[0] * r[0]).sum::<f64>();
    let mut r = rows(&s);
    for _ in 0..8 {
        let mut a = vec![0.0; n * n];
        let mut b = vec![0.0; n];
        for r in &r {
            for i in 0..n {
                b[i] -= r[1 + i] * r[0];
                for j in 0..n {
                    a[i * n + j] += r[1 + i] * r[1 + j];
                }
            }
        }
        let tr: f64 = (0..n).map(|i| a[i * n + i]).sum();
        let old = cost(&r);
        let next = [1e-8, 1e-5, 1e-3].iter().find_map(|&lam| {
            let (mut m, mut d) = (a.clone(), b.clone());
            for i in 0..n {
                m[i * n + i] += lam * tr;
            }
            if !solve(&mut m, &mut d) {
                return None;
            }
            let t = s.moved(&d, size);
            let q = rows(&t);
            (cost(&q) < old).then_some((t, q))
        });
        let Some((t, q)) = next else { break };
        let done = cost(&q) > 0.9 * old;
        (s, r) = (t, q);
        if done {
            break;
        }
    }
    s
}

/// Drops ordered points beside the line most of their neighbours lie on.
///
/// Blends next to a swept surface scatter around the profile, while the points
/// of the sweep repeat it exactly.
///
/// Also returns the typical local scatter.
fn drop_outliers(q: Vec<[f64; 2]>, tol: f64) -> (Vec<[f64; 2]>, f64) {
    const W: usize = 21;
    if q.len() < 3 * W {
        return (q, 0.0);
    }
    let test = |i: usize| {
        let a = i.saturating_sub(W / 2).min(q.len() - W);
        let w = &q[a..a + W];
        let mut best = (f64::INFINITY, 0.0);
        for (x, y) in [(0, 20), (2, 17), (4, 19), (1, 14), (6, 20), (3, 12), (8, 18), (5, 15), (0, 11), (9, 20), (7, 16), (2, 10)] {
            let d = [w[y][0] - w[x][0], w[y][1] - w[x][1]];
            let l = d[0].hypot(d[1]);
            if !(l > 0.0) {
                continue;
            }
            let off = |p: &[f64; 2]| ((p[0] - w[x][0]) * d[1] - (p[1] - w[x][1]) * d[0]).abs() / l;
            let mut r: Vec<f64> = w.iter().map(off).collect();
            let med = *r.select_nth_unstable_by(W / 2, f64::total_cmp).1;
            if med < best.0 {
                best = (med, off(&q[i]));
            }
        }
        (best.1 <= (4.0 * best.0).max(tol), best.0)
    };
    let r: Vec<(bool, f64)> = (0..q.len()).map(test).collect();
    let mut m: Vec<f64> = r.iter().map(|r| r.1).collect();
    let mid = m.len() / 2;
    let scatter = *m.select_nth_unstable_by(mid, f64::total_cmp).1;
    (q.into_iter().zip(r).filter(|(_, r)| r.0).map(|(q, _)| q).collect(), scatter)
}

/// Profile spline of a swept surface from its vertices.  `rough` accepts that
/// some points do not belong to the sweep.
fn fit_profile(s: &Surface, pts: &[V3], tol: f64, rough: bool, most: usize) -> Option<Spline<2>> {
    let mut q = section(s, pts);
    if q.len() > 5000 && !rough {
        // Vertices repeat the points of an exact profile.  Skipping some would
        // lose points, so equal ones are taken once.
        let mut seen = std::collections::HashSet::new();
        q.retain(|q| seen.insert(q.map(|x| (2.0 * x / tol).round() as i64)));
    }
    if q.len() > 5000 {
        let step = q.len() / 5000 + 1;
        q = q.into_iter().step_by(step).collect();
    }
    // scattered points need coarse cells to look like a curve
    let ext = |k: usize| {
        let r = q.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |r, p| [r[0].min(p[k]), r[1].max(p[k])]);
        r[1] - r[0]
    };
    let cells = (ext(0).hypot(ext(1)) / (3.0 * tol)).clamp(40.0, 300.0) as usize;
    let o = order_points(&q, cells);
    let (mut q, closed, distinct) = o?;
    if distinct < 5 {
        return None;
    }
    if rough {
        let (r, scatter) = drop_outliers(q, tol);
        if scatter > 0.7 * tol {
            return None;
        }
        q = drop_outliers(r, tol).0;
    }
    if closed {
        q.push(q[0]);
    }
    // points that nearly coincide only add noise to the chord length
    let (mut lo, mut hi) = (q[0], q[0]);
    for p in &q {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let gap = crate::spline::dist(&lo, &hi) / 1200.0;
    let mut r = vec![q[0]];
    for p in &q[1..q.len() - 1] {
        if crate::spline::dist(p, &r[r.len() - 1]) > gap {
            r.push(*p);
        }
    }
    r.push(q[q.len() - 1]);
    if rough {
        // Scatter may shuffle neighbours, which folds the curve: sort along a
        // coarser fit.
        if let Some(c) = Spline::fit(&r, closed, 8.0 * tol, 60, false, true, distinct) {
            let n = r.len() - closed as usize;
            let mut at: Vec<(f64, [f64; 2])> = r[..n].iter().map(|q| (c.foot(q[0], q[1]), *q)).collect();
            at.sort_by(|a, b| a.0.total_cmp(&b.0));
            r = at.into_iter().map(|a| a.1).collect();
            if closed {
                r.push(r[0]);
            }
        }
    }
    let mut prof = Spline::fit(&r, closed, 0.8 * tol, most, false, rough, distinct).or_else(|| {
        // few exact rings: interpolate them
        (r.len() <= 200 && distinct + 1 >= r.len()).then(|| Spline::interpolate(&r, closed))
    })?;
    if !closed {
        prof.extend(s.kind == Revolution);
    }
    Some(prof)
}

/// Fits the profile of a swept surface once more if some of its points, which
/// joined it later, are off by more than twice the tolerance.
pub fn refit(s: &Surface, m: &Mesh, tris: &[u32], pts: &[V3], tol: f64) -> Option<Surface> {
    let off = |s: &Surface| pts.iter().filter(|&&q| s.dist(q) > 2.0 * tol).count();
    let old = off(s);
    if old == 0 || !matches!(s.kind, Extrusion | Revolution) {
        return None;
    }
    // Points of the section that many vertices share are certain, stray
    // vertices do not coincide.
    let key = |q: &[f64; 2]| q.map(|x| (2.0 * x / tol).round() as i64);
    let at: Vec<[i64; 2]> = section(s, pts).iter().map(key).collect();
    let mut count: HashMap<[i64; 2], usize> = HashMap::new();
    at.iter().for_each(|&k| *count.entry(k).or_default() += 1);
    let rows: Vec<V3> = pts.iter().zip(&at).filter(|(_, k)| count[*k] >= 8).map(|x| *x.0).collect();
    let mut ways = vec![(pts, false), (pts, true)];
    if 5 * rows.len() > 4 * pts.len() {
        ways.push((&rows, false));
    }
    ways.into_iter()
        .filter_map(|(q, rough)| {
            let mut n = s.clone();
            n.profile = Some(Arc::new(fit_profile(s, q, tol, rough, if rough { 90 } else { 160 })?));
            n.sign = orientation(&n, m, tris);
            Some((off(&n), n))
        })
        .min_by_key(|x| x.0)
        .filter(|x| 2 * x.0 < old)
        .map(|x| x.1)
}

fn snap(d: V3) -> V3 {
    let k = d.major();
    if d[k].abs() > 1.0 - 2e-5 {
        let mut e = V3::ZERO;
        e[k] = d[k].signum();
        return e;
    }
    d
}

#[derive(Clone, Copy)]
struct Motion {
    kind: Kind,
    p: V3,
    d: V3,
    /// Translation per radian.
    h: f64,
}

impl Motion {
    /// Velocity of a point.
    fn velocity(&self, x: V3) -> V3 {
        if self.kind == Extrusion {
            self.d
        } else {
            self.d * self.h + self.d.cross(x - self.p)
        }
    }

    /// Sine of the angle between surface and motion.
    fn error(&self, x: V3, n: V3) -> f64 {
        let v = self.velocity(x);
        v.dot(n).abs() / (v.norm() + 1e-300)
    }
}

fn pick(tris: &[u32], a: &[V3], max: usize) -> Vec<V3> {
    tris.iter().step_by(tris.len() / max + 1).map(|&i| a[i as usize]).collect()
}

fn normal_spread(m: &Mesh, tris: &[u32]) -> ([f64; 3], [V3; 3]) {
    let mut c = Sym3::default();
    tris.iter().for_each(|&i| c.add(m.smooth[i as usize], m.area[i as usize]));
    c.eigen()
}

/// Candidate motions of a patch.
fn motions(m: &Mesh, tris: &[u32], on: &[bool; 12]) -> Vec<Motion> {
    let (cen, nrm) = (pick(tris, &m.centroid, 3000), pick(tris, &m.smooth, 3000));
    let mid = cen.iter().fold(V3::ZERO, |a, &b| a + b) / cen.len() as f64;
    let (w, v) = normal_spread(m, tris);
    let mut out = Vec::new();
    if on[Extrusion as usize] && w[0] < 0.003 * w[1] {
        out.push(Motion { kind: Extrusion, p: mid, d: snap(v[0]), h: 0.0 });
    }
    if w[1] < 0.003 * w[2] {
        return out; // nearly flat: any axis would do
    }
    for which in 0..2 {
        let Some((p, d, h)) = motion_axis(&cen, &nrm, which) else { continue };
        if !p.is_finite() || (p - mid).norm() > 5.0 * m.size {
            continue;
        }
        if on[Revolution as usize] && h.abs() < 0.02 * m.size {
            out.push(Motion { kind: Revolution, p, d: snap(d), h: 0.0 });
        }
        if on[Helical as usize] && h.abs() > 1e-3 * m.size && h.abs() < 5.0 * m.size {
            out.push(Motion { kind: Helical, p, d: snap(d), h });
        }
    }
    out
}

fn refit_motion(k: Motion, m: &Mesh, tris: &[u32]) -> Option<Motion> {
    let (cen, nrm) = (pick(tris, &m.centroid, 4000), pick(tris, &m.smooth, 4000));
    if k.kind == Extrusion {
        let mid = cen.iter().fold(V3::ZERO, |a, &b| a + b) / cen.len() as f64;
        return Some(Motion { p: mid, d: snap(normal_spread(m, tris).1[0]), ..k });
    }
    let mut best: Option<(f64, Motion)> = None;
    for which in 0..2 {
        let (p, d, h) = motion_axis(&cen, &nrm, which)?;
        let n = Motion { kind: k.kind, p, d: snap(d), h: if k.kind == Revolution { 0.0 } else { h } };
        let e = cen.iter().zip(&nrm).map(|(&x, &q)| n.error(x, q)).sum::<f64>();
        if best.is_none_or(|b| e < 0.7 * b.0) {
            best = Some((e, n));
        }
    }
    best.map(|b| b.1)
}

/// Refines axis and pitch by minimising the scatter around the profile.
///
/// The motion estimated from facet normals is slightly inaccurate, but the
/// vertices are exact.  An error of the pitch grows with the distance from the
/// reference point, so the profile is first taken from a thin slice; then the
/// slice gets wider while motion and profile improve in turns.
fn polish(s: Surface, pts: &[V3], size: f64, tol: f64) -> Option<Surface> {
    let mut z: Vec<f64> = pts.iter().map(|&p| s.local(p)[2]).collect();
    z.sort_by(f64::total_cmp);
    // slices at the ends or through several branches do not work
    [0.5, 0.3, 0.7, 0.15, 0.85].iter().find_map(|q| {
        let mut t = s.clone();
        if s.kind != Extrusion {
            t.c += t.z * z[(q * (z.len() - 1) as f64) as usize];
        }
        polish_at(t, pts, size, tol)
    })
}

fn polish_at(mut s: Surface, pts: &[V3], size: f64, tol: f64) -> Option<Surface> {
    let height: Vec<f64> = pts.iter().map(|&p| s.local(p)[2].abs()).collect();
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&a, &b| height[a].total_cmp(&height[b]).then(a.cmp(&b)));
    let slice = |part: f64| -> Vec<V3> {
        let n = ((part * pts.len() as f64) as usize).max(pts.len().min(400));
        let step = n / 2500 + 1;
        order[..n].iter().step_by(step).map(|&i| pts[i]).collect()
    };
    let mut parts = vec![0.03, 0.1, 0.3];
    parts.resize(20, 0.9);
    let mut best = f64::INFINITY;
    let mut idle = 0;
    let mut good = 0;
    for (k, &part) in parts.iter().enumerate() {
        let few = slice(part);
        // the motion improves from slice to slice, so does the scatter
        let prof = [1.0, 4.0, 15.0, 60.0, 250.0, 1000.0].iter().take_while(|&&f| f * tol < 0.01 * size).find_map(|&f| fit_profile(&s, &few, f * tol, true, 90).map(|p| (p, f * tol)));
        let Some((p, t)) = prof else {
            if k > 1 || good == 0 && k > 0 {
                break;
            }
            continue;
        };
        good += 1;
        if k > 1 && t <= tol {
            // exact already; a wider slice might touch other surfaces
            s.profile = Some(Arc::new(p));
            return Some(s);
        }
        if k > 3 {
            // fewer nodes at the same scatter are progress as well
            let score = t * (1.0 + 1e-3 * p.nodes.len() as f64);
            idle = if score < 0.99 * best { 0 } else { idle + 1 };
            best = best.min(score);
            if t <= tol || idle > 3 {
                s.profile = Some(Arc::new(p));
                break;
            }
        }
        s.profile = Some(Arc::new(p));
        for next in [part, parts[(k + 1).min(19)]] {
            let mut wide = slice(next);
            // blends at the ends do not belong to the sweep
            let mut d: Vec<f64> = wide.iter().map(|&p| s.dist(p)).collect();
            let all = d.clone();
            let m = d.len() / 2;
            let lim = (4.0 * *d.select_nth_unstable_by(m, f64::total_cmp).1).max(2.0 * tol);
            let mut keep = all.iter().map(|&d| d <= lim);
            wide.retain(|_| keep.next().unwrap());
            s = aligned(s, &wide, size, 6);
        }
    }
    (good > 2).then_some(s)
}

/// Free triangles near the surface with agreeing normals around `seed`.
fn members(s: &Surface, m: &Mesh, seed: u32, free: &[bool], tol: f64, max_angle: f64) -> Vec<u32> {
    let limit = (0.6 * max_angle).max(0.45).cos();
    let ok = |i: usize| {
        free[i] && m.tri(i).iter().all(|&p| s.dist(p) <= tol) && s.sign * s.eval(m.centroid[i]).1.dot(m.normal[i]) > limit
    };
    if ok(seed as usize) {
        m.flood(seed, usize::MAX, |_, j| ok(j))
    } else {
        Vec::new()
    }
}

fn grow_motion(seed: u32, mut k: Motion, m: &Mesh, free: &[bool], p: &Params) -> Option<Patch> {
    let c_max = (1.05 * p.max_angle).cos();
    let mut last = 0;
    let mut tris = Vec::new();
    for sin_max in [0.12, 0.07, 0.05, 0.05] {
        tris = m.flood(seed, usize::MAX, |i, j| {
            free[j] && m.smooth[i].dot(m.smooth[j]) >= c_max && k.error(m.centroid[j], m.smooth[j]) <= sin_max
        });
        if tris.len() < 12 || 10 * tris.len() < 3 * last {
            return None;
        }
        last = tris.len();
        k = refit_motion(k, m, &tris)?;
    }
    finish(seed, k, tris, false, m, free, p)
}

/// Vertices that describe a patch.  Those on its border also belong to the
/// neighbour, for example to a fillet, and would bend the profile there.
/// Patches of few rows consist of border only.  In a CAD mesh the vertices of
/// the border are exact points of both surfaces, and none can be spared.
fn core(m: &Mesh, tris: &[u32]) -> Vec<V3> {
    let all = m.points(tris);
    if m.grid == 0.0 {
        return all;
    }
    let own: std::collections::HashSet<u32> = tris.iter().copied().collect();
    let inner = m.inner(tris, |j| own.contains(&(j as u32)));
    if 2 * inner.len() >= all.len() { inner } else { all }
}

/// Vertices from deep inside a patch, as deep as they still show the whole
/// profile.
///
/// A smooth blend leaves the sweep so slowly that several rows of it agree
/// with the motion.  A sweep repeats its profile, so rows at the border can be
/// given up as long as others show the same part of the profile.
fn deep(m: &Mesh, s: &Surface, tris: &[u32]) -> Vec<V3> {
    let mut best = core(m, tris);
    if m.grid == 0.0 {
        return best;
    }
    let edge = (tris.iter().map(|&i| m.area[i as usize]).sum::<f64>() / tris.len() as f64 * 4.0 / 3f64.sqrt()).sqrt();
    let cells = |pts: &[V3]| -> std::collections::HashSet<[i64; 2]> {
        section(s, pts).iter().map(|q| q.map(|x| (x / edge).floor() as i64)).collect()
    };
    let whole = cells(&m.points(tris));
    let mut own: std::collections::HashSet<u32> = tris.iter().copied().collect();
    for _ in 0..8 {
        let left: Vec<u32> = (own.iter().copied())
            .filter(|&i| m.t[i as usize].iter().all(|&v| m.around(v as usize).iter().all(|j| own.contains(j))))
            .collect();
        let pts = m.points(&left);
        let seen = cells(&pts);
        let shown = |c: &[i64; 2]| (-1..=1).any(|i| (-1..=1).any(|j| seen.contains(&[c[0] + i, c[1] + j])));
        if left.len() < 12 || !whole.iter().all(shown) {
            break;
        }
        best = pts;
        own = left.into_iter().collect();
    }
    best
}

/// Fits the profile to the triangles that agree with the motion and grows the
/// surface over everything on it.  With `known` the motion is already precise.
/// Number of distinct points of the section.
pub fn positions(s: &Surface, pts: &[V3], tol: f64) -> usize {
    let mut cells: Vec<[i64; 2]> = section(s, pts).iter().map(|q| q.map(|x| (x / (4.0 * tol)).round() as i64)).collect();
    cells.sort_unstable();
    cells.dedup();
    cells.len()
}

/// Alternates profile and motion fits without any outlier rejection.
fn polish_exact(mut s: Surface, pts: &[V3], size: f64, tol: f64) -> Surface {
    let mut any = false;
    // any first profile will do to improve the motion, which then allows a
    // better one
    for relax in [30.0, 120.0, 500.0, 2000.0, 30.0, 8.0, 2.0, 1.0, 1.0] {
        if any && relax > 30.0 {
            continue;
        }
        if relax > 30.0 && relax * tol > 0.02 * size {
            continue;
        }
        match fit_profile(&s, pts, relax * tol, false, 160) {
            Some(p) => s.profile = Some(Arc::new(p)),
            None if any && relax < 30.0 => break,
            None => continue,
        }
        any = true;
        s = aligned(s, pts, size, 4);
    }
    s
}

/// Keeps what really fits, refits and grows over everything that fits, with
/// falling tolerance.
#[allow(clippy::too_many_arguments)]
fn settle(mut s: Surface, pts: &[V3], seed: u32, known: bool, rough: bool, m: &Mesh, free: &[bool], p: &Params) -> Vec<Patch> {
    let mut pts = pts.to_vec();
    let mut stages: Vec<Patch> = Vec::new();
    for relax in [4.0, 2.0, 1.5, 1.0] {
        let Some(q) = fit_profile(&s, &pts, relax * p.tol, rough, if rough { 90 } else { 160 }) else { continue };
        s.profile = Some(Arc::new(q));
        s.sign = s.eval(m.centroid[seed as usize]).1.dot(m.normal[seed as usize]).signum();
        let tris = members(&s, m, seed, free, relax * p.tol, p.max_angle);
        if tris.len() < 12 {
            break;
        }
        pts = core(m, &tris);
        stages.push((s.clone(), tris));
        if !known {
            let few: Vec<V3> = pts.iter().copied().step_by(pts.len() / 2500 + 1).collect();
            s = aligned(s, &few, m.size, 5);
        }
    }
    stages
}

/// The most precise description that does not lose a part of the surface;
/// vertices of some meshes are less exact than their number format.
fn precise(stages: &[Patch]) -> Option<usize> {
    let most = stages.iter().map(|g| g.1.len()).max()?;
    stages.iter().rposition(|g| 10 * g.1.len() >= 9 * most)
}

/// Surface of closed form with the motion of a sweep: a straight profile gives
/// a cylinder, cone or plane, a circular one a torus, sphere or cylinder.
fn closed_form(s: &Surface, m: &Mesh, tris: &[u32], p: &Params) -> Option<Patch> {
    let pts = m.points(tris);
    let few: Vec<V3> = pts.iter().copied().step_by(pts.len() / 2000 + 1).collect();
    let q = section(s, &few);
    let n = q.len() as f64;
    let mean = [0, 1].map(|k| q.iter().map(|q| q[k]).sum::<f64>() / n);
    let size = q.iter().map(|q| crate::spline::dist(q, &mean)).fold(0.0, f64::max);
    let near = 8.0 * p.tol + 0.02 * size;
    let mut tries: Vec<Surface> = Vec::new();
    let mut offer = |kind: Kind, c: V3, z: V3, shape: [f64; 3]| {
        if p.enabled[kind as usize] {
            let mut t = Surface::new(kind, c, z);
            t.s = shape;
            tries.push(t);
        }
    };
    // direction of the largest extent
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for q in &q {
        let d = [q[0] - mean[0], q[1] - mean[1]];
        (xx, xy, yy) = (xx + d[0] * d[0], xy + d[0] * d[1], yy + d[1] * d[1]);
    }
    let w = 0.5 * (2.0 * xy).atan2(xx - yy);
    let (e, f) = ([w.cos(), w.sin()], [-w.sin(), w.cos()]);
    let straight = q.iter().all(|q| ((q[0] - mean[0]) * f[0] + (q[1] - mean[1]) * f[1]).abs() <= near);
    // circle by linear least squares relative to the mean
    let mut a = [0.0; 9];
    let mut b = [0.0; 3];
    for q in &q {
        let r = [(q[0] - mean[0]) / size, (q[1] - mean[1]) / size, 1.0];
        for i in 0..3 {
            b[i] += r[i] * (r[0] * r[0] + r[1] * r[1]);
            for j in 0..3 {
                a[3 * i + j] += r[i] * r[j];
            }
        }
    }
    let circle = solve(&mut a, &mut b).then(|| {
        let c = [0.5 * b[0], 0.5 * b[1]];
        ([mean[0] + size * c[0], mean[1] + size * c[1]], size * (b[2] + c[0] * c[0] + c[1] * c[1]).max(0.0).sqrt())
    });
    let circle = circle.filter(|(c, r)| q.iter().all(|q| (crate::spline::dist(q, c) - r).abs() <= near));
    if s.kind == Revolution {
        if straight {
            if e[1].abs() < 0.02 {
                offer(Plane, s.c + s.z * mean[1], s.z, [0.0; 3]);
            }
            if e[0].abs() < 0.02 {
                offer(Cylinder, s.c + s.z * mean[1], s.z, [mean[0], 0.0, 0.0]);
            }
            if e[0].abs() > 1e-6 && e[1].abs() > 1e-6 {
                offer(Cone, s.c + s.z * mean[1], s.z, [mean[0], (e[0] / e[1]).atan(), 0.0]);
            }
        }
        if let Some((c, r)) = circle {
            if c[0].abs() <= 8.0 * near {
                offer(Sphere, s.c + s.z * c[1], s.z, [r, 0.0, 0.0]);
            }
            offer(Torus, s.c + s.z * c[1], s.z, [c[0], r, 0.0]);
        }
    } else if s.kind == Extrusion {
        if straight {
            offer(Plane, s.c + s.x * mean[0] + s.y * mean[1], s.x * f[0] + s.y * f[1], [0.0; 3]);
        }
        if let Some((c, r)) = circle {
            offer(Cylinder, s.c + s.x * c[0] + s.y * c[1], s.z, [r, 0.0, 0.0]);
        }
    }
    tries.into_iter().find_map(|mut t| {
        if !t.valid(5.0 * m.size) {
            return None;
        }
        t = if t.kind == Plane { crate::surface::plane(&pts) } else { t.refine(&few, m.size, 25, p.tol) };
        t.sign = orientation(&t, m, tris);
        let own: Vec<u32> = tris.iter().copied().filter(|&i| is_member(&t, m, i as usize, p.tol, p.max_angle)).collect();
        (t.valid(m.size) && 20 * own.len() >= 19 * tris.len() && has_evidence(&t, m, &own, p.tol)).then_some((t, own))
    })
}

/// Triangles connected with `tris` beside the profile of a sweep.
///
/// Where it is known already they have to lie on it: a rounding leads away from
/// the surface so slowly that its first triangles must not have a say there.
/// Elsewhere it is off by less than the mesh is.
fn beside(t: &Surface, known: &[u32], tris: &[u32], m: &Mesh, free: &[bool], p: &Params) -> Option<Vec<u32>> {
    let c = t.profile.as_ref()?;
    let (from, long) = (c.nodes[0].u, c.nodes[c.nodes.len() - 1].u - c.nodes[0].u);
    let bins = (2.0 * long / (m.grid * stretch(t, m, tris))).ceil().clamp(1.0, 1e5) as usize;
    let bin = |q: &[f64; 2]| (((c.foot(q[0], q[1]) - from) / long * bins as f64) as usize).min(bins - 1);
    let mut told = vec![0; bins];
    let on: Vec<V3> = m.points(known).into_iter().filter(|&q| t.dist(q) <= p.tol).collect();
    let at: Vec<usize> = section(t, &on).par_iter().map(bin).collect();
    at.into_iter().for_each(|b| told[b] += 1);
    let near = |q: V3| {
        let d = t.dist(q);
        d <= 2.0 * p.tol || d <= 0.25 * m.grid && told[bin(&section(t, &[q])[0])] < 3
    };
    let mut own = vec![false; m.t.len()];
    tris.iter().for_each(|&i| own[i as usize] = true);
    let mut wide = tris.to_vec();
    let mut k = 0;
    while k < wide.len() {
        for j in m.adj[wide[k] as usize] {
            if j != NONE && free[j as usize] && !own[j as usize] {
                own[j as usize] = m.tri(j as usize).iter().all(|&q| near(q));
                if own[j as usize] {
                    wide.push(j);
                }
            }
        }
        k += 1;
    }
    Some(wide)
}

/// Completes the profile of a sweep on a mesh whose vertices are exact.
///
/// Where the profile bends within less than a cell, triangles cut across the
/// bend.  They are tilted too much to count as members, so the surface ends
/// there or knows nothing about that stretch.  Their vertices lie on it all the
/// same.  The profile is prolonged step by step, as far as vertices confirm it.
fn complete(s: &Surface, tris: &[u32], m: &Mesh, free: &[bool], p: &Params) -> Option<Patch> {
    if m.grid == 0.0 {
        return None;
    }
    let mut best: Option<Patch> = None;
    for _ in 0..40 {
        let (s, tris) = best.as_ref().map_or((s, tris), |g| (&g.0, &g.1[..]));
        let mut t = s.clone();
        if t.profile.as_ref().is_some_and(|c| !c.closed) {
            let c = Arc::make_mut(t.profile.as_mut().unwrap());
            c.prolong(m.grid * stretch(s, m, tris), s.kind == Helical, s.kind == Revolution);
        }
        // A profile that has just been closed cuts across what lay between its
        // ends; there it is fitted again with the vertices found beside it.
        let (mut wide, mut fit) = (tris.to_vec(), None);
        for _ in 0..4 {
            let old = wide.len();
            wide = beside(&t, &wide, tris, m, free, p)?;
            let pts = m.points(&wide);
            fit = [2.0, 1.0].iter().try_for_each(|relax| {
                t.profile = Some(Arc::new(fit_profile(&t, &pts, relax * p.tol, true, 320)?));
                Some(())
            });
            let closed = t.profile.as_ref().is_some_and(|c| c.closed) && s.profile.as_ref().is_some_and(|c| !c.closed);
            if fit.is_none() || !closed || wide.len() == old {
                break;
            }
        }
        // the new profile may run the other way round
        t.sign = orientation(&t, m, tris);
        let fits = |i: &u32| is_member(&t, m, *i as usize, p.tol, p.max_angle);
        let more: Vec<u32> = wide.par_iter().copied().filter(fits).collect();
        // slivers came along without being members, they do not count
        let had = tris.par_iter().filter(|&&i| is_member(s, m, i as usize, p.tol, p.max_angle)).count();
        // a single row of triangles is no reason for another round
        let done = more.len() * 200 <= had * 201 || t.profile.as_ref().is_some_and(|c| c.closed);
        // The same smooth curve goes on with nodes about as dense as before.
        // Around a corner it takes many more; there another surface begins.
        let dense = |s: &Surface| {
            s.profile.as_ref().map_or(0.0, |c| c.nodes.len() as f64 / (c.nodes[c.nodes.len() - 1].u - c.nodes[0].u))
        };
        if fit.is_none() || more.len() <= had || dense(&t) > 2.0 * dense(s) {
            break;
        }
        best = Some((t, more));
        if done {
            break;
        }
    }
    best
}

/// Fits a sweep once more together with patches elsewhere that nearly lie on it.
///
/// Axis and pitch follow from one patch alone only as exactly as this one
/// reaches; on the other side of the part they are already off.
pub fn spread(s: &Surface, m: &Mesh, own: &[u32], open: &[bool], p: &Params) -> Option<Surface> {
    s.profile.as_ref()?;
    let on = |s: &Surface, tol: f64| -> Vec<bool> {
        (0..m.t.len()).into_par_iter().map(|i| open[i] && is_member(s, m, i, tol, p.max_angle)).collect()
    };
    let count = |s: &Surface| on(s, p.tol).iter().filter(|x| **x).count();
    let mut most = count(s) + own.len() / 50 + 30;
    let mut best = None;
    let mut t = s.clone();
    for relax in [16.0, 8.0, 4.0, 2.0] {
        let near = on(&t, relax * p.tol);
        let mut wide = own.to_vec();
        for c in crate::segment::smooth_components(m, &near, p.max_angle) {
            if c.len() >= 30 {
                wide.extend(c);
            }
        }
        if wide.len() < own.len() + 30 {
            break;
        }
        let pts = core(m, &wide);
        let few: Vec<V3> = pts.iter().copied().step_by(pts.len() / 4000 + 1).collect();
        t.profile = Some(Arc::new(fit_profile(&t, &pts, 0.5 * relax * p.tol, true, 320)?));
        t = aligned(t, &few, m.size, 5);
        t.profile = Some(Arc::new(fit_profile(&t, &pts, p.tol, true, 320)?));
        t.sign = orientation(&t, m, own);
        let kept = own.iter().filter(|&&i| is_member(&t, m, i as usize, p.tol, p.max_angle)).count();
        let now = count(&t);
        if now > most && 10 * kept >= 9 * own.len() {
            most = now;
            best = Some(t.clone());
        }
    }
    best
}

/// Turns points of a section by `k` of `n` parts around `c`.
fn turned(q: [f64; 2], c: [f64; 2], k: usize, n: usize) -> [f64; 2] {
    let (sn, cs) = (2.0 * PI * k as f64 / n as f64).sin_cos();
    let (x, y) = (q[0] - c[0], q[1] - c[1]);
    [c[0] + cs * x - sn * y, c[1] + sn * x + cs * y]
}

/// Spline through points that lie close to a known one.
fn in_order(c: &Spline<2>, mut q: Vec<[f64; 2]>, tol: f64, most: usize) -> Option<Spline<2>> {
    let mut at: Vec<(f64, [f64; 2])> = q.par_iter().map(|q| (c.foot(q[0], q[1]), *q)).collect();
    at.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    q = at.into_iter().map(|a| a.1).collect();
    // points that nearly coincide only add noise to the length
    let long: f64 = q.windows(2).map(|w| crate::spline::dist(&w[0], &w[1])).sum();
    let gap = (0.25 * long / q.len() as f64).max(4.0 * tol);
    q.dedup_by(|b, a| crate::spline::dist(a, b) < gap);
    if c.closed {
        q.push(q[0]);
    }
    let n = q.len();
    let fit = [false, true].into_iter().find_map(|rough| Spline::fit(&q, c.closed, 0.8 * tol, most, false, rough, n));
    fit.map(|mut f| {
        if !c.closed {
            f.extend(false);
        }
        f
    })
}

/// Describes teeth, lobes and flutes together if the profile repeats them.
///
/// Between two vertices nothing is known about a profile, but the vertices of
/// every tooth lie in other places.  On top of each other they tell it many
/// times more precisely, and the centre as well.
pub fn repeated(s: &Surface, m: &Mesh, tris: &[u32], p: &Params) -> Option<Surface> {
    let c = s.profile.as_ref().filter(|_| m.grid > 0.0 && matches!(s.kind, Extrusion | Helical))?;
    let mut mid = if s.kind == Extrusion { crate::pattern::centre(c) } else { [0.0; 2] };
    let near = 0.25 * m.grid;
    const N: usize = 360;
    let line: Vec<[f64; 2]> = (0..N).map(|i| c.at(i as f64 / N as f64)).collect();
    let r: Vec<f64> = line.iter().map(|q| crate::spline::dist(q, &mid)).collect();
    let (lo, hi) = r.iter().fold((f64::MAX, 0.0), |(a, b): (f64, f64), &r| (a.min(r), b.max(r)));
    // a circle repeats itself any number of times
    if hi - lo < 10.0 * p.tol {
        return None;
    }
    let ends = [c.at(0.0), c.at(1.0)];
    let fits = |n: usize| {
        // a small turn hardly changes anything, several of them do
        (1..n).step_by(n / 12 + 1).all(|k| {
            let d = line.iter().map(|&q| turned(q, mid, k, n)).filter_map(|q| {
                let d = c.distance(q[0], q[1]).0.abs();
                // an open profile turns away beyond its ends
                let foot = c.value(c.foot(q[0], q[1])).0;
                let beyond = !c.closed && ends.iter().any(|e| crate::spline::dist(e, &foot) <= near);
                (!beyond).then_some(d <= near.min(0.1 * (hi - lo)))
            });
            let (on, all) = d.fold((0, 0), |(on, all), x| (on + x as usize, all + 1));
            100 * on >= 99 * all
        })
    };
    let n = (if c.closed { 2 } else { 6 }..401usize).into_par_iter().rev().find_first(|&n| fits(n))?;
    // every vertex once
    let mut q = section(s, &m.points(tris));
    let key = |q: &[f64; 2]| q.map(|x| (4.0 * x / p.tol).round() as i64);
    q.sort_unstable_by_key(key);
    q.dedup_by_key(|q| key(q));
    let mut t = s.clone();
    let around = |mid: [f64; 2]| -> Vec<(usize, [f64; 2])> {
        (q.iter().flat_map(|&q| (0..n).map(move |k| (k, turned(q, mid, k, n)))))
            .filter(|(k, q)| *k == 0 || c.distance(q[0], q[1]).0.abs() <= near)
            .collect()
    };
    // the centre first, by the profile as it is known
    const TOL: [f64; 7] = [0.0, 0.0, 0.0, 4.0, 2.0, 1.0, 1.0];
    for (round, relax) in TOL.into_iter().enumerate() {
        let all = around(mid);
        if relax > 0.0 {
            let g = in_order(t.profile.as_ref()?, all.iter().map(|x| x.1).collect(), relax * p.tol, 24 * n + 160);
            match g {
                Some(g) => t.profile = Some(Arc::new(g)),
                None if round + 2 < TOL.len() => {}
                None => return None,
            }
        }
        if round + 1 == TOL.len() {
            break;
        }
        if s.kind == Helical {
            continue;
        }
        // moving the centre by e moves the k-th copy by (1 - turn) e
        let f = t.profile.as_ref()?;
        let rows: Vec<([f64; 2], f64)> = all
            .par_iter()
            .filter(|x| x.0 > 0)
            .map(|(k, q)| {
                let (d, x, y) = f.distance(q[0], q[1]);
                let g = [x, y];
                let (sn, cs) = (2.0 * PI * *k as f64 / n as f64).sin_cos();
                ([g[0] * (1.0 - cs) - g[1] * sn, g[0] * sn + g[1] * (1.0 - cs)], d)
            })
            .filter(|x| x.1.abs() <= near)
            .collect();
        let (mut a, mut b) = ([0.0; 4], [0.0; 2]);
        for (g, d) in &rows {
            for i in 0..2 {
                b[i] -= g[i] * d;
                (0..2).for_each(|j| a[2 * i + j] += g[i] * g[j]);
            }
        }
        if !solve(&mut a, &mut b) {
            return None;
        }
        (0..2).for_each(|k| mid[k] += b[k]);
    }
    t.sign = orientation(&t, m, tris);
    let count = |s: &Surface| tris.par_iter().filter(|&&i| is_member(s, m, i as usize, p.tol, p.max_angle)).count();
    (100 * count(&t) >= 98 * count(s)).then_some(t)
}

/// Length in the section per length along the surface: a step along the axis of
/// a screw motion is a much longer way in the section.
pub fn stretch(s: &Surface, m: &Mesh, tris: &[u32]) -> f64 {
    if s.kind != Helical {
        return 1.0;
    }
    let reach = m.points(tris).iter().map(|&q| s.local(q)).map(|q| q[0].hypot(q[1])).fold(0.0, f64::max);
    (1.0 + (s.s[0] * reach).powi(2)).sqrt()
}

fn finish(seed: u32, k: Motion, tris: Vec<u32>, known: bool, m: &Mesh, free: &[bool], p: &Params) -> Option<Patch> {
    let mut s = Surface::new(k.kind, k.p, k.d);
    let mut pts = core(m, &tris);
    // reference point in the middle of the patch
    let z = pts.iter().map(|&q| s.local(q)[2]).sum::<f64>() / pts.len() as f64;
    if k.kind != Extrusion {
        s.c += s.z * z;
    }
    if k.kind == Helical {
        if k.h.abs() < 1e-4 * m.size {
            return None;
        }
        s.s[0] = 1.0 / k.h;
    }
    pts = deep(m, &s, &tris);
    // clean meshes of few exact rings first, there every point counts
    let whole = tris.len();
    let mut stages = if known {
        settle(s.clone(), &pts, seed, true, false, m, free, p)
    } else {
        let few: Vec<V3> = pts.iter().copied().step_by(pts.len() / 2500 + 1).collect();
        settle(polish_exact(s.clone(), &few, m.size, p.tol), &pts, seed, false, false, m, free, p)
    };
    // every profile point belongs to several vertices there
    let clean = |g: &Patch| 10 * g.1.len() >= 9 * whole && 3 * positions(&g.0, &m.points(&g.1), p.tol) <= 2 * m.points(&g.1).len();
    if !precise(&stages).is_some_and(|i| clean(&stages[i])) {
        if !known {
            match polish(s.clone(), &pts, m.size, p.tol) {
                Some(t) => s = t,
                None if stages.is_empty() => return None,
                None => {}
            }
            if s.profile.is_some() {
                // blends at the ends would spoil the profile
                pts.retain(|&q| s.dist(q) <= 6.0 * p.tol);
            }
            if pts.len() < 12 {
                return None;
            }
        }
        // without the rejection of outliers the surface may still be larger
        let count = |g: &[Patch]| precise(g).map_or(0, |i| g[i].1.len());
        let robust = settle(s, &pts, seed, known, true, m, free, p);
        if count(&robust) >= count(&stages) {
            stages = robust;
        }
    }
    let i = precise(&stages)?;
    let (mut s, mut tris) = stages.swap_remove(i);
    if let Some(g) = complete(&s, &tris, m, free, p) {
        (s, tris) = g;
    }
    // The profile is an approximation; a stretch that misses the tolerance by
    // a little would leave a gap in the surface.
    let wide = members(&s, m, seed, free, 2.0 * p.tol, p.max_angle);
    if wide.len() > tris.len() {
        tris = wide;
    }
    let pts = m.points(&tris);
    s.sign = orientation(&s, m, &tris);
    // a sweep must repeat its profile, otherwise any patch would qualify
    let n = positions(&s, &pts, p.tol).min(s.profile.as_ref()?.nodes.len());
    // Motions with many degrees of freedom fit almost any small patch of a
    // blend, so they need more evidence.
    let least = match (s.kind, p.loose) {
        (Helical, true) => 250,
        (Helical, false) => 60,
        (Revolution, true) => 80,
        _ => 12,
    };
    if pts.len() < 2 * n || tris.len() < least {
        return None;
    }
    closed_form(&s, m, &tris, p).or(Some((s, tris)))
}

/// Motions that many triangles of the whole part agree with.
///
/// Threads and turned shapes are often interrupted, and single pieces are too
/// small to reveal the axis.  Local patches propose motions; then only the
/// triangles that agree better and better take part in the estimate.
fn common_motions(m: &Mesh, free: &[bool], known: &[V3], p: &Params) -> Vec<Motion> {
    let ids: Vec<u32> = (0..m.t.len() as u32).filter(|&i| free[i as usize]).collect();
    if ids.len() < 50 {
        return Vec::new();
    }
    let sample: Vec<u32> = ids.iter().copied().step_by(ids.len() / 6000 + 1).collect();
    let c_max = (1.05 * p.max_angle).cos();
    let mut seeds: Vec<(u32, usize)> = Vec::new();
    for i in 0..24 {
        let s = ids[(2 * i + 1) * ids.len() / 48];
        seeds.extend([150, 1000, 6000].map(|n| (s, n)));
    }
    let mut start: Vec<Motion> = seeds
        .par_iter()
        .flat_map_iter(|&(s, n)| {
            let t = m.flood(s, n, |i, j| free[j] && m.normal[i].dot(m.normal[j]) >= c_max);
            if t.len() < 12 { Vec::new() } else { motions(m, &t, &p.enabled) }
        })
        .collect();
    start.extend(motions(m, &sample, &p.enabled));
    if p.enabled[Extrusion as usize] && m.grid > 0.0 {
        // walls stand on the planes of a part and run along its axes; between
        // blends at both ends a patch does not show that by itself
        let mid = sample.iter().fold(V3::ZERO, |a, &i| a + m.centroid[i as usize]) / sample.len() as f64;
        start.extend(known.iter().map(|&d| Motion { kind: Extrusion, p: mid, d, h: 0.0 }));
    }
    let mut found: Vec<(usize, Motion)> = start
        .into_par_iter()
        .filter_map(|mut k| {
            let mut n = 0;
            for sin_max in [0.3, 0.2, 0.12, 0.07, 0.04, 0.025, 0.02, 0.02] {
                let on: Vec<u32> = sample
                    .iter()
                    .copied()
                    .filter(|&i| k.error(m.centroid[i as usize], m.smooth[i as usize]) <= sin_max)
                    .collect();
                n = on.len();
                if n < 30 || 50 * n < sample.len() {
                    return None;
                }
                k = refit_motion(k, m, &on)?;
            }
            // Blends spread their errors evenly, true members gather at zero:
            // tightening the limit removes the bias of the former.
            let err = |k: &Motion, i: u32| k.error(m.centroid[i as usize], m.smooth[i as usize]);
            let mut limit = 0.02;
            let least = n / 4;
            for _ in 0..12 {
                let mut e: Vec<f64> = sample.iter().map(|&i| err(&k, i)).filter(|&e| e <= limit).collect();
                if e.len() < least.max(30) {
                    break;
                }
                let mid = e.len() / 2;
                limit = (2.2 * *e.select_nth_unstable_by(mid, f64::total_cmp).1).clamp(0.002, limit);
                let on: Vec<u32> = sample.iter().copied().filter(|&i| err(&k, i) <= limit).collect();
                if on.len() < least.max(30) {
                    break;
                }
                k = refit_motion(k, m, &on)?;
            }
            if k.kind == Helical && k.h.abs() < 1e-3 * m.size {
                return None; // rather a surface of revolution
            }
            let n = sample.iter().filter(|&&i| err(&k, i) <= 0.006).count();
            Some((n, k))
        })
        .collect();
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    let mut out: Vec<Motion> = Vec::new();
    for (_, k) in found {
        let same = |o: &Motion| {
            o.kind == k.kind
                && sample.iter().step_by(37).all(|&i| {
                    let x = m.centroid[i as usize];
                    let (a, b) = (o.velocity(x).unit(), k.velocity(x).unit());
                    a.cross(b).norm() < 0.003
                })
        };
        if out.len() < 8 && !out.iter().any(same) {
            out.push(k);
        }
    }
    out
}

/// Splits triangles into separate branches of the profile.
///
/// The bore and the thread of a hollow screw follow the same motion and are
/// connected through blends, but their profiles are different curves.
///
/// Cells need `share` of the typical filling: high values cut thin
/// connections and remove blends.
fn branches(k: Motion, m: &Mesh, tris: Vec<u32>, share: f64) -> Vec<Vec<u32>> {
    let mut s = Surface::new(k.kind, k.p, k.d);
    if k.kind == Helical {
        s.s[0] = 1.0 / k.h;
    }
    let q = section(&s, &tris.iter().flat_map(|&i| m.tri(i as usize)).collect::<Vec<_>>());
    let (mut lo, mut hi) = (q[0], q[0]);
    for p in &q {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let cell = crate::spline::dist(&lo, &hi) / 90.0 + 1e-12;
    // coarse triangles cover many cells
    let cover = |t: &[[f64; 2]]| {
        let mut c: Vec<[i32; 2]> = Vec::new();
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let n = (crate::spline::dist(&a, &b) / cell).ceil().max(1.0) as usize;
            for j in 0..n {
                let w = j as f64 / n as f64;
                c.push([0, 1].map(|k| ((a[k] + w * (b[k] - a[k]) - lo[k]) / cell) as i32));
            }
        }
        c.sort_unstable();
        c.dedup();
        c
    };
    let cells: Vec<Vec<[i32; 2]>> = q.chunks(3).map(cover).collect();
    let mut count: std::collections::BTreeMap<[i32; 2], u32> = Default::default();
    cells.iter().flatten().for_each(|&c| *count.entry(c).or_default() += 1);
    let mut c: Vec<u32> = count.values().copied().collect();
    let mid = c.len() * 3 / 4;
    let least = ((*c.select_nth_unstable(mid).1 as f64 * share) as u32).max(2);
    // connected groups of well filled cells
    let mut group: std::collections::HashMap<[i32; 2], usize> = Default::default();
    let mut n = 0;
    for (&start, &x) in &count {
        if x < least || group.contains_key(&start) {
            continue;
        }
        let mut todo = vec![start];
        group.insert(start, n);
        while let Some(a) = todo.pop() {
            for d in 0..9 {
                let b = [a[0] + d % 3 - 1, a[1] + d / 3 - 1];
                if count.get(&b).is_some_and(|&x| x >= least) && !group.contains_key(&b) {
                    group.insert(b, n);
                    todo.push(b);
                }
            }
        }
        n += 1;
    }
    let mut out = vec![Vec::new(); n];
    for (c, &i) in cells.iter().zip(&tris) {
        if let Some(&g) = c.iter().find_map(|c| group.get(c)) {
            out[g].push(i);
        }
    }
    out.retain(|g| 50 * g.len() > tris.len() && g.len() >= 12);
    out
}

/// Walls along a known direction on a mesh whose vertices are exact.
///
/// The vertices of such a wall stand in columns, and triangles connect every
/// column with the next one.  That gives the profile with its order, however
/// strongly it is curved: where the mesh is as coarse as a bend, neighbouring
/// facets look like a crease.  A real corner shows up in the profile itself:
/// there a point is off the curve through its neighbours.
fn walls(d: V3, m: &Mesh, todo: &mut [bool], p: &Params, out: &mut Vec<Patch>) {
    if m.grid == 0.0 || !p.enabled[Extrusion as usize] {
        return;
    }
    let mid = m.v.iter().fold(V3::ZERO, |a, &b| a + b) / m.v.len() as f64;
    let mut s = Surface::new(Extrusion, mid, d);
    let along = |i: usize| {
        let t = m.tri(i);
        let l = (0..3).map(|k| (t[k] - t[(k + 1) % 3]).norm()).fold(0.0, f64::max);
        m.normal[i].dot(d).abs() * l <= 6.0 * p.noise
    };
    let on: Vec<bool> = (0..m.t.len()).into_par_iter().map(|i| todo[i] && along(i)).collect();
    // columns: vertices with the same place in the section
    let mut ids: Vec<u32> = (0..m.t.len()).filter(|&i| on[i]).flat_map(|i| m.t[i]).collect();
    ids.sort_unstable();
    ids.dedup();
    let at = section(&s, &ids.iter().map(|&v| m.v[v as usize]).collect::<Vec<_>>());
    let near = 4.0 * p.noise;
    let mut cells: HashMap<[i64; 2], Vec<usize>> = HashMap::new();
    let mut columns: Vec<([f64; 2], usize)> = Vec::new();
    let mut column: HashMap<u32, usize> = HashMap::new();
    for (&v, q) in ids.iter().zip(&at) {
        let c = q.map(|x| (x / near).floor() as i64);
        let around = (-1..=1).flat_map(|a| (-1..=1).map(move |b| [c[0] + a, c[1] + b]));
        let same = around
            .filter_map(|c| cells.get(&c))
            .flatten()
            .copied()
            .find(|&k| crate::spline::dist(&columns[k].0, q) <= near);
        let k = same.unwrap_or_else(|| {
            cells.entry(c).or_default().push(columns.len());
            columns.push((*q, 0));
            columns.len() - 1
        });
        columns[k].1 += 1;
        column.insert(v, k);
    }
    // Neighbours in the profile: the two that most triangles connect.  Single
    // triangles at the ends of a wall may skip a column.
    let mut links: Vec<HashMap<usize, usize>> = vec![HashMap::new(); columns.len()];
    for i in (0..m.t.len()).filter(|&i| on[i]) {
        let c = m.t[i].map(|v| column[&v]);
        for (a, b) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])] {
            if a != b && columns[a].1 >= 3 && columns[b].1 >= 3 {
                *links[a].entry(b).or_default() += 1;
                *links[b].entry(a).or_default() += 1;
            }
        }
    }
    let two: Vec<Vec<usize>> = links
        .iter()
        .map(|l| {
            let mut l: Vec<(usize, usize)> = l.iter().map(|(&k, &n)| (n, k)).collect();
            l.sort_unstable_by_key(|x| std::cmp::Reverse(*x));
            let most = l.first().map_or(0, |x| x.0);
            l.into_iter().take(2).filter(|x| 10 * x.0 >= most).map(|x| x.1).collect()
        })
        .collect();
    let next: Vec<Vec<usize>> =
        (0..two.len()).map(|a| two[a].iter().copied().filter(|&b| two[b].contains(&a)).collect()).collect();
    let good = |k: usize| columns[k].1 >= 3;
    let mut seen = vec![false; columns.len()];
    let mut order: Vec<usize> = (0..columns.len()).filter(|&k| good(k)).collect();
    // ends of open profiles first
    order.sort_by_key(|&k| next[k].iter().filter(|&&n| good(n)).count());
    for start in order {
        if seen[start] {
            continue;
        }
        let mut chain = vec![start];
        seen[start] = true;
        let closed = loop {
            let last = chain[chain.len() - 1];
            match next[last].iter().find(|&&n| good(n) && !seen[n]) {
                Some(&n) => {
                    seen[n] = true;
                    chain.push(n);
                }
                None => break chain.len() > 3 && next[last].contains(&start),
            }
        };
        let n = chain.len();
        let q: Vec<[f64; 2]> = chain.iter().map(|&k| columns[k].0).collect();
        // How far a point is beside the cubic through the two neighbours on
        // either side, relative to their distance.
        let beside = |i: usize| {
            if !closed && (i < 2 || i + 2 >= n) || n < 8 {
                return 0.0;
            }
            let g = |k: usize| q[(i + n + k - 2) % n];
            let (a, b, c, d, e) = (g(0), g(1), g(2), g(3), g(4));
            let l = |a: &[f64; 2], b: &[f64; 2]| crate::spline::dist(a, b);
            let t = [-l(&a, &b) - l(&b, &c), -l(&b, &c), l(&c, &d), l(&c, &d) + l(&d, &e)];
            let x: [f64; 2] = std::array::from_fn(|k| {
                let y = [a[k], b[k], d[k], e[k]];
                (0..4)
                    .map(|i| y[i] * (0..4).filter(|&j| j != i).map(|j| -t[j] / (t[i] - t[j])).product::<f64>())
                    .sum()
            });
            (l(&x, &c) - 4.0 * near).max(0.0) / l(&b, &d)
        };
        // A corner stands out of a profile that the mesh resolves well.  Bends
        // as narrow as the grid are off by up to thirty times the median.
        let off: Vec<f64> = (0..n).map(beside).collect();
        let corner = |i: usize| {
            let mut e: Vec<f64> = (0..17)
                .filter(|k| closed || i + k >= 8 && i + k - 8 < n)
                .map(|k| (i + n + k - 8) % n)
                .filter(|&k| k.abs_diff(i).min(n - k.abs_diff(i)) > 2)
                .map(|k| off[k])
                .collect();
            e.sort_by(f64::total_cmp);
            off[i] > 0.06 && e.get(e.len() / 2).is_some_and(|e| off[i] > 40.0 * e)
        };
        let cuts: Vec<usize> = (0..n).filter(|&i| corner(i)).collect();
        let parts: Vec<(Vec<[f64; 2]>, bool)> = if cuts.is_empty() {
            vec![(q.clone(), closed)]
        } else {
            let turn = if closed { cuts[0] } else { 0 };
            let r: Vec<usize> = (0..n).map(|i| (i + turn) % n).collect();
            r.split(|i| cuts.contains(i)).map(|r| (r.iter().map(|&i| q[i]).collect(), false)).collect()
        };
        for (mut q, closed) in parts {
            if q.len() < 5 {
                continue;
            }
            if closed {
                q.push(q[0]);
            }
            s.profile = Some(Arc::new(
                Spline::fit(&q, closed, 0.5 * p.tol, q.len() / 2, false, false, q.len())
                    .unwrap_or_else(|| Spline::interpolate(&q, closed)),
            ));
            let tris: Vec<u32> = (0..m.t.len() as u32)
                .into_par_iter()
                .filter(|&i| on[i as usize] && todo[i as usize] && s.max_dist(&m.tri(i as usize)) <= p.tol)
                .collect();
            let pts = m.points(&tris).len();
            if tris.len() < 12 || pts < 3 * q.len() {
                continue;
            }
            tris.iter().for_each(|&i| todo[i as usize] = false);
            s.sign = orientation(&s, m, &tris);
            out.push(closed_form(&s, m, &tris, p).unwrap_or_else(|| (s.clone(), tris)));
        }
    }
}

/// Sweeps along one common motion.
fn along(mut k: Motion, m: &Mesh, todo: &mut [bool], order: &[u32], p: &Params, out: &mut Vec<Patch>) {
    let c_max = (1.05 * p.max_angle).cos();
    let mut seen = vec![false; m.t.len()];
    let agrees = |k: &Motion, i: usize| k.error(m.centroid[i], m.smooth[i]) <= 0.04;
    let mut parts: Vec<(Vec<u32>, usize)> = Vec::new();
    for &s in order {
        let i = s as usize;
        if todo[i] && !seen[i] && agrees(&k, i) {
            let t = m.flood(s, usize::MAX, |i, j| {
                todo[j] && m.smooth[i].dot(m.smooth[j]) >= c_max && agrees(&k, j)
            });
            t.iter().for_each(|&i| seen[i as usize] = true);
            if t.len() >= 12 {
                parts.push((t, 0));
            }
        }
    }
    parts.sort_by_key(|t| std::cmp::Reverse(t.0.len()));
    let mut parts = std::collections::VecDeque::from(parts);
    let mut known = false;
    let mut failures = 0;
    while let Some((t, level)) = parts.pop_front() {
        if failures > 4 {
            break;
        }
        if level == 0 && t.len() > 500 {
            for b in branches(k, m, t, 0.2) {
                parts.push_front((b, 1));
            }
            continue;
        }
        let near = |&&i: &&u32| todo[i as usize] && k.error(m.centroid[i as usize], m.smooth[i as usize]) < 0.01;
        let Some(&seed) = t.iter().find(near) else { continue };
        let first = known.then(|| finish(seed, k, t.clone(), true, m, todo, p)).flatten();
        match first.or_else(|| finish(seed, k, t.clone(), false, m, todo, p)) {
            Some(g) => {
                g.1.iter().for_each(|&i| todo[i as usize] = false);
                if !known {
                    k = Motion { p: g.0.c, d: g.0.z, h: if k.kind == Helical { 1.0 / g.0.s[0] } else { 0.0 }, ..k };
                    known = true;
                }
                out.push(g);
            }
            None if (1..3).contains(&level) && t.len() > 500 => {
                for b in branches(k, m, t, 0.3 * level as f64) {
                    parts.push_front((b, level + 1));
                }
            }
            None => failures += 1,
        }
    }
}

/// Finds extrusions, surfaces of revolution and helical surfaces.
///
/// Smooth patches of different size propose motions; each is grown, refitted
/// and finally checked against its fitted profile.
///
/// `known` are directions of surfaces that are certain already.
pub fn sweeps(m: &Mesh, free: &[bool], known: &[V3], p: &Params) -> Vec<Patch> {
    if !(p.enabled[Extrusion as usize] || p.enabled[Revolution as usize] || p.enabled[Helical as usize]) {
        return Vec::new();
    }
    let c_max = (1.05 * p.max_angle).cos();
    let mut todo = free.to_vec();
    let mut out: Vec<Patch> = Vec::new();
    let order = by_area(m);
    if !p.loose {
        known.iter().for_each(|&d| walls(d, m, &mut todo, p, &mut out));
    }
    for k in common_motions(m, &todo.clone(), known, p) {
        along(k, m, &mut todo, &order, p, &mut out);
    }
    let mut failures = 0;
    for seed in order {
        if !todo[seed as usize] || failures > 5 {
            continue;
        }
        let near = |limit: usize| m.flood(seed, limit, |i, j| todo[j] && m.normal[i].dot(m.normal[j]) >= c_max);
        let whole = near(usize::MAX);
        let mut best: Option<Patch> = None;
        let mut sizes = vec![whole.len()];
        sizes.extend([20000, 3000, 500, 80].into_iter().filter(|&n| n < whole.len()));
        for n in sizes {
            // breadth first order: a prefix is a ball around the seed
            let patch = &whole[..n];
            if patch.len() < 12 {
                break;
            }
            best = motions(m, patch, &p.enabled)
                .into_par_iter()
                .filter_map(|k| grow_motion(seed, k, m, &todo, p))
                .collect::<Vec<_>>()
                .into_iter()
                .fold(best, |b, g| match b {
                    Some(b) if g.1.len() as f64 <= 1.1 * b.1.len() as f64 => Some(b),
                    _ => Some(g),
                });
            if best.is_some() {
                break;
            }
        }
        if let Some(b) = best {
            b.1.iter().for_each(|&i| todo[i as usize] = false);
            out.push(b);
        } else {
            failures += 1;
            whole.iter().take((whole.len() / 50).max(40)).for_each(|&i| todo[i as usize] = false);
        }
    }
    out
}

/// Bicubic height field over the plane across `normal`.  `extra` points
/// around the patch stabilise the border but need not be met exactly.
pub fn height_field(
    pts: &[V3],
    extra: &[V3],
    normal: V3,
    tol: f64,
    first: usize,
    max_cells: usize,
) -> Option<Surface> {
    let c = pts.iter().fold(V3::ZERO, |a, &b| a + b) / pts.len() as f64;
    let mut s = Surface::new(Freeform, c, normal);
    // turn the frame along the principal direction: smaller parameter box
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for &p in pts {
        let q = s.local(p);
        xx += q[0] * q[0];
        xy += q[0] * q[1];
        yy += q[1] * q[1];
    }
    let (sn, cs) = (0.5 * f64::atan2(2.0 * xy, xx - yy)).sin_cos();
    (s.x, s.y) = (s.x * cs + s.y * sn, s.y * cs - s.x * sn);
    let q: Vec<V3> = pts.iter().chain(extra).map(|&p| s.local(p)).collect();
    let (mut lo, mut hi) = (q[0], q[0]);
    for &p in &q {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let pad = 0.02 * (hi[0] - lo[0]).max(hi[1] - lo[1]) + 5.0 * tol;
    let origin = [lo[0] - pad, lo[1] - pad];
    let ext = [hi[0] - lo[0] + 2.0 * pad, hi[1] - lo[1] + 2.0 * pad];
    let mut n = first;
    let mut last = f64::INFINITY;
    while n <= max_cells {
        let h = ext[0].max(ext[1]) / n as f64;
        let cells = ext.map(|e| ((e / h - 1e-9).ceil() as usize).max(1));
        let row = cells[1] + 3;
        let dim = (cells[0] + 3) * row;
        // as many unknowns as points would only reproduce the noise
        if dim > pts.len() / 2 + 16 {
            return None;
        }
        let mut f = HeightField { net: vec![0.0; dim], cells, origin, step: [ext[0] / cells[0] as f64, ext[1] / cells[1] as f64], closed: false, repeat: 1 };
        let w = 3 * row + 4;
        let mut a = vec![0.0; dim * w];
        for p in &q {
            let ((i, u), (j, v)) = (f.locate(0, p[0]), f.locate(1, p[1]));
            let (wu, wv) = (cubic(u), cubic(v));
            for x in 0..16 {
                let (cx, wx) = ((i + x / 4) * row + j + x % 4, wu[x / 4] * wv[x % 4]);
                f.net[cx] += wx * p[2];
                for y in x..16 {
                    let cy = (i + y / 4) * row + j + y % 4;
                    a[cx * w + cy - cx] += wx * wu[y / 4] * wv[y % 4];
                }
            }
        }
        // Thin plate like smoothing: the stiffest surface within the tolerance,
        // weakly supported cells would swing otherwise.
        let mut e = f64::INFINITY;
        for stiff in [1e-2, 1e-4, 1e-6] {
            let (mut a, mut f) = (a.clone(), f.clone());
            let eps = stiff * q.len() as f64 / dim as f64;
            for i in 0..cells[0] + 3 {
                for j in 0..row {
                    let c = i * row + j;
                    a[c * w] += 1e-6 * eps;
                    for (stride, ok) in [(row, i + 2 < cells[0] + 3), (1, j + 2 < row)] {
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
            }
            if band_solve(&mut a, w, &mut f.net) {
                s.field = Some(Arc::new(f));
                e = s.max_dist(pts);
                if e <= tol {
                    return Some(s);
                }
            }
        }
        // no convergence: there is a crease or noise in the patch
        if n >= 6 && e > 0.8 * last {
            return None;
        }
        last = e;
        n = if n < 4 { n + 1 } else { (n as f64 * 1.35) as usize };
    }
    None
}

pub fn mean_normal(m: &Mesh, tris: &[u32]) -> V3 {
    tris.iter().fold(V3::ZERO, |a, &i| a + m.normal[i as usize] * m.area[i as usize]).unit()
}

/// Covers a patch with height fields, halving it as long as the fit fails.
fn cover(m: &Mesh, tris: Vec<u32>, p: &Params, out: &mut Vec<Patch>) {
    if tris.len() < 3 {
        return;
    }
    let n = mean_normal(m, &tris);
    if tris.iter().all(|&i| m.normal[i as usize].dot(n) > 0.35) {
        let own = m.vertex_ids(&tris);
        let pts: Vec<V3> = own.iter().map(|&i| m.v[i as usize]).collect();
        // one ring of smooth neighbours in loose mode
        let mut extra = Vec::new();
        if p.loose {
            let c_max = (1.05 * p.max_angle).cos();
            for &i in &tris {
                for &j in &m.adj[i as usize] {
                    if j != NONE
                        && m.normal[i as usize].dot(m.normal[j as usize]) > c_max
                        && m.normal[j as usize].dot(n) > 0.3
                    {
                        extra.extend(m.t[j as usize].iter().filter(|v| own.binary_search(v).is_err()));
                    }
                }
            }
            extra.sort_unstable();
            extra.dedup();
        }
        let extra: Vec<V3> = extra.iter().map(|&i: &u32| m.v[i as usize]).collect();
        if let Some(mut s) = height_field(&pts, &extra, n, p.tol, 1, 20) {
            s.sign = 1.0;
            out.push((s, tris));
            return;
        }
    }
    // cut across the longest direction
    let c = tris.iter().fold(V3::ZERO, |a, &i| a + m.centroid[i as usize]) / tris.len() as f64;
    let mut cov = Sym3::default();
    tris.iter().for_each(|&i| cov.add(m.centroid[i as usize] - c, 1.0));
    let d = cov.eigen().1[2];
    let c_max = (1.05 * p.max_angle).cos();
    let mut side: std::collections::HashMap<u32, bool> =
        tris.iter().map(|&i| (i, (m.centroid[i as usize] - c).dot(d) >= 0.0)).collect();
    for &s in &tris {
        let Some(&w) = side.get(&s) else { continue };
        let part = m.flood(s, usize::MAX, |i, j| {
            side.get(&(j as u32)) == Some(&w) && m.normal[i].dot(m.normal[j]) >= c_max
        });
        part.iter().for_each(|i| {
            side.remove(i);
        });
        if part.len() < tris.len() {
            cover(m, part, p, out);
        }
    }
}

/// Covers the free triangles with freeform patches.
pub fn freeform(m: &Mesh, fac: &Facets, free: &[bool], p: &Params) -> Vec<Patch> {
    if !p.enabled[Freeform as usize] {
        return Vec::new();
    }
    let c_max = (1.05 * p.max_angle).cos();
    let mut todo = free.to_vec();
    let mut start = Vec::new();
    for seed in by_area(m) {
        if !todo[seed as usize] {
            continue;
        }
        let mut axis = m.normal[seed as usize];
        let mut tris = Vec::new();
        for _ in 0..3 {
            tris = m.flood(seed, usize::MAX, |i, j| {
                todo[j] && m.normal[j].dot(axis) > 0.6 && m.normal[i].dot(m.normal[j]) >= c_max
            });
            let a = mean_normal(m, &tris);
            if a.dot(axis) > 0.999 || a.dot(m.normal[seed as usize]) < 0.65 {
                break;
            }
            axis = a;
        }
        tris.iter().for_each(|&i| todo[i as usize] = false);
        if tris.len() >= 3 {
            start.push(tris);
        }
    }
    let parts: Vec<Vec<Patch>> = start
        .into_par_iter()
        .map(|t| {
            let mut out = Vec::new();
            cover(m, t, p, &mut out);
            out
        })
        .collect();
    // a patch must be shorter to describe than its facets
    parts.into_iter().flatten().filter(|(s, t)| cost(s) < FACET * fac.count(t)).collect()
}

/// Stored numbers for one face without its surface: about four half edges with
/// their curves, vertices and topology.
const FACE: usize = 18;
/// Description length of a facet that stays a plane of its own.
pub const FACET: usize = FACE + 6;

/// Description length (stored numbers) of a surface with its share of
/// contours; the basis for choosing between competing descriptions.
pub fn cost(s: &Surface) -> usize {
    FACE + match s.kind {
        Freeform | Blend => 10 + s.field.as_ref().map_or(0, |f| f.net.len() / f.repeat),
        Extrusion | Revolution | Helical => 10 + 4 * s.profile.as_ref().map_or(0, |p| p.nodes.len()),
        k => [6, 8, 9, 7, 10, 11, 13][k as usize],
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::v3;

    const TEETH: f64 = 12.0;

    fn tooth(u: f64) -> [f64; 2] {
        let r = 5.0 + 0.3 * (TEETH * u).cos();
        [2.0 + r * u.cos(), -1.0 + r * u.sin()]
    }

    /// Wall with 16 vertices per tooth, in every tooth at other places.
    fn wall() -> (Mesh, Vec<f64>) {
        let n = 16 * TEETH as usize;
        let u: Vec<f64> = (0..n).map(|i| 2.0 * PI * (i as f64 + 0.35 * (7.3 * i as f64).sin()) / n as f64).collect();
        let at = |i: usize, z: usize| {
            let q = tooth(u[i % n]);
            v3(q[0], q[1], 0.25 * z as f64)
        };
        let mut tri = Vec::new();
        for i in 0..n {
            for z in 0..4 {
                let (a, b, c, d) = (at(i, z), at(i + 1, z), at(i + 1, z + 1), at(i, z + 1));
                tri.extend([[a, b, c], [a, c, d]]);
            }
        }
        let mut m = Mesh::build(&tri, 1e-6, 0.5).unwrap();
        m.grid = 0.25;
        (m, u)
    }

    fn worst(c: &Spline<2>) -> f64 {
        (0..2000).map(|i| tooth(PI * i as f64 / 1000.0)).map(|q| c.distance(q[0], q[1]).0.abs()).fold(0.0, f64::max)
    }

    #[test]
    fn repeated_teeth_are_known_better_than_a_single_one() {
        let (m, u) = wall();
        let mut s = Surface::new(Extrusion, V3::ZERO, v3(0.0, 0.0, 1.0));
        let frame = s.clone();
        let at = |q: [f64; 2]| {
            let q = frame.local(v3(q[0], q[1], 0.0));
            [q[0], q[1]]
        };
        let mut q: Vec<[f64; 2]> = u.iter().map(|&u| at(tooth(u))).collect();
        q.push(q[0]);
        let c = Spline::interpolate(&q, true);
        // seen from the coordinates of the surface
        let off = |c: &Spline<2>| {
            let true_points = (0..2000).map(|i| at(tooth(PI * i as f64 / 1000.0)));
            true_points.map(|q| c.distance(q[0], q[1]).0.abs()).fold(0.0, f64::max)
        };
        let before = off(&c);
        s.profile = Some(Arc::new(c));
        let tris: Vec<u32> = (0..m.t.len() as u32).collect();
        s.sign = orientation(&s, &m, &tris);
        let p = Params { noise: 1e-6, tol: 2e-4, loose: true, max_angle: 0.5, enabled: [true; 12] };
        let t = repeated(&s, &m, &tris, &p).expect("teeth repeat");
        let after = off(t.profile.as_ref().unwrap());
        assert!(before > 1e-3 && after < p.tol, "{before} {after}");
    }

    #[test]
    fn points_are_sorted_along_a_known_profile() {
        let ring = |n: usize, jump: usize| (0..n).map(move |i| tooth(2.0 * PI * ((i * jump) % n) as f64 / n as f64));
        let mut rough: Vec<[f64; 2]> = ring(144, 1).collect();
        rough.push(rough[0]);
        let rough = Spline::interpolate(&rough, true);
        // neighbours in the list lie far apart on the profile
        let c = in_order(&rough, ring(1200, 487).collect(), 1e-3, 500).unwrap();
        assert!(c.closed && worst(&c) < 1e-3);
    }
}
