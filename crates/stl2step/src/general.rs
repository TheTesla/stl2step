//! General surfaces: sweeps along rigid motions and freeform height fields.

use crate::linalg::{band_solve, Sym3, V3};
use crate::mesh::{Mesh, NONE};
use crate::segment::{by_area, orientation, Facets, Params, Patch};
use crate::spline::{order_points, Spline};
use crate::surface::{cubic, motion_axis, HeightField, Surface, *};
use rayon::prelude::*;
use std::collections::HashMap;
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
    let (mut q, closed, distinct) = order_points(&q, cells)?;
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
fn motions(m: &Mesh, tris: &[u32], on: &[bool; 11]) -> Vec<Motion> {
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
            s = s.refine(&wide, size, 6, 0.0);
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

/// Fits the profile to the triangles that agree with the motion and grows the
/// surface over everything on it.  With `known` the motion is already precise.
/// Number of distinct points of the section.
fn positions(s: &Surface, pts: &[V3], tol: f64) -> usize {
    let mut cells: Vec<[i64; 2]> = section(s, pts).iter().map(|q| q.map(|x| (x / (4.0 * tol)).round() as i64)).collect();
    cells.sort_unstable();
    cells.dedup();
    cells.len()
}

/// Alternates profile and motion fits without any outlier rejection.
fn polish_exact(mut s: Surface, pts: &[V3], size: f64, tol: f64) -> Surface {
    let mut any = false;
    for relax in [30.0, 8.0, 2.0, 1.0, 1.0] {
        match fit_profile(&s, pts, relax * tol, false, 160) {
            Some(p) => s.profile = Some(Arc::new(p)),
            None if any => break,
            None => continue,
        }
        any = true;
        s = s.refine(pts, size, 4, 0.0);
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
        pts = m.points(&tris);
        stages.push((s.clone(), tris));
        if !known {
            let few: Vec<V3> = pts.iter().copied().step_by(pts.len() / 2500 + 1).collect();
            s = s.refine(&few, m.size, 5, 0.0);
        }
    }
    stages
}

fn finish(seed: u32, k: Motion, tris: Vec<u32>, known: bool, m: &Mesh, free: &[bool], p: &Params) -> Option<Patch> {
    let mut s = Surface::new(k.kind, k.p, k.d);
    let mut pts = m.points(&tris);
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
    // clean meshes of few exact rings first, there every point counts
    let whole = tris.len();
    let mut stages = if known {
        Vec::new()
    } else {
        let few: Vec<V3> = pts.iter().copied().step_by(pts.len() / 2500 + 1).collect();
        settle(polish_exact(s.clone(), &few, m.size, p.tol), &pts, seed, false, false, m, free, p)
    };
    // every profile point belongs to several vertices there
    let clean = |g: &Patch| 10 * g.1.len() >= 9 * whole && 3 * positions(&g.0, &m.points(&g.1), p.tol) <= 2 * m.points(&g.1).len();
    if !stages.last().is_some_and(clean) {
        if !known {
            s = polish(s, &pts, m.size, p.tol)?;
            // blends at the ends would spoil the profile
            pts.retain(|&q| s.dist(q) <= 6.0 * p.tol);
            if pts.len() < 12 {
                return None;
            }
        }
        stages = settle(s, &pts, seed, known, true, m, free, p);
    }
    // the most precise description that does not lose a part of the surface;
    // vertices of some meshes are less exact than their number format
    let most = stages.iter().map(|g| g.1.len()).max()?;
    let (mut s, tris) = stages.into_iter().rev().find(|g| 10 * g.1.len() >= 9 * most)?;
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
    (pts.len() >= 2 * n && tris.len() >= least).then_some((s, tris))
}

/// Motions that many triangles of the whole part agree with.
///
/// Threads and turned shapes are often interrupted, and single pieces are too
/// small to reveal the axis.  Local patches propose motions; then only the
/// triangles that agree better and better take part in the estimate.
fn common_motions(m: &Mesh, free: &[bool], p: &Params) -> Vec<Motion> {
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
pub fn sweeps(m: &Mesh, free: &[bool], p: &Params) -> Vec<Patch> {
    if !(p.enabled[Extrusion as usize] || p.enabled[Revolution as usize] || p.enabled[Helical as usize]) {
        return Vec::new();
    }
    let c_max = (1.05 * p.max_angle).cos();
    let mut todo = free.to_vec();
    let mut out: Vec<Patch> = Vec::new();
    let order = by_area(m);
    for k in common_motions(m, free, p) {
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
        let mut f = HeightField { net: vec![0.0; dim], cells, origin, step: [ext[0] / cells[0] as f64, ext[1] / cells[1] as f64] };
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
        Freeform => 10 + s.field.as_ref().map_or(0, |f| f.net.len()),
        Extrusion | Revolution | Helical => 10 + 4 * s.profile.as_ref().map_or(0, |p| p.nodes.len()),
        k => [6, 8, 9, 7, 10, 11, 13][k as usize],
    }
}

