//! General surfaces: sweeps along rigid motions and freeform height fields.

use crate::linalg::{band_solve, Sym3, V3};
use crate::mesh::{Mesh, NONE};
use crate::segment::{by_area, orientation, Facets, Params, Patch};
use crate::spline::{order_points, Spline};
use crate::surface::{cubic, motion_axis, HeightField, Surface, *};
use rayon::prelude::*;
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

/// Profile spline of a swept surface from its vertices.
fn fit_profile(s: &Surface, pts: &[V3], tol: f64) -> Option<Spline<2>> {
    let mut q = section(s, pts);
    if q.len() > 5000 {
        let step = q.len() / 5000 + 1;
        q = q.into_iter().step_by(step).collect();
    }
    let (mut q, closed, distinct) = order_points(&q, 300)?;
    if distinct < 5 {
        return None;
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
    let mut prof = Spline::fit(&r, closed, 0.8 * tol, 60, false, distinct).or_else(|| {
        // few exact rings: interpolate them
        (r.len() <= 200 && distinct + 1 >= r.len()).then(|| Spline::interpolate(&r, closed))
    })?;
    if !closed {
        prof.extend(s.kind == Revolution);
    }
    Some(prof)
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
/// vertices are exact.
fn polish(mut s: Surface, pts: &[V3], size: f64, tol: f64) -> Surface {
    let few: Vec<V3> = pts.iter().copied().step_by(pts.len() / 2500 + 1).collect();
    let mut any = false;
    for relax in [30.0, 8.0, 2.0, 1.0, 1.0] {
        match fit_profile(&s, &few, relax * tol) {
            Some(p) => s.profile = Some(Arc::new(p)),
            None if any => break,
            None => continue,
        }
        any = true;
        s = s.refine(&few, size, 4, 0.0);
    }
    s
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
    let mut s = Surface::new(k.kind, k.p, k.d);
    let pts = m.points(&tris);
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
    s = polish(s, &pts, m.size, p.tol);
    // keep what really fits, refit, then grow over everything that fits
    let mut pts = pts;
    let mut fitted = false;
    for relax in [4.0, 1.5, 1.0] {
        fitted = false;
        let Some(q) = fit_profile(&s, &pts, relax * p.tol) else { continue };
        fitted = true;
        s.profile = Some(Arc::new(q));
        s.sign = s.eval(m.centroid[seed as usize]).1.dot(m.normal[seed as usize]).signum();
        tris = members(&s, m, seed, free, relax * p.tol, p.max_angle);
        if tris.len() < 12 {
            return None;
        }
        pts = m.points(&tris);
    }
    if !fitted {
        return None;
    }
    s.sign = orientation(&s, m, &tris);
    // a sweep must repeat its profile, otherwise any patch would qualify
    let mut cells: Vec<[i64; 2]> =
        section(&s, &pts).iter().map(|q| q.map(|x| (x / (4.0 * p.tol)).round() as i64)).collect();
    cells.sort_unstable();
    cells.dedup();
    let n = cells.len().min(s.profile.as_ref()?.nodes.len());
    (pts.len() >= 2 * n).then_some((s, tris))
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
    let mut failures = 0;
    for seed in by_area(m) {
        if !todo[seed as usize] || failures > 15 {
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
        if dim > pts.len() + 16 {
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
        // thin plate like smoothing, far weaker than the data
        let eps = 1e-6 * q.len() as f64 / dim as f64;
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
            let e = s.max_dist(pts);
            if e <= tol {
                return Some(s);
            }
            // no convergence: there is a crease or noise in the patch
            if n >= 6 && e > 0.8 * last {
                return None;
            }
            last = e;
        }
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

