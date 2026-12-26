//! Hierarchical segmentation into closed form surfaces.
//!
//! The kinds compete in the fixed order "special to general"
//! ([`crate::surface::Kind`]): a more general surface replaces a more special
//! one only if it explains clearly more triangles.  That is why the two rings
//! of a cylinder never turn into a sphere, although all their vertices lie on
//! one, and why the flat facets of a tessellated cylinder do not stay planes.

use crate::linalg::V3;
use crate::mesh::{with_marks, Mesh, NONE};
use crate::surface::{plane, Kind, Surface, *};
use rayon::prelude::*;
use std::f64::consts::PI;

/// A more general kind must explain this factor more triangles to win.
const GAIN: f64 = 1.15;
/// At most this many vertices enter a least squares fit.
const MAX_FIT: usize = 1500;
/// Seeds evaluated in parallel; independent of the thread count so that the
/// result is deterministic.
const BATCH: usize = 64;

/// Settings shared by all stages.
#[derive(Clone, Copy)]
pub struct Params {
    /// Rounding noise of the coordinates.
    pub noise: f64,
    /// Accepted deviation.
    pub tol: f64,
    /// True if the user allows deviations clearly above the noise.
    pub loose: bool,
    /// Largest angle between neighbouring facets of a smooth surface.
    pub max_angle: f64,
    pub enabled: [bool; 12],
}

/// Recognised surface with its triangles.
pub type Patch = (Surface, Vec<u32>);

/// Exactly coplanar connected triangles.
pub struct Facets {
    pub id: Vec<u32>,
    pub members: Vec<Vec<u32>>,
}

impl Facets {
    pub fn find(m: &Mesh, noise: f64) -> Facets {
        let mut id = vec![NONE; m.t.len()];
        let mut members = Vec::new();
        // largest triangles first: their normals are the most precise ones
        for s in by_area(m) {
            if id[s as usize] != NONE {
                continue;
            }
            let (n, o) = (m.normal[s as usize], m.tri(s as usize)[0]);
            let f = members.len() as u32;
            let tris = m.flood(s, usize::MAX, |_, j| {
                let ang = (0.0015 + 2.0 * noise / m.height[j]).min(0.35);
                id[j] == NONE
                    && n.dot(m.normal[j]) >= ang.cos()
                    && m.tri(j).iter().all(|&p| (p - o).dot(n).abs() <= noise)
            });
            tris.iter().for_each(|&i| id[i as usize] = f);
            members.push(tris);
        }
        Facets { id, members }
    }

    pub fn count(&self, tris: &[u32]) -> usize {
        let mut f: Vec<u32> = tris.iter().map(|&i| self.id[i as usize]).collect();
        f.sort_unstable();
        f.dedup();
        f.len()
    }
}

/// Triangle numbers sorted by decreasing area.
pub fn by_area(m: &Mesh) -> Vec<u32> {
    let mut o: Vec<u32> = (0..m.t.len() as u32).collect();
    o.sort_by(|&a, &b| m.area[b as usize].total_cmp(&m.area[a as usize]).then(a.cmp(&b)));
    o
}

/// Number of corners of the convex hull, straight within `eps`.
fn hull_corners(p: &mut [[f64; 2]], eps: f64) -> usize {
    // an odd angle keeps typical edges away from the sweep direction, where
    // rounding noise would spoil the order
    p.iter_mut().for_each(|p| *p = [0.8138 * p[0] + 0.5812 * p[1], 0.8138 * p[1] - 0.5812 * p[0]]);
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut corners = 0;
    for part in 0..2 {
        let mut h: Vec<[f64; 2]> = Vec::new();
        for i in 0..p.len() {
            let q = if part == 0 { p[i] } else { p[p.len() - 1 - i] };
            while h.len() >= 2 {
                let (a, b) = (h[h.len() - 2], h[h.len() - 1]);
                let u = [q[0] - a[0], q[1] - a[1]];
                let cr = u[0] * (b[1] - a[1]) - u[1] * (b[0] - a[0]);
                if cr >= -eps * u[0].hypot(u[1]) {
                    h.pop();
                } else {
                    break;
                }
            }
            h.push(q);
        }
        corners += h.len() - 1;
    }
    corners
}

/// Is the facet certainly a plane and never part of a curved surface?
///
/// A facet of a tessellated cylinder or cone touches the surface only along
/// two lines, one of a doubly curved surface is about as large as its smooth
/// neighbours.  So planes have a convex hull with five or more corners and are
/// clearly larger than the triangles around them.
pub fn certain_plane(m: &Mesh, id: &[u32], tris: &[u32], p: &Params) -> bool {
    // Grid lines meet a plane in many points.  A curved surface has no such
    // patch, but a cylinder along a grid axis has strips: where it passes close
    // to a grid line, three rows of vertices are flat within the noise.  So the
    // inner vertices have to cover some width.  And a profile is flat at its
    // points of inflection, but leaves that plane gently.
    if m.grid > 0.0 {
        let q = m.inner(tris, |j| id[j] == id[tris[0] as usize]);
        return q.len() >= 3 && breadth(&q) >= 0.5 * m.grid && !gentle(m, id, tris, p);
    }
    if tris.len() < 3 {
        return false;
    }
    let c_max = (1.05 * p.max_angle).cos();
    let s = tris[0] as usize;
    let f = Surface::new(Plane, m.tri(s)[0], m.normal[s]);
    let (mut total, mut around, mut smooth, mut bend) = (0.0, 0.0, 0, 0.0);
    let mut q = Vec::with_capacity(3 * tris.len());
    for &i in tris {
        let i = i as usize;
        total += m.area[i];
        for k in 0..3 {
            let l = f.local(m.tri(i)[k]);
            q.push([l[0], l[1]]);
            let j = m.adj[i][k] as usize;
            if m.adj[i][k] != NONE && id[j] != id[i] && m.normal[i].dot(m.normal[j]) > c_max {
                around += m.area[j];
                let gap = (m.centroid[i] - m.centroid[j]).norm();
                bend += m.normal[i].dot(m.normal[j]).min(1.0).acos() / gap.max(1e-12);
                smooth += 1;
            }
        }
    }
    // If the patch were as curved as its surroundings, would we notice?  Near
    // the pole of an ellipsoid many facets are flat within the noise.
    if smooth > 0 && bend / smooth as f64 * total / 8.0 < 20.0 * p.noise {
        return false;
    }
    (smooth == 0 || total * smooth as f64 >= 4.0 * around)
        && hull_corners(&mut q, 2.0 * p.noise) >= 5
        && (smooth == 0 || !is_strip(&f, m, tris, 4.0 * p.noise))
}

/// Does the mesh leave a coplanar patch gradually along most of its border?
///
/// Beside an inflection a surface rises with the third power of the distance.
/// The patch ends where that exceeds the noise.  It is at least two cells wide,
/// so in the next row of vertices, at most twice as far from its middle, the
/// distance is up to eight times the noise.  A curved surface that touches a
/// plane is much further away there, unless its radius is hundreds of cells.
fn gentle(m: &Mesh, id: &[u32], tris: &[u32], p: &Params) -> bool {
    let q = m.points(tris);
    let mid = q.iter().fold(V3::ZERO, |a, &b| a + b) / q.len() as f64;
    let mut c = crate::linalg::Sym3::default();
    q.iter().for_each(|&p| c.add(p - mid, 1.0));
    let n = c.eigen().1[0];
    let (mut all, mut soft) = (0.0, 0.0);
    for &i in tris {
        let t = m.tri(i as usize);
        for k in 0..3 {
            let j = m.adj[i as usize][k];
            if j != NONE && id[j as usize] == id[i as usize] {
                continue;
            }
            let l = (t[(k + 1) % 3] - t[k]).norm();
            all += l;
            if j != NONE && m.tri(j as usize).iter().all(|&q| (q - mid).dot(n).abs() <= 8.0 * p.noise) {
                soft += l;
            }
        }
    }
    soft > 0.5 * all
}

/// Width of coplanar points across their main direction.
fn breadth(q: &[V3]) -> f64 {
    let mid = q.iter().fold(V3::ZERO, |a, &b| a + b) / q.len() as f64;
    let mut c = crate::linalg::Sym3::default();
    q.iter().for_each(|&p| c.add(p - mid, 1.0));
    let across = c.eigen().1[1];
    let (lo, hi) = q.iter().map(|&p| (p - mid).dot(across)).fold((0f64, 0f64), |(a, b), x| (a.min(x), b.max(x)));
    hi - lo
}

/// Do nearly all vertices lie on two opposite parallel border lines?  Then the
/// patch is one facet of a cylinder like surface, however long it may be.
fn is_strip(f: &Surface, m: &Mesh, tris: &[u32], eps: f64) -> bool {
    let q: Vec<V3> = m.points(tris).into_iter().map(|p| f.local(p)).collect();
    let mut c = crate::linalg::Sym3::default();
    let mid = q.iter().fold(V3::ZERO, |a, &b| a + b) / q.len() as f64;
    q.iter().for_each(|&p| c.add(p - mid, 1.0));
    let long = c.eigen().1[2];
    // directions of the border edges, the main axis is only approximate
    let mut dirs = vec![long];
    for &i in tris {
        for k in 0..3 {
            let j = m.adj[i as usize][k];
            if (j == NONE || !tris.contains(&j)) && dirs.len() < 12 {
                let t = m.tri(i as usize);
                let d = f.local(t[(k + 1) % 3]) - f.local(t[k]);
                if d.norm() > 20.0 * eps && dirs.iter().all(|e| e.cross(d.unit()).norm() > 1e-3) {
                    dirs.push(d.unit());
                }
            }
        }
    }
    dirs.into_iter().any(|d| {
        let across: Vec<f64> = q.iter().map(|p| p[0] * d[1] - p[1] * d[0]).collect();
        let lo = across.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = across.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let on = |x: f64| across.iter().filter(|&&a| (a - x).abs() <= eps).count();
        let (a, b) = (on(lo), on(hi));
        hi - lo > 4.0 * eps && a >= 2 && b >= 2 && 4 * (a + b) >= 3 * across.len()
    })
}

/// Does triangle `i` belong to the surface?  All vertices must be within
/// `tol`, the normals must agree and the triangle must not span more than
/// `max_angle` of the surface.
pub fn is_member(s: &Surface, m: &Mesh, i: usize, tol: f64, max_angle: f64) -> bool {
    let mut n = [V3::ZERO; 3];
    for (n, p) in n.iter_mut().zip(m.tri(i)) {
        let e = s.eval(p);
        if !(e.0.abs() <= tol) {
            return false;
        }
        *n = e.1;
    }
    // slivers between dense points of a trimmed border may be tilted a lot
    let slack = (2.0 * tol / m.height[i]).min(1.0).asin();
    let [a, b, c] = m.tri(i);
    let long = (b - a).norm().max((c - b).norm()).max((a - c).norm());
    let lim = match s.kind {
        Plane => 0.02 + slack,
        _ if m.height[i] < 0.1 * long => 1.2,
        _ => (1.3 * max_angle).min(0.7) + slack,
    };
    let mean = (n[0] + n[1] + n[2]).unit();
    if s.sign * mean.dot(m.normal[i]) < lim.min(1.2).cos() {
        return false;
    }
    let span = (1.08 * max_angle).cos();
    s.kind == Plane || (n[0].dot(n[1]) >= span && n[1].dot(n[2]) >= span && n[2].dot(n[0]) >= span)
}

/// Orientation of the mesh relative to the natural normal.
pub fn orientation(s: &Surface, m: &Mesh, tris: &[u32]) -> f64 {
    let sum: f64 = tris
        .iter()
        .map(|&i| i as usize)
        .map(|i| m.area[i] * s.eval(m.centroid[i]).1.dot(m.normal[i]))
        .sum();
    if sum >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

fn thin(p: Vec<V3>) -> Vec<V3> {
    if p.len() <= MAX_FIT {
        return p;
    }
    let step = p.len() / MAX_FIT + 1;
    p.into_iter().step_by(step).collect()
}

/// Fits `kind` to a patch; None unless all vertices are within `tol`.
pub fn fit_patch(kind: Kind, m: &Mesh, tris: &[u32], p: &Params) -> Option<Surface> {
    let all = m.points(tris);
    if all.len() < 4 {
        return None;
    }
    let few = thin(all.clone());
    let step = tris.len() / MAX_FIT + 1;
    let pick = |a: &[V3]| -> Vec<V3> { tris.iter().step_by(step).map(|&i| a[i as usize]).collect() };
    let (cen, nrm) = (pick(&m.centroid), pick(&m.normal));
    for variant in 0..if kind == Torus { 2 } else { 1 } {
        let Some(mut s) = Surface::initial(kind, &few, &cen, &nrm, variant) else { continue };
        if !s.valid(5.0 * m.size) {
            continue;
        }
        if kind != Plane {
            // exact tessellations start (almost) exactly on the surface
            let extent = few.iter().map(|&q| (q - few[0]).norm()).fold(0.0, f64::max);
            if s.max_dist(&few) > (20.0 * p.tol).max(0.05 * extent) {
                continue;
            }
            s = s.refine(&few, m.size, 25, p.tol);
        }
        if s.valid(m.size) && s.max_dist(&all) <= p.tol {
            s.sign = orientation(&s, m, tris);
            return Some(s);
        }
    }
    None
}

pub fn members(s: &Surface, m: &Mesh, seed: u32, free: &[bool], p: &Params) -> Vec<u32> {
    if !free[seed as usize] || !is_member(s, m, seed as usize, p.tol, p.max_angle) {
        return Vec::new();
    }
    m.flood(seed, usize::MAX, |_, j| free[j] && is_member(s, m, j, p.tol, p.max_angle))
}

/// Alternates between flooding and refitting until the patch is stable.
pub fn grow(mut s: Surface, m: &Mesh, seed: u32, free: &[bool], p: &Params) -> Patch {
    let mut tris = members(&s, m, seed, free, p);
    for _ in 0..12 {
        if tris.len() < 3 {
            break;
        }
        let few = thin(m.points(&tris));
        let mut s2 = if s.kind == Plane { plane(&few) } else { s.clone().refine(&few, m.size, 15, p.tol) };
        if !s2.valid(m.size) {
            break;
        }
        s2.sign = orientation(&s2, m, &tris);
        let t2 = members(&s2, m, seed, free, p);
        if t2.len() < tris.len() {
            break;
        }
        let same = t2.len() == tris.len();
        s = s2;
        tris = t2;
        if same {
            break;
        }
    }
    (s, tris)
}

/// Number of clusters in `x` and the ratio of the largest to the smallest
/// spacing (for angles without the widest gap of an open arc).
fn distinct(mut x: Vec<f64>, gap: f64, period: Option<f64>) -> (usize, f64) {
    x.sort_by(f64::total_cmp);
    let mut steps = Vec::new();
    let mut last = x[0];
    for &v in &x {
        if v - last > gap {
            steps.push(v - last);
            last = v;
        }
    }
    let mut count = steps.len() + 1;
    if let Some(per) = period {
        let w = x[0] + per - last;
        if w <= gap {
            count = (count - 1).max(1);
        } else {
            steps.push(w);
        }
        steps.sort_by(f64::total_cmp);
        steps.pop();
    }
    let hi = steps.iter().copied().fold(0.0, f64::max);
    let lo = steps.iter().copied().fold(f64::INFINITY, f64::min);
    (count, if steps.len() > 1 { hi / lo } else { 1.0 })
}

/// Is the patch over-determined enough to justify the surface?
///
/// A few points always fit *some* general surface (any three coaxial rings lie
/// on a torus), so the number of distinct positions in each parameter
/// direction must exceed the degrees of freedom.
pub fn has_evidence(s: &Surface, m: &Mesh, tris: &[u32], tol: f64) -> bool {
    if s.kind == Plane {
        return true;
    }
    if tris.len() < 3 {
        return false;
    }
    let q: Vec<V3> = m.points(tris).into_iter().map(|p| s.local(p)).collect();
    if s.kind == Sphere {
        return q.len() >= 7;
    }
    if s.kind == Ellipsoid {
        return q.len() >= 14
            && (0..3).all(|k| {
                let g = (3.0 * tol).max(1e-3 * s.s[k]);
                distinct(q.iter().map(|q| q[k]).collect(), g, None).0 >= 5
                    && distinct(q.iter().map(|q| q[k].abs()).collect(), g, None).0 >= 3
            });
    }
    let rho: Vec<f64> = q.iter().map(|q| q[0].hypot(q[1])).collect();
    let reach = rho.iter().copied().fold(0.0, f64::max);
    let r = match s.kind {
        EllipticCylinder => s.s[0].max(s.s[1]),
        Cone => reach,
        _ => s.s[0],
    };
    // the apex of a cone has no angle
    let u: Vec<f64> = q
        .iter()
        .zip(&rho)
        .filter(|(_, &e)| s.kind != Cone || e > 0.05 * reach)
        .map(|(q, _)| q[1].atan2(q[0]))
        .collect();
    if u.len() < 3 {
        return false;
    }
    let (cu, ratio) = distinct(u, (3.0 * tol / r).max(1e-3), Some(2.0 * PI));
    match s.kind {
        EllipticCylinder => cu >= 11,
        Torus => {
            let w = q.iter().zip(&rho).map(|(q, e)| q[2].atan2(e - s.s[0])).collect();
            let (cv, rv) = distinct(w, (3.0 * tol / s.s[1]).max(1e-3), Some(2.0 * PI));
            cu >= 4 && (cv >= 5 || (cv == 4 && rv < 1.05))
        }
        _ => cu >= 5 || (cu == 4 && ratio < 1.05),
    }
}

/// Does the patch end at creases and other surfaces?
///
/// With a generous tolerance some ellipsoid or torus approximates a part of
/// any smooth area.  Such accidental patches end where the deviation gets too
/// large, in the middle of the smooth area.
fn natural_border(m: &Mesh, tris: &[u32], free: &[bool], max_angle: f64) -> bool {
    let c_max = (0.7 * max_angle).cos();
    with_marks(m.t.len(), |mark| {
        tris.iter().for_each(|&i| mark.set(i));
        let (mut all, mut open) = (0.0, 0.0);
        for &i in tris {
            for k in 0..3 {
                let j = m.adj[i as usize][k];
                if j != NONE && mark.get(j) {
                    continue;
                }
                let t = m.tri(i as usize);
                let l = (t[(k + 1) % 3] - t[k]).norm();
                all += l;
                if j != NONE && free[j as usize] && m.normal[i as usize].dot(m.normal[j as usize]) > c_max {
                    open += l;
                }
            }
        }
        open <= 0.35 * all
    })
}

/// Breadth first patch of whole vertex rings around triangle `s`.
fn ball(m: &Mesh, s: u32, limit: usize, free: &[bool]) -> Vec<u32> {
    with_marks(m.t.len(), |mark| {
        mark.set(s);
        let mut out = vec![s];
        let mut lo = 0;
        while out.len() < limit {
            let hi = out.len();
            for r in lo..hi {
                for p in m.t[out[r] as usize] {
                    for w in m.vs[p as usize]..m.vs[p as usize + 1] {
                        let j = m.vt[w as usize];
                        if !mark.get(j) && free[j as usize] {
                            mark.set(j);
                            out.push(j);
                        }
                    }
                }
            }
            if out.len() == hi {
                break;
            }
            lo = hi;
        }
        out
    })
}

/// Facets in a row through `f` and its neighbour `g`, `half` to each side.
fn strip(m: &Mesh, fac: &Facets, f: u32, g: u32, half: usize, c_max: f64) -> Vec<u32> {
    let n = |f: u32| m.normal[fac.members[f as usize][0] as usize];
    let turn = n(f).cross(n(g)).unit();
    let mut out = fac.members[f as usize].clone();
    for side in [1.0, -1.0] {
        let (mut prev, mut cur) = (f, if side > 0.0 { Some(g) } else { None });
        for _ in 0..half {
            if cur.is_none() {
                // the continuation that keeps turning the same way
                let mut best = 0.9;
                for &i in &fac.members[prev as usize] {
                    for &j in &m.adj[i as usize] {
                        if j == NONE || fac.id[j as usize] == prev {
                            continue;
                        }
                        let h = fac.id[j as usize];
                        let (a, b) = (n(prev), n(h));
                        let s = a.cross(b).unit().dot(turn) * side;
                        if a.dot(b) >= c_max && s > best {
                            best = s;
                            cur = Some(h);
                        }
                    }
                }
            }
            let Some(c) = cur else { break };
            out.extend(&fac.members[c as usize]);
            prev = c;
            cur = None;
        }
    }
    out
}

/// Lets all kinds compete for the patch around seed triangle `s`.
///
/// With `double` only winners of a doubly curved hypothesis are reported,
/// because a single band of a torus or sphere is a perfect cone on its own.
fn best_candidate(s: u32, double: bool, m: &Mesh, fac: &Facets, free: &[bool], p: &Params) -> Option<Patch> {
    let mut found: [Option<Patch>; 7] = Default::default();
    let f = fac.id[s as usize];
    let mut hit = false;
    let mut offer = |kind: Kind, patch: &[u32]| -> bool {
        let Some(fit) = fit_patch(kind, m, patch, p) else { return false };
        let g = grow(fit, m, s, free, p);
        let slot = &mut found[kind as usize];
        let better = g.1.len() > slot.as_ref().map_or(0, |x| x.1.len()) && has_evidence(&g.0, m, &g.1, p.tol)
            && (!p.loose || natural_border(m, &g.1, free, p.max_angle));
        if better {
            *slot = Some(g);
        }
        better
    };
    // doubly curved: whole vertex neighbourhoods of growing size
    // sizes up to what a fine mesh needs to show the curvature
    let sizes: &[usize] = if p.loose { &[2, 12, 40, 100, 250] } else { &[2, 12, 40, 160, 640] };
    for &limit in sizes {
        let patch = ball(m, s, limit, free);
        for kind in [Cylinder, Cone, Sphere, Torus, Ellipsoid] {
            let need = match kind {
                Ellipsoid => 12,
                Cylinder | Cone => 4,
                _ => 2,
            };
            if p.enabled[kind as usize] && patch.len() >= need && !(double && kind <= Cone) {
                hit |= offer(kind, &patch);
            }
        }
        if hit {
            break;
        }
    }
    if double && !hit {
        return None;
    }
    // singly curved: strips of facets across the smooth edges of the facet
    let c_max = (1.05 * p.max_angle).cos();
    let mut tried = Vec::new();
    for &i in &fac.members[f as usize] {
        for &j in &m.adj[i as usize] {
            if j == NONE || fac.id[j as usize] == f || !free[j as usize] || tried.len() >= 8 {
                continue;
            }
            let g = fac.id[j as usize];
            if m.normal[s as usize].dot(m.normal[fac.members[g as usize][0] as usize]) < c_max || tried.contains(&g) {
                continue;
            }
            tried.push(g);
            for half in [4, 2, 1] {
                let patch = strip(m, fac, f, g, half, c_max);
                for kind in [Cylinder, Cone, EllipticCylinder] {
                    if p.enabled[kind as usize] && (kind != EllipticCylinder || half == 4) {
                        offer(kind, &patch);
                    }
                }
            }
        }
    }
    if p.loose {
        let mut s0 = Surface::new(Plane, m.centroid[s as usize], m.normal[s as usize]);
        s0.sign = 1.0;
        let g = grow(s0, m, s, free, p);
        if g.1.len() > fac.members[f as usize].len() {
            found[0] = Some(g);
        }
    }
    let mut best: Option<Patch> = None;
    for g in found.into_iter().flatten() {
        if best.as_ref().is_none_or(|b| g.1.len() as f64 > GAIN * b.1.len() as f64) {
            best = Some(g);
        }
    }
    best.filter(|b| !(double && b.0.kind == Plane))
}

/// Smoothly connected components of the triangles with `ok`.
pub fn smooth_components(m: &Mesh, ok: &[bool], max_angle: f64) -> Vec<Vec<u32>> {
    let c_max = (1.05 * max_angle).cos();
    let mut done = vec![false; ok.len()];
    let mut out = Vec::new();
    for s in 0..ok.len() {
        if ok[s] && !done[s] {
            let c = m.flood(s as u32, usize::MAX, |i, j| ok[j] && m.normal[i].dot(m.normal[j]) >= c_max);
            c.iter().for_each(|&i| done[i as usize] = true);
            out.push(c);
        }
    }
    out
}

/// Finds all closed form surfaces.  Returns the patches; the first
/// `usize` of them are certain planes.
pub fn segment(m: &Mesh, fac: &Facets, p: &Params) -> (Vec<Patch>, usize) {
    let mut out: Vec<Patch> = Vec::new();
    let mut free = vec![true; m.t.len()];
    let take = |out: &mut Vec<Patch>, free: &mut [bool], g: Patch| {
        g.1.iter().for_each(|&i| free[i as usize] = false);
        out.push(g);
    };

    // stage 1: unambiguous planes
    let certain: Vec<usize> = (0..fac.members.len())
        .into_par_iter()
        .filter(|&f| certain_plane(m, &fac.id, &fac.members[f], p))
        .collect();
    for f in certain {
        let tris = fac.members[f].clone();
        let mut s = plane(&m.points(&tris));
        s.sign = orientation(&s, m, &tris);
        take(&mut out, &mut free, (s, tris));
    }
    let planes = out.len();

    // stage 2: whole smooth patches
    let found: Vec<Option<Patch>> = smooth_components(m, &free, p.max_angle)
        .into_par_iter()
        .filter(|c| c.len() >= 4)
        .map(|c| {
            Kind::ALL[..7].iter().filter(|&&k| p.enabled[k as usize]).find_map(|&k| {
                let s = fit_patch(k, m, &c, p)?;
                let tris = members(&s, m, c[0], &free, p);
                (tris.len() >= c.len() && has_evidence(&s, m, &tris, p.tol)).then_some((s, tris))
            })
        })
        .collect();
    for g in found.into_iter().flatten() {
        if g.1.iter().all(|&i| free[i as usize]) {
            take(&mut out, &mut free, g);
        }
    }

    compete(m, fac, &mut free, p, &mut out);
    (out, planes)
}

/// Stage 3: competition of local seeds in the free area.
pub fn compete(m: &Mesh, fac: &Facets, free: &mut [bool], p: &Params, out: &mut Vec<Patch>) {
    let take = |out: &mut Vec<Patch>, free: &mut [bool], g: Patch| {
        g.1.iter().for_each(|&i| free[i as usize] = false);
        out.push(g);
    };
    let skip = match (m.t.len() < 5000, p.loose) {
        (true, _) => 0,
        (_, false) => 4,
        _ => 12,
    };
    let order: Vec<u32> = by_area(m)
        .into_iter()
        .filter(|&s| fac.members[fac.id[s as usize] as usize][0] == s)
        .collect();
    for double in [true, false] {
        let mut idle = vec![false; m.t.len()];
        let mut pos = 0;
        while pos < order.len() {
            let mut batch = Vec::with_capacity(BATCH);
            while pos < order.len() && batch.len() < BATCH {
                let s = order[pos];
                pos += 1;
                if free[s as usize] && !idle[s as usize] {
                    batch.push(s);
                    if skip > 0 {
                        // direct neighbours would mostly repeat the same work
                        m.flood(s, skip, |_, j| free[j]).iter().for_each(|&i| idle[i as usize] = true);
                    }
                }
            }
            let got: Vec<Option<Patch>> =
                batch.par_iter().map(|&s| best_candidate(s, double, m, fac, free, p)).collect();
            for (s, g) in batch.into_iter().zip(got) {
                let Some(g) = g else { continue };
                if g.1.iter().all(|&i| free[i as usize]) {
                    take(out, free, g);
                } else if free[s as usize] {
                    // overlaps with a neighbour accepted in the same batch
                    if let Some(g) = best_candidate(s, double, m, fac, free, p) {
                        take(out, free, g);
                    }
                }
            }
        }
    }
}

/// Turns everything still free into planes.  In loose mode neighbouring facets
/// are merged as long as they stay within the tolerance.
pub fn flatten(m: &Mesh, fac: &Facets, free: &mut [bool], p: &Params) -> Vec<Patch> {
    let mut out = Vec::new();
    for s in by_area(m) {
        if !free[s as usize] {
            continue;
        }
        let tris: Vec<u32> =
            fac.members[fac.id[s as usize] as usize].iter().copied().filter(|&i| free[i as usize]).collect();
        let mut f = plane(&m.points(&tris));
        f.sign = orientation(&f, m, &tris);
        let mut g = (f, tris);
        if p.loose {
            let h = grow(g.0.clone(), m, s, free, p);
            if h.1.len() > g.1.len() {
                g = h;
            }
        }
        g.1.iter().for_each(|&i| free[i as usize] = false);
        out.push(g);
    }
    out
}
