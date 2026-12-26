//! Surfaces of closed form around axes that are known already.
//!
//! Chamfers and fillets of turned parts are often narrower than the patches
//! needed to find a cone or torus locally.  Around the axis of a cylinder that
//! was found exactly, however, all their points fall onto one line or circle
//! of the half plane (radius, height), whatever the width.

use crate::linalg::V3;
use crate::mesh::Mesh;
use crate::segment::{has_evidence, is_member, orientation, Params, Patch};
use crate::surface::{Surface, *};
use rayon::prelude::*;

/// Most vertices that vote, and candidates per scale.
const VOTERS: usize = 1500;
const TRIES: usize = 120;

/// Line or circle in the half plane.
#[derive(Clone, Copy)]
enum Shape {
    Line([f64; 2], [f64; 2]),
    Circle([f64; 2], f64),
}

impl Shape {
    fn line(a: [f64; 2], b: [f64; 2]) -> Option<Shape> {
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = d[0].hypot(d[1]);
        (l > 0.0).then(|| Shape::Line(a, [d[0] / l, d[1] / l]))
    }

    fn circle(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<Shape> {
        let (b, c) = ([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]]);
        let d = 2.0 * (b[0] * c[1] - b[1] * c[0]);
        let (bb, cc) = (b[0] * b[0] + b[1] * b[1], c[0] * c[0] + c[1] * c[1]);
        if d.abs() < 1e-6 * (bb * cc).sqrt() {
            return None;
        }
        let m = [(c[1] * bb - b[1] * cc) / d, (b[0] * cc - c[0] * bb) / d];
        Some(Shape::Circle([a[0] + m[0], a[1] + m[1]], m[0].hypot(m[1])))
    }

    fn dist(&self, q: &[f64; 2]) -> f64 {
        match self {
            Shape::Line(a, d) => ((q[0] - a[0]) * d[1] - (q[1] - a[1]) * d[0]).abs(),
            Shape::Circle(c, r) => ((q[0] - c[0]).hypot(q[1] - c[1]) - r).abs(),
        }
    }

    /// The surface it describes around the axis of `a`.
    fn around(&self, a: &Surface, tol: f64) -> Surface {
        let make = |kind: Kind, z: f64, shape: [f64; 3]| {
            let mut s = Surface::new(kind, a.c + a.z * z, a.z);
            s.s = shape;
            s
        };
        match *self {
            Shape::Line(q, d) if d[1].abs() < 1e-3 => make(Plane, q[1], [0.0; 3]),
            Shape::Line(q, d) if d[0].abs() < 1e-3 => make(Cylinder, q[1], [q[0], 0.0, 0.0]),
            Shape::Line(q, d) => make(Cone, q[1], [q[0], (d[0] / d[1]).atan(), 0.0]),
            Shape::Circle(c, r) if c[0].abs() <= 10.0 * tol => make(Sphere, c[1], [r, 0.0, 0.0]),
            Shape::Circle(c, r) => make(Torus, c[1], [c[0], r, 0.0]),
        }
    }
}

/// Finds cones, tori, spheres, cylinders and planes around the given axes in
/// the free area.  Only surfaces that fit as exactly as the coordinates are
/// rounded count, since any profile looks like a circle on a short piece.
pub fn coaxial(m: &Mesh, axes: &[Surface], free: &mut [bool], p: &Params) -> Vec<Patch> {
    let mut out: Vec<Patch> = Vec::new();
    let sine = (0.5 * p.max_angle).sin();
    let c_max = (1.05 * p.max_angle).cos();
    for a in axes {
        // normals around an axis meet it
        let meets = |i: usize| {
            let r = m.centroid[i] - a.c;
            let t = a.z.cross(r);
            m.normal[i].dot(t).abs() <= sine * t.norm()
        };
        let ok: Vec<bool> = (0..m.t.len()).map(|i| free[i] && meets(i)).collect();
        let mut done = vec![false; m.t.len()];
        let mut parts: Vec<Vec<u32>> = Vec::new();
        for i in 0..m.t.len() {
            if ok[i] && !done[i] {
                let c = m.flood(i as u32, usize::MAX, |i, j| ok[j] && m.normal[i].dot(m.normal[j]) >= c_max);
                c.iter().for_each(|&i| done[i as usize] = true);
                if c.len() >= 12 {
                    parts.push(c);
                }
            }
        }
        let open = &*free;
        let found: Vec<Patch> = parts.par_iter().flat_map_iter(|c| pieces(m, a, c, open, p)).collect();
        for g in found {
            if g.1.iter().all(|&i| free[i as usize]) {
                g.1.iter().for_each(|&i| free[i as usize] = false);
                // the same surface may have been found in several areas
                let q = m.points(&g.1);
                let same = |o: &&mut Patch| o.0.kind == g.0.kind && q.iter().all(|&q| o.0.dist(q) <= p.tol);
                match out.iter_mut().find(same) {
                    Some(o) => o.1.extend(g.1),
                    None => out.push(g),
                }
            }
        }
    }
    out
}

/// All surfaces around one axis in a connected area.
fn pieces(m: &Mesh, a: &Surface, tris: &[u32], free: &[bool], p: &Params) -> Vec<Patch> {
    let mut left: Vec<u32> = tris.to_vec();
    let mut free = free.to_vec();
    let mut out = Vec::new();
    let mut seed = 1u64;
    let mut failures = 0;
    while left.len() >= 12 && failures < 4 {
        let polar = |p: V3| {
            let q = a.local(p);
            [q[0].hypot(q[1]), q[2]]
        };
        let ids = m.vertex_ids(&left);
        let step = ids.len() / VOTERS + 1;
        let q: Vec<[f64; 2]> = ids.iter().step_by(step).map(|&v| polar(m.v[v as usize])).collect();
        let Some(shape) = vote(&q, p.tol, &mut seed) else { break };
        let near = |i: &u32| m.tri(*i as usize).iter().all(|&v| shape.dist(&polar(v)) <= p.tol);
        let on: Vec<u32> = left.iter().copied().filter(near).collect();
        let piece = on.first().and_then(|_| {
            let s = shape.around(a, p.tol);
            if !p.enabled[s.kind as usize] || !s.valid(5.0 * m.size) {
                return None;
            }
            let few: Vec<V3> = m.points(&on);
            let few: Vec<V3> = few.iter().copied().step_by(few.len() / VOTERS + 1).collect();
            let mut s = if s.kind == Plane { s } else { s.refine(&few, m.size, 25, p.tol) };
            s.sign = orientation(&s, m, &on);
            // the axis tells what belongs together, narrow rings may be
            // interrupted where the mesh cuts off an edge
            let mut own: Vec<u32> = Vec::new();
            for _ in 0..3 {
                let member = |i: &u32| is_member(&s, m, *i as usize, p.tol, p.max_angle);
                own = left.iter().copied().filter(member).collect();
                if own.len() < 12 {
                    return None;
                }
                let few = m.points(&own);
                let few: Vec<V3> = few.iter().copied().step_by(few.len() / VOTERS + 1).collect();
                let t = if s.kind == Plane { crate::surface::plane(&few) } else { s.clone().refine(&few, m.size, 15, p.tol) };
                s = Surface { sign: s.sign, ..t };
                if s.kind == Plane {
                    s.sign = orientation(&s, m, &own);
                }
            }
            own.retain(|&i| is_member(&s, m, i as usize, p.tol, p.max_angle));
            // rounding, not approximation: most points are far better than the
            // tolerance
            let pts = m.points(&own);
            let exact = pts.iter().filter(|&&q| s.dist(q) <= p.noise).count();
            // two rings always lie on a cone, any four on a torus
            let mut rows: Vec<f64> = pts.iter().map(|&q| polar(q)).map(|q| if s.kind == Plane { q[0] } else { q[1] }).collect();
            rows.sort_unstable_by(f64::total_cmp);
            let gap = 0.02 * (rows[rows.len() - 1] - rows[0]);
            let distinct = 1 + rows.windows(2).filter(|w| w[1] - w[0] > gap.max(4.0 * p.noise)).count();
            let need = if matches!(s.kind, Sphere | Torus) { 5 } else { 3 };
            (distinct >= need && exact >= 20 && 5 * exact >= 4 * pts.len() && has_evidence(&s, m, &own, p.tol)).then_some((s, own))
        });
        match piece {
            Some(g) => {
                g.1.iter().for_each(|&i| free[i as usize] = false);
                out.push(g);
            }
            None => {
                failures += 1;
                left.retain(|i| !near(i));
            }
        }
        left.retain(|&i| free[i as usize]);
        if on.is_empty() {
            break;
        }
    }
    out
}

/// The line or circle with most points on it.  Lines win against circles that
/// are hardly better.
fn vote(q: &[[f64; 2]], tol: f64, seed: &mut u64) -> Option<Shape> {
    let n = q.len();
    if n < 8 {
        return None;
    }
    let mut random = |n: usize| {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as usize) % n
    };
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in q {
        for k in 0..2 {
            (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]));
        }
    }
    let size = (hi[0] - lo[0]).hypot(hi[1] - lo[1]);
    let mut tries = Vec::new();
    for scale in [1.0, 0.3, 0.1] {
        for _ in 0..TRIES {
            let a = q[random(n)];
            let mut near = || {
                (0..30).map(|_| q[random(n)]).find(|b| {
                    let d = (a[0] - b[0]).hypot(a[1] - b[1]);
                    d <= scale * size && d > 0.05 * scale * size
                })
            };
            let (Some(b), Some(c)) = (near(), near()) else { continue };
            tries.extend(Shape::line(a, b));
            tries.extend(Shape::circle(a, b, c));
        }
    }
    let count = |s: &Shape| q.iter().filter(|q| s.dist(q) <= tol).count();
    let votes: Vec<usize> = tries.iter().map(count).collect();
    let best = |line: bool| {
        (0..tries.len()).filter(|&i| matches!(tries[i], Shape::Line(..)) == line).max_by_key(|&i| (votes[i], usize::MAX - i))
    };
    let (line, circle) = (best(true)?, best(false));
    match circle {
        Some(c) if votes[c] as f64 > 1.1 * votes[line] as f64 => Some(tries[c]),
        _ => Some(tries[line]),
    }
}

/// Spheres in the corners of rounded edges.
///
/// A ball rolling along two edges leaves two cylinders of its own radius, and
/// where their axes meet it turns from one to the other: there its sphere is
/// between them.  Few triangles suffice, since nothing has to be fitted.
pub fn corners(m: &Mesh, known: &[Surface], free: &mut [bool], p: &Params) -> Vec<Patch> {
    let rounds: Vec<&Surface> = known.iter().filter(|s| s.kind == Cylinder).collect();
    let mut balls: Vec<Surface> = Vec::new();
    for (i, a) in rounds.iter().enumerate() {
        for b in &rounds[..i] {
            let n = a.z.cross(b.z);
            let r = 0.5 * (a.s[0] + b.s[0]);
            // closest points of the axes; parallel ones have none
            if (a.s[0] - b.s[0]).abs() > 2.0 * p.tol || a.sign != b.sign || n.norm() < 0.1 {
                continue;
            }
            let d = b.c - a.c;
            let q = a.c + a.z * (d.cross(b.z).dot(n) / n.norm2());
            let o = b.c + b.z * (d.cross(a.z).dot(n) / n.norm2());
            let c = (q + o) * 0.5;
            if (q - o).norm() <= 2.0 * p.tol && !balls.iter().any(|s| s.sign == a.sign && (s.c - c).norm() <= 4.0 * p.tol) {
                let mut s = Surface::new(Sphere, c, a.z);
                (s.s, s.sign) = ([r, 0.0, 0.0], a.sign);
                balls.push(s);
            }
        }
    }
    let mut out = Vec::new();
    for s in balls {
        let on: Vec<bool> = (0..m.t.len()).into_par_iter().map(|i| free[i] && is_member(&s, m, i, p.tol, p.max_angle)).collect();
        for i in 0..m.t.len() {
            if on[i] && free[i] {
                let c = m.flood(i as u32, usize::MAX, |_, j| on[j]);
                c.iter().for_each(|&j| free[j as usize] = false);
                if c.len() >= 6 && has_evidence(&s, m, &c, p.tol) {
                    out.push((s.clone(), c));
                } else {
                    c.iter().for_each(|&j| free[j as usize] = true);
                }
            }
        }
    }
    out
}

/// Axes of the surfaces that are certain, without repetitions, the largest
/// surface first.
pub fn axes<'a>(surfaces: impl Iterator<Item = &'a Surface>, size: f64, most: usize) -> Vec<Surface> {
    let mut out: Vec<Surface> = Vec::new();
    for s in surfaces {
        let known = |a: &Surface| a.z.cross(s.z).norm() < 1e-4 && (a.c - s.c).cross(a.z).norm() < 1e-4 * size;
        if matches!(s.kind, Cylinder | Cone | Torus | Revolution | Helical) && !out.iter().any(known) {
            out.push(s.clone());
        }
        if out.len() == most {
            break;
        }
    }
    out
}
