//! Roundings between two known surfaces.
//!
//! The edge of a thread that is cut off by a plane winds through space, and so
//! does the fillet along it.  No axis and no plane describes it as a whole.
//! The two surfaces do: with their heights `a` and `b` above a point as
//! coordinates, a fillet of radius `r` is the circle `(a + r)² + (b + r)² = r²`
//! everywhere, however the edge runs.  So every single vertex tells the radius,
//! and the third coordinate only has to advance along the edge.
//!
//! A rounding need not be a rolling ball.  The distance from the centre is
//! therefore a smooth field over the way along the edge and the angle between
//! the surfaces.  It is constant for a genuine fillet and needs few cells.

use crate::blend::heights;
use crate::linalg::{solve, v3, V3};
use crate::mesh::{Mesh, NONE};
use crate::segment::{orientation, Params, Patch};
use crate::surface::{Surface, *};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::Arc;

/// Fewest triangles and vertices of a rounding.
const LEAST: usize = 30;
/// How far the radius may be off when a patch is collected.
const LOOSE: f64 = 1.5;

/// A surface as a coordinate: its height at a point.
#[derive(Clone, Debug)]
pub struct Side {
    s: Surface,
    /// Radii of a profile over the angle.  The distance from a wavy
    /// profile has creases inside of its curvature, the radius has none.
    radii: Option<Radii>,
    /// Measure the height square to the profile instead of along the radius.
    square: bool,
    /// +1 if the rounding is where the height is negative.
    turn: f64,
}

/// Radius and slope for equal steps of the angle.
#[derive(Clone, Debug)]
struct Radii {
    from: f64,
    step: f64,
    table: Vec<[f64; 2]>,
}

const PARTS: usize = 1440;

impl Side {
    fn new(s: &Surface, turn: f64, square: bool) -> Side {
        let mut s = s.clone();
        if let Some(c) = s.profile.as_mut().filter(|_| s.kind == Extrusion) {
            // the axis of an extrusion may be anywhere, its middle tells more
            let mid = crate::pattern::centre(c);
            for n in &mut Arc::make_mut(c).nodes {
                (0..2).for_each(|k| n.p[k] -= mid[k]);
            }
            s.c = s.c + s.x * mid[0] + s.y * mid[1];
        }
        let star = matches!(s.kind, Extrusion | Helical);
        let radii = if star { radii(&s) } else { None };
        let mut side = Side { radii, square, turn: turn * s.sign, s };
        if let Some(table) = &side.radii {
            // The radius grows outwards; which side of a profile is positive
            // depends on the way it runs.
            let (i, r) = (PARTS / 2, table.table[PARTS / 2][0]);
            let (sn, cs) = (table.from + table.step * i as f64).sin_cos();
            let p = side.s.world(v3(r * cs, r * sn, 0.0));
            if side.value(p).1.dot(side.s.eval(p).1) * side.turn < 0.0 {
                side.turn = -side.turn;
            }
        }
        side
    }

    /// Height and gradient.
    fn value(&self, p: V3) -> (f64, V3) {
        let Some(table) = &self.radii else {
            let (d, n) = self.s.eval(p);
            return (d * self.turn, n * self.turn);
        };
        let q = self.s.local(p);
        let wind = if self.s.kind == Helical { self.s.s[0] } else { 0.0 };
        let r = q[0].hypot(q[1]).max(1e-300);
        let (h, parts) = (table.step, table.table.len() - 1);
        // the angle jumps opposite to an open profile
        let gap = 0.5 * (2.0 * PI - h * parts as f64);
        let turn = (q[1].atan2(q[0]) - wind * q[2] - table.from + gap).rem_euclid(2.0 * PI) - gap;
        let at = (turn / h).clamp(0.0, parts as f64);
        let i = (at as usize).min(parts - 1);
        let s = at - i as f64;
        let ([p0, d0], [p1, d1]) = (table.table[i], table.table[i + 1]);
        // cubic between the angles
        let (c, d) = (3.0 * (p1 - p0) - h * (2.0 * d0 + d1), 2.0 * (p0 - p1) + h * (d0 + d1));
        let f = p0 + s * (h * d0 + s * (c + s * d));
        let slope = (h * d0 + s * (2.0 * c + s * 3.0 * d)) / h;
        let (x, y) = (q[0] / r, q[1] / r);
        let mut g = v3(x + slope * y / r, y - slope * x / r, slope * wind);
        let mut a = r - f;
        if self.square {
            // to first order: the height over the length of its gradient
            let bend = (2.0 * c + 6.0 * s * d) / (h * h);
            let k = 1.0 / (r * r) + wind * wind;
            let n = (1.0 + slope * slope * k).sqrt();
            let around = v3(-y / r, x / r, -wind) * (slope * bend * k);
            let dn = (around - v3(x, y, 0.0) * (slope * slope / (r * r * r))) / n;
            g = g / n - dn * (a / (n * n));
            a /= n;
        }
        let g = self.s.x * g[0] + self.s.y * g[1] + self.s.z * g[2];
        (a * self.turn, g * self.turn)
    }
}

/// Radius and slope of a profile for equal angles, if every ray from the axis
/// meets it once.
fn radii(s: &Surface) -> Option<Radii> {
    let c = s.profile.as_ref()?;
    const N: usize = 16;
    let polar = |u: f64| {
        let (p, t) = c.value(u);
        let r2 = p[0] * p[0] + p[1] * p[1];
        (p[1].atan2(p[0]), r2.sqrt(), (p[0] * t[1] - p[1] * t[0]) / r2, (p[0] * t[0] + p[1] * t[1]) / r2.sqrt())
    };
    let wrap = |a: f64| (a + PI).rem_euclid(2.0 * PI) - PI;
    // parameter and unwound angle
    let mut us: Vec<(f64, f64)> = Vec::new();
    let end = c.nodes[c.nodes.len() - 1].u;
    let inner = c.nodes.windows(2).flat_map(|w| (0..N).map(move |i| w[0].u + (w[1].u - w[0].u) * i as f64 / N as f64));
    for u in inner.chain([end]) {
        let a = polar(u).0;
        us.push((u, us.last().map_or(a, |l| l.1 + wrap(a - l.1))));
    }
    let way = polar(us[0].0).2.signum();
    if us.iter().any(|&(u, _)| !(polar(u).2 * way > 0.0)) {
        return None;
    }
    if way < 0.0 {
        us.reverse();
    }
    let (from, to) = (us[0].1, us[us.len() - 1].1);
    if to - from > 2.0 * PI + 1e-6 {
        return None;
    }
    let step = (to - from) / PARTS as f64;
    let mut k = 0;
    let table = (0..=PARTS)
        .map(|i| {
            let at = from + step * i as f64;
            while k + 2 < us.len() && us[k + 1].1 < at {
                k += 1;
            }
            let (a, b) = (us[k], us[k + 1]);
            let mut u = a.0 + (b.0 - a.0) * (at - a.1) / (b.1 - a.1).max(1e-300);
            let (lo, hi) = (a.0.min(b.0), a.0.max(b.0));
            for _ in 0..8 {
                let (x, _, dx, _) = polar(u);
                u = (u + wrap(at - x) / dx).clamp(lo, hi);
            }
            let (_, r, dx, dr) = polar(u);
            [r, dr / dx]
        })
        .collect();
    Some(Radii { from, step, table })
}

/// The two surfaces beside a rounding.
#[derive(Clone, Debug)]
pub struct Pair {
    sides: [Side; 2],
    /// The way along the edge is the angle around the axis, not the height.
    angle: bool,
    /// Some points with their coordinates, to begin a search with.
    anchors: Vec<([f64; 2], V3)>,
}

impl Pair {
    /// Way along the edge and its gradient.
    fn along(&self, s: &Surface, p: V3) -> (f64, V3) {
        way(s, self.angle, p)
    }

    /// Way, angle between the surfaces and distance from the centre.
    pub fn coordinates(&self, s: &Surface, p: V3) -> [f64; 3] {
        let [a, b] = [0, 1].map(|k| self.sides[k].value(p).0 + s.s[0]);
        let (sn, cs) = s.s[1].sin_cos();
        [self.along(s, p).0, (b * cs - a * sn).atan2(a * cs + b * sn), a.hypot(b)]
    }

    /// Distance and normal of the field `s.field`.
    pub fn eval(&self, s: &Surface, p: V3) -> (f64, V3) {
        let [(a, ga), (b, gb)] = [0, 1].map(|k| self.sides[k].value(p));
        let (a, b) = (a + s.s[0], b + s.s[0]);
        let l = a.hypot(b).max(1e-300);
        let (sn, cs) = s.s[1].sin_cos();
        let (w, gw) = self.along(s, p);
        let (f, fw, fv) = s.field.as_ref().unwrap().eval(w, (b * cs - a * sn).atan2(a * cs + b * sn));
        let n = ga * (a / l) + gb * (b / l) - gw * fw - (gb * (a / l) - ga * (b / l)) * (fv / l);
        let k = n.norm().max(1e-300);
        ((l - f) / k, n / k)
    }

    /// The point with given coordinates.
    pub fn point(&self, s: &Surface, [w, v]: [f64; 2], l: f64) -> V3 {
        self.solved(s, [w, v], l, self.anchor([w, v], s))
    }

    /// Point of the surface and its derivatives along the edge and across.
    pub fn place(&self, s: &Surface, [w, v]: [f64; 2], start: Option<V3>) -> [V3; 3] {
        let (l, lw, lv) = s.field.as_ref().unwrap().eval(w, v);
        let p = self.solved(s, [w, v], l, start.unwrap_or_else(|| self.anchor([w, v], s)));
        // the coordinates of the point change like those of the field
        let (sn, cs) = (v + s.s[1]).sin_cos();
        let [(_, ga), (_, gb)] = [0, 1].map(|k| self.sides[k].value(p));
        let gw = self.along(s, p).1;
        let m = [ga[0], ga[1], ga[2], gb[0], gb[1], gb[2], gw[0], gw[1], gw[2]];
        let ahead = |r: [f64; 3]| {
            let (mut m, mut r) = (m, r);
            if solve(&mut m, &mut r) { V3(r) } else { V3::ZERO }
        };
        [p, ahead([lw * cs, lw * sn, 1.0]), ahead([lv * cs - l * sn, lv * sn + l * cs, 0.0])]
    }

    /// Point near `p` on the line where the rounding `s` touches the surface
    /// `next`, and the direction of that line.
    ///
    /// The two surfaces have a common tangent plane there, so their
    /// intersection says nothing about the line; the angle does.
    pub fn border(&self, s: &Surface, p: V3, next: &Surface, tol: f64) -> Option<(V3, V3)> {
        let w = self.along(s, p).0;
        let f = s.field.as_ref()?;
        // the height over a side is greatest where the rounding touches it
        let touching = |w: f64, v: f64| {
            (0..12).fold(v, |at, _| {
                let (l, _, slope) = f.eval(w, at);
                v + (slope / l).atan().clamp(-0.3, 0.3)
            })
        };
        [-0.25 * PI, 0.25 * PI]
            .map(|v| {
                // the nearest point of that line
                let mut w = w;
                let mut q = self.place(s, [w, touching(w, v)], Some(p));
                for _ in 0..12 {
                    let step = (p - q[0]).dot(q[1]) / q[1].norm2().max(1e-300);
                    if !step.is_finite() || step.abs() * q[1].norm() <= 1e-3 * tol {
                        break;
                    }
                    w += step * (0.5 * s.s[0] / (step.abs() * q[1].norm())).min(1.0);
                    q = self.place(s, [w, touching(w, v)], Some(q[0]));
                }
                q
            })
            .into_iter()
            .filter(|q| next.dist(q[0]) <= tol)
            .min_by(|a, b| (a[0] - p).norm().total_cmp(&(b[0] - p).norm()))
            .map(|q| (q[0], q[1].unit()))
    }

    fn anchor(&self, [w, v]: [f64; 2], s: &Surface) -> V3 {
        let off = |a: f64| if self.angle { (a + PI).rem_euclid(2.0 * PI) - PI } else { a };
        let scale = if self.angle { 1.0 } else { 1.0 / s.s[0] };
        let far = |x: &[f64; 2]| ((off(x[0] - w) * scale).powi(2) + (x[1] - v).powi(2)).sqrt();
        self.anchors.iter().min_by(|a, b| far(&a.0).total_cmp(&far(&b.0))).map_or(s.c, |a| a.1)
    }

    fn solved(&self, s: &Surface, [w, v]: [f64; 2], l: f64, near: V3) -> V3 {
        let off = |a: f64| if self.angle { (a + PI).rem_euclid(2.0 * PI) - PI } else { a };
        let (sn, cs) = (v + s.s[1]).sin_cos();
        let mut p = near;
        for _ in 0..40 {
            let [(a, ga), (b, gb)] = [0, 1].map(|k| self.sides[k].value(p));
            let (x, gw) = self.along(s, p);
            let mut r = [l * cs - s.s[0] - a, l * sn - s.s[0] - b, off(w - x)];
            let mut m = [ga[0], ga[1], ga[2], gb[0], gb[1], gb[2], gw[0], gw[1], gw[2]];
            if !solve(&mut m, &mut r) {
                break;
            }
            let d = V3(r);
            let n = d.norm();
            // a step longer than the radius leads astray
            p += d * (0.5 * s.s[0] / n.max(1e-300)).min(1.0);
            if n <= 1e-12 * (1.0 + p.norm()) {
                break;
            }
        }
        p
    }
}

fn way(s: &Surface, angle: bool, p: V3) -> (f64, V3) {
    let q = s.local(p);
    if !angle {
        return (q[2], s.z);
    }
    let r2 = (q[0] * q[0] + q[1] * q[1]).max(1e-300);
    (q[1].atan2(q[0]), s.y * (q[0] / r2) - s.x * (q[1] / r2))
}

/// Radius that most vertices agree on up to the factor `width`, and how many.
fn radius(q: &[[f64; 2]], most: f64, width: f64) -> (usize, f64) {
    let mut r: Vec<f64> = (q.iter())
        .filter(|q| q[0] < 0.0 && q[1] < 0.0)
        .map(|q| (2.0 * q[0] * q[1]).sqrt() - q[0] - q[1])
        .filter(|r| *r <= most)
        .collect();
    r.sort_unstable_by(f64::total_cmp);
    // the window with most of them
    let mut best = (0, 0.0);
    let mut j = 0;
    for i in 0..r.len() {
        while r[i] > width * r[j] {
            j += 1;
        }
        if i + 1 - j > best.0 {
            best = (i + 1 - j, r[(i + j) / 2]);
        }
    }
    best
}

/// Finds roundings between the `known` surfaces in the open area.
pub fn roundings(m: &Mesh, known: &[(u32, Surface)], region: &[u32], open: &[bool], p: &Params) -> Vec<Patch> {
    if !p.enabled[Freeform as usize] {
        return Vec::new();
    }
    let mut done = vec![false; m.t.len()];
    let mut out: Vec<Patch> = Vec::new();
    for i in 0..m.t.len() {
        if !open[i] || done[i] {
            continue;
        }
        let area = m.flood(i as u32, usize::MAX, |_, j| open[j]);
        area.iter().for_each(|&i| done[i as usize] = true);
        if area.len() < LEAST {
            continue;
        }
        let mut near: Vec<u32> = area
            .iter()
            .flat_map(|&i| m.adj[i as usize])
            .filter(|&j| j != NONE && !open[j as usize])
            .map(|j| region[j as usize])
            .collect();
        near.sort_unstable();
        near.dedup();
        let near: Vec<&(u32, Surface)> = known.iter().filter(|k| near.binary_search(&k.0).is_ok()).collect();
        let pairs: Vec<[&(u32, Surface); 2]> =
            (0..near.len()).flat_map(|i| (0..i).map(move |j| (j, i))).map(|(j, i)| [near[j], near[i]]).collect();
        let mut found: Vec<Patch> =
            pairs.into_par_iter().flat_map_iter(|k| between(m, k, region, &area, p)).collect();
        // the largest first, others may not take their triangles
        found.sort_by_key(|g| std::cmp::Reverse(g.1.len()));
        let mut taken = std::collections::HashSet::new();
        for (s, tris) in found {
            if 10 * tris.iter().filter(|i| taken.contains(*i)).count() > tris.len() {
                continue;
            }
            let own: Vec<u32> = tris.into_iter().filter(|i| taken.insert(*i)).collect();
            out.push((s, own));
        }
    }
    out
}

/// Roundings between two surfaces, inside and outside.
fn between(m: &Mesh, known: [&(u32, Surface); 2], region: &[u32], area: &[u32], p: &Params) -> Vec<Patch> {
    let ids = m.vertex_ids(area);
    let step = ids.len() / 20000 + 1;
    let mut out = Vec::new();
    for turn in [1.0, -1.0] {
        // Heights over a wavy profile may be meant along the radius or square to
        // it.  The right one makes the radius the same all along the edge.
        let some: Vec<u32> = ids.iter().step_by(step).copied().collect();
        let ways = |k: usize| if Side::new(&known[k].1, turn, false).radii.is_some() { 2 } else { 1 };
        let measures = (0..ways(0)).flat_map(|a| (0..ways(1)).map(move |b| [a == 1, b == 1]));
        let Some((_, _, sides)) = measures
            .map(|square| {
                let sides = [0, 1].map(|k| Side::new(&known[k].1, turn, square[k]));
                let q: Vec<[f64; 2]> = some.par_iter().map(|&v| [0, 1].map(|k| sides[k].value(m.v[v as usize]).0)).collect();
                let (count, _) = radius(&q, 0.25 * m.size, 1.03);
                (count, q, sides)
            })
            .rev()
            .max_by_key(|x| x.0)
        else {
            continue;
        };
        let heights = |v: u32| [0, 1].map(|k| sides[k].value(m.v[v as usize]).0);
        let q: Vec<[f64; 2]> = some.par_iter().map(|&v| heights(v)).collect();
        let (count, wide) = radius(&q, 0.25 * m.size, 1.2);
        if count < LEAST {
            continue;
        }
        let (same, r) = radius(&q, 0.25 * m.size, 1.03);
        // the same everywhere, or only about the same
        let even = 5 * same >= 4 * count;
        let r = if even { r } else { wide };
        // a triangle across the border reaches one edge beyond it
        let beyond = (3f64.sqrt() * m.grid / r).clamp(0.2, 0.7);
        let on = |v: u32| {
            let [a, b] = heights(v).map(|a| a + r);
            let (l, t) = (a.hypot(b), b.atan2(a));
            l < LOOSE * r && l * LOOSE > r && (-beyond..0.5 * PI + beyond).contains(&t)
        };
        let member = |i: u32| {
            let [(a, ga), (b, gb)] = [0, 1].map(|k| sides[k].value(m.centroid[i as usize]));
            m.t[i as usize].iter().all(|&v| on(v)) && (ga * (a + r) + gb * (b + r)).unit().dot(m.normal[i as usize]) * turn > 0.5
        };
        let mine: std::collections::HashSet<u32> = area.par_iter().copied().filter(|&i| member(i)).collect();
        let mut seen = std::collections::HashSet::new();
        let mut seeds: Vec<u32> = mine.iter().copied().collect();
        seeds.sort_unstable();
        for i in seeds {
            if seen.contains(&i) {
                continue;
            }
            let tris = m.flood(i, usize::MAX, |_, j| mine.contains(&(j as u32)));
            seen.extend(tris.iter().copied());
            // it leads from one to the other and is tangential to both
            let meets = |k: usize| {
                let mut at: Vec<f64> = tris
                    .iter()
                    .flat_map(|&i| (0..3).map(move |c| (i as usize, c)))
                    .filter(|&(i, c)| m.adj[i][c] != NONE && region[m.adj[i][c] as usize] == known[k].0)
                    .map(|(i, c)| {
                        let h = heights(m.t[i][c]).map(|a| a + r);
                        h[1 - k].atan2(h[k])
                    })
                    .collect();
                at.sort_unstable_by(f64::total_cmp);
                at.len() >= 6 && at[at.len() / 2].abs() < 0.35
            };
            if tris.len() >= LEAST && meets(0) && meets(1) {
                out.extend(fit(m, tris, &sides, r, even, p));
            }
        }
    }
    out
}

/// Fits the field to a strip between two surfaces.
fn fit(m: &Mesh, tris: Vec<u32>, sides: &[Side; 2], r: f64, even: bool, p: &Params) -> Option<Patch> {
    // What advances along the edge: height or angle of one of the surfaces, or
    // the direction in which the strip is long.
    let mean = tris.iter().fold(V3::ZERO, |s, &i| s + m.centroid[i as usize]) / tris.len() as f64;
    let mut sum = crate::linalg::Sym3::default();
    tris.iter().for_each(|&i| sum.add(m.centroid[i as usize] - mean, 1.0));
    let axis = |k: &&Surface| !matches!(k.kind, Plane | Sphere | Ellipsoid | Freeform | Blend);
    let mut frames: Vec<(V3, V3)> = sides.iter().map(|k| &k.s).filter(axis).map(|k| (k.c, k.z)).collect();
    frames.extend(sum.eigen().1.map(|z| (mean, z)));
    let mut best: Option<(f64, Surface, bool)> = None;
    for (c, z) in frames {
        for angle in [false, true] {
            let s = Surface::new(Blend, c, z);
            let mut rate: Vec<f64> = tris
                .iter()
                .map(|&i| {
                    let q = m.centroid[i as usize];
                    let [a, b] = [0, 1].map(|k| sides[k].value(q).1);
                    way(&s, angle, q).1.unit().dot(b.cross(a).unit())
                })
                .collect();
            let k = rate.len() / 50;
            rate.sort_unstable_by(f64::total_cmp);
            let least = rate[k].max(-rate[rate.len() - 1 - k]);
            if least > best.as_ref().map_or(0.1, |b| 1.1 * b.0.abs()) {
                best = Some((if rate[k] > 0.0 { least } else { -least }, s, angle));
            }
        }
    }
    let (way_sign, mut s, angle) = best?;
    // way, angle and distance form a right-handed system
    let sides = if way_sign > 0.0 { sides.clone() } else { [sides[1].clone(), sides[0].clone()] };
    s.s = [r, 0.25 * PI, 0.0];
    let ids = m.vertex_ids(&tris);
    let mut closed = false;
    if angle {
        let turn = |s: &Surface, p: V3| way(s, true, p).0;
        let mut phi: Vec<f64> = ids.iter().map(|&v| turn(&s, m.v[v as usize])).collect();
        phi.sort_unstable_by(f64::total_cmp);
        phi.push(phi[0] + 2.0 * PI);
        let gap = (1..phi.len()).max_by(|&i, &j| (phi[i] - phi[i - 1]).total_cmp(&(phi[j] - phi[j - 1])))?;
        let wide = tris.iter().map(|&i| {
            let t = m.tri(i as usize).map(|p| turn(&s, p));
            (0..3).map(|k| (t[(k + 1) % 3] - t[k]).rem_euclid(2.0 * PI)).map(|d| d.min(2.0 * PI - d)).fold(0.0, f64::max)
        });
        closed = phi[gap] - phi[gap - 1] <= wide.fold(0.0, f64::max);
        if !closed {
            // the angle jumps in the middle of the gap
            let (sn, cs) = (0.5 * (phi[gap] + phi[gap - 1]) + PI).sin_cos();
            let (x, y) = (s.x, s.y);
            (s.x, s.y) = (x * cs + y * sn, y * cs - x * sn);
        }
    }
    let mut pair = Pair { sides, angle, anchors: Vec::new() };
    let member: std::collections::HashSet<u32> = tris.iter().copied().collect();
    let inner = |v: &u32| m.around(*v as usize).iter().all(|i| member.contains(i));
    // between the two borders a vertex counts even if a neighbour is lost
    let own: Vec<(V3, [f64; 3], bool)> = (ids.iter())
        .map(|v| (m.v[*v as usize], inner(v)))
        .map(|(q, i)| (q, pair.coordinates(&s, q), i))
        .map(|(q, c, i)| (q, c, i || c[1].abs() < 0.25 * PI - 0.05))
        .collect();
    pair.anchors = own.iter().step_by(own.len() / 400 + 1).map(|q| ([q.1[0], q.1[1]], q.0)).collect();
    s.pair = Some(Arc::new(pair));
    // the same allowance for the chords of the facets as for other blends
    let mut chord: Vec<f64> = tris.iter().map(|&i| m.chord_at(i as usize)).collect();
    let mid = chord.len() / 2;
    let tol = p.tol.max(0.1 * *chord.select_nth_unstable_by(mid, f64::total_cmp).1);
    let area = tris.iter().map(|&i| m.area[i as usize]).sum();
    // A screw motion by one lead changes a thread as little as a plane along
    // it, a part of a turn does not change a gear.
    let sides = &s.pair.as_ref()?.sides;
    let leads = sides.iter().filter(|k| k.s.kind == Helical).map(|k| 2.0 * PI / k.s.s[0].abs());
    let same = |l: &f64| {
        let (sn, cs) = l.sin_cos();
        let turned = |d: V3| d * cs + s.z.cross(d) * sn + s.z * (s.z.dot(d) * (1.0 - cs));
        let moved = |q: V3| if angle { s.c + turned(q - s.c) } else { q + s.z * *l };
        own.iter().step_by(own.len() / 50 + 1).all(|q| sides.iter().all(|k| (k.value(q.0).0 - k.value(moved(q.0)).0).abs() <= tol))
    };
    let period = if !angle {
        leads.into_iter().find(same)
    } else if closed {
        (2..=(own.len() / 40).min(400)).rev().map(|k| 2.0 * PI / k as f64).find(same)
    } else {
        None
    };
    let s = heights(s, &own, closed, period, even, area, tol)?;
    // Where a third surface takes part the strip ends.
    // Beyond its borders a vertex lies on one of the sides already.
    let pair = s.pair.clone()?;
    let on = |i: &u32| {
        let q = m.tri(*i as usize);
        let own = q.map(|q| s.dist(q) <= tol);
        let beside = |q: V3| {
            pair.coordinates(&s, q)[1].abs() > 0.25 * PI - 0.05 && pair.sides.iter().any(|k| k.value(q).0.abs() <= 2.0 * tol)
        };
        own.contains(&true) && (0..3).all(|k| own[k] || beside(q[k]))
    };
    let good: std::collections::HashSet<u32> = tris.iter().copied().filter(on).collect();
    let mut seen = std::collections::HashSet::new();
    let mut parts = Vec::new();
    for &i in tris.iter().filter(|i| good.contains(i)) {
        if !seen.contains(&i) {
            let c = m.flood(i, usize::MAX, |_, j| good.contains(&(j as u32)));
            seen.extend(c.iter().copied());
            parts.push(c);
        }
    }
    // What fits in places only is something else, perhaps a single surface that
    // another stage finds.
    let mut own = parts.into_iter().max_by_key(|c| c.len()).filter(|c| c.len() >= LEAST && 2 * c.len() > tris.len())?;
    // Between their vertices the sides are known less exactly.  Small islands
    // that are off by little more belong to the strip around them.
    let mut set: std::collections::HashSet<u32> = own.iter().copied().collect();
    let mut seen = std::collections::HashSet::new();
    for &i in tris.iter().filter(|i| !good.contains(i)) {
        if seen.contains(&i) {
            continue;
        }
        let c = m.flood(i, usize::MAX, |_, j| member.contains(&(j as u32)) && !set.contains(&(j as u32)));
        seen.extend(c.iter().copied());
        let inside = c.iter().all(|&i| m.adj[i as usize].iter().all(|j| member.contains(j)));
        if inside && 50 * c.len() <= own.len() && c.iter().all(|&i| m.tri(i as usize).iter().all(|&q| s.dist(q) <= 4.0 * tol)) {
            set.extend(c.iter().copied());
            own.extend(c);
        }
    }
    // an exact fit elsewhere must not cast them out again
    let slack = tris.iter().filter(|i| set.contains(i) && !good.contains(i)).flat_map(|&i| m.tri(i as usize)).map(|q| s.dist(q));
    let s = Surface { slack: slack.fold(s.slack, f64::max), ..s };
    let tris = own;
    let sign = orientation(&s, m, &tris);
    Some((Surface { sign, ..s }, tris))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spline::{Node, Spline};
    use crate::surface::HeightField;

    /// Lobed prism around the point (3, -2), described from another axis.
    fn lobes(n: f64, depth: f64) -> Surface {
        let mut s = Surface::new(Extrusion, v3(1.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
        let mid = s.local(v3(3.0, -2.0, 0.0));
        let nodes = (0..=96).map(|i| {
            let u = 2.0 * PI * i as f64 / 96.0;
            let (r, d) = (5.0 + depth * (n * u).cos(), -n * depth * (n * u).sin());
            let (sn, cs) = u.sin_cos();
            Node { p: [mid[0] + r * cs, mid[1] + r * sn], t: [d * cs - r * sn, d * sn + r * cs], u }
        });
        s.profile = Some(Arc::new(Spline { closed: true, nodes: nodes.collect() }));
        s.sign = 1.0;
        s
    }

    fn top() -> Surface {
        let mut s = Surface::new(Plane, v3(0.0, 0.0, 4.0), v3(0.0, 0.0, 1.0));
        s.sign = 1.0;
        s
    }

    /// Rounding of radius 1 around the edge between prism and top plane.
    fn rounding(square: bool) -> Surface {
        let sides = [Side::new(&top(), 1.0, false), Side::new(&lobes(4.0, 0.3), 1.0, square)];
        let mut s = Surface::new(Blend, v3(3.0, -2.0, 0.0), v3(0.0, 0.0, 1.0));
        s.s = [1.0, 0.25 * PI, 0.0];
        let (cells, step) = ([4, 2], [0.5 * PI, 0.5]);
        s.field = Some(Arc::new(HeightField { net: vec![1.0; 7 * 5], cells, origin: [-PI, -0.5], step, closed: true, repeat: 1 }));
        let anchors = (0..64)
            .map(|i| 2.0 * PI * i as f64 / 64.0 - PI)
            .map(|a| ([a, 0.0], v3(3.0 + 4.5 * a.cos(), -2.0 + 4.5 * a.sin(), 3.7)))
            .collect();
        s.pair = Some(Arc::new(Pair { sides, angle: true, anchors }));
        s
    }

    #[test]
    fn height_is_measured_from_the_middle_of_the_profile() {
        let k = Side::new(&lobes(4.0, 0.3), 1.0, false);
        assert!((k.s.c - v3(3.0, -2.0, 0.0)).norm() < 1e-3);
        // on a crest and in a valley
        assert!((k.value(v3(3.0 + 6.3, -2.0, 1.0)).0 - 1.0).abs() < 1e-3);
        let a = 0.25 * PI;
        assert!(k.value(v3(3.0 + 4.7 * a.cos(), -2.0 + 4.7 * a.sin(), 1.0)).0.abs() < 1e-3);
    }

    #[test]
    fn an_open_profile_has_a_middle_too() {
        let mut s = lobes(12.0, 0.2);
        let c = Arc::make_mut(s.profile.as_mut().unwrap());
        c.closed = false;
        c.nodes.truncate(65);
        let k = Side::new(&s, 1.0, false);
        assert!(k.radii.is_some() && (k.s.c - v3(3.0, -2.0, 0.0)).norm() < 0.1);
        for i in 1..20 {
            // on the profile and beside it, but not in the gap
            let a = 0.2 * i as f64;
            let r = 5.0 + 0.2 * (12.0 * a).cos();
            let at = |r: f64| k.value(v3(3.0 + r * a.cos(), -2.0 + r * a.sin(), 1.0)).0;
            assert!(at(r).abs() < 2e-3 && (at(r + 0.5) - 0.5).abs() < 0.02);
        }
        // whichever way the profile runs, a side agrees with its surface
        let mut back = s.clone();
        let c = Arc::make_mut(back.profile.as_mut().unwrap());
        c.nodes.reverse();
        let end = c.nodes[0].u;
        c.nodes.iter_mut().for_each(|n| (n.u, n.t) = (end - n.u, n.t.map(|x| -x)));
        for s in [s, back] {
            let p = v3(3.0 - 5.5, -2.0, 1.0);
            assert!(Side::new(&s, 1.0, false).value(p).1.dot(s.eval(p).1) > 0.0);
        }
    }

    #[test]
    fn gradient_of_the_height() {
        for square in [false, true] {
            let k = Side::new(&lobes(4.0, 0.3), -1.0, square);
            for i in 0..20 {
                let a = 0.31 * i as f64;
                let p = v3(3.0 + 5.2 * a.cos(), -2.0 + 5.2 * a.sin(), 0.7);
                let g = k.value(p).1;
                for (j, e) in [v3(1e-5, 0.0, 0.0), v3(0.0, 1e-5, 0.0), v3(0.0, 0.0, 1e-5)].into_iter().enumerate() {
                    let d = (k.value(p + e).0 - k.value(p - e).0) / 2e-5;
                    assert!((g[j] - d).abs() < 0.02, "square {square} at {a}: {} instead of {d}", g[j]);
                }
            }
        }
    }

    #[test]
    fn points_and_coordinates_match() {
        for square in [false, true] {
            let s = rounding(square);
            let pair = s.pair.as_ref().unwrap();
            for i in 0..30 {
                let (w, v) = (0.2 * i as f64 - 3.0, 0.05 * i as f64 - 0.7);
                let [p, dw, dv] = pair.place(&s, [w, v], None);
                let q = pair.coordinates(&s, p);
                assert!((q[0] - w).abs() + (q[1] - v).abs() + (q[2] - 1.0).abs() < 1e-7);
                assert!(s.dist(p) < 1e-7);
                // the tangents are those of the surface
                let n = s.eval(p).1.unit();
                assert!(n.dot(dw.unit()).abs() < 1e-3 && n.dot(dv.unit()).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn a_rounding_ends_where_it_touches_its_sides() {
        let s = rounding(true);
        let pair = s.pair.as_ref().unwrap();
        let near = v3(3.0 + 4.1, -2.0 + 0.2, 4.0);
        let (q, t) = pair.border(&s, near, &top(), 1e-3).unwrap();
        assert!((q[2] - 4.0).abs() < 1e-6 && t[2].abs() < 1e-3);
        // no other point of the line is nearer
        assert!((near - q).unit().dot(t).abs() < 0.02);
        assert!(pair.border(&s, near, &Surface::new(Plane, v3(0.0, 0.0, 9.0), v3(0.0, 0.0, 1.0)), 1e-3).is_none());
    }

    #[test]
    fn most_frequent_radius() {
        // points on roundings of radius 2 and a few others
        let on = |r: f64, t: f64| [r * t.cos() - r, r * t.sin() - r];
        let mut q: Vec<[f64; 2]> = (1..60).map(|i| on(2.0, 0.025 * i as f64)).collect();
        q.extend((1..20).map(|i| on(2.0 + 0.3 * i as f64, 0.7)));
        let (n, r) = radius(&q, 100.0, 1.03);
        assert!(n >= 59 && (r - 2.0).abs() < 1e-9);
    }
}
