//! Regular patterns: threads, toothed profiles, circular and linear arrays.
//!
//! The surfaces themselves stay as they are.  A pattern tells which of them
//! belong together and by which rule they repeat.

use crate::distance::Tree;
use crate::linalg::solve;
use crate::linalg::V3;
use crate::mesh::Mesh;
use crate::spline::{Node, Spline};
use crate::step::{describe, Extra};
use crate::surface::{Surface, *};
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Pattern {
    /// `thread`, `cyclic profile`, `circular` or `linear`.
    pub kind: &'static str,
    pub label: String,
    /// Starts of a thread, teeth, or number of repeated elements.
    pub count: usize,
    /// Point on the axis, or the first element of a linear pattern.
    pub c: V3,
    /// Axis, or direction of a linear pattern.
    pub z: V3,
    pub values: Vec<(&'static str, f64)>,
    pub surfaces: Vec<u32>,
}

/// Short form of a length for labels.
fn f(x: f64) -> String {
    let s = format!("{x:.3}");
    s.trim_end_matches('0').trim_end_matches('.').into()
}

/// Largest n for which the closed profile repeats after a turn by 360/n
/// degrees about `m`; 1 without symmetry, None for a circle.
fn symmetry(p: &Spline<2>, m: [f64; 2], tol: f64) -> Option<usize> {
    const N: usize = 360;
    let q: Vec<[f64; 2]> = (0..N).map(|i| p.at(i as f64 / N as f64)).map(|q| [q[0] - m[0], q[1] - m[1]]).collect();
    let r: Vec<f64> = q.iter().map(|q| q[0].hypot(q[1])).collect();
    let (lo, hi) = r.iter().fold((f64::INFINITY, 0.0), |(a, b): (f64, f64), &r| (a.min(r), b.max(r)));
    if hi - lo < 10.0 * tol {
        return None;
    }
    (2..=200)
        .rev()
        .find(|&n| {
            let (s, c) = (2.0 * PI / n as f64).sin_cos();
            q.iter().all(|q| p.distance(c * q[0] - s * q[1] + m[0], s * q[0] + c * q[1] + m[1]).0.abs() <= 3.0 * tol)
        })
        .or(Some(1))
}

/// Centre of the area enclosed by a closed profile.
fn middle(p: &Spline<2>) -> [f64; 2] {
    const N: usize = 720;
    let (mut a, mut x, mut y) = (0.0, 0.0, 0.0);
    let o = p.at(0.0);
    for i in 0..N {
        let (q, r) = (p.at(i as f64 / N as f64), p.at((i + 1) as f64 / N as f64));
        let (q, r) = ([q[0] - o[0], q[1] - o[1]], [r[0] - o[0], r[1] - o[1]]);
        let w = q[0] * r[1] - q[1] * r[0];
        a += w;
        x += w * (q[0] + r[0]) / 3.0;
        y += w * (q[1] + r[1]) / 3.0;
    }
    [o[0] + x / a, o[1] + y / a]
}

/// Centre of the enclosed area, or of the circle that fits an open profile best.
pub fn centre(c: &Spline<2>) -> [f64; 2] {
    if c.closed {
        return middle(c);
    }
    const N: usize = 400;
    let q: Vec<[f64; 2]> = (0..=N).map(|i| c.at(i as f64 / N as f64)).collect();
    let mean = [0, 1].map(|k| q.iter().map(|q| q[k]).sum::<f64>() / q.len() as f64);
    // x² + y² = 2 a x + 2 b y + c
    let (mut m, mut r) = ([0.0; 9], [0.0; 3]);
    for q in &q {
        let (x, y) = (q[0] - mean[0], q[1] - mean[1]);
        let row = [2.0 * x, 2.0 * y, 1.0];
        for i in 0..3 {
            r[i] += row[i] * (x * x + y * y);
            (0..3).for_each(|j| m[3 * i + j] += row[i] * row[j]);
        }
    }
    if solve(&mut m, &mut r) { [mean[0] + r[0], mean[1] + r[1]] } else { mean }
}

/// Line (radius, height) in which a helical surface cuts the half plane at the
/// local angle `at`, over one turn of the cross section.
pub fn meridian(s: &Surface, at: f64) -> Option<Spline<2>> {
    const PARTS: usize = 4;
    let p = s.profile.as_ref()?;
    let w = s.s[0];
    let mut nodes: Vec<Node<2>> = Vec::new();
    let mut phi = 0.0;
    for i in 0..p.nodes.len() - 1 {
        for k in 0..=PARTS {
            if k == 0 && i > 0 {
                continue;
            }
            let g = k as f64 / PARTS as f64;
            let h = p.nodes[i + 1].u - p.nodes[i].u;
            let (q, d) = (p.point(i, g), p.slope(i, g).map(|d| d / h));
            let r = q[0].hypot(q[1]);
            if r < 1e-9 {
                return None;
            }
            let a = q[1].atan2(q[0]);
            phi = if nodes.is_empty() { a } else { phi + (a - phi + PI).rem_euclid(2.0 * PI) - PI };
            nodes.push(Node {
                p: [r, (at - phi) / w],
                t: [(q[0] * d[0] + q[1] * d[1]) / r, -(q[0] * d[1] - q[1] * d[0]) / (r * r * w)],
                u: p.nodes[i].u + g * h,
            });
        }
    }
    Some(Spline { nodes, closed: false })
}

/// Places a planar curve in space.
fn lift(s: &Surface, p: &Spline<2>, place: impl Fn(f64, f64) -> V3) -> Spline<3> {
    let world = |v: V3| (s.x * v[0] + s.y * v[1] + s.z * v[2]).0;
    let zero = place(0.0, 0.0);
    Spline {
        closed: p.closed,
        nodes: p
            .nodes
            .iter()
            .map(|n| Node { p: s.world(place(n.p[0], n.p[1])).0, t: world(place(n.t[0], n.t[1]) - zero), u: n.u })
            .collect(),
    }
}

/// Is `b` on the axis of `a`, with the same direction?
fn coaxial(a: &Surface, c: V3, z: V3, tol: f64) -> bool {
    let d = c - a.c;
    a.z.dot(z).abs() > 1.0 - 1e-5 && (d - a.z * d.dot(a.z)).norm() <= tol
}

/// Finds the patterns and draws the sketches they are generated from.
pub fn find(m: &Mesh, surf: &[Surface], groups: &[Vec<u32>], points: &[Vec<V3>], tol: f64) -> (Vec<Pattern>, Vec<Extra>) {
    let mut out = Vec::new();
    let mut extra = Vec::new();
    threads(m, surf, groups, points, tol, &mut out, &mut extra);
    for (i, s) in surf.iter().enumerate().filter(|(_, s)| s.kind == Extrusion) {
        let Some(p) = s.profile.as_ref().filter(|p| p.closed) else { continue };
        let q = middle(p);
        let Some(n) = symmetry(p, q, tol).filter(|&n| n > 2) else { continue };
        let c = s.world(V3([q[0], q[1], 0.0]));
        let r: Vec<f64> = (0..720).map(|k| p.at(k as f64 / 720.0)).map(|x| (x[0] - q[0]).hypot(x[1] - q[1])).collect();
        let (lo, hi) = r.iter().fold((f64::INFINITY, 0.0), |(a, b): (f64, f64), &r| (a.min(r), b.max(r)));
        let label = format!("{n}-fold profile, diameter {}/{}", f(2.0 * hi), f(2.0 * lo));
        extra.push(Extra::Curve { label: format!("radial sketch of {label}"), c: lift(s, p, |x, y| V3([x, y, 0.0])) });
        let values = vec![("major_diameter", 2.0 * hi), ("minor_diameter", 2.0 * lo)];
        out.push(Pattern { kind: "cyclic profile", label, count: n, c, z: s.z, values, surfaces: vec![i as u32] });
    }
    symmetries(m, surf, groups, tol, &mut out);
    arrays(m, surf, groups, points, tol, &mut out, &mut extra);
    (out, extra)
}

/// A thread is a screw motion of its cross section (radial sketch) or of the
/// line in a plane through the axis (axial sketch).
fn threads(
    m: &Mesh,
    surf: &[Surface],
    groups: &[Vec<u32>],
    points: &[Vec<V3>],
    tol: f64,
    out: &mut Vec<Pattern>,
    extra: &mut Vec<Extra>,
) {
    let mut left: Vec<usize> = (0..surf.len()).filter(|&i| surf[i].kind == Helical && surf[i].s[0] != 0.0).collect();
    left.sort_by_key(|&i| std::cmp::Reverse(groups[i].len()));
    while let Some(&first) = left.first() {
        let s = &surf[first];
        let lead = 2.0 * PI / s.s[0];
        // flats and grooves cut one thread into several faces
        let near = |i: &usize| {
            let o = &surf[*i];
            let l = 2.0 * PI / o.s[0] * o.z.dot(s.z).signum();
            // the motion does not depend on the direction of the axis
            coaxial(s, o.c, o.z, 0.02 * lead.abs()) && ((l.abs() - lead.abs()) / lead).abs() < 0.01 && o.s[0] * s.s[0] > 0.0
        };
        let (own, rest): (Vec<usize>, Vec<usize>) = left.iter().partition(|i| near(i));
        left = rest;
        let q: Vec<V3> = own.iter().flat_map(|&i| &points[i]).map(|&q| s.local(q)).collect();
        let (mut lo, mut hi, mut a, mut b) = (f64::INFINITY, 0.0f64, f64::INFINITY, f64::NEG_INFINITY);
        for q in &q {
            let r = q[0].hypot(q[1]);
            (lo, hi, a, b) = (lo.min(r), hi.max(r), a.min(q[2]), b.max(q[2]));
        }
        let outward: f64 = own
            .iter()
            .flat_map(|&i| &groups[i])
            .map(|&t| {
                let d = m.centroid[t as usize] - s.c;
                m.area[t as usize] * m.normal[t as usize].dot((d - s.z * d.dot(s.z)).unit())
            })
            .sum();
        // a thread with n starts repeats after the n-th part of its lead
        let tri: Vec<[V3; 3]> = own.iter().flat_map(|&i| &groups[i]).map(|&t| m.tri(t as usize)).collect();
        let tree = Tree::new(&tri);
        let pts: Vec<V3> = tri.iter().step_by(tri.len() / 400 + 1).map(|t| (t[0] + t[1] + t[2]) * (1.0 / 3.0)).collect();
        let edge = (own.iter().flat_map(|&i| &groups[i]).map(|&t| m.area[t as usize]).sum::<f64>() / tri.len() as f64).sqrt();
        let limit = (3.0 * tol).max(0.08 * edge);
        let share = |h: f64| {
            let q: Vec<V3> = [h, -h].iter().flat_map(|&h| pts.iter().map(move |&p| p + s.z * h)).collect();
            let d = tree.within(&q, 2.0 * limit);
            (0..pts.len()).filter(|&i| d[i].min(d[i + pts.len()]) <= limit).count() as f64 / pts.len() as f64
        };
        let starts = (1..=12).rev().find(|&n| lead.abs() / (n as f64) < b - a && share(lead.abs() / n as f64) > 0.7);
        // chamfers and other blends are not deep enough for a thread
        if hi - lo < 10.0 * tol {
            continue;
        }
        let hand = if lead > 0.0 { "right" } else { "left" };
        let side = if outward > 0.0 { "external" } else { "internal" };
        let mut label = format!("{side} {hand}-hand thread, lead {}", f(lead.abs()));
        let mut values = vec![("lead", lead), ("major_diameter", 2.0 * hi), ("minor_diameter", 2.0 * lo), ("length", b - a)];
        if let Some(n) = starts {
            label += &format!(", {n} start{}, pitch {}", if n > 1 { "s" } else { "" }, f(lead.abs() / n as f64));
            values.push(("pitch", lead.abs() / n as f64));
        }
        label += &format!(", diameter {}/{}", f(2.0 * hi), f(2.0 * lo));
        let mid = 0.5 * (a + b);
        if let Some(p) = &s.profile {
            // the cross section turns with the height
            let (sn, cs) = (s.s[0] * mid).sin_cos();
            let c = lift(s, p, |x, y| V3([cs * x - sn * y, sn * x + cs * y, mid]));
            extra.push(Extra::Curve { label: format!("radial sketch of {label}"), c });
        }
        // draw the axial one where the face is
        let half = V3(q.iter().fold([0.0; 3], |s, q| [s[0] + q[0], s[1] + q[1], 0.0]));
        let at = if half.norm() > 1e-6 { half[1].atan2(half[0]) } else { 0.0 };
        if let Some(p) = meridian(s, at) {
            let (sn, cs) = at.sin_cos();
            let h: f64 = p.nodes.iter().map(|n| n.p[1]).sum::<f64>() / p.nodes.len() as f64;
            let shift = ((mid - h) / lead).round() * lead;
            let mut c = lift(s, &p, |r, z| V3([cs * r, sn * r, z]));
            c.nodes.iter_mut().for_each(|n| n.p = (V3(n.p) + s.z * shift).0);
            extra.push(Extra::Curve { label: format!("axial sketch of {label}"), c });
        }
        out.push(Pattern {
            kind: "thread",
            label,
            count: starts.unwrap_or(1),
            c: s.c,
            z: s.z,
            values,
            surfaces: own.iter().map(|&i| i as u32).collect(),
        });
    }
}

/// Rotations and screw motions that map parts of the mesh onto themselves.
///
/// Independent of the segmentation: knurls and gears consist of patches that
/// are never exactly equal on iso-surface meshes.  Only structured points
/// count, those that leave the mesh under a small arbitrary rotation.
fn symmetries(m: &Mesh, surf: &[Surface], groups: &[Vec<u32>], tol: f64, out: &mut Vec<Pattern>) {
    const POINTS: usize = 700;
    let area = |i: usize| groups[i].iter().map(|&t| m.area[t as usize]).sum::<f64>();
    let mut big: Vec<usize> =
        (0..surf.len()).filter(|&i| matches!(surf[i].kind, Cylinder | Cone | Torus | Revolution | Helical)).collect();
    big.sort_by(|&a, &b| area(b).total_cmp(&area(a)));
    let mut axes: Vec<(V3, V3)> = Vec::new();
    for s in big.iter().map(|&i| &surf[i]) {
        let known = |a: &(V3, V3)| {
            let d = s.c - a.0;
            a.1.dot(s.z).abs() > 0.9999 && (d - a.1 * d.dot(a.1)).norm() <= 10.0 * tol
        };
        if axes.len() < 3 && !axes.iter().any(known) {
            axes.push((s.c, s.z));
        }
    }
    // a gear may have no rotational surface; its centre is the centroid
    let total: f64 = m.area.iter().sum();
    let mean = (0..m.t.len()).fold(V3::ZERO, |q, i| q + m.centroid[i] * m.area[i]) * (1.0 / total);
    let mut flat: Vec<usize> = (0..surf.len()).filter(|&i| matches!(surf[i].kind, Plane | Extrusion)).collect();
    flat.sort_by(|&a, &b| area(b).total_cmp(&area(a)));
    let sweep = flat.iter().find(|&&i| surf[i].kind == Extrusion);
    let wall = flat.iter().find(|&&i| surf[i].kind == Plane);
    for z in sweep.into_iter().chain(wall).map(|&i| surf[i].z) {
        let known = axes.iter().any(|a| {
            let d = mean - a.0;
            a.1.dot(z).abs() > 0.9999 && (d - z * d.dot(z)).norm() <= 10.0 * tol
        });
        if !known {
            axes.push((mean, z));
        }
    }
    let tri: Vec<[V3; 3]> = (0..m.t.len()).map(|i| m.tri(i)).collect();
    let tree = Tree::new(&tri);
    // points evenly spread over the area
    let step = total / (4 * POINTS) as f64;
    let (mut sum, mut sample) = (0.5 * step, Vec::new());
    for i in 0..m.t.len() {
        sum += m.area[i];
        if sum >= step {
            sum %= step;
            sample.push(m.centroid[i]);
        }
    }
    let edge = (total / m.t.len() as f64).sqrt();
    let limit = (3.0 * tol).max(0.08 * edge);
    for (c, z) in axes {
        let turn = |p: V3, a: f64, h: f64| {
            let d = p - c;
            let along = z * d.dot(z);
            let d = d - along;
            c + along + d * a.cos() + z.cross(d) * a.sin() + z * h
        };
        // distances after several motions, one search tree for all
        let moved = |pts: &[V3], motions: &[(f64, f64)]| -> Vec<Vec<f64>> {
            let q: Vec<V3> = motions.iter().flat_map(|&(a, h)| pts.iter().map(move |&p| turn(p, a, h))).collect();
            let d = tree.within(&q, 4.0 * limit);
            d.chunks(pts.len()).map(|d| d.to_vec()).collect()
        };
        let odd = moved(&sample, &[(0.0123, 0.0), (0.0331, 0.0), (0.0751, 0.0), (0.159, 0.0)]);
        let mut left: Vec<V3> =
            (0..sample.len()).filter(|&i| odd.iter().any(|d| d[i] > 3.0 * limit)).map(|i| sample[i]).collect();
        let least = (left.len() / 5).max(25);
        if left.len() < least {
            continue;
        }
        left = left.iter().copied().step_by(left.len() / POINTS + 1).collect();
        let least = (left.len() / 5).max(25);
        let hits = |d: &[f64]| d.iter().filter(|&&x| x <= limit).count();
        // threads that are known already
        for p in out.iter().filter(|p| p.kind == "thread" && p.z.dot(z).abs() > 0.9999) {
            let h = p.values[0].1 / 6.0;
            let d = moved(&left, &[(PI / 3.0, h), (-PI / 3.0, -h)]);
            let mut i = 0;
            left.retain(|_| {
                i += 1;
                d[0][i - 1] > limit && d[1][i - 1] > limit
            });
        }
        let few = |p: &[V3]| -> Vec<V3> { p.iter().copied().step_by(p.len() / 120 + 1).collect() };
        // screw motions of threads and helical gears whose faces fell apart
        if left.len() >= least {
            const TURN: f64 = 0.35;
            let h: Vec<f64> = left.iter().map(|&p| (p - c).dot(z)).collect();
            let long = h.iter().copied().fold(f64::NEG_INFINITY, f64::max) - h.iter().copied().fold(f64::INFINITY, f64::min);
            let n = ((0.3 * long / limit) as i64).min(400);
            let motions: Vec<(f64, f64)> = (-n..=n).filter(|i| i.abs() > 3).map(|i| (TURN, i as f64 * limit)).collect();
            let q = few(&left);
            let score: Vec<usize> = moved(&q, &motions).iter().map(|d| hits(d)).collect();
            let mut best: Vec<usize> = (0..score.len()).filter(|&k| score[k] * 3 >= q.len()).collect();
            // the shortest lead that also fits other angles
            best.sort_by(|&a, &b| motions[a].1.abs().total_cmp(&motions[b].1.abs()));
            for k in best {
                let peak = |j: i64| (0..=3).all(|d| score.get((j + d) as usize).is_none_or(|&s| s <= score[k]) && score.get((j - d) as usize).is_none_or(|&s| s <= score[k]));
                if !peak(k as i64) {
                    continue;
                }
                // sharpen the lead with growing angles
                let mut lead = motions[k].1 / TURN;
                let mut wide = limit / TURN;
                let mut share = 0.0;
                for a in [0.35, 0.83, 1.71, 2.57] {
                    let t: Vec<(f64, f64)> = (-6..=6).map(|i| (a, (lead + wide * i as f64 / 6.0) * a)).collect();
                    let d = moved(&q, &t);
                    // the mean distance is smooth, the number of hits is not
                    let cost = |d: &Vec<f64>| d.iter().map(|x| x.min(3.0 * limit)).sum::<f64>();
                    let b = (0..t.len()).min_by(|&i, &j| cost(&d[i]).total_cmp(&cost(&d[j]))).unwrap();
                    (lead, share) = (t[b].1 / a, hits(&d[b]) as f64 / q.len() as f64);
                    if share < 0.3 {
                        break;
                    }
                    wide = (0.4 * wide).max(0.3 * limit / a);
                }
                if share < 0.3 {
                    continue;
                }
                let lead = 2.0 * PI * lead;
                let r: Vec<f64> = left.iter().map(|&p| p - c).map(|d| (d - z * d.dot(z)).norm()).collect();
                let (lo, hi) = r.iter().fold((f64::INFINITY, 0.0), |(a, b): (f64, f64), &r| (a.min(r), b.max(r)));
                out.push(Pattern {
                    kind: "thread",
                    label: format!(
                        "{}-hand screw symmetry, lead {}, within diameter {}",
                        if lead > 0.0 { "right" } else { "left" },
                        f(lead.abs()),
                        f(2.0 * hi)
                    ),
                    count: 1,
                    c,
                    z,
                    values: vec![("lead", lead), ("major_diameter", 2.0 * hi), ("minor_diameter", 2.0 * lo)],
                    surfaces: Vec::new(),
                });
                break;
            }
        }
        for _ in 0..3 {
            if left.len() < least {
                break;
            }
            let motions: Vec<(f64, f64)> = (2..=180).map(|n| (2.0 * PI / n as f64, 0.0)).collect();
            // a few points decide which numbers are worth a closer look
            let d = moved(&few(&left), &motions);
            let score: Vec<usize> = d.iter().map(|d| hits(d)).collect();
            let top = *score.iter().max().unwrap() as f64;
            let motions: Vec<(f64, f64)> =
                motions.into_iter().zip(&score).filter(|(_, &s)| s as f64 >= 0.7 * top).map(|x| x.0).collect();
            let d = moved(&left, &motions);
            let score: Vec<usize> = d.iter().map(|d| hits(d)).collect();
            let best = *score.iter().max().unwrap();
            if best < least {
                break;
            }
            // multiples of the symmetry fit as well, the finest one counts
            let k = (0..score.len()).rev().find(|&k| score[k] as f64 >= 0.9 * best as f64).unwrap();
            let n = (2.0 * PI / motions[k].0).round() as usize;
            let own: Vec<V3> = left.iter().zip(&d[k]).filter(|(_, &d)| d <= limit).map(|(&p, _)| p).collect();
            // a slow rotation must not fit, or the points are hardly structured
            let half = moved(&own, &[(PI / n as f64, 0.0)]);
            let mut i = 0;
            left.retain(|_| {
                i += 1;
                d[k][i - 1] > limit
            });
            if 2 * hits(&half[0]) > own.len() {
                continue;
            }
            let r: Vec<f64> = own.iter().map(|&p| p - c).map(|d| (d - z * d.dot(z)).norm()).collect();
            let hi = r.iter().copied().fold(0.0, f64::max);
            let lo = r.iter().copied().fold(f64::INFINITY, f64::min);
            if out.iter().any(|p| p.kind == "circular" && p.count == n && p.z.dot(z).abs() > 0.9999 && p.surfaces.is_empty()) {
                continue;
            }
            out.push(Pattern {
                kind: "circular",
                label: format!("{n}-fold rotational symmetry between diameter {} and {}", f(2.0 * lo), f(2.0 * hi)),
                count: n,
                c,
                z,
                values: vec![("angle", 360.0 / n as f64), ("major_diameter", 2.0 * hi), ("minor_diameter", 2.0 * lo)],
                surfaces: Vec::new(),
            });
        }
    }
}

fn named(s: &Surface) -> String {
    if s.kind == Plane { "plane".into() } else { describe(s) }
}

/// One element that may repeat.
struct Item {
    i: usize,
    p: V3,
    area: f64,
    size: f64,
}

/// Equal surfaces at equal angles around an axis or at equal distances.
fn arrays(
    m: &Mesh,
    surf: &[Surface],
    groups: &[Vec<u32>],
    points: &[Vec<V3>],
    tol: f64,
    out: &mut Vec<Pattern>,
    extra: &mut Vec<Extra>,
) {
    let area = |i: usize| groups[i].iter().map(|&t| m.area[t as usize]).sum::<f64>();
    let items: Vec<Item> = (0..surf.len())
        .filter(|&i| groups[i].len() > 1 && !matches!(surf[i].kind, Helical | Blend | Freeform))
        .map(|i| {
            let (s, a) = (&surf[i], area(i));
            let mut p = groups[i].iter().fold(V3::ZERO, |q, &t| q + m.centroid[t as usize] * m.area[t as usize]) * (1.0 / a);
            if matches!(s.kind, Cylinder | Cone | Torus) {
                p = s.c + s.z * (p - s.c).dot(s.z);
            }
            let size = points[i].iter().map(|&q| (q - p).norm()).fold(0.0, f64::max);
            Item { i, p, area: a, size }
        })
        .collect();
    // sets of equal elements
    let mut sets: Vec<Vec<usize>> = Vec::new();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| items[a].area.total_cmp(&items[b].area));
    for k in order {
        let a = &items[k];
        let same = |o: &usize| {
            let b = &items[*o];
            let (s, t) = (&surf[a.i], &surf[b.i]);
            s.kind == t.kind
                && (a.area - b.area).abs() <= 0.05 * a.area
                && (a.size - b.size).abs() <= 0.05 * a.size + 2.0 * tol
                && (matches!(s.kind, Extrusion | Revolution | Blend | Freeform) || (0..3).all(|j| (s.s[j] - t.s[j]).abs() <= 2.0 * tol))
        };
        match sets.iter_mut().rev().take(40).find(|g| same(&g[0])) {
            Some(g) => g.push(k),
            None => sets.push(vec![k]),
        }
    }
    sets.retain(|g| g.len() > 2);
    // axes worth trying, the largest surfaces first
    let mut axes: Vec<(V3, V3)> = Vec::new();
    let mut big: Vec<usize> =
        (0..surf.len()).filter(|&i| matches!(surf[i].kind, Cylinder | Cone | Torus | Revolution | Helical)).collect();
    big.sort_by(|&a, &b| area(b).total_cmp(&area(a)));
    let cyclic: Vec<(V3, V3)> = out.iter().map(|p| (p.c, p.z)).collect();
    for (c, z) in cyclic.into_iter().chain(big.iter().map(|&i| (surf[i].c, surf[i].z))) {
        let known = |a: &(V3, V3)| {
            let d = c - a.0;
            a.1.dot(z).abs() > 0.9999 && (d - a.1 * d.dot(a.1)).norm() <= 5.0 * tol
        };
        if axes.len() < 24 && !axes.iter().any(known) {
            axes.push((c, z));
        }
    }
    let first = out.len();
    let mut used = vec![false; items.len()];
    for &(c, z) in &axes {
        for g in &sets {
            // rings of equal radius and height
            let mut ring: Vec<(f64, f64, f64, usize)> = Vec::new();
            let x = if z[0].abs() < 0.9 { V3([1.0, 0.0, 0.0]) } else { V3([0.0, 1.0, 0.0]) };
            let x = (x - z * x.dot(z)).unit();
            let y = z.cross(x);
            for &k in g.iter().filter(|&&k| !used[k]) {
                let d = items[k].p - c;
                ring.push((d.dot(z), d.dot(x).hypot(d.dot(y)), d.dot(y).atan2(d.dot(x)), k));
            }
            while let Some(&(h, r, ..)) = ring.first() {
                let near = 5.0 * tol + 0.03 * items[ring[0].3].size;
                let (mut now, rest): (Vec<_>, Vec<_>) =
                    ring.into_iter().partition(|q| (q.0 - h).abs() <= near && (q.1 - r).abs() <= near);
                ring = rest;
                if now.len() < 3 || r <= 2.0 * near {
                    continue;
                }
                now.sort_by(|a, b| a.2.total_cmp(&b.2));
                let n = now.len();
                let gap = |i: usize| (now[(i + 1) % n].2 - now[i].2).rem_euclid(2.0 * PI);
                let step = (0..n).map(gap).fold(f64::INFINITY, f64::min);
                let all = (2.0 * PI / step).round();
                let exact = 2.0 * PI / all;
                if all > 2.0 * n as f64 || !(0..n).all(|i| (gap(i) / exact - (gap(i) / exact).round()).abs() * exact * r <= 2.0 * near) {
                    continue;
                }
                // the elements have to turn with their position
                let turned = now.iter().all(|q| {
                    let (s0, s1) = (&surf[items[now[0].3].i], &surf[items[q.3].i]);
                    let (sn, cs) = (q.2 - now[0].2).sin_cos();
                    let a = s0.z;
                    let t = z * a.dot(z) + (a - z * a.dot(z)) * cs + z.cross(a) * sn;
                    s0.kind == Freeform || s0.kind == Sphere || t.dot(s1.z).abs() > 0.99
                });
                if !turned {
                    continue;
                }
                now.iter().for_each(|q| used[q.3] = true);
                let name = named(&surf[items[now[0].3].i]);
                let ids: Vec<u32> = now.iter().map(|q| items[q.3].i as u32).collect();
                let count = all as usize;
                // several surfaces of one element, such as hole and countersink
                let axis_of = |p: &Pattern| p.z.dot(z).abs() > 0.9999 && {
                    let d = c - p.c;
                    (d - z * d.dot(z)).norm() <= 5.0 * tol
                };
                if let Some(p) = out[first..].iter_mut().find(|p| p.kind == "circular" && p.count == count && axis_of(p)) {
                    p.surfaces.extend(ids);
                    if !p.label.contains(&name) && p.label.len() < 160 {
                        p.label += &format!(", {name}");
                    }
                    continue;
                }
                let missing = if count > n { format!(" ({n} present)") } else { String::new() };
                let label = format!("{count}x around an axis{missing}, diameter {}: {name}", f(2.0 * r));
                extra.push(Extra::Circle { label: format!("pitch circle {}x diameter {}", count, f(2.0 * r)), c: c + z * h, z, x, r });
                let values = vec![("pitch_diameter", 2.0 * r), ("angle", 360.0 / all)];
                out.push(Pattern { kind: "circular", label, count, c: c + z * h, z, values, surfaces: ids });
            }
        }
    }
    let first = out.len();
    for g in &sets {
        let mut free: Vec<usize> = g.iter().copied().filter(|&k| !used[k]).collect();
        if free.len() > 400 {
            continue;
        }
        loop {
            let mut best: Vec<usize> = Vec::new();
            for &a in &free {
                let near = 5.0 * tol + 0.03 * items[a].size;
                for &b in free.iter().filter(|&&b| b != a) {
                    let v = items[b].p - items[a].p;
                    let turned = surf[items[a].i].z.dot(surf[items[b].i].z).abs() < 0.999;
                    if v.norm() <= 2.0 * near || turned {
                        continue;
                    }
                    // a neighbour before the first one means it is no beginning
                    let at = |q: V3| free.iter().copied().find(|&k| (items[k].p - q).norm() <= near);
                    if at(items[a].p - v).is_some() {
                        continue;
                    }
                    let mut row = vec![a, b];
                    while let Some(k) = at(items[row[row.len() - 1]].p + v) {
                        row.push(k);
                    }
                    if row.len() > best.len() {
                        best = row;
                    }
                }
            }
            if best.len() < 3 {
                break;
            }
            free.retain(|k| !best.contains(k));
            let (a, b) = (&items[best[0]], &items[best[best.len() - 1]]);
            let v = (b.p - a.p) * (1.0 / (best.len() - 1) as f64);
            let name = named(&surf[a.i]);
            let ids: Vec<u32> = best.iter().map(|&k| items[k].i as u32).collect();
            let same = |p: &Pattern| {
                p.kind == "linear" && p.count == best.len() && (p.z * p.values[0].1 - v).norm().min((p.z * p.values[0].1 + v).norm()) <= 10.0 * tol
            };
            if let Some(p) = out[first..].iter_mut().find(|p| same(p)) {
                p.surfaces.extend(ids);
                if !p.label.contains(&name) && p.label.len() < 160 {
                    p.label += &format!(", {name}");
                }
                continue;
            }
            let label = format!("{}x in a row, distance {}: {name}", best.len(), f(v.norm()));
            extra.push(Extra::Axis { label: format!("row {}x distance {}", best.len(), f(v.norm())), a: a.p, b: b.p });
            out.push(Pattern {
                kind: "linear",
                label,
                count: best.len(),
                c: a.p,
                z: v.unit(),
                values: vec![("distance", v.norm())],
                surfaces: ids,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetry_of_a_wavy_circle() {
        let q: Vec<[f64; 2]> = (0..=400)
            .map(|i| 2.0 * PI * i as f64 / 400.0)
            .map(|a| [(5.0 + 0.3 * (7.0 * a).cos()) * a.cos(), (5.0 + 0.3 * (7.0 * a).cos()) * a.sin()])
            .collect();
        let p = Spline::interpolate(&q, true);
        assert_eq!(symmetry(&p, [0.0, 0.0], 1e-3), Some(7));
        let m = middle(&p);
        assert!(m[0].hypot(m[1]) < 1e-6);
    }
}
