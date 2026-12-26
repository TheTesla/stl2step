//! Boundary representation: contours between regions, loops and faces.
//!
//! Neighbouring faces share edges and vertices, so a closed mesh yields a
//! watertight solid.

use crate::curve::{self, Curve, Fit};
use crate::distance::Tree;
use crate::linalg::{solve, V3};
use crate::mesh::{Mesh, NONE};
use crate::segment::Params;
use crate::spline::{Node, Spline};
use crate::surface::{Surface, *};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Curve between two vertices; closed curves start and end in the same one.
pub struct Edge {
    pub ends: [usize; 2],
    pub curve: Curve,
}

/// Loops of `(edge, forward)` on one surface.
pub struct Face {
    pub surface: usize,
    pub loops: Vec<Vec<(usize, bool)>>,
    pub body: u32,
}

#[derive(Default)]
pub struct Brep {
    pub vertices: Vec<V3>,
    pub edges: Vec<Edge>,
    pub faces: Vec<Face>,
}

/// Moves `p` onto the common intersection of the surfaces with the smallest
/// possible displacement.  Returns the point and the remaining distance.
pub fn project(p: V3, on: &[&Surface], noise: f64) -> (V3, f64) {
    let mut q = p;
    let mut best = (p, f64::INFINITY);
    let mut last = V3::ZERO;
    for _ in 0..25 {
        let ev: Vec<(f64, V3)> = on.iter().map(|s| s.eval(q)).collect();
        let w = ev.iter().map(|e| e.0.abs()).fold(0.0, f64::max);
        if !w.is_finite() {
            break;
        }
        if w < best.1 {
            best = (q, w);
        } else if on.len() > 2 && last.norm() > 100.0 * noise {
            // the step to a corner went too far
            last = last * 0.4;
            q = best.0 + last;
            continue;
        } else if w > 0.9 * best.1 {
            break;
        }
        if w <= 0.01 * noise {
            break;
        }
        // damped normal equations; damping only matters for tangential contact
        let mut a = [0.0; 9];
        let mut b = [0.0; 3];
        for (d, n) in &ev {
            for i in 0..3 {
                b[i] -= n[i] * d;
                for j in 0..3 {
                    a[3 * i + j] += n[i] * n[j];
                }
            }
        }
        for i in 0..3 {
            a[4 * i] += 1e-4;
        }
        if !solve(&mut a, &mut b) {
            break;
        }
        last = V3(b);
        q += last;
    }
    best
}

/// Distance of a point from a line segment.
fn off(q: V3, line: &[V3]) -> f64 {
    let d = line[1] - line[0];
    let s = ((q - line[0]).dot(d) / d.norm2().max(1e-300)).clamp(0.0, 1.0);
    (line[0] + d * s - q).norm()
}

fn length(q: &[V3]) -> f64 {
    q.windows(2).map(|w| (w[1] - w[0]).norm()).sum()
}

/// Does the curve stay close to the polyline it was fitted to?
fn follows(c: &Curve, pts: &[V3], tol: f64) -> bool {
    (0..=4 * pts.len()).all(|i| {
        let q = c.at(i as f64 / (4 * pts.len()) as f64);
        pts.windows(2).any(|w| off(q, w) <= tol)
    })
}

/// Replaces an overshooting spline by its polyline.
fn tame(c: Curve, pts: &[V3]) -> Vec<Curve> {
    let long = pts.windows(2).map(|w| (w[1] - w[0]).norm()).fold(0.0, f64::max);
    if follows(&c, pts, 0.3 * long) {
        return vec![c];
    }
    pts.windows(2).map(|w| Curve::Line { a: w[0], b: w[1] }).collect()
}

/// Triangles at the border of a region whose vertices can not be moved onto
/// the surface of the region.  They would tear the contour off the surface.
pub fn misfits(m: &Mesh, region: &[u32], surf: &[Surface], p: &Params) -> Vec<u32> {
    let mut b = Builder::new(m, region, surf, p);
    b.chains();
    let limit = 8.0 * p.tol;
    let mut out: Vec<u32> = b
        .around
        .iter()
        .flat_map(|(&v, on)| {
            let q = b.moved(v, on);
            let a = m.vs[v as usize] as usize..m.vs[v as usize + 1] as usize;
            m.vt[a].iter().copied().filter(move |&t| surf[region[t as usize] as usize].dist(q) > limit)
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

struct Chain {
    seq: Vec<u32>,
    sig: Vec<u32>,
    ring: bool,
}

struct Builder<'a> {
    m: &'a Mesh,
    region: &'a [u32],
    surf: &'a [Surface],
    p: &'a Params,
    edge_tol: f64,
    around: HashMap<u32, Vec<u32>>,
    vertex_of: HashMap<u32, usize>,
    /// Corners that keep their mesh position.
    pinned: HashSet<u32>,
    out: Brep,
}

/// Derives the boundary representation from the segmented mesh.
///
/// Smoothed contours may run into each other where faces are narrow.  Such
/// contours are derived again with less freedom.
///
/// Also returns the triangles along contours that still cross or leave their
/// curved surface.
/// Point close to `p` and close to all surfaces.
///
/// Where surfaces meet at a small angle their intersection is hardly defined
/// sideways: an error of a micrometre moves it by a whole cell.  So a move
/// costs a little, a hundredth of its length counts like a distance.
fn glance(p: V3, on: &[&Surface]) -> V3 {
    let mut q = p;
    for _ in 0..12 {
        let mut a = [0.0; 9];
        let mut b = [0.0; 3];
        for (d, n) in on.iter().map(|s| s.eval(q)) {
            for i in 0..3 {
                b[i] -= n[i] * d;
                for j in 0..3 {
                    a[3 * i + j] += n[i] * n[j];
                }
            }
        }
        for i in 0..3 {
            a[4 * i] += 1e-4;
            b[i] += 1e-4 * (p[i] - q[i]);
        }
        if !solve(&mut a, &mut b) {
            return p;
        }
        q += V3(b);
        if V3(b).norm() < 1e-4 * (q - p).norm() {
            break;
        }
    }
    if q.is_finite() { q } else { p }
}

/// Where two surfaces touch: distance to the line of contact, measured across
/// it, and that direction.
///
/// Beside the line of contact the normals turn apart, fastest across it.  `h`
/// is the step for the curvatures.
fn contact(q: V3, a: &Surface, b: &Surface, h: f64) -> Option<(f64, V3)> {
    let (n, k) = (a.eval(q).1, b.eval(q).1);
    if n.cross(k).norm() > 0.5 {
        return None;
    }
    let sign = n.dot(k).signum();
    let turn = |q: V3| a.eval(q).1 - b.eval(q).1 * sign;
    let x = n.perpendicular();
    let y = n.cross(x);
    let (dx, dy) = (
        (turn(q + x * h) - turn(q - x * h)) * (0.5 / h),
        (turn(q + y * h) - turn(q - y * h)) * (0.5 / h),
    );
    // eigenvector of the difference of both curvature tensors
    let (p, r, s) = (x.dot(dx), y.dot(dy), 0.5 * (x.dot(dy) + y.dot(dx)));
    let root = (0.25 * (p - r).powi(2) + s * s).sqrt();
    let bend = 0.5 * (p + r) + root * if p + r < 0.0 { -1.0 } else { 1.0 };
    let w = 0.5 * (2.0 * s).atan2(p - r) + if p + r < 0.0 { std::f64::consts::FRAC_PI_2 } else { 0.0 };
    let u = x * w.cos() + y * w.sin();
    // without a clear difference of the curvatures there is no line
    (bend.abs() * h > 1e-5).then(|| (turn(q).dot(u) / bend, u))
}

/// Like [`project`], but where surfaces touch each other the point also moves
/// onto their line of contact.  `None` if they do not really touch.
fn touch(p: V3, on: &[&Surface], noise: f64, tol: f64, h: f64) -> Option<V3> {
    let pairs: Vec<(usize, usize)> = (0..on.len())
        .flat_map(|i| (i + 1..on.len()).map(move |j| (i, j)))
        .filter(|&(i, j)| contact(p, on[i], on[j], h).is_some())
        .collect();
    if pairs.is_empty() {
        return None;
    }
    let mut q = p;
    for _ in 0..20 {
        let mut rows: Vec<(f64, V3)> = on.iter().map(|s| s.eval(q)).collect();
        for &(i, j) in &pairs {
            rows.push(contact(q, on[i], on[j], h)?);
        }
        let mut a = [0.0; 9];
        let mut b = [0.0; 3];
        for (d, n) in &rows {
            for i in 0..3 {
                b[i] -= n[i] * d;
                for j in 0..3 {
                    a[3 * i + j] += n[i] * n[j];
                }
            }
        }
        (0..3).for_each(|i| a[4 * i] += 1e-6);
        if !solve(&mut a, &mut b) {
            return None;
        }
        q += V3(b);
        if V3(b).norm() <= 0.01 * noise {
            break;
        }
    }
    let near = |&(i, j): &(usize, usize)| contact(q, on[i], on[j], h).is_some_and(|c| c.0.abs() <= 10.0 * tol);
    (on.iter().all(|s| s.dist(q) <= tol) && pairs.iter().all(near)).then_some(q)
}

pub fn build(m: &Mesh, region: &[u32], surf: &[Surface], p: &Params) -> (Brep, Vec<u32>, usize) {
    let mut care: Vec<u8> = Vec::new();
    // the last resort are mesh edges, but on a grid those are beside the surfaces
    let most = if m.grid > 0.0 { 2 } else { 3 };
    let mut pinned: HashSet<u32> = HashSet::new();
    // contours that are fitted already, with their freedom and their ends
    let mut done: Vec<Option<(u8, [bool; 2], Vec<Curve>)>> = Vec::new();
    let facets: Vec<[V3; 3]> = if p.loose { (0..m.t.len()).map(|i| m.tri(i)).collect() } else { Vec::new() };
    let tree = Tree::new(&facets);
    let apart = 3.0 * p.tol + 1.5 * m.chord();
    let bulge = 3.0 * p.tol + 1.5 * m.chord() + 0.25 * m.grid;
    loop {
        let mut b = Builder::new(m, region, surf, p);
        b.pinned = pinned.clone();
        let (half, chains) = b.chains();
        care.resize(chains.len(), 0);
        done.resize(chains.len(), None);
        let fresh: Vec<bool> = done
            .par_iter_mut()
            .zip(&chains)
            .zip(&care)
            .map(|((d, ch), &care)| {
                let ends = [ch.seq[0], ch.seq[ch.seq.len() - 1]].map(|v| b.pinned.contains(&v));
                let new = !d.as_ref().is_some_and(|d| d.0 == care && d.1 == ends);
                if new {
                    *d = Some((care, ends, b.curves_of(ch, care)));
                }
                new
            })
            .collect();
        let mut start: HashMap<(u32, u32), (usize, bool)> = HashMap::new();
        let mut parts = Vec::with_capacity(chains.len());
        let mut chain_of = Vec::new();
        for (c, ch) in chains.iter().enumerate() {
            let seq = &ch.seq;
            start.insert((seq[0], seq[1]), (c, true));
            start.insert((seq[seq.len() - 1], seq[seq.len() - 2]), (c, false));
            parts.push(b.edges_of(ch, done[c].as_ref().map_or(Vec::new(), |d| d.2.clone())));
            chain_of.resize(b.out.edges.len(), c);
        }
        b.faces(&half, &start, &parts);
        // a truncated edge runs beside the mesh
        let limit: Vec<f64> = (b.out.edges.iter().zip(&chain_of))
            .map(|(e, &c)| {
                let sine = e.curve.sample(8).into_iter().map(|q| sine(q, &b.on(&chains[c].sig)));
                apart + m.hidden(sine.fold(1.0, f64::min), p.max_angle)
            })
            .collect();
        if !p.loose {
            return (b.out, Vec::new(), 0);
        }
        // contours are only as exact as the surfaces they lie on
        let exact: Vec<f64> = chain_of.iter().map(|&c| b.tol_on(&b.on(&chains[c].sig))).collect();
        let mut again = false;
        // A face without a new contour was checked before: its defects have
        // changed one of its contours, or nothing can be done about them.
        let new: Vec<&Face> =
            b.out.faces.iter().filter(|f| f.loops.iter().flatten().any(|x| fresh[chain_of[x.0]])).collect();
        for e in b.out.crossings(&new, surf) {
            let c = &mut care[chain_of[e]];
            let seq = &chains[chain_of[e]].seq;
            if *c < most {
                *c += 1;
                again = true;
            } else if pinned.insert(seq[0]) | pinned.insert(seq[seq.len() - 1]) {
                again = true;
            } else if *c < 3 && seq.len() <= 8 {
                // Mesh edges do not cross, however little they fit.  A long
                // contour would suffer everywhere from a defect at one end.
                *c = 3;
                again = true;
            }
        }
        // corners of nearly tangential surfaces slide along the contour, which
        // then turns back; they stay where the mesh has them
        let turns: Vec<(usize, [usize; 2])> = new
            .par_iter()
            .filter(|f| surf[f.surface].curved())
            .flat_map_iter(|f| b.out.spikes(f, &surf[f.surface], p.tol))
            .collect();
        if !turns.is_empty() {
            let mesh_vertex: HashMap<usize, u32> = b.vertex_of.iter().map(|(&m, &v)| (v, m)).collect();
            for (v, edges) in turns {
                if mesh_vertex.get(&v).is_some_and(|&v| pinned.insert(v)) {
                    again = true;
                    continue;
                }
                // pinned already, or a corner inside of one contour
                for c in edges.map(|e| chain_of[e]) {
                    if care[c] < most {
                        care[c] += 1;
                        again = true;
                    }
                }
            }
        }
        // contours that leave their surface get less freedom, too
        let stray: HashSet<usize> = new
            .par_iter()
            .filter(|f| surf[f.surface].curved())
            .flat_map_iter(|f| b.out.stray_edges(f, &surf[f.surface], 8.0, &exact))
            .map(|e| chain_of[e])
            .collect();
        for c in stray {
            if care[c] < most {
                care[c] += 1;
                again = true;
            }
        }
        // Contours and corners stay close to the mesh.  Where surfaces meet at a
        // small angle, their intersection may run far away from it.
        let mut far = b.out.apart(&|e| fresh[chain_of[e]], &tree, &limit);
        far.par_extend(new.par_iter().flat_map_iter(|f| b.out.bulging(f, &surf[f.surface], &tree, &limit)));
        far.sort_unstable();
        far.dedup();
        if !far.is_empty() {
            let mesh_vertex: HashMap<usize, u32> = b.vertex_of.iter().map(|(&m, &v)| (v, m)).collect();
            for e in far {
                let c = chain_of[e];
                for v in b.out.edges[e].ends {
                    let off = tree.within(&[b.out.vertices[v]], limit[e])[0] >= limit[e];
                    if off && mesh_vertex.get(&v).is_some_and(|&v| pinned.insert(v)) {
                        again = true;
                    }
                }
                if care[c] < most {
                    care[c] += 1;
                    again = true;
                }
            }
        }
        if !again {
            // Vertices beside the surfaces of all their triangles.  Such a strip
            // no wider than a cell is a corner that the mesh cannot resolve,
            // anything larger is a surface that is missing.
            let off: Vec<bool> = (0..m.v.len())
                .into_par_iter()
                .map(|v| {
                    m.around(v).iter().all(|&j| {
                        let s = &surf[region[j as usize] as usize];
                        s.dist(m.v[v]) > 3.0 * p.tol.max(s.slack)
                    })
                })
                .collect();
            let deep = |v: usize| {
                let near = |r: &u32| surf[region[*r as usize] as usize].dist(m.v[v]) <= m.cell();
                off[v]
                    && (!m.around(v).iter().any(near)
                        || m.around(v).iter().all(|&j| m.t[j as usize].iter().all(|&w| off[w as usize])))
            };
            // facets that the surface of their region leaves: at a vertex, unless
            // that lies on a neighbour, or by a bulge in between
            let b_off = |i: usize| {
                let s = &surf[region[i] as usize];
                let t = m.tri(i);
                let far = |s: &Surface, q: V3| s.dist(q) > 3.0 * p.tol.max(s.slack);
                let lost = |k: usize| {
                    let v = m.t[i][k] as usize;
                    off[v] && m.around(v).iter().any(|&j| m.t[j as usize].iter().any(|&w| deep(w as usize)))
                };
                const IN: [[f64; 3]; 7] = [
                    [0.34, 0.33, 0.33],
                    [0.5, 0.5, 0.0],
                    [0.0, 0.5, 0.5],
                    [0.5, 0.0, 0.5],
                    [0.7, 0.15, 0.15],
                    [0.15, 0.7, 0.15],
                    [0.15, 0.15, 0.7],
                ];
                // facets that cut off an edge are off all surfaces in between
                let whole = t.iter().all(|&q| !far(s, q));
                (0..3).any(lost)
                    || s.curved() && whole && IN.iter().any(|w| s.dist(t[0] * w[0] + t[1] * w[1] + t[2] * w[2]) > bulge)
            };
            let mut out = b.out;
            out.collapse(0.1 * p.tol);
            out.contract(3.0 * p.tol);
            out.drop_slivers(3.0 * p.tol);
            let mut size = vec![0; surf.len()];
            region.iter().for_each(|&r| size[r as usize] += 1);
            // area and vector area of the triangles of each surface
            let mut covered = vec![(0.0, V3([0.0; 3])); surf.len()];
            for (i, &r) in region.iter().enumerate() {
                let c = &mut covered[r as usize];
                *c = (c.0 + m.area[i], c.1 + m.normal[i] * m.area[i]);
            }
            let mut turned = vec![false; surf.len()];
            for f in &out.faces {
                turned[f.surface] |= out.turned(f, covered[f.surface]);
            }
            let mesh_vertex: HashMap<usize, u32> = b.vertex_of.iter().map(|(&m, &v)| (v, m)).collect();
            // contours that no program can make a face of
            let broken = |f: &Face| {
                turned[f.surface] as usize
                    + out.face_crossings(f, &surf[f.surface]).len()
                    + out.spikes(f, &surf[f.surface], p.tol).len()
            };
            let broken = out.faces.par_iter().map(broken).sum();
            let mut bad: Vec<u32> = out
                .faces
                .par_iter()
                .flat_map_iter(|f| {
                    let curved = surf[f.surface].curved();
                    let mut e = out.face_crossings(f, &surf[f.surface]);
                    // small cones and the like are hardly more than a guess
                    let small = surf[f.surface].kind != Freeform && size[f.surface] <= 60;
                    // Where three surfaces meet within a cell, nobody knows
                    // how; the triangles in place of them would be no better.
                    let times = if small { 5.0 } else { 10.0 };
                    // Neither may the contour of a crumb be off as far as this is wide.
                    let round: f64 = f.loops.iter().flatten().map(|x| out.edges[x.0].curve.sample(4)).map(|q| length(&q)).sum();
                    let width = if curved && size[f.surface] <= 60 { 0.5 * covered[f.surface].0 / round.max(1e-300) } else { f64::INFINITY };
                    let beside: Vec<f64> = exact.iter().map(|x| (times * x).max(m.cell()).min(width.max(2.0 * p.tol))).collect();
                    e.extend(out.stray_edges(f, &surf[f.surface], 1.0, &beside));
                    if curved {
                        e.extend(out.touching(f, 0.25 * p.tol, 4.0 * p.tol));
                    }
                    e.extend(out.bulging(f, &surf[f.surface], &tree, &limit));
                    let mut near: HashSet<u32> = HashSet::new();
                    for e in e {
                        // only where the edge is, not along the whole contour
                        let x = &out.edges[e];
                        let at = x.curve.sample(8);
                        let l = at.windows(2).map(|w| (w[1] - w[0]).norm()).fold(2.0 * m.grid, f64::max);
                        let close = |v: u32| m.grid == 0.0 || at.iter().any(|&q| (m.v[v as usize] - q).norm() <= l);
                        near.extend(chains[chain_of[e]].seq.iter().copied().filter(|&v| close(v)));
                    }
                    near.extend(out.spikes(f, &surf[f.surface], p.tol).into_iter().filter_map(|v| mesh_vertex.get(&v.0)));
                    let r = f.surface as u32;
                    near.into_iter().flat_map(move |v| {
                        m.vt[m.vs[v as usize] as usize..m.vs[v as usize + 1] as usize]
                            .iter()
                            .copied()
                            .filter(move |&t| region[t as usize] == r)
                    })
                })
                .collect();
            bad.par_extend(
                (0..m.t.len()).into_par_iter().filter(|&i| turned[region[i] as usize] || b_off(i)).map(|i| i as u32),
            );
            bad.sort_unstable();
            bad.dedup();
            return (out, bad, broken);
        }
    }
}

/// How well the surfaces determine their common point: the sine of the angle
/// between two, and for a corner the largest triple product of the normals.
/// The contour of two surfaces is hidden up to `1 / sin` beside the mesh, and
/// the third one cuts it at an angle again.
fn steepness(q: V3, on: &[&Surface]) -> f64 {
    let n: Vec<V3> = on.iter().map(|s| s.eval(q).1).collect();
    if n.len() < 3 {
        return sine(q, on);
    }
    let mut out: f64 = 0.0;
    for (i, a) in n.iter().enumerate() {
        for (j, b) in n.iter().enumerate().skip(i + 1) {
            n[j + 1..].iter().for_each(|c| out = out.max(a.cross(*b).dot(*c).abs()));
        }
    }
    out
}

/// Sine of the largest angle between surfaces at a point.
fn sine(q: V3, on: &[&Surface]) -> f64 {
    let n: Vec<V3> = on.iter().map(|s| s.eval(q).1).collect();
    n.iter().flat_map(|a| n.iter().map(|b| a.cross(*b).norm())).fold(0.0, f64::max)
}

impl Brep {
    /// Edges that are at least `limit` away from the mesh somewhere.
    fn apart(&self, only: &dyn Fn(usize) -> bool, mesh: &Tree, limit: &[f64]) -> Vec<usize> {
        let ids: Vec<usize> = (0..self.edges.len()).filter(|&e| only(e)).collect();
        self.beyond(&ids, mesh, limit, &|q| q)
    }

    /// Edges with a point that lies, changed by `foot`, at least `limit` away
    /// from the mesh.
    fn beyond(&self, edges: &[usize], mesh: &Tree, limit: &[f64], foot: &dyn Fn(V3) -> V3) -> Vec<usize> {
        let lines: Vec<Vec<V3>> = edges.iter().map(|&e| self.edges[e].curve.sample(16)).collect();
        let pts: Vec<V3> = lines.iter().flatten().map(|&q| foot(q)).collect();
        let d = mesh.within(&pts, edges.iter().map(|&e| limit[e]).fold(0.0, f64::max));
        let mut d = d.into_iter();
        let mut far = |n: usize, e: usize| d.by_ref().take(n).fold(false, |f, d| f | (d >= limit[e]));
        edges.iter().zip(&lines).filter(|x| far(x.1.len(), *x.0)).map(|x| *x.0).collect()
    }

    /// Whether the contour runs the wrong way round and thus encloses the
    /// rest of the surface.  The vector area depends on nothing but the
    /// border, so face and triangles have the same one.  It says something
    /// as long as the patch is not bent back onto itself.
    fn turned(&self, f: &Face, (area, mesh): (f64, V3)) -> bool {
        if mesh.norm() < 0.5 * area {
            return false;
        }
        let Some(o) = f.loops.iter().flatten().next().map(|x| self.edges[x.0].curve.at(0.0)) else { return false };
        let mut sum = V3([0.0; 3]);
        for &(e, fwd) in f.loops.iter().flatten() {
            let q = self.edges[e].curve.sample(16);
            let part = q.windows(2).fold(V3([0.0; 3]), |s, w| s + (w[0] - o).cross(w[1] - o) * 0.5);
            sum = if fwd { sum + part } else { sum - part };
        }
        sum.dot(mesh) < 0.1 * mesh.dot(mesh)
    }

    /// Edges of a small face that come closer than `limit` to another one,
    /// further than `free` away from their common corner.
    fn touching(&self, f: &Face, limit: f64, free: f64) -> Vec<usize> {
        let edges: Vec<usize> = f.loops.iter().flatten().map(|x| x.0).collect();
        if edges.len() > 40 {
            return Vec::new();
        }
        let lines: Vec<Vec<V3>> =
            edges.iter().map(|&e| self.edges[e].curve.sample(24)).collect();
        let mut out = Vec::new();
        for (i, p) in lines.iter().enumerate() {
            for (j, q) in lines.iter().enumerate() {
                if edges[i] == edges[j] {
                    continue;
                }
                let corners = self.edges[edges[j]].ends.map(|v| self.vertices[v]);
                let hit = p.iter().filter(|x| corners.iter().all(|&c| (**x - c).norm() > free)).any(|&x| {
                    q.windows(2).any(|w| {
                        let d = w[1] - w[0];
                        let s = ((x - w[0]).dot(d) / d.norm2().max(1e-300)).clamp(0.0, 1.0);
                        (w[0] + d * s - x).norm() < limit
                    })
                });
                if hit {
                    out.extend([edges[i], edges[j]]);
                }
            }
        }
        out
    }

    /// Edges of a face beside which its surface is at least `limit` away from
    /// the mesh.
    fn bulging(&self, f: &Face, s: &Surface, mesh: &Tree, limit: &[f64]) -> Vec<usize> {
        let edges: Vec<usize> = f.loops.iter().flatten().map(|x| x.0).collect();
        let foot = |q: V3| {
            let (d, n) = s.eval(q);
            q - n * d
        };
        self.beyond(&edges, mesh, limit, &foot)
    }

    /// Edges of a face that leave its surface by more than `times` their
    /// precision.
    fn stray_edges(&self, f: &Face, s: &Surface, times: f64, exact: &[f64]) -> Vec<usize> {
        let far = |e: usize| {
            // the ends are corners, those are checked elsewhere
            let q = self.edges[e].curve.sample(8);
            q[1..q.len() - 1].iter().any(|&q| s.dist(q) > times * exact[e])
        };
        f.loops.iter().flatten().map(|x| x.0).filter(|&e| far(e)).collect()
    }

    /// Joins corners in the same place.  Edges and faces in between have no
    /// extent at all and disappear.
    fn collapse(&mut self, tiny: f64) {
        let mut to: Vec<usize> = (0..self.vertices.len()).collect();
        let root = |to: &[usize], mut v: usize| {
            while to[v] != v {
                v = to[v];
            }
            v
        };
        let null = |c: &Curve| c.sample(8).iter().all(|&q| (q - c.at(0.0)).norm() <= tiny);
        let gone: Vec<bool> = self.edges.iter().map(|e| null(&e.curve)).collect();
        for (e, _) in self.edges.iter().zip(&gone).filter(|x| *x.1) {
            let [a, b] = e.ends.map(|v| root(&to, v));
            to[a.max(b)] = a.min(b);
        }
        self.edges.iter_mut().for_each(|e| e.ends = e.ends.map(|v| root(&to, v)));
        self.faces.retain_mut(|f| {
            // a closed surface has no contour to begin with
            let whole = f.loops.is_empty();
            f.loops.iter_mut().for_each(|l| l.retain(|x| !gone[x.0]));
            f.loops.retain(|l| !l.is_empty());
            whole || !f.loops.is_empty()
        });
    }

    /// Removes edges shorter than `limit` by joining their ends.  Next to a
    /// sharp corner they let the neighbouring edges cross within the tolerance.
    fn contract(&mut self, limit: f64) {
        let mut at: Vec<Vec<usize>> = vec![Vec::new(); self.vertices.len()];
        for (i, e) in self.edges.iter().enumerate() {
            e.ends.iter().for_each(|&v| at[v].push(i));
        }
        let mut of: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.edges.len()];
        for (f, face) in self.faces.iter().enumerate() {
            for (l, lp) in face.loops.iter().enumerate() {
                lp.iter().for_each(|x| of[x.0].push((f, l)));
            }
        }
        for k in 0..self.edges.len() {
            let [a, b] = self.edges[k].ends;
            if a == b || of[k].is_empty() {
                continue;
            }
            let c = &self.edges[k].curve;
            let long: f64 = c.sample(8).windows(2).map(|w| (w[1] - w[0]).norm()).sum();
            // blunt tip of a needle: the neighbours run off in the same direction,
            // or one of them turns back along the short edge
            let tip = |&(f, l): &(usize, usize)| {
                let lp = &self.faces[f].loops[l];
                let n = lp.len();
                let Some(i) = lp.iter().position(|x| x.0 == k).filter(|_| n > 3) else { return false };
                let ((e, x), (g, y)) = (lp[(i + n - 1) % n], lp[(i + 1) % n]);
                let mut along = (c.at(1.0) - c.at(0.0)).unit();
                if !lp[i].1 {
                    along = -along;
                }
                let away = |e: usize, start: bool| {
                    let c = &self.edges[e].curve;
                    if start { (c.at(0.25) - c.at(0.0)).unit() } else { (c.at(0.75) - c.at(1.0)).unit() }
                };
                let (p, q) = (away(e, !x), away(g, y));
                p.dot(q).max(p.dot(along)).max(-q.dot(along)) > 0.7
            };
            if long > limit && (long > 2.0 * limit || !of[k].iter().any(tip)) {
                continue;
            }
            // arcs cannot follow a moved end
            let free = |v: usize| at[v].iter().all(|&e| e == k || !matches!(self.edges[e].curve, Curve::Conic { .. }));
            let (gone, keep) = match (free(a), free(b)) {
                (true, true) if at[a].len() > at[b].len() => (b, a),
                (true, _) => (a, b),
                (_, true) => (b, a),
                _ => continue,
            };
            let other = |e: usize, v: usize| self.edges[e].ends[usize::from(self.edges[e].ends[0] == v)];
            let double = at[gone].iter().any(|&e| e != k && (other(e, gone) == keep || other(e, gone) == gone));
            // a triangle becomes a sliver, which is dropped afterwards
            let small = of[k].iter().any(|&(f, l)| self.faces[f].loops[l].len() + self.faces[f].loops.len() < 4);
            // no other face may touch itself then
            let touch = at[gone].iter().filter(|&&e| e != k).flat_map(|&e| &of[e]).any(|x| {
                !of[k].contains(x) && at[keep].iter().any(|&e| of[e].contains(x))
            });
            let move_by = self.vertices[keep] - self.vertices[gone];
            let short = at[gone].iter().any(|&e| {
                e != k && (self.edges[e].curve.at(1.0) - self.edges[e].curve.at(0.0)).norm() < 1.5 * move_by.norm()
            });
            if double || small || short || touch {
                continue;
            }
            for e in std::mem::take(&mut at[gone]) {
                if e == k {
                    continue;
                }
                let edge = &mut self.edges[e];
                let first = edge.ends[0] == gone;
                edge.ends[usize::from(!first)] = keep;
                match &mut edge.curve {
                    Curve::Line { a, b } => *(if first { a } else { b }) = self.vertices[keep],
                    Curve::Spline(s) => {
                        let n = s.nodes.len() - 1;
                        s.nodes[if first { 0 } else { n }].p = self.vertices[keep].0;
                    }
                    // an arc only stays one if it still meets the corner
                    c @ Curve::Conic { .. } => {
                        let end = if first { 0.0 } else { 1.0 };
                        if (c.at(end) - self.vertices[keep]).norm() > limit {
                            let mut q: Vec<[f64; 3]> = (0..=12).map(|i| c.at(i as f64 / 12.0).0).collect();
                            q[if first { 0 } else { 12 }] = self.vertices[keep].0;
                            *c = Curve::Spline(Spline::interpolate(&q, false));
                        }
                    }
                }
                at[keep].push(e);
            }
            at[keep].retain(|&e| e != k);
            for (f, l) in std::mem::take(&mut of[k]) {
                self.faces[f].loops[l].retain(|x| x.0 != k);
            }
        }
    }

    /// Vertices where the contour turns back onto itself.  Kernels reject such
    /// needles, because the tolerance zones of both edges overlap.
    fn spikes(&self, f: &Face, s: &Surface, tol: f64) -> Vec<(usize, [usize; 2])> {
        let mut out = Vec::new();
        for lp in f.loops.iter().filter(|l| l.len() > 1) {
            for i in 0..lp.len() {
                let ((e, a), (g, b)) = (lp[i], lp[(i + 1) % lp.len()]);
                // both seen from their common vertex
                let line = |e: usize, start: bool| -> Vec<V3> {
                    let at = |i: usize| i as f64 / 16.0;
                    (0..=16).map(|i| self.edges[e].curve.at(if start { at(i) } else { 1.0 - at(i) })).collect()
                };
                let (p, q) = (line(e, !a), line(g, b));
                let zone = s.max_dist(&p) + s.max_dist(&q);
                let long = |p: &[V3]| p.windows(2).map(|w| (w[1] - w[0]).norm()).sum::<f64>();
                let (p, q) = if long(&p) < long(&q) { (p, q) } else { (q, p) };
                let limit = zone.max(1.5 * tol).min(0.15 * long(&p));
                let near = |x: V3| {
                    q.windows(2).any(|w| {
                        let d = w[1] - w[0];
                        let s = ((x - w[0]).dot(d) / d.norm2().max(1e-300)).clamp(0.0, 1.0);
                        (w[0] + d * s - x).norm() <= limit
                    })
                };
                if e != g && p.iter().all(|&x| near(x)) {
                    out.push((self.edges[e].ends[usize::from(a)], [e, g]));
                }
            }
        }
        out
    }

    /// Joins edges between which a face is thinner than `tol`: the contour runs
    /// to a point and straight back.  Faces that consist of nothing else vanish.
    fn drop_slivers(&mut self, tol: f64) {
        while let Some((f, l, i)) = self.sliver(tol) {
            let lp = &mut self.faces[f].loops[l];
            let j = (i + 1) % lp.len();
            let ((keep, a), (gone, b)) = (lp[i], lp[j]);
            if keep == gone && lp.len() > 2 {
                // there and back along the same edge
                lp.remove(i.max(j));
                lp.remove(i.min(j));
                continue;
            }
            lp.remove(i.max(j));
            lp.remove(i.min(j));
            if lp.is_empty() {
                self.faces[f].loops.remove(l);
                if self.faces[f].loops.is_empty() {
                    self.faces.remove(f);
                }
            }
            // seen from the sliver one runs to the point, the other one back
            let same = a != b;
            for x in self.faces.iter_mut().flat_map(|f| &mut f.loops).flatten().filter(|x| x.0 == gone) {
                *x = (keep, x.1 == same);
            }
        }
    }

    /// Face, loop and position of two such successive edges.
    fn sliver(&self, tol: f64) -> Option<(usize, usize, usize)> {
        for (f, face) in self.faces.iter().enumerate() {
            for (l, lp) in face.loops.iter().enumerate() {
                if lp.len() < 2 {
                    continue;
                }
                for i in 0..lp.len() {
                    let ((e, a), (g, b)) = (lp[i], lp[(i + 1) % lp.len()]);
                    let from = self.edges[e].ends[usize::from(!a)];
                    let to = self.edges[g].ends[usize::from(b)];
                    if e == g && a != b {
                        return Some((f, l, i));
                    }
                    if e != g && from == to && self.edges[e].ends[0] != self.edges[e].ends[1] && self.alike(e, g, tol) {
                        return Some((f, l, i));
                    }
                }
            }
        }
        None
    }

    /// Do two edges stay within `tol` of each other?
    fn alike(&self, a: usize, b: usize, tol: f64) -> bool {
        const N: usize = 16;
        let line = |e: usize| -> Vec<V3> { (0..=N).map(|i| self.edges[e].curve.at(i as f64 / N as f64)).collect() };
        let (p, q) = (line(a), line(b));
        let near = |p: &[V3], q: &[V3]| {
            p.iter().all(|&x| {
                q.windows(2).any(|w| {
                    let d = w[1] - w[0];
                    let s = ((x - w[0]).dot(d) / d.norm2().max(1e-300)).clamp(0.0, 1.0);
                    (w[0] + d * s - x).norm() <= tol
                })
            })
        };
        near(&p, &q) && near(&q, &p)
    }

    /// Edges that intersect another edge of the same face or themselves.
    pub fn crossings(&self, faces: &[&Face], surf: &[Surface]) -> Vec<usize> {
        let mut bad: Vec<usize> = faces.par_iter().flat_map_iter(|f| self.face_crossings(f, &surf[f.surface])).collect();
        bad.sort_unstable();
        bad.dedup();
        bad
    }

    fn face_crossings(&self, f: &Face, s: &Surface) -> Vec<usize> {
        // sampled contour: (edge, start, end, distance of the start to the surface)
        let mut seg: Vec<(usize, V3, V3, f64)> = Vec::new();
        // Neighbouring curves are fitted independently.  At an acute corner
        // they may cross once more right beside it.
        let ends = |&(e, fwd): &(usize, bool)| {
            let c = &self.edges[e].curve;
            let (a, b) = ((c.at(0.1) - c.at(0.0)).unit(), (c.at(0.9) - c.at(1.0)).unit());
            if fwd { [a, b] } else { [b, a] }
        };
        let acute = |l: &[(usize, bool)], i: usize| {
            let [start, end] = ends(&l[i]);
            l.len() > 1
                && (start.dot(ends(&l[(i + l.len() - 1) % l.len()])[1]) > 0.5 || end.dot(ends(&l[(i + 1) % l.len()])[0]) > 0.5)
        };
        for (e, fwd, wedge) in f.loops.iter().flat_map(|l| (0..l.len()).map(move |i| (l, i))).map(|(l, i)| (l[i].0, l[i].1, acute(l, i))) {
            let c = &self.edges[e].curve;
            let n = match c {
                Curve::Line { .. } => 1,
                Curve::Conic { u0, u1, .. } => ((u1 - u0) / 0.15).ceil() as usize,
                Curve::Spline(q) if q.nodes.len() == 2 => 3,
                Curve::Spline(q) => 6 * q.nodes.len(),
            };
            // the first and the last step are divided further towards a corner
            let mut at: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
            if (wedge || n > 3) && !matches!(c, Curve::Line { .. }) {
                for k in 1..=6 {
                    let x = 0.5f64.powi(k) / n as f64;
                    at.extend([x, 1.0 - x]);
                }
                at.sort_unstable_by(f64::total_cmp);
                at.dedup();
            }
            let pts: Vec<V3> = at.iter().map(|&x| c.at(if fwd { x } else { 1.0 - x })).collect();
            seg.extend(pts.windows(2).map(|w| (e, w[0], w[1], s.dist(w[0]).abs())));
        }
        if seg.len() < 3 {
            return Vec::new();
        }
        let cell = 1.5 * seg.iter().map(|s| (s.2 - s.1).norm()).sum::<f64>() / seg.len() as f64 + 1e-12;
        let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        let mut out = Vec::new();
        for (i, &(e, a, b, off)) in seg.iter().enumerate() {
            let n = ((b - a).norm() / cell).ceil().max(1.0) as usize;
            let mut keys: Vec<[i64; 3]> = Vec::new();
            for k in 0..=n {
                let q = a + (b - a) * (k as f64 / n as f64);
                let c = q.0.map(|x| (x / cell).floor() as i64);
                for d in 0..27 {
                    keys.push([c[0] + d % 3 - 1, c[1] + d / 3 % 3 - 1, c[2] + d / 9 - 1]);
                }
            }
            keys.sort_unstable();
            keys.dedup();
            let mut near: Vec<usize> = keys.iter().filter_map(|k| grid.get(k)).flatten().copied().collect();
            near.sort_unstable();
            near.dedup();
            for j in near {
                let (g, c, d, off2) = seg[j];
                let tiny = 1e-6 * cell;
                let joined = [a, b].iter().any(|&p| [c, d].iter().any(|&q| (p - q).norm() < tiny));
                if joined {
                    continue;
                }
                // compare in the tangent plane
                let mid = (a + b) * 0.5;
                let nrm = s.eval(mid).1;
                let reach = (b - a).norm() + (d - c).norm();
                if ((c + d) * 0.5 - mid).norm() > reach || (c - a).dot(nrm).abs() > 0.5 * reach + off + off2 {
                    continue;
                }
                let side = |p: V3, q: V3, r: V3| (q - p).cross(r - p).dot(nrm);
                if side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0 {
                    out.extend([e, g]);
                }
            }
            let n = ((b - a).norm() / cell).ceil().max(1.0) as usize;
            for k in 0..=n {
                let q = a + (b - a) * (k as f64 / n as f64);
                grid.entry(q.0.map(|x| (x / cell).floor() as i64)).or_default().push(i);
            }
        }
        out
    }
}

impl<'a> Builder<'a> {
    fn new(m: &'a Mesh, region: &'a [u32], surf: &'a [Surface], p: &'a Params) -> Self {
        Builder {
            m,
            region,
            surf,
            p,
            edge_tol: (2.0 * p.tol).max(4.0 * p.noise),
            around: HashMap::new(),
            vertex_of: HashMap::new(),
            pinned: HashSet::new(),
            out: Brep::default(),
        }
    }

    /// Region border half edges and maximal vertex sequences between the same
    /// set of regions.
    fn chains(&mut self) -> (Vec<(u32, u8)>, Vec<Chain>) {
        let mut half = Vec::new();
        let mut sig: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
        for i in 0..self.m.t.len() {
            for k in 0..3 {
                let j = self.m.adj[i][k];
                if j == NONE || self.region[j as usize] != self.region[i] {
                    let (a, b) = (self.m.t[i][k], self.m.t[i][(k + 1) % 3]);
                    half.push((i as u32, k as u8));
                    sig.entry((a.min(b), a.max(b))).or_default().push(self.region[i]);
                }
            }
        }
        let mut at: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        for (e, s) in sig.iter_mut() {
            s.sort_unstable();
            at.entry(e.0).or_default().push(*e);
            at.entry(e.1).or_default().push(*e);
        }
        for (v, es) in &at {
            let mut r: Vec<u32> = es.iter().flat_map(|e| sig[e].iter().copied()).collect();
            r.sort_unstable();
            r.dedup();
            self.around.insert(*v, r);
        }
        let node: HashSet<u32> =
            at.iter().filter(|(_, e)| e.len() != 2 || sig[&e[0]] != sig[&e[1]]).map(|(v, _)| *v).collect();
        let mut used = HashSet::new();
        let mut chains = Vec::new();
        let mut walk = |from: u32, first: (u32, u32), used: &mut HashSet<(u32, u32)>, ring: bool| {
            let mut seq = vec![from];
            let (mut p, mut e) = (from, first);
            loop {
                used.insert(e);
                p = if e.1 == p { e.0 } else { e.1 };
                seq.push(p);
                if node.contains(&p) || p == from {
                    break;
                }
                e = if at[&p][1] == e { at[&p][0] } else { at[&p][1] };
            }
            chains.push(Chain { seq, sig: sig[&first].clone(), ring });
        };
        for (v, es) in at.iter().filter(|(v, _)| node.contains(v)) {
            for e in es {
                if !used.contains(e) {
                    walk(*v, *e, &mut used, false);
                }
            }
        }
        for e in sig.keys() {
            if !used.contains(e) {
                walk(e.0, *e, &mut used, true);
            }
        }
        (half, chains)
    }

    fn on(&self, sig: &[u32]) -> Vec<&'a Surface> {
        sig.iter().filter(|&&r| r != NONE).map(|&r| &self.surf[r as usize]).collect()
    }

    /// How far a contour point may move: the mesh of a sharp edge is
    /// truncated by up to one triangle.
    fn reach(&self, i: u32) -> f64 {
        if !self.p.loose {
            return 5.0 * self.p.tol;
        }
        let (a, b) = (self.m.vs[i as usize] as usize, self.m.vs[i as usize + 1] as usize);
        let mut l: f64 = 0.0;
        let mut n = 0.0;
        for &t in &self.m.vt[a..b] {
            let q = self.m.tri(t as usize);
            l += (q[1] - q[0]).norm() + (q[2] - q[1]).norm() + (q[0] - q[2]).norm();
            n += 3.0;
        }
        (l / n).max(5.0 * self.p.tol).max(self.m.hidden(1.0, self.p.max_angle))
    }

    fn moved(&self, i: u32, on: &[u32]) -> V3 {
        let p = self.m.v[i as usize];
        let s: Vec<&Surface> = on.iter().map(|&r| &self.surf[r as usize]).collect();
        if !self.p.loose && s.iter().all(|s| !s.curved()) {
            return p;
        }
        let q = self.touched(p, &s).unwrap_or_else(|| self.placed(p, &s));
        // A contour may cross the third surface of a corner at a small angle
        // although all three meet sharply.  Such a corner may be far, but only
        // if it exists: surfaces that are approximations just miss each other.
        let met = s.iter().all(|s| s.kind != Freeform && s.dist(q) <= self.tol_on(&[s]));
        let flat = if s.len() > 2 && met { 0.05 } else { self.p.max_angle };
        let angle = if met { steepness(p, &s) } else { sine(p, &s) };
        let hidden = self.m.hidden(angle, flat);
        if (q - p).norm() <= self.reach(i).max(hidden) {
            q
        } else {
            p
        }
    }

    /// Nearest common point of the surfaces, as far as they determine it.
    fn placed(&self, p: V3, on: &[&Surface]) -> V3 {
        if self.m.grid > 0.0 && self.p.loose && on.len() > 1 && steepness(p, on) < 0.2 {
            let q = glance(p, on);
            if on.iter().all(|s| s.dist(q) <= 3.0 * self.tol_on(on)) {
                return q;
            }
        }
        project(p, on, self.p.noise).0
    }

    /// Point on the line of contact of surfaces that are known exactly.
    fn touched(&self, p: V3, on: &[&Surface]) -> Option<V3> {
        if let Some((q, _)) = self.border(p, on) {
            return Some(q);
        }
        // normals of fitted fields are not exact enough to compare
        if self.m.grid == 0.0 || on.iter().any(|s| matches!(s.kind, Blend | Freeform)) {
            return None;
        }
        let q = touch(p, on, self.p.noise, self.tol_on(on), 0.02 * self.m.grid)?;
        ((q - p).norm() <= 2.0 * self.m.grid).then_some(q)
    }

    /// Point on the border between a rounding and the surface it leads to, in a
    /// corner also on the third one; with the direction of the border.
    fn border(&self, p: V3, on: &[&Surface]) -> Option<(V3, V3)> {
        if self.m.grid == 0.0 || !(2..=3).contains(&on.len()) {
            return None;
        }
        let tol = 4.0 * self.tol_on(on);
        let mut best: Option<(V3, V3)> = None;
        for (i, s) in on.iter().enumerate() {
            let Some(pair) = &s.pair else { continue };
            for (j, next) in on.iter().enumerate().filter(|x| x.0 != i) {
                let Some((mut q, mut t)) = pair.border(s, p, next, tol) else { continue };
                if let Some(third) = (0..on.len()).find(|k| *k != i && *k != j).map(|k| on[k]) {
                    // along the border to the third surface
                    for _ in 0..12 {
                        let (d, n) = third.eval(q);
                        let slope = n.dot(t);
                        if d.abs() <= 0.1 * tol || slope.abs() < 0.05 {
                            break;
                        }
                        let step = (-d / slope).clamp(-self.m.grid, self.m.grid);
                        let Some(next) = pair.border(s, q + t * step, next, tol) else { break };
                        (q, t) = next;
                    }
                    if third.dist(q) > tol {
                        continue;
                    }
                }
                let far = (q - p).norm();
                if far <= 2.0 * self.m.grid && best.as_ref().is_none_or(|b| far < (b.0 - p).norm()) {
                    best = Some((q, t));
                }
            }
        }
        best
    }

    /// Direction of the contour at a point on it.
    fn along(&self, p: V3, a: &Surface, b: &Surface) -> Option<V3> {
        let n = a.eval(p).1;
        let t = n.cross(b.eval(p).1);
        if t.norm() >= 0.2 {
            return Some(t.unit());
        }
        if let Some((_, t)) = self.border(p, &[a, b]) {
            return Some(t);
        }
        self.touched(p, &[a, b]).filter(|q| (*q - p).norm() <= 10.0 * self.tol_on(&[a, b]))?;
        contact(p, a, b, 0.02 * self.m.grid).map(|c| n.cross(c.1).unit())
    }

    fn place(&self, i: u32) -> V3 {
        if self.pinned.contains(&i) {
            self.m.v[i as usize]
        } else {
            self.moved(i, &self.around[&i])
        }
    }

    fn vertex(&mut self, i: u32) -> usize {
        if let Some(&v) = self.vertex_of.get(&i) {
            return v;
        }
        self.out.vertices.push(self.place(i));
        self.vertex_of.insert(i, self.out.vertices.len() - 1);
        self.out.vertices.len() - 1
    }

    /// Does the curve stay on its surfaces between the mesh vertices?
    /// Precision of a contour on the given surfaces.
    fn tol_on(&self, on: &[&Surface]) -> f64 {
        on.iter().map(|s| s.slack).fold(self.p.tol, f64::max)
    }

    fn edge_on(&self, on: &[&Surface]) -> f64 {
        self.edge_tol.max(2.0 * self.tol_on(on))
    }

    fn lies_on(&self, c: &Curve, on: &[&Surface], n: usize) -> bool {
        let is_line = matches!(c, Curve::Line { .. });
        let edge = self.edge_on(on);
        let on: Vec<_> = on.iter().filter(|s| s.curved() || !is_line || self.p.loose).collect();
        let k = (2 * n + 1).min(33);
        (0..k).all(|i| {
            let p = c.at((i as f64 + 0.5) / k as f64);
            on.iter().all(|s| s.dist(p) <= edge)
        })
    }

    /// Circles implied by the axes of the surfaces.
    fn rotational(&self, pts: &[V3], on: &[&Surface], f: Fit, closed: bool) -> Option<Curve> {
        let mut axes = Vec::new();
        for s in on {
            match s.kind {
                Cylinder | Cone | Torus | Revolution => axes.push((s.c, s.z)),
                Sphere => axes.extend(on.iter().filter(|o| matches!(o.kind, Plane | Cylinder)).map(|o| (s.c, o.z))),
                _ => {}
            }
            if s.kind == Torus {
                let q = pts.iter().fold(V3::ZERO, |a, &b| a + b) / pts.len() as f64 - s.c;
                let q = q - s.z * q.dot(s.z);
                if q.norm() > 0.2 * s.s[0] {
                    let q = q.unit();
                    axes.push((s.c + q * s.s[0], q.cross(s.z)));
                }
            }
        }
        axes.into_iter()
            .filter_map(|(c, z)| curve::circle_about(c, z, pts, f, closed))
            .find(|c| self.lies_on(c, on, pts.len()))
    }

    /// Extra points on the intersection between the mesh vertices.  Where the
    /// surfaces do not meet exactly the best compromise is taken.
    fn refined(&self, pts: &[V3], on: &[&Surface], parts: usize) -> Option<Vec<V3>> {
        let mut out = Vec::with_capacity(4 * pts.len());
        for w in pts.windows(2) {
            out.push(w[0]);
            let l = (w[1] - w[0]).norm();
            for k in 1..parts {
                let a = w[0] + (w[1] - w[0]) * (k as f64 / parts as f64);
                let q = self.placed(a, on);
                let rest = on.iter().map(|s| s.dist(q)).fold(0.0, f64::max);
                if rest <= self.tol_on(on) && (q - a).norm() <= 0.4 * l {
                    out.push(q);
                } else if !self.p.loose {
                    return None;
                } else if (q - a).norm() <= 0.7 * l && rest < on.iter().map(|s| s.dist(a)).fold(0.0, f64::max) {
                    out.push(q);
                }
            }
        }
        out.push(pts[pts.len() - 1]);
        // drop crowded points, they spoil the parametrisation
        let big = out.windows(2).map(|w| (w[1] - w[0]).norm()).fold(0.0, f64::max);
        let last = out.pop()?;
        let mut keep: Vec<V3> = vec![out[0]];
        for q in out.into_iter().skip(1) {
            if (q - keep[keep.len() - 1]).norm() > 0.02 * big {
                keep.push(q);
            }
        }
        if keep.len() > 1 && (last - keep[keep.len() - 1]).norm() <= 0.02 * big {
            keep.pop();
        }
        keep.push(last);
        Some(keep)
    }

    /// Relaxes a jagged contour between tangential surfaces: every point moves
    /// towards the middle of its neighbours but stays on both surfaces.
    fn relaxed(&self, pts: &[V3], on: &[&Surface], closed: bool, reach: f64) -> Vec<V3> {
        let n = pts.len();
        let m = n - 1;
        let mut q = pts.to_vec();
        for _ in 0..30 {
            let old = q.clone();
            for i in if closed { 0..m } else { 1..m } {
                let (a, b) = (old[if i == 0 { m - 1 } else { i - 1 }], old[i + 1]);
                let t = old[i] * 0.4 + (a + b) * 0.3;
                let t = self.placed(t, on);
                let rest = on.iter().map(|s| s.dist(t)).fold(0.0, f64::max);
                if rest <= if self.m.grid > 0.0 { 3.0 } else { 1.0 } * self.tol_on(on) && (t - pts[i]).norm() <= reach {
                    q[i] = t;
                }
            }
            if closed {
                q[m] = q[0];
            }
        }
        q
    }

    /// Removes back steps of a jagged contour; the end points stay.  The
    /// direction is taken over `span` points to either side.
    fn straightened(&self, pts: &[V3], closed: bool, span: isize) -> Vec<V3> {
        let n = pts.len();
        let mean = pts.windows(2).map(|w| (w[1] - w[0]).norm()).sum::<f64>() / (n - 1) as f64;
        let m = n - 1;
        let at = |i: isize| {
            if closed {
                pts[i.rem_euclid(m as isize) as usize]
            } else {
                pts[i.clamp(0, m as isize) as usize]
            }
        };
        let mut out = vec![pts[0]];
        for i in 1..m {
            let t = (at(i as isize + span) - at(i as isize - span)).unit();
            if (pts[i] - out[out.len() - 1]).dot(t) > 0.3 * mean {
                out.push(pts[i]);
            }
        }
        let last = pts[m];
        while out.len() > 1 && (last - out[out.len() - 1]).norm() < 0.3 * mean {
            out.pop();
        }
        out.push(last);
        out
    }

    /// Points in their order along the intersection of two surfaces.
    ///
    /// The last vertices before an edge form a jagged line, so their projections
    /// may step back.  The direction of the intersection is that of the cross
    /// product of both normals, with the same sign everywhere.
    fn advancing(&self, pts: &[V3], on: &[&Surface]) -> Option<Vec<V3>> {
        let [a, b] = on else { return None };
        let mut along: Vec<V3> = pts.iter().map(|&p| self.along(p, a, b)).collect::<Option<_>>()?;
        // a line of contact has no sign of its own
        let touch: Vec<bool> = pts.iter().map(|&p| a.eval(p).1.cross(b.eval(p).1).norm() < 0.2).collect();
        for i in 1..along.len() {
            if (touch[i] || touch[i - 1]) && along[i].dot(along[i - 1]) < 0.0 {
                along[i] = -along[i];
            }
        }
        let total: f64 = pts.windows(2).zip(&along).map(|(w, t)| (w[1] - w[0]).dot(*t)).sum();
        let step = 0.15 * self.m.grid;
        let go = |i: usize, j: usize| (pts[j] - pts[i]).dot(along[i]) * total.signum();
        let last = pts.len() - 1;
        let mut keep = vec![0];
        for i in 1..last {
            if go(keep[keep.len() - 1], i) > step {
                keep.push(i);
            }
        }
        while keep.len() > 1 && go(keep[keep.len() - 1], last) <= step {
            keep.pop();
        }
        keep.push(last);
        // Points may be left out where the contour runs back and forth, but
        // the rest must not have a gap: there the direction was misjudged.
        let wide = pts.windows(2).map(|w| (w[1] - w[0]).norm()).fold(2.0 * self.m.grid, f64::max);
        let near = |w: &[usize]| (pts[w[1]] - pts[w[0]]).norm() <= 1.5 * wide;
        keep.windows(2).all(near).then(|| keep.iter().map(|&i| pts[i]).collect())
    }

    /// One cubic from point to point, with the exact direction of the
    /// intersection.  A defect at one place does not spread along the contour.
    fn stepwise(&self, pts: &[V3], on: &[&Surface], closed: bool, reach: f64) -> Option<Vec<Curve>> {
        if on.len() != 2 {
            return None;
        }
        let exact = self.advancing(pts, on).and_then(|q| {
            let along = q.iter().map(|&p| self.along(p, on[0], on[1])).collect::<Option<Vec<V3>>>()?;
            Some((q, along))
        });
        let (q, along) = match exact {
            Some(e) => e,
            None if pts.len() < 3 => return None,
            None => {
                // Hardly any angle between the surfaces: the points themselves
                // give the direction, on the common tangent plane.
                let q = self.refined(&self.straightened(&self.relaxed(pts, on, closed, 1.7 * reach), closed, 2), on, 2)?;
                let n = q.len();
                let step = |i: usize| q[i + 1] - q[i];
                let along = (0..n)
                    .map(|i| {
                        let (a, b) = match i {
                            0 if closed => (step(n - 2), step(0)),
                            0 => (step(0), step(0)),
                            i if i + 1 == n && closed => (step(n - 2), step(0)),
                            i if i + 1 == n => (step(n - 2), step(n - 2)),
                            _ => (step(i - 1), step(i)),
                        };
                        let (la, lb) = (a.norm().max(1e-300), b.norm().max(1e-300));
                        // direction of the parabola through three points
                        let t = a * (lb / la) + b * (la / lb);
                        let k = on[0].eval(q[i]).1;
                        (t - k * t.dot(k)).unit()
                    })
                    .collect();
                (q, along)
            }
        };
        let piece = |i: usize| {
            let (a, b) = (q[i], q[i + 1]);
            let u = (b - a).norm();
            let t = |k: usize| if along[k].dot(b - a) < 0.0 { -along[k] } else { along[k] };
            let (s, e) = (t(i), t(i + 1));
            // a bend as narrow as the grid turns by a radian from point to point
            if s.dot(b - a) < 0.2 * u || e.dot(b - a) < 0.2 * u {
                return Curve::Line { a, b };
            }
            let nodes = vec![Node { p: a.0, t: s.0, u: 0.0 }, Node { p: b.0, t: e.0, u }];
            Curve::Spline(Spline { nodes, closed: false })
        };
        Some((0..q.len() - 1).filter(|&i| q[i] != q[i + 1]).map(piece).collect())
    }

    /// Curves of one contour, the most special description first.
    fn fit(&self, pts: &[V3], on: &[&Surface], closed: bool, reach: f64, smooth: bool) -> Vec<Curve> {
        let n = pts.len();
        let step = 1.6 * self.p.max_angle;
        let edge = self.edge_on(on);
        let tight = Fit { tol: edge, back: 0.0, step };
        let curved = on.iter().any(|s| s.curved());
        // where the surfaces touch tangentially the contour may move sideways
        let sorted = if self.p.loose && self.m.grid > 0.0 && n > 2 { self.advancing(pts, on) } else { None };
        let glancing = on.len() == 2
            && sorted.is_none()
            && smooth
            && self.p.loose
            && pts.iter().filter(|&&p| on[0].eval(p).1.dot(on[1].eval(p).1).abs() > 0.97).count() * 2 > n;
        let mut fits = vec![tight];
        if glancing {
            fits.push(Fit { tol: reach, back: reach, step });
        }
        let calm: Vec<V3>;
        let pts = if glancing && n > 2 {
            calm = self.relaxed(pts, on, closed, 1.7 * reach);
            &calm[..]
        } else {
            pts
        };
        let rough: Vec<V3>;
        let pts = if self.p.loose && (n > 4 || self.m.grid > 0.0 && n > 2) {
            rough = sorted.unwrap_or_else(|| self.straightened(pts, closed, 4));
            &rough[..]
        } else {
            pts
        };
        // sideways freedom must not tear the contour off its corners
        let joined = |c: &Curve| {
            closed || (c.at(0.0) - pts[0]).norm().max((c.at(1.0) - pts[pts.len() - 1]).norm()) <= edge
        };
        for &f in &fits {
            if !closed {
                if let Some(c) = curve::line(pts, f).filter(|c| joined(c) && self.lies_on(c, on, n)) {
                    return vec![c];
                }
            }
            if curved {
                if let Some(c) = self.rotational(pts, on, f, closed).filter(joined) {
                    return vec![c];
                }
            }
        }
        if !curved {
            return curve::compose(pts, closed, Fit { step: 1.1 * self.p.max_angle, ..tight }, self.p.max_angle);
        }
        if glancing {
            // smooth sideways as far as both surfaces allow it
            let f = fits[1];
            for (c, need) in [(curve::circle(pts, f, closed), 5), (curve::ellipse(pts, f, closed), 9)] {
                if let Some(c) = c.filter(|c| n >= need && joined(c) && self.lies_on(c, on, n)) {
                    return vec![c];
                }
            }
            let mut t = reach;
            while t > self.tol_on(on) && pts.len() > 3 {
                let c = curve::spline(pts, closed, t);
                if self.lies_on(&c, on, n) && follows(&c, pts, reach) {
                    return vec![c];
                }
                t *= 0.6;
            }
        }
        let fine = self.refined(pts, on, 4);
        for ell in [false, true] {
            for q in [Some(pts), fine.as_deref()].into_iter().flatten() {
                let c = match (ell, q.len()) {
                    (false, 4..) => curve::circle(q, tight, closed),
                    (true, 6..) => curve::ellipse(q, tight, closed),
                    _ => None,
                };
                if let Some(c) = c.filter(|c| self.lies_on(c, on, n)) {
                    return vec![c];
                }
            }
        }
        match fine {
            Some(q) => self.split(&q, closed),
            None => curve::compose(pts, closed, Fit { step: 1.1 * self.p.max_angle, ..tight }, self.p.max_angle),
        }
    }

    /// One spline, or several if the intersection curve has corners.
    fn split(&self, p: &[V3], closed: bool) -> Vec<Curve> {
        let lim = (1.3 * self.p.max_angle).cos();
        let mut cuts = vec![0];
        for i in 1..p.len() - 1 {
            if (p[i] - p[i - 1]).unit().dot((p[i + 1] - p[i]).unit()) < lim {
                cuts.push(i);
            }
        }
        if cuts.len() == 1 {
            return tame(curve::spline(p, closed, 0.5 * self.p.tol), p);
        }
        cuts.push(p.len() - 1);
        cuts.windows(2)
            .flat_map(|w| match &p[w[0]..=w[1]] {
                [a, b] => vec![Curve::Line { a: *a, b: *b }],
                q => tame(curve::spline(q, false, 0.5 * self.p.tol), q),
            })
            .collect()
    }

    fn edge(&mut self, a: usize, b: usize, curve: Curve) -> usize {
        self.out.edges.push(Edge { ends: [a, b], curve });
        self.out.edges.len() - 1
    }

    /// `care` reduces the freedom: 1 no smoothing, 2 polyline, 3 mesh vertices.
    fn curves_of(&self, ch: &Chain, care: u8) -> Vec<Curve> {
        let mut ids = ch.sig.clone();
        ids.dedup();
        let on: Vec<&Surface> = ids.iter().map(|&r| &self.surf[r as usize]).collect();
        let curved = on.iter().any(|s| s.curved());
        let n = ch.seq.len();
        if !ch.ring && n == 2 && !curved {
            // by far the most frequent case in unrecognised areas
            return vec![Curve::Line { a: self.place(ch.seq[0]), b: self.place(ch.seq[1]) }];
        }
        // the ring around a single crumb would collapse on the intersection
        let care = if self.p.loose && self.m.grid == 0.0 && ch.ring && n <= 5 { 3 } else { care };
        let mut pts: Vec<V3> = ch.seq.iter().map(|&i| if care < 3 { self.moved(i, &ids) } else { self.m.v[i as usize] }).collect();
        if !ch.ring {
            (pts[0], pts[n - 1]) = (self.place(ch.seq[0]), self.place(ch.seq[n - 1]));
        }
        let reach = ch.seq.iter().map(|&i| self.reach(i)).sum::<f64>() / n as f64;
        let mut curves = if care < 2 {
            self.fit(&pts, &on, ch.seq[0] == ch.seq[n - 1], 0.6 * reach, care == 0)
        } else {
            let short = if care == 2 && curved && self.m.grid > 0.0 {
                self.stepwise(&pts, &on, ch.seq[0] == ch.seq[n - 1], 0.6 * reach)
            } else {
                None
            };
            short.unwrap_or_else(|| {
                pts.windows(2).filter(|w| w[0] != w[1]).map(|w| Curve::Line { a: w[0], b: w[1] }).collect()
            })
        };
        if curves.is_empty() {
            // projection collapsed a tiny contour: keep its mesh edges
            let mut raw: Vec<V3> = ch.seq.iter().map(|&i| self.m.v[i as usize]).collect();
            if !ch.ring {
                (raw[0], raw[n - 1]) = (pts[0], pts[n - 1]);
            }
            curves = raw.windows(2).map(|w| Curve::Line { a: w[0], b: w[1] }).collect();
        }
        curves
    }

    fn edges_of(&mut self, ch: &Chain, curves: Vec<Curve>) -> Vec<usize> {
        let (first, last) = if ch.ring {
            self.out.vertices.push(curves[0].at(0.0));
            (self.out.vertices.len() - 1, self.out.vertices.len() - 1)
        } else {
            (self.vertex(ch.seq[0]), self.vertex(ch.seq[ch.seq.len() - 1]))
        };
        let k = curves.len();
        let mut a = first;
        let mut out = Vec::with_capacity(k);
        for (i, c) in curves.into_iter().enumerate() {
            let b = if i + 1 == k {
                last
            } else {
                self.out.vertices.push(c.at(1.0));
                self.out.vertices.len() - 1
            };
            out.push(self.edge(a, b, c));
            a = b;
        }
        out
    }

    /// Walks around every region and collects its loops.
    fn faces(&mut self, half: &[(u32, u8)], start: &HashMap<(u32, u32), (usize, bool)>, parts: &[Vec<usize>]) {
        let mut todo: HashSet<(u32, u8)> = half.iter().copied().collect();
        let mut loops: Vec<Vec<Vec<(usize, bool)>>> = vec![Vec::new(); self.surf.len()];
        for &h in half {
            if !todo.contains(&h) {
                continue;
            }
            let mut lp = Vec::new();
            let (mut i, mut k) = h;
            loop {
                todo.remove(&(i, k));
                let t = self.m.t[i as usize];
                let (a, b) = (t[k as usize], t[(k as usize + 1) % 3]);
                match start.get(&(a, b)) {
                    Some(&(c, true)) => lp.extend(parts[c].iter().map(|&e| (e, true))),
                    Some(&(c, false)) => lp.extend(parts[c].iter().rev().map(|&e| (e, false))),
                    None => {}
                }
                // rotate around vertex b inside the region
                k = (k + 1) % 3;
                loop {
                    let j = self.m.adj[i as usize][k as usize];
                    if j == NONE || self.region[j as usize] != self.region[i as usize] {
                        break;
                    }
                    k = self.m.t[j as usize].iter().position(|&x| x == b).unwrap() as u8;
                    i = j;
                }
                if !todo.contains(&(i, k)) {
                    break;
                }
            }
            loops[self.region[h.0 as usize] as usize].push(lp);
        }
        let mut body = vec![0; self.surf.len()];
        for (i, &r) in self.region.iter().enumerate() {
            body[r as usize] = self.m.body[i];
        }
        self.out.faces = loops
            .into_iter()
            .enumerate()
            .map(|(r, loops)| Face { surface: r, loops, body: body[r] })
            .collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn polygon(p: &[[f64; 2]]) -> Brep {
        let v: Vec<V3> = p.iter().map(|p| V3([p[0], p[1], 0.0])).collect();
        let n = v.len();
        let edge = |i: usize| Edge { ends: [i, (i + 1) % n], curve: Curve::Line { a: v[i], b: v[(i + 1) % n] } };
        Brep {
            edges: (0..n).map(edge).collect(),
            faces: vec![Face { surface: 0, loops: vec![(0..n).map(|i| (i, true)).collect()], body: 0 }],
            vertices: v,
        }
    }

    #[test]
    fn line_of_contact_keeps_its_points() {
        // a cylinder lying on a plane
        let tri: Vec<[V3; 3]> = (0..4).map(|i| [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(|q| V3([q[0] + 3.0 * i as f64, q[1], 0.0]))).collect();
        let mut m = Mesh::build(&tri, 1e-6, 0.5).unwrap();
        m.grid = 0.2;
        let p = Params { noise: 1e-6, tol: 1e-3, loose: true, max_angle: 0.5, enabled: [true; 12] };
        let floor = Surface::new(Plane, V3::ZERO, V3([0.0, 0.0, 1.0]));
        let mut roll = Surface::new(Cylinder, V3([0.0, 0.0, 2.0]), V3([1.0, 0.0, 0.0]));
        roll.s[0] = 2.0;
        let on = [&floor, &roll];
        let b = Builder::new(&m, &[], &[], &p);
        let line: Vec<V3> = (0..40).map(|i| V3([0.2 * i as f64, 0.0, 0.0])).collect();
        let kept = b.advancing(&line, &on).expect("the line of contact has a direction");
        assert_eq!(kept.len(), line.len());
        // one step back is left out, the rest has no gap
        let mut back = line.clone();
        back[20] = V3([3.5, 0.0, 0.0]);
        assert_eq!(b.advancing(&back, &on).unwrap().len(), line.len() - 1);
        // out and back again: nothing would remain in between
        let far: Vec<V3> = line.iter().chain(line[..5].iter().rev()).copied().collect();
        assert!(b.advancing(&far, &on).is_none_or(|q| q.windows(2).all(|w| (w[1] - w[0]).norm() < 0.7)));
    }

    #[test]
    fn contour_turning_back_is_a_spike() {
        let s = Surface::new(Plane, V3::ZERO, V3([0.0, 0.0, 1.0]));
        // the third edge runs back along the second one
        let b = polygon(&[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [4.001, 2.0], [0.0, 3.0]]);
        let found = b.spikes(&b.faces[0], &s, 0.01);
        assert_eq!(found.iter().map(|x| x.0).collect::<Vec<_>>(), [2]);
        let b = polygon(&[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]);
        assert!(b.spikes(&b.faces[0], &s, 0.01).is_empty());
    }

    #[test]
    fn crossing_beside_a_corner_is_found() {
        let s = Surface::new(Plane, V3::ZERO, V3([0.0, 0.0, 1.0]));
        // a flat arc over the first edge, which it leaves and meets again
        // within the first of its steps
        let face = |up: f64| {
            let mut b = polygon(&[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0]]);
            let pts = [[0.0, 0.0], [0.04, -0.002 * up], [0.2, 0.01], [2.0, 1.4], [4.0, 3.0]];
            let pts: Vec<[f64; 3]> = pts.iter().map(|p| [p[0], p[1], 0.0]).collect();
            b.edges[2] = Edge { ends: [0, 2], curve: Curve::Spline(Spline::interpolate(&pts, false)) };
            b.faces[0].loops[0][2] = (2, false);
            b
        };
        let b = face(1.0);
        assert_eq!(b.crossings(&[&b.faces[0]], std::slice::from_ref(&s)), [0, 2]);
        let b = face(-1.0);
        assert!(b.crossings(&[&b.faces[0]], &[s]).is_empty());
    }

    #[test]
    fn contour_running_the_wrong_way_round_is_found() {
        let b = polygon(&[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]);
        let area = |a: f64, z: f64| (a, V3([0.0, 0.0, z]));
        assert!(!b.turned(&b.faces[0], area(12.0, 12.0)));
        assert!(!b.turned(&b.faces[0], area(11.0, 9.0)));
        assert!(b.turned(&b.faces[0], area(12.0, -12.0)));
        // a closed surface has no vector area to compare
        assert!(!b.turned(&b.faces[0], area(100.0, -12.0)));
    }

    #[test]
    fn faces_without_extent_disappear() {
        let mut b = polygon(&[[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0]]);
        b.collapse(1e-6);
        assert_eq!(b.faces[0].loops[0].len(), 3);
        let mut b = polygon(&[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]);
        b.collapse(1e-6);
        assert!(b.faces.is_empty());
        let mut b = Brep { faces: vec![Face { surface: 0, loops: Vec::new(), body: 0 }], ..Brep::default() };
        b.collapse(1e-6);
        assert_eq!(b.faces.len(), 1);
    }

    #[test]
    fn tiny_edges_are_contracted() {
        let mut b = polygon(&[[0.0, 0.0], [4.0, 0.0], [4.0, 0.01], [4.0, 3.0], [0.0, 3.0]]);
        b.contract(0.02);
        assert_eq!(b.faces[0].loops[0].len(), 4);
        for &(e, _) in &b.faces[0].loops[0] {
            let e = &b.edges[e];
            assert_eq!(e.curve.at(0.0), b.vertices[e.ends[0]]);
            assert_eq!(e.curve.at(1.0), b.vertices[e.ends[1]]);
        }
    }
}
