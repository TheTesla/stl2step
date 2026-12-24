//! Boundary representation: contours between regions, loops and faces.
//!
//! Neighbouring faces share edges and vertices, so a closed mesh yields a
//! watertight solid.

use crate::curve::{self, Curve, Fit};
use crate::linalg::{solve, V3};
use crate::mesh::{Mesh, NONE};
use crate::segment::Params;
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
    for _ in 0..15 {
        let ev: Vec<(f64, V3)> = on.iter().map(|s| s.eval(q)).collect();
        let w = ev.iter().map(|e| e.0.abs()).fold(0.0, f64::max);
        if !w.is_finite() {
            break;
        }
        if w < best.1 {
            best = (q, w);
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
        q += V3(b);
    }
    best
}

/// Does the curve stay close to the polyline it was fitted to?
fn follows(c: &Curve, pts: &[V3], tol: f64) -> bool {
    (0..=4 * pts.len()).all(|i| {
        let q = c.at(i as f64 / (4 * pts.len()) as f64);
        pts.windows(2).any(|w| {
            let d = w[1] - w[0];
            let s = ((q - w[0]).dot(d) / d.norm2().max(1e-300)).clamp(0.0, 1.0);
            (w[0] + d * s - q).norm() <= tol
        })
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
pub fn build(m: &Mesh, region: &[u32], surf: &[Surface], p: &Params) -> (Brep, Vec<u32>) {
    let mut care: Vec<u8> = Vec::new();
    let mut pinned: HashSet<u32> = HashSet::new();
    loop {
        let mut b = Builder::new(m, region, surf, p);
        b.pinned = pinned.clone();
        let (half, chains) = b.chains();
        care.resize(chains.len(), 0);
        let mut start: HashMap<(u32, u32), (usize, bool)> = HashMap::new();
        let mut parts = Vec::with_capacity(chains.len());
        let mut chain_of = Vec::new();
        for (c, ch) in chains.iter().enumerate() {
            let seq = &ch.seq;
            start.insert((seq[0], seq[1]), (c, true));
            start.insert((seq[seq.len() - 1], seq[seq.len() - 2]), (c, false));
            parts.push(b.edges_of(ch, care[c]));
            chain_of.resize(b.out.edges.len(), c);
        }
        b.faces(&half, &start, &parts);
        if !p.loose {
            return (b.out, Vec::new());
        }
        let mut again = false;
        for e in b.out.crossings(surf) {
            let c = &mut care[chain_of[e]];
            let seq = &chains[chain_of[e]].seq;
            if *c < 3 {
                *c += 1;
                again = true;
            } else {
                again |= pinned.insert(seq[0]) | pinned.insert(seq[seq.len() - 1]);
            }
        }
        // corners of nearly tangential surfaces slide along the contour, which
        // then turns back; they stay where the mesh has them
        let turns: Vec<(usize, [usize; 2])> = b
            .out
            .faces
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
                    if care[c] < 3 {
                        care[c] += 1;
                        again = true;
                    }
                }
            }
        }
        // contours that leave their surface get less freedom, too
        let stray: HashSet<usize> = b
            .out
            .faces
            .par_iter()
            .filter(|f| surf[f.surface].curved())
            .flat_map_iter(|f| b.out.stray_edges(f, &surf[f.surface], 8.0 * p.tol))
            .map(|e| chain_of[e])
            .collect();
        for c in stray {
            if care[c] < 3 {
                care[c] += 1;
                again = true;
            }
        }
        if !again {
            let mut out = b.out;
            out.contract(3.0 * p.tol);
            out.drop_slivers(3.0 * p.tol);
            let mut size = vec![0; surf.len()];
            region.iter().for_each(|&r| size[r as usize] += 1);
            let mesh_vertex: HashMap<usize, u32> = b.vertex_of.iter().map(|(&m, &v)| (v, m)).collect();
            let mut bad: Vec<u32> = out
                .faces
                .par_iter()
                .filter(|f| surf[f.surface].curved())
                .flat_map_iter(|f| {
                    let mut e = out.face_crossings(f, &surf[f.surface]);
                    // small cones and the like are hardly more than a guess
                    let small = surf[f.surface].kind != Freeform && size[f.surface] <= 60;
                    e.extend(out.stray_edges(f, &surf[f.surface], if small { 5.0 } else { 25.0 } * p.tol));
                    let mut near: HashSet<u32> = e.iter().flat_map(|&e| chains[chain_of[e]].seq.iter().copied()).collect();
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
            bad.sort_unstable();
            bad.dedup();
            return (out, bad);
        }
    }
}

impl Brep {
    /// Edges of a face that leave its surface by more than `limit`.
    fn stray_edges(&self, f: &Face, s: &Surface, limit: f64) -> Vec<usize> {
        let far = |e: usize| (1..8).any(|i| s.dist(self.edges[e].curve.at(i as f64 / 8.0)) > limit);
        f.loops.iter().flatten().map(|x| x.0).filter(|&e| far(e)).collect()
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
            let long: f64 = (0..8).map(|i| (c.at((i + 1) as f64 / 8.0) - c.at(i as f64 / 8.0)).norm()).sum();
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
                    Curve::Conic { .. } => {}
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
    pub fn crossings(&self, surf: &[Surface]) -> Vec<usize> {
        let mut bad: Vec<usize> = self.faces.par_iter().flat_map_iter(|f| self.face_crossings(f, &surf[f.surface])).collect();
        bad.sort_unstable();
        bad.dedup();
        bad
    }

    fn face_crossings(&self, f: &Face, s: &Surface) -> Vec<usize> {
        // sampled contour: (edge, start, end, distance of the start to the surface)
        let mut seg: Vec<(usize, V3, V3, f64)> = Vec::new();
        for &(e, fwd) in f.loops.iter().flatten() {
            let c = &self.edges[e].curve;
            let n = match c {
                Curve::Line { .. } => 1,
                Curve::Conic { u0, u1, .. } => ((u1 - u0) / 0.15).ceil() as usize,
                Curve::Spline(q) => 6 * q.nodes.len(),
            };
            // Neighbouring curves are fitted independently.  At an acute corner
            // they may cross once more right beside it, so the first and the
            // last step are divided further towards the corner.
            let mut at: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
            if !matches!(c, Curve::Line { .. }) {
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
        (l / n).max(5.0 * self.p.tol)
    }

    fn moved(&self, i: u32, on: &[u32]) -> V3 {
        let p = self.m.v[i as usize];
        let s: Vec<&Surface> = on.iter().map(|&r| &self.surf[r as usize]).collect();
        if !self.p.loose && s.iter().all(|s| !s.curved()) {
            return p;
        }
        let (q, _) = project(p, &s, self.p.noise);
        if (q - p).norm() <= self.reach(i) {
            q
        } else {
            p
        }
    }

    fn vertex(&mut self, i: u32) -> usize {
        if let Some(&v) = self.vertex_of.get(&i) {
            return v;
        }
        let q = if self.pinned.contains(&i) { self.m.v[i as usize] } else { self.moved(i, &self.around[&i]) };
        self.out.vertices.push(q);
        self.vertex_of.insert(i, self.out.vertices.len() - 1);
        self.out.vertices.len() - 1
    }

    /// Does the curve stay on its surfaces between the mesh vertices?
    fn lies_on(&self, c: &Curve, on: &[&Surface], n: usize) -> bool {
        let is_line = matches!(c, Curve::Line { .. });
        let on: Vec<_> = on.iter().filter(|s| s.curved() || !is_line || self.p.loose).collect();
        let k = (2 * n + 1).min(33);
        (0..k).all(|i| {
            let p = c.at((i as f64 + 0.5) / k as f64);
            on.iter().all(|s| s.dist(p) <= self.edge_tol)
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
    fn refined(&self, pts: &[V3], on: &[&Surface]) -> Option<Vec<V3>> {
        let mut out = Vec::with_capacity(4 * pts.len());
        for w in pts.windows(2) {
            out.push(w[0]);
            let l = (w[1] - w[0]).norm();
            for k in 1..4 {
                let a = w[0] + (w[1] - w[0]) * (0.25 * k as f64);
                let (q, rest) = project(a, on, self.p.noise);
                if rest <= self.p.tol && (q - a).norm() <= 0.4 * l {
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
                let (t, rest) = project(t, on, self.p.noise);
                if rest <= self.p.tol && (t - pts[i]).norm() <= reach {
                    q[i] = t;
                }
            }
            if closed {
                q[m] = q[0];
            }
        }
        q
    }

    /// Removes back steps of a jagged contour; the end points stay.
    fn straightened(&self, pts: &[V3], closed: bool) -> Vec<V3> {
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
            let t = (at(i as isize + 4) - at(i as isize - 4)).unit();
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

    /// Curves of one contour, the most special description first.
    fn fit(&self, pts: &[V3], on: &[&Surface], closed: bool, reach: f64, smooth: bool) -> Vec<Curve> {
        let n = pts.len();
        let step = 1.6 * self.p.max_angle;
        let tight = Fit { tol: self.edge_tol, back: 0.0, step };
        let curved = on.iter().any(|s| s.curved());
        // where the surfaces touch tangentially the contour may move sideways
        let glancing = on.len() == 2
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
        let pts = if self.p.loose && n > 4 {
            rough = self.straightened(pts, closed);
            &rough[..]
        } else {
            pts
        };
        for &f in &fits {
            if !closed {
                if let Some(c) = curve::line(pts, f).filter(|c| self.lies_on(c, on, n)) {
                    return vec![c];
                }
            }
            if curved {
                if let Some(c) = self.rotational(pts, on, f, closed) {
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
                if let Some(c) = c.filter(|c| n >= need && self.lies_on(c, on, n)) {
                    return vec![c];
                }
            }
            let mut t = reach;
            while t > self.p.tol && pts.len() > 3 {
                let c = curve::spline(pts, closed, t);
                if self.lies_on(&c, on, n) && follows(&c, pts, reach) {
                    return vec![c];
                }
                t *= 0.6;
            }
        }
        let fine = self.refined(pts, on);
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
    fn edges_of(&mut self, ch: &Chain, care: u8) -> Vec<usize> {
        let mut ids = ch.sig.clone();
        ids.dedup();
        let on: Vec<&Surface> = ids.iter().map(|&r| &self.surf[r as usize]).collect();
        let curved = on.iter().any(|s| s.curved());
        let n = ch.seq.len();
        if !ch.ring && n == 2 && !curved {
            // by far the most frequent case in unrecognised areas
            let (a, b) = (self.vertex(ch.seq[0]), self.vertex(ch.seq[1]));
            let c = Curve::Line { a: self.out.vertices[a], b: self.out.vertices[b] };
            return vec![self.edge(a, b, c)];
        }
        // the ring around a single crumb would collapse on the intersection
        let care = if self.p.loose && ch.ring && n <= 5 { 3 } else { care };
        let mut pts: Vec<V3> = ch.seq.iter().map(|&i| if care < 3 { self.moved(i, &ids) } else { self.m.v[i as usize] }).collect();
        let ends = (!ch.ring).then(|| (self.vertex(ch.seq[0]), self.vertex(ch.seq[n - 1])));
        if let Some((a, b)) = ends {
            pts[0] = self.out.vertices[a];
            pts[n - 1] = self.out.vertices[b];
        }
        let reach = ch.seq.iter().map(|&i| self.reach(i)).sum::<f64>() / n as f64;
        let mut curves = if care < 2 {
            self.fit(&pts, &on, ch.seq[0] == ch.seq[n - 1], 0.6 * reach, care == 0)
        } else {
            pts.windows(2).filter(|w| w[0] != w[1]).map(|w| Curve::Line { a: w[0], b: w[1] }).collect()
        };
        if curves.is_empty() {
            // projection collapsed a tiny contour: keep its mesh edges
            let mut raw: Vec<V3> = ch.seq.iter().map(|&i| self.m.v[i as usize]).collect();
            if ends.is_some() {
                (raw[0], raw[n - 1]) = (pts[0], pts[n - 1]);
            }
            curves = raw.windows(2).map(|w| Curve::Line { a: w[0], b: w[1] }).collect();
        }
        let (first, last) = ends.unwrap_or_else(|| {
            self.out.vertices.push(curves[0].at(0.0));
            (self.out.vertices.len() - 1, self.out.vertices.len() - 1)
        });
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
    use crate::spline::Spline;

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
        assert_eq!(b.crossings(std::slice::from_ref(&s)), [0, 2]);
        assert!(face(-1.0).crossings(&[s]).is_empty());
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
