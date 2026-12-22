//! Boundary representation: contours between regions, loops and faces.
//!
//! Neighbouring faces share edges and vertices, so a closed mesh yields a
//! watertight solid.

use crate::curve::{self, Curve, Fit};
use crate::linalg::{solve, V3};
use crate::mesh::{Mesh, NONE};
use crate::segment::Params;
use crate::surface::{Surface, *};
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
    out: Brep,
}

/// Derives the boundary representation from the segmented mesh.
pub fn build(m: &Mesh, region: &[u32], surf: &[Surface], p: &Params) -> Brep {
    let mut b = Builder {
        m,
        region,
        surf,
        p,
        edge_tol: (2.0 * p.tol).max(4.0 * p.noise),
        around: HashMap::new(),
        vertex_of: HashMap::new(),
        out: Brep::default(),
    };
    let (half, chains) = b.chains();
    let mut start: HashMap<(u32, u32), (usize, bool)> = HashMap::new();
    let mut parts = Vec::with_capacity(chains.len());
    for (c, ch) in chains.iter().enumerate() {
        let seq = &ch.seq;
        start.insert((seq[0], seq[1]), (c, true));
        start.insert((seq[seq.len() - 1], seq[seq.len() - 2]), (c, false));
        parts.push(b.edges_of(ch));
    }
    b.faces(&half, &start, &parts);
    b.out
}

impl Builder<'_> {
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
        let q = self.moved(i, &self.around[&i]);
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

    /// Extra points on the exact intersection between the mesh vertices.
    fn refined(&self, pts: &[V3], on: &[&Surface]) -> Option<Vec<V3>> {
        let mut out = Vec::with_capacity(4 * pts.len());
        for w in pts.windows(2) {
            out.push(w[0]);
            let l = (w[1] - w[0]).norm();
            for k in 1..4 {
                let a = w[0] + (w[1] - w[0]) * (0.25 * k as f64);
                let (q, rest) = project(a, on, self.p.noise);
                if rest > self.p.tol || (q - a).norm() > 0.4 * l {
                    return None;
                }
                out.push(q);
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
    fn fit(&self, pts: &[V3], on: &[&Surface], closed: bool, reach: f64) -> Vec<Curve> {
        let n = pts.len();
        let step = 1.6 * self.p.max_angle;
        let tight = Fit { tol: self.edge_tol, back: 0.0, step };
        let curved = on.iter().any(|s| s.curved());
        // where the surfaces touch tangentially the contour may move sideways
        let glancing = on.len() == 2
            && self.p.loose
            && pts.iter().filter(|&&p| on[0].eval(p).1.dot(on[1].eval(p).1).abs() > 0.97).count() * 2 > n;
        let mut fits = vec![tight];
        if glancing {
            fits.push(Fit { tol: reach, back: reach, step });
        }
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
                if self.lies_on(&c, on, n) {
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
            return vec![curve::spline(p, closed, 0.5 * self.p.tol)];
        }
        cuts.push(p.len() - 1);
        cuts.windows(2)
            .map(|w| match &p[w[0]..=w[1]] {
                [a, b] => Curve::Line { a: *a, b: *b },
                q => curve::spline(q, false, 0.5 * self.p.tol),
            })
            .collect()
    }

    fn edge(&mut self, a: usize, b: usize, curve: Curve) -> usize {
        self.out.edges.push(Edge { ends: [a, b], curve });
        self.out.edges.len() - 1
    }

    fn edges_of(&mut self, ch: &Chain) -> Vec<usize> {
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
        let mut pts: Vec<V3> = ch.seq.iter().map(|&i| self.moved(i, &ids)).collect();
        let ends = (!ch.ring).then(|| (self.vertex(ch.seq[0]), self.vertex(ch.seq[n - 1])));
        if let Some((a, b)) = ends {
            pts[0] = self.out.vertices[a];
            pts[n - 1] = self.out.vertices[b];
        }
        let reach = ch.seq.iter().map(|&i| self.reach(i)).sum::<f64>() / n as f64;
        let curves = self.fit(&pts, &on, ch.seq[0] == ch.seq[n - 1], 0.6 * reach);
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
