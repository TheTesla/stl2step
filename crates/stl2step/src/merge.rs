//! Region merging by minimum description length.
//!
//! Neighbouring patches are united as long as one common surface stays within
//! the tolerance and takes fewer numbers to describe than the two separate
//! ones.  The best pairs go first, so the result does not depend on where a
//! patch happened to start.

use crate::general::{cost, height_field, mean_normal};
use crate::linalg::V3;
use crate::mesh::{Mesh, NONE};
use crate::segment::{fit_patch, has_evidence, orientation, Params, Patch};
use crate::surface::{plane, Surface, *};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Patch taking part in the merging.
pub struct Candidate {
    pub patch: Patch,
    /// A plane recognised exactly only merges into larger planes.
    pub exact: bool,
}

/// Common surface of two patches if it saves description length.
fn unite(m: &Mesh, a: &Candidate, b: &Candidate, p: &Params) -> Option<(usize, Surface)> {
    let old = cost(&a.patch.0) + cost(&b.patch.0);
    let tris: Vec<u32> = a.patch.1.iter().chain(&b.patch.1).copied().collect();
    let pts = m.points(&tris);
    let step = pts.len() / 1500 + 1;
    let few: Vec<V3> = pts.iter().copied().step_by(step).collect();
    let tol = if a.exact && b.exact { p.tol.min(12.0 * p.noise) } else { p.tol };
    let mut s = plane(&few);
    if s.max_dist(&pts) <= tol {
        s.sign = orientation(&s, m, &tris);
        if tris.iter().all(|&i| s.sign * s.z.dot(m.normal[i as usize]) > 0.7 || m.height[i as usize] < 4.0 * tol) {
            return Some((old - cost(&s), s));
        }
    }
    if a.exact || b.exact || !p.enabled[Freeform as usize] {
        return None;
    }
    let n = mean_normal(m, &tris);
    if tris.iter().any(|&i| m.normal[i as usize].dot(n) < 0.35 && m.height[i as usize] > 2.0 * p.tol) {
        return None;
    }
    let cells = |c: &Candidate| c.patch.0.field.as_ref().map_or(1, |f| f.cells[0].max(f.cells[1]));
    let first = (cells(a).max(cells(b)) * 3 / 4).max(1);
    let mut s = height_field(&few, &[], n, if step > 1 { 0.9 * p.tol } else { p.tol }, first, 16)?;
    if cost(&s) >= old || (step > 1 && s.max_dist(&pts) > p.tol) {
        return None;
    }
    s.sign = 1.0;
    facing(&s, s.sign, m, &tris, p).then(|| (old - cost(&s), s))
}

/// Do the triangles face the same way as the surface?  All corners of an end
/// face lie on the wall around it, so the distance alone does not tell.
fn facing(s: &Surface, sign: f64, m: &Mesh, tris: &[u32], p: &Params) -> bool {
    tris.iter().map(|&i| i as usize).all(|i| {
        m.height[i] < 4.0 * p.tol || sign * s.eval(m.centroid[i]).1.dot(m.normal[i]) > 0.7
    })
}

/// Merges neighbouring patches while the description gets shorter.
pub fn merge(m: &Mesh, start: Vec<Candidate>, p: &Params) -> Vec<Candidate> {
    let c_max = (1.05 * p.max_angle).cos();
    let mut owner = vec![NONE; m.t.len()];
    for (k, c) in start.iter().enumerate() {
        c.patch.1.iter().for_each(|&i| owner[i as usize] = k as u32);
    }
    // shared contour length: [total, smooth]
    let mut edges: BTreeMap<(u32, u32), [f64; 2]> = BTreeMap::new();
    for i in 0..m.t.len() {
        for k in 0..3 {
            let j = m.adj[i][k];
            if j == NONE || owner[i] == NONE || owner[j as usize] == NONE || owner[i] >= owner[j as usize] {
                continue;
            }
            let t = m.tri(i);
            let l = (t[(k + 1) % 3] - t[k]).norm();
            let e = edges.entry((owner[i], owner[j as usize])).or_default();
            e[0] += l;
            if m.normal[i].dot(m.normal[j as usize]) > c_max || m.height[i].min(m.height[j as usize]) < 2.0 * p.tol {
                e[1] += l;
            }
        }
    }
    let mut node: Vec<Option<Candidate>> = start.into_iter().map(Some).collect();
    let mut near: Vec<HashMap<u32, [f64; 2]>> = vec![HashMap::new(); node.len()];
    for (&(a, b), &e) in &edges {
        near[a as usize].insert(b, e);
        near[b as usize].insert(a, e);
    }
    let mut todo: Vec<(u32, u32)> = edges.keys().copied().collect();
    let mut offers: BTreeMap<(u32, u32), (usize, Surface)> = BTreeMap::new();
    while !todo.is_empty() || !offers.is_empty() {
        let new: Vec<_> = todo
            .par_iter()
            .filter_map(|&(a, b)| {
                let e = near[a as usize].get(&b)?;
                if e[1] < 0.5 * e[0] {
                    return None;
                }
                let u = unite(m, node[a as usize].as_ref()?, node[b as usize].as_ref()?, p)?;
                Some(((a, b), u))
            })
            .collect();
        offers.extend(new);
        // independent set of the most profitable unions
        let mut order: Vec<((u32, u32), f64)> = offers
            .iter()
            .map(|(&(a, b), (gain, _))| {
                let e = near[a as usize][&b];
                ((a, b), *gain as f64 * (0.3 + e[0] / (e[0] + p.tol)))
            })
            .collect();
        order.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        let mut busy: HashSet<u32> = HashSet::new();
        let mut changed = Vec::new();
        for ((a, b), _) in order {
            if busy.contains(&a) || busy.contains(&b) {
                continue;
            }
            // neighbours wait for the next round: their offers are outdated
            busy.extend([a, b]);
            let (_, s) = offers.remove(&(a, b)).unwrap();
            let (x, y) = (node[a as usize].take().unwrap(), node[b as usize].take().unwrap());
            let mut tris = x.patch.1;
            tris.extend(y.patch.1);
            node[a as usize] = Some(Candidate { patch: (s, tris), exact: x.exact && y.exact });
            for (c, e) in std::mem::take(&mut near[b as usize]) {
                near[c as usize].remove(&b);
                if c != a {
                    let f = near[a as usize].entry(c).or_default();
                    *f = [f[0] + e[0], f[1] + e[1]];
                    let f = *f;
                    near[c as usize].insert(a, f);
                }
            }
            changed.push(a);
        }
        offers.retain(|(a, b), _| !busy.contains(a) && !busy.contains(b));
        todo = changed.iter().flat_map(|&a| near[a as usize].keys().map(move |&c| (a.min(c), a.max(c)))).collect();
        todo.sort_unstable();
        todo.dedup();
    }
    node.into_par_iter()
        .flatten()
        .map(|c| if c.exact { c } else { Candidate { patch: overlap(m, special(m, c.patch, p), p), exact: false } })
        .collect()
}

/// Contours of a freeform patch must not pass the apex of a cone closely: the
/// surface is not smooth there.
fn clear_of_apex(s: &Surface, m: &Mesh, tris: &[u32]) -> bool {
    if s.kind != Cone {
        return true;
    }
    let r: Vec<f64> = m.points(tris).into_iter().map(|p| s.local(p)).map(|q| q[0].hypot(q[1])).collect();
    let (lo, hi) = r.iter().fold((f64::INFINITY, 0.0), |(a, b): (f64, f64), &r| (a.min(r), b.max(r)));
    lo > 0.3 * hi
}

/// Replaces a freeform patch by a special surface if one fits as well.
fn special(m: &Mesh, g: Patch, p: &Params) -> Patch {
    if g.0.kind != Freeform {
        return g;
    }
    for k in [Cylinder, Cone, Sphere, Torus] {
        // a torus has enough parameters to fit any crumb of a blend
        if !p.enabled[k as usize] || (k == Torus && g.1.len() < 40) {
            continue;
        }
        let fits = |s: &Surface| {
            has_evidence(s, m, &g.1, p.tol) && clear_of_apex(s, m, &g.1) && facing(s, orientation(s, m, &g.1), m, &g.1, p)
        };
        if let Some(s) = fit_patch(k, m, &g.1, p).filter(fits) {
            return (s, g.1);
        }
    }
    g
}

/// Refits a freeform patch including its smooth surroundings, so that tangential
/// neighbours overlap and the contour between them can be straightened.
fn overlap(m: &Mesh, g: Patch, p: &Params) -> Patch {
    let Some(field) = g.0.field.clone() else { return g };
    let own = m.vertex_ids(&g.1);
    let n = g.0.z;
    let c_max = (0.8 * p.max_angle).cos();
    let mut ring: HashSet<u32> = g.1.iter().copied().collect();
    let mut last = g.1.clone();
    let mut extra: Vec<u32> = Vec::new();
    for _ in 0..3 {
        let mut next = Vec::new();
        for &i in &last {
            for j in m.adj[i as usize] {
                if j != NONE
                    && !ring.contains(&j)
                    && m.normal[i as usize].dot(m.normal[j as usize]) > c_max
                    && m.normal[j as usize].dot(n) > 0.35
                {
                    ring.insert(j);
                    next.push(j);
                    extra.extend(m.t[j as usize].iter().filter(|v| own.binary_search(v).is_err()));
                }
            }
        }
        last = next;
    }
    extra.sort_unstable();
    extra.dedup();
    if extra.is_empty() {
        return g;
    }
    let point = |ids: &[u32]| -> Vec<V3> { ids.iter().map(|&i| m.v[i as usize]).collect() };
    let first = (field.cells[0].max(field.cells[1]) * 3 / 4).max(1);
    match height_field(&point(&own), &point(&extra), n, p.tol, first, first * 2 + 2) {
        Some(mut s) => {
            s.sign = 1.0;
            (s, g.1)
        }
        None => g,
    }
}
