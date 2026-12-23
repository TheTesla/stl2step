//! Distance of points to a triangle soup (bounding box tree, parallel).

use crate::linalg::V3;
use rayon::prelude::*;

/// Squared distance of `p` to the triangle (Ericson, Real-Time Collision
/// Detection, section 5.1.5).
fn triangle(p: V3, [a, b, c]: [V3; 3]) -> f64 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.norm2();
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.norm2();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (ap - ab * (d1 / (d1 - d3))).norm2();
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.norm2();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (ap - ac * (d2 / (d2 - d6))).norm2();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return (bp - (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))).norm2();
    }
    let s = 1.0 / (va + vb + vc);
    (ap - ab * (vb * s) - ac * (vc * s)).norm2()
}

struct Node {
    lo: V3,
    hi: V3,
    /// Triangles `from..to` of the order; children for inner nodes.
    from: usize,
    to: usize,
    kids: Option<[usize; 2]>,
}

fn build(tri: &[[V3; 3]], ids: &mut [usize], from: usize, out: &mut Vec<Node>) -> usize {
    let (mut lo, mut hi) = (V3([f64::INFINITY; 3]), V3([f64::NEG_INFINITY; 3]));
    for &p in ids.iter().flat_map(|&i| &tri[i]) {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let me = out.len();
    out.push(Node { lo, hi, from, to: from + ids.len(), kids: None });
    if ids.len() > 8 {
        let k = (hi - lo).major();
        let mid = ids.len() / 2;
        let at = |i: usize| tri[i][0][k] + tri[i][1][k] + tri[i][2][k];
        ids.select_nth_unstable_by(mid, |&a, &b| at(a).total_cmp(&at(b)));
        let (l, r) = ids.split_at_mut(mid);
        let l = build(tri, l, from, out);
        let r = build(tri, r, from + mid, out);
        out[me].kids = Some([l, r]);
    }
    me
}

/// Distance of every point to the nearest triangle.
pub fn to_triangles(points: &[V3], tri: &[[V3; 3]]) -> Vec<f64> {
    Tree::new(tri).within(points, f64::INFINITY)
}

/// Search tree for repeated distance queries.
pub struct Tree<'a> {
    tri: &'a [[V3; 3]],
    ids: Vec<usize>,
    nodes: Vec<Node>,
}

impl<'a> Tree<'a> {
    pub fn new(tri: &'a [[V3; 3]]) -> Self {
        let mut ids: Vec<usize> = (0..tri.len()).collect();
        let mut nodes = Vec::new();
        if !tri.is_empty() {
            build(tri, &mut ids, 0, &mut nodes);
        }
        Tree { tri, ids, nodes }
    }

    /// Distances of points; those larger than `cap` are given as `cap`.
    pub fn within(&self, points: &[V3], cap: f64) -> Vec<f64> {
        let Tree { tri, ids, nodes } = self;
        if tri.is_empty() {
            return vec![cap; points.len()];
        }
        let gap = |n: &Node, p: V3| (0..3).map(|k| (n.lo[k] - p[k]).max(p[k] - n.hi[k]).max(0.0).powi(2)).sum::<f64>();
        points
            .par_iter()
            .with_min_len(64)
            .map_with(Vec::new(), |todo, &p| {
                let mut best = cap * cap;
                todo.clear();
                todo.push((gap(&nodes[0], p), 0));
                while let Some((d, i)) = todo.pop() {
                    if d >= best {
                        continue;
                    }
                    let n = &nodes[i];
                    if let Some(kids) = n.kids {
                        let mut k = kids.map(|k| (gap(&nodes[k], p), k));
                        if k[0].0 < k[1].0 {
                            k.swap(0, 1); // nearest last, it is visited first
                        }
                        todo.extend(k);
                    } else {
                        best = ids[n.from..n.to].iter().fold(best, |b, &t| b.min(triangle(p, tri[t])));
                    }
                }
                best.sqrt()
            })
            .collect()
    }
}

/// Is a point enclosed by the closed, consistently oriented triangles?
///
/// Counts signed crossings of a ray along +z.  The rays are sheared a little,
/// so that they practically never hit an edge of an axis parallel mesh.
pub fn inside(points: &[V3], tri: &[[V3; 3]]) -> Vec<bool> {
    let shear = |p: V3| [p[0] + 1.234e-4 * p[2], p[1] + 2.718e-4 * p[2]];
    let flat: Vec<[[f64; 2]; 3]> = tri.iter().map(|t| t.map(shear)).collect();
    // columns of a grid hold the triangles above them
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for q in flat.iter().flatten() {
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let n = ((tri.len() as f64).sqrt() as usize).clamp(1, 1000);
    let cell = |x: f64, k: usize| (((x - lo[k]) / (hi[k] - lo[k] + 1e-300) * n as f64) as usize).min(n - 1);
    let mut grid: Vec<Vec<u32>> = vec![Vec::new(); n * n];
    for (i, t) in flat.iter().enumerate() {
        let ext = |k: usize| {
            let (a, b) = (t[0][k].min(t[1][k]).min(t[2][k]), t[0][k].max(t[1][k]).max(t[2][k]));
            cell(a, k)..=cell(b, k)
        };
        for x in ext(0) {
            for y in ext(1) {
                grid[x * n + y].push(i as u32);
            }
        }
    }
    points
        .par_iter()
        .map(|&p| {
            let q = shear(p);
            if (0..2).any(|k| q[k] < lo[k] || q[k] > hi[k]) {
                return false;
            }
            let mut turns = 0;
            for &i in &grid[cell(q[0], 0) * n + cell(q[1], 1)] {
                let t = &flat[i as usize];
                let side = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]);
                let w = [side(t[1], t[2]), side(t[2], t[0]), side(t[0], t[1])];
                let up = w.iter().all(|&w| w > 0.0);
                if !up && !w.iter().all(|&w| w < 0.0) {
                    continue;
                }
                let z = (0..3).map(|k| w[k] * tri[i as usize][k][2]).sum::<f64>() / (w[0] + w[1] + w[2]);
                if z > p[2] {
                    turns += if up { 1 } else { -1 };
                }
            }
            turns != 0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_agrees_with_exhaustive_search() {
        let r = |i: usize| ((i * 7919 % 1009) as f64 / 1009.0 - 0.5) * 10.0;
        let tri: Vec<[V3; 3]> = (0..200)
            .map(|i| {
                let c = V3([r(i), r(i + 300), r(i + 600)]);
                [0, 1, 2].map(|k| c + V3([r(9 * i + k), r(5 * i + k + 7), r(3 * i + k + 11)]) * 0.1)
            })
            .collect();
        let pts: Vec<V3> = (0..100).map(|i| V3([r(i + 50), r(i + 150), r(i + 250)])).collect();
        for (p, d) in pts.iter().zip(to_triangles(&pts, &tri)) {
            let all = tri.iter().map(|&t| triangle(*p, t)).fold(f64::INFINITY, f64::min).sqrt();
            assert!((all - d).abs() < 1e-12);
        }
    }

    #[test]
    fn points_in_a_tetrahedron() {
        let v = [V3([0.0; 3]), V3([1.0, 0.0, 0.0]), V3([0.0, 1.0, 0.0]), V3([0.0, 0.0, 1.0])];
        let t = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]].map(|t| t.map(|i: usize| v[i]));
        let p = [V3([0.1, 0.1, 0.1]), V3([0.5, 0.5, 0.5]), V3([0.2, 0.3, 0.4]), V3([0.1, 0.1, -0.1])];
        assert_eq!(inside(&p, &t), [true, false, true, false]);
    }
}
