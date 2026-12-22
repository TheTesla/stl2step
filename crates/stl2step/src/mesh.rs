//! Indexed triangle mesh: welding, repair, topology and per triangle data.

use crate::linalg::V3;
use std::cell::RefCell;
use std::collections::HashMap;

/// Marker for "no triangle" and "no region".
pub const NONE: u32 = u32::MAX;

/// Welded mesh with consistent orientation.
///
/// `adj[i][k]` is the triangle across edge `k` (corner `k` to `k + 1`) or
/// [`NONE`] at open and non-manifold edges.
pub struct Mesh {
    pub v: Vec<V3>,
    pub t: Vec<[u32; 3]>,
    pub adj: Vec<[u32; 3]>,
    /// Connected component per triangle.
    pub body: Vec<u32>,
    pub normal: Vec<V3>,
    /// Normals averaged with the smooth neighbours (second order accurate).
    pub smooth: Vec<V3>,
    pub area: Vec<f64>,
    /// Smallest height of the triangle.
    pub height: Vec<f64>,
    pub centroid: Vec<V3>,
    /// Bounding box diagonal.
    pub size: f64,
    /// Triangles around each vertex, compressed rows.
    pub vt: Vec<u32>,
    pub vs: Vec<u32>,
}

fn weld(tri: &[[V3; 3]], eps: f64) -> (Vec<V3>, Vec<[u32; 3]>) {
    // exact duplicates first, then neighbours within eps through a hash grid
    let mut exact: HashMap<[u64; 3], u32> = HashMap::with_capacity(tri.len());
    let mut v: Vec<V3> = Vec::new();
    let mut idx: Vec<[u32; 3]> = tri
        .iter()
        .map(|t| {
            t.map(|p| {
                *exact.entry(p.0.map(|x| (x + 0.0).to_bits())).or_insert_with(|| {
                    v.push(p);
                    v.len() as u32 - 1
                })
            })
        })
        .collect();
    let cell = |p: V3| p.0.map(|x| (x / (2.0 * eps)).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::with_capacity(v.len());
    let mut root: Vec<u32> = (0..v.len() as u32).collect();
    let mut merged = false;
    for i in 0..v.len() {
        // only the cells within eps need to be visited
        let lo = cell(v[i] - V3([eps; 3]));
        let hi = cell(v[i] + V3([eps; 3]));
        'search: for a in lo[0]..=hi[0] {
            for b in lo[1]..=hi[1] {
                for c in lo[2]..=hi[2] {
                    for &j in grid.get(&[a, b, c]).map_or(&[][..], |x| x) {
                        if (v[j as usize] - v[i]).norm2() <= eps * eps {
                            root[i] = j;
                            merged = true;
                            break 'search;
                        }
                    }
                }
            }
        }
        if root[i] == i as u32 {
            grid.entry(cell(v[i])).or_default().push(i as u32);
        }
    }
    if merged {
        for t in &mut idx {
            *t = t.map(|i| root[i as usize]);
        }
    }
    (v, idx)
}

fn adjacency(t: &[[u32; 3]]) -> Vec<[u32; 3]> {
    let mut e: Vec<(u64, u32)> = Vec::with_capacity(3 * t.len());
    for (i, t) in t.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            e.push(((a.min(b) as u64) << 32 | a.max(b) as u64, (3 * i + k) as u32));
        }
    }
    e.sort_unstable();
    let mut adj = vec![[NONE; 3]; t.len()];
    for g in e.chunk_by(|a, b| a.0 == b.0) {
        if let [(_, a), (_, b)] = g {
            adj[*a as usize / 3][*a as usize % 3] = b / 3;
            adj[*b as usize / 3][*b as usize % 3] = a / 3;
        }
    }
    adj
}

/// Flips the long edge of zero height triangles, which exporters use to fill
/// T-junctions; they have no normal and would disturb the segmentation.
fn flip_degenerate(v: &[V3], t: &mut [[u32; 3]], eps: f64) {
    for _ in 0..20 {
        let mut bad = Vec::new();
        for (i, t) in t.iter().enumerate() {
            let p = t.map(|i| v[i as usize]);
            let l = [0, 1, 2].map(|k| (p[(k + 1) % 3] - p[k]).norm());
            let k = V3(l).major();
            if (p[1] - p[0]).cross(p[2] - p[0]).norm() <= eps * l[k] {
                bad.push((i, k));
            }
        }
        if bad.is_empty() {
            return;
        }
        let adj = adjacency(t);
        let mut touched = std::collections::HashSet::new();
        let mut changed = false;
        for (i, k) in bad {
            let j = adj[i][k];
            if j == NONE || touched.contains(&i) || touched.contains(&(j as usize)) {
                continue;
            }
            let j = j as usize;
            let (a, c, b) = (t[i][k], t[i][(k + 1) % 3], t[i][(k + 2) % 3]);
            let Some(&d) = t[j].iter().find(|&&x| x != a && x != c) else { continue };
            if d == b {
                continue;
            }
            t[i] = [a, d, b];
            t[j] = [d, c, b];
            touched.insert(i);
            touched.insert(j);
            changed = true;
        }
        if !changed {
            return;
        }
    }
}

fn orient(t: &mut [[u32; 3]], adj: &mut [[u32; 3]]) -> (Vec<u32>, u32) {
    let mut body = vec![NONE; t.len()];
    let mut count = 0;
    let mut stack = Vec::new();
    for s in 0..t.len() {
        if body[s] != NONE {
            continue;
        }
        body[s] = count;
        stack.push(s);
        while let Some(i) = stack.pop() {
            for k in 0..3 {
                let j = adj[i][k];
                if j == NONE || body[j as usize] != NONE {
                    continue;
                }
                let j = j as usize;
                let (a, b) = (t[i][k], t[i][(k + 1) % 3]);
                if (0..3).any(|q| t[j][q] == a && t[j][(q + 1) % 3] == b) {
                    t[j].swap(1, 2);
                    adj[j].swap(0, 2);
                }
                body[j] = count;
                stack.push(j);
            }
        }
        count += 1;
    }
    (body, count)
}

/// Is `p` inside the closed triangle set?  (winding number)
pub fn inside(p: V3, v: &[V3], t: &[[u32; 3]]) -> bool {
    let mut w = 0.0;
    for t in t {
        let [a, b, c] = t.map(|i| v[i as usize] - p);
        let (x, y, z) = (a.norm(), b.norm(), c.norm());
        let den = x * y * z + a.dot(b) * z + b.dot(c) * x + c.dot(a) * y;
        w += 2.0 * a.dot(b.cross(c)).atan2(den);
    }
    w.abs() > 2.0 * std::f64::consts::PI
}

/// Signed volume of some triangles, relative to `o`.
pub fn volume(v: &[V3], t: &[[u32; 3]], o: V3) -> f64 {
    t.iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| v[i as usize] - o);
            a.dot(b.cross(c))
        })
        .sum::<f64>()
        / 6.0
}

impl Mesh {
    /// Welds, repairs and orients a triangle soup.  Bodies are oriented
    /// outwards, cavities (inside an odd number of others) inwards.
    pub fn build(tri: &[[V3; 3]], eps: f64, max_angle: f64) -> Result<Mesh, String> {
        let (v, mut t) = weld(tri, eps);
        t.retain(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]);
        let mut seen = std::collections::HashSet::with_capacity(t.len());
        t.retain(|t| {
            let mut s = *t;
            s.sort_unstable();
            seen.insert(s)
        });
        if t.is_empty() {
            return Err("the mesh contains no valid triangles".into());
        }
        flip_degenerate(&v, &mut t, eps);
        let mut adj = adjacency(&t);
        let (body, count) = orient(&mut t, &mut adj);
        orient_bodies(&v, &mut t, &mut adj, &body, count);

        let n = t.len();
        let mut m = Mesh {
            size: 0.0,
            normal: Vec::with_capacity(n),
            smooth: Vec::new(),
            area: Vec::with_capacity(n),
            height: Vec::with_capacity(n),
            centroid: Vec::with_capacity(n),
            vt: vec![0; 3 * n],
            vs: vec![0; v.len() + 1],
            v,
            t,
            adj,
            body,
        };
        let (mut lo, mut hi) = (m.v[m.t[0][0] as usize], m.v[m.t[0][0] as usize]);
        for t in &m.t {
            let [a, b, c] = t.map(|i| m.v[i as usize]);
            for p in [a, b, c] {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let x = (b - a).cross(c - a);
            let d = x.norm();
            let l = (b - a).norm2().max((c - b).norm2()).max((a - c).norm2()).sqrt();
            m.normal.push(x.unit());
            m.area.push(0.5 * d);
            m.height.push(d / l);
            m.centroid.push((a + b + c) / 3.0);
            for &p in t {
                m.vs[p as usize + 1] += 1;
            }
        }
        m.size = (hi - lo).norm();
        for i in 0..m.v.len() {
            m.vs[i + 1] += m.vs[i];
        }
        let mut pos = m.vs.clone();
        for (i, t) in m.t.iter().enumerate() {
            for &p in t {
                m.vt[pos[p as usize] as usize] = i as u32;
                pos[p as usize] += 1;
            }
        }
        let c = max_angle.cos();
        m.smooth = (0..n)
            .map(|i| {
                let mut s = m.normal[i] * m.area[i];
                for &j in &m.adj[i] {
                    if j != NONE && m.normal[i].dot(m.normal[j as usize]) > c {
                        s += m.normal[j as usize] * m.area[j as usize];
                    }
                }
                s.unit()
            })
            .collect();
        Ok(m)
    }

    /// Corner points of a triangle.
    #[inline]
    pub fn tri(&self, i: usize) -> [V3; 3] {
        self.t[i].map(|p| self.v[p as usize])
    }

    pub fn closed(&self) -> bool {
        self.adj.iter().flatten().all(|&j| j != NONE)
    }

    pub fn volume(&self) -> f64 {
        volume(&self.v, &self.t, self.v[self.t[0][0] as usize])
    }

    /// Unique vertices of some triangles.
    pub fn points(&self, tris: &[u32]) -> Vec<V3> {
        self.vertex_ids(tris).into_iter().map(|i| self.v[i as usize]).collect()
    }

    /// Sorted unique vertex numbers of some triangles.
    pub fn vertex_ids(&self, tris: &[u32]) -> Vec<u32> {
        let mut id: Vec<u32> = tris.iter().flat_map(|&i| self.t[i as usize]).collect();
        id.sort_unstable();
        id.dedup();
        id
    }

    /// Triangles connected to `seed` for which `ok(from, to)` holds, breadth
    /// first, at most `limit`.
    pub fn flood(&self, seed: u32, limit: usize, mut ok: impl FnMut(usize, usize) -> bool) -> Vec<u32> {
        with_marks(self.t.len(), |mark| self.flood_with(seed, limit, mark, &mut ok))
    }

    fn flood_with(&self, seed: u32, limit: usize, mark: &mut Marks, ok: &mut impl FnMut(usize, usize) -> bool) -> Vec<u32> {
        mark.set(seed);
        let mut out = vec![seed];
        let mut head = 0;
        while head < out.len() && out.len() < limit {
            let i = out[head] as usize;
            head += 1;
            for &j in &self.adj[i] {
                if j != NONE && !mark.get(j) && ok(i, j as usize) {
                    mark.set(j);
                    out.push(j);
                }
            }
        }
        out
    }
}

fn orient_bodies(v: &[V3], t: &mut [[u32; 3]], adj: &mut [[u32; 3]], body: &[u32], count: u32) {
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); count as usize];
    for (i, &b) in body.iter().enumerate() {
        groups[b as usize].push(i);
    }
    let shells: Vec<_> = groups
        .iter()
        .filter(|g| g.iter().all(|&i| adj[i].iter().all(|&j| j != NONE)))
        .map(|g| {
            let tr: Vec<[u32; 3]> = g.iter().map(|&i| t[i]).collect();
            let mut lo = v[tr[0][0] as usize];
            let mut hi = lo;
            for p in tr.iter().flatten() {
                lo = lo.min(v[*p as usize]);
                hi = hi.max(v[*p as usize]);
            }
            (g, tr, lo, hi)
        })
        .collect();
    for (a, (g, tr, lo, hi)) in shells.iter().enumerate() {
        let p = v[tr[0][0] as usize];
        let depth = shells
            .iter()
            .enumerate()
            .filter(|(b, (_, other, l, h))| {
                *b != a && (0..3).all(|k| l[k] <= lo[k] && h[k] >= hi[k]) && inside(p, v, other)
            })
            .count();
        if (volume(v, tr, p) > 0.0) == (depth % 2 == 1) {
            for &i in *g {
                t[i].swap(1, 2);
                adj[i].swap(0, 2);
            }
        }
    }
}

/// Reusable set of visited triangles with constant time reset.
pub struct Marks {
    stamp: Vec<u32>,
    cur: u32,
}

impl Marks {
    #[inline]
    pub fn get(&self, i: u32) -> bool {
        self.stamp[i as usize] == self.cur
    }
    #[inline]
    pub fn set(&mut self, i: u32) {
        self.stamp[i as usize] = self.cur;
    }
}

thread_local! {
    static MARKS: RefCell<Marks> = const { RefCell::new(Marks { stamp: Vec::new(), cur: 0 }) };
}

/// Runs `f` with an empty set for `n` triangles.  Must not be nested.
pub fn with_marks<R>(n: usize, f: impl FnOnce(&mut Marks) -> R) -> R {
    MARKS.with(|m| {
        let m = &mut *m.borrow_mut();
        if m.stamp.len() < n || m.cur == u32::MAX {
            m.stamp.clear();
            m.stamp.resize(n, 0);
            m.cur = 0;
        }
        m.cur += 1;
        f(m)
    })
}
