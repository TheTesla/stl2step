//! Small vectors and dense linear algebra, no dependencies.

use std::ops::{Add, AddAssign, Div, Index, IndexMut, Mul, Neg, Sub, SubAssign};

/// Vector or point in space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3(pub [f64; 3]);

/// Shorthand constructor.
pub const fn v3(x: f64, y: f64, z: f64) -> V3 {
    V3([x, y, z])
}

impl V3 {
    pub const ZERO: V3 = v3(0.0, 0.0, 0.0);
    pub const Z: V3 = v3(0.0, 0.0, 1.0);

    #[inline]
    pub fn dot(self, o: V3) -> f64 {
        self[0] * o[0] + self[1] * o[1] + self[2] * o[2]
    }
    #[inline]
    pub fn cross(self, o: V3) -> V3 {
        v3(
            self[1] * o[2] - self[2] * o[1],
            self[2] * o[0] - self[0] * o[2],
            self[0] * o[1] - self[1] * o[0],
        )
    }
    #[inline]
    pub fn norm2(self) -> f64 {
        self.dot(self)
    }
    #[inline]
    pub fn norm(self) -> f64 {
        self.norm2().sqrt()
    }
    /// Unit vector; the zero vector stays zero.
    #[inline]
    pub fn unit(self) -> V3 {
        let n = self.norm();
        if n > 0.0 {
            self / n
        } else {
            self
        }
    }
    /// Index of the component with the largest absolute value.
    pub fn major(self) -> usize {
        let a = self.0.map(f64::abs);
        if a[0] >= a[1] && a[0] >= a[2] {
            0
        } else if a[1] >= a[2] {
            1
        } else {
            2
        }
    }
    /// Any unit vector perpendicular to `self`.
    pub fn perpendicular(self) -> V3 {
        let a = self.0.map(f64::abs);
        let e = if a[0] <= a[1] && a[0] <= a[2] {
            v3(1.0, 0.0, 0.0)
        } else if a[1] <= a[2] {
            v3(0.0, 1.0, 0.0)
        } else {
            v3(0.0, 0.0, 1.0)
        };
        (e - self * e.dot(self)).unit()
    }
    pub fn min(self, o: V3) -> V3 {
        v3(self[0].min(o[0]), self[1].min(o[1]), self[2].min(o[2]))
    }
    pub fn max(self, o: V3) -> V3 {
        v3(self[0].max(o[0]), self[1].max(o[1]), self[2].max(o[2]))
    }
    pub fn is_finite(self) -> bool {
        self.0.iter().all(|x| x.is_finite())
    }
}

impl Index<usize> for V3 {
    type Output = f64;
    #[inline]
    fn index(&self, i: usize) -> &f64 {
        &self.0[i]
    }
}
impl IndexMut<usize> for V3 {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut f64 {
        &mut self.0[i]
    }
}
impl Add for V3 {
    type Output = V3;
    #[inline]
    fn add(self, o: V3) -> V3 {
        v3(self[0] + o[0], self[1] + o[1], self[2] + o[2])
    }
}
impl Sub for V3 {
    type Output = V3;
    #[inline]
    fn sub(self, o: V3) -> V3 {
        v3(self[0] - o[0], self[1] - o[1], self[2] - o[2])
    }
}
impl Neg for V3 {
    type Output = V3;
    #[inline]
    fn neg(self) -> V3 {
        v3(-self[0], -self[1], -self[2])
    }
}
impl Mul<f64> for V3 {
    type Output = V3;
    #[inline]
    fn mul(self, s: f64) -> V3 {
        v3(self[0] * s, self[1] * s, self[2] * s)
    }
}
impl Div<f64> for V3 {
    type Output = V3;
    #[inline]
    fn div(self, s: f64) -> V3 {
        v3(self[0] / s, self[1] / s, self[2] / s)
    }
}
impl AddAssign for V3 {
    #[inline]
    fn add_assign(&mut self, o: V3) {
        *self = *self + o;
    }
}
impl SubAssign for V3 {
    #[inline]
    fn sub_assign(&mut self, o: V3) {
        *self = *self - o;
    }
}

/// Solves `a x = b` in place (row major, partial pivoting).
pub fn solve(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    for i in 0..n {
        let p = (i..n)
            .max_by(|&x, &y| a[x * n + i].abs().total_cmp(&a[y * n + i].abs()))
            .unwrap();
        if !(a[p * n + i].abs() > 1e-300) {
            return false;
        }
        if p != i {
            for k in 0..n {
                a.swap(i * n + k, p * n + k);
            }
            b.swap(i, p);
        }
        for r in i + 1..n {
            let f = a[r * n + i] / a[i * n + i];
            if f != 0.0 {
                for k in i..n {
                    a[r * n + k] -= f * a[i * n + k];
                }
                b[r] -= f * b[i];
            }
        }
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    b.iter().all(|x| x.is_finite())
}

/// Cholesky solution for several right hand sides (`b[row][column]`).
///
/// Leading zeros of the rows are skipped, so band matrices (also with a few
/// full rows at the end, as periodic splines give) take linear time.
pub fn cholesky<const D: usize>(a: &mut [f64], b: &mut [[f64; D]]) -> bool {
    let n = b.len();
    let first: Vec<usize> = (0..n).map(|i| (0..i).find(|&j| a[i * n + j] != 0.0).unwrap_or(i)).collect();
    for i in 0..n {
        for j in first[i]..=i {
            let mut s = a[i * n + j];
            for k in first[i].max(first[j])..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !(s > 0.0) {
                    return false;
                }
                a[i * n + i] = s.sqrt();
            } else {
                a[i * n + j] = s / a[j * n + j];
            }
        }
        for d in 0..D {
            let mut s = b[i][d];
            for k in first[i]..i {
                s -= a[i * n + k] * b[k][d];
            }
            b[i][d] = s / a[i * n + i];
        }
    }
    for i in (0..n).rev() {
        for d in 0..D {
            b[i][d] /= a[i * n + i];
            for k in first[i]..i {
                b[k][d] -= a[i * n + k] * b[i][d];
            }
        }
    }
    true
}

/// Cholesky solution of a symmetric band system; row `i` of `a` holds the
/// diagonal element and the `w - 1` elements to its right.
pub fn band_solve(a: &mut [f64], w: usize, b: &mut [f64]) -> bool {
    let n = b.len();
    for i in 0..n {
        let d = a[i * w];
        if !(d > 0.0) {
            return false;
        }
        let d = d.sqrt();
        for q in 0..w {
            a[i * w + q] /= d;
        }
        b[i] /= d;
        let bi = b[i];
        let (head, tail) = a.split_at_mut((i + 1) * w);
        let row = &head[i * w..];
        for k in 1..w.min(n - i) {
            let f = row[k];
            if f != 0.0 {
                let r = &mut tail[(k - 1) * w..k * w];
                for q in 0..w - k {
                    r[q] -= f * row[k + q];
                }
                b[i + k] -= f * bi;
            }
        }
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for q in 1..w.min(n - i) {
            s -= a[i * w + q] * b[i + q];
        }
        b[i] = s / a[i * w];
    }
    true
}

/// Symmetric 3x3 matrix accumulated from outer products.
#[derive(Clone, Copy, Default, Debug)]
pub struct Sym3(pub [[f64; 3]; 3]);

impl Sym3 {
    pub fn add(&mut self, v: V3, w: f64) {
        for i in 0..3 {
            for j in 0..3 {
                self.0[i][j] += w * v[i] * v[j];
            }
        }
    }

    /// Eigenvalues (ascending) and eigenvectors by Jacobi rotations.
    pub fn eigen(&self) -> ([f64; 3], [V3; 3]) {
        let mut a = self.0;
        let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..60 {
            let off = a[0][1].powi(2) + a[0][2].powi(2) + a[1][2].powi(2);
            if off <= 1e-34 * (a[0][0].powi(2) + a[1][1].powi(2) + a[2][2].powi(2)) + 1e-300 {
                break;
            }
            for (p, q) in [(0, 1), (0, 2), (1, 2)] {
                if a[p][q] == 0.0 {
                    continue;
                }
                let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..3 {
                    (a[k][p], a[k][q]) = (c * a[k][p] - s * a[k][q], s * a[k][p] + c * a[k][q]);
                }
                for k in 0..3 {
                    (a[p][k], a[q][k]) = (c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]);
                }
                for row in &mut v {
                    (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
                }
            }
        }
        let mut o = [0, 1, 2];
        o.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
        (
            o.map(|i| a[i][i]),
            o.map(|i| v3(v[0][i], v[1][i], v[2][i])),
        )
    }
}
