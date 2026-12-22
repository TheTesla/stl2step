"""Analytic surface models: distance, normal, initial guess and fitting.

Every model is one flat ``float64[15]`` array, so all kinds share one code
path (and one memory layout with the Rust port):

======  =====================================================
index   meaning
======  =====================================================
0:3     reference point ``c``
3:6     local x axis (unit)
6:9     local y axis (unit)
9:12    local z axis (unit) - normal of a plane, axis of rotation
12:15   shape parameters, see the table below
======  =====================================================

============  ==============================================
kind          shape parameters
============  ==============================================
PLANE         none
CYLINDER      radius
CONE          radius at ``c``, half angle (radius grows along +z)
SPHERE        radius
TORUS         major radius, minor radius
ELL_CYLINDER  semi axis x, semi axis y
ELLIPSOID     semi axis x, y, z
============  ==============================================

The constants are ordered from special to general; this order is the priority
used by the segmentation.
"""

import math

import numpy as np

from stl2step._accel import njit

PLANE = 0
CYLINDER = 1
CONE = 2
SPHERE = 3
TORUS = 4
ELL_CYLINDER = 5
ELLIPSOID = 6
EXTRUSION = 7
REVOLUTION = 8
HELICAL = 9
FREEFORM = 10

KIND_NAMES = (
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "elliptic cylinder",
    "ellipsoid",
    "extrusion",
    "revolution",
    "helical",
    "freeform",
)
#: number of shape parameters per kind
N_SHAPE = np.array([0, 1, 2, 1, 2, 2, 3], dtype=np.int64)
TINY = 1e-300


# --------------------------------------------------------------------------
# small dense linear algebra (hand written: identical in the Rust port)
# --------------------------------------------------------------------------
@njit
def solve(a, b, n):
    """Solve ``a x = b`` in place (Gauss, partial pivoting); False if singular."""
    for i in range(n):
        p = i
        for r in range(i + 1, n):
            if abs(a[r, i]) > abs(a[p, i]):
                p = r
        if abs(a[p, i]) < TINY:
            return False
        if p != i:
            for k in range(n):
                a[i, k], a[p, k] = a[p, k], a[i, k]
            b[i], b[p] = b[p], b[i]
        for r in range(i + 1, n):
            f = a[r, i] / a[i, i]
            if f != 0.0:
                for k in range(i, n):
                    a[r, k] -= f * a[i, k]
                b[r] -= f * b[i]
    for i in range(n - 1, -1, -1):
        s = b[i]
        for k in range(i + 1, n):
            s -= a[i, k] * b[k]
        b[i] = s / a[i, i]
    return True


@njit
def eigh3(m):
    """Eigenvalues (ascending) and eigenvectors (columns) of a symmetric 3x3."""
    a = m.copy()
    v = np.eye(3)
    for _ in range(60):
        off = a[0, 1] ** 2 + a[0, 2] ** 2 + a[1, 2] ** 2
        if off <= 1e-34 * (a[0, 0] ** 2 + a[1, 1] ** 2 + a[2, 2] ** 2) + TINY:
            break
        for p in range(2):
            for q in range(p + 1, 3):
                if a[p, q] == 0.0:
                    continue
                th = (a[q, q] - a[p, p]) / (2.0 * a[p, q])
                t = 1.0 / (abs(th) + math.sqrt(th * th + 1.0))
                if th < 0.0:
                    t = -t
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(3):
                    x, y = a[k, p], a[k, q]
                    a[k, p], a[k, q] = c * x - s * y, s * x + c * y
                for k in range(3):
                    x, y = a[p, k], a[q, k]
                    a[p, k], a[q, k] = c * x - s * y, s * x + c * y
                for k in range(3):
                    x, y = v[k, p], v[k, q]
                    v[k, p], v[k, q] = c * x - s * y, s * x + c * y
    w = np.array([a[0, 0], a[1, 1], a[2, 2]])
    for i in range(2):
        for j in range(2 - i):
            if w[j] > w[j + 1]:
                w[j], w[j + 1] = w[j + 1], w[j]
                for k in range(3):
                    v[k, j], v[k, j + 1] = v[k, j + 1], v[k, j]
    return w, v


@njit
def set_frame(m, zx, zy, zz):
    """Store the unit z axis and any perpendicular x/y axes in model ``m``."""
    n = math.sqrt(zx * zx + zy * zy + zz * zz)
    zx, zy, zz = zx / n, zy / n, zz / n
    if abs(zx) <= abs(zy) and abs(zx) <= abs(zz):
        ax, ay, az = 1.0, 0.0, 0.0
    elif abs(zy) <= abs(zz):
        ax, ay, az = 0.0, 1.0, 0.0
    else:
        ax, ay, az = 0.0, 0.0, 1.0
    d = ax * zx + ay * zy + az * zz
    ax, ay, az = ax - d * zx, ay - d * zy, az - d * zz
    n = math.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / n, ay / n, az / n
    m[3], m[4], m[5] = ax, ay, az
    m[6] = zy * az - zz * ay
    m[7] = zz * ax - zx * az
    m[8] = zx * ay - zy * ax
    m[9], m[10], m[11] = zx, zy, zz


# --------------------------------------------------------------------------
# distance and normal
# --------------------------------------------------------------------------
@njit
def local_eval(kind, m, x, y, z):
    """Signed distance and unit outward normal, all in local coordinates.

    Exact for all kinds except the elliptic ones, where the first order
    approximation ``F / |grad F|`` is used (exact on the surface itself).
    """
    if kind == PLANE:
        return z, 0.0, 0.0, 1.0
    if kind == CYLINDER:
        r = math.sqrt(x * x + y * y) + TINY
        return r - m[12], x / r, y / r, 0.0
    if kind == CONE:
        r = math.sqrt(x * x + y * y) + TINY
        c, s = math.cos(m[13]), math.sin(m[13])
        return (r - m[12]) * c - z * s, x / r * c, y / r * c, -s
    if kind == SPHERE:
        r = math.sqrt(x * x + y * y + z * z) + TINY
        return r - m[12], x / r, y / r, z / r
    if kind == TORUS:
        r = math.sqrt(x * x + y * y) + TINY
        e = r - m[12]
        d = math.sqrt(e * e + z * z) + TINY
        return d - m[13], x / r * e / d, y / r * e / d, z / d
    ia = 1.0 / (m[12] * m[12])
    ib = 1.0 / (m[13] * m[13])
    ic = 1.0 / (m[14] * m[14]) if kind == ELLIPSOID else 0.0
    gx, gy, gz = x * ia, y * ib, z * ic
    g = math.sqrt(gx * gx + gy * gy + gz * gz) + TINY
    f = x * gx + y * gy + z * gz - 1.0
    return 0.5 * f / g, gx / g, gy / g, gz / g


@njit
def evaluate(kind, m, px, py, pz):
    """Signed distance and unit normal of a point in world coordinates."""
    dx, dy, dz = px - m[0], py - m[1], pz - m[2]
    x = dx * m[3] + dy * m[4] + dz * m[5]
    y = dx * m[6] + dy * m[7] + dz * m[8]
    z = dx * m[9] + dy * m[10] + dz * m[11]
    d, a, b, c = local_eval(kind, m, x, y, z)
    return (
        d,
        a * m[3] + b * m[6] + c * m[9],
        a * m[4] + b * m[7] + c * m[10],
        a * m[5] + b * m[8] + c * m[11],
    )


# --------------------------------------------------------------------------
# Levenberg-Marquardt refinement
# --------------------------------------------------------------------------
@njit
def _cost(kind, m, pts):
    s = 0.0
    for i in range(len(pts)):
        d = evaluate(kind, m, pts[i, 0], pts[i, 1], pts[i, 2])[0]
        s += d * d
    return s


@njit
def _step(kind, m, dx, scale):
    """Apply an increment (translation, rotation vector, shape) to a model."""
    out = m.copy()
    for k in range(3):
        out[k] += dx[k] * scale
    w = math.sqrt(dx[3] ** 2 + dx[4] ** 2 + dx[5] ** 2)
    if w > 0.0:
        ux, uy, uz = dx[3] / w, dx[4] / w, dx[5] / w
        w = min(w, 0.5)
        c, s = math.cos(w), math.sin(w)
        for r in (6, 9):
            x, y, z = m[r], m[r + 1], m[r + 2]
            d = (ux * x + uy * y + uz * z) * (1.0 - c)
            out[r] = x * c + (uy * z - uz * y) * s + ux * d
            out[r + 1] = y * c + (uz * x - ux * z) * s + uy * d
            out[r + 2] = z * c + (ux * y - uy * x) * s + uz * d
        # re-orthonormalise: z, then y, then x = y cross z
        n = math.sqrt(out[9] ** 2 + out[10] ** 2 + out[11] ** 2)
        for k in range(9, 12):
            out[k] /= n
        d = out[6] * out[9] + out[7] * out[10] + out[8] * out[11]
        for k in range(3):
            out[6 + k] -= d * out[9 + k]
        n = math.sqrt(out[6] ** 2 + out[7] ** 2 + out[8] ** 2)
        for k in range(6, 9):
            out[k] /= n
        out[3] = out[7] * out[11] - out[8] * out[10]
        out[4] = out[8] * out[9] - out[6] * out[11]
        out[5] = out[6] * out[10] - out[7] * out[9]
    for k in range(N_SHAPE[kind]):
        is_angle = kind == CONE and k == 1
        out[12 + k] += dx[6 + k] * (1.0 if is_angle else scale)
    return out


@njit
def valid(kind, m, size):
    """Sanity limits for the parameters; ``size`` is the model diagonal."""
    for k in range(15):
        if not math.isfinite(m[k]):
            return False
    lim = 20.0 * size
    lo = 1e-7 * size
    if kind == PLANE:
        return True
    if kind == CONE:
        return 0.005 < abs(m[13]) < 1.565 and abs(m[12]) < lim
    if kind == TORUS:
        return lo < m[13] < m[12] < lim
    for k in range(N_SHAPE[kind]):
        if not lo < m[12 + k] < lim:
            return False
    return True


@njit
def refine(kind, m, pts, size, max_iter, tol):
    """Least squares fit of all parameters to the points ``pts`` (n, 3).

    Gives up early if convergence is slow while the points are still far
    (compared to ``tol``) from the surface.
    """
    hopeless = len(pts) * tol * tol
    ns = N_SHAPE[kind]
    n = 6 + ns
    lam = 1e-4
    cost = _cost(kind, m, pts)
    floor = len(pts) * (1e-14 * size) ** 2
    row = np.zeros(9)
    for it in range(max_iter):
        if not math.isfinite(cost) or cost <= floor:
            break
        jtj = np.zeros((n, n))
        jtr = np.zeros(n)
        for i in range(len(pts)):
            px, py, pz = pts[i, 0] - m[0], pts[i, 1] - m[1], pts[i, 2] - m[2]
            x = px * m[3] + py * m[4] + pz * m[5]
            y = px * m[6] + py * m[7] + pz * m[8]
            z = px * m[9] + py * m[10] + pz * m[11]
            d, a, b, c = local_eval(kind, m, x, y, z)
            nx = a * m[3] + b * m[6] + c * m[9]
            ny = a * m[4] + b * m[7] + c * m[10]
            nz = a * m[5] + b * m[8] + c * m[11]
            row[0], row[1], row[2] = -nx * size, -ny * size, -nz * size
            row[3] = -(py * nz - pz * ny)
            row[4] = -(pz * nx - px * nz)
            row[5] = -(px * ny - py * nx)
            if kind == CYLINDER or kind == SPHERE:
                row[6] = -size
            elif kind == CONE:
                r = math.sqrt(x * x + y * y)
                cs, sn = math.cos(m[13]), math.sin(m[13])
                row[6] = -cs * size
                row[7] = -(r - m[12]) * sn - z * cs
            elif kind == TORUS:
                e = math.sqrt(x * x + y * y) - m[12]
                row[6] = -e / (math.sqrt(e * e + z * z) + TINY) * size
                row[7] = -size
            elif kind >= ELL_CYLINDER:
                row[6] = -a * x / m[12] * size
                row[7] = -b * y / m[13] * size
                if ns == 3:
                    row[8] = -c * z / m[14] * size
            for p in range(n):
                jtr[p] -= row[p] * d
                for q in range(p, n):
                    jtj[p, q] += row[p] * row[q]
        tr = 0.0
        for p in range(n):
            tr += jtj[p, p]
            for q in range(p):
                jtj[p, q] = jtj[q, p]
        improved = False
        for _try in range(8):
            a2 = jtj.copy()
            for p in range(n):
                a2[p, p] += lam * jtj[p, p] + 1e-13 * tr + TINY
            dx = jtr.copy()
            if not solve(a2, dx, n):
                lam *= 10.0
                continue
            m2 = _step(kind, m, dx, size)
            c2 = _cost(kind, m2, pts)
            if math.isfinite(c2) and c2 < cost:
                improved = True
                break
            lam = max(lam * 8.0, 1e-9)
        if not improved:
            break
        done = c2 > cost * (1.0 - 1e-6) or (it >= 2 and c2 > hopeless and c2 > 0.3 * cost)
        m, cost = m2, c2
        lam *= 0.05
        if done:
            break
    if kind == CONE and m[13] < 0.0:
        # canonical orientation: the radius grows along +z
        m = m.copy()
        m[13] = -m[13]
        for k in range(6, 12):
            m[k] = -m[k]
    return m


# --------------------------------------------------------------------------
# initial guesses
# --------------------------------------------------------------------------
@njit
def fit_plane(pts):
    """Total least squares plane through ``pts``."""
    m = np.zeros(15)
    n = len(pts)
    for k in range(3):
        for i in range(n):
            m[k] += pts[i, k]
        m[k] /= n
    cov = np.zeros((3, 3))
    for i in range(n):
        for a in range(3):
            for b in range(3):
                cov[a, b] += (pts[i, a] - m[a]) * (pts[i, b] - m[b])
    _, v = eigh3(cov)
    set_frame(m, v[0, 0], v[1, 0], v[2, 0])
    return m


@njit
def circle2d(x, y):
    """Algebraic circle fit; returns centre x, centre y, radius (nan = failed)."""
    n = len(x)
    mx, my = x.mean(), y.mean()
    s = 0.0
    for i in range(n):
        s += (x[i] - mx) ** 2 + (y[i] - my) ** 2
    s = math.sqrt(s / n) + TINY
    a = np.zeros((3, 3))
    b = np.zeros(3)
    r = np.zeros(3)
    for i in range(n):
        r[0], r[1], r[2] = (x[i] - mx) / s, (y[i] - my) / s, 1.0
        f = r[0] * r[0] + r[1] * r[1]
        for p in range(3):
            b[p] += r[p] * f
            for q in range(3):
                a[p, q] += r[p] * r[q]
    if not solve(a, b, 3):
        return np.nan, np.nan, np.nan
    u, v = 0.5 * b[0], 0.5 * b[1]
    return mx + u * s, my + v * s, math.sqrt(max(b[2] + u * u + v * v, 0.0)) * s


@njit
def ellipse2d(x, y):
    """Algebraic ellipse fit: centre x/y, semi axis a >= b, angle of a."""
    bad = (np.nan, np.nan, np.nan, np.nan, np.nan)
    n = len(x)
    mx, my = x.mean(), y.mean()
    s = 0.0
    for i in range(n):
        s += (x[i] - mx) ** 2 + (y[i] - my) ** 2
    s = math.sqrt(s / n) + TINY
    a = np.zeros((5, 5))
    b = np.zeros(5)
    r = np.zeros(5)
    for i in range(n):
        u, v = (x[i] - mx) / s, (y[i] - my) / s
        # trace normalised conic: A(u2-v2) + B uv + D u + E v + F = -(u2+v2)/2
        r[0], r[1], r[2], r[3], r[4] = 0.5 * (u * u - v * v), u * v, u, v, 1.0
        f = -0.5 * (u * u + v * v)
        for p in range(5):
            b[p] += r[p] * f
            for q in range(5):
                a[p, q] += r[p] * r[q]
    if not solve(a, b, 5):
        return bad
    ca, cc, cb = 0.5 * (1.0 + b[0]), 0.5 * (1.0 - b[0]), b[1]
    det = 4.0 * ca * cc - cb * cb
    if not det > 1e-9:
        return bad
    cx = (cb * b[3] - 2.0 * cc * b[2]) / det
    cy = (cb * b[2] - 2.0 * ca * b[3]) / det
    f0 = b[4] + 0.5 * (b[2] * cx + b[3] * cy)
    q = math.sqrt((ca - cc) ** 2 + cb * cb)
    l1, l2 = 0.5 * (ca + cc - q), 0.5 * (ca + cc + q)
    if not (l1 > 0.0 and f0 < 0.0):
        return bad
    ang = 0.5 * math.atan2(-cb, cc - ca)
    return mx + cx * s, my + cy * s, math.sqrt(-f0 / l1) * s, math.sqrt(-f0 / l2) * s, ang


@njit
def _fit_sphere(pts):
    m = np.zeros(15)
    set_frame(m, 0.0, 0.0, 1.0)
    n = len(pts)
    c = np.zeros(3)
    for i in range(n):
        for k in range(3):
            c[k] += pts[i, k] / n
    s = 0.0
    for i in range(n):
        for k in range(3):
            s += (pts[i, k] - c[k]) ** 2
    s = math.sqrt(s / n) + TINY
    a = np.zeros((4, 4))
    b = np.zeros(4)
    r = np.ones(4)
    for i in range(n):
        f = 0.0
        for k in range(3):
            r[k] = (pts[i, k] - c[k]) / s
            f += r[k] * r[k]
        for p in range(4):
            b[p] += r[p] * f
            for q in range(4):
                a[p, q] += r[p] * r[q]
    if not solve(a, b, 4):
        m[12] = np.nan
        return m
    q2 = b[3]
    for k in range(3):
        m[k] = c[k] + 0.5 * b[k] * s
        q2 += 0.25 * b[k] * b[k]
    m[12] = math.sqrt(max(q2, 0.0)) * s
    return m


@njit
def _fit_ellipsoid(pts):
    m = np.zeros(15)
    m[12] = np.nan
    n = len(pts)
    c = np.zeros(3)
    for i in range(n):
        for k in range(3):
            c[k] += pts[i, k] / n
    s = 0.0
    for i in range(n):
        for k in range(3):
            s += (pts[i, k] - c[k]) ** 2
    s = math.sqrt(s / n) + TINY
    a = np.zeros((9, 9))
    b = np.zeros(9)
    r = np.zeros(9)
    for i in range(n):
        x, y, z = (pts[i, 0] - c[0]) / s, (pts[i, 1] - c[1]) / s, (pts[i, 2] - c[2]) / s
        # trace normalised quadric, trace(A) = 3
        r[0], r[1] = x * x - z * z, y * y - z * z
        r[2], r[3], r[4] = 2 * x * y, 2 * x * z, 2 * y * z
        r[5], r[6], r[7], r[8] = 2 * x, 2 * y, 2 * z, 1.0
        f = -3.0 * z * z
        for p in range(9):
            b[p] += r[p] * f
            for q in range(9):
                a[p, q] += r[p] * r[q]
    if not solve(a, b, 9):
        return m
    q3 = np.array(
        [[b[0], b[2], b[3]], [b[2], b[1], b[4]], [b[3], b[4], 3.0 - b[0] - b[1]]]
    )
    w, v = eigh3(q3)
    if not w[0] > 1e-6:
        return m
    # centre = -A^-1 b, evaluated in the eigen basis
    f0 = b[8]
    cl = np.zeros(3)
    for k in range(3):
        t = v[0, k] * b[5] + v[1, k] * b[6] + v[2, k] * b[7]
        f0 -= t * t / w[k]
        for j in range(3):
            cl[j] -= v[j, k] * t / w[k]
    if not f0 < 0.0:
        return m
    set_frame(m, v[0, 2], v[1, 2], v[2, 2])
    m[3], m[4], m[5] = v[0, 0], v[1, 0], v[2, 0]
    m[6] = m[10] * m[5] - m[11] * m[4]
    m[7] = m[11] * m[3] - m[9] * m[5]
    m[8] = m[9] * m[4] - m[10] * m[3]
    for k in range(3):
        m[k] = c[k] + cl[k] * s
        m[12 + k] = math.sqrt(-f0 / w[k]) * s
    return m


@njit
def _axis_from_normals(nrm):
    """Direction in which the normals vary least (cylinder and cone axis)."""
    n = len(nrm)
    mean = np.zeros(3)
    for i in range(n):
        for k in range(3):
            mean[k] += nrm[i, k] / n
    cov = np.zeros((3, 3))
    for i in range(n):
        for a in range(3):
            for b in range(3):
                cov[a, b] += (nrm[i, a] - mean[a]) * (nrm[i, b] - mean[b])
    _, v = eigh3(cov)
    return v[:, 0].copy()


@njit
def motion_axis(cen, nrm, which):
    """Rigid motion that moves the surface in itself.

    The normals of a helical surface belong to a linear line complex
    ``n.m + (p x n).d = 0`` (Pottmann et al.); for a surface of revolution all
    normals meet the axis and the pitch is zero.  ``which`` selects the best
    (0) or second best (1) solution.  Returns a point on the axis, its
    direction and the translation per radian.
    """
    n = len(cen)
    o = np.zeros(3)
    for i in range(n):
        for k in range(3):
            o[k] += cen[i, k] / n
    s = 0.0
    for i in range(n):
        for k in range(3):
            s += (cen[i, k] - o[k]) ** 2
    s = math.sqrt(s / n) + TINY
    aa = np.zeros((3, 3))
    bb = np.zeros((3, 3))
    cc = np.zeros((3, 3))
    q = np.zeros(3)
    for i in range(n):
        x, y, z = (cen[i, 0] - o[0]) / s, (cen[i, 1] - o[1]) / s, (cen[i, 2] - o[2]) / s
        u, v, w = nrm[i, 0], nrm[i, 1], nrm[i, 2]
        q[0], q[1], q[2] = y * w - z * v, z * u - x * w, x * v - y * u
        for a in range(3):
            for b in range(3):
                aa[a, b] += q[a] * q[b]
                bb[a, b] += q[a] * nrm[i, b]
                cc[a, b] += nrm[i, a] * nrm[i, b]
    # eliminate the moment vector: m = -C^-1 B^T d
    inv = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        c2 = cc.copy()
        for j in range(3):
            c2[j, j] += 1e-14 * n
        solve(c2, e, 3)
        inv[:, k] = e
    x = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            for j in range(3):
                x[a, b] += inv[a, j] * bb[b, j]
    red = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            red[a, b] = aa[a, b]
            for j in range(3):
                red[a, b] -= bb[a, j] * x[j, b]
    for a in range(3):
        for b in range(a):
            red[a, b] = red[b, a] = 0.5 * (red[a, b] + red[b, a])
    _, v = eigh3(red)
    d = v[:, which].copy()
    mo = np.zeros(3)
    for a in range(3):
        for j in range(3):
            mo[a] -= x[a, j] * d[j]
    # condition n.m + (p x n).d = 0 has the moment m = a x d, so the axis point is d x m
    p = np.zeros(3)
    p[0] = o[0] + (d[1] * mo[2] - d[2] * mo[1]) * s
    p[1] = o[1] + (d[2] * mo[0] - d[0] * mo[2]) * s
    p[2] = o[2] + (d[0] * mo[1] - d[1] * mo[0]) * s
    return p, d, (d[0] * mo[0] + d[1] * mo[1] + d[2] * mo[2]) * s


@njit
def _project2(m, pts):
    n = len(pts)
    out = np.zeros((3, n))
    for i in range(n):
        for r in range(3):
            for k in range(3):
                out[r, i] += (pts[i, k] - m[k]) * m[3 + 3 * r + k]
    return out


@njit
def initial(kind, pts, cen, nrm, variant):
    """Initial guess for ``kind`` from vertices and triangle centroids/normals.

    A failed guess has a nan in ``m[12]``.
    """
    if kind == PLANE:
        return fit_plane(pts)
    if kind == SPHERE:
        return _fit_sphere(pts)
    if kind == ELLIPSOID:
        return _fit_ellipsoid(pts)
    m = np.zeros(15)
    if kind == TORUS:
        p, d, _ = motion_axis(cen, nrm, variant)
        m[0], m[1], m[2] = p[0], p[1], p[2]
        set_frame(m, d[0], d[1], d[2])
        q = _project2(m, pts)
        rho = np.sqrt(q[0] ** 2 + q[1] ** 2)
        cx, cz, r = circle2d(rho, q[2])
        for k in range(3):
            m[k] += cz * m[9 + k]
        m[12], m[13] = cx, r
        return m
    d = _axis_from_normals(nrm)
    for k in range(3):
        m[k] = pts[:, k].mean()
    set_frame(m, d[0], d[1], d[2])
    q = _project2(m, pts)
    if kind == CYLINDER:
        cx, cy, r = circle2d(q[0], q[1])
        for k in range(3):
            m[k] += cx * m[3 + k] + cy * m[6 + k]
        m[12] = r
    elif kind == ELL_CYLINDER:
        cx, cy, a, b, ang = ellipse2d(q[0], q[1])
        c, s = math.cos(ang), math.sin(ang)
        x, y = m[3:6].copy(), m[6:9].copy()
        for k in range(3):
            m[k] += cx * x[k] + cy * y[k]
            m[3 + k] = c * x[k] + s * y[k]
            m[6 + k] = c * y[k] - s * x[k]
        m[12], m[13] = a, b
    elif kind == CONE:
        # normal lines projected along the axis all meet in the axis
        a = np.zeros((2, 2))
        b = np.zeros(2)
        for i in range(len(cen)):
            u = v = x = y = 0.0
            for k in range(3):
                x += (cen[i, k] - m[k]) * m[3 + k]
                y += (cen[i, k] - m[k]) * m[6 + k]
                u += nrm[i, k] * m[3 + k]
                v += nrm[i, k] * m[6 + k]
            o = u * y - v * x  # line: v x - u y + o = 0
            a[0, 0] += v * v
            a[0, 1] -= u * v
            a[1, 1] += u * u
            b[0] -= v * o
            b[1] += u * o
        a[1, 0] = a[0, 1]
        if not solve(a, b, 2):
            m[12] = np.nan
            return m
        for k in range(3):
            m[k] += b[0] * m[3 + k] + b[1] * m[6 + k]
        rho = np.sqrt((q[0] - b[0]) ** 2 + (q[1] - b[1]) ** 2)
        mr, mz = rho.mean(), q[2].mean()
        sxx = ((q[2] - mz) ** 2).sum()
        sxy = ((q[2] - mz) * (rho - mr)).sum()
        slope = sxy / (sxx + TINY)
        m[12] = mr - slope * mz
        m[13] = math.atan(slope)
    return m
