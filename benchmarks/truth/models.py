"""Parts whose true geometry is known, as implicit functions in xyzcad style.

Every model returns ``(whole, a, b, ...)``: the signed distance of the part,
negative inside, followed by the signed distances of its true surfaces.
Combinations by ``max`` and ``min`` keep the zero set exact.  The distances of
threads and wavy profiles are first order approximations, exact at zero.

Run as a script it renders the models with xyzcadrs (``pip install xyzcadrs``)::

    python benchmarks/truth/models.py DIRECTORY [NAME ...]
"""

import math
import sys
from pathlib import Path

from numba import njit

MODELS = {}


def model(res, *surfaces):
    """Register a model: grid width and (kind, label parameters) per surface."""

    def add(f):
        MODELS[f.__name__] = (njit(f), res, surfaces)
        return f

    return add


@njit
def turn(x, y, z):
    """Rotation and shift, so that nothing is aligned with the grid."""
    a, b = 0.4, 0.7
    x, y, z = x - 1.13, y + 0.71, z - 0.37
    y, z = math.cos(a) * y + math.sin(a) * z, math.cos(a) * z - math.sin(a) * y
    return math.cos(b) * x + math.sin(b) * y, math.cos(b) * y - math.sin(b) * x, z


@njit
def helix(x, y, z, r0, depth, lead, starts, steep):
    """Thread: sine, or trapezoid with flanks ``steep`` times as steep."""
    r = math.hypot(x, y)
    t = math.sin(starts * math.atan2(y, x) - 2 * math.pi * starts * z / lead)
    w = 2 * math.pi * starts / lead
    if steep > 0:
        t = steep * math.asin(t) * 2 / math.pi
        return r, r0 + depth * t, depth * steep * w * 2 / math.pi
    return r, r0 + depth * t, depth * w


@model(0.5, *["plane"] * 6, ("cylinder", 3.3))
def plate(x, y, z):
    a, b, c, d, e, f = x - 10.2, -x - 9.8, y - 7.1, -y - 7.3, z - 3.1, -z - 2.9
    h = 3.3 - math.hypot(x - 1.2, y + 0.4)
    return max(a, b, c, d, e, f, h), a, b, c, d, e, f, h


@model(0.5, *["plane"] * 8, ("cylinder", 3.3))
def slotted_block_tilted(x, y, z):
    x, y, z = turn(x, y, z)
    a, b, c, d, e, f = x - 10, -x - 10, y - 7, -y - 7, z - 4, -z - 4
    h = 3.3 - math.hypot(x + 4, y)
    s = max(4 - x, 1 - z)  # slot
    return (
        max(a, b, c, d, e, f, h, min(4 - x, 1 - z))
        if s < 0
        else max(a, b, c, d, e, f, h, min(x - 4, z - 1)),
        a,
        b,
        c,
        d,
        e,
        f,
        4 - x,
        1 - z,
        h,
    )


@model(0.4, "plane", "plane", "plane", ("cylinder", 4), ("cylinder", 7), ("cone", 45), ("cone", 45))
def bolt(x, y, z):
    r = math.hypot(x, y)
    a, b, c = z - 15.3, -z - 4.7, 0.1 - z
    s, h = r - 4, r - 7
    q = math.sqrt(0.5)
    k, m = (r - 3 + z - 15.3) * q, (r - 6 - z - 4.7) * q
    head, shaft = max(h, z - 0.1, b, m), max(s, a, k, -z)
    return min(head, shaft), a, b, c, s, h, k, m


@model(0.4, ("sphere", 8), "plane", ("cylinder", 2.5), ("cylinder", 1.8))
def drilled_ball(x, y, z):
    x, y, z = turn(x, y, z)
    a = math.sqrt(x * x + y * y + z * z) - 8
    b = -z - 5
    c, d = 2.5 - math.hypot(x, y), 1.8 - math.hypot(x, z - 1)
    return max(a, b, c, d), a, b, c, d


@model(0.4, ("torus", 9, 3))
def ring(x, y, z):
    x, y, z = turn(x, y, z)
    a = math.hypot(math.hypot(x, y) - 9, z) - 3
    return a, a


@model(0.5, *["plane"] * 6, *[("cylinder", 2)] * 12, *[("sphere", 2)] * 8)
def rounded_box(x, y, z):
    a, b, c = abs(x - 0.1) - 8.1, abs(y + 0.2) - 6.2, abs(z) - 4.3
    u, v, w = max(a, 0.0), max(b, 0.0), max(c, 0.0)
    d = math.sqrt(u * u + v * v + w * w) + min(max(a, b, c), 0.0) - 2
    n = (a > 0) + (b > 0) + (c > 0)
    out = [1e3] * 26
    if n < 2:
        k = 0 if a >= max(b, c) else 1 if b >= c else 2
        out[2 * k + (x < 0.1 if k == 0 else y < -0.2 if k == 1 else z < 0)] = d
    elif n == 2:
        k = 0 if a <= 0 else 1 if b <= 0 else 2
        s, t = (y < -0.2, z < 0) if k == 0 else (x < 0.1, z < 0) if k == 1 else (x < 0.1, y < -0.2)
        out[6 + 4 * k + 2 * s + t] = d
    else:
        out[18 + 4 * (x < 0.1) + 2 * (y < -0.2) + (z < 0)] = d
    return (
        d,
        *(out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9]),
        *(out[10], out[11], out[12], out[13], out[14], out[15], out[16], out[17]),
        *(out[18], out[19], out[20], out[21], out[22], out[23], out[24], out[25]),
    )


@model(0.3, "plane", "plane", "helical")
def sine_rod(x, y, z):
    r, t, s = helix(x, y, z, 5.8, 0.6, 2.5, 1, 0.0)
    a, b, h = z - 9.1, -z - 8.9, (r - t) / math.hypot(1, s)
    return max(a, b, h), a, b, h


@model(0.25, "plane", "plane", ("cylinder", 6), ("cylinder", 5), "helical", "helical")
def trapezoid_screw(x, y, z):
    r, t, s = helix(x, y, z, 5.5, 0.5, 4.0, 1, 2.0)
    rise = math.cos(math.atan2(y, x) - 2 * math.pi * z / 4.0) > 0
    a, b, c, d = z - 8.1, -z - 7.9, r - 6, r - 5
    f = (r - t) / math.hypot(1, s)
    whole = max(a, b, min(max(c, f), max(d, -1e3)))
    return whole, a, b, c, d, f if rise else 1e3, 1e3 if rise else f


@model(0.3, *["plane"] * 8, "helical", ("cone", 45), ("cone", 45))
def hex_nut(x, y, z):
    r, t, s = helix(x, y, z, 4.2, 0.45, 2.5, 1, 0.0)
    a, b = z - 3.6, -z - 3.4
    c, e = 0.5, math.sqrt(0.75)
    p, q, u = x, c * x + e * y, c * x - e * y
    h = (t - r) / math.hypot(1, s)
    k = math.sqrt(0.5)
    m, n = (4.9 - r + z - 3.6) * k, (4.9 - r - z - 3.4) * k
    f = (p - 8, -p - 8, q - 8, -q - 8, u - 8, -u - 8)
    return max(a, b, h, m, n, *f), a, b, *f, h, m, n


@model(0.4, "plane", "plane", "extrusion", ("cylinder", 3))
def wavy_gear(x, y, z):
    r, p = math.hypot(x, y), math.atan2(y, x)
    a, b = z - 3.1, -z - 2.9
    g = (r - 10 - 0.8 * math.cos(12 * p)) / math.hypot(1, 0.96 * math.sin(12 * p))
    h = 3 - r
    return max(a, b, g, h), a, b, g, h


@model(0.4, *["plane"] * 3, *[("cylinder", r) for r in (6, 4.5, 4, 2.8)])
def tee_tilted(x, y, z):
    x, y, z = turn(x, y, z)
    r, s = math.hypot(x, y), math.hypot(y, z)
    a, b, c = z - 10, -z - 10, x - 12
    d, e, f, g = r - 6, r - 4.5, s - 4, s - 2.8
    whole = max(min(max(d, a, b), max(f, c, -x)), -min(e, max(g, -x)))
    return whole, a, b, c, d, e, f, g


@model(0.4, "ellipsoid", "plane")
def egg(x, y, z):
    x, y, z = turn(x, y, z)
    u, v, w = x / 10, y / 7, z / 5
    k = math.sqrt(u * u + v * v + w * w) + 1e-12
    n = math.sqrt((u / 10) ** 2 + (v / 7) ** 2 + (w / 5) ** 2) + 1e-12
    a, b = k * (k - 1) / n, -z - 3
    return max(a, b), a, b


@model(0.4, "plane", "plane", "extrusion", ("cone", 45), ("cylinder", 2))
def lobed_handle(x, y, z):
    r, p = math.hypot(x, y), math.atan2(y, x)
    a, b = z - 14.2, -z - 13.8
    g = (r - 8 - 0.9 * math.cos(5 * p)) / math.hypot(1, 0.5625 * math.sin(5 * p))
    k = (r - 7 + z - 14.2) * math.sqrt(0.5)
    h = 2 - r
    return max(a, b, g, k, h), a, b, g, k, h


@model(0.35, "plane", "plane", ("cylinder", 7), "helical")
def twisted_bore(x, y, z):
    a, b, c = z - 8.1, -z - 7.9, math.hypot(x, y) - 7
    r = math.hypot(x, y)
    p = 4 * (math.atan2(y, x) - 2 * math.pi * z / 60)
    s = 4 * 0.7 * math.sin(p)
    d = (3.5 + 0.7 * math.cos(p) - r) / math.hypot(1, s / max(r, 1.0), s * 2 * math.pi / 60)
    return max(a, b, c, d), a, b, c, d


@model(0.4, "plane", "revolution")
def pawn(x, y, z):
    r = math.hypot(x, y)
    t = 4 + 1.5 * math.cos(0.45 * z) - 0.12 * z
    s = -0.675 * math.sin(0.45 * z) - 0.12
    a, b = -z - 8.1, (r - t) / math.hypot(1, s)
    c = z - 10.2
    return max(a, b, c), min(abs(a), abs(c)), b


@njit
def rounded(r, a, b):
    """Intersection of two half spaces with a rounded edge."""
    p, q = max(a + r, 0.0), max(b + r, 0.0)
    return math.sqrt(p * p + q * q) - r + min(max(a, b) + r, 0.0)


@model(0.3, "plane", "plane", ("cylinder", 7), "extrusion", "blend", ("torus", 6, 1))
def fluted_hole(x, y, z):
    """Fluted hole in a round plate, both edges rounded with radius 1."""
    x, y, z = x + 0.31, y - 0.23, z + 0.17
    r = math.hypot(x, y)
    phi = math.atan2(y, x)
    t = 3.5 + 0.7 * math.sin(4 * phi)
    s = 2.8 * math.cos(4 * phi) / max(r, 1e-9)
    hole = (t - r) / math.hypot(1, s)
    a, b, c = z - 3, -z - 3, r - 7
    whole = max(rounded(1.0, hole, a), rounded(1.0, c, a), b)
    return whole, a, b, c, hole


def main():
    """Render the models."""
    from xyzcadrs import render_and_save

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or MODELS:
        f, res, _ = MODELS[name]

        @njit
        def inside(p, f=f):
            return 1 if f(p[0], p[1], p[2])[0] < 0 else 0

        render_and_save(inside, str(out / f"{name}.stl"), res)


if __name__ == "__main__":
    main()
