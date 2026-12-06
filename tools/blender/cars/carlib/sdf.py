"""Vectorised (numpy) building blocks for implicit car surfaces.

All functions accept numpy arrays and broadcast. Distances are metres; negative = inside.
"""
import numpy as np


# ---------------------------------------------------------------------------------------------
# 1D curves
# ---------------------------------------------------------------------------------------------
class Spline:
    """Natural cubic spline (C2) through (xs, ys); clamps (linear-extrapolates) outside the range."""

    def __init__(self, pts, extrapolate='clamp'):
        pts = sorted(pts)
        x = np.array([p[0] for p in pts], float)
        y = np.array([p[1] for p in pts], float)
        self.x, self.y = x, y
        n = len(x)
        self.extrap = extrapolate
        if n == 1:
            self.m = np.zeros(1)
            return
        if n == 2:
            self.m = np.zeros(2)
            return
        h = np.diff(x)
        # tridiagonal system for second derivatives m (natural: m0 = mn = 0)
        A = np.zeros((n, n))
        r = np.zeros(n)
        A[0, 0] = A[-1, -1] = 1
        for i in range(1, n - 1):
            A[i, i - 1] = h[i - 1]
            A[i, i] = 2 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i]
            r[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
        self.m = np.linalg.solve(A, r)

    def __call__(self, t):
        t = np.asarray(t, float)
        x, y, m = self.x, self.y, self.m
        if len(x) == 1:
            return np.full_like(t, y[0])
        tc = np.clip(t, x[0], x[-1])
        i = np.clip(np.searchsorted(x, tc) - 1, 0, len(x) - 2)
        h = x[i + 1] - x[i]
        a = (x[i + 1] - tc) / h
        b = (tc - x[i]) / h
        v = a * y[i] + b * y[i + 1] + ((a ** 3 - a) * m[i] + (b ** 3 - b) * m[i + 1]) * h * h / 6
        if self.extrap == 'linear':
            s0 = (y[1] - y[0]) / (x[1] - x[0]) - (x[1] - x[0]) * (2 * m[0] + m[1]) / 6
            s1 = (y[-1] - y[-2]) / (x[-1] - x[-2]) + (x[-1] - x[-2]) * (m[-2] + 2 * m[-1]) / 6
            v = np.where(t < x[0], y[0] + (t - x[0]) * s0, v)
            v = np.where(t > x[-1], y[-1] + (t - x[-1]) * s1, v)
        return v


class Pchip:
    """Monotone piecewise-cubic Hermite (C1, no overshoot)."""

    def __init__(self, pts):
        pts = sorted(pts)
        self.x = x = np.array([p[0] for p in pts], float)
        self.y = y = np.array([p[1] for p in pts], float)
        h = np.diff(x)
        d = np.diff(y) / h
        n = len(x)
        m = np.zeros(n)
        if n > 2:
            for k in range(1, n - 1):
                if d[k - 1] * d[k] <= 0:
                    m[k] = 0
                else:
                    w1 = 2 * h[k] + h[k - 1]
                    w2 = h[k] + 2 * h[k - 1]
                    m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
            m[0] = d[0]
            m[-1] = d[-1]
        else:
            m[:] = d[0]
        self.m = m

    def __call__(self, t):
        t = np.asarray(t, float)
        x, y, m = self.x, self.y, self.m
        tc = np.clip(t, x[0], x[-1])
        i = np.clip(np.searchsorted(x, tc) - 1, 0, len(x) - 2)
        h = x[i + 1] - x[i]
        s = (tc - x[i]) / h
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1
        h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2
        h11 = s ** 3 - s ** 2
        return h00 * y[i] + h10 * h * m[i] + h01 * y[i + 1] + h11 * h * m[i + 1]


def const(v):
    return lambda t: np.full_like(np.asarray(t, float), v)


# ---------------------------------------------------------------------------------------------
# scalar helpers
# ---------------------------------------------------------------------------------------------
def hinge(t, e):
    """Smooth ReLU: ~max(t, 0) with rounding width e (C-infinity)."""
    return 0.5 * (t + np.sqrt(t * t + e * e))


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def s5(a, b, x):
    """Quintic smoothstep (C2)."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * t * (t * (t * 6 - 15) + 10)


def bump(x, c, w):
    """C2 compact bump: 1 at c, 0 at |x-c| >= w."""
    t = np.clip(1 - ((x - c) / w) ** 2, 0, 1)
    return t ** 3


def gauss(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def smax(a, b, k):
    """Polynomial smooth max (rounding k)."""
    if k <= 0:
        return np.maximum(a, b)
    h = np.clip(0.5 - 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h + k * h * (1 - h)


def smin(a, b, k):
    return -smax(-a, -b, k)


def rint(a, b, r, p=3.0):
    """Round intersection of two distance fields with corner radius r (superellipse, G2-ish)."""
    r = np.asarray(r, float)
    ua = np.maximum(a + r, 0)
    ub = np.maximum(b + r, 0)
    return (ua ** p + ub ** p) ** (1.0 / p) + np.minimum(-r, np.maximum(a, b))


def runion(a, b, r, p=3.0):
    return -rint(-a, -b, r, p)


# ---------------------------------------------------------------------------------------------
# 2D shapes (return signed distance)
# ---------------------------------------------------------------------------------------------
def sd_circle(px, py, cx, cy, r):
    return np.hypot(px - cx, py - cy) - r


def sd_box(px, py, cx, cy, hx, hy, r=0.0):
    qx = np.abs(px - cx) - hx + r
    qy = np.abs(py - cy) - hy + r
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def sd_polygon(px, py, poly):
    """Signed distance to a closed 2D polygon [(x,y),...] (negative inside)."""
    poly = np.asarray(poly, float)
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    d = np.full(px.shape, np.inf)
    s = np.ones(px.shape)
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i - 1]
        bx, by = poly[i]
        ex, ey = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1)
        dx, dy = wx - ex * t, wy - ey * t
        d = np.minimum(d, dx * dx + dy * dy)
        c1 = py >= ay
        c2 = py < by
        c3 = ex * wy > ey * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s * np.sqrt(d)


def poly_resample_smooth(poly, n_per_edge=8, iters=0):
    """Chaikin-style corner rounding of a closed polygon (for smooth outlines)."""
    p = np.asarray(poly, float)
    for _ in range(iters):
        q = np.roll(p, -1, axis=0)
        p = np.concatenate([(0.75 * p + 0.25 * q)[:, None], (0.25 * p + 0.75 * q)[:, None]], axis=1).reshape(-1, 2)
    return p


def rounded_poly(poly, radii, seg=10):
    """Closed polygon with per-corner fillet radii -> dense point list (for outlines/cutters)."""
    P = np.asarray(poly, float)
    n = len(P)
    if np.isscalar(radii):
        radii = [radii] * n
    out = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        r = radii[i]
        u = a - b
        v = c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u /= lu
        v /= lv
        ang = np.arccos(np.clip(np.dot(u, v), -1, 1))
        if r <= 1e-6 or ang > np.pi - 1e-3:
            out.append(b)
            continue
        t = r / np.tan(ang / 2)
        t = min(t, 0.49 * lu, 0.49 * lv)
        r = t * np.tan(ang / 2)
        p0 = b + u * t
        p1 = b + v * t
        bis = (u + v)
        bis /= np.linalg.norm(bis)
        cen = b + bis * (r / np.sin(ang / 2))
        a0 = np.arctan2(*(p0 - cen)[::-1])
        a1 = np.arctan2(*(p1 - cen)[::-1])
        da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        for k in range(seg + 1):
            ak = a0 + da * k / seg
            out.append(cen + r * np.array([np.cos(ak), np.sin(ak)]))
    return np.array(out)


def resample_closed(pts, step):
    """Resample a closed polyline at ~uniform spacing."""
    P = np.asarray(pts, float)
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    L = np.concatenate([[0], np.cumsum(seg)])
    n = max(8, int(L[-1] / step))
    t = np.linspace(0, L[-1], n, endpoint=False)
    out = np.empty((n, P.shape[1]))
    for k in range(P.shape[1]):
        out[:, k] = np.interp(t, L, Q[:, k])
    return out


def resample_open(pts, step):
    P = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(L[-1] / step) + 1)
    t = np.linspace(0, L[-1], n)
    out = np.empty((n, P.shape[1]))
    for k in range(P.shape[1]):
        out[:, k] = np.interp(t, L, P[:, k])
    return out


def catmull(pts, n_per=8, closed=False):
    """Centripetal-ish uniform Catmull-Rom through control points -> dense polyline."""
    P = np.asarray(pts, float)
    if closed:
        ext = np.vstack([P[-1:], P, P[:2]])
    else:
        ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    nseg = len(P) if closed else len(P) - 1
    for i in range(nseg):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for k in range(n_per):
            t = k / n_per
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(P[-1])
    return np.array(out)


# ---------------------------------------------------------------------------------------------
# gradient helper
# ---------------------------------------------------------------------------------------------
def grad(F, P, eps=2e-5):
    P = np.asarray(P, float)
    g = np.empty_like(P)
    for k in range(3):
        d = np.zeros(3)
        d[k] = eps
        g[:, k] = (F(P + d) - F(P - d)) / (2 * eps)
    return g


def normals(F, P, eps=2e-5):
    g = grad(F, P, eps)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------------------------
# 3D primitives (P: (n,3))
# ---------------------------------------------------------------------------------------------
def sd3_round_box(P, c, half, r):
    q = np.abs(P - np.asarray(c)) - np.asarray(half) + r
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def sd3_capsule(P, a, b, r):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    pa = P - a
    ba = b - a
    h = np.clip((pa @ ba) / np.dot(ba, ba), 0, 1)
    return np.linalg.norm(pa - h[:, None] * ba, axis=1) - r


def sd3_ellipsoid(P, c, rad):
    rad = np.asarray(rad, float)
    q = (P - np.asarray(c)) / rad
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm(q / rad, axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd3_superellipsoid(P, c, rad, e=4.0):
    """Approximate distance to |x/a|^e + |y/b|^e + |z/c|^e = 1 (scaled by min radius)."""
    q = np.abs((P - np.asarray(c)) / np.asarray(rad))
    v = (q ** e).sum(1) ** (1.0 / e)
    return (v - 1.0) * np.min(rad)


def sd3_extrude(d2, z, h):
    """Extrude a 2D distance d2 along an axis coordinate z in [-h, h]."""
    w = np.stack([d2, np.abs(z) - h], 1)
    return np.minimum(np.maximum(w[:, 0], w[:, 1]), 0) + np.linalg.norm(np.maximum(w, 0), axis=1)
