"""Simple dark interior seen through the glass (door cards, floor, bulkhead, headliner, seats, dash,
console, steering wheel) and windscreen wipers. Everything is CarInterior / CarTrim.

A car module describes its cabin with a CABIN dict:
    x0, x1      front (dash) / rear (bulkhead) limits of the tub
    floor       floor height
    belt        door-card top: a number or None (then the lower edge of DLO_FRAME, minus `belt_drop`)
    seats       [(x_hip, y, z_cushion_top, kind)]  kind: 'bucket' | 'seat' | 'bench' (y ignored)
    dash        (x_rear_face, z_top)
    drive       +1 left-hand drive (driver at +Y), -1 right-hand drive
    head        (x_front, x_rear, half_width) headliner patch, or None
    shelf       (x_from, z) parcel shelf back to x1, or None
Furniture is clipped 3 cm inside the body field so nothing pokes through the shell.
"""
import numpy as np
from . import bl, parts as P
from .sdf import smin, smax, sd3_capsule
from .surf import raycast, ray_dirs, side_chart, top_chart


def rbox(Pt, c, half, r, tilt=0.0):
    """Rounded box; `tilt` leans its +Z axis back towards -X (radians)."""
    Q = Pt - np.asarray(c, float)
    ca, sa = np.cos(tilt), np.sin(tilt)
    lx = ca * Q[:, 0] + sa * Q[:, 2]
    lz = -sa * Q[:, 0] + ca * Q[:, 2]
    q = np.abs(np.stack([lx, Q[:, 1], lz], 1)) - (np.asarray(half, float) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def torus(Pt, c, n, R, r):
    Q = Pt - np.asarray(c, float)
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = Q @ n
    rad = np.linalg.norm(Q - a[:, None] * n, axis=1)
    return np.hypot(rad - R, a) - r


def seat_field(xh, y, zc, floor, kind='seat'):
    w = 0.25 if kind != 'bench' else 0.66
    back_h = {'bucket': 0.66, 'seat': 0.60, 'bench': 0.52}[kind]
    t = 0.32 if kind != 'bench' else 0.38
    u = np.array([-np.sin(t), 0, np.cos(t)])
    hip = np.array([xh, y, zc])
    fs = []
    fs.append(lambda Q: rbox(Q, (xh + 0.21, y, zc - 0.055), (0.25, w, 0.06), 0.045, tilt=-0.08))
    if zc - 0.12 > floor + 0.03:
        hb = (zc - 0.12 - floor) / 2
        fs.append(lambda Q: rbox(Q, (xh + 0.18, y, floor + hb), (0.19, w - 0.05, hb + 0.01), 0.02))
    bc = hip + np.array([-0.05, 0, -0.01]) + u * back_h / 2
    fs.append(lambda Q: rbox(Q, bc, (0.065, w, back_h / 2), 0.05, tilt=t))
    if kind == 'bucket':
        for s in (1, -1):
            bb = bc + np.array([0.035, s * (w - 0.04), -0.06])
            fs.append(lambda Q, bb=bb: rbox(Q, bb, (0.085, 0.05, back_h * 0.36), 0.04, tilt=t))
            cb = (xh + 0.20, y + s * (w - 0.04), zc - 0.03)
            fs.append(lambda Q, cb=cb: rbox(Q, cb, (0.22, 0.05, 0.06), 0.04, tilt=-0.08))
    heads = [0.0] if kind != 'bench' else [-0.40, 0.40]
    for dy in heads:
        hc = hip + np.array([-0.06, dy, 0]) + u * (back_h + 0.10)
        fs.append(lambda Q, hc=hc: rbox(Q, hc, (0.05, 0.13, 0.09), 0.045, tilt=t))

    def f(Q):
        d = fs[0](Q)
        for g in fs[1:]:
            d = smin(d, g(Q), 0.012)
        return d
    return f


def furniture_field(F, c):
    floor = c['floor']
    xd, zt = c['dash']
    drive = c.get('drive', 1)
    hw = c.get('dash_hw', 0.78)
    fs = []
    front = [s for s in c['seats'] if s[3] != 'bench']
    for (xh, y, zc, kind) in c['seats']:
        fs.append(seat_field(xh, y if kind != 'bench' else 0.0, zc, floor, kind))
    # dash: main slab, a hood over the instruments, a centre stack running down to the console
    fs.append(lambda Q: rbox(Q, (xd + 0.20, 0, zt - 0.14), (0.24, hw, 0.14), 0.07, tilt=0.15))
    yd = drive * (abs(front[0][1]) if front else 0.37)
    fs.append(lambda Q: rbox(Q, (xd + 0.06, yd, zt + 0.015), (0.09, 0.17, 0.045), 0.035))
    if front:
        xh, _, zc, _ = front[0]
        fs.append(lambda Q: rbox(Q, ((xh + 0.25 + xd) / 2, 0, floor + 0.12), ((xd - xh - 0.25) / 2 + 0.1, 0.10, 0.13), 0.04))
        fs.append(lambda Q: rbox(Q, (xd + 0.02, 0, (zt + floor + 0.2) / 2), (0.10, 0.12, (zt - floor - 0.2) / 2), 0.04,
                                 tilt=0.35))
        # steering wheel on a column into the dash
        wc = np.array([xd - 0.06, yd, zt - 0.06])
        n = np.array([-0.88, 0, 0.47])
        R = 0.18
        side = np.array([0, 1.0, 0])
        fs.append(lambda Q: torus(Q, wc, n, R, 0.016))
        fs.append(lambda Q: sd3_capsule(Q, wc, wc - n * 0.30, 0.032))
        fs.append(lambda Q: sd3_capsule(Q, wc - side * R * 0.97, wc + side * R * 0.97, 0.011))
        fs.append(lambda Q: sd3_capsule(Q, wc, wc - np.cross(n, side) * R * 0.95, 0.012))
        fs.append(lambda Q: rbox(Q, wc - n * 0.01, (0.05, 0.06, 0.05), 0.03))

    def f(Q):
        d = fs[0](Q)
        for g in fs[1:]:
            d = np.minimum(d, g(Q))
        return smax(d, F(Q) + 0.03, 0.01)
    return f


def _grid_mesh(Pg, flip=False):
    """Quad grid faces for an (nu, nv, 3) point array."""
    nu, nv = Pg.shape[:2]
    idx = np.arange(nu * nv).reshape(nu, nv)
    Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    if flip:
        Q = Q[:, ::-1]
    return Pg.reshape(-1, 3), Q


def belt_from_frame(frame, drop=0.0):
    fr = np.asarray(frame, float)

    def belt(x):
        x = np.atleast_1d(x)
        out = np.full(len(x), np.nan)
        for i in range(len(fr)):
            a, b = fr[i], fr[(i + 1) % len(fr)]
            lo, hi = min(a[0], b[0]), max(a[0], b[0])
            m = (x >= lo) & (x <= hi) & (hi > lo)
            z = a[1] + (x - a[0]) / np.where(b[0] != a[0], b[0] - a[0], 1) * (b[1] - a[1])
            out = np.where(m, np.fmin(out, z), out)
        xs = np.where(~np.isnan(out))[0]
        if len(xs):
            out = np.interp(x, x[xs], out[xs])
        return out - drop
    return belt


def build_cabin(F, coll, car, c, dlo_frame=None, h=0.012):
    objs = []
    x0, x1, floor = c['x0'], c['x1'], c['floor']
    if c.get('belt') is not None:
        belt = (lambda x: np.full(np.shape(np.atleast_1d(x)), c['belt'], float))
    else:
        belt = belt_from_frame(dlo_frame, c.get('belt_drop', 0.01))
    nx = max(int((x0 - x1) / 0.06), 8)
    xs = np.linspace(x0, x1, nx)
    nz = 10
    rows = {}
    for s in (1, -1):
        ch = side_chart(s)
        G = np.stack([np.repeat(xs, nz), np.concatenate([np.linspace(floor, b, nz) for b in belt(xs)])], 1)
        S, _, ok = raycast(F, ch, G)
        S = S + ray_dirs(ch, G) * c.get('card_in', 0.035)
        Pg = S.reshape(nx, nz, 3).copy()
        okg = ok.reshape(nx, nz)
        # rays above the body's side silhouette miss: reuse the highest hit of the column
        for i in range(nx):
            last = None
            for j in range(nz):
                if okg[i, j]:
                    last = Pg[i, j].copy()
                elif last is not None:
                    Pg[i, j] = (last[0], last[1], G[i * nz + j, 1])
                else:
                    Pg[i, j] = (G[i * nz + j, 0], s * 0.70, G[i * nz + j, 1])
        rows[s] = Pg
        V, Q = _grid_mesh(Pg, flip=(s < 0))
        objs.append(bl.mesh_from_np(f'{car}_doorcard_{"L" if s > 0 else "R"}', V, Q, coll,
                                    mats=[P.M.get('CarInterior')]))
    # floor and rear bulkhead between the cards
    L, R = rows[1], rows[-1]
    fl = np.stack([L[:, 0], R[:, 0]], 1)
    fl[:, :, 2] = floor
    V, Q = _grid_mesh(fl, flip=True)
    objs.append(bl.mesh_from_np(f'{car}_floor', V, Q, coll, mats=[P.M.get('CarInterior')]))
    bh = np.stack([L[-1], R[-1]], 1)
    V, Q = _grid_mesh(bh, flip=False)
    objs.append(bl.mesh_from_np(f'{car}_bulkhead', V, Q, coll, mats=[P.M.get('CarInterior')]))
    if c.get('shelf'):
        xa, zs = c['shelf']
        k = xs <= xa
        if k.sum() >= 2:
            sh = np.stack([L[k, -1], R[k, -1]], 1).copy()
            sh[:, :, 2] = zs
            V, Q = _grid_mesh(sh, flip=False)
            objs.append(bl.mesh_from_np(f'{car}_shelf', V, Q, coll, mats=[P.M.get('CarInterior')]))
    if c.get('head'):
        ha, hb, hw = c['head']
        hx = np.linspace(ha, hb, max(int((ha - hb) / 0.08), 4))
        hy = np.linspace(-hw, hw, 12)
        G = np.stack(np.meshgrid(hx, hy, indexing='ij'), -1).reshape(-1, 2)
        S, _, ok = raycast(F, top_chart(), G)
        S = S + ray_dirs(top_chart(), G) * 0.03
        S[~ok, 2] = np.median(S[ok, 2]) if ok.any() else 1.0
        V, Q = _grid_mesh(S.reshape(len(hx), len(hy), 3), flip=True)
        objs.append(bl.mesh_from_np(f'{car}_headliner', V, Q, coll, mats=[P.M.get('CarInterior')]))
    wants = {'doorcard_L': (0, -1, 0), 'doorcard_R': (0, 1, 0), 'floor': (0, 0, 1), 'bulkhead': (1, 0, 0),
             'shelf': (0, 0, 1), 'headliner': (0, 0, -1)}
    for o in objs:
        _orient(o, wants[bl.base(o.name)[len(car) + 1:]])
        bl.auto_smooth(o, 50)
    ff = furniture_field(F, c)
    lo = (x1 - 0.05, -1.0, floor - 0.02)
    hi = (x0 + 0.55, 1.0, max(c['dash'][1] + 0.12, max(s[2] for s in c['seats']) + 0.85))
    objs.append(P.implicit_part(f'{car}_furniture', ff, (lo, hi), h, coll, 'CarInterior', h0=0.05))
    return objs


def _orient(o, want):
    """Flip the whole panel if its mean face normal points away from `want`."""
    me = o.data
    n = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get('normal', n)
    if (n.reshape(-1, 3).mean(0) @ np.asarray(want, float)) < 0:
        me.flip_normals()
    me.update()


# ------------------------------------------------------------------------------------- wipers
def build_wipers(F, coll, car, ws_frame, pivots=((0.40, 0.56), (-0.16, 0.54)), up=0.42, park=0.045, lift=0.012):
    """Two parked wipers along the base of the windscreen. ws_frame is the half outline in the top
    chart (x, y) starting at the centre-line bottom edge; pivots are (y_pivot, blade_length)."""
    fr = np.asarray(ws_frame, float)
    k = int(np.argmax(fr[:, 1]))
    edge = fr[:k + 1]
    order = np.argsort(edge[:, 1])
    ex, ey = edge[order, 0], edge[order, 1]
    x_edge = lambda y: np.interp(np.abs(y), ey, ex)
    tch = top_chart()
    objs = []
    for i, (yp, ln) in enumerate(pivots):
        ys = np.linspace(yp, yp - ln, 24)
        xs = x_edge(ys) - park - 0.012 * np.linspace(0, 1, len(ys))
        S, _, ok = raycast(F, tch, np.stack([xs, ys], 1))
        Nn = P.fnormals(F, S)
        path = S + Nn * lift
        V, Fc = P.sweep(path, P.rect_profile(0.014, 0.012, 0.003), up=Nn)
        objs.append(P.mesh(f'{car}_wiper{i}', V, Fc, coll, 'CarTrim', angle=40))
        # arm: from the pivot (on the cowl) to the blade middle, slightly raised
        Sp, _, _ = raycast(F, tch, np.array([[x_edge(yp) + 0.03, yp]]))
        mid = path[len(path) // 2]
        arm = np.linspace(Sp[0] + np.array([0, 0, 0.012]), mid + Nn[len(path) // 2] * 0.012, 12)
        arm[:, 2] += np.sin(np.linspace(0, np.pi, 12)) * 0.01
        V, Fc = P.sweep(arm, P.rect_profile(0.010, 0.007, 0.002), up=(0, 0, 1))
        objs.append(P.mesh(f'{car}_wiperarm{i}', V, Fc, coll, 'CarTrim', angle=40))
        V, Fc = P.lathe([(0.0, 0.0), (0.016, 0.0), (0.016, 0.014), (0.0, 0.018)], 16, 'z')
        V = V + Sp[0]
        objs.append(P.mesh(f'{car}_wiperpivot{i}', V, Fc, coll, 'CarTrim', angle=40))
    return objs
