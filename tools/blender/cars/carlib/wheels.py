"""Procedural wheels: tyre (with tread), alloy rim with real spoke geometry, hub, lug nuts,
brake disc, caliper. Wheel-local axes: X forward, Y = axle (outward face towards +Y), Z up,
origin at the wheel centre. Several spoke styles; each car uses its own.
"""
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from .sdf import rounded_poly, sd_polygon, resample_closed
from . import parts as P, bl, materials as M

IN = 0.0254


class WheelSpec:
    def __init__(self, rim_in=18, width_mm=225, aspect=40, rim_w_in=7.5, style='twin5', spokes=5,
                 dish=0.028, disc_r=0.165, caliper='CarCaliper', tread='sport', pcd=0.1143, lugs=5,
                 spoke_w=0.026, twist=0.0, lip=0.016, cap_r=0.03, face_ring=0.022):
        self.R_rim = rim_in * IN / 2
        self.W = width_mm / 1000
        self.R = self.R_rim + width_mm * aspect / 100000
        self.rim_w = rim_w_in * IN
        self.style, self.spokes, self.dish = style, spokes, dish
        self.disc_r, self.caliper, self.tread = disc_r, caliper, tread
        self.pcd, self.lugs, self.spoke_w, self.twist, self.lip, self.cap_r = pcd, lugs, spoke_w, twist, lip, cap_r
        self.face_ring = face_ring


# --------------------------------------------------------------------------------------- tyre
def tyre(spec, n=256):
    W, R, Rr = spec.W, spec.R, spec.R_rim
    hw = W / 2
    sh = 0.024                          # shoulder radius
    side_h = R - Rr
    # profile in (y, r) from the inner bead around the outside to the outer bead
    pts = []
    # sidewall (bulged) inner side
    for t in np.linspace(0, 1, 12):
        r = Rr + 0.004 + t * (R - sh - Rr - 0.004)
        bulge = 0.010 * np.sin(np.pi * t) ** 0.8
        pts.append((-(hw - 0.006) - bulge, r, 'side'))
    for a in np.linspace(np.pi, np.pi / 2, 7)[1:]:
        pts.append((-hw + sh + sh * np.cos(a), R - sh + sh * np.sin(a), 'shoulder'))
    tread_y = np.linspace(-hw + sh, hw - sh, 34)[1:-1]
    for y in tread_y:
        pts.append((y, R - 0.003 * (y / hw) ** 2, 'tread'))
    for a in np.linspace(np.pi / 2, 0, 7)[:-1]:
        pts.append((hw - sh + sh * np.cos(a), R - sh + sh * np.sin(a), 'shoulder'))
    for t in np.linspace(1, 0, 12):
        r = Rr + 0.004 + t * (R - sh - Rr - 0.004)
        bulge = 0.010 * np.sin(np.pi * t) ** 0.8
        pts.append(((hw - 0.006) + bulge, r, 'side'))
    # inner lip towards the rim (closes the tyre visually)
    pts.insert(0, (-(hw - 0.012), Rr - 0.004, 'bead'))
    pts.append(((hw - 0.012), Rr - 0.004, 'bead'))
    m = len(pts)
    ys = np.array([p[0] for p in pts])
    rs = np.array([p[1] for p in pts])
    kind = [p[2] for p in pts]
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # tread pattern: 3 circumferential grooves + angled shoulder slots + centre sipes
    R2 = np.repeat(rs[None, :], n, 0).copy()
    grooves = [-0.055, 0.0, 0.055] if spec.W > 0.2 else [-0.045, 0.045]
    for j in range(m):
        if kind[j] == 'tread':
            y = ys[j]
            for g in grooves:
                if abs(y - g) < 0.0065:
                    R2[:, j] -= 0.008
            if abs(y) > 0.07:
                # shoulder blocks: slots every 8th segment, slanted by y
                k = (np.arange(n) + int(round((abs(y) - 0.07) * 60))) % 9
                R2[k < 2, j] -= 0.006
            elif spec.tread == 'sport' and abs(y) < 0.05 and not any(abs(y - g) < 0.0065 for g in grooves):
                k = (np.arange(n) + int(round(y * 120))) % 12
                R2[k == 0, j] -= 0.003
    V = np.zeros((n * m, 3))
    for i, t in enumerate(th):
        V[i * m:(i + 1) * m, 0] = R2[i] * np.cos(t)
        V[i * m:(i + 1) * m, 2] = R2[i] * np.sin(t)
        V[i * m:(i + 1) * m, 1] = ys
    F = []
    for i in range(n):
        i2 = (i + 1) % n
        for j in range(m - 1):
            F.append([i * m + j, i2 * m + j, i2 * m + j + 1, i * m + j + 1])
    return V, F


# --------------------------------------------------------------------------------- rim barrel
def rim_barrel(spec, n=128):
    Rr, rw, lip = spec.R_rim, spec.rim_w, spec.lip
    # (r, y) profile: outer lip face -> flange -> barrel -> inner flange
    prof = [
        (Rr - 0.020, 0.0), (Rr - 0.006, 0.003), (Rr + 0.004, 0.004), (Rr + lip - 0.004, 0.002),
        (Rr + lip, -0.004), (Rr + lip - 0.003, -0.010), (Rr + 0.002, -0.014), (Rr - 0.004, -0.030),
        (Rr - 0.030, -0.06), (Rr - 0.034, -rw + 0.04), (Rr - 0.004, -rw + 0.012), (Rr + 0.008, -rw),
        (Rr - 0.004, -rw - 0.004), (Rr - 0.04, -rw - 0.006),
    ]
    V, F = P.lathe([(r, y) for r, y in prof], n, 'y')
    return V, F


# ------------------------------------------------------------------------------- spoke face
def _polar_window(t1, t2, r_in, r_out, corner=0.006, n=20):
    rr = np.linspace(r_in, r_out, n)
    e1 = [(r * np.cos(t1(r)), r * np.sin(t1(r))) for r in rr]
    a_out = np.linspace(t1(r_out), t2(r_out), max(3, int(abs(t2(r_out) - t1(r_out)) * r_out / 0.006)))
    arc_o = [(r_out * np.cos(a), r_out * np.sin(a)) for a in a_out[1:-1]]
    e2 = [(r * np.cos(t2(r)), r * np.sin(t2(r))) for r in rr[::-1]]
    a_in = np.linspace(t2(r_in), t1(r_in), max(3, int(abs(t2(r_in) - t1(r_in)) * r_in / 0.006)))
    arc_i = [(r_in * np.cos(a), r_in * np.sin(a)) for a in a_in[1:-1]]
    poly = np.array(e1 + arc_o + e2 + arc_i)
    # simplify corners: round them
    rp = rounded_poly(poly[::2] if len(poly) > 60 else poly, corner, 4)
    return rp


def spoke_windows(spec):
    """Window polygons (2D, wheel plane (x, z)) for each style."""
    s = spec.style
    r_hub = 0.075
    r_out = spec.R_rim - spec.face_ring
    wins = []
    N = spec.spokes
    tw = spec.twist
    if s in ('twin5', 'twin10'):
        w = spec.spoke_w
        for k in range(N):
            c = 2 * np.pi * k / N
            c2 = 2 * np.pi * (k + 1) / N
            # big window between pair k and k+1 (twisted edges)
            gap = 0.012                        # half gap between twins at the rim
            t1 = lambda r, c=c: c + tw * (r - r_hub) + (gap + w) / r
            t2 = lambda r, c2=c2: c2 + tw * (r - r_hub) - (gap + w) / r
            wins.append(_polar_window(t1, t2, r_hub + 0.012, r_out, 0.008))
            # slot between the twins (opens from r=0.11)
            t3 = lambda r, c=c: c + tw * (r - r_hub) - (gap * min(1, (r - 0.10) / 0.06)) / r
            t4 = lambda r, c=c: c + tw * (r - r_hub) + (gap * min(1, (r - 0.10) / 0.06)) / r
            wins.append(_polar_window(t3, t4, 0.112, r_out, 0.003))
    elif s == 'blade10':
        # ten slim straight blades with an aero ring look (EV)
        w = spec.spoke_w
        for k in range(N):
            c = 2 * np.pi * k / N
            c2 = 2 * np.pi * (k + 1) / N
            t1 = lambda r, c=c: c + w / r + tw * (r - r_hub)
            t2 = lambda r, c2=c2: c2 - w / r + tw * (r - r_hub)
            wins.append(_polar_window(t1, t2, r_hub + 0.02, r_out - 0.012, 0.006))
    elif s == 'mesh':
        # cross-spoke mesh: N spokes each splitting into a V, windows between
        w = spec.spoke_w
        for k in range(N):
            c = 2 * np.pi * k / N
            c2 = 2 * np.pi * (k + 1) / N
            t1 = lambda r, c=c: c + w / r
            t2 = lambda r, c2=c2: c2 - w / r
            mid = (c + c2) / 2
            # two windows per gap separated by a cross bar spoke from the rim going inward
            t1b = lambda r, mid=mid: mid - (w * 0.7) / r
            t2b = lambda r, mid=mid: mid + (w * 0.7) / r
            wins.append(_polar_window(t1, t1b, r_hub + 0.04, r_out, 0.004))
            wins.append(_polar_window(t2b, t2, r_hub + 0.04, r_out, 0.004))
    else:  # 'five' / generic N straight wide spokes
        w = spec.spoke_w
        for k in range(N):
            c = 2 * np.pi * k / N
            c2 = 2 * np.pi * (k + 1) / N
            t1 = lambda r, c=c: c + w / r * (0.9 + 0.5 * (r - r_hub) / (r_out - r_hub)) + tw * (r - r_hub)
            t2 = lambda r, c2=c2: c2 - w / r * (0.9 + 0.5 * (r - r_hub) / (r_out - r_hub)) + tw * (r - r_hub)
            wins.append(_polar_window(t1, t2, r_hub + 0.02, r_out, 0.012))
    return wins, r_hub, r_out


def spoke_face(spec, h=0.012):
    """Spoked disc: CDT of annulus minus windows, front face dished, extruded backwards."""
    wins, r_hub, r_out = spoke_windows(spec)
    R_face = spec.R_rim - 0.004
    outer = [(R_face * np.cos(a), R_face * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 160, endpoint=False)]
    loops = [np.array(outer)] + [resample_closed(w, 0.004) for w in wins]
    pts = []
    edges = []
    off = 0
    for lp in loops:
        m = len(lp)
        pts += list(lp)
        edges += [(off + i, off + (i + 1) % m) for i in range(m)]
        off += m
    # interior lattice (keeps triangles small for a smooth dish)
    gx, gz = np.meshgrid(np.arange(-R_face, R_face, h), np.arange(-R_face, R_face, h * 0.866))
    gx = gx + (np.arange(gx.shape[0])[:, None] % 2) * h / 2
    G = np.stack([gx.ravel(), gz.ravel()], 1)
    rG = np.linalg.norm(G, axis=1)
    keep = rG < R_face - h * 0.6
    for w in wins:
        keep &= sd_polygon(G[:, 0], G[:, 1], w) > h * 0.5
    pts += list(G[keep])
    vc, ec, fc, ov, oe, of = delaunay_2d_cdt([Vector(p) for p in pts], edges, [], 0, 1e-9)
    U = np.array([[v.x, v.y] for v in vc])
    T = np.array([f for f in fc if len(f) == 3])
    cen = U[T].mean(1)
    ok = np.linalg.norm(cen, axis=1) < R_face
    for w in wins:
        ok &= sd_polygon(cen[:, 0], cen[:, 1], w) > 0
    T = T[ok]
    inv = {}
    for out_i, origs in enumerate(ov):
        for o_ in origs:
            inv[o_] = out_i
    r = np.linalg.norm(U, axis=1)
    th = np.arctan2(U[:, 1], U[:, 0])
    # dish: hub sits `dish` behind the lip plane, smooth (C2) rise towards the rim
    t = np.clip((r - r_hub) / (r_out - r_hub), 0, 1)
    face_y = -spec.dish * (1 - t * t * (3 - 2 * t)) - 0.004
    # raised spine along each spoke (faceted look)
    N = spec.spokes
    ang = (th - spec.twist * (r - r_hub)) * N / (2 * np.pi)
    d = np.abs(ang - np.round(ang)) * 2 * np.pi / N * r          # arc distance from spoke centre
    face_y += 0.004 * np.clip(1 - d / max(spec.spoke_w * 1.6, 1e-3), 0, 1) * (r > r_hub)
    thick = 0.026
    nU = len(U)
    V = np.zeros((2 * nU, 3))
    V[:nU, 0], V[:nU, 2], V[:nU, 1] = U[:, 0], U[:, 1], face_y
    V[nU:, 0], V[nU:, 2], V[nU:, 1] = U[:, 0], U[:, 1], face_y - thick
    F = []
    for a, b, c in T:
        F.append([a, b, c])
        F.append([nU + c, nU + b, nU + a])
    off = 0
    for li, lp in enumerate(loops):
        m = len(lp)
        idx = [inv[off + i] for i in range(m)]
        off += m
        if li == 0:
            continue                       # outer rim edge hidden under the lip
        for i in range(m):
            a_, b_ = idx[i], idx[(i + 1) % m]
            F.append([a_, b_, nU + b_, nU + a_])
    # orient front faces towards +Y
    Fa = np.array(F[:len(T) * 2:2])
    fn = np.cross(V[Fa[:, 1]] - V[Fa[:, 0]], V[Fa[:, 2]] - V[Fa[:, 0]])
    if np.mean(fn[:, 1]) < 0:
        F = [f[::-1] for f in F]
    return V, F


def hub_parts(spec):
    out = []
    # centre cap (shallow dome, no logo)
    cap = [(0.0, 0.004), (spec.cap_r * 0.6, 0.002), (spec.cap_r, -0.003), (spec.cap_r + 0.002, -0.02)]
    Vc, Fc = P.lathe(cap, 40, 'y')
    Vc[:, 1] += -spec.dish - 0.002
    out.append((Vc, Fc, 'CarRim'))
    # lug nuts (hex, conical seat) on the pcd
    for k in range(spec.lugs):
        a = 2 * np.pi * k / spec.lugs + np.pi / 2
        cx, cz = spec.pcd / 2 * np.cos(a), spec.pcd / 2 * np.sin(a)
        prof = [(0.0, 0.010), (0.006, 0.010), (0.0095, 0.007), (0.0095, -0.006), (0.0115, -0.012)]
        Vn, Fn = P.lathe(prof, 6, 'y')
        Vn[:, 0] += cx
        Vn[:, 2] += cz
        Vn[:, 1] += -spec.dish - 0.008
        out.append((Vn, Fn, 'CarChrome'))
    return out


def brake_disc(spec, n=96):
    r0, r1 = 0.075, spec.disc_r
    prof = [(r0, -0.05), (r1, -0.05), (r1, -0.078), (r0 + 0.03, -0.078), (0.06, -0.035), (0.06, -0.03), (r0, -0.03)]
    V, F = P.lathe(prof, n, 'y')
    V[:, 1] += -spec.dish + 0.0
    return V, F


def caliper(spec, angle_deg=35.0, front=True):
    """Caliper body wrapped over the disc edge (separate, non-rotating part)."""
    r_in, r_out = spec.disc_r - 0.055, spec.disc_r + 0.018
    a0 = np.radians(angle_deg) - 0.45
    a1 = np.radians(angle_deg) + 0.45
    prof = P.rect_profile(0.0, 0.0)
    # build as a thick arc slab: lathe a rectangle (r, y) across a limited angle
    sec = [(r_in, -0.040), (r_out, -0.040), (r_out + 0.004, -0.064), (r_out, -0.092), (r_in, -0.092), (r_in - 0.004, -0.066)]
    V, F = P.lathe(sec + [sec[0]], 20, 'y', a0=a0, a1=a1)
    # caps
    m = len(sec) + 1
    na = 20
    F.append(list(range(m - 1)))
    F.append([(na - 1) * m + j for j in range(m - 1)][::-1])
    V[:, 1] += -spec.dish
    if not front:
        V[:, 0] *= -1
        F = [f[::-1] for f in F]
    return V, F


def build_wheel(name, spec, coll, side=1):
    """Return the wheel object (tyre+rim+spokes+hub+disc) centred at origin, face towards side*Y."""
    parts = []
    Vt, Ft = tyre(spec)
    parts.append((Vt, Ft, 'CarRubber'))
    Vb, Fb = rim_barrel(spec)
    parts.append((Vb, Fb, 'CarRim'))
    Vs, Fs = spoke_face(spec)
    parts.append((Vs, Fs, 'CarRim'))
    parts += hub_parts(spec)
    Vd, Fd = brake_disc(spec)
    parts.append((Vd, Fd, 'CarBrakeDisc'))
    # offset everything so the tyre is centred on the wheel origin (rim face sits outboard)
    mats = []
    for p in parts:
        if p[2] not in mats:
            mats.append(p[2])
    V, F, FM = [], [], []
    off = 0
    for v, f, m in parts:
        v = np.asarray(v, float).copy()
        if m != 'CarRubber':
            v[:, 1] += spec.W / 2 - 0.005           # rim face ~flush with the tyre sidewall
        V.append(v)
        F += [[i + off for i in face] for face in f]
        FM += [mats.index(m)] * len(f)
        off += len(v)
    V = np.vstack(V)
    if side < 0:
        V[:, 1] *= -1
        F = [f[::-1] for f in F]
    o = bl.mesh_from(name, V, F, coll, mats=[M.get(m) for m in mats], face_mat=FM)
    bl.auto_smooth(o, 32)
    return o


def build_caliper(name, spec, coll, side=1, front=True):
    V, F = caliper(spec, 145.0, front=True)
    V = np.asarray(V, float)
    V[:, 1] += spec.W / 2 - 0.005
    if not front:
        V[:, 0] *= -1
        F = [f[::-1] for f in F]
    if side < 0:
        V[:, 1] *= -1
        F = [f[::-1] for f in F]
    o = bl.mesh_from(name, V, F, coll, mats=[M.get(spec.caliper)])
    bl.auto_smooth(o, 40)
    return o
