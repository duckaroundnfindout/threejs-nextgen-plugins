"""
Spectators for the Midnight Meet crowd -> apps/demo/public/props/person_<name>.glb

Stylised but proportioned low-poly people (~6-9k triangles): sculpted heads (jaw, brow, nose, ears,
eyes, brows) with styled hair shells (crop, long, ponytail, bun), hoods, caps and beanies; lofted
garments (hoodie, bomber, puffer, overcoat, trench, parka) over trousers, modelled hands and shoes;
smooth-skinned to a 21-bone armature. Clips are posed with two-bone IK (planted feet, hands placed
in pockets, on a phone, holding an umbrella) so idles shift weight without feet sliding:
Idle, IdleLook, Walking, Running, Phone, Photo, Talk, Point, Crouch, Wave.
A `prop.R` bone in the right hand carries the phone; it is scaled to zero outside Phone / Photo.
Horde bakes the clips into its bone texture; `Jacket` is the per-agent tint target.
Facing +Z (three.js), feet on y = 0.

Background Blender only (see build.py): armature edit mode and the exporter need a real context.
"""
import math
import os
import random

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from proplib import Builder, material, PREFIX

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'apps', 'demo', 'public', 'props'))
PI = math.pi
FPS = 30
V = Vector


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ss(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0)) if e1 != e0 else (1.0 if x >= e0 else 0.0)
    return t * t * (3 - 2 * t)


def gauss(x, m, s):
    return math.exp(-((x - m) / s) ** 2)


def t2b(v):
    """three (x, y, z) -> blender (x, -z, y)"""
    return Vector((v[0], -v[2], v[1]))


# ============================================================================ skeleton
def skeleton(look):
    f = look.get('female', False)
    sx = 0.172 if f else 0.19
    hx = 0.092 if f else 0.09
    B = {
        'hips': ((0, 0.95, 0), (0, 1.08, 0), None),
        'spine': ((0, 1.08, 0), (0, 1.26, 0), 'hips'),
        'chest': ((0, 1.26, 0), (0, 1.45, 0), 'spine'),
        'neck': ((0, 1.46, -0.012), (0, 1.565, 0.0), 'chest'),
        'head': ((0, 1.565, 0.0), (0, 1.76, 0.0), 'neck'),
    }
    for side, s in (('L', 1), ('R', -1)):
        B[f'shoulder.{side}'] = ((s * 0.03, 1.40, -0.012), (s * (sx - 0.015), 1.415, -0.018), 'chest')
        B[f'upperarm.{side}'] = ((s * sx, 1.405, -0.018), (s * (sx + 0.025), 1.135, -0.03), f'shoulder.{side}')
        B[f'forearm.{side}'] = ((s * (sx + 0.025), 1.135, -0.03), (s * (sx + 0.045), 0.895, -0.005), f'upperarm.{side}')
        B[f'hand.{side}'] = ((s * (sx + 0.045), 0.895, -0.005), (s * (sx + 0.05), 0.80, 0.0), f'forearm.{side}')
        B[f'thigh.{side}'] = ((s * hx, 0.925, 0), (s * (hx - (0.006 if f else 0.0)), 0.505, 0.008), 'hips')
        B[f'shin.{side}'] = ((s * (hx - (0.006 if f else 0.0)), 0.505, 0.008), (s * 0.092, 0.09, -0.012), f'thigh.{side}')
        B[f'foot.{side}'] = ((s * 0.092, 0.09, -0.012), (s * 0.094, 0.03, 0.13), f'shin.{side}')
    B['prop.R'] = (B['hand.R'][0], (B['hand.R'][0][0], B['hand.R'][0][1] - 0.06, B['hand.R'][0][2]), 'hand.R')
    return B


# ============================================================================ builder with skin weights
class PartBuilder(Builder):
    def __init__(self, name):
        super().__init__(name)
        self.wf = lambda p: {'hips': 1.0}
        self.weights = []

    def rigid(self, bone):
        self.wf = lambda p, b=bone: {b: 1.0}

    def add(self, verts, faces, mat, pos=(0, 0, 0), rot=None, uvs=None):
        n0 = len(self.verts)
        super().add(verts, faces, mat, pos, rot, uvs)
        for v in self.verts[n0:]:
            self.weights.append(self.wf(v))


def chain_weights(bones, joints, dirs, widths):
    """Weights along a bone chain: bones[i+1] takes over from bones[i] across joints[i] (signed
    distance along dirs[i], blended over +-widths[i])."""
    J = [V(j) for j in joints]
    D = [V(d).normalized() for d in dirs]

    def f(p):
        w = {bones[0]: 1.0}
        for i in range(len(J)):
            t = ss(-widths[i], widths[i], (p - J[i]).dot(D[i]))
            for k in w:
                w[k] *= (1 - t)
            w[bones[i + 1]] = w.get(bones[i + 1], 0.0) + t
        return w
    return f


def torso_weights(B):
    base = chain_weights(['hips', 'spine', 'chest', 'neck'], [(0, 1.08, 0), (0, 1.25, 0), (0, 1.475, 0)],
                         [(0, 1, 0)] * 3, [0.05, 0.06, 0.025])
    sx = B['upperarm.L'][0][0]

    def f(p):
        w = base(p)
        side = 'L' if p.x > 0 else 'R'
        ws = 0.8 * ss(sx - 0.1, sx - 0.02, abs(p.x)) * ss(1.27, 1.38, p.y)
        if ws > 0:
            for k in w:
                w[k] *= 1 - ws
            w[f'shoulder.{side}'] = ws
        return w
    return f


def leg_weights(B, side, skirt=False):
    th, sh, ft = B[f'thigh.{side}'], B[f'shin.{side}'], B[f'foot.{side}']
    chain = chain_weights(['hips', f'thigh.{side}', f'shin.{side}', f'foot.{side}'],
                          [(th[0][0], 0.88, 0), sh[0], ft[0]], [(0, -1, 0)] * 3, [0.06, 0.045, 0.02])
    if not skirt:
        return chain

    def f(p):
        k = 0.85 * ss(0.98, 0.55, p.y) * ss(0.0, 0.08, abs(p.x))
        return {'hips': 1 - k, f'thigh.{side}': k}
    return f


def arm_weights(B, side):
    sh, ua, fa, ha = (B[f'{n}.{side}'] for n in ('shoulder', 'upperarm', 'forearm', 'hand'))
    d1 = V(ua[1]) - V(ua[0])
    d2 = V(fa[1]) - V(fa[0])
    return chain_weights(['shoulder.' + side, 'upperarm.' + side, 'forearm.' + side, 'hand.' + side],
                         [ua[0], fa[0], ha[0]], [d1, d1 + d2, d2], [0.035, 0.035, 0.015])


def head_weights():
    return chain_weights(['chest', 'neck', 'head'], [(0, 1.475, 0), (0, 1.56, 0)], [(0, 1, 0)] * 2, [0.02, 0.03])


# ============================================================================ geometry
def sepow(c, p):
    return math.copysign(abs(c) ** (2.0 / p), c)


def ring(c, u, v, ru, rvf, rvb, n, p=2.0):
    out = []
    for i in range(n):
        a = 2 * PI * i / n
        ca, sa = math.cos(a), math.sin(a)
        out.append(c + u * (ru * sepow(ca, p)) + v * ((rvf if sa > 0 else rvb) * sepow(sa, p)))
    return out


def loft(b, rings, mat, n=16, p=2.0, cap0=True, cap1=True):
    """rings: [(centre, u, v, ru, rv_front, rv_back)]; quads between consecutive rings, fan caps."""
    verts, faces = [], []
    for (c, u, v, ru, rf, rb) in rings:
        verts += ring(V(c), V(u), V(v), ru, rf, rb, n, p)
    m = len(rings)
    for k in range(m - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i])
    if cap0:
        verts.append(V(rings[0][0]))
        ci = len(verts) - 1
        for i in range(n):
            faces.append([ci, (i + 1) % n, i])
    if cap1:
        verts.append(V(rings[-1][0]))
        ci = len(verts) - 1
        for i in range(n):
            faces.append([ci, (m - 1) * n + i, (m - 1) * n + (i + 1) % n])
    b.add([tuple(x) for x in verts], faces, mat)


def frame(t, fwd=V((0, 0, 1))):
    u = fwd.cross(t)
    if u.length < 1e-6:
        u = V((1, 0, 0))
    u.normalize()
    return u, t.cross(u).normalized()


def limb_loft(b, pts, radii, mat, n=12, p=2.0, cap0=True, cap1=True, fwd=V((0, 0, 1)), flip_u=False):
    """Loft along a polyline: radii entries are r or (ru, rv_front, rv_back)."""
    P = [V(x) for x in pts]
    rings = []
    for i, c in enumerate(P):
        t = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized()
        u, v = frame(t, fwd)
        if flip_u:
            u = -u
        r = radii[i]
        ru, rf, rb = (r, r, r) if isinstance(r, (int, float)) else r
        rings.append((c, u, v, ru, rf, rb))
    loft(b, rings, mat, n, p, cap0, cap1)


def torso_loft(b, rows, mat, n=20, p=2.3, cap0=False, cap1=False, expand=0.0, xo=0.0):
    """rows: [(y, half width, front depth, back depth, z offset)] bottom to top."""
    rings = [((xo, y, z), (1, 0, 0), (0, 0, 1), hw + expand, df + expand, db + expand) for (y, hw, df, db, z) in rows]
    loft(b, rings, mat, n, p, cap0, cap1)


def interp_rows(rows, y):
    """Linear interpolation of a torso profile at height y."""
    if y <= rows[0][0]:
        return rows[0]
    for a, c in zip(rows, rows[1:]):
        if a[0] <= y <= c[0]:
            t = (y - a[0]) / (c[0] - a[0])
            return tuple(a[k] + (c[k] - a[k]) * t for k in range(5))
    return rows[-1]


def grid_sphere(b, fn, mat, nlat=18, nlon=28, mask=None, reverse=False):
    """Lat-long sphere through fn(direction) -> position; `mask(dir)` > 0 keeps a face."""
    verts, dirs = [], []
    for i in range(nlat + 1):
        la = PI / 2 - PI * i / nlat
        for j in range(nlon):
            lo = 2 * PI * j / nlon
            d = V((math.cos(la) * math.sin(lo), math.sin(la), math.cos(la) * math.cos(lo)))
            dirs.append(d)
            verts.append(fn(d))
    faces = []
    for i in range(nlat):
        for j in range(nlon):
            k = (j + 1) % nlon
            q = [i * nlon + j, (i + 1) * nlon + j, (i + 1) * nlon + k, i * nlon + k]
            if mask is not None and max(mask(dirs[x]) for x in q) <= 0.0:
                continue
            faces.append(list(reversed(q)) if reverse else q)
    used = sorted({x for f in faces for x in f})
    remap = {o: n for n, o in enumerate(used)}
    b.add([tuple(verts[o]) for o in used], [[remap[x] for x in f] for f in faces], mat)


# ---------------------------------------------------------------------------- head
HEAD_R = V((0.077, 0.097, 0.093))


def head_shape(d, k=1.0):
    x, y, z = d
    p = V((x * HEAD_R.x, y * HEAD_R.y, z * HEAD_R.z))
    lo = ss(0.05, -0.95, y)
    p.x *= 1 - 0.30 * lo                                   # jaw tapers
    if z < 0:
        p.z *= 1 - 0.38 * lo                               # back of the skull tucks into the neck
        p.z *= 1 + 0.06 * ss(0.0, 0.6, y) * ss(1.0, 0.4, y)  # occiput
    p.y -= 0.012 * lo
    fr = max(z, 0.0)
    p.z += 0.010 * gauss(y, -0.8, 0.28) * fr ** 2          # chin
    p.z -= 0.012 * gauss(abs(x), 0.36, 0.14) * gauss(y, 0.12, 0.13) * fr ** 2   # eye sockets
    p.z += 0.007 * gauss(y, 0.27, 0.10) * gauss(x, 0, 0.5) * fr ** 2            # brow ridge
    p.x += math.copysign(0.005, x) * gauss(y, -0.05, 0.2) * gauss(z, 0.55, 0.3)  # cheekbones
    p.z -= 0.004 * gauss(x, 0, 0.3) * gauss(y, -0.45, 0.07) * fr ** 4           # mouth line
    return p * k


def hairline(d, style):
    """Height (direction y) of the hairline at this azimuth."""
    az = math.atan2(d.x, d.z)
    phi = abs(az)                                          # 0 front, pi back
    wob = 0.035 * math.sin(9 * az + 0.7) + 0.02 * math.sin(17 * az + 2.1)
    pts = style.get('line', [(0.0, 0.50), (0.55, 0.40), (1.25, 0.24), (1.6, 0.20), (2.1, -0.1), (PI, -0.45)])
    for (a0, h0), (a1, h1) in zip(pts, pts[1:]):
        if a0 <= phi <= a1:
            return h0 + (h1 - h0) * (phi - a0) / (a1 - a0) + wob
    return pts[-1][1] + wob


def build_head(b, look, B):
    """Head, face, ears and hair, rigid on `head` (the jaw blends into the neck)."""
    k = 0.95 if look.get('female') else 1.0
    hc = V((0, 1.655 if not look.get('female') else 1.652, 0.012))
    S, H = 'Skin', 'Hair'
    b.rigid('head')
    with b.at(tuple(hc)):
        grid_sphere(b, lambda d: head_shape(d, k), S, 18, 30)
        # nose: bridge, tip, wings
        zs = head_shape(V((0, -0.08, 1)).normalized(), k).z
        T, P_ = (0, 0.018 * k, zs - 0.004), (0, -0.026 * k, zs + 0.018 * k)
        Bt, WL, WR, K = (0, -0.036 * k, zs + 0.004), (0.014 * k, -0.031 * k, zs - 0.001), (-0.014 * k, -0.031 * k, zs - 0.001), (0, -0.012, zs - 0.02)
        nv = [T, P_, Bt, WL, WR, K]
        b.add(nv, [[0, 3, 1], [0, 1, 4], [1, 3, 2], [1, 2, 4], [3, 5, 2], [4, 2, 5], [0, 5, 3], [0, 4, 5]], S)
        # ears
        for s in (1, -1):
            b.sphere(0.03 * k, (s * 0.075 * k, -0.008 * k, -0.006), S, sub=1, scale=(0.32, 1.0, 0.62), rot=(0, s * 0.35, 0))
        # eyes and brows
        for s in (1, -1):
            e = head_shape(V((s * 0.36, 0.11, 0.93)).normalized(), k)
            b.sphere(0.0125 * k, tuple(e + V((0, 0, -0.0045))), 'Eye', sub=2, scale=(1.1, 0.78, 0.62))
            br = head_shape(V((s * 0.36, 0.27, 0.9)).normalized(), k)
            b.box((0.032 * k, 0.0065, 0.009), tuple(br + V((0, 0, 0.001))), H, rot=(0.15, -s * 0.25, s * -0.12), bevel=0.0025)
        m = head_shape(V((0, -0.45, 1)).normalized(), k)
        b.box((0.03 * k, 0.0055, 0.008), tuple(m + V((0, 0, -0.001))), 'Lips', bevel=0.0025)
        build_hair(b, look, k)
        if look.get('beard'):
            def beard(d):
                fr = max(d.z, 0.0)
                thr = -0.5 * fr - 0.12 * (1 - fr)
                return ss(thr + 0.02, thr - 0.1, d.y) * ss(-0.5, -0.15, d.z)
            grid_sphere(b, lambda d: head_shape(d, k) + d * (0.009 * beard(d) - 0.002), H, 22, 30,
                        mask=lambda d: beard(d) - 0.05)
            mo = head_shape(V((0, -0.36, 1)).normalized(), k)
            b.box((0.045 * k, 0.009, 0.012), tuple(mo + V((0, 0, -0.002))), H, rot=(0.25, 0, 0), bevel=0.004)


def build_hair(b, look, k):
    style = look.get('hair_style', 'short')
    H = 'Hair'
    if style == 'none':
        return
    rnd = random.Random(hash(style) & 0xffff)
    thick = {'short': 0.011, 'crop': 0.005, 'long': 0.012, 'ponytail': 0.007, 'bun': 0.008, 'balding': 0.008}[style]
    line = {'balding': [(0.0, 0.55), (0.55, 0.45), (1.25, 0.26), (1.6, 0.18), (2.1, -0.1), (PI, -0.4)],
            'long': [(0.0, 0.52), (0.4, 0.45), (1.0, 0.1), (1.5, -0.2), (PI, -0.4)]}.get(style)
    st = {'line': line} if line else {}
    jit = {}

    def mask(d):
        m = ss(-0.07, 0.05, d.y - hairline(d, st))
        if style == 'balding':   # bare crown, hair round the sides and back
            m *= 1 - ss(0.5, 0.62, d.y + 0.35 * max(d.z, 0) - 0.15 * max(-d.z, 0))
        return m

    def shell(d):
        m = mask(d)
        key = (round(d.x, 3), round(d.y, 3), round(d.z, 3))
        if key not in jit:
            jit[key] = rnd.random()
        az = math.atan2(d.x, d.z)
        vol = thick * (1 + 0.9 * ss(0.2, 0.9, d.y) + 0.5 * jit[key] + 0.35 * math.sin(7 * az) * ss(0.3, 0.8, d.y))
        if style == 'short':   # side-swept fringe
            vol += 0.012 * gauss(d.x, -0.25, 0.35) * gauss(d.y, 0.62, 0.2) * max(d.z, 0)
        if style == 'long':
            vol *= 1 + 0.6 * ss(0.3, -0.4, d.y)
        return head_shape(d, k) + d * (vol * m - 0.004 * (1 - m))
    grid_sphere(b, shell, H, 18, 30, mask=lambda d: mask(d) - 0.01)
    if style == 'long':
        # curtain from the crown down over the shoulders, open at the face
        rows, cols = 9, 15
        verts, faces = [], []
        for i in range(rows):
            y = 0.02 - 0.34 * i / (rows - 1)
            for j in range(cols):
                a = -2.05 + 4.1 * j / (cols - 1)              # azimuth, 0 = back
                flare = ss(-0.05, -0.32, y)
                rx, rz = 0.088 + 0.045 * flare, 0.098 + 0.03 * flare
                verts.append((math.sin(a) * rx * k, y * k, (-math.cos(a) * rz - 0.012) * k))
        n0 = len(verts)
        for (x, y, z) in list(verts):
            d = V((x, 0, z))
            d = d.normalized() if d.length > 1e-6 else V((0, 0, -1))
            verts.append(tuple(V((x, y, z)) - d * 0.014))
        for i in range(rows - 1):
            for j in range(cols - 1):
                q = [i * cols + j, i * cols + j + 1, (i + 1) * cols + j + 1, (i + 1) * cols + j]
                faces.append(q)
                faces.append([x + n0 for x in reversed(q)])
        for j in range(cols - 1):                           # bottom edge
            a, c = (rows - 1) * cols + j, (rows - 1) * cols + j + 1
            faces.append([a, c, c + n0, a + n0])
        for i in range(rows - 1):                           # front edges
            for j in (0, cols - 1):
                a, c = i * cols + j, (i + 1) * cols + j
                faces.append([a, c, c + n0, a + n0])
        b.add(verts, faces, H)
    elif style == 'ponytail':
        b.torus(0.016, 0.006, (0, 0.035 * k, -0.098 * k), 'Accent', seg=10, rseg=5, rot=(PI / 2 - 0.5, 0, 0))
        pts = [(0, 0.04 * k, -0.10 * k), (0, 0.0, -0.125 * k), (0, -0.07, -0.13 * k), (0, -0.16, -0.115 * k)]
        rad = [0.022, 0.026, 0.02, 0.008]
        limb_loft(b, pts, rad, H, n=8)
    elif style == 'bun':
        b.sphere(0.042 * k, (0, 0.085 * k, -0.07 * k), H, sub=2, scale=(1, 0.85, 0.95), jitter=0.12, seed=4)


def build_headwear(b, look):
    k = 0.95 if look.get('female') else 1.0
    hc = V((0, 1.655, 0.012))
    hw = look.get('headwear')
    if hw is None:
        return
    with b.at(tuple(hc)):
        if hw == 'cap':
            b.rigid('head')
            crown = lambda d: ss(0.18, 0.32, d.y + 0.25 * d.z * 0.3)
            grid_sphere(b, lambda d: head_shape(d, k) * 1.0 + d * (0.016 * crown(d) - 0.004), 'Accent', 14, 24,
                        mask=lambda d: crown(d) - 0.02)
            b.sphere(0.006, (0, 0.112 * k, 0.0), 'Accent', sub=1)
            # brim (worn forward, slightly curved)
            verts, faces = [], []
            for i in range(7):
                a = -0.9 + 1.8 * i / 6
                for r in (0.06, 0.155):
                    verts.append((math.sin(a) * r * 0.62, 0.052 - 0.012 * (r - 0.06) / 0.1 - 0.008 * a * a, 0.045 + math.cos(a) * r * 0.62))
            for i in range(6):
                faces.append([2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1])
            b.add(verts, faces, 'Accent')
            b.add([(x, y - 0.006, z) for (x, y, z) in verts], [list(reversed(f)) for f in faces], 'Accent')
        elif hw == 'beanie':
            b.rigid('head')
            m = lambda d: ss(0.08, 0.2, d.y + 0.08 * max(-d.z, 0))
            rib = lambda d: 0.0025 * math.sin(26 * math.atan2(d.x, d.z))
            slouch = lambda d: 0.03 * ss(0.3, 0.95, d.y) * ss(0.2, -0.8, d.z)
            grid_sphere(b, lambda d: head_shape(d, k) + d * ((0.016 + rib(d)) * m(d) + 0.006 * ss(0.5, 1.0, d.y) + slouch(d) - 0.003) + V((0, slouch(d) * 0.4, 0)),
                        'Beanie', 16, 32, mask=lambda d: m(d) - 0.02)
            # folded cuff
            pts, rad = [], []
            for i in range(25):
                a = 2 * PI * i / 24
                d = V((math.sin(a), 0.2 - 0.08 * max(-math.cos(a), 0), math.cos(a))).normalized()
                pts.append(tuple(head_shape(d, k) + d * 0.014))
            b.tube(pts, 0.013, 'Beanie', seg=6, cap=False)
        elif hw == 'hood':
            b.wf = head_weights()
            build_hood_up(b, k)


def build_hood_up(b, k, th0=0.9, nth=9, nph=28):
    """Hood up: a shell parametrised round a forward pole so the face opening is one clean ring;
    outer cloth + inner lining joined by a rolled rim."""
    tilt = Matrix.Rotation(0.18, 3, 'X')          # opening centre a little below the hood centre

    def pt(th, ph, inner):
        d = V((math.sin(th) * math.cos(ph) * 0.86, math.sin(th) * math.sin(ph), math.cos(th)))
        d = (tilt @ d).normalized()
        la, az = math.asin(clamp(d.y, -1, 1)), math.atan2(d.x, d.z)
        t = ss(0.0, -1.0, la)
        r = V((0.118, 0.128, 0.124)) * (0.9 if inner else 1.0)
        c = math.cos(la)
        p = V((r.x * c * math.sin(az) * (1 + 0.32 * t), r.y * math.sin(la) * (1 + 0.55 * t) + 0.012,
               r.z * c * math.cos(az) * (1 + 0.22 * t) - 0.016))
        p.z -= 0.012 * ss(0.4, 1.0, d.y)
        return p * k

    verts, faces = [], []
    ths = [th0 + (PI - th0) * (i / nth) ** 1.3 for i in range(nth + 1)]
    for inner in (False, True):
        base = len(verts)
        for th in ths:
            for j in range(nph):
                verts.append(tuple(pt(th, 2 * PI * j / nph, inner)))
        for i in range(nth):
            for j in range(nph):
                q = [base + i * nph + j, base + i * nph + (j + 1) % nph, base + (i + 1) * nph + (j + 1) % nph, base + (i + 1) * nph + j]
                faces.append(list(reversed(q)) if inner else q)
    off = (nth + 1) * nph
    rim = [[j, off + j, off + (j + 1) % nph, (j + 1) % nph] for j in range(nph)]
    b.add(verts, faces[:len(faces) // 2] + rim, 'Jacket')
    b.add(verts, faces[len(faces) // 2:], 'Lining')


def build_hand(b, B, side, glove=None):
    s = 1 if side == 'L' else -1
    h0 = V(B[f'hand.{side}'][0])
    mat = glove or 'Skin'
    b.rigid(f'hand.{side}')
    # hand frame: fingers -y, palm normal -s*x, thumb +z; built for this side directly
    def P(fx, fy, fz):  # (across palm toward thumb, down along fingers, out of palm)
        return h0 + V((-s * fz, -fy, fx))
    # palm
    rings = []
    for fy, w, t in ((-0.005, 0.026, 0.019), (0.025, 0.037, 0.017), (0.065, 0.041, 0.0145), (0.085, 0.038, 0.012)):
        c = P(0, fy, 0.0)
        rings.append((c, V((0, 0, 1)), V((-s, 0, 0)), w, t, t))
    loft(b, rings, mat, n=10, p=2.4)
    # fingers, slightly curled toward the palm
    for i, (fx, ln) in enumerate(((-0.026, 0.062), (-0.009, 0.074), (0.009, 0.071), (0.026, 0.058))):
        r = 0.0088 if i in (1, 2) else 0.0078
        pts = [P(fx, 0.078, 0.0), P(fx, 0.078 + ln * 0.45, 0.006), P(fx * 0.95, 0.078 + ln * 0.8, 0.016), P(fx * 0.9, 0.078 + ln * 0.98, 0.026)]
        b.tube([tuple(x) for x in pts], r, mat, seg=6)
    # thumb
    pts = [P(0.025, 0.02, 0.004), P(0.042, 0.045, 0.012), P(0.046, 0.068, 0.022), P(0.042, 0.082, 0.03)]
    b.tube([tuple(x) for x in pts], 0.0105, mat, seg=6)


def build_shoe(b, B, side, kind):
    s = 1 if side == 'L' else -1
    ft = B[f'foot.{side}']
    x = ft[0][0]
    b.rigid(f'foot.{side}')
    if kind == 'boot':
        up = [(-0.055, 0.07, 0.036, 0.06), (-0.035, 0.08, 0.044, 0.07), (0.02, 0.07, 0.046, 0.06), (0.09, 0.048, 0.048, 0.04),
              (0.15, 0.04, 0.046, 0.032), (0.195, 0.034, 0.036, 0.024), (0.215, 0.03, 0.018, 0.012)]
        b.cyl(0.05, 0.12, (x, 0.07, -0.01), 'Shoes', seg=12, base=True)
    elif kind == 'leather':
        up = [(-0.055, 0.05, 0.034, 0.035), (-0.035, 0.055, 0.04, 0.045), (0.02, 0.055, 0.043, 0.045), (0.09, 0.042, 0.045, 0.032),
              (0.15, 0.034, 0.043, 0.024), (0.2, 0.028, 0.03, 0.017), (0.22, 0.026, 0.012, 0.009)]
    else:  # sneaker
        up = [(-0.06, 0.058, 0.036, 0.042), (-0.04, 0.063, 0.044, 0.05), (0.02, 0.062, 0.047, 0.05), (0.09, 0.05, 0.05, 0.038),
              (0.15, 0.042, 0.049, 0.03), (0.195, 0.036, 0.04, 0.022), (0.218, 0.033, 0.02, 0.012)]
    rings = [((x, yc, z), (1, 0, 0), (0, 1, 0), hw, hh, hh * 0.9) for (z, yc, hw, hh) in up]
    loft(b, [(V(c), V(u), V(v), a, f, g) for (c, u, v, a, f, g) in rings], 'Shoes', n=12, p=2.6)
    # sole
    sh = 0.022 if kind == 'sneaker' else 0.014
    sole = [(-0.064, 0.038), (-0.045, 0.047), (0.03, 0.05), (0.1, 0.054), (0.16, 0.052), (0.205, 0.04), (0.226, 0.018)]
    rings = [(V((x, sh / 2, z)), V((1, 0, 0)), V((0, 1, 0)), hw + 0.003, sh / 2, sh / 2) for (z, hw) in sole]
    loft(b, rings, 'Sole', n=10, p=4.0)


# ---------------------------------------------------------------------------- body + clothes
MALE = [(0.84, 0.152, 0.085, 0.10, 0.0), (0.92, 0.160, 0.090, 0.108, 0.0), (1.00, 0.152, 0.088, 0.098, 0.0), (1.07, 0.146, 0.088, 0.093, 0.0),
        (1.16, 0.150, 0.098, 0.096, 0.0), (1.25, 0.163, 0.108, 0.098, 0.004), (1.33, 0.172, 0.110, 0.096, 0.004),
        (1.395, 0.170, 0.094, 0.090, -0.006), (1.445, 0.118, 0.072, 0.078, -0.012), (1.48, 0.060, 0.050, 0.056, -0.012)]
FEMALE = [(0.84, 0.158, 0.084, 0.108, 0.0), (0.92, 0.170, 0.088, 0.114, 0.0), (0.99, 0.150, 0.080, 0.098, 0.0), (1.06, 0.128, 0.076, 0.086, 0.0),
          (1.13, 0.128, 0.082, 0.086, 0.0), (1.21, 0.140, 0.108, 0.086, 0.004), (1.29, 0.150, 0.112, 0.086, 0.004),
          (1.375, 0.152, 0.088, 0.082, -0.006), (1.43, 0.106, 0.066, 0.07, -0.012), (1.465, 0.054, 0.045, 0.05, -0.012)]


def body_rows(look):
    return FEMALE if look.get('female') else MALE


def build_neck(b, look, B):
    k = 0.9 if look.get('female') else 1.0
    b.wf = head_weights()
    limb_loft(b, [(0, 1.43, -0.01), (0, 1.5, -0.006), (0, 1.57, 0.0), (0, 1.61, 0.004)],
              [0.056 * k, 0.05 * k, 0.047 * k, 0.045 * k], 'Skin', n=12, cap0=False, cap1=False)


def build_torso(b, look, B):
    g = look['top']
    rows = body_rows(look)
    tw = torso_weights(B)
    b.wf = tw
    if g == 'hoodie':
        e = 0.02
        rr = [(y, max(hw, 0.158), df, db, z) if y < 1.2 else (y, hw, df, db, z) for (y, hw, df, db, z) in rows if y >= 0.92]
        rr = [(0.89, rr[0][1] - 0.006, rr[0][2] - 0.006, rr[0][3] - 0.006, 0.0)] + rr + [(1.51, 0.072, 0.062, 0.066, -0.012)]
        torso_loft(b, rr, 'Jacket', expand=e)
        # kangaroo pocket + drawstrings
        r = interp_rows(rows, 1.03)
        b.box((0.22, 0.13, 0.024), (0, 1.03, r[2] + e + 0.006), 'Jacket', bevel=0.01, seg=2)
        if look.get('headwear') != 'hood':
            build_hood_down(b, look, B, 'Jacket')
        for s in (1, -1):
            b.wf = tw
            pts = [(s * 0.035, 1.47, 0.07), (s * 0.04, 1.40, 0.118), (s * 0.042, 1.30, 0.13)]
            b.tube(pts, 0.0035, 'Accent', seg=4)
    elif g == 'bomber':
        e = 0.014
        rr = [x for x in rows if 0.96 <= x[0]]
        r0 = interp_rows(rows, 0.97)
        rr = [(0.95, r0[1] - 0.012, r0[2] - 0.01, r0[3] - 0.01, 0.0), (0.985, r0[1] - 0.012, r0[2] - 0.01, r0[3] - 0.01, 0.0),
              (1.0, r0[1] + 0.003, r0[2] + 0.004, r0[3] + 0.004, 0.0)] + [x for x in rr if x[0] > 1.02] + [(1.52, 0.074, 0.066, 0.07, -0.012)]
        torso_loft(b, rr, 'Jacket', expand=e)
        pts = []
        for i in range(10):
            y = 0.96 + i * 0.054
            r = interp_rows(rows, y)
            pts.append((0, y, r[2] + r[4] + e + 0.002))
        b.tube(pts, 0.0035, 'Metal', seg=4)
        build_shirt_collar(b, look, B)
    elif g == 'puffer':
        e = 0.03
        top = [x for x in rows if x[0] >= 0.96]
        rr = []
        y = 0.95
        i = 0
        while y < 1.43:
            r = interp_rows(top, y)
            bump = 0.012 if i % 2 else 0.0
            rr.append((y, r[1] + bump, r[2] + bump, r[3] + bump, r[4]))
            y += 0.032
            i += 1
        rr += [(1.445, 0.13, 0.085, 0.09, -0.012), (1.47, 0.085, 0.07, 0.075, -0.012), (1.54, 0.078, 0.068, 0.072, -0.008)]
        torso_loft(b, rr, 'Jacket', expand=e, n=22)
    elif g in ('coat', 'trench', 'parka'):
        e = 0.018 if g != 'parka' else 0.026
        hem = {'coat': 0.46, 'trench': 0.5, 'parka': 0.7}[g]
        rr = [x for x in rows if x[0] >= 1.0] + [(1.53, 0.078, 0.07, 0.074, -0.012)]
        torso_loft(b, rr, 'Jacket', expand=e, n=22)
        # skirt: from the waist down, flaring over the legs; weighted partly to the thighs
        r1 = interp_rows(rows, 1.0)
        sk = []
        for i in range(6):
            t = i / 5
            y = 1.02 + (hem - 1.02) * t
            sk.append((y, r1[1] + e + 0.012 + 0.04 * t, r1[2] + e + 0.03 + 0.02 * t, r1[3] + e + 0.03 + 0.03 * t, 0.0))
        sk.reverse()
        lw, rw = leg_weights(B, 'L', True), leg_weights(B, 'R', True)
        b.wf = lambda p: (lw(p) if p.x >= 0 else rw(p)) if p.y < 1.0 else tw(p)
        torso_loft(b, sk, 'Jacket', expand=0.0, n=22)
        b.wf = tw
        if g == 'coat':
            for s in (1, -1):  # lapels
                r = interp_rows(rows, 1.3)
                z = r[2] + e + 0.006
                b.add([(s * 0.025, 1.12, z - 0.02), (s * 0.11, 1.34, z - 0.012), (s * 0.075, 1.46, 0.07), (s * 0.03, 1.40, z)],
                      [[0, 1, 2, 3]], 'Jacket')
            for y in (1.02, 1.12, 1.22):
                r = interp_rows(rows, y)
                b.sphere(0.008, (0.035, y, r[2] + e + 0.004), 'Metal', sub=1)
            build_scarf(b, look, B)
        if g == 'trench':
            r = interp_rows(rows, 1.05)
            torso_loft(b, [(1.03, r[1], r[2], r[3], 0.0), (1.075, r[1], r[2], r[3], 0.0)], 'Accent', expand=e + 0.008, n=22)
            b.box((0.04, 0.04, 0.01), (0, 1.052, r[2] + e + 0.012), 'Metal', bevel=0.004)
            for s in (1, -1):
                for y in (1.15, 1.27):
                    r = interp_rows(rows, y)
                    b.sphere(0.008, (s * 0.06, y, r[2] + e + 0.004), 'Accent', sub=1)
            build_hood_down(b, look, B, 'Jacket')
        if g == 'parka':
            for s in (1, -1):
                r = interp_rows(rows, 0.9)
                b.wf = lw if s > 0 else rw
                b.box((0.11, 0.07, 0.02), (s * 0.1, 0.86, r[2] + e + 0.03), 'Jacket', bevel=0.008)
            b.wf = tw
            build_hood_down(b, look, B, 'Jacket', fur=True)
    if look.get('backpack'):
        r = interp_rows(rows, 1.22)
        b.wf = tw
        b.box((0.28, 0.38, 0.13), (0, 1.2, -(r[3] + 0.07 + 0.03)), 'Bag', bevel=0.035, seg=2)
        b.box((0.22, 0.14, 0.04), (0, 1.07, -(r[3] + 0.135 + 0.03)), 'Bag', bevel=0.015)
        for s in (1, -1):
            pts = [(s * 0.1, 1.33, -0.09), (s * 0.115, 1.45, -0.04), (s * 0.12, 1.45, 0.05), (s * 0.115, 1.32, 0.13), (s * 0.11, 1.12, 0.12)]
            b.tube(pts, 0.012, 'Bag', seg=5)


def build_hood_down(b, look, B, mat, fur=False):
    """Hood folded down behind the neck: a thick roll over the shoulders."""
    b.wf = torso_weights(B)
    pts = []
    for i in range(13):
        a = -2.0 + 4.0 * i / 12                      # 0 = back
        pts.append((math.sin(a) * 0.105, 1.475 - 0.03 * (math.cos(a) * 0.5 + 0.5) + 0.03 * abs(math.sin(a)), -math.cos(a) * 0.1 - 0.01))
    b.tube(pts, 0.04, mat, seg=8)
    if fur:
        b.tube([(x * 1.15, y + 0.025, z * 1.12) for (x, y, z) in pts], 0.03, 'Fur', seg=7)


def build_shirt_collar(b, look, B):
    b.wf = torso_weights(B)
    pts = [(math.sin(a) * 0.072, 1.5, math.cos(a) * 0.066 - 0.01) for a in [2 * PI * i / 16 for i in range(17)]]
    b.tube(pts, 0.012, 'Accent', seg=6, cap=False)


def build_scarf(b, look, B):
    b.wf = torso_weights(B)
    pts = [(math.sin(a) * 0.075, 1.5 - 0.01 * math.cos(a), math.cos(a) * 0.07 - 0.008) for a in [2 * PI * i / 16 for i in range(17)]]
    b.tube(pts, 0.024, 'Accent', seg=8, cap=False)
    b.box((0.07, 0.24, 0.02), (0.045, 1.36, 0.125), 'Accent', rot=(-0.12, 0, 0.06), bevel=0.008)


def build_arms(b, look, B):
    g = look['top']
    k = 0.88 if look.get('female') else 1.0
    puff = g == 'puffer'
    e = {'hoodie': 0.012, 'bomber': 0.012, 'puffer': 0.022, 'coat': 0.012, 'trench': 0.01, 'parka': 0.018}[g]
    for side in ('L', 'R'):
        s = 1 if side == 'L' else -1
        b.wf = arm_weights(B, side)
        sh, ua, fa, ha = (B[f'{n}.{side}'] for n in ('shoulder', 'upperarm', 'forearm', 'hand'))
        S0, E, W = V(ua[0]), V(fa[0]), V(ha[0])
        pts = [S0 + V((-s * 0.06, -0.025, 0)), S0 + V((-s * 0.02, 0.0, 0)), S0 + V((s * 0.006, -0.02, 0)), S0.lerp(E, 0.25), S0.lerp(E, 0.6), E, E.lerp(W, 0.35), E.lerp(W, 0.8), W + V((0, 0.01, 0))]
        rad = [0.045, 0.058, 0.06, 0.055, 0.05, 0.045, 0.046, 0.04, 0.037]
        rad = [r * k + e for r in rad]
        if puff:
            rad = [r + (0.01 if i % 2 else 0.0) for i, r in enumerate(rad)]
        limb_loft(b, pts, rad, 'Jacket', n=12, cap0=True, cap1=False)
        # cuff
        cuff_r = rad[-1] - (0.004 if g in ('hoodie', 'bomber', 'puffer') else -0.002)
        limb_loft(b, [W + V((0, 0.028, 0)), W + V((0, -0.006, 0))], [cuff_r, cuff_r], 'Jacket' if g not in ('bomber', 'hoodie') else 'Accent', n=12)
        build_hand(b, B, side, look.get('gloves'))


def build_legs(b, look, B):
    f = look.get('female')
    kind = look['pants']
    hx = B['thigh.L'][0][0]
    rows = body_rows(look)
    # pelvis / seat
    b.wf = lambda p: {'hips': 1.0}
    lw, rw = leg_weights(B, 'L'), leg_weights(B, 'R')
    pr = [x for x in rows if x[0] <= 1.08]
    b.wf = lambda p: (lw(p) if p.x >= 0 else rw(p)) if p.y < 0.9 and abs(p.x) > 0.02 else {'hips': 1.0}
    torso_loft(b, [(pr[0][0] - 0.04, pr[0][1] - 0.04, pr[0][2] - 0.03, pr[0][3] - 0.03, 0.0)] + pr, 'Pants', expand=0.006, cap0=True)
    if kind in ('jeans', 'slim'):
        r = interp_rows(rows, 0.98)
        torso_loft(b, [(0.955, r[1], r[2], r[3], 0.0), (0.985, r[1], r[2], r[3], 0.0)], 'Belt', expand=0.012, n=20)
    k = 0.9 if f else 1.0
    for side in ('L', 'R'):
        s = 1 if side == 'L' else -1
        b.wf = leg_weights(B, side)
        th, sh, ft = (B[f'{n}.{side}'] for n in ('thigh', 'shin', 'foot'))
        Hp, K, A = V(th[0]), V(sh[0]), V(ft[0])
        if kind == 'joggers':
            prof = [(0.93, 0.09), (0.84, 0.092), (0.70, 0.082), (0.58, 0.07), (0.505, 0.064), (0.42, 0.066), (0.3, 0.056), (0.2, 0.048), (0.15, 0.044), (0.13, 0.042), (0.1, 0.04)]
        elif kind == 'slim':
            prof = [(0.93, 0.088), (0.84, 0.086), (0.70, 0.074), (0.58, 0.062), (0.505, 0.054), (0.42, 0.058), (0.3, 0.048), (0.2, 0.04), (0.11, 0.037), (0.08, 0.037)]
        elif kind == 'cargo':
            prof = [(0.93, 0.092), (0.84, 0.094), (0.70, 0.086), (0.58, 0.076), (0.505, 0.068), (0.42, 0.068), (0.3, 0.062), (0.2, 0.058), (0.11, 0.056), (0.08, 0.056)]
        else:  # jeans / trousers
            prof = [(0.93, 0.09), (0.84, 0.09), (0.70, 0.079), (0.58, 0.068), (0.505, 0.06), (0.42, 0.062), (0.3, 0.055), (0.2, 0.053), (0.11, 0.054), (0.075, 0.055)]
        pts, rad = [], []
        for y, r in prof:
            if y >= K.y:
                t = (Hp.y - y) / (Hp.y - K.y)
                c = Hp.lerp(K, clamp(t))
            else:
                t = (K.y - y) / (K.y - A.y)
                c = K.lerp(A, clamp(t))
            pts.append(c + V((0, 0, 0.004 if y < 0.5 and y > 0.2 else 0)))
            back = 0.008 if 0.25 < y < 0.48 else 0.0
            rad.append((r * k, r * k, r * k + back))
        limb_loft(b, pts, rad, 'Pants', n=14, cap0=True, cap1=False)
        if kind == 'joggers':
            limb_loft(b, [pts[-1] + V((0, 0.03, 0)), pts[-1] + V((0, -0.002, 0))], [rad[-1][0] + 0.002] * 2, 'Pants', n=12)
        if kind == 'cargo':
            b.box((0.025, 0.12, 0.1), tuple(Hp.lerp(K, 0.55) + V((s * 0.085, 0, 0.0))), 'Pants', bevel=0.01)
        build_shoe(b, B, side, look.get('shoes', 'sneaker'))


# ---------------------------------------------------------------------------- props
def orient(f, n, side):
    """World rotation taking the rest hand basis (fingers -y, palm -s*x, thumb +z) to fingers f,
    palm normal ~n."""
    s = 1 if side == 'L' else -1
    f = V(f).normalized()
    n = V(n)
    n = (n - f * n.dot(f)).normalized()
    t = n.cross(f) if s > 0 else f.cross(n)
    f0, n0, t0 = V((0, -1, 0)), V((-s, 0, 0)), V((0, 0, 1))
    M1 = Matrix((f, n, t)).transposed()
    M0 = Matrix((f0, n0, t0)).transposed()
    return M1 @ M0.inverted()


def build_phone(b, B):
    """Phone in the right palm, on the `prop.R` bone (scaled to zero when not in use)."""
    h0 = V(B['hand.R'][0])
    b.rigid('prop.R')
    # rest hand frame (R): fingers -y, palm normal +x, thumb +z
    c = h0 + V((0.022, -0.075, 0.0))
    b.box((0.010, 0.148, 0.071), tuple(c), 'Phone', bevel=0.004)
    b.box((0.001, 0.132, 0.062), tuple(c + V((0.0055, 0, 0))), 'Screen')
    b.box((0.002, 0.03, 0.03), tuple(c + V((-0.0055, 0.045, 0.012))), 'Metal', bevel=0.001)   # camera bump


UMBRELLA_HAND = orient((0.35, 0, 0.94), (1, 0, -0.35), 'R')


def build_umbrella(b, B, color):
    """Built in the rest frame of the right hand so it stands vertical when the hand takes
    UMBRELLA_HAND (shaft along the thumb axis through the fist)."""
    h0 = V(B['hand.R'][0])
    inv = UMBRELLA_HAND.inverted()
    grip = V((0.0, -0.05, 0.0)) + V((0.018, 0, 0))     # through the fist, in the hand's rest frame
    up = inv @ V((0, 1, 0))
    W = lambda q: tuple(h0 + grip + inv @ V(q))       # q: offset in the held (world) frame from the grip
    b.rigid('hand.R')
    b.tube([W((0, -0.14, 0)), W((0, 0.86, 0))], 0.0075, 'Metal', seg=6)
    b.tube([W((0, -0.10, 0)), W((0, -0.16, 0)), W((0.02, -0.2, 0)), W((0.05, -0.19, 0)), W((0.058, -0.16, 0))], 0.012, 'Handle', seg=6)
    ribs = 8
    R0, top = 0.56, 0.92
    verts, faces = [W((0, top + 0.02, 0))], []
    for i in range(ribs * 2):
        a = 2 * PI * i / (ribs * 2)
        tip = i % 2 == 0
        for r, y in ((0.2, top - 0.035), (0.4, top - 0.12), (R0 if tip else R0 * 0.93, top - (0.25 if tip else 0.21))):
            verts.append(W((r * math.cos(a), y, r * math.sin(a))))
    n = ribs * 2
    for i in range(n):
        j = (i + 1) % n
        faces.append([0, 1 + 3 * j, 1 + 3 * i])
        faces.append([1 + 3 * i, 1 + 3 * j, 2 + 3 * j, 2 + 3 * i])
        faces.append([2 + 3 * i, 2 + 3 * j, 3 + 3 * j, 3 + 3 * i])
    b.add(verts, faces, 'Umbrella')
    b.add(verts, [list(reversed(f)) for f in faces], 'Umbrella')
    for i in range(0, n, 2):
        a = 2 * PI * i / n
        b.tube([W((0, top - 0.005, 0)), W((0.4 * math.cos(a), top - 0.125, 0.4 * math.sin(a))), W((0.995 * R0 * math.cos(a), top - 0.255, 0.995 * R0 * math.sin(a)))], 0.0035, 'Metal', seg=3)
    b.sphere(0.012, W((0, top + 0.03, 0)), 'Metal', sub=1)
    del up


# ============================================================================ posing
def R(pitch=0.0, yaw=0.0, roll=0.0):
    """Rotation in three space: pitch about +X (negative swings a hanging limb forward, positive
    leans an upright bone forward), yaw about +Y, roll about +Z (positive lifts the left arm)."""
    return Euler((pitch, yaw, roll), 'ZYX').to_matrix()


def rot_between(a, b):
    return V(a).normalized().rotation_difference(V(b).normalized()).to_matrix()


class Pose:
    """Bone rotations relative to the parent in rest-aligned (three) axes, plus a hip offset.
    FK gives world rotations W and joint positions P; IK helpers set limb rotations from targets."""

    def __init__(self, B):
        self.B = B
        self.R = {b: Matrix.Identity(3) for b in B}
        self.hip = V((0, 0, 0))
        self.scale = {}
        self.fk()

    def fk(self):
        self.W, self.P = {}, {}
        for b, (h, t, par) in self.B.items():
            if par is None:
                self.W[b] = self.R[b].copy()
                self.P[b] = V(h) + self.hip
            else:
                self.W[b] = self.W[par] @ self.R[b]
                self.P[b] = self.P[par] + self.W[par] @ (V(h) - V(self.B[par][0]))

    def wpt(self, b, p):
        return self.P[b] + self.W[b] @ (V(p) - V(self.B[b][0]))

    def local(self, b, w):
        """World point -> `b`'s rest-frame coordinates (inverse of wpt)."""
        return tuple(self.W[b].inverted() @ (V(w) - self.P[b]) + V(self.B[b][0]))

    def two_bone(self, b1, b2, end, target, pole):
        self.fk()
        par = self.B[b1][2]
        Wp = self.W[par]
        S = self.P[b1]
        h1, h2, he = V(self.B[b1][0]), V(self.B[b2][0]), V(end)
        L1, L2 = (h2 - h1).length, (he - h2).length
        d = V(target) - S
        dist = clamp(d.length, abs(L1 - L2) + 0.01, (L1 + L2) * 0.9995)
        dn = d.normalized()
        a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist)
        hh = math.sqrt(max(L1 * L1 - a * a, 0.0))
        pp = V(pole) - dn * V(pole).dot(dn)
        pp = pp.normalized() if pp.length > 1e-6 else V((0, 0, 1))
        E = S + dn * a + pp * hh
        T = S + dn * dist
        Wu = rot_between(Wp @ (h2 - h1), E - S) @ Wp
        self.R[b1] = Wp.inverted() @ Wu
        Wf = rot_between(Wu @ (he - h2), T - E) @ Wu
        self.R[b2] = Wu.inverted() @ Wf
        self.fk()

    def arm(self, side, target, frame='chest', pole=None, hand=None, hand_local=None):
        s = 1 if side == 'L' else -1
        T = self.wpt(frame, target)
        if pole is None:
            pole = (s * 0.5, -0.25, -1.0)
        pole = self.W['chest'] @ V(pole)
        self.two_bone(f'upperarm.{side}', f'forearm.{side}', self.B[f'hand.{side}'][0], T, pole)
        if hand is not None:
            self.R[f'hand.{side}'] = self.W[f'forearm.{side}'].inverted() @ hand
        elif hand_local is not None:
            self.R[f'hand.{side}'] = hand_local
        self.fk()

    def leg(self, side, ankle, foot=None, pole=None):
        s = 1 if side == 'L' else -1
        if pole is None:
            pole = self.W['hips'] @ V((s * 0.12, 0, 1))
        self.two_bone(f'thigh.{side}', f'shin.{side}', self.B[f'foot.{side}'][0], V(ankle), pole)
        if foot is None:
            foot = R(yaw=s * 0.16)
        self.R[f'foot.{side}'] = self.W[f'shin.{side}'].inverted() @ foot
        self.fk()


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def env(t, a=0.2):
    return ease(min(t / a, (1 - t) / a, 1.0))


ANKLE_Y = 0.09


def stand(P, t, look, sway=1.0, look_amt=0.25, breathe=1.0, lean=0.0, cycles=1):
    """Weight-shifting stance with planted feet."""
    ph = 2 * PI * t * cycles
    sh = 0.028 * math.sin(ph) * sway + 0.012 * sway
    P.hip = V((sh, -0.018 - 0.01 * abs(math.sin(ph)) * sway, 0.004 * math.sin(2 * ph)))
    P.R['hips'] = R(roll=sh * 1.6, yaw=0.05 * math.sin(ph) * sway)
    P.R['spine'] = R(roll=-sh * 1.2, pitch=lean + 0.012 * math.sin(2 * ph) * breathe)
    P.R['chest'] = R(roll=-sh * 0.8, pitch=0.015 * math.sin(2 * ph + 0.6) * breathe, yaw=-0.04 * math.sin(ph) * sway)
    P.R['neck'] = R(pitch=0.05)
    P.R['head'] = R(yaw=look_amt * math.sin(ph + 0.8) + 0.04 * math.sin(3 * ph), pitch=-0.03 + 0.03 * math.sin(2 * ph), roll=sh * 0.4)
    for side, s in (('L', 1), ('R', -1)):
        P.R[f'shoulder.{side}'] = R(roll=-s * 0.01 * math.sin(2 * ph) * breathe)
    P.fk()
    w = 0.108 if not look.get('female') else 0.085
    for side, s in (('L', 1), ('R', -1)):
        P.leg(side, (s * w, ANKLE_Y, -0.005 + (0.03 if side == 'R' and look.get('female') else 0.0)))


def arms_style(P, look, style, t, which=('L', 'R')):
    ph = 2 * PI * t
    for side in which:
        s = 1 if side == 'L' else -1
        if style == 'hang':
            P.arm(side, (s * 0.205, 0.93 + 0.006 * math.sin(ph + s), 0.06), 'hips', pole=(s * 0.4, 0.0, -1))
        elif style == 'pockets':
            P.arm(side, (s * 0.135, 0.97, 0.075), 'hips', pole=(s * 1.0, -0.1, -0.5),
                  hand=P.W['hips'] @ orient((0, -1, 0.35), (-s, 0, 0), side))
        elif style == 'kangaroo':
            P.arm(side, (s * 0.075, 1.045, 0.15), 'hips', pole=(s * 1.0, -0.3, -0.4),
                  hand=P.W['hips'] @ orient((-s, -0.25, 0.1), (0, 0, -1), side))
        elif style == 'crossed':
            hi = 0.0 if side == 'R' else -0.03
            P.arm(side, (-s * 0.11, 1.215 + hi, 0.15 + (0.02 if side == 'R' else 0.0)), 'chest', pole=(s * 1.0, -0.8, -0.2),
                  hand=P.W['chest'] @ orient((-s, 0.1, 0.25), (0, 0.2, -1), side))
        elif style == 'hipshand':
            P.arm(side, (s * 0.2, 1.03, 0.0), 'hips', pole=(s * 1.0, 0.1, -0.3),
                  hand=P.W['hips'] @ orient((-s * 0.3, -0.6, 0.7), (-s, 0, 0), side))
        elif style == 'umbrella':
            if side == 'R':
                P.arm('R', (-0.10, 1.2 + 0.004 * math.sin(ph), 0.25), 'chest', pole=(-1.0, -0.6, -0.4), hand=UMBRELLA_HAND)
            else:
                arms_style(P, look, look.get('free_arm', 'pockets'), t, ('L',))


def base_style(look):
    return look.get('arms', 'hang')


def clip_idle(look, amt):
    def f(t):
        P = Pose(look['B'])
        stand(P, t, look, sway=1.0, look_amt=amt)
        arms_style(P, look, base_style(look), t)
        return P
    return f


def clip_phone(look):
    def f(t):
        P = Pose(look['B'])
        ph = 2 * PI * t
        stand(P, t, look, sway=0.5, look_amt=0.0)
        P.R['neck'] = R(pitch=0.25)
        P.R['head'] = R(pitch=0.32 + 0.03 * math.sin(3 * ph), yaw=0.05 * math.sin(ph))
        P.fk()
        P.arm('R', (-0.04, 1.17 + 0.008 * math.sin(2 * ph), 0.25), 'chest', pole=(-1.0, -0.6, -0.3),
              hand=P.W['chest'] @ orient((0.25, 0.62, 0.75), (0.0, 0.8, -0.6), 'R') @ R(pitch=0.05 * math.sin(4 * ph)))
        st = base_style(look)
        if st in ('pockets', 'kangaroo', 'umbrella'):
            arms_style(P, look, 'kangaroo' if st == 'kangaroo' else 'pockets', t, ('L',))
        else:
            P.arm('L', (0.02, 1.13, 0.24), 'chest', pole=(1.0, -0.6, -0.3),
                  hand=P.W['chest'] @ orient((-0.6, 0.2, 0.75), (0.0, 1.0, 0.2), 'L'))
        P.scale['prop.R'] = 1.0
        return P
    return f


def clip_photo(look):
    def f(t):
        P = Pose(look['B'])
        ph = 2 * PI * t
        stand(P, t, look, sway=0.3, look_amt=0.0)
        pan = 0.32 * math.sin(ph)
        P.R['spine'] = R(yaw=pan * 0.4) @ P.R['spine']
        P.R['chest'] = R(yaw=pan * 0.6, pitch=-0.04)
        P.R['neck'] = R(pitch=0.08)
        P.R['head'] = R(pitch=0.12, yaw=pan * 0.2)
        P.fk()
        y = 1.47
        P.arm('R', (-0.085, y, 0.31), 'chest', pole=(-1.0, -1.0, -0.2), hand=P.W['chest'] @ orient((1, 0.05, 0), (0, 0.15, -1), 'R'))
        P.arm('L', (0.105, y, 0.31), 'chest', pole=(1.0, -1.0, -0.2), hand=P.W['chest'] @ orient((-1, 0.05, 0), (0, 0.15, -1), 'L'))
        P.scale['prop.R'] = 1.0
        return P
    return f


def clip_talk(look):
    def f(t):
        P = Pose(look['B'])
        ph = 2 * PI * t
        stand(P, t, look, sway=0.7, look_amt=0.12)
        P.R['head'] = R(pitch=0.04 * math.sin(4 * ph) - 0.02, yaw=0.2 * math.sin(ph) + 0.1)
        P.fk()
        st = base_style(look)
        if st == 'umbrella':
            arms_style(P, look, 'umbrella', t, ('R',))
        elif st == 'crossed':
            pass
        else:
            g = 0.5 + 0.5 * math.sin(3 * ph)
            P.arm('R', (-0.17 - 0.03 * math.sin(2 * ph), 1.08 + 0.07 * g, 0.24 + 0.04 * math.sin(3 * ph + 1)), 'chest', pole=(-1, -0.4, -0.5),
                  hand=P.W['chest'] @ orient((0.25, 0.1, 1), (0.25 * g, 1, 0.1), 'R'))
        if st == 'crossed':
            arms_style(P, look, 'crossed', t)
        elif st in ('pockets', 'kangaroo', 'umbrella'):
            arms_style(P, look, st if st != 'umbrella' else look.get('free_arm', 'pockets'), t, ('L',))
        else:
            g2 = 0.5 + 0.5 * math.sin(2 * ph + 2)
            P.arm('L', (0.18, 1.05 + 0.05 * g2, 0.2 + 0.03 * math.sin(2 * ph)), 'chest', pole=(1, -0.4, -0.5),
                  hand=P.W['chest'] @ orient((-0.25, 0.1, 1), (-0.2, 1, 0.1), 'L'))
        return P
    return f


def clip_point(look):
    def f(t):
        P = Pose(look['B'])
        e = env(t, 0.22)
        stand(P, t, look, sway=0.4, look_amt=0.0)
        P.R['chest'] = R(yaw=-0.2 * e) @ P.R['chest']
        P.R['head'] = R(yaw=-0.3 * e, pitch=-0.05 * e)
        P.fk()
        rest = (-0.205, 0.93, 0.06)
        tgt = (-0.33, 1.42, 0.52)
        cur = tuple(rest[i] + (tgt[i] - rest[i]) * e for i in range(3))
        P.arm('R', cur, 'chest' if e > 0 else 'hips', pole=(-1, -0.5, -0.6))
        st = base_style(look)
        arms_style(P, look, st if st not in ('umbrella', 'crossed') else 'pockets', t, ('L',))
        return P
    return f


def clip_wave(look):
    def f(t):
        P = Pose(look['B'])
        e = env(t, 0.2)
        ph = 2 * PI * t
        stand(P, t, look, sway=0.4, look_amt=0.0)
        P.R['head'] = R(roll=0.05 * e, yaw=-0.1 * e)
        P.fk()
        x = -0.3 - 0.06 * math.sin(5 * ph) * e
        cur = (-0.205 + (x + 0.205) * e, 0.93 + (1.66 - 0.93) * e, 0.06 + (0.1 - 0.06) * e)
        P.arm('R', cur, 'chest', pole=(-1, -1, -0.2), hand=P.W['chest'] @ orient((0.2 * math.sin(5 * ph), 1, 0.1), (0, 0, 1), 'R') if e > 0.6 else None)
        st = base_style(look)
        arms_style(P, look, st if st not in ('umbrella', 'crossed') else 'pockets', t, ('L',))
        return P
    return f


def clip_crouch(look):
    """Drop to one knee to look at a wheel, then stand again."""
    def f(t):
        P = Pose(look['B'])
        e = env(t, 0.24)
        ph = 2 * PI * t
        P.hip = V((0.02 * e, -0.44 * e, -0.06 * e))
        P.R['hips'] = R(pitch=0.12 * e, yaw=0.1 * e)
        P.R['spine'] = R(pitch=0.25 * e)
        P.R['chest'] = R(pitch=0.12 * e, yaw=-0.1 * e)
        P.R['neck'] = R(pitch=0.05 * e)
        P.R['head'] = R(pitch=0.15 * e, yaw=0.15 * math.sin(ph) * e)
        P.fk()
        w = 0.108
        # left foot planted forward, right knee down
        P.leg('L', (w + 0.02 * e, ANKLE_Y, -0.005 + 0.2 * e), pole=P.W['hips'] @ V((0.2, 0, 1)))
        lift = 0.06 * math.sin(PI * clamp(e * 1.0))
        P.leg('R', (-w, ANKLE_Y + 0.04 * e + lift, -0.005 - 0.36 * e), foot=R(pitch=1.2 * e, yaw=-0.16), pole=P.W['hips'] @ V((-0.1, -0.3 * e, 1)))
        knee = P.P['shin.L']
        hang = V(P.local('chest', P.wpt('hips', (0.205, 0.93, 0.06))))
        rest_on_knee = V(P.local('chest', knee + V((0.0, 0.08, 0.03))))
        P.arm('L', tuple(hang.lerp(rest_on_knee, ss(0.3, 0.8, e))), 'chest', pole=(1, -0.3, -0.6))
        reach = (-0.24, 0.7, 0.42)
        rest = (-0.205, 0.93, 0.06)
        cur = tuple(rest[i] + (reach[i] - rest[i]) * e for i in range(3))
        if base_style(look) == 'umbrella':
            arms_style(P, look, 'umbrella', t, ('R',))
        else:
            P.arm('R', cur, 'chest' if e > 0.01 else 'hips', pole=(-1, -0.2, -0.6))
        return P
    return f


def clip_walk(look, run=False):
    def f(t):
        P = Pose(look['B'])
        u = t
        ph = 2 * PI * u
        A = 0.36 if run else 0.27
        stance = 0.36 if run else 0.6
        lift = 0.2 if run else 0.11
        w = 0.085 if not look.get('female') else 0.07
        lean = 0.16 if run else 0.04
        P.hip = V((0.012 * math.sin(ph), (-0.075 if run else -0.032) + (0.03 if run else 0.016) * -math.cos(4 * PI * u), 0.0))
        P.R['hips'] = R(yaw=-0.12 * math.cos(ph), roll=0.035 * math.sin(2 * ph))
        P.R['spine'] = R(pitch=lean, yaw=0.07 * math.cos(ph))
        P.R['chest'] = R(yaw=0.11 * math.cos(ph), pitch=0.02)
        P.R['neck'] = R(pitch=0.0)
        P.R['head'] = R(pitch=-lean * 0.7 + 0.03, yaw=0.05 * math.sin(ph))
        P.fk()
        for side, s, off in (('L', 1, 0.0), ('R', -1, 0.5)):
            q = (u + off) % 1.0
            if q < stance:
                c = q / stance
                z = A * (1 - 2 * c)
                pitch = -0.22 * (1 - ss(0.0, 0.25, c)) + (0.65 if not run else 0.5) * ss(0.65, 1.0, c)
                y = ANKLE_Y + 0.12 * math.sin(max(pitch, 0.0)) + 0.02 * max(-pitch, 0.0)
            else:
                c = (q - stance) / (1 - stance)
                z = -A + 2 * A * ease(c)
                pitch = (0.65 if not run else 0.5) + (-0.22 - (0.65 if not run else 0.5)) * ss(0.0, 0.85, c)
                y = ANKLE_Y + lift * math.sin(PI * c) * (1.0 if run else (1 - 0.35 * c)) + 0.1 * math.sin(max(pitch, 0.0))
                if run:
                    z -= 0.12 * math.sin(PI * c) * (1 - c)
            P.leg(side, (s * w, y, z), foot=R(pitch=pitch, yaw=s * 0.08))
        st = base_style(look)
        for side, s, off in (('L', 1, 0.5), ('R', -1, 0.0)):
            q = math.cos(2 * PI * (u + off))     # +1 = arm forward (opposite leg forward)
            if run:
                P.R[f'upperarm.{side}'] = R(pitch=-0.55 * q - 0.1, roll=s * 0.12)
                P.R[f'forearm.{side}'] = R(pitch=-1.45 + 0.15 * q)
                P.R[f'hand.{side}'] = Matrix.Identity(3)
            else:
                P.R[f'upperarm.{side}'] = R(pitch=-0.3 * q, roll=s * 0.1)
                P.R[f'forearm.{side}'] = R(pitch=-0.25 - 0.18 * max(0, q))
                P.R[f'hand.{side}'] = Matrix.Identity(3)
        P.fk()
        if not run and st in ('pockets', 'kangaroo', 'umbrella'):
            arms_style(P, look, st, t)
        elif st == 'umbrella':
            arms_style(P, look, 'umbrella', t, ('R',))
        return P
    return f


def clips_for(look):
    c = {
        'Idle': (5.0, clip_idle(look, 0.22)), 'IdleLook': (7.0, clip_idle(look, 0.6)),
        'Walking': (1.08, clip_walk(look)), 'Running': (0.7, clip_walk(look, True)),
        'Talk': (4.0, clip_talk(look)), 'Point': (2.8, clip_point(look)), 'Wave': (2.4, clip_wave(look)),
        'Crouch': (5.5, clip_crouch(look)),
    }
    if look.get('umbrella'):
        del c['Point'], c['Wave']
    else:
        c['Phone'] = (5.0, clip_phone(look))
        c['Photo'] = (6.0, clip_photo(look))
    return c


# ============================================================================ looks
LOOKS = {
    'hoodie': dict(top='hoodie', headwear='hood', hair_style='crop', pants='joggers', shoes='sneaker', arms='kangaroo',
                   jacket='#7a2a2a', pants_c='#2a2d33', skin='#c8906c', hair='#1a1410', shoes_c='#d8d8d8', sole='#f0f0f0',
                   accent='#e0e0e0', lining='#151515'),
    'jacket': dict(top='bomber', headwear='cap', hair_style='crop', pants='jeans', shoes='sneaker', arms='pockets',
                   jacket='#2a2c30', pants_c='#3a4a66', skin='#7a4e34', hair='#121212', shoes_c='#1e1e20', sole='#e8e8e8',
                   accent='#1a1a1a'),
    'coat': dict(top='coat', hair_style='balding', beard=True, pants='trousers', shoes='leather', arms='umbrella', umbrella='#0e0f12',
                 jacket='#6a5a40', pants_c='#24262c', skin='#e0b090', hair='#8a8580', shoes_c='#2a1a12', sole='#1a1210',
                 accent='#7a1e1e', free_arm='pockets'),
    'woman': dict(female=True, top='puffer', hair_style='long', pants='slim', shoes='boot', arms='crossed',
                  jacket='#b8aa9a', pants_c='#1a2030', skin='#d8a07a', hair='#2a1a12', shoes_c='#141414', sole='#0c0c0c', accent='#202020'),
    'raincoat': dict(female=True, top='trench', hair_style='ponytail', pants='slim', shoes='boot', arms='umbrella', umbrella='#8a1020',
                     jacket='#9a8a5a', pants_c='#151518', skin='#f0c8a8', hair='#5a3018', shoes_c='#1a1210', sole='#0c0c0c',
                     accent='#4a3a22', free_arm='hang'),
    'parka': dict(top='parka', headwear='beanie', hair_style='crop', beard=True, pants='cargo', shoes='boot', arms='hipshand', backpack=True,
                  jacket='#3e4a38', pants_c='#3a3a34', skin='#a87050', hair='#1e140e', shoes_c='#4a3624', sole='#141210',
                  accent='#2a2a2c'),
}


def make_materials(look):
    M = material
    M('Jacket', look['jacket'], 0.5 if look['top'] == 'puffer' else 0.82)
    M('Lining', look.get('lining', '#121212'), 0.82)
    M('Pants', look['pants_c'], 0.82); M('Accent', look.get('accent', '#202020'), 0.82)
    M('Belt', '#151210', 0.82); M('Beanie', look.get('beanie', '#8a3a22'), 0.82); M('Bag', '#1c1e22', 0.82); M('Fur', '#8a7a66', 0.82)
    M('Skin', look['skin'], 0.55); M('Hair', look['hair'], 0.55)
    lips = [int(look['skin'][i:i + 2], 16) for i in (1, 3, 5)]
    M('Lips', '#%02x%02x%02x' % (int(lips[0] * 0.78), int(lips[1] * 0.58), int(lips[2] * 0.58)), 0.55)
    M('Shoes', look['shoes_c'], 0.55); M('Sole', look['sole'], 0.55)
    M('Eye', '#1a120e', 0.15); M('Phone', '#0c0c0e', 0.15); M('Metal', '#55585c', 0.15)
    M('Handle', '#1a1210', 0.15)
    M('Umbrella', look.get('umbrella', '#101216'), 0.32)
    M('Screen', '#000000', 0.2, 0.0, '#9fd4ff', 2.5)


def build_person(name, look):
    from proplib import work_scene
    sc = work_scene()
    B = skeleton(look)
    look = dict(look, B=B)
    make_materials(look)
    b = PartBuilder('person_' + name)
    build_head(b, look, B)
    build_headwear(b, look)
    build_neck(b, look, B)
    build_torso(b, look, B)
    build_arms(b, look, B)
    build_legs(b, look, B)
    clips = clips_for(look)
    if 'Phone' in clips:
        build_phone(b, B)
    if look.get('umbrella'):
        build_umbrella(b, B, look['umbrella'])
    ob = b.finish(smooth_angle=70, merge=False)
    me = ob.data
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    # armature
    ad = bpy.data.armatures.new(PREFIX + 'rig_' + name)
    arm = bpy.data.objects.new(PREFIX + 'rig_' + name, ad)
    sc.collection.objects.link(arm)
    vl = bpy.context.view_layer
    for o in sc.objects:
        o.select_set(False)
    vl.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for bn, (h, t, par) in B.items():
        eb = ad.edit_bones.new(bn)
        eb.head, eb.tail, eb.roll = t2b(h), t2b(t), 0.0
    for bn, (h, t, par) in B.items():
        if par:
            ad.edit_bones[bn].parent = ad.edit_bones[par]
    bpy.ops.object.mode_set(mode='OBJECT')
    # skin weights (top 4 influences, normalised)
    for bn in B:
        ob.vertex_groups.new(name=bn)
    for i, w in enumerate(b.weights):
        items = sorted(((k, v) for k, v in w.items() if v > 1e-3), key=lambda kv: -kv[1])[:4]
        tot = sum(v for _, v in items) or 1.0
        for k, v in items:
            ob.vertex_groups[k].add([i], v / tot, 'REPLACE')
    mod = ob.modifiers.new('rig', 'ARMATURE'); mod.object = arm
    ob.parent = arm
    arm.animation_data_create()
    for pb in arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    for cname, (dur, fn) in clips.items():
        act = bpy.data.actions.new(cname)
        act.use_fake_user = True
        arm.animation_data.action = act
        n = max(2, round(dur * FPS))
        for fr in range(n + 1):
            apply_pose(arm, fn(fr / n), key=fr + 1)
        tr = arm.animation_data.nla_tracks.new()
        tr.name = cname
        st = tr.strips.new(cname, 1, act)
        st.name = cname
        arm.animation_data.action = None
    reset_pose(arm)
    return arm, ob, clips


C3 = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))     # three -> blender basis change


def to_quat_local(bone, Rthree):
    """Parent-relative rotation in rest-aligned three axes -> pose-bone local quaternion."""
    Rb = C3 @ Rthree @ C3.inverted()
    Bm = bone.matrix_local.to_3x3()
    return (Bm.inverted() @ Rb @ Bm).to_quaternion()


def apply_pose(arm, P, key=None):
    for bn, pb in arm.pose.bones.items():
        pb.rotation_quaternion = to_quat_local(pb.bone, P.R[bn])
        if bn == 'hips':
            pb.location = pb.bone.matrix_local.to_3x3().inverted() @ (C3 @ P.hip)
        s = P.scale.get(bn, 1.0 if bn != 'prop.R' else 0.0)
        pb.scale = (max(s, 1e-3),) * 3
        if key is not None:
            pb.keyframe_insert('rotation_quaternion', frame=key)
            pb.keyframe_insert('scale', frame=key)
            if bn == 'hips':
                pb.keyframe_insert('location', frame=key)


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)


def export_person(arm, ob, path):
    sc = bpy.context.scene
    for o in sc.objects:
        o.select_set(o in (arm, ob))
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.gltf(
        filepath=path, export_format='GLB', use_selection=True, use_active_scene=True, export_apply=False,
        export_cameras=False, export_lights=False, export_yup=True, export_skins=True,
        export_animations=True, export_animation_mode='ACTIONS', export_force_sampling=True,
        export_frame_step=1, export_nla_strips=True, export_def_bones=False, export_materials='EXPORT')


def build_all(names=None, export=True):
    out = {}
    for name, look in LOOKS.items():
        if names and name not in names:
            continue
        arm, ob, clips = build_person(name, look)
        ob.data.calc_loop_triangles()
        info = {'tris': len(ob.data.loop_triangles)}
        if export:
            path = os.path.join(OUT_DIR, f'person_{name}.glb')
            export_person(arm, ob, path)
            info['bytes'] = os.path.getsize(path)
        out[name] = info
        for act in list(bpy.data.actions):
            if act.name in clips:
                bpy.data.actions.remove(act)
        sc = bpy.context.scene
        sc.collection.objects.unlink(arm); sc.collection.objects.unlink(ob)
    return out
