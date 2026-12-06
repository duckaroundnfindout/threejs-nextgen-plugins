"""Shared car-building blocks used by every car module (mirrors, handles, sills, plates,
pixel lamps, squared arches, exhausts) plus the generic build/assemble/export driver.

A car module provides: NAME, PAINT, BBOX, FLOOR_Z, AXF, AXR, WHEEL_Y, shell_field(), cutters(F),
BUILDERS (functions (F, coll) -> (cutters, objects)), wheel_spec() and optionally
wheel_spec_rear(), MAT_TUNE {material: {spec overrides}}.
"""
import numpy as np
from . import parts as P
from .surf import raycast, side_chart, front_chart, rear_chart, _orient_outward, _poly_area
from .sdf import (rounded_poly, normals, sd3_round_box, sd3_superellipsoid, sd3_capsule, smin, smax,
                  resample_closed)


def tag(side):
    return 'L' if side > 0 else 'R'


def sym(poly, axis=1):
    """Close a half outline that starts and ends on the centre line (coord `axis` == 0) into a
    full outline mirrored about it."""
    p = [tuple(q) for q in poly]
    back = []
    for q in reversed(p):
        if abs(q[axis]) > 1e-9:
            r = list(q)
            r[axis] = -r[axis]
            back.append(tuple(r))
    return p + back


def mirror_y(poly, side):
    return [(side * y, z) for y, z in poly]


# --------------------------------------------------------------------------------- arches
def squared_arch(cx, top, half_w, shoulder, corner=0.06, bottom=-0.12, inset_top=None):
    """Side-elevation outline (x, z) of a squared wheel arch: vertical sides up to `shoulder`,
    chamfered upper corners, flat top at `top`."""
    it = half_w * 0.62 if inset_top is None else inset_top
    poly = [(cx - half_w, bottom), (cx + half_w, bottom), (cx + half_w, shoulder), (cx + it, top), (cx - it, top),
            (cx - half_w, shoulder)]
    return rounded_poly(poly, [0, 0, corner, corner * 1.6, corner * 1.6, corner], 8)


def outline_arch_cutter(F, outline, sign=1, y_in=0.52, y_out=1.4, chamfer=0.006, step=0.008):
    """Wheel-arch cutter for an arbitrary (convex) side outline, with a 45 deg painted lip chamfer.
    Walls (arch liners) get material 0, the chamfer material 1."""
    uv = resample_closed(np.asarray(outline, float), step)
    if _poly_area(uv) < 0:
        uv = uv[::-1]
    t = np.roll(uv, -1, 0) - np.roll(uv, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.stack([t[:, 1], -t[:, 0]], 1)            # outward for CCW
    uv2 = uv + nrm * chamfer
    ch = side_chart(sign)
    S, _, ok = raycast(F, ch, uv)
    S2, _, ok2 = raycast(F, ch, uv2)
    ys = np.where(ok, np.abs(S[:, 1]), 0.8)
    ys2 = np.where(ok2, np.abs(S2[:, 1]), 0.8)
    n = len(uv)
    rings = [(uv2, np.full(n, y_out)), (uv2, ys2 + 0.0015), (uv, ys - chamfer), (uv, np.full(n, y_in))]
    V = np.vstack([np.stack([u[:, 0], sign * yy, u[:, 1]], 1) for u, yy in rings])
    faces, mats = [], []
    for k in range(len(rings) - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i])
            mats.append(1 if k == 1 else 0)
    faces.append(list(range(n))[::-1])
    mats.append(0)
    faces.append([(len(rings) - 1) * n + i for i in range(n)])
    mats.append(0)
    return V, _orient_outward(V, faces), mats


def arch_cladding(F, coll, name, outline, side, width=0.055, proud=0.014, z_min=0.2, step=0.01, mat='CarTrim'):
    """Black wheel-arch extension following the arch outline just outside the cut."""
    uv = resample_closed(np.asarray(outline, float), step)
    if _poly_area(uv) < 0:
        uv = uv[::-1]
    keep = uv[:, 1] > z_min
    k = np.where(~keep)[0]
    if len(k):                                   # rotate so the open (bottom) part is at the ends
        roll = -(k[-1] + 1)
        uv = np.roll(uv, roll, 0)[np.roll(keep, roll)]
    t = np.gradient(uv, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.stack([t[:, 1], -t[:, 0]], 1)       # outward (CCW outline)
    path_uv = uv + nrm * (width * 0.5 - 0.004)
    S, _, ok = raycast(F, side_chart(side), path_uv)
    N = normals(F, S)
    # profile: a = across the strip (towards the arch centre at -width/2), b = along the normal
    prof = [(-width / 2, -0.004), (-width / 2 + 0.004, proud * 0.85), (-width / 2 + 0.012, proud),
            (width / 2 - 0.006, proud * 0.9), (width / 2, -0.004)]
    # sweep's a-axis is up x tangent; flip the profile if that points into the arch
    Tm = np.gradient(S, axis=0)
    a_ax = np.cross(N, Tm)
    out3 = np.stack([nrm[:, 0], np.zeros(len(nrm)), nrm[:, 1]], 1)
    if np.sum(a_ax * out3) < 0:
        prof = [(-a, b) for a, b in prof]
    V, Fc = P.sweep(S, prof, up=N)
    return solid(name, V, Fc, coll, mat, angle=40)


def solid(name, V, Fc, coll, mat, smooth=True, angle=35.0):
    """Mesh a closed solid with outward-oriented faces."""
    V = np.asarray(V, float)
    return P.mesh(name, V, _orient_outward(V, [list(f) for f in Fc]), coll, mat, smooth=smooth, angle=angle)


def outline_trim(F, chart, outline, coll, name, mat='CarRim', grow=0.006, w=0.008, h=0.004, step=0.006):
    """Thin raised surround following a cut outline just outside its edge."""
    from .surf import _outward_perp
    uv = resample_closed(np.asarray(outline, float), step)
    uv = uv + _outward_perp(uv) * grow
    S, _, _ = raycast(F, chart, uv)
    N = normals(F, S)
    V, Fc = P.sweep(S, P.rect_profile(w, h * 2), closed=True, up=N)
    return solid(name, V, Fc, coll, mat, angle=50)


# --------------------------------------------------------------------------------- lamps
def pixel_boxes(centers, U, Vv, D, size, depth, gap=0.0):
    """Small square 'parametric pixel' boxes: centres (n,3), in-plane axes U, V, depth axis D
    (pointing into the body). Returns (V, faces)."""
    U = np.asarray(U, float)
    Vv = np.asarray(Vv, float)
    D = np.asarray(D, float)
    hs = size / 2
    out = []
    cube = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)],
                    float)
    fcs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
    for c in np.atleast_2d(centers):
        V = c + cube[:, :1] * U * hs + cube[:, 1:2] * Vv * hs + cube[:, 2:3] * D * depth
        f = _orient_outward(V, [list(q) for q in fcs])
        out.append((V, f))
    return P.merge_meshes(out)


def pixel_grid(F, chart, uv_centers, size, depth=0.012, recess=0.0):
    """Pixel boxes whose front faces sit `recess` behind the surface along the chart rays."""
    uv = np.atleast_2d(np.asarray(uv_centers, float))
    S, _, ok = raycast(F, chart, uv)
    out = []
    for p, u in zip(S, uv):
        P0, D = chart.rays(u[None])
        D = D[0]
        # in-plane axes: chart U/V if planar, else horizontal tangent + up
        up = np.array([0, 0, 1.0])
        Uu = np.cross(up, D)
        Uu /= np.linalg.norm(Uu)
        Vv = np.cross(D, Uu)
        out.append(pixel_boxes(p[None] + D * recess, Uu, Vv, D, size, depth))
    return P.merge_meshes(out)


def back_plate(F, chart, outline, offset, coll, name, mat='CarLampHousing', h=0.01):
    V, T, N = P.patch(F, chart, outline, offset=offset, h=h, normal_offset=False)
    return P.obj_from_tris(name, V, T, N, coll, mat)


# --------------------------------------------------------------------------------- mirrors
def mirror_field(m, side=1):
    """m: dict(c=centre, r=semi-axes, e=superellipse exponent, mount=(x, z), mount_y, back=x of
    the glass face, arm=(radius))."""
    c = np.array(m['c']) * [1, side, 1]
    e = m.get('e', 3.0)

    def f(Pw):
        h = sd3_superellipsoid(Pw, c, m['r'], e)
        a = np.array([m['mount'][0] - 0.01, side * m.get('mount_y', 0.78), m['mount'][1] + 0.01])
        b = np.array([c[0] + 0.03, side * (abs(c[1]) - m['r'][1] * 0.6), c[2] - m['r'][2] * 0.4])
        st = sd3_capsule(Pw, a, b, m.get('arm', 0.022))
        d = smin(h, st, 0.025)
        d = smax(d, m['back'] - Pw[:, 0], 0.004)
        rec = sd3_round_box(Pw, (m['back'] - 0.004, c[1], c[2]), (0.010, m['r'][1] - 0.012, m['r'][2] - 0.012), 0.025)
        return smax(d, -rec, 0.003)
    return f


def build_mirror(F, coll, car, m, side, housing='CarPaint'):
    from mathutils.geometry import tessellate_polygon
    from mathutils import Vector
    t = tag(side)
    objs = []
    mf = mirror_field(m, side)
    c = np.array(m['c']) * [1, side, 1]
    bb = (c - [0.18, 0.22, 0.12], c + [0.18, 0.22, 0.12])
    objs.append(P.implicit_part(f'{car}_mirror_{t}', mf, bb, 0.005, coll, housing, h0=0.02))
    r = m['r']
    gl = rounded_poly([(-r[1] + 0.016, -r[2] + 0.016), (r[1] - 0.016, -r[2] + 0.016), (r[1] - 0.016, r[2] - 0.016),
                       (-r[1] + 0.016, r[2] - 0.016)], 0.022, 6)
    V = np.array([(m['back'] - 0.0075, c[1] + u, c[2] + v) for u, v in gl])
    tris = tessellate_polygon([[Vector((u, v, 0)) for u, v in gl]])
    objs.append(P.mesh(f'{car}_mirrorglass_{t}', V, [list(q) for q in tris], coll, 'CarChrome', smooth=False))
    rep = np.array([(c[0] + 0.045 * np.cos(a), c[1] + side * (0.02 + (r[1] - 0.025) * np.sin(a)), c[2] - r[2] * 0.75)
                    for a in np.linspace(-0.2, 1.1, 14)])
    V, Fc = P.sweep(rep, P.circle_profile(0.0045, 8))
    objs.append(P.mesh(f'{car}_repeater_{t}', V, Fc, coll, 'CarIndicator'))
    return objs


# --------------------------------------------------------------------------------- handles
def surface_frame(F, chart, uv):
    S, _, _ = raycast(F, chart, np.asarray([uv], float))
    S = S[0]
    N = normals(F, S[None])[0]
    T = np.array([1.0, 0, 0])
    T -= N * np.dot(N, T)
    T /= np.linalg.norm(T)
    B = np.cross(N, T)
    return S, np.stack([T, B, N], 1)


def pull_handle(F, coll, name, hx, hz, side, mat='CarPaint', size=(0.085, 0.016, 0.012)):
    """Pull handle over a dark finger recess. Returns (cutter, object)."""
    sc = side_chart(side)
    rec = rounded_poly([(hx - 0.095, hz - 0.026), (hx + 0.095, hz - 0.026), (hx + 0.095, hz + 0.022),
                        (hx - 0.095, hz + 0.022)], 0.02, 6)
    cut = P.opening_cutter(F, sc, rec, depth=0.010, chamfer=0.0015)
    S, Rm = surface_frame(F, sc, (hx, hz))
    ctr = S + Rm[:, 2] * 0.004

    def hf(Pw, ctr=ctr, Rm=Rm):
        L = (Pw - ctr) @ Rm
        return sd3_round_box(L, (0, 0, 0.004), size, 0.010)
    return cut, P.implicit_part(name, hf, (ctr - 0.12, ctr + 0.12), 0.004, coll, mat, h0=0.016)


def flush_handle(F, hx, hz, side, w=0.20, h=0.034, r=0.012):
    """Flush (pop-out) handle: just its shut line, as a closed groove cutter."""
    from .surf import ribbon_cutter
    poly = rounded_poly([(hx - w / 2, hz - h / 2), (hx + w / 2, hz - h / 2), (hx + w / 2, hz + h / 2),
                         (hx - w / 2, hz + h / 2)], r, 6)
    return ribbon_cutter(F, side_chart(side), poly, closed=True, width=0.003, depth=0.006)


def flap(F, cx, cz, hw, hh, r, side):
    from .surf import ribbon_cutter
    poly = rounded_poly([(cx - hw, cz - hh), (cx + hw, cz - hh), (cx + hw, cz + hh), (cx - hw, cz + hh)], r, 6)
    return ribbon_cutter(F, side_chart(side), poly, closed=True)


# --------------------------------------------------------------------------------- sills etc.
def sill_skirt(F, coll, name, side, x0, x1, z, prof=None, mat='CarTrim', n=60, out=0.004):
    sc = side_chart(side)
    xs = np.linspace(x0, x1, n)
    S, _, ok = raycast(F, sc, np.stack([xs, np.full_like(xs, z)], 1))
    path = S + np.array([0, side * out, 0])
    prof = prof or [(-0.016, -0.035), (0.010, -0.035), (0.012, 0.012), (-0.016, 0.016)]
    prof = [(a * side, b) for a, b in prof][::side]
    V, Fc = P.sweep(path, prof, up=(0, 0, 1))
    return P.mesh(name, V, Fc, coll, mat, angle=40), path


def underglow(coll, name, side, x0, x1, y, z, n=40):
    xs = np.linspace(x0, x1, n)
    ug = np.stack([xs, np.full_like(xs, side * y), np.full_like(xs, z)], 1)
    V, Fc = P.sweep(ug, P.rect_profile(0.014, 0.006))
    return P.mesh(name, V, Fc, coll, 'CarUnderglow', smooth=False)


def plate(F, coll, car, where, z, d, y=0.0, w=0.52, h=0.11, plinth=True):
    """Blank dark number plate (CarPlate) with a thin bright border, on an optional black plinth."""
    ch = front_chart() if where == 'front' else rear_chart()
    S, _, _ = raycast(F, ch, np.array([[y, z]]))
    Dv = ch.D
    base = S[0] + Dv * d
    objs = []

    def slab(pw, ph, t, off, r=0.008):
        ctr = base + Dv * off
        prof = rounded_poly([(-pw / 2, -ph / 2), (pw / 2, -ph / 2), (pw / 2, ph / 2), (-pw / 2, ph / 2)], r, 4)
        V = [ctr + np.array([0, u, v]) - Dv * (t if k else 0) for k in (0, 1) for u, v in prof]
        m = len(prof)
        Fc = [list(range(m)), [m + i for i in range(m)][::-1]]
        Fc += [[i, (i + 1) % m, m + (i + 1) % m, m + i] for i in range(m)]
        V = np.array(V)
        return V, _orient_outward(V, Fc), prof, ctr
    V, Fc, _, _ = slab(w, h, 0.004, -0.005)
    objs.append(P.mesh(f'{car}_{where}_plate', V, Fc, coll, 'CarPlate', smooth=False))
    if plinth:
        V, Fc, _, _ = slab(w + 0.02, h + 0.018, 0.008, 0.0)
        objs.append(P.mesh(f'{car}_{where}_plinth', V, Fc, coll, 'CarTrim', smooth=False))
    # raised border ring
    ctr = base + Dv * -0.0065
    lo = rounded_poly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], 0.008, 4)
    li = rounded_poly([(-w / 2 + 0.007, -h / 2 + 0.007), (w / 2 - 0.007, -h / 2 + 0.007), (w / 2 - 0.007, h / 2 - 0.007),
                       (-w / 2 + 0.007, h / 2 - 0.007)], 0.004, 4)
    m = len(lo)
    V = [ctr + np.array([0, u, v]) for u, v in lo] + [ctr + np.array([0, u, v]) for u, v in li]
    V += [ctr + Dv * 0.003 + np.array([0, u, v]) for u, v in lo] + [ctr + Dv * 0.003 + np.array([0, u, v]) for u, v in li]
    Fc = []
    for i in range(m):
        j = (i + 1) % m
        Fc += [[i, j, m + j, m + i], [2 * m + i, 3 * m + i, 3 * m + j, 2 * m + j],
               [i, 2 * m + i, 2 * m + j, j], [m + i, m + j, 3 * m + j, 3 * m + i]]
    V = np.array(V)
    objs.append(P.mesh(f'{car}_{where}_plateborder', V, _orient_outward(V, Fc), coll, 'CarChrome', smooth=False))
    return objs


def underbody(coll, name, half_poly, z):
    from mathutils.geometry import tessellate_polygon
    from mathutils import Vector
    poly = list(half_poly) + [(x, -y) for x, y in reversed(half_poly)]
    tris = tessellate_polygon([[Vector((x, y, 0)) for x, y in poly]])
    V = np.array([(x, y, z) for x, y in poly])
    Fc = [list(t) for t in tris]
    a, b, c = V[Fc[0][0]], V[Fc[0][1]], V[Fc[0][2]]
    if np.cross(b - a, c - a)[2] > 0:
        Fc = [f[::-1] for f in Fc]
    return P.mesh(name, V, Fc, coll, 'CarTrim', smooth=False)


def exhaust_tip(F, coll, name, y, z, r=0.036, length=0.10, x_out=None, oval=1.0):
    ch = rear_chart()
    if x_out is None:
        S, _, _ = raycast(F, ch, np.array([[y, z + r + 0.03]]))
        x_out = S[0, 0] - 0.012
    k = r / 0.036
    prof = [(0.026 * k, -length), (0.031 * k, -length), (0.034 * k, -0.01), (0.036 * k, 0.0), (0.033 * k, 0.004),
            (0.029 * k, 0.0), (0.027 * k, -0.03)]
    V, Fc = P.lathe([(rr, -hh) for rr, hh in prof], 40, 'x')
    Vd, Fd = P.lathe([(0.0, 0.05), (0.027 * k, 0.05)], 24, 'x')
    for A in (V, Vd):
        A[:, 2] *= oval
        A[:, 0] += x_out
        A[:, 1] += y
        A[:, 2] += z
    return [P.mesh(name, V, Fc, coll, 'CarChrome'), P.mesh(name + '_in', Vd, Fd, coll, 'CarTrim', smooth=False)]


def fins(xz_prof, ys, thick=0.006):
    """Vertical fins: side profile [(x, z), ...] (closed, 4+ points) extruded +-thick/2 at each y."""
    out = []
    m = len(xz_prof)
    for y in ys:
        V = [(px, y - thick / 2, pz) for px, pz in xz_prof] + [(px, y + thick / 2, pz) for px, pz in xz_prof]
        Fc = [list(range(m)), [m + i for i in range(m)][::-1]]
        Fc += [[i, (i + 1) % m, m + (i + 1) % m, m + i] for i in range(m)]
        V = np.array(V)
        out.append((V, _orient_outward(V, Fc)))
    return P.merge_meshes(out)


# --------------------------------------------------------------------------------- driver
LIGHT_MATS = {'CarHeadlight', 'CarDRL', 'CarTaillight', 'CarIndicator', 'CarLampHousing', 'CarUnderglow'}


def group_of(o):
    from .bl import base
    names = {base(m.name) for m in o.data.materials if m}
    if 'CarGlass' in names:
        return 'glass'
    if names == {'CarInterior'}:
        return 'interior'
    if names & LIGHT_MATS:
        return 'lights'
    if names <= {'CarPaint', 'CarPaintAccent'}:
        return 'body_ext'
    return 'trim'


def shape_key(mod):
    """Cache key for the body mesh: library + the module's shape section (above 'panel layout')."""
    import inspect
    import carlib.sdf, carlib.body, carlib.mesher
    lib = ''.join(inspect.getsource(m) for m in (carlib.sdf, carlib.body, carlib.mesher))
    src = inspect.getsource(mod)
    return lib + src.split('# ------------------------------------------------------------------------------- panel layout')[0]


def build_car(mod, export=True, h=0.0125, log=None):
    import time
    from . import bl, build as B, wheels as Wh, export as E, materials as M
    t0 = time.time()
    name = mod.NAME
    M.all_mats()
    M.set_paint(mod.PAINT)
    for k, v in getattr(mod, 'MAT_TUNE', {}).items():
        M.tune(k, **v)
    coll = bl.clear_coll(f'Car_{name}')
    F = mod.shell_field()
    cuts, objs = [], []
    for fn in mod.BUILDERS:
        c, o = fn(F, coll)
        cuts += c
        objs += o
    cuts = mod.cutters(F) + cuts
    log = {} if log is None else log
    body = B.build_shell(f'{name}_body', F, mod.BBOX, h, coll, h0=h * 8, curv=0.05, cutters=cuts,
                         floor_z=mod.FLOOR_Z, log=log, cache_key=shape_key(mod))
    spec_f = mod.wheel_spec()
    spec_r = mod.wheel_spec_rear() if hasattr(mod, 'wheel_spec_rear') else spec_f
    wy_f = getattr(mod, 'WHEEL_Y_F', mod.WHEEL_Y)
    wy_r = getattr(mod, 'WHEEL_Y_R', mod.WHEEL_Y)
    wheels, calipers = {}, {}
    for k, (x, y, spec) in {'FL': (mod.AXF, wy_f, spec_f), 'FR': (mod.AXF, -wy_f, spec_f),
                            'RL': (mod.AXR, wy_r, spec_r), 'RR': (mod.AXR, -wy_r, spec_r)}.items():
        s = 1 if y > 0 else -1
        w = Wh.build_wheel(f'{name}_wheel_{k}', spec, coll, side=s)
        w.location = (x, y, spec.R)
        wheels[k] = w
        cl = Wh.build_caliper(f'{name}_caliper_{k}', spec, coll, side=s, front=k[0] == 'F')
        cl.location = (x, y, spec.R)
        calipers[k] = cl
    from . import cabin, lod
    if hasattr(mod, 'CABIN'):
        objs += cabin.build_cabin(F, coll, name, mod.CABIN, getattr(mod, 'DLO_FRAME', None))
    if hasattr(mod, 'WS_FRAME') and getattr(mod, 'WIPERS', True) is not None:
        objs += cabin.build_wipers(F, coll, name, mod.WS_FRAME, **(getattr(mod, 'WIPERS', None) or {}))
    groups = {}
    for o in objs:
        groups.setdefault(group_of(o), []).append(o)
    out = E.assemble(name, coll, body, wheels, calipers, groups)
    log['build_s'] = time.time() - t0
    lod.optimize(name, out['root'], coll, getattr(mod, 'BUDGET0', None), getattr(mod, 'BUDGET1', None), log=log)
    log['lod_s'] = time.time() - t0 - log['build_s']
    if export:
        path, size = E.export_glb(name)
        log['glb'] = E.validate(path, name)
    return log


# --------------------------------------------------------------------------------- outline helpers
def inset(poly, d):
    """Offset a closed polygon inwards by ~d (vertex bisector offset; fine for gently convex outlines)."""
    P_ = np.asarray(poly, float)
    if _poly_area(P_) < 0:
        P_ = P_[::-1]
        flip = True
    else:
        flip = False
    a = P_ - np.roll(P_, 1, 0)
    b = np.roll(P_, -1, 0) - P_
    na = np.stack([-a[:, 1], a[:, 0]], 1) / np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.stack([-b[:, 1], b[:, 0]], 1) / np.linalg.norm(b, axis=1, keepdims=True)
    n = na + nb
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    c = np.maximum((n * na).sum(1), 0.35)
    out = P_ + n * (d / c)[:, None]
    return out[::-1] if flip else out


def clip_x(poly, lo=-1e9, hi=1e9):
    """Sutherland-Hodgman clip of a closed (x, z) polygon to lo <= x <= hi."""
    def clip(pts, keep, edge):
        out = []
        for i in range(len(pts)):
            p, q = pts[i - 1], pts[i]
            kp, kq = keep(p), keep(q)
            if kq:
                if not kp:
                    t = (edge - p[0]) / (q[0] - p[0])
                    out.append((edge, p[1] + t * (q[1] - p[1])))
                out.append(tuple(q))
            elif kp:
                t = (edge - p[0]) / (q[0] - p[0])
                out.append((edge, p[1] + t * (q[1] - p[1])))
        return out
    pts = [tuple(p) for p in poly]
    pts = clip(pts, lambda p: p[0] >= lo, lo)
    pts = clip(pts, lambda p: p[0] <= hi, hi)
    return np.array(pts)


def panes_split(frame, pillars, gap=0.016, w=0.07):
    """Glass panes for a DLO frame: inset by `gap` and split at the given pillar x positions."""
    g = inset(frame, gap)
    edges = [-1e9] + sorted(pillars) + [1e9]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        lo = a + w / 2 if a > -1e8 else a
        hi = b - w / 2 if b < 1e8 else b
        p = clip_x(g, lo, hi)
        if len(p) >= 3 and abs(_poly_area(p)) > 1e-3:
            out.append(p)
    return out


def bumper_bar(F, coll, name, z, x_end, prof, front=True, mat='CarChrome', standoff=0.0, n=90):
    """Sweep a profile around the nose (or tail) at height z, from flank to flank (x_end)."""
    from .surf import WrapChart
    wch = WrapChart(F, z, 1.3 if front else -1.3, front=front)
    s_end = float(wch.s_of_x(x_end))
    ss = np.linspace(0, s_end, n)
    S, _, _ = raycast(F, wch, np.stack([ss, np.full_like(ss, z)], 1))
    _, D = wch.rays(np.stack([ss, np.full_like(ss, z)], 1))
    S = S - D * standoff
    Sm = S[::-1].copy()
    Sm[:, 1] *= -1
    path = np.vstack([Sm[:-1], S])
    V, Fc = P.sweep(path, prof, up=(0, 0, 1))
    return solid(name, V, Fc, coll, mat, angle=40)


def round_lamp(F, chart, uv, axis, r, coll, name, lens='CarHeadlight', bezel='CarChrome', depth=0.02):
    """Round sealed-beam style lamp: projector + chrome bezel, recessed `depth` into the surface."""
    S, D, N = P.chart_curve(F, chart, [uv], depth=depth)
    ax = np.asarray(axis, float)
    ax /= np.linalg.norm(ax)
    objs = []
    for i, (V, Fc, m) in enumerate(P.projector(S[0], ax, r=r * 0.78, length=0.03, lens_mat=lens)):
        objs.append(P.mesh(f'{name}_u{i}', V, Fc, coll, m))
    Vb, Fb = P.lathe([(r * 0.80, 0.006), (r * 1.0, 0.002), (r * 1.12, -0.010), (r * 1.2, -0.03)], 40, 'x')
    Vb = Vb @ P._rot_x_to(ax).T + S[0]
    objs.append(P.mesh(f'{name}_bezel', Vb, Fb, coll, bezel))
    return objs


def std_glazing(F, coll, car, dlo_frame, pillars, ws_frame, rg_frame=None, rg_chart=None, gap=0.016):
    """Side DLOs (split at `pillars`), windscreen and optional rear glass. Returns (cuts, objs)."""
    from .parts import glazing
    from .surf import top_chart
    cuts, objs = [], []
    panes = panes_split(dlo_frame, pillars, gap)
    for s in (1, -1):
        c, o = glazing(f'{car}_dlo_{tag(s)}', F, side_chart(s), dlo_frame, panes, coll)
        cuts.append(c)
        objs += o
    ws = sym(ws_frame)
    c, o = glazing(f'{car}_ws', F, top_chart(), ws, [inset(ws, gap)], coll, frame_depth=0.006)
    cuts.append(c)
    objs += o
    if rg_frame is not None:
        rg = sym(rg_frame) if rg_chart is None else sym(rg_frame, 0)
        c, o = glazing(f'{car}_rg', F, rg_chart or top_chart(), rg, [inset(rg, gap)], coll, frame_depth=0.006)
        cuts.append(c)
        objs += o
    return cuts, objs
