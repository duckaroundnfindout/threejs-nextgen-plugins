"""Reusable car parts built against an implicit body field F.

Every builder returns Blender objects (already linked into `coll`) and/or boolean cutter tuples
(V, faces, face_material_index) for the body shell (index 0 = wall material, 1 = paint chamfer).
"""
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
from mathutils.geometry import delaunay_2d_cdt
from . import bl, materials as M, mesher
from .sdf import resample_closed, resample_open, sd_polygon, normals as fnormals
from .surf import raycast, ray_dirs, prism_cutter, patch, _poly_area, _orient_outward


# ----------------------------------------------------------------------------------- helpers
def obj_from_tris(name, P, T, N, coll, mat, extra=None):
    """Triangle mesh with explicit per-vertex normals (used for surface-following patches)."""
    o = bl.mesh_from_np(name, P, np.asarray(T), coll, mats=[M.get(mat)])
    me = o.data
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', lv)
    me.normals_split_custom_set([tuple(v) for v in N[lv]])
    return o


def set_vertex_normals(o, N):
    me = o.data
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', lv)
    me.normals_split_custom_set([tuple(v) for v in np.asarray(N)[lv]])


def edge_band(P_top, P_bot, closed=True):
    """Quad strip between two matching boundary loops."""
    n = len(P_top)
    V = np.vstack([P_top, P_bot])
    F = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        F.append([i, j, n + j, n + i])
    return V, np.array(F)


def boundary_loop(T, nverts):
    """Ordered boundary vertex loop of a triangle patch (single boundary assumed for outer)."""
    from collections import defaultdict
    cnt = defaultdict(int)
    for a, b, c in T:
        for e in ((a, b), (b, c), (c, a)):
            cnt[tuple(sorted(e))] += 1
    nxt = {}
    for a, b, c in T:
        for e in ((a, b), (b, c), (c, a)):
            if cnt[tuple(sorted(e))] == 1:
                nxt[e[0]] = e[1]
    loops = []
    seen = set()
    for s in list(nxt):
        if s in seen:
            continue
        lp = [s]
        seen.add(s)
        k = nxt[s]
        while k != s and k not in seen:
            lp.append(k)
            seen.add(k)
            k = nxt[k]
        loops.append(lp)
    return loops


def implicit_part(name, F, bbox, h, coll, mat, h0=None, curv=0.0, relax=(60, 20, 8, 4, 3)):
    """Mesh a small closed implicit shape (mirror shell, handle, spoiler ...) with analytic normals."""
    h0 = h0 or h * 8
    # tighten the box to the actual solid so the initial quad box is not wastefully large
    lo, hi = np.asarray(bbox[0], float), np.asarray(bbox[1], float)
    g = [np.linspace(lo[k], hi[k], 40) for k in range(3)]
    G = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)
    inside = F(G) < 0
    if inside.any():
        cell = (hi - lo) / 39
        lo = np.maximum(lo, G[inside].min(0) - cell - h0 * 0.5)
        hi = np.minimum(hi, G[inside].max(0) + cell + h0 * 0.5)
    V, Q = mesher.mesh_implicit(F, lo, hi, h_target=h, h0=h0, curv=curv, relax_iters=relax)
    o = bl.mesh_from_np(name, V, Q, coll, mats=[M.get(mat)] if isinstance(mat, str) else mat)
    set_vertex_normals(o, fnormals(F, V))
    return o


# ----------------------------------------------------------------------------------- glazing
def glazing(name, F, chart, frame, panes, coll, frame_depth=0.0065, glass_depth=0.0028, cut_depth=0.03,
            chamfer=0.0018, frame_mat='CarTrim', h=0.03):
    """Window opening: body cutter (with painted chamfer), black surround floor, glass panes
    standing proud of the surround with a dark edge band. Returns (cutter, [objects])."""
    # the opening goes right through the shell (its floor faces are tagged CarHole and deleted after
    # the boolean) and the black surround is only a frame ring, so the cabin shows through the glass
    V_, F_, M_ = prism_cutter(F, chart, frame, depth=cut_depth, chamfer=chamfer, step=0.006, mat_inner=2)
    cutter = (V_, F_, M_, ('CarTrim', 'CarPaint', 'CarHole'))
    P, T, N = patch(F, chart, frame, offset=frame_depth, h=h, normal_offset=False, holes=[np.asarray(p_) for p_ in panes])
    objs = [obj_from_tris(f'{name}_surround', P, T, N, coll, frame_mat)]
    glass = []
    for i, pane in enumerate(panes):
        P, T, N, lp = patch(F, chart, pane, offset=glass_depth, h=h, normal_offset=False, return_loop=True)
        g = obj_from_tris(f'{name}_glass{i}', P, T, N, coll, 'CarGlass')
        # edge band down to the surround floor
        top = P[lp]
        D = ray_dirs(chart, np.zeros((len(lp), 2)))
        bot = top + D * (frame_depth - glass_depth + 0.0008)
        EV, EF = edge_band(top, bot)
        e = bl.mesh_from_np(f'{name}_gedge{i}', EV, EF, coll, mats=[M.get('CarTrim')], smooth=False)
        glass.append(g)
        objs += [g, e]
    return cutter, objs


# ------------------------------------------------------------------------------- sweeps etc.
def chart_curve(F, chart, uv, depth=0.0, step=None, closed=False):
    """Project a chart polyline onto the surface and push it `depth` along the ray direction."""
    uv = np.asarray(uv, float)
    if step:
        uv = resample_closed(uv, step) if closed else resample_open(uv, step)
    S, t, ok = raycast(F, chart, uv)
    D = ray_dirs(chart, uv)
    return S + D * depth, D, fnormals(F, S)


def sweep(path, profile, closed=False, up=None, cap=True, scale=None):
    """Sweep a closed 2D profile [(a, b), ...] along a 3D path. The profile's a-axis follows
    `up` x tangent (side), b-axis follows `up` (normal) where `up` is (n,3) or a constant."""
    P = np.asarray(path, float)
    n = len(P)
    T = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    if up is None:
        up = np.array([0, 0, 1.0])
    U = np.broadcast_to(np.asarray(up, float), P.shape).copy()
    U -= (U * T).sum(1)[:, None] * T
    bad = np.linalg.norm(U, axis=1) < 1e-6
    U[bad] = np.cross(T[bad], [1, 0, 0])
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    S = np.cross(U, T)
    prof = np.asarray(profile, float)
    k = len(prof)
    V = np.zeros((n * k, 3))
    for j, (a, b) in enumerate(prof):
        sc = 1.0 if scale is None else np.asarray(scale)[:, None]
        V[j::k] = P + (S * a + U * b) * sc
    F_ = []
    for i in range(n if closed else n - 1):
        i2 = (i + 1) % n
        for j in range(k):
            jj = (j + 1) % k
            F_.append([i * k + j, i2 * k + j, i2 * k + jj, i * k + jj])
    if cap and not closed:
        F_.append(list(range(k)))
        F_.append([(n - 1) * k + j for j in range(k)][::-1])
    return V, F_


def circle_profile(r, n=12):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(r * np.cos(t), r * np.sin(t)) for t in a]


def rect_profile(w, h, r=0.0, n=3):
    if r <= 0:
        return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    from .sdf import rounded_poly
    return [tuple(p) for p in rounded_poly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], r, n)]


def lathe(profile, n=48, axis='x', center=(0, 0, 0), a0=0.0, a1=2 * np.pi, close_ends=False):
    """Revolve a (radius, axial) polyline around an axis. Returns (V, faces)."""
    prof = np.asarray(profile, float)
    full = abs((a1 - a0) - 2 * np.pi) < 1e-9
    ang = np.linspace(a0, a1, n, endpoint=not full)
    m = len(prof)
    V = []
    for t in ang:
        c, s = np.cos(t), np.sin(t)
        for r, h in prof:
            if axis == 'x':
                V.append((h, r * c, r * s))
            elif axis == 'y':
                V.append((r * c, h, r * s))
            else:
                V.append((r * c, r * s, h))
    V = np.asarray(V) + np.asarray(center)
    F_ = []
    na = len(ang)
    for i in range(na if full else na - 1):
        i2 = (i + 1) % na
        for j in range(m - 1):
            F_.append([i * m + j, i * m + j + 1, i2 * m + j + 1, i2 * m + j])
    return V, F_


def mesh(name, V, faces, coll, mat, smooth=True, angle=35.0, face_mats=None):
    mats = [M.get(m) for m in (mat if isinstance(mat, (list, tuple)) else [mat])]
    o = bl.mesh_from(name, V, faces if not isinstance(faces, np.ndarray) else faces, coll, mats=mats,
                     face_mat=face_mats, smooth=smooth)
    if smooth:
        bl.auto_smooth(o, angle)
    return o


def merge_meshes(parts):
    """[(V, faces), ...] -> (V, faces)."""
    V, F_ = [], []
    off = 0
    for v, f in parts:
        V.append(np.asarray(v))
        F_ += [[i + off for i in face] for face in f]
        off += len(v)
    return np.vstack(V), F_


# ------------------------------------------------------------------------------- lamps
def lamp_cutter(F, chart, outline, depth=0.05, chamfer=0.0015, step=0.004):
    V, faces, mats = prism_cutter(F, chart, outline, depth=depth, chamfer=chamfer, step=step)
    return (V, faces, mats, ('CarLampHousing', 'CarPaint'))


def opening_cutter(F, chart, outline, depth=0.06, chamfer=0.0018, step=0.005, wall='CarTrim'):
    V, faces, mats = prism_cutter(F, chart, outline, depth=depth, chamfer=chamfer, step=step)
    return (V, faces, mats, (wall, 'CarPaint'))


def projector(center, axis, r=0.032, length=0.05, lens_mat='CarHeadlight', n=40):
    """Projector module: chrome bezel cup + emissive lens dome, facing `axis`. Returns list of
    (V, faces, mat)."""
    ax = np.asarray(axis, float)
    ax /= np.linalg.norm(ax)
    # build along +x then rotate
    cup = [(r * 1.35, -0.004), (r * 1.32, 0.0), (r * 1.05, -0.004), (r * 1.0, -0.012), (r * 0.98, -length)]
    Vc, Fc = lathe(cup, n, 'x')
    dome = [(r * 0.98 * np.cos(t), -0.012 + 0.010 * np.sin(t)) for t in np.linspace(0, np.pi / 2, 7)]
    dome[-1] = (0.0, dome[-1][1])
    Vd, Fd = lathe(dome, n, 'x')
    R = _rot_x_to(ax)
    c = np.asarray(center, float)
    return [((Vc @ R.T) + c, Fc, 'CarChrome'), ((Vd @ R.T) + c, Fd, lens_mat)]


def _rot_x_to(ax):
    ax = np.asarray(ax, float)
    ax /= np.linalg.norm(ax)
    x = np.array([1.0, 0, 0])
    v = np.cross(x, ax)
    s = np.linalg.norm(v)
    c = np.dot(x, ax)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([-1, -1, 1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


# ------------------------------------------------------------------------------- grilles
def hex_grille(F, chart, outline, cell=0.05, bar=0.008, depth=0.018, thick=0.012, margin=0.012, angle=0.0,
               step=0.005):
    """Honeycomb grille plate following the surface `depth` behind it. Returns (V, faces)."""
    uv_o = resample_closed(outline, step)
    if _poly_area(uv_o) < 0:
        uv_o = uv_o[::-1]
    lo, hi = uv_o.min(0), uv_o.max(0)
    R = cell / 2                       # circumradius of pointy-top hexagon
    w = np.sqrt(3) * R
    rows = []
    holes = []
    ri = R - bar / np.sqrt(3)          # hole circumradius
    j = 0
    v = lo[1] - R
    while v < hi[1] + R:
        u0 = lo[0] - w + (w / 2 if j % 2 else 0)
        u = u0
        while u < hi[0] + w:
            hx = [(u + ri * np.cos(np.pi / 6 + k * np.pi / 3), v + ri * np.sin(np.pi / 6 + k * np.pi / 3)) for k in range(6)]
            hx = np.array(hx)
            if np.all(sd_polygon(hx[:, 0], hx[:, 1], uv_o) < -margin):
                holes.append(hx)
            u += w
        v += 1.5 * R
        j += 1
    pts = list(uv_o)
    edges = [(i, (i + 1) % len(uv_o)) for i in range(len(uv_o))]
    off = len(uv_o)
    for hx in holes:
        pts += list(hx)
        edges += [(off + k, off + (k + 1) % 6) for k in range(6)]
        off += 6
    vc, ec, fc, ov, oe, of = delaunay_2d_cdt([Vector(p) for p in pts], edges, [], 0, 1e-7)
    U = np.array([[q.x, q.y] for q in vc])
    T = np.array([f for f in fc if len(f) == 3])
    cen = U[T].mean(1)
    keep = sd_polygon(cen[:, 0], cen[:, 1], uv_o) < 0
    for hx in holes:
        c = hx.mean(0)
        keep &= np.linalg.norm(cen - c, axis=1) > ri * 0.8
    T = T[keep]
    inv = {}
    for out_i, origs in enumerate(ov):
        for o_ in origs:
            inv[o_] = out_i
    S, _, ok = raycast(F, chart, U)
    D = ray_dirs(chart, U)
    front = S + D * depth
    back = S + D * (depth + thick)
    n = len(U)
    V = np.vstack([front, back])
    faces = [list(t) for t in T] + [[n + t[2], n + t[1], n + t[0]] for t in T]
    # walls: outline + hole loops
    loops = [[inv[i] for i in range(len(uv_o))]]
    off = len(uv_o)
    for hx in holes:
        loops.append([inv[off + k] for k in range(6)])
        off += 6
    for lp in loops:
        m = len(lp)
        for i in range(m):
            a, b = lp[i], lp[(i + 1) % m]
            faces.append([a, n + a, n + b, b])
    # orient front faces along -D (towards the viewer)
    Vt = V[np.array([f[:3] for f in faces[:len(T)]])]
    fn = np.cross(Vt[:, 1] - Vt[:, 0], Vt[:, 2] - Vt[:, 0])
    if np.mean((fn * -D[T[:, 0]]).sum(1)) < 0:
        faces = [f[::-1] for f in faces]
    return V, faces


def slat_grille(F, chart, outline, pitch=0.03, bar=0.008, depth=0.015, thick=0.02, axis=0, step=0.005):
    """Parallel bars clipped to an outline (horizontal: axis=1 -> bars run along u)."""
    uv_o = resample_closed(outline, step)
    lo, hi = uv_o.min(0), uv_o.max(0)
    parts = []
    k = 1 - axis
    v = lo[k] + pitch / 2
    while v < hi[k]:
        line = np.linspace(lo[axis] - 0.05, hi[axis] + 0.05, 200)
        pts = np.zeros((200, 2))
        pts[:, axis] = line
        pts[:, k] = v
        inside = sd_polygon(pts[:, 0], pts[:, 1], uv_o) < -0.004
        if inside.sum() > 3:
            seg = pts[inside]
            S, _, _ = raycast(F, chart, seg)
            D = ray_dirs(chart, seg)
            path = S + D * (depth + thick / 2)
            Vs, Fs = sweep(path, rect_profile(bar, thick), up=-D[0])
            parts.append((Vs, Fs))
        v += pitch
    return merge_meshes(parts) if parts else (np.zeros((0, 3)), [])
