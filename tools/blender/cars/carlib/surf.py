"""Surface-attached construction tools: charts, ray projection onto F = 0, patches (glass, frames,
lamp lenses) and boolean cutters (panel gaps, window/lamp/grille openings).

A Chart is a 2D drawing plane with a projection direction D pointing *into* the body, e.g. the
left side elevation uses uv = (x, z) and D = -Y. Outlines authored in chart coordinates are
projected onto the analytic body surface, so every cut follows the surface exactly.
"""
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt, tessellate_polygon
from .sdf import normals as fnormals, sd_polygon, resample_closed, resample_open


class Chart:
    """Planar chart: uv -> ray origin O + u*U + v*V, direction D (into the body)."""

    def __init__(self, origin, U, V, D):
        self.O = np.asarray(origin, float)
        self.U = np.asarray(U, float)
        self.V = np.asarray(V, float)
        self.D = np.asarray(D, float) / np.linalg.norm(D)

    def rays(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        P0 = self.O + uv[:, :1] * self.U + uv[:, 1:2] * self.V
        return P0, np.broadcast_to(self.D, P0.shape).copy()

    def mirrored(self):
        """Mirror across the XZ plane (left side -> right side)."""
        f = np.array([1, -1, 1.0])
        return Chart(self.O * f, self.U * f, self.V * f, self.D * f)


class WrapChart:
    """Chart wrapped around a plan-view corner of the body (for lamps/intakes that wrap from the
    nose/tail onto the flank). uv = (s, z): s is arc length along the body's plan section at height
    z0 (s = 0 on the centre line, s > 0 towards +Y), rays are horizontal and normal to that section."""

    def __init__(self, F, z0, center_x, front=True, sign=1, phi_max=100.0, n=720, standoff=0.35):
        cx = center_x
        phis = np.radians(np.linspace(0, phi_max, n))
        dirx = np.cos(phis) * (1 if front else -1)
        diry = np.sin(phis)
        R = 3.5
        P0 = np.stack([cx + R * dirx, R * diry, np.full(n, z0)], 1)
        D = -np.stack([dirx, diry, np.zeros(n)], 1)
        P, t, ok = raycast_rays(F, P0, D)
        P = P[ok]
        # smooth the outline a little and compute arc length + outward normals in plan
        xy = P[:, :2]
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        tang = np.gradient(xy, s, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        nrm = np.stack([tang[:, 1], -tang[:, 0]], 1) * (1 if front else -1)
        # make sure normals point outward (away from the centre)
        out = xy - np.array([cx, 0])
        flip = (nrm * out).sum(1) < 0
        nrm[flip] *= -1
        self.s, self.xy, self.nrm, self.sign, self.standoff = s, xy, nrm, sign, standoff
        self.front = front

    def _interp(self, s):
        s = np.abs(s)
        x = np.interp(s, self.s, self.xy[:, 0])
        y = np.interp(s, self.s, self.xy[:, 1])
        nx = np.interp(s, self.s, self.nrm[:, 0])
        ny = np.interp(s, self.s, self.nrm[:, 1])
        ln = np.hypot(nx, ny)
        return x, y, nx / ln, ny / ln

    def rays(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        x, y, nx, ny = self._interp(uv[:, 0])
        y = y * self.sign
        ny = ny * self.sign
        P0 = np.stack([x + nx * self.standoff, y + ny * self.standoff, uv[:, 1]], 1)
        D = -np.stack([nx, ny, np.zeros_like(nx)], 1)
        return P0, D

    def s_of_y(self, y):
        """Arc length at the nose/tail portion where the section reaches |y|."""
        return np.interp(np.abs(y), self.xy[:, 1], self.s)

    def s_of_x(self, x):
        """Arc length on the flank portion at longitudinal position x."""
        xs = self.xy[:, 0]
        k = np.argmax(self.xy[:, 1])
        xs_f = xs[:k + 1]
        ss = self.s[:k + 1]
        order = np.argsort(xs_f)
        return np.interp(x, xs_f[order], ss[order])

    def uv(self, pts):
        """Convert ('y', y, z) / ('x', x, z) tagged points into chart uv."""
        out = []
        for tag, a, z in pts:
            out.append((float(self.s_of_y(a)) if tag == 'y' else float(self.s_of_x(a)), z))
        return np.array(out)

    def mirrored(self):
        c = WrapChart.__new__(WrapChart)
        c.__dict__.update(self.__dict__)
        c.sign = -self.sign
        return c


def side_chart(sign=1, dist=1.6):
    return Chart((0, sign * dist, 0), (1, 0, 0), (0, 0, 1), (0, -sign, 0))


def top_chart(height=2.5):
    return Chart((0, 0, height), (1, 0, 0), (0, 1, 0), (0, 0, -1))


def front_chart(dist=3.0):
    # uv = (y, z), looking at the nose from the front (into -X)
    return Chart((dist, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0))


def rear_chart(dist=3.0):
    return Chart((-dist, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))


def tilted_chart(origin, U, V):
    """Chart with D = -(U x V) normalised (U, V need not be axis aligned)."""
    U = np.asarray(U, float) / np.linalg.norm(U)
    V = np.asarray(V, float)
    V = V - U * np.dot(U, V)
    V /= np.linalg.norm(V)
    D = -np.cross(U, V)
    return Chart(origin, U, V, D)


def raycast_rays(F, P0, D, smax=3.5, step=0.01, iters=30):
    n = len(P0)
    t_lo = np.zeros(n)
    t_hi = np.full(n, np.nan)
    active = F(P0) > 0
    t = 0.0
    while t < smax and np.any(active & np.isnan(t_hi)):
        t += step
        idx = np.where(active & np.isnan(t_hi))[0]
        f = F(P0[idx] + t * D[idx])
        hit = f <= 0
        t_hi[idx[hit]] = t
        t_lo[idx[~hit]] = t
    ok = ~np.isnan(t_hi)
    lo = t_lo.copy()
    hi = np.where(ok, t_hi, t_lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = F(P0 + mid[:, None] * D)
        inside = f <= 0
        hi = np.where(inside, mid, hi)
        lo = np.where(inside, lo, mid)
    tt = 0.5 * (lo + hi)
    return P0 + tt[:, None] * D, tt, ok


def raycast(F, chart, uv, **kw):
    """Hit points of the chart rays with F=0 (first crossing). Returns (P, t, ok)."""
    P0, D = chart.rays(uv)
    return raycast_rays(F, P0, D, **kw)


def ray_dirs(chart, uv):
    return chart.rays(uv)[1]


def _orient_outward(V, faces):
    """Flip all faces if the closed mesh has negative signed volume."""
    vol = 0.0
    for f in faces:
        a = V[f[0]]
        for k in range(1, len(f) - 1):
            vol += np.dot(a, np.cross(V[f[k]], V[f[k + 1]]))
    if vol < 0:
        return [list(reversed(f)) for f in faces]
    return faces


def _poly_area(uv):
    x, y = uv[:, 0], uv[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _outward_perp(uv):
    """Per-vertex outward normal (2D) of a closed polygon."""
    t = np.roll(uv, -1, 0) - np.roll(uv, 1, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    perp = np.stack([t[:, 1], -t[:, 0]], 1)
    if _poly_area(uv) < 0:
        perp = -perp
    return perp


def cdt_fill(uv_b, h, margin=0.6):
    """Constrained Delaunay fill of a closed uv polygon with an interior lattice (no slivers).
    Returns (U, tris, boundary_index_list)."""
    lo, hi = uv_b.min(0), uv_b.max(0)
    gu, gv = np.meshgrid(np.arange(lo[0] + h / 2, hi[0], h), np.arange(lo[1] + h / 2, hi[1], h * 0.866))
    gu = gu + (np.arange(gu.shape[0])[:, None] % 2) * h / 2
    G = np.stack([gu.ravel(), gv.ravel()], 1)
    if len(G):
        G = G[sd_polygon(G[:, 0], G[:, 1], uv_b) < -margin * h]
    if _poly_area(uv_b) < 0:
        raise ValueError('cdt_fill expects a CCW outline')
    pts = list(uv_b) + list(G)
    m = len(uv_b)
    vc, ec, fc, ov, oe, of = delaunay_2d_cdt([Vector(p) for p in pts], [], [list(range(m))], 1, 1e-9)
    U = np.array([[v.x, v.y] for v in vc])
    tris = np.array([f for f in fc if len(f) == 3])
    inv = {}
    for out_i, origs in enumerate(ov):
        for o_ in origs:
            inv[o_] = out_i
    bidx = [inv[i] for i in range(m)]
    return U, tris, bidx


def prism_cutter(F, chart, outline, depth=0.06, out=0.08, chamfer=0.0, step=0.004, mat_wall=0, mat_chamfer=1,
                 depth_fn=None, cap_h=0.03, mat_inner=None):
    """Closed cutter solid for a closed chart outline. Returns (V, faces, face_mats).
    Walls run along the chart rays; an optional 45-degree chamfer at the surface (faces tagged
    mat_chamfer) gives the opening a small bevelled edge. Caps are CDT-filled (sliver free):
    the outer cap lies on the ray origins, the inner cap follows the surface `depth` deep."""
    uv = resample_closed(outline, step)
    if _poly_area(uv) < 0:
        uv = uv[::-1]
    U, tris, bidx = cdt_fill(uv, cap_h)
    S_all, _, ok_all = raycast(F, chart, U)
    P0_all, D_all = chart.rays(U)
    n = len(uv)
    S, D = S_all[bidx], D_all[bidx]
    nu = len(U)
    # vertex blocks: [outer cap (all U)] [chamfer top ring] [chamfer bottom ring] [inner cap (all U)]
    blocks = [P0_all]
    ring_ids = [np.array(bidx)]
    if chamfer > 0:
        perp = _outward_perp(uv)
        S2, _, _ = raycast(F, chart, uv + perp * chamfer)
        P02, D2 = chart.rays(uv + perp * chamfer)
        blocks[0] = P0_all.copy()
        blocks[0][bidx] = P02            # outer cap boundary sits on the chamfer-offset rays
        blocks.append(S2 - D2 * 0.0015)
        ring_ids.append(np.arange(n) + nu)
        blocks.append(S + D * chamfer)
        ring_ids.append(np.arange(n) + nu + n)
        base = nu + 2 * n
    else:
        base = nu
    dd = depth if depth_fn is None else depth_fn(S_all)
    inner = S_all + D_all * (np.asarray(dd)[:, None] if np.ndim(dd) else dd)
    blocks.append(inner)
    ring_ids.append(np.array(bidx) + base)
    V = np.vstack(blocks)
    faces, mats = [], []
    # wall orientation: normal must point away from the outline interior
    Dm = D.mean(0)
    cen = S.mean(0)
    A0, B0 = ring_ids[0], ring_ids[1]
    q = [A0[0], A0[1], B0[1]]
    wn = np.cross(V[q[1]] - V[q[0]], V[q[2]] - V[q[1]])
    mid = (V[A0[0]] + V[A0[1]]) / 2
    radial = mid - cen
    radial -= Dm * np.dot(radial, Dm)
    flip_w = np.dot(wn, radial) < 0
    for r in range(len(ring_ids) - 1):
        A, B = ring_ids[r], ring_ids[r + 1]
        m_ = mat_chamfer if (chamfer > 0 and r == 1) else mat_wall
        for i in range(n):
            j = (i + 1) % n
            f_ = [int(A[i]), int(A[j]), int(B[j]), int(B[i])]
            faces.append(f_[::-1] if flip_w else f_)
            mats.append(m_)
    t0 = tris[0]
    cn = np.cross(V[t0[1]] - V[t0[0]], V[t0[2]] - V[t0[0]])
    outer_ok = np.dot(cn, Dm) < 0          # outer cap must face against D (towards the viewer)
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        faces.append([a, b, c] if outer_ok else [c, b, a])
        mats.append(mat_wall)
        faces.append([base + c, base + b, base + a] if outer_ok else [base + a, base + b, base + c])
        mats.append(mat_wall if mat_inner is None else mat_inner)
    return V, faces, mats


def _chaikin(P, iters=3, closed=False):
    P = np.asarray(P, float)
    for _ in range(iters):
        if closed:
            Q = np.roll(P, -1, 0)
            P = np.stack([0.75 * P + 0.25 * Q, 0.25 * P + 0.75 * Q], 1).reshape(-1, P.shape[1])
        else:
            a, b = P[:-1], P[1:]
            mid = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, P.shape[1])
            P = np.vstack([P[:1], mid, P[-1:]])
    return P


def ribbon_cutter(F, chart, curve, width=0.0035, depth=0.007, chamfer=0.0012, out=0.006, step=0.004,
                  mat_wall=0, mat_chamfer=1, extend=(0.0, 0.0), closed=False):
    """Closed swept solid along a chart curve (panel shut line / groove). closed=True sweeps a
    loop (e.g. a fuel flap outline) into a torus-like solid."""
    uv = _chaikin(curve, 3, closed)
    uv = resample_closed(uv, step) if closed else resample_open(uv, step)
    if extend[0] > 0:
        d = uv[0] - uv[1]
        uv = np.vstack([uv[0] + d / np.linalg.norm(d) * extend[0], uv])
    if extend[1] > 0:
        d = uv[-1] - uv[-2]
        uv = np.vstack([uv, uv[-1] + d / np.linalg.norm(d) * extend[1]])
    S, _, ok = raycast(F, chart, uv)
    N = fnormals(F, S)
    T = (np.roll(S, -1, 0) - np.roll(S, 1, 0)) if closed else np.gradient(S, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    B = np.cross(N, T)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    w = width / 2
    wc = w + chamfer
    prof = [(-wc, out), (-wc, 0.0012), (-w, -chamfer), (-w, -depth), (w, -depth), (w, -chamfer), (wc, 0.0012), (wc, out)]
    pm = [mat_wall, mat_chamfer, mat_wall, mat_wall, mat_wall, mat_chamfer, mat_wall, mat_wall]
    k = len(prof)
    n = len(S)
    V = np.zeros((n * k, 3))
    for j, (b, h) in enumerate(prof):
        V[j::k] = S + B * b + N * h
    faces, mats = [], []
    for i in range(n if closed else n - 1):
        i2 = (i + 1) % n
        for j in range(k):
            jj = (j + 1) % k
            faces.append([i * k + j, i * k + jj, i2 * k + jj, i2 * k + j])
            mats.append(pm[j])
    if not closed:
        faces.append(list(range(k))[::-1])
        mats.append(mat_wall)
        faces.append([(n - 1) * k + j for j in range(k)])
        mats.append(mat_wall)
    fo = _orient_outward(V, faces)
    return V, fo, mats


def patch(F, chart, outline, offset=0.0, hole=None, h=0.02, step=0.006, normal_offset=True, grid=True, return_loop=False,
          holes=None):
    """Surface patch over a closed chart outline (optionally with a hole), lifted onto F=0 and
    pushed `offset` metres inward. Returns (V, tris, N) with analytic normals N."""
    uv_o = resample_closed(outline, step)
    if _poly_area(uv_o) < 0:
        uv_o = uv_o[::-1]
    loops = [uv_o]
    holes = list(holes or []) + ([hole] if hole is not None else [])
    uv_hs = []
    for hl in holes:
        uv_h = resample_closed(hl, step)
        if _poly_area(uv_h) > 0:
            uv_h = uv_h[::-1]
        loops.append(uv_h)
        uv_hs.append(uv_h)
    pts = [p for lp in loops for p in lp]
    edges = []
    off = 0
    for lp in loops:
        m = len(lp)
        edges += [(off + i, off + (i + 1) % m) for i in range(m)]
        off += m
    if grid:
        lo = uv_o.min(0)
        hi = uv_o.max(0)
        gu, gv = np.meshgrid(np.arange(lo[0] + h / 2, hi[0], h), np.arange(lo[1] + h / 2, hi[1], h * 0.866))
        gu = gu + (np.arange(gu.shape[0])[:, None] % 2) * h / 2
        G = np.stack([gu.ravel(), gv.ravel()], 1)
        dist = sd_polygon(G[:, 0], G[:, 1], uv_o)
        keep = dist < -0.6 * h
        for uv_h in uv_hs:
            keep &= sd_polygon(G[:, 0], G[:, 1], uv_h) > 0.6 * h
        pts += list(G[keep])
    faces_in = [list(range(len(uv_o)))]
    vc, ec, fc, ov, oe, of = delaunay_2d_cdt([Vector(p) for p in pts], edges, faces_in, 1, 1e-9)
    U = np.array([[v.x, v.y] for v in vc])
    inv = {}
    for out_i, origs in enumerate(ov):
        for o_ in origs:
            inv[o_] = out_i
    outer_loop = [inv[i] for i in range(len(uv_o)) if i in inv]
    tris = np.array([f for f in fc if len(f) == 3])
    for uv_h in uv_hs:
        cen = U[tris].mean(1)
        tris = tris[sd_polygon(cen[:, 0], cen[:, 1], uv_h) > 0]
    S, _, ok = raycast(F, chart, U)
    N = fnormals(F, S)
    P = S - N * offset if normal_offset else S + ray_dirs(chart, U) * offset
    # orient triangles so their normals agree with N
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    flip = (fn * N[tris[:, 0]]).sum(1) < 0
    tris[flip] = tris[flip][:, ::-1]
    if return_loop:
        return P, tris, N, outer_loop
    return P, tris, N


def check_closed(V, faces, overlaps=True):
    """Diagnostics for a cutter: (#non-manifold edges, #inconsistently wound edges, #self-overlaps, volume)."""
    from collections import Counter
    import bmesh
    from mathutils.bvhtree import BVHTree
    directed = Counter()
    for f in faces:
        for i in range(len(f)):
            directed[(f[i], f[(i + 1) % len(f)])] += 1
    und = Counter()
    for (a, b), c in directed.items():
        und[tuple(sorted((a, b)))] += c
    nonman = sum(1 for c in und.values() if c != 2)
    incons = sum(1 for (a, b), c in directed.items() if c > 1 or (b, a) not in directed)
    ov = 0
    vol = 0.0
    if overlaps:
        bm = bmesh.new()
        vs = [bm.verts.new(v) for v in V]
        for f in faces:
            try:
                bm.faces.new([vs[k] for k in f])
            except Exception:
                pass
        bm.faces.ensure_lookup_table()
        tree = BVHTree.FromBMesh(bm)
        ov = len(tree.overlap(tree))
        vol = bm.calc_volume(signed=True)
        bm.free()
    return nonman, incons, ov, vol
