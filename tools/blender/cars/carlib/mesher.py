"""Quad-dominant mesher for implicit surfaces F(P) = 0 (numpy only).

Strategy (multigrid): coarse quad box -> project onto F=0 -> tangential relaxation -> subdivide
-> project + relax -> ... until the target edge length. Gives an even, all-quad, closed mesh whose
vertices lie exactly on the analytic surface; final shading normals are taken from grad F, so
reflections are as smooth as the function itself.
"""
import numpy as np
from .sdf import grad


def quad_box(bmin, bmax, h):
    bmin = np.asarray(bmin, float)
    bmax = np.asarray(bmax, float)
    n = np.maximum(2, np.round((bmax - bmin) / h).astype(int))
    verts = []
    quads = []

    def face(axis, side, flip):
        u, v = [a for a in range(3) if a != axis]
        nu, nv = n[u], n[v]
        base = len(verts_cat[0]) if verts_cat else 0
        uu, vv = np.meshgrid(np.linspace(bmin[u], bmax[u], nu + 1), np.linspace(bmin[v], bmax[v], nv + 1), indexing='ij')
        P = np.zeros(((nu + 1) * (nv + 1), 3))
        P[:, u] = uu.ravel()
        P[:, v] = vv.ravel()
        P[:, axis] = bmax[axis] if side > 0 else bmin[axis]
        idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
        a = idx[:-1, :-1].ravel()
        b = idx[1:, :-1].ravel()
        c = idx[1:, 1:].ravel()
        d = idx[:-1, 1:].ravel()
        Q = np.stack([a, b, c, d], 1)
        if flip:
            Q = Q[:, ::-1]
        return P, Q

    verts_cat = []
    allP, allQ, off = [], [], 0
    # orientation: (u, v) cyclic order gives +axis normal when (axis, u, v) is a right-handed cycle
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        right = (u - axis) % 3 == 1  # (axis, u, v) cyclic
        for side in (1, -1):
            P, Q = face(axis, side, flip=(side > 0) != right)
            allP.append(P)
            allQ.append(Q + off)
            off += len(P)
    P = np.vstack(allP)
    Q = np.vstack(allQ)
    key = np.round((P - bmin) / h * 4).astype(np.int64)
    _, uniq, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return P[uniq], inv[Q]


def edges_of(Q):
    E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    E = np.sort(E, axis=1)
    E, inv = np.unique(E, axis=0, return_inverse=True)
    return E, inv.ravel().reshape(4, -1).T  # (nq, 4) edge index per quad side


def subdivide(V, Q):
    """Linear quad subdivision (1 quad -> 4)."""
    E, qe = edges_of(Q)
    nv, ne = len(V), len(E)
    mids = 0.5 * (V[E[:, 0]] + V[E[:, 1]])
    cent = V[Q].mean(axis=1)
    V2 = np.vstack([V, mids, cent])
    e = qe + nv
    c = np.arange(len(Q)) + nv + ne
    a, b, cc, d = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    e0, e1, e2, e3 = e[:, 0], e[:, 1], e[:, 2], e[:, 3]
    Q2 = np.concatenate([
        np.stack([a, e0, c, e3], 1),
        np.stack([e0, b, e1, c], 1),
        np.stack([c, e1, cc, e2], 1),
        np.stack([e3, c, e2, d], 1)])
    return V2, Q2


def fgrad(F, V, eps=1e-5):
    f = F(V)
    g = np.empty_like(V)
    for k in range(3):
        d = np.zeros(3)
        d[k] = eps
        g[:, k] = (F(V + d) - f) / eps
    return f, g


def project(F, V, iters=12, maxstep=0.05, tol=1e-7):
    V = V.copy()
    for _ in range(iters):
        f, g = fgrad(F, V)
        gg = np.maximum((g * g).sum(1), 1e-12)
        step = (f / gg)[:, None] * g
        ln = np.linalg.norm(step, axis=1, keepdims=True)
        step *= np.minimum(1.0, maxstep / np.maximum(ln, 1e-12))
        V -= step
        if np.abs(f).max() < tol:
            break
    return V


def relax(F, V, Q, iters=20, lam=0.5, fixed=None, curv=0.0, wmax=4.0):
    """Tangential (optionally curvature-weighted) Laplacian smoothing fused with a Newton
    projection step. curv > 0 clusters vertices where the surface normal turns quickly
    (creases, fillets), so feature lines get more resolution at the same vertex count."""
    E, _ = edges_of(Q)
    nv = len(V)
    a, b = E[:, 0], E[:, 1]
    for it in range(iters):
        f, g = fgrad(F, V)
        gl = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        n = g / gl
        if curv > 0:
            le = np.linalg.norm(V[a] - V[b], axis=1)
            k = np.linalg.norm(n[a] - n[b], axis=1) / np.maximum(le, 1e-6)
            w = np.clip(1.0 + curv * k, 1.0, wmax)
        else:
            w = np.ones(len(E))
        S = np.zeros_like(V)
        W = np.zeros(nv)
        np.add.at(S, a, V[b] * w[:, None])
        np.add.at(S, b, V[a] * w[:, None])
        np.add.at(W, a, w)
        np.add.at(W, b, w)
        D = S / W[:, None] - V
        D -= (D * n).sum(1)[:, None] * n
        if fixed is not None:
            D[fixed] = 0
        V = V + lam * D - (f / gl[:, 0])[:, None] * n
    return project(F, V, iters=2)


def mesh_implicit(F, bmin, bmax, h_target, h0=0.08, relax_iters=(150, 40, 14, 5, 3), curv=0.0, wmax=4.0, log=None):
    """Return (V, Q) all-quad closed mesh of F=0 inside the box."""
    V, Q = quad_box(bmin, bmax, h0)
    V = project(F, V, iters=60, maxstep=0.03)
    h = h0
    lvl = 0
    V = relax(F, V, Q, iters=relax_iters[0], curv=curv * 0.5, wmax=wmax)
    while h / 2 >= h_target * 0.99:
        V, Q = subdivide(V, Q)
        V = project(F, V, iters=4)
        lvl += 1
        it = relax_iters[min(lvl, len(relax_iters) - 1)]
        V = relax(F, V, Q, iters=it, curv=curv, wmax=wmax)
        h /= 2
        if log is not None:
            log.append((lvl, len(V), len(Q)))
    V = project(F, V, iters=4)
    return V, Q
