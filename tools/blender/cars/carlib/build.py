"""Body shell pipeline: implicit field -> quad mesh -> boolean cuts -> analytic normals."""
import time
import bpy
import numpy as np
from . import mesher, bl, materials as M
from .surf import raycast, side_chart


def cutter_obj(name, V, faces, mats, mat_names=('CarTrim', 'CarPaint')):
    o = bl.mesh_from(name, V, faces, None, mats=[M.get(n) for n in mat_names], face_mat=mats, smooth=False)
    return o


def arch_cutter(F, cx, cz, r, y_in=0.52, y_out=1.4, chamfer=0.006, n=160, sign=1, flat_bottom=None):
    """Wheel-arch cutter: cylinder about the axle (+ 45 deg lip chamfer at the body surface)."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    uv = np.stack([cx + r * np.cos(th), cz + r * np.sin(th)], 1)
    uv2 = np.stack([cx + (r + chamfer) * np.cos(th), cz + (r + chamfer) * np.sin(th)], 1)
    ch = side_chart(sign)
    S, t, ok = raycast(F, ch, uv)
    S2, t2, ok2 = raycast(F, ch, uv2)
    ys = np.where(ok, np.abs(S[:, 1]), 0.8)
    ys2 = np.where(ok2, np.abs(S2[:, 1]), 0.8)
    rings = [
        (uv2, np.full(n, y_out)),
        (uv2, ys2 + 0.0015),
        (uv, ys - chamfer),
        (uv, np.full(n, y_in)),
    ]
    V = []
    for (u, yy) in rings:
        V.append(np.stack([u[:, 0], sign * yy, u[:, 1]], 1))
    V = np.vstack(V)
    faces, mats = [], []
    R = len(rings)
    for k in range(R - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i])
            mats.append(1 if k == 1 else 0)
    # caps: outer ring (k=0) at y_out faces +sign*Y, inner ring at y_in faces -sign*Y
    cap_o = list(range(n))
    cap_i = [(R - 1) * n + i for i in range(n)]
    # quad winding (i -> j along +theta, then deeper) has normal ~ radial*sign..., test numerically
    q = faces[0]
    wn = np.cross(V[q[1]] - V[q[0]], V[q[2]] - V[q[1]])
    radial = V[q[0]] - np.array([cx, V[q[0]][1], cz])
    if np.dot(wn, radial) < 0:
        faces = [f[::-1] for f in faces]
    c_o = cap_o if sign > 0 else cap_o[::-1]
    # polygon (theta increasing) seen from +Y is clockwise in (x, z) -> normal direction check
    t = np.cross(V[c_o[1]] - V[c_o[0]], V[c_o[2]] - V[c_o[1]])
    if t[1] * sign < 0:
        c_o = c_o[::-1]
    c_i = cap_i[::-1] if (np.cross(V[cap_i[1]] - V[cap_i[0]], V[cap_i[2]] - V[cap_i[1]])[1] * sign) > 0 else cap_i
    faces.append(c_o)
    mats.append(0)
    faces.append(c_i)
    mats.append(0)
    return V, faces, mats


CACHE = '/tmp/claude-1000/s/651273602312/scratchpad/cars/cache'


def build_shell(name, F, bbox, h, coll, h0=0.09, curv=0.05, cutters=(), solver='EXACT', floor_z=None, log=None,
                cache_key=None):
    import os, hashlib
    t0 = time.time()
    lg = []
    path = None
    if cache_key is not None:
        os.makedirs(CACHE, exist_ok=True)
        hk = hashlib.sha1(f'{cache_key}|{bbox}|{h}|{h0}|{curv}'.encode()).hexdigest()[:16]
        path = f'{CACHE}/{name}_{hk}.npz'
    if path and os.path.exists(path):
        d = np.load(path)
        V, Q = d['V'], d['Q']
    else:
        V, Q = mesher.mesh_implicit(F, *bbox, h_target=h, h0=h0, curv=curv, log=lg)
        if path:
            np.savez(path, V=V, Q=Q)
    t1 = time.time()
    o = bl.mesh_from_np(name, V, Q, coll, mats=[M.get('CarPaint')])
    bl.face_attr(o, 'srf', np.ones(len(Q), np.int32))
    objs = []
    for i, cut in enumerate(cutters):
        cv, cf, cm = cut[:3]
        names = cut[3] if len(cut) > 3 else ('CarTrim', 'CarPaint')
        k = cutter_obj(f'_cut_{i}', cv, cf, cm, names)
        bl.face_attr(k, 'srf', np.zeros(len(cf), np.int32))
        objs.append(k)
    if objs:
        m = o.modifiers.new('cuts', 'BOOLEAN')
        m.operation = 'DIFFERENCE'
        m.solver = solver
        try:
            m.material_mode = 'TRANSFER'
        except Exception:
            pass
        tmp = bl.clear_coll('_cutters_tmp')
        for k in objs:
            for cc in list(k.users_collection):
                cc.objects.unlink(k)
            tmp.objects.link(k)
        tmp.hide_render = True
        tmp.hide_viewport = True
        m.operand_type = 'COLLECTION'
        m.collection = tmp
        bl.apply_mods(o)
        for k in list(tmp.objects):
            me = k.data
            bpy.data.objects.remove(k, do_unlink=True)
            bpy.data.meshes.remove(me)
    t2 = time.time()
    drop_material(o, 'CarHole')
    if floor_z is not None:
        drop_floor(o, floor_z)
    bl.set_normals_from_field(o, F, min_dot=0.2)
    if log is not None:
        log.update(mesh_s=t1 - t0, bool_s=t2 - t1, levels=lg, tris=bl.triangles(o))
    return o


def drop_floor(o, z_max):
    """Delete downward-facing faces of the underside (never visible) to save triangles."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    kill = [f for f in bm.faces if f.normal.z < -0.6 and f.calc_center_median().z < z_max]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.to_mesh(o.data)
    bm.free()


def drop_material(o, mat_name):
    """Delete faces carrying a build-time marker material (e.g. window-cutter floors)."""
    import bmesh
    from .bl import base
    idx = [i for i, m in enumerate(o.data.materials) if m and base(m.name) == mat_name]
    if not idx:
        return 0
    bm = bmesh.new()
    bm.from_mesh(o.data)
    kill = [f for f in bm.faces if f.material_index in idx]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.to_mesh(o.data)
    bm.free()
    for i in sorted(idx, reverse=True):
        o.data.materials.pop(index=i)
    return len(kill)
