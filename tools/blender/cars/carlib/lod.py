"""Triangle budgets: decimate the dense build to LOD0 and derive a LOD1, keeping the dense surface's
shading by transferring its per-corner normals onto the reduced meshes.

LOD0 (<= 150k tris) keeps every node of the dense build. LOD1 (<= 15k) is one merged shell
`<car>_body_lod1` plus `<car>_wheel_XX_lod1` per wheel (same origin as the LOD0 wheel); calipers
are dropped. Normal transfer is done here (KD-tree, best matching face normal) rather than with the
DataTransfer modifier, which proved unstable on million-corner meshes.
"""
import bpy
import numpy as np
from mathutils.kdtree import KDTree
from . import bl

# LOD0 triangle targets per node kind (sum ~ 140k, leaving head-room under the 150k contract)
BUDGET0 = {'body': 56000, 'body_ext': 14000, 'trim': 21000, 'lights': 12000, 'glass': 2500, 'interior': 7000,
           'wheel': 6200, 'caliper': 300}
BUDGET1 = {'shell': 10400, 'wheel': 720}
SHARE1 = {'body': 0.53, 'body_ext': 0.08, 'trim': 0.18, 'lights': 0.09, 'glass': 0.05, 'interior': 0.07}


def kind(o, car):
    n = bl.base(o.name)[len(car) + 1:]
    for k in ('wheel', 'caliper'):
        if n.startswith(k + '_'):
            return k
    return n


def corner_data(o):
    """(corner positions in object space, corner normals, corner face normals, loop->poly)."""
    me = o.data
    nl = len(me.loops)
    lv = np.empty(nl, np.int32)
    me.loops.foreach_get('vertex_index', lv)
    V = bl.get_np(o)
    cn = np.empty(nl * 3, np.float32)
    me.corner_normals.foreach_get('vector', cn)
    npoly = len(me.polygons)
    lt = np.empty(npoly, np.int32)
    me.polygons.foreach_get('loop_total', lt)
    pn = np.empty(npoly * 3, np.float32)
    me.polygons.foreach_get('normal', pn)
    lp = np.repeat(np.arange(npoly), lt)
    return V[lv], cn.reshape(-1, 3).astype(np.float64), pn.reshape(-1, 3)[lp].astype(np.float64), lp


def clear_custom_normals(o):
    me = o.data
    a = me.attributes.get('custom_normal')
    if a is not None:
        me.attributes.remove(a)
    else:
        try:
            me.normals_split_custom_set([(0.0, 0.0, 0.0)] * len(me.loops))
        except Exception:
            pass


def islands(bm):
    bm.faces.ensure_lookup_table()
    seen, out = set(), []
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        stack, isl = [f0], []
        seen.add(f0.index)
        while stack:
            f = stack.pop()
            isl.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        stack.append(g)
        out.append(isl)
    return out


def drop_small_islands(o, min_size=0.05):
    """Delete loose parts whose bounding-box diagonal is under min_size (bolts, grille cells, slats):
    collapse cannot remove a closed island, so they would pin the triangle count."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    kill = []
    for isl in islands(bm):
        co = np.array([v.co for f in isl for v in f.verts])
        if np.linalg.norm(co.max(0) - co.min(0)) < min_size:
            kill += isl
    if kill:
        bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.to_mesh(o.data)
    bm.free()
    return len(kill)


def prune_islands(o, target):
    """Last resort for LOD1: delete the densest loose parts (grille meshes, louvres) until the
    triangle count fits."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    isl = sorted(islands(bm), key=len, reverse=True)
    total = sum(len(f.verts) - 2 for f in bm.faces)
    kill = []
    for fs in isl:
        if total <= target:
            break
        kill += fs
        total -= sum(len(f.verts) - 2 for f in fs)
    if kill:
        bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.to_mesh(o.data)
    bm.free()
    return len(kill)


def decimate(o, target):
    for _ in range(4):           # boundaries/seams can stall the collapse short of the target
        t = bl.triangles(o)
        if t <= target * 1.01:
            break
        clear_custom_normals(o)
        m = o.modifiers.new('dec', 'DECIMATE')
        m.decimate_type = 'COLLAPSE'
        m.ratio = max(target / t, 0.002)
        m.use_collapse_triangulate = True
        bl.apply_mods(o)
    if bl.triangles(o) > target * 1.01:
        # stalled (grilles full of holes): planar-dissolve flat detail, then collapse again
        m = o.modifiers.new('dis', 'DECIMATE')
        m.decimate_type = 'DISSOLVE'
        m.angle_limit = 0.12
        o.modifiers.new('tri', 'TRIANGULATE')
        bl.apply_mods(o)
        t = bl.triangles(o)
        if t > target:
            m = o.modifiers.new('dec', 'DECIMATE')
            m.decimate_type = 'COLLAPSE'
            m.ratio = target / t
            bl.apply_mods(o)
    return o


class NormalSource:
    """Dense corner normals (deduplicated) in a KD-tree."""

    def __init__(self, cos, ns):
        P = np.vstack(cos)
        N = np.vstack(ns)
        key = np.round(np.hstack([P * 2e4, N * 50])).astype(np.int64)
        _, u = np.unique(key, axis=0, return_index=True)
        self.P, self.N = P[u], N[u]
        self.kd = KDTree(len(self.P))
        for i, p in enumerate(self.P):
            self.kd.insert(p, i)
        self.kd.balance()

    @classmethod
    def of(cls, objs):
        cos, ns = [], []
        for o in objs:
            c, n, _, _ = corner_data(o)
            M = np.array(o.matrix_world)
            cos.append(c @ M[:3, :3].T + M[:3, 3])
            ns.append(n @ M[:3, :3].T)
        return cls(cos, ns)

    def apply(self, o, k=8, min_dot=0.55):
        c, _, fn, _ = corner_data(o)
        M = np.array(o.matrix_world)
        cw = c @ M[:3, :3].T + M[:3, 3]
        fw = fn @ M[:3, :3].T
        out = np.empty_like(fw)
        kd, SN = self.kd, self.N
        for i in range(len(cw)):
            f = fw[i]
            acc = np.zeros(3)
            for (_, j, d) in kd.find_n(cw[i], k):
                n = SN[j]
                dt = n @ f
                if dt > min_dot:
                    acc += n * (dt / (d + 1e-4))
            ln = np.linalg.norm(acc)
            out[i] = acc / ln if ln > 0 else f
        out = out @ np.linalg.inv(M[:3, :3]).T          # back to object space
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        me = o.data
        me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
        me.normals_split_custom_set([tuple(v) for v in out])
        return o


def clone(o, name, coll):
    c = o.copy()
    c.data = o.data.copy()
    c.modifiers.clear()
    c.name = bl.P(name)
    c.data.name = bl.P(name)
    coll.objects.link(c)
    return c


def remove(o):
    me = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


def merge(objs, name, coll):
    """Concatenate meshes (world space, unified material slots) without operators."""
    mats, Vs, faces, fm = [], [], [], []
    off = 0
    for o in objs:
        me = o.data
        V = bl.get_np(o)
        M = np.array(o.matrix_world)
        Vs.append(V @ M[:3, :3].T + M[:3, 3])
        slot = []
        for m in me.materials:
            if m not in mats:
                mats.append(m)
            slot.append(mats.index(m))
        for p in me.polygons:
            faces.append([off + v for v in p.vertices])
            fm.append(slot[p.material_index] if slot else 0)
        off += len(V)
    o = bl.mesh_from(name, np.vstack(Vs), faces, coll, mats=mats, face_mat=fm)
    return o


def optimize(car, root, coll, budget0=None, budget1=None, log=None):
    b0 = dict(BUDGET0, **(budget0 or {}))
    b1 = dict(BUDGET1, **(budget1 or {}))
    bl.scene().view_layers[0].update()
    parts = [o for o in root.children if o.type == 'MESH' and not o.name.endswith('_lod1')]
    before = {bl.base(o.name): bl.triangles(o) for o in parts}
    lod1 = []
    wheel_src = {}
    for o in parts:
        k = kind(o, car)
        tgt = b0.get(k)
        if tgt is None or bl.triangles(o) <= tgt:
            continue
        src = NormalSource.of([o])
        if k == 'wheel':
            wheel_src[o.name] = src
        decimate(o, tgt)
        src.apply(o)
    # LOD1 wheels: from the LOD0 wheel, normals from the dense one
    for o in parts:
        if kind(o, car) == 'wheel':
            w = clone(o, bl.base(o.name) + '_lod1', coll)
            w.parent = root
            drop_small_islands(w, 0.035)
            decimate(w, b1['wheel'])
            (wheel_src.get(o.name) or NormalSource.of([o])).apply(w)
            lod1.append(w)
    # LOD1 shell: each non-wheel, non-caliper LOD0 part reduced to its share, then merged (decimating
    # the merged mesh in one go lets dense grilles starve the body)
    shell = [o for o in parts if kind(o, car) not in ('wheel', 'caliper')]
    src = NormalSource.of(shell)
    pieces = []
    for o in shell:
        k = kind(o, car)
        share = int(b1['shell'] * SHARE1.get(k, 0.05))
        c = clone(o, bl.base(o.name) + '_l1tmp', coll)
        drop_small_islands(c, 0.07 if k == 'body' else 0.11)
        decimate(c, share)
        if k != 'body' and bl.triangles(c) > share * 1.15:
            prune_islands(c, share)
            decimate(c, share)
        pieces.append(c)
    sh = merge(pieces, f'{car}_body_lod1', coll)
    for c in pieces:
        remove(c)
    src.apply(sh)
    sh.parent = root
    lod1.append(sh)
    after = {bl.base(o.name): bl.triangles(o) for o in parts + lod1}
    if log is not None:
        log['tris_before'] = sum(before.values())
        log['tris_lod0'] = sum(v for k, v in after.items() if not k.endswith('_lod1'))
        log['tris_lod1'] = sum(v for k, v in after.items() if k.endswith('_lod1'))
        log['parts'] = after
    return lod1
