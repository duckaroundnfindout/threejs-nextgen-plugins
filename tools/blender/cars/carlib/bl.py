"""Blender-side helpers: mesh creation from numpy, booleans, analytic normals, materials slots."""
import contextlib
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix


# Blender is shared with other tools: everything this library creates lives in its own scene and
# every datablock name carries the `car_` prefix (stripped again from the exported GLB).
SCENE = 'cars_work'
PREFIX = 'car_'


def P(name):
    return name if name.startswith(PREFIX) else PREFIX + name


def base(name):
    """Datablock name without the library prefix (and without a .001 suffix)."""
    n = name[len(PREFIX):] if name.startswith(PREFIX) else name
    return n.split('.')[0]


def scene():
    s = bpy.data.scenes.get(SCENE)
    if s is None:
        s = bpy.data.scenes.new(SCENE)
    return s


@contextlib.contextmanager
def ctx():
    """Make the cars scene current for one blocking call, then put the window back.

    A plain `temp_override(scene=...)` is not enough: the glTF exporter and the renderer assign
    `window.scene` themselves and crash on an overridden view layer. Calls into a shared session are
    serialised, so nobody else observes the switch."""
    s = scene()
    wm = bpy.context.window_manager
    win = bpy.context.window or (wm.windows[0] if wm and wm.windows else None)
    if win is None:
        with bpy.context.temp_override(scene=s, view_layer=s.view_layers[0]):
            yield s
        return
    old, old_vl = win.scene, win.view_layer
    try:
        win.scene = s
        with bpy.context.temp_override(window=win):
            yield s
    finally:
        win.scene = old
        try:
            win.view_layer = old_vl
        except Exception:
            pass


def run(fn, *a, **kw):
    with ctx():
        return fn(*a, **kw)


def coll(name, parent=None):
    name = P(name)
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
    par = parent or scene().collection
    if c.name not in par.children:
        par.children.link(c)
    return c


def clear_coll(name):
    name = P(name)
    c = bpy.data.collections.get(name)
    if c is None:
        return coll(name)
    for o in list(c.all_objects):
        me = o.data if o.type == 'MESH' else None
        bpy.data.objects.remove(o, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
    for ch in list(c.children):
        bpy.data.collections.remove(ch)
    return c


def mesh_from(name, V, faces, coll_=None, mats=None, face_mat=None, smooth=True):
    """faces: (n,k) int array (all same arity) or list of index lists."""
    if isinstance(faces, np.ndarray):
        return mesh_from_np(name, V, faces, coll_, mats, face_mat, smooth)
    name = P(name)
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float64)
    me.from_pydata(V.tolist(), [], [list(f) for f in faces])
    me.validate(clean_customdata=False)
    if mats:
        for m in mats:
            me.materials.append(m)
        if face_mat is not None:
            me.polygons.foreach_set('material_index', np.asarray(face_mat, np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), smooth, bool))
    o = bpy.data.objects.new(name, me)
    (coll_ or scene().collection).objects.link(o)
    return o


def mesh_from_np(name, V, F, coll_=None, mats=None, face_mat=None, smooth=True):
    """Fast path for uniform-arity faces via from_pydata-free API."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    name = P(name)
    me = bpy.data.meshes.new(name)
    k = F.shape[1]
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', (np.arange(len(F)) * k).astype(np.int32))
    me.update(calc_edges=True)
    if mats:
        for m in mats:
            me.materials.append(m)
        if face_mat is not None:
            me.polygons.foreach_set('material_index', np.asarray(face_mat, np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), smooth, bool))
    o = bpy.data.objects.new(name, me)
    (coll_ or scene().collection).objects.link(o)
    return o


def face_attr(o, name, values, kind='INT'):
    me = o.data
    a = me.attributes.get(name) or me.attributes.new(name, kind, 'FACE')
    a.data.foreach_set('value', np.asarray(values, np.int32 if kind == 'INT' else np.float32))
    return a


def get_np(o):
    me = o.data
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', V)
    return V.reshape(-1, 3).astype(np.float64)


def set_np(o, V):
    o.data.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    o.data.update()


def apply_mods(o):
    if bpy.context.scene == scene():
        dg = bpy.context.evaluated_depsgraph_get()
    else:
        s = scene()
        with bpy.context.temp_override(scene=s, view_layer=s.view_layers[0]):
            dg = bpy.context.evaluated_depsgraph_get()
    oe = o.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(oe, preserve_all_data_layers=True, depsgraph=dg)
    old = o.data
    o.modifiers.clear()
    o.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return o


def boolean(o, cutter, op='DIFFERENCE', solver='EXACT', apply=True):
    m = o.modifiers.new('bool', 'BOOLEAN')
    m.operation = op
    m.solver = solver
    if cutter.type == 'MESH':
        m.object = cutter
    else:
        m.operand_type = 'COLLECTION'
        m.collection = cutter
    if solver == 'EXACT':
        try:
            m.use_hole_tolerant = False
            m.use_self = False
        except Exception:
            pass
    if apply:
        apply_mods(o)
    return o


def boolean_many(o, cutters, op='DIFFERENCE', solver='EXACT', tmp_coll='_cutters_tmp'):
    if not cutters:
        return o
    c = coll(tmp_coll)
    for k in cutters:
        for cc in list(k.users_collection):
            cc.objects.unlink(k)
        c.objects.link(k)
    c.hide_render = True
    c.hide_viewport = True
    boolean(o, c, op, solver)
    for k in list(c.objects):
        me = k.data
        bpy.data.objects.remove(k, do_unlink=True)
        if me and me.users == 0:
            bpy.data.meshes.remove(me)
    return o


def set_normals_from_field(o, F, tol=2e-4, min_dot=0.75, sharp_angle=40.0, mat_skip=()):
    """Per-corner custom normals: analytic grad F on faces lying on the surface, auto elsewhere.
    Also marks sharp edges by angle so cut walls render crisp."""
    from .sdf import normals as fnormals
    me = o.data
    nl = len(me.loops)
    V = get_np(o)
    lv = np.empty(nl, np.int32)
    me.loops.foreach_get('vertex_index', lv)
    npoly = len(me.polygons)
    ls = np.empty(npoly, np.int32)
    lt = np.empty(npoly, np.int32)
    me.polygons.foreach_get('loop_start', ls)
    me.polygons.foreach_get('loop_total', lt)
    pn = np.empty(npoly * 3, np.float32)
    me.polygons.foreach_get('normal', pn)
    pn = pn.reshape(-1, 3)
    pm = np.empty(npoly, np.int32)
    me.polygons.foreach_get('material_index', pm)
    loop_poly = np.repeat(np.arange(npoly), lt)
    N = fnormals(F, V)
    dots = (N[lv] * pn[loop_poly]).sum(1)
    attr = me.attributes.get('srf')
    if attr is not None and attr.domain == 'FACE':
        srf = np.empty(npoly, np.int32)
        attr.data.foreach_get('value', srf)
        use = (srf[loop_poly] > 0) & (dots > min_dot)
    else:
        fval = np.abs(F(V))
        on = fval[lv] < tol
        use = on & (dots > min_dot)
        if mat_skip:
            use &= ~np.isin(pm[loop_poly], np.array(mat_skip))
        # a face counts as "surface" only if all its corners are on-surface
        face_ok = np.ones(npoly, bool)
        np.logical_and.at(face_ok, loop_poly, use)
        use = face_ok[loop_poly]
    cn = np.where(use[:, None], N[lv], 0.0)
    # sharp edges by dihedral angle
    bm = bmesh.new()
    bm.from_mesh(me)
    lim = float(np.cos(np.radians(sharp_angle)))
    for e in bm.edges:
        if len(e.link_faces) == 2:
            if e.link_faces[0].normal.dot(e.link_faces[1].normal) < lim:
                e.smooth = False
        elif len(e.link_faces) != 2:
            e.smooth = False
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set('use_smooth', np.ones(npoly, bool))
    me.normals_split_custom_set([tuple(v) for v in cn])
    return int(use.sum()), nl


def auto_smooth(o, angle=35.0):
    """Smooth shading with sharp edges marked by angle (Blender 4.1+ style)."""
    me = o.data
    bm = bmesh.new()
    bm.from_mesh(me)
    lim = float(np.cos(np.radians(angle)))
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        lf = e.link_faces
        if len(lf) == 2:
            e.smooth = bool(lf[0].normal.dot(lf[1].normal) >= lim)
        else:
            e.smooth = False
    bm.to_mesh(me)
    bm.free()
    return o


def join(objs, name=None):
    objs = [o for o in objs if o is not None]
    if not objs:
        return None
    name = P(name) if name else None
    if len(objs) == 1:
        if name:
            objs[0].name = name
            objs[0].data.name = name
        return objs[0]
    s = scene()
    ctx_ = {'scene': s, 'view_layer': s.view_layers[0], 'active_object': objs[0],
            'selected_editable_objects': objs, 'selected_objects': objs, 'object': objs[0]}
    with bpy.context.temp_override(**ctx_):
        bpy.ops.object.join()
    o = objs[0]
    if name:
        o.name = name
        o.data.name = name
    return o


def triangles(o):
    me = o.data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def parent(child, par, keep=True):
    mw = child.matrix_world.copy()
    child.parent = par
    if keep:
        child.matrix_parent_inverse = par.matrix_world.inverted()
    return child
