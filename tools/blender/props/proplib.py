"""
Tiny geometry kit for the Midnight Meet set-dressing props.

Everything is authored in three.js space (metres, +Y up, +Z towards the viewer) and rotated into
Blender's Z-up space when an object is finished, so placements read the same as in the demo code.
Primitives are generated into small temporary bmeshes (for bevels) or directly as vertex/face lists,
and a `Builder` accumulates them into ONE mesh object per prop with one material slot per named
material. Materials and objects are prefixed `prop_` (the Blender session is shared with other work).

Shared-session protocol: all objects go into the bpy Scene `props_work`; nothing without the `prop_`
prefix is ever touched.
"""
import math
from contextlib import contextmanager

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

SCENE = 'props_work'
PREFIX = 'prop_'


# ---------------------------------------------------------------- scene / materials
def work_scene():
    if bpy.app.background:  # throwaway factory-startup session (build.py): use its only scene
        return bpy.context.scene
    sc = bpy.data.scenes.get(SCENE)
    if sc is None:
        sc = bpy.data.scenes.new(SCENE)
    return sc


def clear_props():
    """Remove every prop_ object/mesh in the props_work scene (only our own datablocks)."""
    sc = work_scene()
    for o in list(sc.collection.all_objects):
        if o.name.startswith(PREFIX):
            me = o.data if o.type == 'MESH' else None
            bpy.data.objects.remove(o, do_unlink=True)
            if me is not None and me.users == 0 and me.name.startswith(PREFIX):
                bpy.data.meshes.remove(me)
    for me in list(bpy.data.meshes):
        if me.name.startswith(PREFIX) and me.users == 0:
            bpy.data.meshes.remove(me)


# name -> (base colour sRGB hex, roughness, metallic, emission hex or None, emission strength)
MATERIALS = {}


def srgb_to_lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_rgb(h):
    h = h.lstrip('#')
    return [srgb_to_lin(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4)]


def material(name, color='#808080', rough=0.6, metal=0.0, emit=None, strength=1.0):
    full = PREFIX + name
    m = bpy.data.materials.get(full)
    if m is None:
        m = bpy.data.materials.new(full)
    m.use_nodes = True
    bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is not None:
        bsdf.inputs['Base Color'].default_value = (*hex_rgb(color), 1)
        bsdf.inputs['Roughness'].default_value = rough
        bsdf.inputs['Metallic'].default_value = metal
        if emit:
            bsdf.inputs['Emission Color'].default_value = (*hex_rgb(emit), 1)
            bsdf.inputs['Emission Strength'].default_value = strength
        else:
            bsdf.inputs['Emission Strength'].default_value = 0.0
    m.diffuse_color = (*hex_rgb(color), 1)
    MATERIALS[name] = m
    return m


# ---------------------------------------------------------------- geometry helpers
def _bm_extract(bm):
    bm.verts.ensure_lookup_table()
    verts = [v.co.copy() for v in bm.verts]
    faces = [[v.index for v in f.verts] for f in bm.faces]
    return verts, faces


def _rot(rot):
    if rot is None:
        return Matrix.Identity(4)
    if isinstance(rot, (int, float)):
        rot = (0, rot, 0)
    return Euler(rot, 'XYZ').to_matrix().to_4x4()


class Builder:
    def __init__(self, name):
        self.name = name
        self.verts = []
        self.faces = []     # (indices, mat_index, uvs or None)
        self.mats = []
        self.stack = [Matrix.Identity(4)]

    # ---- transforms
    @contextmanager
    def at(self, pos=(0, 0, 0), rot=None, scale=None):
        m = Matrix.Translation(Vector(pos)) @ _rot(rot)
        if scale is not None:
            s = scale if isinstance(scale, (tuple, list)) else (scale, scale, scale)
            m = m @ Matrix.Diagonal((*s, 1))
        self.stack.append(self.stack[-1] @ m)
        try:
            yield
        finally:
            self.stack.pop()

    def _mat(self, name):
        if name not in self.mats:
            self.mats.append(name)
        return self.mats.index(name)

    def add(self, verts, faces, mat, pos=(0, 0, 0), rot=None, uvs=None):
        M = self.stack[-1] @ Matrix.Translation(Vector(pos)) @ _rot(rot)
        base = len(self.verts)
        self.verts.extend(M @ Vector(v) for v in verts)
        mi = self._mat(mat)
        for k, f in enumerate(faces):
            self.faces.append(([base + i for i in f], mi, uvs[k] if uvs else None))

    # ---- primitives (all centred on pos unless stated)
    def box(self, size, pos, mat, rot=None, bevel=0.0, seg=1):
        w, h, d = size
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(w, h, d), verts=bm.verts)
        if bevel > 0:
            b = min(bevel, 0.49 * min(w, h, d))
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=b, segments=seg, profile=0.5, affect='EDGES', clamp_overlap=True)
        v, f = _bm_extract(bm); bm.free()
        self.add(v, f, mat, pos, rot)

    def cyl(self, r, h, pos, mat, seg=16, r2=None, rot=None, caps=True, base=False):
        """Cylinder / cone along +Y. base=True puts pos at the bottom instead of the centre."""
        r2 = r if r2 is None else r2
        verts, faces = [], []
        y0, y1 = (0, h) if base else (-h / 2, h / 2)
        for i in range(seg):
            a = 2 * math.pi * i / seg
            c, s = math.cos(a), math.sin(a)
            verts += [(r * c, y0, r * s), (r2 * c, y1, r2 * s)]
        for i in range(seg):
            j = (i + 1) % seg
            faces.append([2 * i, 2 * i + 1, 2 * j + 1, 2 * j])
        if caps:
            faces.append([2 * i for i in range(seg)])
            if r2 > 1e-5:
                faces.append([2 * i + 1 for i in reversed(range(seg))])
        self.add(verts, faces, mat, pos, rot)

    def lathe(self, prof, pos, mat, seg=16, rot=None, cap_top=True, cap_bottom=False):
        """prof: [(radius, y)] from bottom to top."""
        verts, faces = [], []
        n = len(prof)
        for i in range(seg):
            a = 2 * math.pi * i / seg
            c, s = math.cos(a), math.sin(a)
            verts += [(r * c, y, r * s) for r, y in prof]
        for i in range(seg):
            j = (i + 1) % seg
            for k in range(n - 1):
                faces.append([i * n + k, j * n + k, j * n + k + 1, i * n + k + 1])
        if cap_top and prof[-1][0] > 1e-5:
            faces.append([i * n + n - 1 for i in range(seg)])
        if cap_bottom and prof[0][0] > 1e-5:
            faces.append([i * n for i in reversed(range(seg))])
        self.add(verts, faces, mat, pos, rot)

    def tube(self, pts, r, mat, seg=8, cap=True):
        """Sweep a circle along a polyline (three-space points) with parallel-transport frames."""
        P = [Vector(p) for p in pts]
        if len(P) < 2:
            return
        T = [(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized() for i in range(len(P))]
        up = Vector((0, 1, 0)) if abs(T[0].y) < 0.9 else Vector((1, 0, 0))
        N = T[0].cross(up).normalized()
        verts, faces = [], []
        for i, p in enumerate(P):
            if i > 0:
                ax = T[i - 1].cross(T[i])
                if ax.length > 1e-6:
                    ang = T[i - 1].angle(T[i])
                    N = (Matrix.Rotation(ang, 3, ax.normalized()) @ N).normalized()
            B = T[i].cross(N).normalized()
            for k in range(seg):
                a = 2 * math.pi * k / seg
                verts.append(tuple(p + (N * math.cos(a) + B * math.sin(a)) * r))
        for i in range(len(P) - 1):
            for k in range(seg):
                j = (k + 1) % seg
                faces.append([i * seg + k, i * seg + j, (i + 1) * seg + j, (i + 1) * seg + k])
        if cap:
            faces.append(list(reversed(range(seg))))
            faces.append([(len(P) - 1) * seg + k for k in range(seg)])
        self.add(verts, faces, mat)

    def prism(self, poly, depth, pos, mat, rot=None):
        """Extrude a 2D polygon (x, y) along +Z by depth, centred on z."""
        n = len(poly)
        verts = [(x, y, -depth / 2) for x, y in poly] + [(x, y, depth / 2) for x, y in poly]
        faces = [list(reversed(range(n))), [n + i for i in range(n)]]
        for i in range(n):
            j = (i + 1) % n
            faces.append([i, j, n + j, n + i])
        self.add(verts, faces, mat, pos, rot)

    def sphere(self, r, pos, mat, sub=2, scale=(1, 1, 1), rot=None, jitter=0.0, seed=1):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
        if jitter:
            import random
            rnd = random.Random(seed)
            for v in bm.verts:
                v.co *= 1 + (rnd.random() - 0.5) * jitter
        for v in bm.verts:
            v.co = Vector((v.co.x * scale[0], v.co.y * scale[1], v.co.z * scale[2]))
        v, f = _bm_extract(bm); bm.free()
        self.add(v, f, mat, pos, rot)

    def torus(self, R, r, pos, mat, seg=20, rseg=8, rot=None):
        """Torus lying in the XZ plane (axis +Y)."""
        verts, faces = [], []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            for k in range(rseg):
                b = 2 * math.pi * k / rseg
                rr = R + r * math.cos(b)
                verts.append((rr * math.cos(a), r * math.sin(b), rr * math.sin(a)))
        for i in range(seg):
            i2 = (i + 1) % seg
            for k in range(rseg):
                k2 = (k + 1) % rseg
                faces.append([i * rseg + k, i * rseg + k2, i2 * rseg + k2, i2 * rseg + k])
        self.add(verts, faces, mat, pos, rot)

    def panel(self, w, h, pos, mat, rot=None):
        """Single quad facing +Z with 0..1 UVs (for canvas-textured faces)."""
        verts = [(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)]
        self.add(verts, [[0, 1, 2, 3]], mat, pos, rot, uvs=[[(0, 0), (1, 0), (1, 1), (0, 1)]])

    # ---- finish
    def finish(self, smooth_angle=34.0, merge=True):
        name = PREFIX + self.name
        sc = work_scene()
        old = bpy.data.objects.get(name)
        if old is not None:
            me_old = old.data
            bpy.data.objects.remove(old, do_unlink=True)
            if me_old.users == 0:
                bpy.data.meshes.remove(me_old)
        me = bpy.data.meshes.new(name)
        conv = Matrix.Rotation(math.pi / 2, 4, 'X')  # three (x, y, z) -> blender (x, -z, y)
        me.from_pydata([tuple(conv @ v) for v in self.verts], [], [f[0] for f in self.faces])
        for m in self.mats:
            me.materials.append(MATERIALS.get(m) or material(m))
        me.polygons.foreach_set('material_index', [f[1] for f in self.faces])
        if any(f[2] for f in self.faces):
            uv = me.uv_layers.new(name='UVMap')
            li = 0
            for p, f in zip(me.polygons, self.faces):
                for k in range(p.loop_total):
                    uv.data[p.loop_start + k].uv = f[2][k] if f[2] else (0.0, 0.0)
        me.validate(clean_customdata=False)
        bm = bmesh.new(); bm.from_mesh(me)
        if merge:
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        lim = math.cos(math.radians(smooth_angle))
        for f in bm.faces:
            f.smooth = True
        for e in bm.edges:
            lf = e.link_faces
            e.smooth = len(lf) == 2 and lf[0].normal.dot(lf[1].normal) >= lim
        bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new(name, me)
        sc.collection.objects.link(ob)
        return ob


def tri_count(ob):
    me = ob.data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def export(objs, path, draco=True):
    """GLB export of `objs`. Background Blender only (see build.py): in Blender 5.3 exporting a scene
    that is not the window's scene via temp_override(scene=...) segfaults, so the shared GUI session
    must never run this."""
    if not bpy.app.background:
        raise RuntimeError('run tools/blender/props/build.py in a background Blender (blender -b)')
    sc = bpy.context.scene
    for o in objs:
        if o.name not in sc.collection.objects:
            sc.collection.objects.link(o)
    for o in sc.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(
        filepath=path, export_format='GLB', use_selection=True, use_active_scene=True, export_apply=True,
        export_cameras=False, export_lights=False, export_animations=False, export_yup=True,
        export_normals=True, export_tangents=False, export_materials='EXPORT',
        export_draco_mesh_compression_enable=draco, export_draco_mesh_compression_level=7,
        export_draco_position_quantization=14, export_draco_normal_quantization=10,
        export_draco_texcoord_quantization=12)
