"""
Stylised spectators for the Midnight Meet crowd -> apps/demo/public/props/person_<name>.glb

Low-poly people (~1.5-2.5k triangles) built from tapered limbs, rigidly skinned to a 16-bone
armature, with procedurally keyed clips: Idle, IdleLook, Walking, Running, Phone (filming the cars),
Talk, Point, Crouch (checking out a wheel) and Wave. Horde bakes them into its bone texture; the
`Jacket` material is the per-agent tint target. Facing +Z (three.js), feet on y = 0.

Background Blender only (see build.py): armature edit mode and the exporter need a real context.
"""
import math
import os

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from proplib import Builder, material, PREFIX

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'apps', 'demo', 'public', 'props'))
PI = math.pi
FPS = 30


def t2b(v):
    """three (x, y, z) -> blender (x, -z, y)"""
    return Vector((v[0], -v[2], v[1]))


# bone: (head, tail, parent) in three space
BONES = {
    'hips': ((0, 0.95, 0), (0, 1.08, 0), None),
    'spine': ((0, 1.08, 0), (0, 1.40, 0), 'hips'),
    'neck': ((0, 1.44, 0), (0, 1.54, 0), 'spine'),
    'head': ((0, 1.54, 0), (0, 1.78, 0), 'neck'),
}
for side, s in (('L', 1), ('R', -1)):
    BONES.update({
        f'upperarm.{side}': ((s * 0.2, 1.43, 0), (s * 0.225, 1.15, 0), 'spine'),
        f'forearm.{side}': ((s * 0.225, 1.15, 0), (s * 0.24, 0.91, 0), f'upperarm.{side}'),
        f'hand.{side}': ((s * 0.24, 0.91, 0), (s * 0.245, 0.82, 0), f'forearm.{side}'),
        f'thigh.{side}': ((s * 0.095, 0.93, 0), (s * 0.1, 0.5, 0), 'hips'),
        f'shin.{side}': ((s * 0.1, 0.5, 0), (s * 0.1, 0.09, 0), f'thigh.{side}'),
        f'foot.{side}': ((s * 0.1, 0.09, 0), (s * 0.1, 0.03, 0.14), f'shin.{side}'),
    })


class PartBuilder(Builder):
    def __init__(self, name):
        super().__init__(name)
        self.group = 'hips'
        self.vgroup = []

    def add(self, verts, faces, mat, pos=(0, 0, 0), rot=None, uvs=None):
        super().add(verts, faces, mat, pos, rot, uvs)
        self.vgroup.extend([self.group] * (len(self.verts) - len(self.vgroup)))


# ---------------------------------------------------------------------------- body
def limb(b, group, a, c, r0, r1, mat, seg=10):
    """Tapered cylinder from a to c (three space), rigid on `group`."""
    b.group = group
    a, c = Vector(a), Vector(c)
    d = c - a
    q = Vector((0, 1, 0)).rotation_difference(d.normalized())
    with b.at(tuple(a)):
        verts, faces = [], []
        for i in range(seg):
            ang = 2 * PI * i / seg
            for r, y in ((r0, 0), (r1, d.length)):
                verts.append(tuple(q @ Vector((r * math.cos(ang), y, r * math.sin(ang)))))
        for i in range(seg):
            j = (i + 1) % seg
            faces.append([2 * i, 2 * i + 1, 2 * j + 1, 2 * j])
        faces.append([2 * i for i in range(seg)]); faces.append([2 * i + 1 for i in reversed(range(seg))])
        b.add(verts, faces, mat)


def joint(b, group, p, r, mat):
    b.group = group
    b.sphere(r, p, mat, sub=1)


def person(b, look):
    """look: dict(jacket, pants, skin, shoes, hair, hood, cap, long_hair, coat, slim)"""
    sl = 0.9 if look.get('slim') else 1.0
    J, P, S, SH = 'Jacket', 'Pants', 'Skin', 'Shoes'
    # torso (elliptic lathe) on spine, pelvis on hips
    b.group = 'spine'
    with b.at((0, 0, 0), scale=(1.1 * sl, 1, 0.68)):
        prof = [(0.155, 0.96), (0.152, 1.04), (0.148, 1.12), (0.16, 1.22), (0.172, 1.31), (0.176, 1.38), (0.165, 1.43),
                (0.13, 1.47), (0.08, 1.5), (0.055, 1.515)]
        if look.get('coat'):
            prof = [(0.185, 0.6), (0.175, 0.75), (0.165, 0.88)] + prof
        b.lathe(prof, (0, 0, 0), J, seg=16, cap_bottom=True)
    # collar
    b.torus(0.06, 0.018, (0, 1.5, 0.0), J, seg=12, rseg=5)
    if look.get('coat'):
        # coat skirt hangs from the hips so it follows the walk
        pass
    b.group = 'hips'
    with b.at((0, 0, 0), scale=(1.1 * sl, 1, 0.7)):
        b.lathe([(0.13, 0.84), (0.15, 0.92), (0.15, 1.02), (0.14, 1.06)], (0, 0, 0), P, seg=12, cap_bottom=True)
    # neck + head
    limb(b, 'neck', (0, 1.46, 0), (0, 1.56, 0), 0.045, 0.042, S, seg=8)
    b.group = 'head'
    b.sphere(0.108, (0, 1.655, 0.005), S, sub=2, scale=(0.88, 1.08, 0.98))
    b.box((0.03, 0.04, 0.03), (0, 1.645, 0.105), S, rot=(0.3, 0, 0))  # nose
    if look.get('hood'):
        b.sphere(0.13, (0, 1.68, -0.02), J, sub=2, scale=(0.95, 1.0, 1.0))
        b.box((0.2, 0.2, 0.02), (0, 1.66, 0.105), 'Hair', bevel=0.02)  # shadowed opening
    elif look.get('cap'):
        b.sphere(0.115, (0, 1.7, 0.0), 'Hair', sub=2, scale=(0.92, 0.7, 1.0))
        b.box((0.16, 0.015, 0.1), (0, 1.735, 0.12), 'Hair', rot=(-0.15, 0, 0), bevel=0.005)
    else:
        b.sphere(0.114, (0, 1.69, -0.012), 'Hair', sub=2, scale=(0.92, 0.85, 1.0))
        if look.get('long_hair'):
            b.box((0.2, 0.32, 0.09), (0, 1.56, -0.08), 'Hair', bevel=0.04, seg=2)
    # arms
    for side, s in (('L', 1), ('R', -1)):
        joint(b, f'upperarm.{side}', (s * 0.195, 1.41, 0), 0.058, J)
        limb(b, f'upperarm.{side}', (s * 0.2, 1.43, 0), (s * 0.225, 1.14, 0), 0.062, 0.05, J)
        joint(b, f'forearm.{side}', (s * 0.225, 1.15, 0), 0.05, J)
        limb(b, f'forearm.{side}', (s * 0.225, 1.16, 0), (s * 0.24, 0.93, 0), 0.05, 0.042, J)
        b.group = f'hand.{side}'
        b.box((0.035, 0.09, 0.075), (s * 0.244, 0.87, 0.005), S, bevel=0.012)
        b.box((0.025, 0.05, 0.025), (s * 0.235, 0.88, 0.045), S, rot=(0, 0, s * 0.3), bevel=0.008)  # thumb
        # legs
        joint(b, f'thigh.{side}', (s * 0.095, 0.92, 0), 0.08 * sl, P)
        limb(b, f'thigh.{side}', (s * 0.095, 0.93, 0), (s * 0.1, 0.5, 0), 0.08 * sl, 0.058, P)
        joint(b, f'shin.{side}', (s * 0.1, 0.5, 0), 0.056, P)
        limb(b, f'shin.{side}', (s * 0.1, 0.5, 0), (s * 0.1, 0.1, 0), 0.056, 0.045, P)
        b.group = f'foot.{side}'
        b.box((0.1, 0.09, 0.27), (s * 0.1, 0.045, 0.045), SH, bevel=0.03, seg=2)
        b.box((0.104, 0.025, 0.275), (s * 0.1, 0.012, 0.045), 'Sole', bevel=0.008)


# ---------------------------------------------------------------------------- animation
def R(pitch=0.0, yaw=0.0, roll=0.0):
    """Rotation in three space: pitch about +X (negative swings a hanging limb forward),
    yaw about +Y, roll about +Z (positive lifts the left arm sideways)."""
    return Euler((pitch, yaw, roll), 'ZYX').to_matrix()


BASE = {'upperarm.L': R(roll=0.1, pitch=0.04), 'upperarm.R': R(roll=-0.1, pitch=0.04), 'forearm.L': R(pitch=-0.18), 'forearm.R': R(pitch=-0.18)}


def clip_idle(t, look=0.0):
    p = 2 * PI * t
    out = {
        'spine': R(pitch=0.025 * math.sin(2 * p)), 'hips': R(roll=0.03 * math.sin(p)),
        'thigh.L': R(roll=-0.03 * math.sin(p)), 'thigh.R': R(roll=-0.03 * math.sin(p)),
        'head': R(yaw=look * math.sin(p) + 0.05 * math.sin(3 * p), pitch=0.04 * math.sin(2 * p)),
        'upperarm.L': R(roll=0.1 + 0.02 * math.sin(2 * p), pitch=0.04), 'upperarm.R': R(roll=-0.1 - 0.02 * math.sin(2 * p), pitch=0.04),
    }
    return out, {'hips': (0.0, 0.004 * math.sin(2 * p), 0.0)}


def clip_walk(t, run=False):
    p = 2 * PI * t
    A = 0.62 if run else 0.42
    sp, cp = math.sin(p), math.cos(p)
    knee = lambda ph: (0.15 if not run else 0.45) + (0.75 if not run else 1.35) * max(0.0, math.cos(ph)) ** 2
    out = {
        'thigh.L': R(pitch=-A * sp - (0.25 if run else 0)), 'thigh.R': R(pitch=A * sp - (0.25 if run else 0)),
        'shin.L': R(pitch=knee(p)), 'shin.R': R(pitch=knee(p + PI)),
        'foot.L': R(pitch=-0.25 * sp), 'foot.R': R(pitch=0.25 * sp),
        'upperarm.L': R(pitch=(0.55 if run else 0.32) * sp, roll=0.1), 'upperarm.R': R(pitch=-(0.55 if run else 0.32) * sp, roll=-0.1),
        'forearm.L': R(pitch=-1.3 if run else -0.3 - 0.15 * max(0, -sp)), 'forearm.R': R(pitch=-1.3 if run else -0.3 - 0.15 * max(0, sp)),
        'hips': R(yaw=0.09 * sp, roll=0.03 * cp), 'spine': R(yaw=-0.13 * sp, pitch=-0.18 if run else -0.03),
        'head': R(yaw=0.04 * sp, pitch=0.12 if run else 0.02),
    }
    bob = (0.05 if run else 0.022) * math.cos(2 * p)
    return out, {'hips': (0.0, bob - (0.06 if run else 0.01), 0.0)}


def clip_phone(t):
    p = 2 * PI * t
    out, loc = clip_idle(t, 0.0)
    out.update({
        'upperarm.R': R(pitch=-1.15 + 0.05 * math.sin(p), roll=-0.25, yaw=0.15), 'forearm.R': R(pitch=-1.05, yaw=0.2),
        'hand.R': R(pitch=0.3),
        'upperarm.L': R(pitch=-0.2, roll=0.12), 'forearm.L': R(pitch=-0.9),
        'head': R(pitch=0.12, yaw=-0.12 + 0.1 * math.sin(p)), 'spine': R(yaw=-0.1 + 0.12 * math.sin(p)),
    })
    return out, loc


def clip_talk(t):
    p = 2 * PI * t
    out, loc = clip_idle(t, 0.15)
    out.update({
        'upperarm.L': R(pitch=-0.25 - 0.12 * math.sin(3 * p), roll=0.18), 'forearm.L': R(pitch=-1.1 - 0.25 * math.sin(3 * p + 1), yaw=-0.3),
        'upperarm.R': R(pitch=-0.2 - 0.15 * math.sin(2 * p + 2), roll=-0.18), 'forearm.R': R(pitch=-1.0 - 0.3 * math.sin(4 * p), yaw=0.3),
        'head': R(pitch=0.06 * math.sin(4 * p), yaw=0.2 * math.sin(p)),
    })
    return out, loc


def clip_point(t):
    e = min(1.0, t * 5, (1 - t) * 5)
    e = e * e * (3 - 2 * e)
    out, loc = clip_idle(t, 0.0)
    out.update({'upperarm.R': R(pitch=-1.35 * e + 0.04, roll=-0.1 - 0.15 * e, yaw=0.1 * e), 'forearm.R': R(pitch=-0.15 - 0.05 * e),
                'head': R(yaw=-0.2 * e), 'spine': R(yaw=-0.15 * e)})
    return out, loc


def clip_crouch(t):
    e = min(1.0, t * 4, (1 - t) * 4)
    e = e * e * (3 - 2 * e)
    out = {
        'thigh.L': R(pitch=-1.55 * e, roll=0.12 * e), 'thigh.R': R(pitch=-0.6 * e, roll=-0.15 * e),
        'shin.L': R(pitch=1.9 * e), 'shin.R': R(pitch=2.3 * e),
        'foot.L': R(pitch=-0.35 * e), 'foot.R': R(pitch=0.6 * e),
        'spine': R(pitch=-0.45 * e), 'head': R(pitch=0.3 * e, yaw=0.1 * math.sin(2 * PI * t)),
        'upperarm.L': R(pitch=-0.6 * e, roll=0.1), 'forearm.L': R(pitch=-0.8 * e),
        'upperarm.R': R(pitch=-0.9 * e, roll=-0.1), 'forearm.R': R(pitch=-0.3 * e),
    }
    return out, {'hips': (0.0, -0.46 * e, 0.0)}


def clip_wave(t):
    e = min(1.0, t * 5, (1 - t) * 5)
    e = e * e * (3 - 2 * e)
    p = 2 * PI * t
    out, loc = clip_idle(t, 0.0)
    out.update({'upperarm.R': R(roll=-0.1 - 2.3 * e, pitch=-0.3 * e), 'forearm.R': R(roll=(-0.4 + 0.45 * math.sin(4 * p)) * e, pitch=-0.3 * e)})
    return out, loc


CLIPS = {
    'Idle': (4.0, lambda t: clip_idle(t, 0.25)), 'IdleLook': (6.0, lambda t: clip_idle(t, 0.7)),
    'Walking': (1.1, lambda t: clip_walk(t)), 'Running': (0.72, lambda t: clip_walk(t, True)),
    'Phone': (5.0, clip_phone), 'Talk': (4.0, clip_talk), 'Point': (2.6, clip_point),
    'Crouch': (5.0, clip_crouch), 'Wave': (2.4, clip_wave),
}

UMBRELLA_ARM = {'upperarm.R': R(pitch=-0.55, roll=-0.12), 'forearm.R': R(pitch=-1.35), 'hand.R': R()}


# ---------------------------------------------------------------------------- build
LOOKS = {
    'hoodie': dict(hood=True, jacket='#9a3434', pants='#3a4250', skin='#c8906c', shoes='#e8e8e8', hair='#1a1410'),
    'jacket': dict(cap=True, jacket='#2f6a9a', pants='#1b1c20', skin='#7a4e34', shoes='#202020', hair='#121212', phone=True),
    'coat': dict(coat=True, jacket='#6a5a3a', pants='#24262c', skin='#e0b090', shoes='#3a2a20', hair='#4a3020', umbrella=True),
    'woman': dict(long_hair=True, slim=True, jacket='#8a2a6a', pants='#16161a', skin='#d8a07a', shoes='#101010', hair='#2a1a12'),
}


def to_quat_local(bone, Rthree):
    """World-aligned rotation (three space, about the bone head) -> pose-bone local quaternion."""
    C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))   # three -> blender basis change
    Rb = C @ Rthree @ C.inverted()
    B = bone.matrix_local.to_3x3()
    return (B.inverted() @ Rb @ B).to_quaternion()


def build_person(name, look):
    from proplib import work_scene
    sc = work_scene()
    M = material
    M('Jacket', look['jacket'], 0.75); M('Pants', look['pants'], 0.8); M('Skin', look['skin'], 0.6)
    M('Shoes', look['shoes'], 0.5); M('Hair', look['hair'], 0.7); M('Sole', '#d8d8d8', 0.7)
    M('Umbrella', '#101216', 0.35); M('Phone', '#0a0a0a', 0.2, 0.5)
    # names must be per archetype for the exporter to keep separate colours
    b = PartBuilder('person_' + name)
    person(b, look)
    arm_rest = None
    if look.get('phone'):
        b.group = 'hand.R'
        b.box((0.075, 0.15, 0.012), (-0.25, 0.83, 0.03), 'Phone', bevel=0.004)
    if look.get('umbrella'):
        # build the umbrella so it stands vertical in the held pose
        Rh = UMBRELLA_ARM['upperarm.R'] @ UMBRELLA_ARM['forearm.R']
        hand = Vector((-0.244, 0.87, 0.02))
        b.group = 'hand.R'
        inv = Rh.inverted()
        shaft = [hand + inv @ Vector((0, k, 0)) for k in (-0.12, 0.95)]
        b.tube([tuple(v) for v in shaft], 0.009, 'Phone', seg=5)
        top = hand + inv @ Vector((0, 0.95, 0))
        ribs = 10
        verts, faces = [tuple(top + inv @ Vector((0, 0.04, 0)))], []
        for i in range(ribs):
            a = 2 * PI * i / ribs
            for r, y in ((0.32, -0.08), (0.55, -0.26)):
                verts.append(tuple(top + inv @ Vector((r * math.cos(a), y, r * math.sin(a)))))
        for i in range(ribs):
            j = (i + 1) % ribs
            faces.append([0, 1 + 2 * j, 1 + 2 * i])
            faces.append([1 + 2 * i, 1 + 2 * j, 2 + 2 * j, 2 + 2 * i])
        b.add(verts, faces, 'Umbrella')
        faces2 = [list(reversed(f)) for f in faces]
        b.add(verts, faces2, 'Umbrella')
    ob = b.finish(smooth_angle=75, merge=False)
    # rename materials per archetype? (shared names are fine: one GLB per archetype)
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
    for bn, (h, t, par) in BONES.items():
        eb = ad.edit_bones.new(bn)
        eb.head, eb.tail, eb.roll = t2b(h), t2b(t), 0.0
    for bn, (h, t, par) in BONES.items():
        if par:
            ad.edit_bones[bn].parent = ad.edit_bones[par]
    bpy.ops.object.mode_set(mode='OBJECT')
    # skin: rigid vertex groups
    for bn in BONES:
        ob.vertex_groups.new(name=bn)
    groups = {}
    for i, g in enumerate(b.vgroup):
        groups.setdefault(g, []).append(i)
    for g, idx in groups.items():
        ob.vertex_groups[g].add(idx, 1.0, 'REPLACE')
    mod = ob.modifiers.new('rig', 'ARMATURE'); mod.object = arm
    ob.parent = arm
    # clips
    arm.animation_data_create()
    arm.rotation_mode = 'XYZ'
    for pb in arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    for cname, (dur, fn) in CLIPS.items():
        act = bpy.data.actions.new(f'{cname}')
        act.use_fake_user = True
        arm.animation_data.action = act
        n = max(2, round(dur * FPS))
        for f in range(n + 1):
            t = f / n
            rots, locs = fn(t)
            for bn, pb in arm.pose.bones.items():
                Rm = BASE.get(bn, Matrix.Identity(3))
                if bn in rots:
                    Rm = rots[bn]
                if look.get('umbrella') and bn in UMBRELLA_ARM:
                    Rm = UMBRELLA_ARM[bn]
                pb.rotation_quaternion = to_quat_local(pb.bone, Rm)
                pb.keyframe_insert('rotation_quaternion', frame=f + 1)
                lp = locs.get(bn, (0.0, 0.0, 0.0))
                # hips bone points up: local Y = up, local X = right, local Z = -forward (roll 0)
                pb.location = Vector((lp[0], lp[1], -lp[2]))
                pb.keyframe_insert('location', frame=f + 1)
        tr = arm.animation_data.nla_tracks.new()
        tr.name = cname
        st = tr.strips.new(cname, 1, act)
        st.name = cname
        arm.animation_data.action = None
    return arm, ob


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


def build_all():
    out = {}
    for name, look in LOOKS.items():
        arm, ob = build_person(name, look)
        path = os.path.join(OUT_DIR, f'person_{name}.glb')
        export_person(arm, ob, path)
        ob.data.calc_loop_triangles()
        out[name] = {'tris': len(ob.data.loop_triangles), 'bytes': os.path.getsize(path)}
        # keep the next person's export clean
        for act in list(bpy.data.actions):
            if act.name in CLIPS:
                bpy.data.actions.remove(act)
        for o in (ob, arm):
            o.hide_set(True)
            o.select_set(False)
        sc = bpy.context.scene
        sc.collection.objects.unlink(arm); sc.collection.objects.unlink(ob)
    return out
