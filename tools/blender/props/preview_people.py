"""
Contact sheet of the spectators for quick iteration (background Blender only):

    blender -b --factory-startup --python tools/blender/props/preview_people.py -- OUT_DIR [names] [--clips Idle:0.25,Walking:0.1]

Renders one PNG per archetype: the character in a row of clip poses, front three-quarter view.
"""
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_people as mp  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
out_dir = argv[0] if argv else '/tmp'
names = [a for a in argv[1:] if not a.startswith('--') and ':' not in a]
clips_arg = next((argv[i + 1] for i, a in enumerate(argv) if a == '--clips'), None)
DEFAULT = 'Idle:0.25,Idle:0.75,Walking:0.0,Walking:0.25,Running:0.1,Phone:0.5,Photo:0.3,Talk:0.4,Point:0.5,Wave:0.5,Crouch:0.5'
cells = [(c.split(':')[0], float(c.split(':')[1])) for c in (clips_arg or DEFAULT).split(',')]
view = next((argv[i + 1] for i, a in enumerate(argv) if a == '--view'), 'front')

sc = bpy.context.scene
for o in list(sc.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc.render.engine = 'BLENDER_WORKBENCH'
sc.display.shading.light = 'STUDIO'
sc.display.shading.color_type = 'MATERIAL'
sc.display.shading.show_cavity = True
sc.display.shading.show_shadows = True
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new('w') if sc.world is None else sc.world

for name, look in mp.LOOKS.items():
    if names and name not in names:
        continue
    arm, ob, clips = mp.build_person(name, look)
    ob.data.calc_loop_triangles()
    print('TRIS', name, len(ob.data.loop_triangles))
    objs = []
    for i, (cn, t) in enumerate(cells):
        if cn not in clips:
            continue
        a2 = arm.copy(); a2.data = arm.data; a2.animation_data_clear()
        o2 = ob.copy(); o2.parent = a2; o2.modifiers['rig'].object = a2
        sc.collection.objects.link(a2); sc.collection.objects.link(o2)
        a2.location = (i * 1.1, 0, 0)
        mp.apply_pose(a2, clips[cn][1](t))
        objs += [a2, o2]
    sc.collection.objects.unlink(arm); sc.collection.objects.unlink(ob)
    n = len(cells)
    cam_d = bpy.data.cameras.new('cam'); cam_d.type = 'ORTHO'; cam_d.ortho_scale = n * 1.1 + 0.4
    cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam)
    cx = (n - 1) * 1.1 / 2
    if view == 'side':
        cam.location = (cx + 10, -0.0, 1.0); cam.rotation_euler = (math.pi / 2, 0, math.pi / 2)
    elif view == 'back':
        cam.location = (cx, 10, 1.0); cam.rotation_euler = (math.pi / 2, 0, math.pi)
    elif view == 'face':
        cam_d.ortho_scale = n * 1.1 + 0.4
        cam.location = (cx, -10, 1.6); cam.rotation_euler = (math.pi / 2, 0, 0)
    else:
        cam.location = (cx + 3.5, -10, 1.9); cam.rotation_euler = (math.radians(85), 0, math.radians(19))
    sc.camera = cam
    sc.render.resolution_x = int(170 * n); sc.render.resolution_y = 560 if view != 'face' else 560
    if view == 'face':
        cam_d.ortho_scale = 0.75; cam.location = (0.12, -10, 1.45); sc.render.resolution_x = 900; sc.render.resolution_y = 900
    sc.render.filepath = os.path.join(out_dir, f'pv_{name}_{view}.png')
    bpy.ops.render.render(write_still=True)
    for o in objs + [cam]:
        bpy.data.objects.remove(o, do_unlink=True)
    for act in list(bpy.data.actions):
        if act.name in clips:
            bpy.data.actions.remove(act)
