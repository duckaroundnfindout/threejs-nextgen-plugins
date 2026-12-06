"""Assembly to the engine contract + Draco GLB export + GLB validation."""
import bpy, json, struct, os
import numpy as np
from . import bl

REPO = '/home/adam/threejs-next-plugins'
OUT_DIR = os.path.join(REPO, 'apps/demo/public/showcase')

CONTRACT_MATS = ['CarPaint', 'CarPaintAccent', 'CarGlass', 'CarTrim', 'CarChrome', 'CarRubber', 'CarRim',
                 'CarBrakeDisc', 'CarCaliper', 'CarHeadlight', 'CarDRL', 'CarTaillight', 'CarIndicator',
                 'CarLampHousing', 'CarUnderglow', 'CarPlate', 'CarInterior']


def _clean_mesh(o, merge=0.0):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    if merge > 0:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-7)
    bm.to_mesh(o.data)
    bm.free()


def assemble(car, coll, body, wheels, calipers, parts_groups):
    """Root empty `car`; body object(s) contain 'body'; wheels `<car>_wheel_XX` with origin at the
    wheel centre; remaining parts joined per group into `<car>_<group>`."""
    root = bpy.data.objects.get(bl.P(car))
    if root is None or root.type != 'EMPTY':
        root = bpy.data.objects.new(bl.P(car), None)
        coll.objects.link(root)
    root.empty_display_size = 1.0
    root.location = (0, 0, 0)
    out = {'root': root, 'objects': []}
    body.name = bl.P(f'{car}_body')
    body.data.name = bl.P(f'{car}_body')
    body.parent = root
    out['objects'].append(body)
    for k, w in wheels.items():
        w.name = bl.P(f'{car}_wheel_{k}')
        w.data.name = bl.P(f'{car}_wheel_{k}')
        w.parent = root
        out['objects'].append(w)
    for k, c in calipers.items():
        c.name = bl.P(f'{car}_caliper_{k}')
        c.parent = root
        out['objects'].append(c)
    for g, objs in parts_groups.items():
        objs = [o for o in objs if o is not None and o.name in bpy.data.objects]
        if not objs:
            continue
        j = bl.join(objs, f'{car}_{g}')
        j.parent = root
        out['objects'].append(j)
    return out


def export_glb(car, path=None, draco=True):
    path = path or os.path.join(OUT_DIR, f'car_{car}.glb')
    root = bpy.data.objects[bl.P(car)]
    sc = bl.scene()
    vl = sc.view_layers[0]
    for o in vl.objects:
        o.select_set(False, view_layer=vl)
    objs = [root] + list(root.children_recursive)
    for o in objs:
        o.hide_set(False, view_layer=vl)
        o.select_set(True, view_layer=vl)
    vl.objects.active = root
    kw = dict(filepath=path, export_format='GLB', use_selection=True, export_apply=True,
              export_cameras=False, export_lights=False, export_animations=False, export_yup=True,
              export_texcoord=False, export_normals=True, export_tangents=False,
              export_draco_mesh_compression_enable=draco,
              export_draco_mesh_compression_level=7,
              export_draco_position_quantization=14,
              export_draco_normal_quantization=11,
              export_draco_texcoord_quantization=12,
              export_draco_generic_quantization=12,
              export_extras=False, export_materials='EXPORT', use_active_scene=True)
    # bl.ctx() makes the cars scene the window's scene (the exporter needs that, not an override)
    with bl.ctx():
        try:
            bpy.ops.export_scene.gltf(**kw)
        except TypeError:
            # option names differ between exporter versions - drop unknown ones
            for k in ('export_texcoord', 'export_extras'):
                kw.pop(k, None)
            bpy.ops.export_scene.gltf(**kw)
    for o in objs:
        o.select_set(False, view_layer=vl)
    strip_prefix(path)
    return path, os.path.getsize(path)


def strip_prefix(path, prefix='car_'):
    """Blender-side names carry the shared-session prefix; the GLB contract does not."""
    with open(path, 'rb') as f:
        data = f.read()
    magic, ver, length = struct.unpack_from('<4sII', data, 0)
    clen, ctype = struct.unpack_from('<I4s', data, 12)
    js = json.loads(data[20:20 + clen].decode('utf8'))
    for key in ('nodes', 'meshes', 'materials', 'scenes'):
        for e in js.get(key, []):
            n = e.get('name')
            if n and n.startswith(prefix):
                e['name'] = n[len(prefix):]
    j = json.dumps(js, separators=(',', ':')).encode('utf8')
    j += b' ' * ((4 - len(j) % 4) % 4)
    rest = data[20 + clen:]
    out = struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(j) + len(rest)) + struct.pack('<I4s', len(j), b'JSON') + j + rest
    with open(path, 'wb') as f:
        f.write(out)


def read_glb(path):
    with open(path, 'rb') as f:
        data = f.read()
    magic, ver, length = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF', 'not a GLB'
    clen, ctype = struct.unpack_from('<I4s', data, 12)
    js = json.loads(data[20:20 + clen].decode('utf8'))
    return js, len(data)


def validate(path, car):
    js, size = read_glb(path)
    nodes = js.get('nodes', [])
    names = [n.get('name') for n in nodes]
    mats = [m.get('name') for m in js.get('materials', [])]
    mesh_tris = []
    for mesh in js.get('meshes', []):
        t = 0
        for p in mesh['primitives']:
            if 'indices' in p:
                t += js['accessors'][p['indices']]['count'] // 3
        mesh_tris.append(t)
    tris = tris_lod1 = 0
    for n in nodes:
        if 'mesh' in n:
            if n.get('name', '').endswith('_lod1'):
                tris_lod1 += mesh_tris[n['mesh']]
            else:
                tris += mesh_tris[n['mesh']]
    ext = js.get('extensionsUsed', [])
    root = [n for n in nodes if n.get('name') == car]
    wheels = {}
    for n in nodes:
        nm = n.get('name', '')
        if nm.startswith(f'{car}_wheel_') and not nm.endswith('_lod1'):
            t = n.get('translation', [0, 0, 0])
            wheels[nm] = [round(v, 4) for v in t]
    emissive = []
    for m in js.get('materials', []):
        e = m.get('emissiveFactor')
        if e and max(e) > 0:
            s = m.get('extensions', {}).get('KHR_materials_emissive_strength', {}).get('emissiveStrength', 1.0)
            emissive.append((m['name'], s))
    problems = []
    if not root:
        problems.append('missing root node')
    if not any('body' in (n or '') for n in names):
        problems.append('no body node')
    for k in ('FL', 'FR', 'RL', 'RR'):
        if f'{car}_wheel_{k}' not in wheels:
            problems.append(f'missing wheel {k}')
    bad = [m for m in mats if m not in CONTRACT_MATS]
    if bad:
        problems.append(f'non-contract materials {bad}')
    if 'KHR_draco_mesh_compression' not in ext:
        problems.append('no draco')
    if 'KHR_materials_emissive_strength' not in ext:
        problems.append('no emissive strength ext')
    for c in ('cameras', 'animations'):
        if js.get(c):
            problems.append(f'has {c}')
    if js.get('textures') or js.get('images'):
        problems.append('has textures')
    if tris > 150000:
        problems.append(f'LOD0 over budget {tris}')
    if tris_lod1 > 15000:
        problems.append(f'LOD1 over budget {tris_lod1}')
    for k in ('FL', 'FR', 'RL', 'RR'):
        if f'{car}_wheel_{k}_lod1' not in names:
            problems.append(f'missing lod1 wheel {k}')
    return dict(path=path, bytes=size, tris=tris, tris_lod1=tris_lod1, nodes=names, materials=mats, extensions=ext, wheels=wheels,
                emissive=emissive, problems=problems)
