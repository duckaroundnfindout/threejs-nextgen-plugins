"""
Procedural car generator for the threejs-nextgen showcase ("Midnight Meet").

Run inside Blender (5.x):   exec(open('<repo>/tools/blender/make_cars.py').read())
Builds parametric cars in a collection `NG_Cars` (leaves everything else in the file alone) and
exports one Draco-compressed GLB per car into apps/demo/public/showcase/.

Everything is generated from the numbers below: no external or copyrighted assets.
Convention while modelling: +X = front of car, +Y = left, +Z = up, metres, wheels touch z = 0.
"""
import bpy, bmesh, math, os
from mathutils import Vector, Matrix

REPO = globals().get('NG_REPO', '/home/adam/threejs-next-plugins')
OUT = os.path.join(REPO, 'apps/demo/public/showcase')
SUBDIV = globals().get('NG_SUBDIV', 4)          # 4 -> ~350k triangles per body (food for Strata)
ONLY = globals().get('NG_ONLY', None)           # build a single preset by name
EXPORT = globals().get('NG_EXPORT', True)


def sstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


# ----------------------------------------------------------------------------------------------
# Presets. Stations are given as fractions of half-length (+1 = nose, -1 = tail).
# ----------------------------------------------------------------------------------------------
PRESETS = {
    # low mid-engine-ish wedge
    'apex': dict(length=4.45, width=0.97, clearance=0.13, wheel_r=0.335, wheel_w=0.27, axle_f=1.36, axle_r=-1.30,
                 nose_h=0.56, cowl_h=0.83, deck_h=0.90, tail_h=0.80, roof_h=1.18,
                 ws_base=0.36, ws_top=0.04, roof_end=-0.22, rw_end=-0.78, cabin_w=0.84, spoiler=0.14, tumble=0.9),
    # long-hood fastback GT / muscle
    'vandal': dict(length=4.85, width=0.98, clearance=0.16, wheel_r=0.36, wheel_w=0.28, axle_f=1.50, axle_r=-1.42,
                   nose_h=0.66, cowl_h=0.92, deck_h=0.98, tail_h=0.86, roof_h=1.33,
                   ws_base=0.20, ws_top=-0.02, roof_end=-0.34, rw_end=-0.86, cabin_w=0.83, spoiler=0.06, tumble=1.0),
    # hot hatch: short, tall, wheels at the corners
    'pocket': dict(length=3.95, width=0.90, clearance=0.15, wheel_r=0.325, wheel_w=0.235, axle_f=1.30, axle_r=-1.26,
                   nose_h=0.68, cowl_h=0.95, deck_h=1.02, tail_h=0.98, roof_h=1.45,
                   ws_base=0.44, ws_top=0.16, roof_end=-0.70, rw_end=-0.93, cabin_w=0.86, spoiler=0.10, tumble=1.05),
}


def station(P, s):
    """Body parameters at station s in [-1, 1]."""
    # plan-view width: full in the middle, rounded-off nose and tail
    w = P['width'] * (1.0 - 0.30 * abs(s) ** 4.0 - 0.05 * abs(s) ** 14.0)
    if s < 0:
        w = P['width'] * (1.0 - 0.22 * abs(s) ** 5.0 - 0.05 * abs(s) ** 14.0)
    # belt line
    if s >= P['ws_base']:
        hb = lerp(P['cowl_h'], P['nose_h'], sstep(P['ws_base'], 1.0, s) ** 1.8)
    else:
        hb = lerp(P['cowl_h'], P['deck_h'], sstep(P['ws_base'], P['rw_end'], s))
        hb = lerp(hb, P['tail_h'], sstep(P['rw_end'] * 0.9, -1.0, s))
    # haunches over the wheels
    half = P['length'] / 2
    for ax in (P['axle_f'], P['axle_r']):
        hb += 0.045 * math.exp(-((s * half - ax) / 0.42) ** 2)
    # roof line
    cab_f = sstep(P['ws_base'], P['ws_top'], s)       # windscreen
    cab_r = 1.0 - sstep(P['roof_end'], P['rw_end'], s)   # rear glass
    cab = min(cab_f, cab_r) if s < P['ws_base'] else 0.0
    cab = max(0.0, cab)
    crown = 0.035
    hr = lerp(hb + crown, P['roof_h'], cab)
    # underside: sweep up at the ends
    z0 = P['clearance'] + 0.16 * sstep(0.72, 1.0, abs(s)) ** 1.5
    # pinch everything together at the very tips so the cap is small and rounds nicely
    tip = sstep(0.93, 1.0, abs(s))
    mid = (hb + z0) * 0.5 + 0.02
    hb = lerp(hb, mid + 0.13, tip * 0.75)
    hr = lerp(hr, mid + 0.15, tip * 0.75)
    z0 = lerp(z0, mid - 0.12, tip * 0.75)
    return w, z0, hb, hr, cab


def profile(P, s):
    """Half cross-section (y >= 0) from bottom centre to top centre, 12 points."""
    w, z0, hb, hr, cab = station(P, s)
    side = hb - z0
    hood_w = [0.84, 0.62, 0.42, 0.21]
    cab_w = [P['cabin_w'] * 1.0, P['cabin_w'] * 0.93 * P['tumble'] ** 0.0, P['cabin_w'] * 0.80, P['cabin_w'] * 0.42]
    cab_w[1] = P['cabin_w'] * (0.90 if P['tumble'] < 1 else 0.94)
    hood_h = [0.40, 0.72, 0.91, 1.0]
    cab_h = [0.10, 0.74, 0.95, 1.0]
    pts = [
        (0.0, z0),
        (0.55 * w, z0),
        (0.90 * w, z0 + 0.03),
        (1.00 * w, z0 + 0.13),
        (1.005 * w, z0 + side * 0.55),
        (0.99 * w, hb - 0.07),
        (0.94 * w, hb),
    ]
    for i in range(4):
        ww = lerp(hood_w[i], cab_w[i], cab) * w
        hh = hb + (hr - hb) * lerp(hood_h[i], cab_h[i], cab)
        pts.append((ww, hh))
    pts.append((0.0, hr))
    return pts


def new_obj(name, mesh, coll):
    ob = bpy.data.objects.new(name, mesh)
    coll.objects.link(ob)
    return ob


def activate(ob):
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def get_mat(name, **kw):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    for k, v in kw.items():
        if k in b.inputs:
            b.inputs[k].default_value = v
    return m


def materials():
    return dict(
        paint=get_mat('CarPaint', **{'Base Color': (0.55, 0.02, 0.03, 1), 'Metallic': 0.55, 'Roughness': 0.28, 'Coat Weight': 1.0, 'Coat Roughness': 0.04}),
        glass=get_mat('CarGlass', **{'Base Color': (0.012, 0.016, 0.02, 1), 'Metallic': 0.0, 'Roughness': 0.03}),
        trim=get_mat('CarTrim', **{'Base Color': (0.015, 0.015, 0.017, 1), 'Metallic': 0.0, 'Roughness': 0.55}),
        rubber=get_mat('CarRubber', **{'Base Color': (0.012, 0.012, 0.012, 1), 'Metallic': 0.0, 'Roughness': 0.85}),
        rim=get_mat('CarRim', **{'Base Color': (0.62, 0.63, 0.66, 1), 'Metallic': 1.0, 'Roughness': 0.22}),
        head=get_mat('CarHeadlight', **{'Base Color': (0.9, 0.95, 1.0, 1), 'Emission Color': (0.85, 0.92, 1.0, 1), 'Emission Strength': 12.0, 'Roughness': 0.1}),
        tail=get_mat('CarTaillight', **{'Base Color': (0.5, 0.0, 0.0, 1), 'Emission Color': (1.0, 0.03, 0.02, 1), 'Emission Strength': 8.0, 'Roughness': 0.15}),
        glow=get_mat('CarUnderglow', **{'Base Color': (0.0, 0.0, 0.0, 1), 'Emission Color': (0.1, 0.9, 1.0, 1), 'Emission Strength': 10.0, 'Roughness': 0.5}),
        caliper=get_mat('CarCaliper', **{'Base Color': (0.8, 0.5, 0.02, 1), 'Metallic': 0.2, 'Roughness': 0.4}),
    )


# ----------------------------------------------------------------------------------------------
def build_body(P, name, coll, M):
    half = P['length'] / 2
    NS = 44
    bm = bmesh.new()
    rings = []
    for i in range(NS):
        # denser near the ends where curvature is high
        t = i / (NS - 1)
        s = math.cos(math.pi * t)
        s = math.copysign(abs(s) ** 0.85, s)
        pts = profile(P, s)
        ring = []
        for (y, z) in pts:
            ring.append(bm.verts.new((s * half, y, z)))
        for (y, z) in reversed(pts[1:-1]):
            ring.append(bm.verts.new((s * half, -y, z)))
        rings.append(ring)
    n = len(rings[0])
    for a, b in zip(rings[:-1], rings[1:]):
        for j in range(n):
            k = (j + 1) % n
            bm.faces.new((a[j], b[j], b[k], a[k]))
    bm.faces.new(rings[0])
    bm.faces.new(list(reversed(rings[-1])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name + '_body')
    bm.to_mesh(me)
    bm.free()
    body = new_obj(name + '_body', me, coll)

    activate(body)
    mod = body.modifiers.new('sub', 'SUBSURF')
    mod.levels = SUBDIV
    mod.render_levels = SUBDIV
    bpy.ops.object.modifier_apply(modifier='sub')

    # wheel arches: boolean-cut cylinders
    cut_bm = bmesh.new()
    ra = P['wheel_r'] + 0.045
    for ax in (P['axle_f'], P['axle_r']):
        for side in (1, -1):
            mat = Matrix.Translation((ax, side * (P['width'] + 0.02), P['wheel_r'] + 0.005)) @ Matrix.Rotation(math.pi / 2, 4, 'X')
            bmesh.ops.create_cone(cut_bm, cap_ends=True, segments=96, radius1=ra, radius2=ra, depth=(P['wheel_w'] + 0.14) * 2, matrix=mat)
    cut_me = bpy.data.meshes.new(name + '_cut')
    cut_bm.to_mesh(cut_me)
    cut_bm.free()
    cutter = new_obj(name + '_cut', cut_me, coll)
    bmod = body.modifiers.new('arches', 'BOOLEAN')
    bmod.operation = 'DIFFERENCE'
    bmod.object = cutter
    bmod.solver = 'EXACT'
    activate(body)
    bpy.ops.object.modifier_apply(modifier='arches')
    bpy.data.objects.remove(cutter, do_unlink=True)

    # materials by region
    body.data.materials.clear()
    for key in ('paint', 'glass', 'trim', 'head', 'tail', 'glow'):
        body.data.materials.append(M[key])
    idx = dict(paint=0, glass=1, trim=2, head=3, tail=4, glow=5)
    me = body.data
    W = P['width']
    for poly in me.polygons:
        c = poly.center
        nrm = poly.normal
        s = c.x / half
        w, z0, hb, hr, cab = station(P, s)
        mi = idx['paint']
        # greenhouse glass (with pillars left as paint)
        if cab > 0.02 and c.z > hb + 0.045 and c.z < hr - 0.045 - 0.03 * cab:
            is_side = abs(nrm.y) > 0.55
            pillar_b = is_side and (-0.02 < s - (P['ws_top'] + P['roof_end']) * 0.5 < 0.02)
            pillar_a = is_side and (cab < 0.93 and s > P['ws_top'])           # A pillar zone on the side
            pillar_c = is_side and (cab < 0.80 and s < P['roof_end'])         # C pillar
            corner = (not is_side) and abs(c.y) > w * P['cabin_w'] * 0.80 and abs(nrm.y) > 0.30
            if not (pillar_a or pillar_b or pillar_c or corner):
                mi = idx['glass']
        # windscreen + rear glass: the sloped top surface between cowl/deck and roof
        if 0.10 < cab < 0.90 and c.z > hb + 0.05 and abs(c.y) < w * P['cabin_w'] * 0.80 and abs(nrm.y) < 0.55:
            mi = idx['glass']
        # underside + rocker + wheel wells = trim
        if c.z < z0 + 0.10 and nrm.z < 0.3:
            mi = idx['trim']
        for ax in (P['axle_f'], P['axle_r']):
            d = math.hypot(c.x - ax, c.z - (P['wheel_r'] + 0.005))
            if d < P['wheel_r'] + 0.05 and abs(c.y) < W * 1.02 and abs(nrm.y) < 0.6:
                mi = idx['trim']
        # underglow strip along the rocker underside edges
        if abs(s) < 0.55 and c.z < z0 + 0.02 and abs(c.y) > w * 0.62 and abs(c.y) < w * 0.86 and nrm.z < -0.5:
            mi = idx['glow']
        # front fascia
        if s > 0.90 and nrm.x > 0.2:
            zf = (c.z - z0) / max(1e-3, hb - z0)
            if 0.52 < zf < 0.86 and abs(c.y) > w * 0.42:
                mi = idx['head']
            elif 0.06 < zf < 0.40 and abs(c.y) < w * 0.70:
                mi = idx['trim']     # grille / intake
        # tail: full-width light bar + diffuser
        if s < -0.90 and nrm.x < -0.2:
            zf = (c.z - z0) / max(1e-3, hb - z0)
            if 0.66 < zf < 0.86:
                mi = idx['tail']
            elif zf < 0.30 and abs(c.y) < w * 0.75:
                mi = idx['trim']
        poly.material_index = mi
        poly.use_smooth = True
    return body


def lathe(bm, prof, segs, axis_matrix):
    """Revolve a (radius, offset) profile around the local Y axis."""
    rings = []
    for i in range(segs):
        a = 2 * math.pi * i / segs
        ring = [bm.verts.new(axis_matrix @ Vector((r * math.cos(a), o, r * math.sin(a)))) for (r, o) in prof]
        rings.append(ring)
    faces = []
    for i in range(segs):
        a, b = rings[i], rings[(i + 1) % segs]
        for j in range(len(prof) - 1):
            faces.append(bm.faces.new((a[j], a[j + 1], b[j + 1], b[j])))
    return faces


def build_wheel(P, name, coll, M):
    R, Wd = P['wheel_r'], P['wheel_w']
    rr = R * 0.70          # rim radius
    hw = Wd / 2
    bm = bmesh.new()
    I = Matrix.Identity(4)
    # tyre
    tyre_prof = [(rr, -hw * 0.92), (rr + 0.012, -hw), (R - 0.03, -hw), (R - 0.006, -hw * 0.82), (R, -hw * 0.55), (R, hw * 0.55),
                 (R - 0.006, hw * 0.82), (R - 0.03, hw), (rr + 0.012, hw), (rr, hw * 0.92)]
    f_tyre = lathe(bm, tyre_prof, 72, I)
    # rim barrel + lip
    rim_prof = [(rr, hw * 0.92), (rr - 0.012, hw * 0.92), (rr - 0.02, hw * 0.70), (rr - 0.03, -hw * 0.80), (rr - 0.012, -hw * 0.92), (rr, -hw * 0.92)]
    f_rim = lathe(bm, rim_prof, 72, I)
    # hub
    hub_prof = [(0.0, hw * 0.74), (0.055, hw * 0.74), (0.07, hw * 0.66), (0.07, hw * 0.40), (0.0, hw * 0.40)]
    f_rim += lathe(bm, hub_prof, 32, I)
    # brake disc (behind the spokes)
    disc_prof = [(0.06, hw * 0.28), (rr * 0.80, hw * 0.28), (rr * 0.80, hw * 0.18), (0.06, hw * 0.18)]
    f_disc = lathe(bm, disc_prof, 48, I)
    # spokes: 5 twin spokes
    f_spoke = []
    for k in range(5):
        for off in (-0.16, 0.16):
            a = 2 * math.pi * k / 5 + off
            m = Matrix.Rotation(a, 4, 'Y') @ Matrix.Translation(((rr - 0.02 + 0.05) * 0.5, hw * 0.60, 0)) @ Matrix.Rotation(0.10, 4, 'Z')
            r = bmesh.ops.create_cube(bm, size=1.0, matrix=m @ Matrix.Diagonal((rr - 0.02 - 0.05, 0.028, 0.034, 1)))
            fs = set()
            for v in r['verts']:
                fs.update(v.link_faces)
            f_spoke += list(fs)
    # caliper
    m = Matrix.Rotation(0.6, 4, 'Y') @ Matrix.Translation((rr * 0.62, hw * 0.24, 0))
    r = bmesh.ops.create_cube(bm, size=1.0, matrix=m @ Matrix.Diagonal((0.07, 0.07, 0.16, 1)))
    f_cal = set()
    for v in r['verts']:
        f_cal.update(v.link_faces)
    bm.faces.ensure_lookup_table()
    for f in f_tyre:
        f.material_index = 0
    for f in f_rim + f_spoke:
        f.material_index = 1
    for f in f_disc:
        f.material_index = 2
    for f in f_cal:
        f.material_index = 3
    for f in bm.faces:
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name + '_wheel')
    bm.to_mesh(me)
    bm.free()
    for key in ('rubber', 'rim', 'trim', 'caliper'):
        me.materials.append(M[key])
    wheels = []
    for tag, ax, side in (('FL', P['axle_f'], 1), ('FR', P['axle_f'], -1), ('RL', P['axle_r'], 1), ('RR', P['axle_r'], -1)):
        ob = new_obj(f'{name}_wheel_{tag}', me, coll)
        ob.location = (ax, side * (P['width'] - P['wheel_w'] / 2 + 0.015), R)
        if side < 0:
            ob.rotation_euler = (0, 0, math.pi)
        wheels.append(ob)
    return wheels


def build_extras(P, name, coll, M, body):
    """Mirrors, spoiler, splitter, exhausts: small parts that sell the silhouette."""
    half = P['length'] / 2
    bm = bmesh.new()

    def box(center, size, mat_i, rot=None, bevel=0.0):
        m = Matrix.Translation(center)
        if rot:
            m = m @ rot
        r = bmesh.ops.create_cube(bm, size=1.0, matrix=m @ Matrix.Diagonal((*size, 1)))
        fs = set()
        for v in r['verts']:
            fs.update(v.link_faces)
        for f in fs:
            f.material_index = mat_i
        return r

    # mirrors
    s_m = P['ws_base'] - 0.03
    w, z0, hb, hr, cab = station(P, s_m)
    for side in (1, -1):
        r = bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=0.5,
                                      matrix=Matrix.Translation((s_m * half, side * (w * 0.95 + 0.08), hb + 0.07)) @ Matrix.Diagonal((0.11, 0.19, 0.10, 1)))
        for v in r['verts']:
            for f in v.link_faces:
                f.material_index = 0
        box((s_m * half + 0.01, side * (w * 0.93), hb + 0.035), (0.05, 0.10, 0.03), 1)
    # rear spoiler / ducktail wing
    if P['spoiler'] > 0.08:
        s_s = -0.90
        w, z0, hb, hr, cab = station(P, s_s)
        z = max(hb, hr) + P['spoiler']
        box((s_s * half, 0, z), (0.24, w * 1.72, 0.022), 1, Matrix.Rotation(-0.14, 4, 'Y'))
        for side in (1, -1):
            box((s_s * half + 0.02, side * w * 0.55, z - P['spoiler'] * 0.5), (0.10, 0.03, P['spoiler'] + 0.02), 1)
            box((s_s * half, side * w * 0.86, z + 0.01), (0.26, 0.016, 0.09), 1, Matrix.Rotation(-0.14, 4, 'Y'))
    # front splitter
    w, z0, hb, hr, cab = station(P, 0.9)
    box((0.905 * half, 0, P['clearance'] + 0.075), (0.30, w * 1.72, 0.018), 1)
    # side skirts
    for side in (1, -1):
        box((0.02 * half, side * P['width'] * 0.985, P['clearance'] + 0.02), (P['length'] * 0.40, 0.035, 0.035), 1)
    # exhaust tips
    w, z0, hb, hr, cab = station(P, -0.93)
    for side in (1, -1):
        r = bmesh.ops.create_cone(bm, cap_ends=False, segments=24, radius1=0.05, radius2=0.05, depth=0.14,
                                  matrix=Matrix.Translation((-0.955 * half, side * w * 0.42, z0 + 0.06)) @ Matrix.Rotation(math.pi / 2, 4, 'Y'))
        for v in r['verts']:
            for f in v.link_faces:
                f.material_index = 2
    # licence plates (blank, emissive-free)
    for f in bm.faces:
        f.smooth = len(f.verts) > 3 and f.calc_area() < 0.004
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name + '_extras')
    bm.to_mesh(me)
    bm.free()
    me.materials.append(M['paint'])
    me.materials.append(M['trim'])
    me.materials.append(M['rim'])
    return new_obj(name + '_extras', me, coll)


def build_car(name, P, coll, M, x_offset):
    root = bpy.data.objects.new(name, None)
    coll.objects.link(root)
    root.location = (0, x_offset, 0)
    body = build_body(P, name, coll, M)
    parts = [body] + build_wheel(P, name, coll, M) + [build_extras(P, name, coll, M, body)]
    for p in parts:
        p.parent = root
    return root, parts


def main():
    coll = bpy.data.collections.get('NG_Cars')
    if coll:
        for ob in list(coll.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
    else:
        coll = bpy.data.collections.new('NG_Cars')
        bpy.context.scene.collection.children.link(coll)
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    M = materials()
    os.makedirs(OUT, exist_ok=True)
    stats = {}
    for i, (name, P) in enumerate(PRESETS.items()):
        if ONLY and name != ONLY:
            continue
        root, parts = build_car(name, P, coll, M, i * 3.0)
        tris = sum(sum(len(p.vertices) - 2 for p in ob.data.polygons) for ob in parts)
        stats[name] = tris
        if EXPORT:
            bpy.ops.object.select_all(action='DESELECT')
            root.select_set(True)
            for p in parts:
                p.select_set(True)
            loc = root.location.copy()
            root.location = (0, 0, 0)
            bpy.ops.export_scene.gltf(
                filepath=os.path.join(OUT, f'car_{name}.glb'), export_format='GLB', use_selection=True,
                export_apply=True, export_yup=True, export_draco_mesh_compression_enable=True,
                export_draco_mesh_compression_level=6, export_draco_position_quantization=14,
                export_draco_normal_quantization=10, export_texcoords=False, export_materials='EXPORT',
                export_animations=False, export_cameras=False, export_lights=False,
            )
            root.location = loc
            stats[name + '_kb'] = round(os.path.getsize(os.path.join(OUT, f'car_{name}.glb')) / 1024)
    return stats


result = main()
