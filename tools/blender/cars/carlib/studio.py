"""Look-dev studio + night set for checking car surfacing, and render helpers.

Everything lives in the collection `CarStudio` / `CarNight` so it never pollutes the exported cars.
"""
import bpy, math
from .bl import P, scene as _scene
from mathutils import Vector

SCRATCH = '/tmp/claude-1000/s/651273602312/scratchpad/cars'


def _coll(name):
    name = P(name)
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
    if c.name not in _scene().collection.children:
        _scene().collection.children.link(c)
    return c


def _clear_coll(name):
    c = bpy.data.collections.get(P(name))
    if c:
        for o in list(c.objects):
            bpy.data.objects.remove(o, do_unlink=True)
    return _coll(name)


def _emit_mat(name, color, strength):
    name = P(name)
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (*color, 1)
    em.inputs['Strength'].default_value = strength
    nt.links.new(em.outputs[0], out.inputs[0])
    return m


def _ground_mat(name, base, rough, wet=False):
    name = P(name)
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.inputs['Base Color'].default_value = (*base, 1)
    b.inputs['Roughness'].default_value = rough
    nt.links.new(b.outputs[0], out.inputs[0])
    if wet:
        # puddle mask: low-frequency noise -> mirror-like puddles over rough asphalt
        tc = nt.nodes.new('ShaderNodeTexCoord')
        n = nt.nodes.new('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = 0.35
        n.inputs['Detail'].default_value = 6
        nt.links.new(tc.outputs['Object'], n.inputs['Vector'])
        r = nt.nodes.new('ShaderNodeMapRange')
        r.inputs['From Min'].default_value = 0.47
        r.inputs['From Max'].default_value = 0.53
        r.inputs['To Min'].default_value = 0.42
        r.inputs['To Max'].default_value = 0.025
        nt.links.new(n.outputs['Fac'], r.inputs['Value'])
        nt.links.new(r.outputs['Result'], b.inputs['Roughness'])
        n2 = nt.nodes.new('ShaderNodeTexNoise')
        n2.inputs['Scale'].default_value = 60
        nt.links.new(tc.outputs['Object'], n2.inputs['Vector'])
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = 0.08
        nt.links.new(n2.outputs['Fac'], bump.inputs['Height'])
        nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    return m


def _plane(coll, name, size, loc, rot, mat):
    name = P(name)
    me = bpy.data.meshes.new(name)
    sx, sy = size
    me.from_pydata([(-sx / 2, -sy / 2, 0), (sx / 2, -sy / 2, 0), (sx / 2, sy / 2, 0), (-sx / 2, sy / 2, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    o.location = loc
    o.rotation_euler = rot
    coll.objects.link(o)
    return o


def _area(coll, name, size, loc, target, color=(1, 1, 1), power=500, shape='RECTANGLE'):
    name = P(name)
    ld = bpy.data.lights.get(name) or bpy.data.lights.new(name, 'AREA')
    ld.shape = shape
    ld.size = size[0]
    ld.size_y = size[1]
    ld.energy = power
    ld.color = color
    o = bpy.data.objects.new(name, ld)
    o.location = loc
    d = Vector(target) - Vector(loc)
    o.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    coll.objects.link(o)
    return o


def _world(name, top, horizon, bottom, strength=1.0):
    name = P(name)
    w = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    tc = nt.nodes.new('ShaderNodeTexCoord')
    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    cr = ramp.color_ramp
    cr.elements[0].position = 0.45
    cr.elements[0].color = (*bottom, 1)
    cr.elements[1].position = 0.52
    cr.elements[1].color = (*horizon, 1)
    e = cr.elements.new(0.85)
    e.color = (*top, 1)
    # Generated coords for world are direction-based; map z from [-1,1] to [0,1]
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.inputs['From Min'].default_value = -1
    mr.inputs['From Max'].default_value = 1
    nt.links.new(sep.outputs['Z'], mr.inputs['Value'])
    nt.links.new(mr.outputs['Result'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = strength
    nt.links.new(bg.outputs[0], out.inputs[0])
    return w


def setup_render(samples=48, res=(1600, 900)):
    s = _scene()
    s.render.engine = 'BLENDER_EEVEE'
    s.render.resolution_x, s.render.resolution_y = res
    s.render.resolution_percentage = 100
    s.render.film_transparent = False
    e = s.eevee
    e.taa_render_samples = samples
    for attr, val in (('use_raytracing', True), ('use_shadows', True), ('use_gtao', True),
                      ('fast_gi_method', 'GLOBAL_ILLUMINATION'), ('ray_tracing_method', 'SCREEN')):
        try:
            setattr(e, attr, val)
        except Exception:
            pass
    try:
        e.ray_tracing_options.resolution_scale = '1'
        e.ray_tracing_options.screen_trace_quality = 1.0
    except Exception:
        pass
    s.view_settings.view_transform = 'AgX'
    try:
        s.view_settings.look = 'AgX - Medium High Contrast'
    except Exception:
        pass
    s.render.image_settings.file_format = 'PNG'


def build_studio():
    """Neutral look-dev studio: glossy dark floor, big softbox strips, gradient world."""
    c = _clear_coll('CarStudio')
    hide_set('CarNight', True)
    hide_set('CarStudio', False)
    _plane(c, 'studio_floor', (60, 60), (0, 0, 0), (0, 0, 0), _ground_mat('studio_floor', (0.035, 0.036, 0.04), 0.32))
    strip = _emit_mat('studio_strip', (1, 1, 1), 6.0)
    # overhead long softboxes (reveal the shoulder/roof reflections)
    _plane(c, 'strip_top_a', (7.0, 0.5), (0, 1.1, 4.2), (0, 0, 0), strip).rotation_euler = (math.pi, 0, 0)
    _plane(c, 'strip_top_b', (7.0, 0.5), (0, -1.1, 4.2), (0, 0, 0), strip).rotation_euler = (math.pi, 0, 0)
    # side verticals (reveal body side + creases)
    for sgn in (1, -1):
        _plane(c, f'strip_side_{sgn}', (7.0, 0.35), (0, 5.0 * sgn, 1.9), (math.pi / 2 * sgn, 0, 0), strip)
        _plane(c, f'strip_side_lo_{sgn}', (7.0, 0.25), (0, 5.0 * sgn, 0.7), (math.pi / 2 * sgn, 0, 0), strip)
    for o in c.objects:
        if o.name.startswith('car_strip_'):
            o.visible_camera = False
    _area(c, 'key_top', (6, 2.5), (0, 0, 5), (0, 0, 0), power=900)
    _area(c, 'key_front', (3, 2), (6, 3, 3), (0, 0, 0.6), power=700)
    _area(c, 'key_rear', (3, 2), (-6, -3, 3), (0, 0, 0.6), power=500)
    _area(c, 'fill_left', (4, 1.5), (0, 6, 1.5), (0, 0, 0.6), power=300)
    s = _scene()
    s.world = _world('studio_world', (0.20, 0.21, 0.23), (0.07, 0.07, 0.08), (0.01, 0.01, 0.012), 1.0)
    setup_render()


def build_night():
    """Night car-meet look: wet asphalt with puddles, coloured rim lights, a few neon tubes."""
    c = _clear_coll('CarNight')
    hide_set('CarStudio', True)
    hide_set('CarNight', False)
    _plane(c, 'night_ground', (80, 80), (0, 0, 0), (0, 0, 0), _ground_mat('night_asphalt', (0.012, 0.012, 0.014), 0.35, wet=True))
    neon_m = _emit_mat('neon_magenta', (1.0, 0.08, 0.55), 18)
    neon_c = _emit_mat('neon_cyan', (0.05, 0.6, 1.0), 18)
    neon_o = _emit_mat('neon_orange', (1.0, 0.35, 0.05), 14)
    # neon tubes behind the car (seen in paint and puddle reflections)
    for i, (m, x, z) in enumerate(((neon_m, -2.6, 2.8), (neon_c, 0.4, 3.3), (neon_o, 3.2, 2.5))):
        o = _plane(c, f'neon_{i}', (2.6, 0.06), (x, 6.5, z), (math.pi / 2, 0, 0.12 * (i - 1)), m)
    _plane(c, 'neon_side_c', (5.0, 0.07), (0, -7.0, 2.2), (-math.pi / 2, 0, 0), neon_c)
    _area(c, 'rim_magenta', (3, 1.0), (-4.5, 4.0, 1.6), (0, 0, 0.7), color=(1.0, 0.15, 0.6), power=900)
    _area(c, 'rim_cyan', (3, 1.0), (4.0, -4.5, 1.8), (0, 0, 0.7), color=(0.2, 0.6, 1.0), power=900)
    _area(c, 'top_soft', (6, 2), (0, 0, 5.5), (0, 0, 0), color=(0.75, 0.8, 1.0), power=220)
    _area(c, 'street_orange', (1.0, 1.0), (2.0, 7.5, 6.0), (0, 0, 0), color=(1.0, 0.55, 0.2), power=1600)
    s = _scene()
    s.world = _world('night_world', (0.012, 0.014, 0.03), (0.02, 0.016, 0.03), (0.002, 0.002, 0.003), 1.0)
    setup_render(samples=64)


def hide_set(name, hidden):
    name = P(name)
    c = bpy.data.collections.get(name)
    if c is None:
        return
    c.hide_render = hidden
    c.hide_viewport = hidden


def camera(name='CarCam'):
    name = P(name)
    cam = bpy.data.objects.get(name)
    if cam is None:
        cd = bpy.data.cameras.new(name)
        cam = bpy.data.objects.new(name, cd)
        _coll('CarStudio_cam').objects.link(cam)
    return cam


VIEWS = {
    # name: (eye, target, focal_mm)
    'front34': ((6.2, 4.4, 1.55), (0.1, 0, 0.62), 50),
    'rear34': ((-6.0, 4.6, 1.75), (-0.1, 0, 0.62), 50),
    # negative lens = orthographic scale (for blueprint comparison)
    'side': ((0, 11.5, 0.75), (0, 0, 0.75), -5.0),
    'front': ((11, 0, 0.75), (0, 0, 0.75), -2.6),
    'rear': ((-11, 0, 0.75), (0, 0, 0.75), -2.6),
    'top': ((0, 0, 14), (0, 0, 0), -5.0),
    'side_persp': ((0, 11.5, 0.75), (0, 0, 0.72), 70),
    'low34': ((4.6, 3.2, 0.45), (0, 0, 0.6), 35),
    'hl_close': ((3.5, 1.7, 1.05), (1.95, 0.55, 0.70), 50),
    'wheel_close': ((2.6, 2.6, 0.55), (1.25, 0.85, 0.33), 50),
    'tl_close': ((-3.4, 1.7, 1.25), (-2.0, 0.55, 0.85), 50),
    'front34r': ((6.2, -4.4, 1.55), (0.1, 0, 0.62), 50),
}


def look(cam, eye, target, lens):
    cam.location = eye
    d = Vector(target) - Vector(eye)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    if lens < 0:
        cam.data.type = 'ORTHO'
        cam.data.ortho_scale = -lens
    else:
        cam.data.type = 'PERSP'
        cam.data.lens = lens
    cam.data.clip_start = 0.05
    cam.data.clip_end = 200


def render(path, eye, target, lens=50, res=None):
    s = _scene()
    cam = camera()
    look(cam, eye, target, lens)
    s.camera = cam
    if res:
        s.render.resolution_x, s.render.resolution_y = res
    s.render.filepath = path
    from .bl import ctx
    with ctx():
        bpy.ops.render.render(write_still=True)
    return path


def render_views(prefix, views, scale=1.0, offset=(0, 0, 0), extra=None, res=None):
    out = []
    allv = dict(VIEWS)
    if extra:
        allv.update(extra)
    for v in views:
        eye, tgt, lens = allv[v]
        eye = tuple(e * scale + o for e, o in zip(eye, offset))
        tgt = tuple(t + o for t, o in zip(tgt, offset))
        out.append(render(f'{SCRATCH}/{prefix}_{v}.png', eye, tgt, lens, res))
    return out


def isolate(collection_names, lod=0):
    """Show only the listed car collections (+ studio / night), at one level of detail."""
    collection_names = [P(n) for n in collection_names]
    keep = set(collection_names) | {P('CarStudio'), P('CarNight'), P('CarStudio_cam')}
    for c in _scene().collection.children:
        if c.name in keep:
            continue
        c.hide_render = True
    for n in collection_names:
        c = bpy.data.collections.get(n)
        if c:
            c.hide_render = False
            c.hide_viewport = False
            for o in c.all_objects:
                if o is not None and o.type == 'MESH':
                    lod1 = o.name.endswith('_lod1') or o.name.split('.')[0].endswith('_lod1')
                    o.hide_render = lod1 != (lod == 1)


def zebra(car_collections, stripes=28.0):
    """Surface check: mirror paint under a striped world (reflection lines expose ripples)."""
    import bpy
    from . import materials as M
    w = bpy.data.worlds.get('car_ZebraWorld') or bpy.data.worlds.new('car_ZebraWorld')
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    tc = nt.nodes.new('ShaderNodeTexCoord')
    wv = nt.nodes.new('ShaderNodeTexWave')
    wv.wave_type = 'BANDS'
    wv.bands_direction = 'Z'
    wv.inputs['Scale'].default_value = stripes
    wv.inputs['Distortion'].default_value = 0.0
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.48
    ramp.color_ramp.elements[1].position = 0.52
    em = nt.nodes.new('ShaderNodeBackground')
    out = nt.nodes.new('ShaderNodeOutputWorld')
    nt.links.new(tc.outputs['Generated'], wv.inputs['Vector'])
    nt.links.new(wv.outputs['Fac'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], em.inputs['Color'])
    nt.links.new(em.outputs[0], out.inputs['Surface'])
    _scene().world = w
    M.tune('CarPaint', base=(0.9, 0.9, 0.9), metallic=1.0, rough=0.02, coat=0.0)
    isolate(car_collections)
    for c in ('CarStudio', 'CarNight'):
        cc = bpy.data.collections.get(P(c))
        if cc:
            cc.hide_render = True
