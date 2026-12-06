"""Car material library. Material NAMES are an engine API - do not rename."""
import bpy

# name: dict of Principled inputs
SPEC = {
    'CarPaint': dict(base=(0.55, 0.02, 0.03), metallic=0.65, rough=0.25, coat=1.0, coat_rough=0.03),
    'CarPaintAccent': dict(base=(0.9, 0.18, 0.02), metallic=0.4, rough=0.3, coat=1.0, coat_rough=0.04),
    'CarGlass': dict(base=(0.010, 0.012, 0.014), metallic=0.0, rough=0.02, spec=0.5, alpha=0.42),
    'CarTrim': dict(base=(0.012, 0.012, 0.013), metallic=0.0, rough=0.42),
    'CarChrome': dict(base=(0.9, 0.9, 0.92), metallic=1.0, rough=0.06),
    'CarRubber': dict(base=(0.025, 0.025, 0.026), metallic=0.0, rough=0.82),
    'CarRim': dict(base=(0.72, 0.73, 0.75), metallic=1.0, rough=0.18),
    'CarBrakeDisc': dict(base=(0.35, 0.34, 0.33), metallic=1.0, rough=0.42),
    'CarCaliper': dict(base=(0.75, 0.03, 0.02), metallic=0.0, rough=0.35, coat=0.6),
    'CarHeadlight': dict(base=(0.9, 0.95, 1.0), metallic=0.0, rough=0.15, emit=(0.85, 0.92, 1.0), strength=12.0),
    'CarDRL': dict(base=(0.9, 0.95, 1.0), metallic=0.0, rough=0.2, emit=(0.8, 0.9, 1.0), strength=10.0),
    'CarTaillight': dict(base=(0.35, 0.0, 0.0), metallic=0.0, rough=0.2, emit=(1.0, 0.02, 0.01), strength=8.0),
    'CarIndicator': dict(base=(0.5, 0.25, 0.0), metallic=0.0, rough=0.2, emit=(1.0, 0.45, 0.0), strength=0.0),
    'CarLampHousing': dict(base=(0.08, 0.08, 0.085), metallic=1.0, rough=0.18),
    'CarUnderglow': dict(base=(0.1, 0.1, 0.1), metallic=0.0, rough=0.5, emit=(0.1, 0.4, 1.0), strength=6.0),
    'CarPlate': dict(base=(0.045, 0.047, 0.052), metallic=0.0, rough=0.5),
    'CarHole': dict(base=(1.0, 0.0, 1.0), metallic=0.0, rough=0.5),   # build-time only, never exported
    'CarInterior': dict(base=(0.035, 0.034, 0.033), metallic=0.0, rough=0.75),
}


_TUNED = {}


def get(name, paint=None):
    s = dict(SPEC[name])
    s.update(_TUNED.get(name, {}))
    m = bpy.data.materials.get('car_' + name)
    if m is None:
        m = bpy.data.materials.new('car_' + name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get('Principled BSDF')
    if b is None:
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        b = nt.nodes.new('ShaderNodeBsdfPrincipled')
        nt.links.new(b.outputs[0], out.inputs[0])
    base = paint if (paint is not None and name == 'CarPaint') else s['base']
    b.inputs['Base Color'].default_value = (*base, 1)
    b.inputs['Metallic'].default_value = s.get('metallic', 0)
    b.inputs['Roughness'].default_value = s.get('rough', 0.5)
    if 'spec' in s:
        b.inputs['Specular IOR Level'].default_value = s['spec']
    b.inputs['Coat Weight'].default_value = s.get('coat', 0.0)
    b.inputs['Coat Roughness'].default_value = s.get('coat_rough', 0.03)
    if 'emit' in s:
        b.inputs['Emission Color'].default_value = (*s['emit'], 1)
        b.inputs['Emission Strength'].default_value = s['strength']
    else:
        b.inputs['Emission Strength'].default_value = 0.0
    b.inputs['Alpha'].default_value = s.get('alpha', 1.0)
    if 'alpha' in s:
        try:
            m.surface_render_method = 'BLENDED'
        except Exception:
            pass
    m.diffuse_color = (*base, s.get('alpha', 1.0))
    return m


def all_mats():
    """(Re)apply the library defaults to every contract material (drops per-car tuning)."""
    _TUNED.clear()
    return {n: get(n) for n in SPEC}


def tune(name, **kw):
    """Per-car override of a contract material (e.g. rim colour); same keys as SPEC."""
    _TUNED.setdefault(name, {}).update(kw)
    return get(name)


def set_paint(rgb):
    tune('CarPaint', base=tuple(rgb))


def set_lights(on=True, scale=1.0):
    for n in ('CarHeadlight', 'CarDRL', 'CarTaillight', 'CarUnderglow'):
        m = bpy.data.materials.get('car_' + n)
        if m:
            m.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = (SPEC[n]['strength'] * scale if on else 0.0)


def set_underglow(rgb, strength=6.0):
    m = get('CarUnderglow')
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Emission Color'].default_value = (*rgb, 1)
    b.inputs['Emission Strength'].default_value = strength
