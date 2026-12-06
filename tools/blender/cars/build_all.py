"""Regenerate every showcase car GLB (and optionally its renders).

Run inside Blender (5.x), preferably a separate background process (a car takes 2-4 min):
    blender --background --factory-startup --python tools/blender/cars/build_all.py -- [--renders] [car ...]
or from a live session:
    exec(compile(open('<repo>/tools/blender/cars/build_all.py').read(), 'build_all', 'exec'))
Everything is created in the scene `cars_work` with `car_`-prefixed datablocks (the prefix is stripped
from the GLB), so a shared session is left alone; the window shows `cars_work` only for the duration
of a call (the glTF exporter and the renderer need it to be the window's scene).

Outputs: apps/demo/public/showcase/car_<name>.glb (Draco, glTF Y-up; LOD0 <= 150k tris plus `_lod1`
sibling nodes <= 15k) and, with --renders,
docs/media/cars/<name>_studio.png, <name>_studio_rear.png, <name>_night.png.
All geometry is procedural (carlib + one module per car); nothing is downloaded.
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else \
    '/home/adam/threejs-next-plugins/tools/blender/cars'
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
CARS = ['hatch', 'ev', 'jdm', 'super', 'muscle', 'truck']


def build_all(cars=None, renders=False, h=0.0125):
    """Everything runs inside the private `cars_work` scene (Blender may be shared)."""
    from carlib import bl
    return bl.run(_build_all, cars, renders, h)


def _build_all(cars=None, renders=False, h=0.0125):
    from carlib import studio as st
    out = {}
    for name in cars or CARS:
        mod = importlib.import_module(name)
        log = mod.build(export=True, h=h)
        out[name] = log.get('glb')
        if renders:
            d = os.path.join(REPO, 'docs', 'media', 'cars')
            os.makedirs(d, exist_ok=True)
            st.build_studio()
            st.setup_render(48)
            st.isolate([f'Car_{name}'])
            st.render(os.path.join(d, f'{name}_studio.png'), *st.VIEWS['front34'])
            st.render(os.path.join(d, f'{name}_studio_rear.png'), *st.VIEWS['rear34'])
            st.build_night()
            st.isolate([f'Car_{name}'])
            st.render(os.path.join(d, f'{name}_night.png'), *st.VIEWS['front34'])
    return out


if __name__ == '__main__' or 'build_all' in globals().get('__name__', ''):
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    names = [a for a in argv if not a.startswith('--')]
    print(build_all(names or None, renders='--renders' in argv))
