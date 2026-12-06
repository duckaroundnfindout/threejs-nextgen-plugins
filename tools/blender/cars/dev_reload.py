"""Dev helper: exec in Blender to (re)load the car library modules."""
import sys, importlib
P = '/home/adam/threejs-next-plugins/tools/blender/cars'
if P not in sys.path:
    sys.path.insert(0, P)
import carlib
_mods = ['carlib.sdf', 'carlib.mesher', 'carlib.bl', 'carlib.body', 'carlib.materials', 'carlib.studio',
         'carlib.surf', 'carlib.build', 'carlib.parts', 'carlib.wheels', 'carlib.export', 'carlib.common', 'hatch', 'ev', 'coupe', 'jdm', 'classic', 'muscle', 'wedge', 'concept', 'kei', 'truck']
for _m in _mods:
    if _m in sys.modules:
        importlib.reload(sys.modules[_m])
    else:
        try:
            importlib.import_module(_m)
        except ModuleNotFoundError:
            pass
