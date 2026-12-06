"""
Build every Midnight Meet asset generated here, in a throwaway background Blender:

    blender -b --factory-startup --python tools/blender/props/build.py

Writes apps/demo/public/props/props.glb (set dressing) and apps/demo/public/props/people.glb
(stylised rigged spectators for Horde).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_props  # noqa: E402

print('PROPS', json.dumps(make_props.build_all()))
try:
    import make_people  # noqa: E402
    print('PEOPLE', json.dumps(make_people.build_all()))
except ImportError:
    pass
