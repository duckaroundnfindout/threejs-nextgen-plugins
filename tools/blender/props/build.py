"""
Build every Midnight Meet asset generated here, in a throwaway background Blender:

    blender -b --factory-startup --python tools/blender/props/build.py [-- props|people]

Writes apps/demo/public/props/props.glb (set dressing) and apps/demo/public/props/person_<name>.glb
(rigged spectators for Horde). Pass `props` or `people` after `--` to build only one of them.
Quick visual check of the people: preview_people.py.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
only = sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv and len(sys.argv) > sys.argv.index('--') + 1 else None

if only in (None, 'props'):
    import make_props  # noqa: E402
    print('PROPS', json.dumps(make_props.build_all()))
if only in (None, 'people'):
    import make_people  # noqa: E402
    print('PEOPLE', json.dumps(make_people.build_all()))
