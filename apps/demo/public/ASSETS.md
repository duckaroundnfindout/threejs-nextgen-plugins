
## Showcase cars (`showcase/car_*.glb`)
Original procedural models generated in Blender by the scripts in `tools/blender/cars/` in this
repository (shared library `carlib/`, one module per car, driver `build_all.py`). No downloaded models,
textures, photos or blueprints are included or used as geometry. `car_hatch` (a 2019 European hot-hatch), `car_super` (a mid-engined supercar), `car_muscle` (a muscle coupe), `car_truck` (a pickup),
`car_ev` (a 2020s electric performance crossover) and `car_jdm` (a 1990s Japanese sports coupe) are
unbranded design likenesses: they carry no manufacturer logos, badges, wordmarks or model names. Released
under the repository's MIT licence. Draco decoder files in `draco/` are from three.js
(`examples/jsm/libs/draco`, Apache-2.0, Google Draco).

## Horde characters (`horde/`)
- `horde/RobotExpressive.glb` — "Robot Expressive" by Tomás Laulhé (Quaternius), CC0 1.0 (public domain).
  Modifications (glTF export, animation naming) by Don McCurdy, CC0. Source: three.js examples
  (`examples/models/gltf/RobotExpressive/`), https://quaternius.com/
- `horde/Fox.glb` — "Fox" from the Khronos glTF-Sample-Models / glTF-Sample-Assets repository:
  low-poly model by PixelMannen (CC0 1.0); rigging and animation by @tomkranis on Sketchfab (CC-BY 4.0,
  https://sketchfab.com/models/371dea88d7e04a76af5763f2a36866bc); glTF conversion by @AsoboStudio and
  @scurest (CC-BY 4.0). Unmodified.
All other Horde demo content (plaza, stage, trucks, trees, grass) is procedural, generated at runtime.

## Midnight Meet props and people (`props/`)
Original low-poly models generated in Blender by the scripts in `tools/blender/props/` in this repository
(`make_props.py`, `make_people.py`, shared helpers in `proplib.py`). No downloaded models or textures are
used. Signage text is invented and refers to no real business. Released under the repository's MIT licence.

## Canyon Run and Highland
All rock, terrain, vegetation and set pieces are procedural, generated at load time.
