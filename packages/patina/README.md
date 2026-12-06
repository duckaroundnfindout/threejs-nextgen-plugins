# @threejs-nextgen/patina

Procedural, weathered PBR surfaces for three.js (WebGL2, `MeshStandardMaterial` / `MeshPhysicalMaterial`).
It downloads no textures and needs no UVs. Materials are generated in WASM workers (Rust, `simd128`, no wasm-bindgen)
and cached in IndexedDB. Non-tiling world-space mapping and geometry-aware weathering are driven by one `wear` slider.
It also provides world-space decals without decal geometry, and hero shaders that upgrade GLB materials by name.

Demo: `apps/demo/patina.html`. Query parameters: `?kind=brick&wear=0.6&decals=0&tiling=0&night=1&cam=near|ground|far|car&bench=1`.

## Quick start

```ts
import { Patina } from '@threejs-nextgen/patina';

const patina = pipeline.addEffect(new Patina());      // or standalone: patina.update(time, rain, wet) per frame

// (a) ground: worn wet asphalt + road markings
const road = new Mesh(new PlaneGeometry(200, 200), patina.surface('asphalt', { projection: 'top', wear: 0.7 }));
road.rotation.x = -Math.PI / 2;
for (let x = -90; x < 90; x += 6) patina.decals.add({ type: 'line', position: [x, 0, 0], size: [3, 0.15] });
patina.decals.add({ type: 'arrow', position: [-8, 0, 3.5], size: [1.4, 4], rotation: Math.PI / 2 });
patina.decals.add({ type: 'puddle', position: [2, 0, 4], size: [3, 2] });
patina.decals.add({ type: 'manhole', position: [-4, 0, 1], size: 0.9 });
patina.wetness = 0.6;                                 // or let Atmos publish rain / wetness via ctx.shared

// (b) wall: weathered brick
const wall = new Mesh(new BoxGeometry(14, 9, 1), patina.surface('brick', { wear: 0.6, color: '#8c4a3a' }));

// (c) car GLB: upgrade by material name (exact, then case-insensitive substring)
patina.upgrade(gltf.scene, {
  CarPaint: { kind: 'carPaint', color: '#8a1420', flakes: 0.7, orangePeel: 0.5 },
  CarGlass: 'glass', CarRubber: 'rubber', CarRim: 'brushed', CarChrome: 'chrome', CarTrim: 'trim',
});

// weathering that follows geometry (crevices, contact dirt, drip streaks, splash band, moss, dust)
await patina.bakeWeathering(staticRoot, { voxel: 0.15 });
```

## API

- **`new Patina({ resolution = 1024, cache = true, workers })`**: an `Effect`. It is prepare-only and adds no pass.
  Each frame it reads `rain` and `wetness` from `ctx.shared`. The values used are `max(shared, patina.rain / patina.wetness)`.
- **`patina.surface(kind, opts)`**: returns a new `MeshStandardMaterial & { patina: Surface }`.
- **`patina.apply(material, kind, opts)`**: patches an existing standard or physical material in place and returns the `Surface`.
- **Kinds**: `asphalt concrete kerb pavers brick plaster paintedMetal corrugated rust planks tiles gravel grass sand dirt rock snow mud`.
  - Outdoor kinds: `sand` (wind ripples, mineral specks, pebbles; variants `beach dune wet`), `dirt` (clods, stones, drying cracks, leaf litter; `path dry forest`), `rock` (bedded sandstone/limestone with joints and honeycomb pits, `hexu` tiling keeps beds continuous; `sandstone redSandstone limestone`), `snow` (drifts, sparkle facets, icy crust, grit revealed by wear; `fresh packed`), `mud` (prints, standing water in lows, drier crust on highs; `default dry`).
  - Live tints: `color` replaces the reference colour of the primary tint layer, `color2` the secondary one. The reference is the authored bake colour, or the measured layer mean when the recipe has none (gravel, grass, rust). Mixed texels blend colours rather than ratios, so chip edges and mips no longer turn pink. Layers: gravel = stones / soil, grass = vegetation / soil, mud = wet mud / crust, rock = rock / iron-rich beds.
- **`SurfaceOptions`**:
  - Appearance: `color`, `color2`, `wear` (0..1), `scale`, `rotation`, `macro`, `normalStrength`, `roughness`.
  - Mapping: `space: 'world' | 'object'`, `projection: 'triplanar' | 'top'`, `stochastic` (non-tiling on/off), `decals`, `offsetSeed`.
  - Weathering: `weather: { dirt, streaks, moss, dust }`, `edgeWear`, `groundY`.
  - Ground: `parallax` (parallax occlusion strength for ground kinds, 0 = off), `wet` (per-surface wetness; each kind has its own porosity and pooling, e.g. mud pools readily, sand drains, snow never pools).
  - Baking: `bake: { variant, seed, age, colorA, colorB, ...params }`.
- **`surface.set(opts)`**: live update. It only uploads uniforms, except for `space`, `projection`, `stochastic` and `decals`, which switch the shader variant.
  `surface.wear = x` and `patina.setWear(x)` set wear on one surface or on all of them.
- **`patina.bakeWeathering(root, { voxel, bounds, maxDim })`**: voxelises the static meshes in a worker.
  Set `userData.patinaIgnore = true` on objects to exclude them.
- **`patina.decals`** (`DecalSet`): `add(spec) → id`, `update(id, partial)`, `remove(id)`, `clear()`, and `enabled`.
  - Types: `line arrow arrowLeft giveWay crack crackLong oil stain tyre manhole drain puddle graffiti poster streak patch`.
  - Spec fields: `{ type, position, normal?, rotation?, size, depth?, color?, opacity?, wear?, roughness?, normalStrength? }`.
  - `position` and `normal` take `[x, y, z]` or `{x, y, z}`.
- **`patina.hero(material, kind, opts)`** and **`patina.upgrade(root, mapping)`**: hero kinds are `carPaint glass rubber chrome brushed trim neon`.
  These calls return or assign new `MeshPhysicalMaterial`s.
- **`patina.bakeCurvature(mesh)`**: per-vertex convexity and cavity, for smooth meshes where voxels are too coarse.

## How it works

### Bake (WASM)

Each recipe is a height-field-first generator. Each one returns albedo, height, roughness, metal, a per-texel **wear threshold**, and a feature mask:

| Material | Wear features |
|---|---|
| Asphalt | aggregate, binder, cracks, patches |
| Brick | bonds, chipped arrises, mortar recess, efflorescence |
| Concrete | pores, form marks, stains |
| Paint | chips that reveal primer and rust |
| Others | similar recipe-specific features |

Row bands are spread across the worker pool. One finish job then produces:
- normals (Sobel on height);
- cavity AO;
- Toksvig-adjusted roughness mips.

The output is three RGBA8 mip chains:
- A: sRGB albedo + height;
- B: normal xy + roughness + AO;
- C: wear threshold + feature + metal + tint mask.

These are stored in IndexedDB under a key versioned by `GENERATOR_VERSION`.

### Mapping

All mapping is in world space (or object space), with no UVs:
- Triplanar projection uses sharpened weights. Projections whose weight is about 0 are skipped dynamically, so flat walls and floors pay for one projection.
- `projection: 'top'` uses a single projection for ground.
- Normals are reconstructed from slopes in each projection's frame.

The non-tiling mode depends on the material:

| Mode | Used for | How it works |
|---|---|---|
| `hex` | isotropic materials | Hex-tiling stochastic sampling (Mikkelsen 2022), 3 taps, with random rotation. Blending is Burley-style and variance-preserving: `mean + Σw(x−mean)/√Σw²`, using means from the bake header. |
| `cells` | bricks, pavers, planks, tiles | Each destination cell reads a random source cell. 1 tap, and the structure stays intact. |
| `hexq` | corrugated sheet | Hex tiling with offsets quantised to the corrugation period. |

A low-frequency 3D noise (a 64³ volume, baked in WASM) adds macro variation in colour, roughness and wear.

### Wear and weathering

The `wear` slider (0..1) compares against the baked per-texel threshold, so features appear in a physically ordered way:
- small chips come before large ones;
- cracks widen;
- paint is lost at arrises first.

The optional weathering volume is a voxelisation of the scene, built as follows:
- conservative SAT voxelisation;
- a flood fill from the sky, which makes closed solids solid;
- blurred occupancy at two radii;
- a drip field and the height above ground.

The shader uses it for:
- crevice dirt and convex-edge lightening (near field);
- occlusion grime (far field);
- rain streaks below overhangs and ledges;
- the splash band and moss near the ground;
- dust on up-facing surfaces.

### Decals

Decals are oriented world-space boxes packed into float textures and binned in an XZ grid. Each fragment does:
- 1 grid fetch;
- for each overlapping decal, 6 `texelFetch` plus 2 atlas fetches.

The atlas has 16 procedural slots of 512², generated in WASM.

Decal kinds modify the surface before lighting, so the G-buffer and Atmos wetness see them:
- replace (paint, which has its own wear);
- multiply (stains, oil, tyre marks);
- puddle (a flat, wet, mirror-like override).

### Composition

Patches chain through any existing `onBeforeCompile` and `customProgramCacheKey`.
- The surface block is inserted *before* `#include <normal_fragment_maps>`. Atmos inserts its wetness code *after* that token, so wet darkening, puddles and ripples act on the Patina albedo, normal and roughness, whichever effect patches first.
- Final `diffuseColor`, `normal`, `roughnessFactor` and `metalnessFactor` are the values `NextGenPipeline` writes to its G-buffer.
- Hero normal code is inserted before `clearcoat_normal_fragment_begin`.

### Texture fetches per pixel (surface)

| Mode | Per projection | Typical (flat face / ground `top`) |
|---|---|---|
| `hex` / `hexq` | 3 taps × 3 textures = 9 | 9 |
| `cells` | 1 × 3 = 3 | 3 |
| plain (`stochastic:false`) | 1 × 3 = 3 | 3 |

On top of the table above:
- macro noise: +1;
- weathering volume: +2 if baked;
- decals: +1, plus 8 per overlapping decal.

Curved surfaces (spheres) blend up to 3 projections.

## Measured (RTX 4090, Chrome/ANGLE GL, `?bench=1`)

GPU timer queries (`EXT_disjoint_timer_query_webgl2`, EMA) time a full-screen 1920×1080 off-screen render of a ground plane. The plain run uses a plain `MeshStandardMaterial` with the same lights; the Patina runs include weathering and decals.

| Run | GPU ms | Patina cost |
|---|---|---|
| plain `MeshStandardMaterial` | 0.032 | baseline |
| asphalt (hex, top projection, grime + decals) | 0.154–0.156 | **+0.122 ms** |
| brick (cells, triplanar with 1 active projection, grime + decals) | 0.131–0.133 | **+0.100 ms** |

That is well under the 0.5 ms budget. The worst case, with 3 projections (curved geometry viewed from all angles), roughly triples the surface-sampling part.

Bake times:
- **Asphalt, single job:** about 0.32 s wall time at 1024² (Node, 8 workers' worth of bands).
- **In the browser, 9 materials baked at once on the worker pool** (from the demo HUD):

  | Bake | Time |
  |---|---|
  | One material, end to end | 1.7–3.9 s |
  | 64³ noise volume | 0.5–1.1 s |
  | Weathering volume for the street corner | 0.8–1.5 s |

- **Later loads:** baked materials come from IndexedDB.

WASM binary: about 260 KiB.

## Known limitations and artifacts

- Parallax occlusion mapping only on up-facing surfaces (Y projection) of ground kinds. It fades out below about 1 px of parallax, so it only costs near the camera. There is no self-shadowing and no silhouette displacement.
- The Lumina distance field is not used: weathering uses its own coarse voxel volume (≥ 0.15 m), so thin features under about 2 voxels get blurred dirt.
- Far from the origin (> ~10 km), fp32 world-space mapping loses precision. Use `space: 'object'` or re-centre the scene.
- Triplanar projection shows soft blend seams on 45° faces. Hex tiling slightly lowers contrast where 3 taps blend (variance-preserving blending limits this).
- `grass` and `gravel` now use parallax near the camera and statistical top-layer coverage at grazing distance. Blades are still flat: there is no sideways blade geometry.
- Glass uses alpha blending with a Fresnel term; there is no transmission or refraction.
- Car paint flakes are procedural 3D cells. At a distance they fade into a roughness increase rather than sparkling.
- Per-vertex curvature (`bakeCurvature`) only works on smooth, indexed meshes.
- The decal atlas is fixed at 16 procedural slots.
- The weathering volume is static: moving objects should be excluded with `patinaIgnore`.
