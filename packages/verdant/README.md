# @threejs-nextgen/verdant

Open-world terrain and vegetation for three.js r187 (WebGL2). It generates an eroded heightfield in a WASM worker
(Rust, no wasm-bindgen) and draws it with crack-free CDLOD. The terrain is splatted by slope, height and curvature.
On top of that it adds instanced grass with wind, and forests scattered by WASM with mesh LODs and runtime-baked
impostors. Sun shadows cover terrain, grass and trees. Every material is a patched built-in three material, so the
core G-buffer, Lumina, Atmos and Lens keep working.

Demo: `apps/demo/verdant.html` ("Highland"). Query parameters:

| Parameter | Values |
|---|---|
| `ui` | `0` hides the UI |
| `quality` | `potato`, `low`, `medium`, `high` |
| `cam` | `meadow`, `shore`, `lake`, `valley`, `peaks` |
| `pos`, `tgt` | `x,y,z` |
| `time` | e.g. `17.3` |
| `wind` | `0`–`1` |
| `seed` | integer |
| `tour` | `1` starts the fly-through |
| `lumina`, `atmos`, `clouds`, `lens`, `grass`, `trees`, `shadows` | `0` turns that feature off |

## Quick start

```ts
import { Verdant, ALPINE_SPECIES } from '@threejs-nextgen/verdant';

const verdant = await Verdant.create(pipeline, scene, {
  quality: 'medium',                 // potato | low | medium | high (fixed at create)
  seed: 7, size: 4096, water: 100,   // world size in metres, lake level or false
  terrain: { height: 1100, featureScale: 2400, valleys: [{ width: 1100, floor: 0.18, points: [[-1800, 1500, 190], [1700, -1800, 210]] }] },
  rules: { snowLine: 800, rockSlope: 0.3, treeLine: 520 },
  species: ALPINE_SPECIES,           // or your own SpeciesOptions[]
});
// each frame, before pipeline.render (optional: prepare() calls it if you forget)
verdant.update(camera, dt);

verdant.heightAt(x, z);              // bilinear, matches the rendered surface at LOD0
verdant.normalAt(x, z, out);
verdant.patchMaterial(myMaterial);   // your objects get the horizon + tree shadows and the shared wind uniforms
```

Without a pipeline: `Verdant.create(null, scene, { renderer, sun })` and call `update()` per frame. Sun shadows are
updated in the Effect's `prepare`, so standalone use has no terrain/tree shadows.

## API

- **`Verdant.create(pipeline | null, scene, VerdantOptions)`.** Options:
  - `quality`, `settings` (per-tier overrides), `seed`, `size`
  - `terrain`: height, featureScale, octaves, ridges, warp, erosion, erosionStrength, thermal, talus, edgeRise, edgeWidth, crags, detail, baseHeight, `valleys[]`, or a user heightmap via `heightmap: { data, scale }`
  - `rules`: snowLine, snowBlend, rockSlope, treeLine, alpineRange
  - `water`, `species`, `grass`, `budget: { triangles, instances }`, `sun`, `onProgress`
- **Runtime knobs:**
  - `enabled`, `wind { direction°, strength, gustiness }`, `rules` (live), `waterLevel`
  - `grass.settings`: enabled, density, radius, height, width, flowers, stiffness, translucency, color, dryColor
  - `forest`: enabled, impostors, distanceScale
  - `shadows`: horizonEnabled, vegetationEnabled, softness
- **`stats`:** generateMs, scatterMs, layersMs, impostorMs, terrainPatches, grassBlades, trees, impostors, triangles, updateMs.
- **`SpeciesOptions`:**
  - `kind`: conifer, shrub or rock
  - Shape and colours
  - Placement rules: `density` per hectare, `altitude`, `maxSlope`/`minSlope`, `ground` (grass-weight minimum), `rockAffinity`, `cluster { scale, coverage, sharpness }`, `spacing`, `waterMargin`, `snowMax`, `flowMax`, `sedimentMax`, `align`, `seed`
  - `impostor`, `cullDistance`

## How it works

### Heightfield (WASM worker)

- **Shape:** derivative-damped fBm (erosion-like, smoother valleys and sharper crests) blended with ridged multifractal, with domain warp.
- **Valleys:** optional polylines carve U-shaped valleys. Relief above a floor is scaled down, not clamped, so side valleys survive.
- **Crags:** extra noise on steep ground.
- **Erosion:** droplet hydraulic erosion (Lague-style, with erosion radius, inertia, deposit and evaporation) then thermal erosion, both on an erosion grid of 512–768². The result is upsampled to 1024–2048² with Catmull-Rom plus slope-aware detail noise. A user `heightmap` replaces the noise: it is resampled to the erosion grid and still eroded unless `erosion: 0`.
- **Derived maps (same pass):** normals (RGBA8); a control map holding water flow, sediment, macro concavity and cavity; an R32F mip atlas; per-leaf min/max for culling; and a periodic 256² rule-noise texture.
- **Material rules:** the rules (`rules.rs`) are mirrored exactly in GLSL (`vdRules`). Scatter and splatting see the same grass/dirt/rock/sand/snow weights.
- **Layer textures:** the 5 tileable layers (albedo + height, normal + roughness + AO) are generated in a second worker.

### Terrain rendering — CDLOD

- **Patches:** the quadtree is selected on the CPU. One instanced draw of an N×N patch carries `(x0, z0, size, level)` per instance.
- **Geomorphing:** vertices morph odd → even grid positions and blend the height of mip L → L+1 over the last 18% of each range. Neighbouring levels match exactly at the boundary, so there are no cracks and no skirts.
- **Height sampling:** heights are fetched with `texelFetch` and manual bilinear filtering from the mip atlas.
- **Endless horizon:** mirrored addressing outside the world draws a 3×3 far ring of coarse nodes, giving a mountain horizon that never ends.
- **Splat shader:**
  - Height-blended layers; triplanar rock on cliffs (medium/high).
  - Distance resampling: a second, larger and rotated scale is blended in with distance to hide tiling.
  - Macro colour variation, flow/sediment darkening, shoreline wetness and snow.

### Grass

- **Tiles:** 4 m tiles at 3 LOD densities, instanced. Blade positions follow the R2 low-discrepancy sequence, so each coarser tile is a prefix of the finer one. Per-blade rank thinning by distance is continuous, with width compensation, so there is no popping.
- **Blades:** bend under the shared wind field, widen when seen edge-on, mix with dry tips, and show back-lit translucency. Flowers come from the same instances.

### Forest

- **Scatter (WASM):** a jittered grid with density, slope, altitude, snow, flow, sediment, water margin and cluster-noise rules, plus a 1 m occupancy grid shared across species. It is deterministic per seed.
- **Trees:** conifers are V-folded branch cards with canvas-drawn needle textures. The LOD0/LOD1 meshes use alpha test and bent normals.
- **Impostors:** hemi-octahedral impostors (6×6–8×8 frames, albedo + object-space normal) are baked at load into texture arrays, and are relit and frame-blended in the shader.
- **Culling:** frustum + distance culling per 64 m cell. The instance buffer is rebuilt per frame on the CPU (≈0.1 ms).
- **Wind:** `vdWindAt` in `glsl.ts` drives grass, tree meshes and impostors, so gusts travel across all three together.

### Shadows

- **Horizon map:** for each terrain texel, the height at which the sun becomes visible plus the occluder distance, giving penumbrae that get wider with distance. It marches the height mips and is rebuilt in 4 strips when the sun moves. It shades terrain, grass, trees and patched user materials.
- **Vegetation shadow map:** one 2048² orthographic depth map around the camera, rendered in `prepare` from a separate caster set (LOD1 meshes near, impostors far). Trees behind the camera still cast shadows.
- **Integration:** both are applied by wrapping three's `RE_Direct` for the directional light that matches `ctx.shared.sunDirection` (from Atmos).

### Integration

- **Core:** materials are `MeshStandardMaterial` patched via `onBeforeCompile`, chained with the existing hooks, so core writes the G-buffer.
- **Lumina and Atmos:** Lumina's GI/reflections and Atmos's wetness and fog apply normally.
- **Lens:** depth-prepass materials are provided, so Lens TAA gets correct depth.
- **Lumina's voxel scene:** the terrain and vegetation are flagged `luminaIgnore`. A 4 km terrain does not fit in its volume.
- **Budget:** a soft controller shrinks forest distance (over the instance cap), and grass radius and terrain LOD range (over the triangle cap).

## Measured (RTX 4090, Chrome/ANGLE GL headless, uncapped fps, 1920×1080)

These are full Highland frames with Lumina, Atmos and Lens. Lens `quality` renders internally at 67%.

| Scene / tier | fps | Frame ms | Notes |
|---|---|---|---|
| Meadow, high | 425 | 2.35 | 36 k blades, 34 k impostors, 1.05 M triangles total |
| Meadow, high, Verdant off | 741 | 1.35 | so Verdant ≈ **1.0 ms** |
| Meadow, high, forest off | 555 | 1.80 | |
| Meadow, high, grass off | 435 | 2.30 | |
| Valley overview, high | 355 | 2.8 | 42 k impostors |
| Meadow, potato | 831 | 1.2 | 9 k blades, 3 k impostors, 149 k triangles |

Load (high, in the browser):
- Heightfield 2048² with 768² erosion: **3.6 s** in the worker. Native release takes 1.6 s, so wasm32 without explicit SIMD is ≈2.2× slower.
- Scatter: 0.24 s. Layers: 0.55 s (parallel). Impostor bake: 0.36 s (main thread).

Potato: 1.0 s generation, 1.7 s total build.

CPU per frame (`updateMs`): about 0.1 ms. This rises to about 2 ms on frames where many forest cells enter at once.

The WASM binary is about 100 KiB.

The 120 fps (high) target is met by a wide margin on this GPU. The potato tier (about 150 k triangles, no shadow map, 512² horizon) has not been measured on integrated graphics.

## Known limitations

- **SIMD and threads:** no explicit `simd128` paths; the hot loops (droplets) are scalar and sequential. Generation runs on one worker, so the main thread stays responsive, but load takes seconds on high.
- **Impostor baking:** runs on the main thread (≈0.3 s hitch at load).
- **Quality:** the tier, height resolution and species are fixed at `create`. Rules, wind, water level, grass and forest switches, and budgets are live.
- **Far ring:** the far horizon ring is a mirror of the world, so repeats are visible from high altitude.
- **Lumina:** terrain and vegetation are not in Lumina's voxel volume (`luminaIgnore`). They receive Lumina screen-space GI/AO but do not bounce light into its probes.
- **Tree shapes:** trees are card-based conifers; broadleaf trees are not implemented. Close up, cards read as stylised layers. Shrubs and rocks are simple.
- **Shadow coverage:**
  - The vegetation shadow covers a radius of 90–180 m. Beyond that, trees self-shade only through the terrain horizon map.
  - User objects do not cast onto terrain unless they use three's own shadow maps, which Lumina disables for its sun.
- **Water:** an opaque shaded plane with screen-space reflections from Lumina. There is no refraction or shoreline foam.
- **Atmos fog:** a large fog `falloff` can produce NaN/black frames when high above the valley. This is an Atmos `fogOD` overflow, and the demo uses `falloff = 0.0035`.
