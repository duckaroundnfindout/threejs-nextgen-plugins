# @threejs-nextgen/lumina

Real-time global illumination for three.js `WebGLRenderer` (WebGL2, r187) on top of
`@threejs-nextgen/core`'s `NextGenPipeline`: one-bounce-plus GI, AO, soft sun shadows,
contact shadows and glossy reflections. It needs no compute shaders and no baking.

Lumina is a **hybrid** of two representations:

- **Screen space.** Visibility-bitmask horizon GI/AO, screen-space reflections and contact shadows.
  These give sharp, accurate detail for anything that is on screen.
- **World space.** A camera-centred clipmap of **distance-field + surface-material cascades**,
  voxelised in a Web Worker by a small Rust/WASM module (the "compute" stage). A **radiance
  volume** is lit incrementally on the GPU. It answers the rays that screen space cannot:
  off-screen and occluded geometry, sun visibility (soft DF shadows) and multi-bounce light.

The overall shape (screen traces first, then distance-field traces into a radiance cache,
then sky) was inspired by Unreal Engine 5's Lumen. The implementation is an original,
much smaller design that fits within the limits of WebGL2. See "Prior art" below.

```
 ┌──────────── worker (WASM) ────────────┐        ┌──────────────── GPU, per frame ───────────────────┐
 │ static triangles → uniform grid        │ slabs  │ prepare():                                         │
 │ build_region(): exact truncated UDF,   │──────► │   radiance volume update (N/interval Z-layers)     │
 │ albedo/emissive code, emissive group   │        │   sun shadow mask (DF soft + contact)  ──► materials│
 └────────────────────────────────────────┘        │ render():                                          │
                                                   │   half-res G-buffer → SSILVB GI/AO (+world rays)   │
                                                   │   temporal + 2× à-trous → upsample → diffuse comp. │
                                                   │   SSR + DF cone fallback → temporal → final comp.  │
                                                   └────────────────────────────────────────────────────┘
```

## Quick start

```ts
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';

const pipeline = new NextGenPipeline(renderer, scene, camera);
const lumina = await Lumina.create(pipeline, { quality: 'high' }); // adds itself as an Effect
lumina.sun = sunLight;                     // DirectionalLight (or three's SunLight)
lumina.setScene(scene);                    // optional: defaults to the first scene rendered

lumina.gi.intensity = 1.2;
lumina.reflections.enabled = true;
lumina.debugView = 'gi';                   // 'none' | 'ao' | 'gi' | 'reflections' | 'shadows' | 'df' | 'radiance' | 'reflectionRaw'

// static geometry changed (moved a wall, added a prop):
lumina.invalidate(wallMesh);               // re-voxelises only the union of old/new bounds
lumina.invalidate();                       // everything (in place: cascades stay valid while rebuilding)

// moving objects: mark them before setScene/invalidate (or call setDynamic)
orb.userData.luminaDynamic = true;         // becomes an analytic sphere/box proxy (max 16)

// characters / crowds / cars: analytic occluders, re-submitted every frame (up to 512 drawn)
walkers.userData.luminaOccluder = { type: 'capsule', radius: 0.22, height: 1.7 }; // per instance
lumina.occluders.capsule(ax, ay, az, bx, by, bz, 0.3);  // or immediate mode, this frame only
```

`Lumina.create` waits for the worker and WASM module to load. If either fails (CSP, no
workers), Lumina logs a warning and runs **screen-space only**: GI misses fall back to ambient
light, reflection misses fall back to the sky, and DF shadows are disabled, so the sun's
shadow map is used.

Run the demo with `pnpm dev`, then open `/lumina.html` (night street with ~130 local lights;
URL params `lights=0 lshadows=0 bounce=0 emissive=0 adopt=none refl=0 gi=0 quality=… view=lights|lightShadows|reflectionRaw cam=street|curb|high|puddle|car`).
`/lumina.html?scene=atrium` is the original atrium scene.

## Scene setup

Lumina reads the scene as you would normally author it for three.js. It adds a few
`userData` flags.

| What | How |
| --- | --- |
| **Sun** | `lumina.sun = directionalLight` (also accepts `SunLight`). If `sun` is null, Lumina uses `ctx.shared` `sunDirection`/`sunColor` (from Atmos, for example). There is no automatic search of the scene for a sun. While soft shadows are on, Lumina sets `sun.castShadow = false` and darkens the sun's direct term with its own shadow mask. Disabling Lumina or `softShadows` restores the shadow map. |
| **Other lights** | Point, spot and area lights are shaded by three as usual, with three's own shadows. They are *not* injected into the radiance volume, so they do not bounce. Make them emissive meshes if they need to bounce (see the next row). |
| **Emissive surfaces** | Any `emissive × emissiveIntensity` (with `emissiveMap` averaged) is a free area light in the volume and in screen-space GI. Thin emitters (neon tubes, LED strips) are thickness-compensated in the voxeliser so they do not glow as fat blobs. Override with `userData.luminaEmissive` (Color) or `userData.luminaThickness` (m). |
| **Animated emission** | Put emitters in a group with `userData.luminaEmissiveGroup = 1..15`, then drive `lumina.emissiveGroups[g]` (a multiplier) in sync with your material's `emissiveIntensity`. Nothing is re-voxelised. |
| **Ambient / Hemisphere lights** | Keep them. While GI or AO is enabled, Lumina suppresses three's ambient, hemisphere, light-probe and `envMap` *diffuse* irradiance on opaque lit materials and replaces it with GI. Their summed colour (÷π) becomes the fallback radiance for rays that miss when there is no sky or volume. With Lumina off, they look exactly as before, which makes them a fair A/B baseline. |
| **Environment maps** | While reflections are on, opaque materials' `envMap` *specular* is replaced by Lumina's traced reflections, with GGX pre-integration done in the composite. Transparent materials keep their env map. |
| **Sky** | `lumina.sky.auto = true` follows `ctx.shared` `skyColor` (Atmos sets it). Otherwise set `sky.zenith/horizon/ground` as **mean radiance**, the same units as a `MeshBasicMaterial` colour. Rays that leave the volume see the sky. |
| **Exclusions** | `userData.luminaIgnore = true` (also inherited by children) removes an object from the voxeliser, for example glass, foliage cards and helpers. `MeshBasicMaterial`, `ShaderMaterial` and `RawShaderMaterial` are never patched. |
| **Proxies** | `userData.luminaProxyGeometry = someLowPolyGeometry` voxelises that geometry in place of the render mesh. Use it for virtualised geometry (Strata) or heavy CAD. `SkinnedMesh` is always skipped. To make a character occlude, parent a simple box/sphere `Mesh` to it with `colorWrite = false, depthWrite = false` and `userData.luminaDynamic = true`. `InstancedMesh` is voxelised per instance with its instance matrices. For huge crowds (Horde), use one proxy or `luminaIgnore`. |
| **Dynamic objects** | `userData.luminaDynamic = true` turns the object into an analytic proxy: a sphere for `SphereGeometry`/`IcosahedronGeometry`, otherwise a rounded "core" of its oriented bounding box, lifted off the bottom by an estimated ground clearance (40th percentile of the per-column lowest vertex; override with `userData.luminaProxyLift`, local units, `0` for crates that sit flat). The ground under a car therefore lies outside the proxy and gets soft contact AO and shadow, not a hard-edged footprint. A ray that starts on or inside a proxy ignores that proxy, so the proxied object is not black from self-shadowing, and proxy shadows get a minimum penumbra (`LUMINA_PROXY_TAN` = 0.08). Proxies cast soft shadows and occlude GI rays, but they are not re-voxelised and do not emit into the volume. At most 16 proxies are used, nearest first. They also get analytic contact AO (`lumina.proxyAO`). |
| **Characters, crowds, cars** | `lumina.occluders` (see "Dynamic occluders"): hundreds of capsules / spheres / boxes per frame for contact AO and soft sun + local-light shadows. Not in the volume. `InstancedMesh` / instanced geometry: `userData.luminaOccluder = { type, radius, height, attribute }`. |
| **Albedo override** | `userData.luminaAlbedo = Color` sets the albedo used in the volume. By default it is `color × average(map)`, computed once on an 8×8 canvas. |

**Unit convention:** Lumina works in mean radiance L̄ = E/π. three's `AmbientLight` colour is
an irradiance, so Lumina divides it by π internally. Emissive values are used as-is.

**Walls must be thicker than about one finest-cascade voxel** (0.15 m on high/ultra and 0.3 m
on low/medium by default). Thinner walls leak light through them in the volume. Screen-space
GI still handles visible contact. Single-sided planes are treated as solid behind their
front face, unless `material.side === DoubleSide`.

## Quality tiers

| tier | cascades × res | finest voxel | volume rays / update | GI slices × steps | DF shadow steps | contact | hi-Z SSR steps | SSR res | local-light DF steps | local-light samples / px | local-light screen-space steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `potato` | 2 × 64³ | 0.30 m | 1 / every 32 frames | 1 × 4, 1 à-trous pass | 16 (half-res mask) | 4 | none: env probe only | — | none (occluder shadows only) | — | — |
| `low` | 2 × 64³ | 0.30 m | 2 / every 16 frames | 1 × 6 | 24 | 8 | 32 | half | 16 | 1 (reservoir) | 6 |
| `medium` | 3 × 64³ | 0.30 m | 3 / 8 | 2 × 8 | 32 | 12 | 40 | half | 20 | 2 (strongest + reservoir) | 8 |
| `high` | 3 × 128³ | 0.15 m | 6 / 8 | 2 × 10 | 48 | 16 | 56 | full | 28 | 2 | 12 |
| `ultra` | 4 × 128³ | 0.15 m | 8 / 8 | 3 × 14 | 64 | 24 | 80 | full | 40 | 2 | 16 |

`potato` keeps the signature look for weak GPUs: SSILVB AO + one-bounce GI with one world ray per
pixel into the radiance volume, a soft DF sun shadow (half-res mask), local lights without DF
shadows, and reflections from the environment probe (`scene.environment`, roughness-mipped,
blended towards the GI where AO says the probe cannot see) instead of hi-Z + DF tracing. It skips
the hi-Z build, the reflection and reflection-temporal passes and the local-light shadow passes.

Each cascade doubles the voxel size. The ranges are about 19 m / 38 m / 77 m (/ 154 m) on
high/ultra. `lumina.quality = 'medium'` switches tiers at runtime and rebuilds the volume.
`voxelSize` can be passed to `create()`.

## Knobs

```ts
lumina.enabled                         // master switch; restores materials and the sun shadow map
lumina.quality                         // 'potato' | 'low' | 'medium' | 'high' | 'ultra'
lumina.gi             = { enabled, intensity = 1, radius = 2.5 /*m, screen-space search*/, thickness = 0.6 /*m, bitmask slab*/, aoOnGI = 0 }
lumina.ao             = { enabled, intensity = 1 }
lumina.reflections    = { enabled, intensity = 1, maxRoughness = 1, maxDistance = 40,
                          environment = null /*CubeTexture; null = scene.environment*/, envIntensity = 1,
                          screenHits = true /*look DF hits up on screen*/, probePosition = null /*Vector3*/ }
lumina.lights         // local lights, see "Local lights" below
lumina.occluders      // dynamic analytic occluders, see "Dynamic occluders" below
lumina.proxyAO        = true   // luminaDynamic proxies also get analytic contact AO
lumina.temporal       = { useVelocity = true /*ctx.velocityTexture when present*/, requestVelocity = false, rejection = true }
lumina.softShadows    = { enabled, softness = 1.2 /*deg, sun angular radius*/, normalBias = 1, startBias = 1.5 /*voxels*/ }
lumina.contactShadows = { enabled, length = 0.35 /*m*/ }
lumina.radianceVolume = { enabled, bounce = 1 /*0 = single bounce*/, emissive = 1 }
lumina.sky            = { auto, zenith, horizon, ground, intensity }
lumina.emissiveGroups // Float32Array(16)
lumina.debugView      // see Quick start
lumina.stats          // { gpu: {volume, occluders, shadows, gbuffer, lights, ssgi, gi-temporal, composite, reflections, final} ms, lights, volumeReady, cascadesValid, workerMs, uploadMs, queuedJobs, triangles, proxies, occluders }
```

`stats.gpu` is filled when `EXT_disjoint_timer_query_webgl2` is available. Values are smoothed
and arrive a few frames late.

## Local lights

Hundreds of point / spot / sphere / tube / rect lights, evaluated deferred from the G-buffer
with physical size (shaped speculars), soft shadows traced through Lumina's distance field and
bounced through the radiance volume. Up to 256 lights are packed per frame (by importance
if there are more). They do **not** go through three's forward light loop, so the number of
lights does not change shader variants or main-pass cost.

```ts
// 1. three lights in the scene are adopted automatically (default adopt = 'all'):
//    Point → sphere (or tube with userData.luminaLength), Spot → spot, RectArea → rect.
//    Adopted lights get layers.mask = 0: out of three's forward pass and shadow maps,
//    so nothing is lit twice. Restored on lumina.enabled = false / lights.enabled = false /
//    lights.release(light) / when the light leaves the scene.
lamp.userData.luminaRadius = 0.15;     // physical radius (m), default lights.defaultRadius = 0.06
lamp.userData.luminaShadow = false;    // no DF shadow for this light
lamp.userData.luminaRange  = 20;       // rect lights: falloff window
lamp.userData.luminaLight  = false;    // keep this light in three's forward pass instead
lumina.lights.adopt = 'flagged';       // only lights with userData.luminaLight = true ('none' = off)

// 2. or declare lights directly (no three object needed); handles are mutable at any time
const head = lumina.lights.add({
  type: 'spot', parent: car, position: [0.7, 0.7, 2.1], direction: [0, -0.1, 1],
  angle: 0.45, penumbra: 0.4, intensity: 2500 /*cd*/, radius: 0.07, range: 40, color: 0xfff1e0,
});
lumina.lights.add({ type: 'tube', position: [0, 3, 0], direction: [1, 0, 0], length: 2, radius: 0.03, intensity: 300 });
lumina.lights.add({ type: 'rect', position: [0, 2, -5], direction: [0, 0, 1], up: [0, 1, 0],
                    width: 4, height: 2, intensity: 1.5 /*nits*/, twoSided: false, range: 16 });
head.visible = false; lumina.lights.remove(head);

lumina.lights.enabled / intensity / bounce
lumina.lights.shadows  = { enabled, softness = 1, contact = true /*screen-space ray*/, contactLength = 0.25, screenLength = 1.5 }
lumina.lights.emissive = { enabled, specular = 1, minRadiance = 0.4, shadows = false, screenShadows = true }
lumina.lights.forward  = true   // forward Lumina lights on transparent materials + env probe captures
lumina.lights.stats    // { total, packed, adopted, emitters }
```

Units match three's physically-correct lights: candela for point/spot/sphere/tube (same
attenuation window and decay as three, `distance = 0` gets an automatic range where the
illuminance drops below `lights.cutoff`), nits for rect lights.

**Emissive surfaces as lights.** On `setScene`/`invalidate()`, emissive meshes are fitted with
analytic lights: `TubeGeometry` (neon) becomes up to 8 tube segments along its path, other
meshes become a tube, rect or sphere from their bounding box (spheres larger than 1.5 m are
skipped). Their radiance is `emissive × emissiveIntensity × emissiveMap average`. These lights
are **specular only** (their diffuse already comes from the radiance volume) and fade in above
roughness 0.12, so mirror-like surfaces keep the sharp screen/volume reflection of the real
shape instead of a doubled highlight. Opt out per mesh with `userData.luminaLight = false`,
force a shape with `userData.luminaLightShape = 'tube' | 'rect' | 'sphere' | 'none'`.

**Transparent / forward-only surfaces (glass).** They are not in the G-buffer. When
`lights.forward` is on, Lumina's packed lights are evaluated in the forward shader of
transparent `MeshStandardMaterial`/`MeshPhysicalMaterial` (same BRDF, all lights in the table,
no tiles), **without shadows**. The same forward path lights opaque surfaces in non-main
renders (CubeCamera env probes), so probes see lamp-lit streets.

## Dynamic occluders

Characters, crowds and cars move every frame, so they are not voxelised. `lumina.occluders` takes
analytic shapes instead (capsules, spheres, oriented boxes), re-submitted every frame, and gives
them **contact AO, soft sun shadows and soft local-light shadows**, per pixel, deterministic (no
noise, no history, so nothing ghosts when they move). They do not bounce, emit, or occlude GI /
reflection rays (the 16 `luminaDynamic` proxies still do that).

```ts
import { OCCLUDE_AO, OCCLUDE_SUN, OCCLUDE_LIGHTS, OCCLUDE_ALL } from '@threejs-nextgen/lumina';
const O = lumina.occluders;

// 1. immediate mode: world space, valid for the next pipeline.render() only
O.capsule(ax, ay, az, bx, by, bz, radius, flags = OCCLUDE_ALL);
O.sphere(x, y, z, radius, flags);
O.box(cx, cy, cz, hx, hy, hz, qx = 0, qy = 0, qz = 0, qw = 1, flags);   // half extents + quaternion

// 2. per-frame callback (called inside pipeline.render, before culling)
const off = O.addSource((occ) => { for (const a of agents) occ.capsule(a.x, a.y + 0.3, a.z, a.x, a.y + 1.4, a.z, 0.3); });

// 3. retained handles, optionally parented (local coordinates)
const h = O.add({ type: 'box', parent: car, position: [0, 0.6, 0], halfSize: [0.9, 0.45, 2.1] });
h.visible = false; O.remove(h);

// 4. userData hooks, picked up during Lumina's scene traversal (visible objects only)
instancedMesh.userData.luminaOccluder = { type: 'capsule', radius: 0.22, height: 1.7 };   // one per instance
crowdPartMesh.userData.luminaOccluder = { type: 'capsule', radius: 0.3, height: 1.2, attribute: 'hordeI0' };
//   ^ InstancedBufferGeometry: xyz of the named instanced attribute is the instance origin
//     (deduplicated per buffer, so parts sharing one instance buffer are counted once)
obj.userData.luminaOccluders = (occ, obj) => { /* submit anything */ };

O.enabled; O.ao = { enabled, intensity = 1, distance = 1 /*m beyond the surface*/ };
O.shadows = { sun: true, lights: true, sunLength = 6 /*m*/, lightLength = 3 /*m*/, softness = 1 };
O.stats   // { submitted, packed }
```

Horde crowds: GPU-skinned crowds stay `luminaIgnore`; give one part mesh per (archetype, LOD)
`userData.luminaOccluder = { type: 'capsule', radius, height, attribute: 'hordeI0' }` (the
crowd's instance buffers hold only the agents visible this frame, so agents behind the camera
cast no shadow into view).

**How.** Every frame the submissions are frustum-culled on the CPU (sphere grown by the AO /
light reach and swept along the sun shadow), and if there are more than 512 the most important
(`radius / distance`) are kept; they go into a 4 × 512 RGBA32F table. A tile pass (16 × 16 px,
depth range from the prepass) tests each occluder's AO, light and sun-shadow bounding spheres and
writes a 512-bit mask per tile. Then:

- **Sun**: the shadow mask pass multiplies the visibility of every tile occluder. Capsules use the
  closest point between the shadow ray and the segment, treated as a sphere: the overlap of the
  sun disc (angular radius `softShadows.softness × occluders.shadows.softness`) and the occluder
  disc gives the penumbra, so it hardens at contact. Boxes sphere-trace their SDF along the ray
  with the min(d / t·tanθ) estimator. Shadows fade over the last 30 % of `sunLength`.
- **AO and local lights** (one half-res pass, upsampled depth/normal-aware): cosine-weighted
  sphere occlusion (exact above the horizon, C1 blend across it) for capsules, and the exact
  polygon form factor of the front faces for boxes, multiplied over occluders and applied to the
  indirect diffuse and specular occlusion. For lights, the two lights with the largest diffuse
  irradiance at the pixel get the same cone-vs-occluder visibility (cone angle = light size /
  distance); the lost fraction of the summed tile irradiance becomes a visibility ratio that
  multiplies the composite's exact light sum.
- Receivers inside an occluder (a character's own pixels inside its capsule) are skipped, with a
  fade from 0.6 × to 1 × the radius.

Measured on the street demo (60 walkers + 2 car proxies, about 40–60 occluders in view, 1080p):
tile cull + occluder pass ≈ 0.03–0.04 ms; the shadow-mask and composite passes are not measurably
slower (within the run-to-run noise on this shared GPU).

## How it works

### 1. Voxeliser (Rust → WASM, in a worker): `crate/src/lib.rs`, `voxelizer.worker.ts`

- On `setScene`, `scene-extract.ts` flattens static meshes to world-space triangles plus an
  8-float material record per triangle: albedo, emissive, a flags word (double-sided,
  emissive group) and emitter thickness. It honours instancing, geometry groups/multi-material,
  mirrored transforms and the `userData` flags above.
- The worker bins triangles into a uniform grid. `build_region(voxel, origin, size)` then
  produces an **exact unsigned distance truncated at 4 voxels** (R8) for each voxel in the box.
  For each candidate triangle it uses a plane-slab inner loop along the triangle's dominant
  axis and an exact closest-point test (Ericson). The same pass writes a surface **code byte**:
  0 = empty/inside, 1 = albedo-only, 2–255 = log₂-encoded emissive scale over [2⁻⁶, 2⁸].
  It also writes RGB albedo or emissive, and the emissive group. A voxel counts as "inside"
  when the nearest triangle's normal faces away from it (unless the triangle is double-sided).
  Inside voxels are given no surface, which keeps light from leaking out of solid walls.
- Cost on this machine: about 5–8 ms of worker time per 8-voxel slab job and about 200 ms
  for a full 128³ cascade (41 k triangles). The main thread only copies the result into
  textures (`texSubImage3D`), with a 400 k-voxel upload budget per frame.

### 2. Clipmap cascades: `volume.ts`

- 2–4 nested cascades of N³ voxels, each a 3D texture with `REPEAT` wrapping. Wrapping gives
  **toroidal addressing**: when the camera moves, the clipmap origin snaps to 8-voxel bricks,
  and only the newly exposed slabs are voxelised and uploaded. Nothing is shifted on the GPU.
- Per cascade: DF (R8, linear), surface (RGBA8, nearest), emissive group (R8), radiance
  (RGBA16F, linear, premultiplied weight) and indirect (RGBA16F, the filtered bounce term).
- Lookups pick the finest cascade that contains the point, with a 2-voxel margin. The DF
  sampler is a **hierarchical sphere tracer** (`lStepDist`): when the fine DF is saturated at
  its truncation distance, the step comes from a coarser cascade. Long empty rays therefore
  take few steps instead of crawling at 4 voxels per step.

### 3. Radiance volume: `radianceUpdateFrag`

Each frame, `N / interval` Z-layers of each cascade are relit, coarse to fine. The results
are written into a 2D MRT atlas and copied into the 3D textures with `copyTexSubImage3D`.
For each voxel near a surface:

- **direct**: emissive (scaled by `emissiveGroups`), plus `albedo × sun × DF soft shadow`
- **indirect**: *k* stratified cosine-weighted cone rays (tan 0.15) traced through the DF.
  Each ray samples the radiance volume at its hit point; misses see the sky. Because the
  volume samples itself, the **bounce is infinite** over time. A soft firefly clamp stops rare
  hits on tiny bright emitters from speckling the volume.
- **denoise**: a tangent-plane spatial filter (2 rings, rejected across the surface) feeds a
  temporal blend (α = 0.2 once converged, 1.0 for the first sweeps of a new region). Voxels
  farther from the surface get lower weight, so trilinear lookups stay unbiased near walls.

A cascade is reported valid only after a full sweep. Until then, its traces fall through to
the next cascade or the sky, so newly loaded regions fade in without black flashes.

### 4. Sun shadows: `shadowMaskFrag`, `material-patch.ts`

A full-res R8 **screen-space shadow mask** is built in `prepare()`:

- **DF soft shadow**: a sphere trace toward the sun that tracks the minimum
  `h / (t·tanθ)` ratio (penumbra estimate after Quílez / Aaltonen), using the hierarchical
  step and dynamic proxies. A grazing-angle fade removes voxel stair-steps at terminators.
- **Contact shadows**: a short screen-space depth march (`contactShadows.length`) for detail
  finer than a voxel.

`patchMaterialForLumina` chains `onBeforeCompile` and extends `customProgramCacheKey`. It does
not clobber either. It multiplies the sun's direct irradiance by the mask: it finds the sun
among directional *and* `SunLight` lights by direction and applies the mask only to that one.
On opaque materials it also scales indirect diffuse and specular by `luminaAmbient` and
`luminaSpec`, so Lumina's terms replace three's instead of adding to them. When soft shadows
are off (or Lumina is disabled), the uniforms make the patch an identity and three's shadow
map comes back.

### 5. GI + AO: `ssgiFrag` (SSILVB-style)

This runs at half resolution on a packed linear-depth + view-normal buffer.

- For each pixel, `slices` directions are marched over `steps` taps. Each tap's front/back
  horizon interval (the thickness is `gi.thickness`) sets bits in a **32-sector visibility
  bitmask** (Therrien et al.). Sectors are distributed by a sin-CDF mapping, so each bit is an
  equal-*cosine-weight* sector. Newly lit bits gather the previous frame's lit colour
  (reprojected, mip-filtered), weighted by the sender's normal.
- **Misses**: for each slice, one stochastic world-space ray goes into a random *free* sector
  and is traced through the DF into the radiance volume (cone tan 0.1, which switches to a
  coarser cascade when the cone footprint exceeds 2 voxels), or the sky when it leaves the
  volume. Disocclusions and off-screen bounce lighting come from this ray.
- **Denoise**: temporal accumulation with 4-tap depth/normal-validated history,
  mean ± 2.5σ neighbourhood clamp and per-pixel age (up to 24). **Variance-guided restart**: when
  the clamp has to move the history by more than ~0.5–2σ, the history is stale (a shadow or light
  moved, a disocclusion the depth test missed), so its age drops towards 3 and the new frame takes
  over within a few frames instead of fading out over 24. Pixels that `ctx.velocityTexture` marks
  as object motion are reprojected with their own motion vector and capped at age 6. Without a
  velocity buffer only camera reprojection + the rejection are used. Then two à-trous 5×5 passes
  (the step doubles for young pixels), and a depth/normal-aware upsample to full resolution.
- AO is the unoccluded-sector fraction and multiplies GI. It does not darken direct light.

### 6. Reflections: `reflectionFrag`, `REFL_TEMPORAL_FRAG`

- A deterministic mirror ray per pixel. The screen-space march is clipped to the viewport and
  uses a nonlinear step distribution, an adaptive thickness, 6 binary refinement steps and a
  **strict re-test**. Rays that pass *behind* objects keep marching instead of smearing.
  Back-facing hits are rejected and hits fade at the screen edges.
- Hits sample the previous lit frame at a mip chosen by the GGX cone footprint.
- Misses trace a cone through the DF/radiance volume, then fall back to the sky.
- Above roughness ≈ 0.35, the result is blended toward the denoised diffuse GI, which is a
  stable stand-in for the prefiltered rough lobe. Above `min(maxRoughness, 0.7)`, no rays are
  traced.
- The temporal resolve reprojects the *virtual* reflected point (the hit distance is stored in
  alpha). It blends toward surface reprojection as roughness rises, uses a 3×3 clamp and
  α = 0.25. It trusts the new frame more when the stored hit distance changed (something moved
  through the reflection) or when the history lies far outside the clamp box, and on moving
  reflectors (object motion in `ctx.velocityTexture`) it reprojects with the surface motion at
  α ≥ 0.5.
- Wet surfaces need no special casing. Lower roughness (for example via `roughnessMap`, or
  Atmos' wetness) makes them reflect more.

### 6b. Hi-Z reflections and the off-screen path (current)

The linear march above has been replaced:

- A **hi-Z pyramid** of `q = 1/linearDepth` (max reduction, 9 levels, two atlases so a level is
  always read from the other target) is built each frame. `q` is linear in screen space, so the
  reflected ray is a straight line in (pixel, q) and is traced hierarchically: exact crossing per
  pixel instead of fixed steps, which removes the step banding / sawtooth on curved car paint.
  A thickness test (0.08 m + 2 % of depth) lets rays pass behind objects.
- **Misses** trace a cone through the DF. At the DF hit `H`: (1) if `H` projects on screen and
  the depth matches, the lit buffer is sampled there (`reflections.screenHits`); (2) else the
  **environment probe** (`reflections.environment` or `scene.environment`, a CubeTexture, e.g.
  an Atmos/CubeCamera capture) is sampled in the direction *probe centre → H* (parallax
  correction through the DF hit distance), but only if a DF trace from the probe centre reaches
  `H` (otherwise the probe saw something else); (3) else the radiance volume. Rays leaving the
  volume sample the probe in the reflected direction, or the analytic sky. Probe mip =
  `maxLod·(1−(1−r)²)`. The probe centre is `reflections.probePosition`, else
  `ctx.shared 'envProbePosition'`, else the camera position (raised to y ≥ 1.2).

### 7. Composite: `DIFFUSE_COMPOSITE_FRAG`, `FINAL_COMPOSITE_FRAG`

`out = lit + albedo·(1−metal)·GI·π·gi.intensity` (the GI term is AO'd; occluder AO goes through
Jimenez' multi-bounce fit, so bright materials keep more light in creases and it is tinted), then
`+ (F0·A + B)·specOcc·reflection·reflections.intensity`. Here A and B come from Karis'
analytic environment-BRDF fit and `specOcc` is derived from AO. Metals get no diffuse GI.

### 8. Local lights: `lights.ts`, `lights-glsl.ts`, `lightSampleFrag`

1. **Table** (CPU, per frame, no allocation): lights resolve their world transform, the top
   256 by `intensity / distance²` are written into an RGBA32F texture (6 texels each: data +
   bounding sphere; spot cones get a tight sphere). Diffuse-capable lights come first.
2. **Tile culling** (GPU, 16×16 px tiles): each tile's depth range from the half-res depth and
   its four side planes are tested against the bounding spheres; result is a 256-bit mask in
   two RGBA32UI targets.
3. **Shading** in the diffuse composite: for each bit in the tile mask, the exact unshadowed
   BRDF: GGX with Karis' representative point and energy normalisation for spheres/tubes,
   horizon-clipped sphere irradiance, Karis line-light diffuse for tubes, LTC (three's
   tables) for rects.
4. **Shadows** use the ratio estimator (Heitz et al. 2018): at half res, the strongest light in
   the tile mask (medium+) plus one light picked by weighted reservoir sampling are traced
   through the DF (cone-like soft shadow, aperture = light size / distance, stops 1.5 voxels
   short of the light) plus a **screen-space shadow ray** towards the light (all tiers from low;
   up to `max(contactLength, screenLength)`, denser near the receiver, stopping 1.5 light radii
   short of the light). The screen-space ray catches visible geometry thinner than a voxel and
   shells between a receiver and a light that sits inside them (car bodywork around a lamp),
   which the DF trace skips because it stops short of the light. Emitter-fitted lights, which have
   no DF shadow, get the screen-space ray only (`lights.emissive.screenShadows`).
   `Σ shadowed / Σ unshadowed` per channel is stored, denoised by the GI temporal (age 16)
   and spatial filters, upsampled depth/normal-aware and multiplied onto the exact full-res
   sum. Noise lives only in a smooth ratio, so still frames converge and do not boil.
5. **Bounce**: when the radiance volume relights a voxel it adds the exact unshadowed sum of
   the diffuse lights whose sphere covers it, with one reservoir-picked DF shadow ray, and runs
   it through the volume's existing temporal/neighbour filter. SSGI and off-screen
   reflections then pick up coloured bounce from street lamps and signs.

## Performance

Measured on an **RTX 4090** (Chromium headless, ANGLE→GL, vsync off) with the atrium scene (`?scene=atrium`, measured before local lights existed)
(34 k static triangles voxelised, 74–78 k triangles drawn, 3 dynamic proxies) and the default
camera. `gpu.lumina` is the sum of Lumina's own GPU passes from timer queries. It excludes
the main scene pass, which gets *cheaper* with Lumina because the sun's shadow map is no
longer rendered.

| tier | 1280×720 Lumina GPU | fps | 1920×1080 Lumina GPU | fps |
| --- | --- | --- | --- | --- |
| off (plain three, shadow map) | — | 5858 | — | 3962 |
| low | 0.46 ms | 2278 | 0.71 ms | 420–730 |
| medium | 0.75 ms | 1258 | 1.09 ms | 856 |
| high | 1.36 ms | 784 | 1.90 ms | 470–720 |
| ultra | 2.27 ms | 780 | 3.17 ms | 609 |

The fps figures are noisy (±40 %). Other GPU work was running on the same machine at the
same time, and headless frame pacing is unreliable. The GPU-ms column is the reliable one.
Every tier stays far above 120 fps at 1080p.

Breakdown at 1080p, high: volume update 0.69 · shadow mask 0.24 · half-res G-buffer 0.01 ·
SSILVB 0.57 · GI temporal+spatial 0.08 · diffuse composite 0.07 · reflections + temporal 0.22 ·
final 0.03 ms.

**Night street with local lights** (`lumina.html`, default camera, 1920×1080, 131 packed lights:
26 adopted SpotLights, 78 emissive-fitted lights, 27 user lights incl. 2 cars with moving
head/tail lights, ~100 overlapping the view; numbers are a typical run on a GPU shared with
other work, ±15 %):

| tier | Lumina GPU total | of which lights (tiles + shadows + denoise) | composite | reflections | volume |
| --- | --- | --- | --- | --- | --- |
| low | 1.9–2.1 ms | 0.28–0.31 | 0.47–0.52 | 0.22–0.26 | 0.29 |
| medium | 1.6–1.7 ms | 0.21 | 0.25–0.26 | 0.20 | 0.30–0.32 |
| high | 2.6–2.8 ms | 0.26–0.34 | 0.25–0.27 | 0.51–0.57 | 0.72–0.80 |
| ultra | ~3.9 ms | 0.29 | 0.25 | 0.65 | 1.39 |

**Re-measured after the occluder / potato work** (same view, 1920×1080, 60 walkers, ~40–60
occluders packed; interleaved tier switching inside one page, 4 rounds, per-pass minimum of the
per-round medians; the GPU was shared with other agents' jobs, so treat ±30 % as noise):

| tier | street (131 lights) sum of passes | of which composite | atrium (`?scene=atrium`) |
| --- | --- | --- | --- |
| potato | 0.69–1.0 ms | 0.25–0.5 | 0.84 ms |
| low | 1.2–1.35 ms | 0.26–0.36 | 1.6 ms |
| medium | 1.5–2.1 ms | 0.26–0.28 | 2.4 ms |
| high | ~3.0 ms | 0.26 | ~3.0 ms |
| ultra | 2.3–3.7 ms | 0.26 | 3.7 ms |

`potato` is under 1 ms at 1080p here but not "well under" in the many-lights street: the deferred
shading of ~100 visible lights in the composite (0.25 ms+) dominates; the same street with
`lights=0` measures 0.45 ms (volume 0.08, occluders 0.03, mask 0.04, SSGI 0.12, GI denoise 0.05,
composite 0.08, final 0.03). None of these numbers were measured on a weak GPU.

High, same view, lights off: 2.13 ms (local lights add ≈ 0.65 ms for 131 lights: 0.3 tile
cull + shadow sampling + denoise, 0.18 shading in the composite, 0.1–0.15 volume injection).
The hi-Z reflection pass costs about the same as the old linear march (0.5 ms at full res).
Still-frame stability at high, 720p, three frames 400 ms
apart: mean |Δ| 0.15/255, 0.013 % of pixels change by more than 8/255 (sub-pixel distant
geometry only).

Worker time is about 5–8 ms per slab job, off the main thread. Uploads are budgeted to
≤ 400 k voxels per frame, which in practice is < 0.5 ms of main-thread time while scrolling
and 0 ms when the camera is still.

The low tier is meant for iGPUs: 2 × 64³ cascades, half-res SSR, 1 GI slice and a sweep every
16 frames. Its GPU cost is about a third of high. This was not measured on an actual iGPU.

Hot paths allocate nothing. Matrices, uniforms and proxy arrays are preallocated. Changing
the scene (`setScene`/`invalidate`) allocates and transfers triangle buffers to the worker.

## Known limitations and artifacts

- **Thin geometry**: walls thinner than about 1 voxel leak volume light through them.
  Objects smaller than a voxel are missing from the volume, so they get no off-screen bounce
  and no DF shadow; contact shadows partly cover the latter.
- **Local lights**: max 256 per frame (importance-sorted beyond that; lights can pop at the
  cut). DF shadows only exist where the DF has geometry; thinner objects and shells around a
  light are caught only by the screen-space ray, i.e. only while they are visible on screen
  (not behind the camera, not hidden behind other geometry, not beyond `screenLength`).
  The shadow ratio is shared per pixel, so a pixel lit by two differently coloured lights,
  one of them shadowed, gets an approximate colour in the penumbra. Moving DF shadows (car
  proxies) still trail for 2–3 frames after the variance-guided restart; with
  `ctx.velocityTexture` the moving object's own pixels reproject correctly.
- Emissive-fitted lights have no DF shadow by default (`lights.emissive.shadows`): fitted
  lights mounted against walls self-shadow in the DF. They get screen-space shadows only, so
  their specular can still leak through thin geometry that is off screen. Large or oddly shaped
  emissive meshes are approximated by one box-fitted light.
- **Dynamic occluders** are crude stand-ins: a capsule per character means no limb detail, the
  capsule AO is a sphere-at-the-closest-point approximation (it under-darkens next to long
  capsules), local-light occluder shadows are evaluated for the two strongest lights of each
  pixel only (weaker lights are unshadowed by them), and they do not affect GI rays,
  reflections or the volume. The tile depth range comes from a stride-2 depth scan, so a
  sub-2-pixel receiver can miss its tile's occluders. Above 512 in view, the least important
  are dropped (they can pop).
- Adopted three lights are hidden from three's forward pass with `layers.mask = 0`. Code that
  reads `light.layers` or toggles them will fight with this. If the pipeline is disabled
  without `lumina.enabled = false`, adopted lights stay hidden.
- **Glass / transparent** surfaces get Lumina lights unshadowed in the forward pass and no
  tile culling (cost scales with the full table on those pixels only).
- Sphere/tube energy normalisation and the Karis line diffuse are approximations (the
  usual real-time ones); LTC is used only for rects.
- The earlier note that `low` measured slower than `medium` with many lights did not reproduce
  with interleaved, min-of-median measurements: the composite costs the same on both
  (≈ 0.26 ms) and `low` is cheaper overall. The old numbers were single smoothed samples on a
  GPU shared with other jobs. Runtime tier switches were genuinely broken until now (the new
  worker dropped the scene sent before its WASM finished loading, so the volume never rebuilt,
  and disposed cascade textures were re-created by three); both are fixed.
- `potato` reflections are the environment probe only: no screen-space detail, no local
  reflections of nearby objects except through the probe; they are only as good as the probe.
- **Dynamic objects** are analytic box/sphere proxies. They shadow and occlude, but they do
  not bounce colour or emit in the volume. Screen-space GI still picks up their colour while
  they are visible. Skinned meshes are skipped, and morph targets are ignored (the base pose is voxelised).
- **Transparent materials** get no GI/AO/SSR: they keep three's ambient and env (plus forward
  local lights, above), and they are not in the G-buffer. Meshes with `transparent && opacity < 0.5` are also left out of the volume.
- **Off-screen reflections** use the env probe where the probe can see the DF hit point, else
  the radiance volume (blurry, voxel-coarse, 0.15–0.3 m). Probe captures are only as fresh as
  the app makes them, `scene.environmentRotation` is ignored, and the env must be a
  CubeTexture (equirect/PMREM 2D textures are not used). Where neither probe nor volume
  matches, stretched low-detail reflections can still appear at puddle edges.
- **Volume radiance noise**: thin, bright emitters can still produce faint mottling on
  surfaces lit mostly by those emitters (night scene columns). It is temporally stable, not
  boiling.
- A faint dashed dark line can appear along very thin, depth-discontinuous silhouette edges.
  It comes from the half-res GI upsample.
- `pipeline.enabled = false`, or removing the effect without `lumina.enabled = false`, leaves
  the patched material uniforms at their last values. Toggle `lumina.enabled` instead.
- Lightmaps (`lightMap`) are treated as indirect diffuse and suppressed while GI is on.
- In fallback mode (no worker/WASM), there is no volume, no DF shadows and no off-screen GI.

## Files

| file | role |
| --- | --- |
| `src/lumina.ts` | Effect, tiers, knobs, pass orchestration, material/light management |
| `src/volume.ts` | clipmap cascades, worker jobs, uploads, radiance scheduling |
| `src/glsl.ts` | all shaders (world tracing chunk, radiance update, shadow mask, SSILVB, denoisers, SSR, composites, debug) |
| `src/lights.ts` | `lumina.lights`: user lights, adoption of three lights, emissive fitting, packing |
| `src/lights-glsl.ts` | light table layout, BRDF (GGX, representative point, LTC), tile culling |
| `src/material-patch.ts` | chained `onBeforeCompile` patch (sun mask, ambient/spec replacement) |
| `src/scene-extract.ts` | scene → triangles/materials, dynamic proxies |
| `src/voxelizer.worker.ts`, `crate/` | WASM voxeliser (`node scripts/build-wasm.mjs lumina`) |
| `src/profiler.ts` | per-pass GPU timer queries |

## Prior art and credits

Lumina takes the following ideas from existing work:

- **Lumen** (Daniel Wright et al., *Lumen: Real-time Global Illumination in Unreal Engine 5*,
  SIGGRAPH 2022 Advances): the overall hybrid of screen traces, then distance-field traces
  into a surface/radiance cache, then sky. Lumina uses a voxel radiance volume in place of
  Lumen's surface cache cards and has no hardware RT or compute.
- **Distance-field soft shadows**: D. Wright, *Dynamic Occlusion with Signed Distance Fields*
  (SIGGRAPH 2015 Advances, UE4). Penumbra estimator after Í. Quílez (2010) and the improved
  variant from S. Aaltonen (*Claybook*, GDC 2018). Sphere tracing: J. Hart (1996).
- **SSILVB**: O. Therrien, Y. Levesque, G. Gilet, *Screen Space Indirect Lighting with
  Visibility Bitmask* (2023). It builds on **GTAO**: J. Jimenez et al., *Practical Real-Time
  Strategies for Accurate Indirect Occlusion* (2016).
- **Clipmaps / toroidal update**: C. Tanner et al., *The Clipmap* (1998). Cascaded voxel cone
  tracing: C. Crassin et al., *Interactive Indirect Illumination Using Voxel Cone Tracing*
  (2011), and the many cascaded-volume variants that followed (e.g. DDGI's probe relighting
  cadence: Majercik et al. 2019).
- **SSR**: M. McGuire & M. Mara, *Efficient GPU Screen-Space Ray Tracing* (JCGT 2014).
- **Denoising**: H. Dammertz et al., *Edge-Avoiding À-Trous Wavelet Transform* (2010). Temporal
  clamping after B. Karis (*High Quality Temporal Supersampling*, 2014) and M. Salvi
  (variance clipping, 2016). Interleaved gradient noise: J. Jimenez (2014).
- **Environment BRDF approximation**: B. Karis, *Physically Based Shading on Mobile* (2014).
- **Closest point on triangle**: C. Ericson, *Real-Time Collision Detection* (2005).

Specific to Lumina, as far as I know (small engineering choices, not research claims):

- A single R8 truncated UDF plus an RGBA8 code-byte surface encoding, produced by a WASM worker
  and streamed with toroidal slab jobs.
- Hierarchical cross-cascade sphere stepping.
- Thin-emitter energy compensation at voxelisation time.
- Runtime emissive groups.
- One world ray per SSILVB slice, aimed into a random free sector, as the miss path.
- A sun-mask material patch that finds the sun among both `DirectionalLight` and r187
  `SunLight`.

No third-party code or assets are included.
