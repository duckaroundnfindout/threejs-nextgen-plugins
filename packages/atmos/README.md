# @threejs-nextgen/atmos

Sky, weather and wet-world rendering for three.js `WebGLRenderer` (WebGL2, r187), built on
`@threejs-nextgen/core`'s `NextGenPipeline`:

- **Physically based sky and atmosphere** (Hillaire 2020 LUTs). Covers day, dusk and night with
  the sun, a moon with phases, twinkling stars, a Milky Way band, airglow and city glow.
  Aerial perspective is applied to geometry.
- **Volumetric clouds** (Nubis-style). Perlin-Worley noise is baked in Rust/WASM workers. Clouds
  are ray-marched at reduced resolution and temporally reprojected, lit by the sun or moon, and
  cast soft cloud shadows.
- **Height fog and light shafts**, plus a separate **AtmosBloom** effect with fog glow around
  emissives.
- **Rain**: GPU streaks that are lit by nearby lamps and slanted by wind, with splashes.
  Rain is **occluded under roofs** via a top-down depth map.
- **Wet surfaces and puddles**: a material patch adds porous darkening, a water film, puddles from
  a world-space mask, animated ripples and a near-mirror finish. Surfaces stay dry under cover.
- **Lighting outputs**: a sun/moon `DirectionalLight` with a smooth handover between the two,
  `sunDirection`/`sunColor`/`skyColor` on the shared blackboard, and an amortised
  **scene-probe environment** for `scene.environment`.
- **Time of day, latitude and date, presets with blending, and lightning.**

```
 CPU / workers                         GPU, per frame (NextGenPipeline)
 ─────────────                         ───────────────────────────────────────────────────────────────
 WASM (SIMD) noise bake, 2-8 workers   prepare():  LUTs (only when sun/moon/haze/altitude change)
   cloud shape 128³ / detail 32³                    env probe: 1 cube face/frame → prefilter → IBL
   weather / puddle / ripple 2D                     cloud-shadow map 128² · rain-occlusion depth map
 astronomy, presets, exposure, lights  main pass:   sky mesh at depth = 1 (sun, moon, stars, glow)
                                                    materials: wetness + cloud shadows (patched)
                                       render():   clouds ¼–½ res march → temporal resolve
                                                    → shafts → composite (AP + clouds + fog)
                                                    → rain streaks/splashes → AtmosBloom
```

## Quick start

```ts
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Atmos } from '@threejs-nextgen/atmos';

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx' });
const atmos = await Atmos.create(pipeline, scene, { quality: 'high', preset: 'rainyNight' });

atmos.sunLight.castShadow = true;          // the DirectionalLight Atmos drives (sun ⇄ moon)
atmos.timeOfDay = 22.5;                    // hours
atmos.clouds.coverage = 0.8;               // 0..1
atmos.weather.rain = 0.6;                  // 0..1
atmos.weather.wetness = 0.9;               // 0..1, also published as shared 'wetness'
atmos.applyPreset('storm', 6);             // blend over 6 s

renderer.setAnimationLoop(() => {
  atmos.update(clock.getDelta());          // optional; the pipeline calls it if you don't
  pipeline.render(scene, camera);
});
```

`Atmos.create` adds three effects to the pipeline: `atmos.sky` (prepare only), `atmos.composite`
and `atmos.bloom`. It also adds the sky mesh, and by default the `DirectionalLight`, to the scene.
It patches every `MeshStandardMaterial`/`MeshPhysicalMaterial` in the scene and re-scans every 30
frames. Opt a material out with `material.userData.atmosNoWet = true`.

Demo: `apps/demo/atmos.html`. Try `?preset=rainyNight&cam=wet` and `?preset=goldenHour&cam=horizon`.

## Using it with Lumina (and other plugins)

**Effect order.** Put Lumina's effect **before** `atmos.composite`. The composite applies aerial
perspective, clouds and fog to the lit image, then rain is drawn on top. `atmos.bloom` must stay
last. The simplest way is to add Lumina before calling `Atmos.create`. Otherwise reorder
`pipeline.effects`, which is a plain array:

```ts
const fx = pipeline.effects;
fx.splice(fx.indexOf(lumina), 1);
fx.splice(fx.findIndex((e) => e.name === 'atmos.composite'), 0, lumina);
```

**Wetness reaches Lumina automatically.** The wet patch runs right after
`#include <normal_fragment_maps>`, which is before any lighting. It modifies `diffuseColor`,
`roughnessFactor`, `metalnessFactor` and `normal`, so:

- three's lights and IBL see the wet values;
- the core G-buffer write (`gNormalRoughness = vec4(normal, roughnessFactor)`) sees them;
- so do Lumina's reflections and GI. Puddles write roughness 0.015 and a flat up-normal.

The patch chains `onBeforeCompile` and `customProgramCacheKey` (`|atmosWet0/1`), so it coexists
with the core G-buffer patch and Lumina's `material-patch.ts`, in either order.

**Cloud shadows coexist with Lumina's sun mask.** Atmos redirects `getDirectionalLightInfo` with
a `#define` at the top of `main()`, which leaves the `#include` tokens intact. Lumina's text
replacement of the `getDirectionalLightInfo( directionalLight, directLight );` call still matches.
Both masks multiply.

**Shared blackboard** (`ctx.shared`, written in `prepare()` every frame; the objects are reused,
not reallocated):

| key | type | meaning |
|---|---|---|
| `sunDirection` | `Vector3` | direction **to** the current key light (the sun, or the moon at night) |
| `sunColor` | `Color` | key-light irradiance at the ground (colour × intensity, scene units), × overcast factor |
| `skyColor` | `Color` | mean upper-hemisphere sky radiance, from sky + clouds only, excluding the scene |
| `wetness` | `number` | 0..1, effective wetness (0 when the wetness feature is off) |
| `rain` | `number` | 0..1 |
| `atmos.rainOcclusion` | `{ texture, rect: Vector4, top: Vector3 }` | top-down depth of rain blockers, see below |
| `atmos.cloudShadow` | `{ texture, rect: Vector4 }` | cloud transmittance map, `rect = (minX, minZ, 1/extent, enabled)` in metres |
| `atmos.fog` | `{ density, height, falloff }` | the height-fog parameters used by the composite |

**Rain occlusion map.** This is an orthographic `DepthTexture` (linear depth) seen from
`top.x` metres straight down, covering 90 m around the camera:

- `rect = (minX, minZ, 1/extent, enabled)`;
- `uv = ((x - minX) * rect.z, 1 - (z - minZ) * rect.z)`;
- `occluderHeight = top.x - (top.y + depth * top.z)`;
- depth = 1 means nothing is there.

To dry your own shading, include the exported GLSL `OCCLUSION_GLSL` and call
`atmosRainExposure(worldPos)`. It returns 1 in the open and 0 under cover, is wind-slant aware,
and is soft-edged. The material patch already does this.

**Environment.** With `environment: true` (the default), `scene.environment` becomes Atmos's
prefiltered probe:

- In `environmentMode: 'scene'` (the default), the probe renders **the real scene plus sky** from
  the camera position, one cube face per frame, so a full refresh takes 6 frames. It re-captures
  when the camera moves more than 2 m, when the sky or weather change, or every 90 frames.
- This gives wet ground and car paint baseline reflections of neon, windows and lamps without
  SSR. Lumina's SSR then adds the accurate local reflections on top.
- Add objects to `atmos.probeHidden` to keep them out of the probe (e.g. the player's car).
- `environmentMode: 'sky'` is sky and clouds only, and is cheaper.
- Pass `environment: false` if another plugin owns `scene.environment`.

**Units and emissives.** `sunIntensity = 30` (top-of-atmosphere illuminance in scene units),
and auto-exposure is `0.71·E^-0.434`:

- clear noon lands at exposure ≈ 0.17, a moonlit/rainy city night at ≈ 2.2 (max 6);
- in those units, ordinary three.js night values read correctly: emissive intensities of 1–7
  for neon and windows, and point/spot lamps of 30–160 cd;
- `pipeline.exposure` is driven when `autoExposure` is true. Turn it off to own exposure.

## API

```ts
Atmos.create(pipeline, scene, options?): Promise<Atmos>
interface AtmosOptions {
  quality?: 'low' | 'medium' | 'high' | 'ultra';   // default 'high'
  environment?: boolean;                            // assign scene.environment (default true)
  environmentMode?: 'scene' | 'sky';                // default 'scene'
  autoPatchMaterials?: boolean;                     // default true
  bloom?: boolean;                                  // add AtmosBloom (default true)
  sunLight?: DirectionalLight;                      // drive your own light
  preset?: AtmosPresetName;
  autoExposure?: boolean;                           // default true
  seed?: number;                                    // noise seed
}
```

| member | |
|---|---|
| `timeOfDay`, `timeSpeed` (h/s), `latitude`, `dayOfYear`, `moonPhase` (0 new … 0.5 full), `northOffset` | time and astronomy |
| `clouds.{coverage, density, base, thickness, type, windSpeed, windDirection}` | clouds (m, m/s, deg) |
| `clouds.cirrus` (0..1), `clouds.cirrusAltitude` (km, default 8.5) | high cirrus layer (also `state.cirrus`, set by presets) |
| `weather.{rain, wetness, puddles, ripples, lightning}` | weather, 0..1 |
| `fog.{density, height, falloff, haze}` | height fog (1/m) and Mie haze multiplier |
| `night.{cityGlow, stars}` | night sky |
| `state` | the raw `WeatherState` (GUI-friendly) |
| `applyPreset(name, seconds = 0, includeTime = true)` | `clearNoon`, `goldenHour`, `dusk`, `clearNight`, `overcast`, `rainyNight`, `storm` |
| `quality` / `setQuality(q)` | switch tier at runtime |
| `features.{sky, clouds, cirrus, cloudShadows, aerial, fog, shafts, rain, splashes, rainOcclusion, wetness, environment, stars, moon, lightning, nightShift, lensDroplets}` | runtime toggles |
| `sunLight`, `lightDistance` | the driven `DirectionalLight` |
| `sunDirection`, `moonDirection`, `keyLightDirection`, `nightFactor` | read-only |
| `applyWetness(materialOrObject)` | patch explicitly (when auto-patch is off) |
| `strikeLightning()` | trigger a strike now |
| `refreshEnvironment()`, `probeHidden`, `sceneProbeInterval` | environment control |
| `exposureBias` (EV), `maxExposure`, `autoExposure`, `exposure` | exposure |
| `sunIntensity`, `nightBoost`, `groundAltitude`, `sunAngularRadius`, `moonAngularRadius` | calibration |
| `composite.shaftStrength`, `bloom.{strength, fogGlow, enabled}` | look |
| `rainSystem.{shutter, frameBlur, dropWidth, opacity, fallSpeed, defocus, lightScale}` | rain look. `shutter` = exposure time in s (default 1/60; streak length = fall speed × shutter, so ≈ 14 cm); `frameBlur` = fraction of the frame interval a streak also covers (0 = fixed shutter); `defocus` = circle of confusion (px at 1 m) for drops right in front of the lens; `lightScale` = strength of lamp glints. `streak` is a deprecated alias of `shutter`. |
| `rainSystem.extraLights: AtmosLocalLight[]` | extra (non-three.js) lamps that light rain and splashes; see below |
| `info`, `gpuTimings` | HUD stats; GPU ms per stage (`EXT_disjoint_timer_query_webgl2`) |
| `dispose()` | |

Also exported: `AtmosComposite`, `AtmosBloom`, `PRESETS`, `QUALITY`, `DEFAULT_WEATHER`,
`moonPhaseForDate(date)`, and the `AtmosRainOcclusionInfo`/`AtmosCloudShadowInfo`/`AtmosLocalLight`
types.

**Lights for rain.** Rain and splashes are lit by the 8 lamps nearest the camera, gathered from
three's `PointLight`/`SpotLight`s, `rainSystem.extraLights`, and an `AtmosLocalLight[]` that any
plugin may publish as `ctx.shared.set('localLights', list)` (for lights that are not three.js
lights, e.g. a clustered-lighting plugin):

```ts
interface AtmosLocalLight {
  position: Vector3;
  color: { r: number; g: number; b: number };   // linear
  intensity: number;                             // candela-like, as three's PointLight
  range?: number;                                // m, 0 / undefined = inverse square only
  direction?: Vector3; angle?: number;           // spot: unit direction + cone half-angle (rad)
}
```

**Lens droplets.** `features.lensDroplets = true` (off by default) adds procedural water drops on
the lens while it rains, scaled by the rain amount: two size classes, some sliding down,
refracting an inverted, defocused view with a darker meniscus. It is part of the bloom pass and
costs ≈ 0 when off.

## Quality tiers

| | low | medium | high | ultra |
|---|---|---|---|---|
| cloud resolution (per axis) | 1/4 | 1/4 | 1/3 | 1/2 |
| cloud steps / light steps | 32 / 3 | 48 / 4 | 64 / 5 | 96 / 6 |
| detail (erosion) noise | off | on | on | on |
| shaft samples | off | 24 | 32 | 48 |
| rain drops / splashes | 6k / 300 | 12k / 600 | 20k / 1000 | 32k / 1600 |
| rain-occlusion map | 256² | 512² | 512² | 1024² |
| bloom levels | 4 | 5 | 6 | 7 |
| env cube (per face) | 32 | 64 | 128 | 256 |

## How it works

### Sky: `sky.ts`, `glsl.ts`, `astro.ts`
- **Hillaire 2020 LUTs**:
  - transmittance (256×64, with sub-uv mapping);
  - multiple scattering (32², 8×8 directions × 20 steps);
  - sky-view (256×128).
- **Sky-view in world azimuth.** The sky-view LUT is parametrised by **world** azimuth instead
  of azimuth relative to the sun, so one LUT serves both the sun and the moon. Each integration
  sample adds a sun term and a moon term (the moon is the sun's spectrum × albedo × phase
  illumination × `nightBoost`).
- **When LUTs update.** Transmittance and multi-scattering are recomputed only when the haze
  changes. Sky-view and aerial perspective are recomputed only when the sun, moon or camera
  altitude move past a threshold. Otherwise they cost 0 ms (`gpu.luts` in the HUD).
- **Aerial perspective is not a froxel volume.** It is a **direction-parametrised atlas**:
  64 azimuth × 32 elevation × 32 distance slices, distance quadratic up to 64 km. That makes it
  independent of the camera's orientation, so it only re-renders with the sun or altitude, not
  every frame. The trade-off is that it ignores terrain shadowing (Hillaire's version doesn't
  have it either).
- **Background sky** is a fullscreen triangle at depth 1 drawn after opaques (renderOrder 1e6,
  `LessEqual`, no prepass). It includes:
  - a limb-darkened sun disc (clamped to keep bloom stable);
  - a moon with phase, using a Lommel-Seeliger terminator and procedural maria;
  - two cube-face-gridded star layers with Gaussian PSFs sized from the pixel angle, plus
    twinkle;
  - a Milky Way band, airglow, city glow near the horizon, and a lightning flash glow;
  - zeroed G-buffer outputs.
- **Astronomy** is a low-precision solar position from day of year, hour and latitude. The moon
  is placed at the sun's ecliptic longitude + phase·2π (no inclination). Stars rotate with
  sidereal time.
- **Key light.** The sun is the key light while sun.y > −0.06, then the moon. Weights fade over
  the sun's last degrees, so the `DirectionalLight` hands over smoothly. Its colour is the
  CPU-integrated transmittance along the light direction.

### Environment: `SkyPMREM` in `sky.ts`
- three's `PMREMGenerator` took ~2.5 ms per refresh, so Atmos has its own prefilter that writes
  the **r187 PMREM cube layout** (mip-chained `WebGLCubeRenderTarget`, `isPMREMTexture`), which
  three's `envmap_physical` sampling reads directly:
  - mip 0 is a copy;
  - middle mips use 32-sample GGX importance sampling with source-mip bias;
  - the last mip is 64-sample cosine (irradiance/π).
- The scene probe renders one face per frame. The real scene is drawn with the sky mesh swapped
  to a cheap env variant that has a one-sample cloud approximation, shadow-map updates are off,
  and mipmaps are generated on face 5.
- A separate **32² sky-only cube** feeds the ambient terms: cloud ambient, fog colour, exposure
  and `skyColor`. This keeps a neon sign next to the camera from tinting the whole sky's fog.

### Clouds: `cloudsGlsl.ts`, `composite.ts`, `crate/src/lib.rs`
- **Noise is baked in WASM** (Rust, `simd128`) across 2–8 workers in z-slabs; the main thread
  only uploads (~1.6 ms total measured):
  - shape: 128³ RGBA8. R is Perlin-Worley (Schneider), G/B/A are Worley fBm at 3 frequencies;
  - detail: 32³ RGB Worley fBm;
  - weather/coverage: 512², Perlin + Worley;
  - puddle mask: 256²;
  - ripple texture: Lagarde layout.

  All are periodic, so nothing seams.
- **Density** follows Schneider's Nubis approach:
  - the weather map, sampled at 61 km and 17 km periods and combined with the coverage knob,
    gives coverage;
  - a height profile is blended by cloud type, from stratus to cumulus;
  - the Perlin-Worley base shape is remapped by low-frequency Worley, then by coverage;
  - within 30 km, the base is eroded by detail Worley that flips from wispy to billowy with
    height;
  - the field is world-anchored and scrolled by wind, with a height-dependent skew.
- **Lighting**:
  - Beer–Lambert extinction (σ = density·38/km) with powder (Schneider);
  - a dual-lobe Henyey-Greenstein phase;
  - 3 octaves of Wrenninge-style multiple-scattering approximation, as in Hillaire 2016;
  - a cone-growing light march of 3–8 steps toward the key light (sun or moon);
  - ambient from the sky-only ambient cube (top/bottom), plus city glow on cloud bases at night
    and lightning glow;
  - aerial perspective applied to the cloud colour using the transmittance-weighted cloud
    distance.
- **Performance**:
  - clouds march at 1/4, 1/3 or 1/2 resolution with a Bayer-ordered sub-pixel jitter (16-frame
    cycle at 1/4) and interleaved-gradient-noise step jitter;
  - the step count adapts to path length (more toward the horizon) and strides through empty
    space;
  - a 5-tap dilated depth test early-outs and clamps the march behind geometry;
  - the march outputs (L, T) plus the cloud distance.
- **Temporal resolve.** History is reprojected using the **cloud distance and the wind
  offset**, not scene depth, then clamped to the 3×3 neighbourhood (15% loosened). α is 0.1, or
  0.2 at ≤ 1/2 resolution. The composite does a depth-tested bilinear upsample: clouds are
  applied where the pixel is sky, or where the cloud is nearer than the geometry.
- **Cloud shadows** come from a 128² transmittance map over 12 km, marched along the key-light
  direction through the base shape every frame, about 0.01 ms. Erosion is approximated by a
  remap, so shadows match the eroded clouds. The material patch multiplies the directional
  light by it, and fog in-scattering uses it at the camera.
- **Cirrus.** A second, high layer (`clouds.cirrus`, default altitude 8.5 km) is drawn in the sky
  shader, so it is also in the environment probe and reflections, behind the volumetric layer.
  It is a thin 2D shell: fibrous strands from the weather noise stretched along the wind and
  domain-warped, mip-biased so they never alias into contour lines, masked by large patches.
  Shading is single scattering of sun/moon light (transmittance at the shell altitude) with a
  forward-peaked ice phase plus sky ambient, optical depth ≈ 0.8 × density / sin(elevation).
  It dims the sun disc, moon and stars behind it. Cost: four texture taps per sky pixel, nothing
  when `cirrus` is 0 (overcast/rain presets). Presets: clearNoon 0.45, goldenHour 0.5, dusk 0.55,
  clearNight 0.25, others 0.
- **Clear start.** When the noise is ready, the wind phase is set to where the coverage signal
  around the world origin is lowest. Scenes built around (0,0) therefore open in sunshine, and
  clouds drift over afterwards.

### Fog and shafts: `composite.ts`
- Height fog uses analytic exponential optical depth along the view ray. Fog radiance is:
  - sky-only ambient (upper/lower);
  - plus key-light in-scattering (HG mix) × cloud shadow at the camera;
  - plus city glow and lightning.
- **Shafts are not additive.** They **modulate** the fog's key-light in-scattering: occluders
  carve dark shafts, and nothing is added where the light is unoccluded, so a high sun never
  veils the image. Shafts are visible in proportion to the fog density, as in reality.
- **Depth-aware (epipolar) shaft estimate.** A quarter-resolution march toward the key light
  (24–48 samples, IGN jitter). The sun ray leaving the fog at view depth *s* projects onto the
  screen line from the pixel (f = 0) to the light (f = 1), at view depth *s/(1−f)*, so an
  occluder seen at fraction *f* with depth *z* blocks all fog with *s ≤ z(1−f)*. The shadowed part
  of the pixel's view ray is therefore [0, S*], S* = max z(1−f) over the march, weighted by fog
  transmittance; clouds on the way dim it by their transmittance. Consequences: far geometry no
  longer carves dark ghosts into the fog in front of nearer objects; a building in front of the
  sun shadows the fog before it (and the camera's own fog when the camera is in its shadow); the
  unreached part of the line (light far away on screen) uses the depth at the light's pixel.
  The composite upsamples the buffer with a depth-aware 3×3 bilateral filter (the buffer stores
  the depth it was computed at), which removes the jitter noise and stops the lit fog behind a
  silhouette from bleeding onto it.
- A Purkinje (scotopic) shift desaturates and blue-shifts dim pixels at night (`nightShift`).

### Bloom: `bloom.ts`
- Jimenez 2014 (CoD:AW) bloom: a Karis-weighted 13-tap downsample chain and a tent upsample.
- Normal bloom is an energy-conserving lerp. **Fog glow** *adds* the excess halo
  (`max(bloom − col, 0)`) scaled by the per-pixel fog amount. Lamps grow halos in fog without
  dulling the rest of the frame.
- Optional procedural lens droplets (off by default).

### Rain: `rain.ts`
- **Streaks**: instanced quads in a world-anchored 26×16×26 m box that wraps around the camera.
  - Each streak is the head-to-tail motion segment over the shutter *time*, at 8.5 m/s plus wind
    (drop sizes vary 2×, big drops fall faster): `max(shutter, frameBlur × smoothed frame
    interval)` (shutter = 1/60 s, frameBlur = 1, capped at 1/12 s). Below the shutter rate a drop's
    streak reaches back to where it was last frame, so rain stays continuous lines at 20–30 fps
    instead of strobing dashes.
  - Motion blur is energy-correct: a drop of diameter *d* px moving *L* px covers each pixel for
    *d/(L+d)* of the exposure, so long streaks are fainter, as on film. Drops closer than ~1 m get
    a circle of confusion (`defocus`) and spread the same energy wider: large soft streaks right
    at the lens, crisp hairlines further out.
    Streak length never depends on a frame count. Under Lens TAA the rain is drawn after the
    scene pass, so Lens' automatic reactive mask (post-effect input minus scene colour) keeps it
    from being averaged away.
  - Width is the physical drop width in pixels, clamped to ≥ 1.2 px; the clamped-away part
    becomes alpha (coverage), so distant rain gets fainter, not fatter.
  - Shading approximates a drop as a ~160° fisheye: mostly sky ambient, plus a dim, desaturated
    copy of the blurred scene behind it (half-resolution mip), plus **per-vertex lighting from the
    8 nearest lamps** (three lights, `extraLights`, shared `localLights`). Lamp light is
    irradiance × phase / 4π with a forward lobe (drops glint when backlit), a weak retro-reflection
    lobe, spot cones and range windowing, then partly desaturated: a sodium lamp gives warm-tinted
    rain, never the saturated orange dashes of the old 1/d² × 3 model.
  - Blending is mostly additive (premultiplied with α × 0.35), so drops never read as dark specks.
  - Soft depth test against the scene, widening with distance (0.12 m + 3 % of depth).
- **Occlusion**: an orthographic depth render of the scene from above, using `MeshDepthMaterial`
  as override. It covers 90 m and re-renders when the camera moves more than 15% or every 60
  frames. The lookup is slant-corrected for wind and bilinear-PCF soft.
- **Splashes**: crown sprites spawned on top of whatever the occlusion map says is there (ground,
  roofs, car bodies), never under cover. The sprite stands upright when seen from the side and
  leans back towards the camera as the view steepens, so it neither collapses to a sliver from
  above nor smears flat at grazing angles; far splashes fade sooner at grazing angles (where they
  would pile up along the horizon), and spawn points on a height step of the occlusion map (kerb
  and roof edges) are skipped instead of floating. Splashes are lit by the same lamps as the rain.

### Wet surfaces: `wetness.ts`
After Lagarde 2013 ("Water drop 2b/3b"). Per pixel, after normal mapping:

1. `wet = wetness × rainExposure(p)`. Surfaces are dry under roofs, using the occlusion map with
   a 0.35 m soft margin.
2. **Porosity** = f(roughness, metalness). Porous materials darken (albedo × up to 0.3) and get
   more saturated; smooth and metallic materials only get a film.
3. **Water film**: roughness drops toward 0.2 on up-facing surfaces and 0.34 on walls, which
   drain.
4. **Puddles**: a world-space height mask (256² periodic noise, 9 m tile, plus a 3.7× detail
   octave) is compared with a water level from `puddles × wetness`. The edge is anti-aliased with
   `fwidth`. Inside a puddle:
   - albedo × 0.35;
   - roughness 0.015;
   - metalness −70%;
   - the **normal flattens to world up**, so cracks and normal maps disappear under water.
5. **Ripples**: Lagarde's 4-layer animated ripple texture. They are faded out by the texel/pixel
   footprint, since minified rings alias into dark specks; beyond that point their mean slope is
   added as roughness instead. The footprint is the geometric mean of the two `fwidth` axes, so
   at grazing angles nearby rings stay visible (foreshortened) instead of being faded by the long
   axis of the footprint ellipse; and the ripple normal tilt is reduced to 35 % towards grazing
   (N·V < 0.5), because a small slope swings a grazing mirror reflection by a lot and read as
   sparkle noise rather than rings.
6. Cloud shadows are applied to the directional light.

All patched materials share one uniform object, so a weather change is a handful of writes.

### Time of day, presets and exposure: `index.ts`, `params.ts`
- Presets are partial `WeatherState`s, lerped over N seconds. The clock and wind direction take
  the short way around.
- Lightning schedules 2–3 return strokes at a random point in the cloud layer. During a stroke
  the key light briefly becomes the flash, and the clouds and fog glow. The environment probe
  pauses during flashes so it never captures one.
- Exposure is analytic, with no read-back stall: E = key-light luminance × overcast + π × sky
  ambient luminance (the ambient comes from an async read-back of the 2-texel ambient target).
  Exposure = `0.71·E^-0.434`, so adaptation is partial and nights stay darker than days.

## Measured performance

The machine is an RTX 4090 with Chrome headless (ANGLE/GL), vsync off. The scene is the demo
plaza: about 40–85k triangles, 7 point/spot lights, 2048² sun shadow map.

- `fps` is the uncapped frame rate of the *whole* demo, including three's main pass.
- The `gpu.*` values are `EXT_disjoint_timer_query` EMAs for the Atmos stages.
- **The GPU was shared with three other agents' benchmarks during these runs**, so fps varies
  by ±30% run to run; a 1080p run can come out faster than the 720p one. Treat the fps as
  "order of magnitude, far above 120".
- Each configuration is a single 9 s sequential run.

| res | tier | rainy night street (everything on) | noon, looking at 55% clouds |
|---|---|---|---|
| 1280×720 | low | 2036 fps · composite 0.07 ms | 3277 fps · composite 0.04 ms |
| 1280×720 | medium | 2175 fps · composite 0.10 ms | 2968 fps · composite 0.11 ms |
| 1280×720 | high | 1999 fps · composite 0.11 ms | 2402 fps · composite 0.11 ms |
| 1280×720 | ultra | 1831 fps · composite 0.15 ms | 1702 fps · composite 0.29 ms |
| 1920×1080 | low | 1416 fps · composite 0.19 ms | 2305 fps · composite 0.13 ms |
| 1920×1080 | medium | 2083 fps · composite 0.12 ms | 3343 fps · composite 0.11 ms |
| 1920×1080 | high | 2173 fps · composite 0.11 ms | 2959 fps · composite 0.15 ms |
| 1920×1080 | ultra | 2110 fps · composite 0.13 ms | 2293 fps · composite 0.25 ms |

The composite includes the cloud march, resolve, shafts, fog and rain.

Other stages, all tiers:

| stage | cost |
|---|---|
| bloom | 0.04–0.09 ms (one outlier of 0.31 ms) |
| scene-probe face | 0.05–0.3 ms (one face per frame while refreshing, otherwise 0) |
| prefilter | 0.1–0.5 ms (once per probe refresh, ≈ every 90 frames or on change) |
| cloud-shadow map | ≈ 0.01–0.05 ms |
| rain-occlusion map | ≈ 0–0.03 ms (amortised) |
| LUTs | 0 ms when static; ≈ 0.02–0.08 ms on frames where the sun moves |

Baseline at 1920×1080, rainy night street, two runs each:

| | fps | CPU ms/frame |
|---|---|---|
| Atmos effects off (`off=atmos`) | 3053 / 3065 | 0.29–0.32 |
| everything on, high | 2152 / 1910 | 0.40–0.42 |

Rain / shaft / cirrus update (Dec 2026), interleaved A/B runs at 1280×720 on the shared GPU,
minimum of 3–4 runs, `gpu.composite` (which includes the rain draw):

| | before | after |
|---|---|---|
| low, rainy night street | 0.080 ms | 0.079 ms |
| medium, rainy night street | 0.092 ms | 0.091 ms |
| medium, golden hour looking into the sun (shafts active) | 0.080 ms | 0.085 ms |

The shaft change costs ≈ 5 µs (the bilateral 3×3 upsample) and only where shafts run (not on
`low`). Cirrus adds four texture taps per sky pixel to the sky pass and nothing when its
coverage is 0.

So the whole of Atmos costs **≈ 0.15–0.2 ms per frame at 1080p** on this GPU. CPU work per frame
is ≈ 0.1 ms (astronomy, transmittance at 48 steps, uniform writes). Atmos's per-frame update and
render paths do not allocate. The env read-back promise (once per probe refresh) and the
auto-patch traverse (every 30 frames) allocate a little.

Noise bake: **0.8–1.0 s** on 8 workers with an idle machine, up to 2 s when loaded. Clouds fade
in when ready, and the main thread is never blocked: upload is ~1.6 ms and clear-start search
~1 ms. `atmos.wasm` is 33 KiB, built with `node scripts/build-wasm.mjs atmos` (wasm-opt not
used).

On integrated or mobile GPUs, expect the cloud march to dominate. Use `low`/`medium`, which march
at 1/4 resolution with 32–48 steps.

## Known limitations and artifacts

- **Probe parallax.** The scene probe is captured at the camera, so reflections are
  parallax-free: puddles reflect the right *things* but slightly misplaced, and the image blurs
  at 128² (high). Lumina's SSR fixes on-screen reflections. Close objects (a car right next to a
  puddle) are reflected wrongly by the probe alone.
- **Light sources are tiny in puddles.** three's punctual lights have no size, so at roughness
  0.015 their direct highlights in puddles are small. The bright reflections of lamp heads and
  neon come from the probe (emissive meshes) rather than from the lights.
- **Cloud shadow map** covers 12 km at 128², about 94 m per texel. Shadows are soft and do not
  have the detail erosion; the remap only approximates it.
- **Aerial perspective** ignores terrain and building shadowing (no volumetric shadowing in the
  AP atlas). Shafts are screen-space only, so they vanish when the light is off screen; by
  design they fade out rather than darkening.
- **Clouds**: one volumetric layer plus a 2D cirrus shell (no cirrus self-shadowing, no shadows
  cast by cirrus, and cirrus does not move with parallax as the camera climbs). The temporal resolve can show slight
  softness on fast-moving cloud edges at 1/4 resolution. In a test rotating the camera
  2°/frame (≈ 120°/s at 60 fps) no smearing was visible at the high tier.
- **Rain**: streaks are lit per vertex, so a drop crossing a spot-cone edge is lit uniformly
  along its length. Splashes are sprites, not meshes, and do not appear on surfaces outside the
  90 m occlusion map. Lamp lighting uses the 8 lamps nearest the camera, not per drop. Rain
  density beyond the 26 m drop box comes only from the rain-thickened fog. Occlusion ignores objects flagged `atmosNoOcclude` (the sky), points,
  lines and sprites.
- **Wetness on vertical surfaces** is only a film; there are no running-water streaks or
  drips.
- **Astronomy** is low precision, good to about 1° for the sun. The moon has no orbital
  inclination and no eclipses.
- **`nightBoost` = 4000** is an artistic multiplier on moonlight and the night sky, so a
  moonlit scene is readable at a sane exposure. Physically it would be 1.
- **Stars** are procedural, not a catalogue.
- **First use of each quality tier compiles new shaders.** Tier switches and the first frames
  can hitch on shader compile (driver-dependent). Pre-warm by rendering a frame per tier at
  load time if that matters.
- Only `MeshStandardMaterial` and `MeshPhysicalMaterial` are patched for wetness and cloud
  shadows. Custom `ShaderMaterial`s must include the logic themselves (`OCCLUSION_GLSL` is
  exported).

## Demo URL parameters

These apply to `apps/demo/atmos.html`:

| parameter | values |
|---|---|
| `preset` | clearNoon, goldenHour, dusk, clearNight, overcast, rainyNight, storm |
| `time` | hours |
| `clouds` | `0` turns clouds off; any other value sets coverage |
| `rain`, `wet`, `puddles`, `ripples`, `fog`, `moon`, `speed` | numbers |
| `quality` | low, medium, high, ultra |
| `cam` | default, plaza, up, horizon, roof, wet, street, high, open, sky, under |
| `envmode` | `scene` or `sky` |
| `shadows` | `0` turns them off |
| `tone` | agx, aces, neutral |
| `off` | comma-separated list of feature names, plus `bloom` and `atmos` |

Every feature also has a GUI toggle, and all knobs are in the GUI.

## Files

| file | contents |
|---|---|
| `src/index.ts` | `Atmos` (API, astronomy/weather/exposure step, prepare orchestration, shared keys) |
| `src/sky.ts` | LUT passes, background sky, env capture, `SkyPMREM` |
| `src/glsl.ts` | atmosphere model and LUT parametrisations |
| `src/astro.ts` | sun/moon positions, CPU transmittance |
| `src/cloudsGlsl.ts`, `src/composite.ts` | cloud density, march, resolve, shafts, composite, cloud shadows |
| `src/rain.ts` | occlusion map, streaks, splashes |
| `src/wetness.ts` | material patch |
| `src/bloom.ts` | AtmosBloom |
| `src/noise.ts`, `src/noise.worker.ts`, `crate/src/lib.rs` | WASM noise bake |
| `src/params.ts` | tiers and presets |
| `src/gputimer.ts` | GPU timer queries |
| `src/pass.ts` | fullscreen pass helper |

## References

- S. Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique", EGSR 2020.
- S. Hillaire, "Physically Based Sky, Atmosphere and Cloud Rendering in Frostbite", SIGGRAPH 2016 course.
- A. Schneider, "The Real-time Volumetric Cloudscapes of Horizon Zero Dawn", SIGGRAPH 2015;
  "Nubis: Authoring Real-Time Volumetric Cloudscapes with the Decima Engine", SIGGRAPH 2017.
- M. Wrenninge et al., "Oz: The Great and Volumetric", SIGGRAPH 2013 talk (multiple-scattering octaves).
- S. Lagarde, "Water drop 2b – Dynamic rain and its effects" and "Water drop 3b – Physically based wet surfaces", 2013.
- J. Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare", SIGGRAPH 2014.
- B. Karis, "Real Shading in Unreal Engine 4", SIGGRAPH 2013 (prefiltered importance sampling).
- J. Jimenez, "Interleaved Gradient Noise", 2014.
