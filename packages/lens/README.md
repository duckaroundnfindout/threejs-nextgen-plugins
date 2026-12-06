# @threejs-nextgen/lens

Temporal anti-aliasing, **temporal upscaling** (TSR/FSR2-class, written for WebGL2), motion
vectors and a cheap camera stack (depth of field, motion blur, eye adaptation, grading, film)
for `NextGenPipeline`.

The point: render ~¼ of the pixels (50 % per axis) and get an image that is cleaner than native
without AA. Wires, fences, alpha-tested foliage and sub-pixel speculars stay continuous.

Demo: `apps/demo/lens.html` (split view, two zoom loupes, GPU timers; URL params listed at the top
of `apps/demo/src/lens/main.ts`, e.g. `?split=native,upscale`, `?mode=taa`, `?full=1` for
Lumina + Atmos + Lens, `?move=1` for a moving camera).

## Usage

```ts
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';
import { Atmos } from '@threejs-nextgen/atmos';
import { Lens } from '@threejs-nextgen/lens';

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx' });
const lumina = await Lumina.create(pipeline, { quality: 'high' });
const atmos = await Atmos.create(pipeline, scene, { preset: 'goldenHour' });
const lens = Lens.install(pipeline, {
  quality: 'performance',   // native | ultraQuality (0.77) | quality (0.667) | balanced (0.58) | performance (0.5)
  // targetFps: 144,        // optional: core dynamic resolution, bounded by the tier
});
lens.dof.enabled = true;            // autofocus on screen centre
lens.motionBlur.enabled = true;
lens.exposure.auto = false;         // Atmos already drives pipeline.exposure; use strength < 1 on top
lens.film.vignette = 0.3;
lens.grading.lut = createLookLut('tealOrange');   // or parseCubeLut(text)
// camera cut / teleport:
lens.reset();

renderer.setAnimationLoop(() => pipeline.render(scene, camera));
```

Install order does not matter: Lens re-checks the effect list whenever its length changes and
moves itself (see below).

## Effect order

```
[prepass] → prepare() hooks → main pass (jittered, internal res)
  → lumina            (internal res)
  → atmos.composite   (internal res: fog, clouds, rain)
  → lens              (upscaler: velocity → motion → DoF → temporal resolve → motion blur → RCAS)  internal → OUTPUT res
  → atmos.bloom       (output res)
  → lens.finish       (output res: auto exposure, white balance, contrast/saturation, lift/gamma/gain,
                       anamorphic streak, chromatic aberration, vignette, grain)
  → core output       (pipeline.exposure, tone mapping, pipeline.outputLut, sRGB, dither)
```

`lens` is placed right before the first effect whose name is in `lens.before`
(default `['atmos.bloom']`), `lens.finish` last. Everything scene-referred stays before Lens
(it gets anti-aliased and upscaled), everything that is a lens/sensor effect comes after it.

## How it works

**Jitter.** `Lens` implements core's `Effect.getJitter`: a Halton(2,3) sub-pixel offset; 8 phases
at native, `8 × upscale²` (32 at 50 %). Core applies it to the camera projection for the whole
frame (prepass, main pass, all effects) and restores it afterwards.

**Texture LOD bias.** A frame rendered at 50 % computes UV derivatives 2× too large, so every
texture samples one mip too blurry and alpha-tested cut-outs (chain-link fence, leaves) lose
coverage and vanish. Lens patches built-in materials (`onBeforeCompile`, chained) so
`texture2D(s, uv)` becomes `texture(s, uv, lensMipBias)`, with `lensMipBias = log2(renderScale)
+ taa.mipBias` (−0.5) while the main pass renders, reset to 0 right after it.

**Motion (internal res, 1 pass).** Reads core's shared velocity buffer (`ctx.velocityTexture`,
below), dilated (closest depth in 3×3) so silhouettes carry the foreground motion. The same pass
writes linear depth (kept for next frame) and a **history trust** value:
- *disocclusion*: the reprojected point is compared with last frame's linear depth (2×2,
  tolerance grows with local depth slope); something in front last frame → trust 0;
- *reactive overlays*: `chain input − ctx.sceneColor` is what was composited after the main pass
  (Atmos fog/clouds/rain). A 1-texel horizontal ridge of that difference that also continues
  vertically (≥ 2 of 4 vertical neighbours, at the same depth) is a streak (rain) → lower trust;
  a plugin can also publish an explicit mask as `ctx.shared.set('reactiveMask', texture)` (R = 0…1).
  Reactive pixels reduce history weight 90 %, disable locks/anti-flicker and are remembered for a
  few frames, so rain streaks do not smear. Large overlays (fog, clouds) are left alone.

**Motion vectors (core `pipeline.velocity`).** Lens declares `needsVelocity`; core then renders
a shared RGBA16F internal-res buffer after the main pass (xy = current − previous UV, unjittered;
z = previous linear depth; w = 1 where an object wrote). Camera motion is a fullscreen fill from
depth, skipped entirely while the camera has been still for 2 frames and nothing moves. Moving
objects get a proxy (shares geometry) drawn with a velocity shader that depth-tests itself
against the main depth: rigid meshes (previous `matrixWorld`), `InstancedMesh` (previous
`instanceMatrix`, copied only when its version changes), `SkinnedMesh` (previous bone texture per
`Skeleton`), and Horde crowds (previous instance record + previous pose from the WASM core, via a
`VelocityProvider`). Static objects cost nothing. Any effect can read it via `ctx.velocityTexture`.

**Temporal resolve / upscale (output res, 1 pass, MRT history + aux).**
- 3×3 input samples (tonemapped `c/(1+max c)`, YCoCg). Current estimate = Gaussian
  (Blackman-Harris approx.) weights in *output-pixel* units around this output pixel's centre,
  using the exact jittered sample positions; `taa.kernelSharpness` (default 2) narrows it.
  *Coverage* = the same kernel: how much this frame actually knows about this output pixel
  (≈1 at native, 0.01–1 when upscaling).
- History: Catmull-Rom (5 bilinear taps) at `uv − velocity`. Accumulated weight `W` stored in
  history alpha; blend `α = coverage / (W·trust + coverage)`, `W ≤ maxWeight` (lower while
  moving). This is what turns 32 jittered quarter-res frames into one full-res image.
- Rectification: variance clip (mean ± γσ ∩ min/max) in YCoCg, γ = 1 moving … 1.25 still;
  clip strength scaled by coverage (pixels the frame barely sees would otherwise be clipped
  every frame but never refreshed and random-walk to the box edges); tighter on glossy pixels
  while moving (G-buffer roughness: reflections do not follow the surface motion vector).
- **Locks** (thin-feature preservation, cf. FSR2): when the nearest sample is a 1-texel luma
  ridge (wire, fence slat, glint) the pixel locks that luma for `lockFrames`; the clip box stays
  open towards it, so phases where the jitter misses the wire don't erase it. A lock dies on
  disocclusion, fades with speed, and dies if its luma is missing from the neighbourhood for
  more than ~2×upscale consecutive frames (a wire comes back, a moved object never does).
- **Anti-flicker**: per-pixel EMA of luma *oscillation* around history (sign changes only, so
  real changes don't count) widens the box while still.
- NaN/Inf guard.

**Final (output res, 1 pass).** RCAS (FidelityFX robust contrast-adaptive sharpening) on the
tonemapped history (never fed back), strength `min(1, sharpness + upscaleSharpening·(out/in − 1))`,
inverse tonemap, optional motion blur.

**Depth of field (before the resolve).** Thin-lens CoC from depth (`f²/N`, focal length from
FOV + 24 mm sensor unless set), GPU-only autofocus (1×1 ping-pong, no readback), half-internal-res
prefilter + single-pass scatter-as-gather (golden-angle spiral, Gustafsson 2018) rotated per frame,
composited at internal res with a full-res CoC. Running it *before* TAA means the resolve
denoises the bokeh sampling and anti-aliases CoC edges (UE does the same).

**Motion blur.** McGuire et al. 2012 reconstruction, simplified: 16-texel tile max + 3×3
neighbour max, then a depth-aware gather along the neighbour-max velocity in the final pass.
`referenceFps` (default 60) keeps the blur length constant regardless of the real frame rate.

**Finish.** GPU eye adaptation (64×64 log-luminance with centre weighting → 8×8 → 1×1, asymmetric
adaptation, EV clamp, `strength` blends with whatever already drives `pipeline.exposure`),
Unity-style white balance (LMS), contrast/saturation in log space, HDR lift/gamma/gain,
anamorphic streak (threshold, 1/4-height horizontal blur chain), lateral CA, vignette, grain.
LUTs go to core's new `pipeline.outputLut` (applied after tone mapping, display space).

## Quality tiers and dynamic resolution

`lens.quality` sets `pipeline.renderScale`. With `targetFps` (or `lens.setTargetFps(fps)`), core's
dynamic resolution runs inside `[max(0.34, 0.6·tier), tier]`. History lives at output resolution,
so internal-resolution changes do not pop: the jitter phase count follows the ratio, the
disocclusion test is skipped for the one frame whose previous depth was resized away.

`Lens` implements core's `QualityScalable`: `pipeline.autoQuality({ targetFps })` (or
`pipeline.setQualityTier(tier)`) calls `lens.setQualityTier(tier)` with `LENS_TIERS`: potato
and low enable `taa.lowQuality` (bilinear history fetch instead of 5-tap Catmull-Rom) and drop the
streak; DoF samples 16/28/40/56/72 and motion-blur samples 4/6/8/10/12 from potato to ultra. The
governor drives render scale first, then tiers.

**Potato image quality.** The lens demo has a `mode=ssaa` reference (render scale 2, box
downsample). The test used camera 0 (power lines and fence), a static view, 1280×720, and six
frames per mode. Scores are PSNR against SSAA, over all pixels and over edge pixels (the 10 % of
pixels with the highest gradient). Shimmer is the mean absolute frame-to-frame change on edge
pixels.

| mode | PSNR all / edges | shimmer (edges) |
|---|---|---|
| native, no AA | 26.3 / 16.8 dB | 0 (aliased, crawls when moving) |
| 50 % bilinear | 23.6 / 14.6 dB | 0 |
| potato, 50 %, before | 28.3 / 19.1 dB | 6.6 / 255 |
| **potato, 50 %, now** | 28.2 / 19.1 dB | **5.25 / 255** |
| high, 90 % | 30.4 / 21.0 dB | 3.5 / 255 |

`lowQuality` used to drop the thin-feature locks and anti-flicker as well. Without them, power
lines broke into dashes at 50 %. Both are ALU work on samples the shader has already fetched, so
`lowQuality` now keeps them. On the Radeon 610M iGPU (960×540 → 1080p) this costs +0.43 ms
(TAA 5.12 → 5.56 ms). Crops: `shots/pq/lens-potato-crops.png` (SSAA, native, bilinear / potato
before, potato now, high).

## Sharpness (measured against a 2×2 SSAA reference, showcase hero shot)

DoG (1–2 px band) energy relative to the reference; before → after this revision
(kernel 0.7× coverage / RCAS 0.25 → `kernelSharpness` 2 / RCAS 0.6 + upscale term):
native 0.98 → 1.00×, ultraQuality (77 %) 0.95 → 1.00×, quality (67 %) 0.93 → 0.99×; no-Lens
(aliased) 1.04×. Laplacian energy native 0.86 → 0.95×. Cost: a frame-to-frame luma flicker metric
on a still camera rose from ~0.005 to ~0.009 (noisy measurement); lower `kernelSharpness` /
`sharpness` if that matters more than detail. Reactive-flagged pixels in heavy rain fell
16.7 % → 8.3 % (fewer false positives on edges) and rain no longer leaves trails.

## Numbers (RTX 4090, 1920×1080 output, GPU timer queries)

The GPU was shared with other agents during measurement (100 % utilisation from other
processes), so frame totals are noisy; per-pass numbers are stable EMAs.

| pass | native TAA (1920×1080 in) | 50 % upscale (960×540 in) |
|---|---|---|
| velocity (20 moving objects) | 0.008 ms | 0.010 ms |
| motion | 0.025 ms | 0.009 ms |
| temporal resolve | 0.051 ms | 0.050 ms |
| final (RCAS) | 0.015 ms | 0.014 ms |
| **TAA + upscale total** | **0.10 ms** | **0.08 ms** |
| DoF | | 0.040 ms |
| motion blur (tiles + gather) | | 0.074 ms (+0.04 in final) |
| finish (AE + grade + streak + CA + vignette + grain) | | 0.058 ms |
| **full camera stack** | | **0.17 ms** |

Whole frame (Lens demo with Lumina + Atmos golden hour, `?full=1`): native, no Lens
2.6–3.2 ms GPU / 350–470 fps; Lens 50 % upscale 1.57–1.61 ms GPU / 640–660 fps. On the light
demo scene alone (0.17 ms frames) upscaling saves nothing: Lens pays off when the scene and the
screen-space effects (Lumina, Atmos) are the cost, which is the real case.

No per-frame allocations in Lens's hot paths (targets resize only on change; proxies and the
first-sight record of an object allocate once).

## Motion vector coverage (honest)

| content | vectors |
|---|---|
| static geometry, camera motion | exact (depth reprojection) |
| rigid `Mesh` whose `matrixWorld` moved | per-object |
| `InstancedMesh` per-instance motion | per-instance (previous `instanceMatrix`) |
| `SkinnedMesh` bone animation | per-vertex (previous bone matrices) |
| Horde crowds (instanced + GPU skinning) | per-vertex (previous record + previous pose) |
| morph targets, vertex-shader wind (foliage) | camera only |
| `BatchedMesh` (Strata) | camera only (Strata is static world geometry, so this is correct) |
| custom `ShaderMaterial` / `RawShaderMaterial` | camera only unless `userData.nextgenVelocity` is `true` or a `VelocityProvider` |
| transparent / non-depth-writing | velocity of what is behind them |

Opt an object out with `userData.nextgenVelocity = false` (legacy `lensVelocity = false` still
works). `lens.debugView = 'velocity' | 'reactive' | 'trust'` (demo: `?lensdebug=velocity`)
shows the buffers.

## Knobs

`lens.taa`: `enabled, sharpness (0.6), upscaleSharpening (0.8), kernelSharpness (2), lowQuality,
maxWeight, clipGamma, antiFlicker, specularClip, reactive, disocclusion, objectMotion (forwards to
pipeline.velocity.objectMotion), phases, lockThreshold, lockFrames, mipBias`. `lens.debugView`,
`lens.setQualityTier(tier)`, `lens.qualityTier`.
`lens.dof`: `enabled, autofocus, focusPoint, focusDistance, focusSpeed, fStop, focalLength,
sensorHeight, maxRadius, samples`. `lens.motionBlur`: `enabled, shutter, referenceFps, samples,
maxRadius`. `lens.exposure`: `auto, strength, compensation, minEv, maxEv, speedUp, speedDown,
centerWeight, key`. `lens.grading`: `temperature, tint, contrast, saturation, lift, gamma, gain,
lut, lutIntensity`. `lens.film`: `chromaticAberration, vignette, vignetteRoundness, grain,
grainSize, streak, streakThreshold, streakTint`. `lens.enabled`, `lens.quality`,
`lens.setTargetFps()`, `lens.reset()`, `lens.stats` (internal/output size, phases, moving objects,
per-pass GPU ms), `lens.timer`.

## Limitations / known artifacts

- At 50 % the image is slightly softer than native TAA on high-frequency texture (grass, leaf
  cards) and very thin wires look a little beaded at 4× zoom. `quality`/`ultraQuality` tiers
  close most of the gap.
- Disocclusion falls back to the current frame's reconstruction, which at 50 % is close to a
  nearest-sample upscale for a few frames (blocky edges right behind fast movers).
- Locks can leave a short (≤ ~4 frames) trail behind thin objects moving over a static
  background whose old position was not rasterised in the previous frame.
- Transparent objects drawn in the main pass get the velocity of what is behind them; only
  *thin* overlays composited after the main pass are detected as reactive.
- Motion blur and DoF assume a perspective camera. The lens CoC model ignores focus breathing.
- The mip-bias patch only covers built-in materials; custom shaders can declare
  `uniform float lensMipBias;` and use it.
- `lens.exposure.auto` on top of Atmos's analytic exposure should use `strength < 1`.
- GPU timers: queries cannot nest. Lens never starts a query while one is open. Core's
  governor timer (`GpuFrameTimer`) multiplexes around other TIME_ELAPSED queries, so plugin
  profilers keep working while `autoQuality` runs (lightly tested with Lumina/Atmos profilers).
- Alpha-tested foliage swaying in a vertex shader has camera-only vectors and relies on clipping.
