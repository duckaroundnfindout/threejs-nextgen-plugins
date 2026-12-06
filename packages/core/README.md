# @threejs-nextgen/core

The shared pipeline every plugin plugs into: `NextGenPipeline` (HDR scene pass + thin G-buffer,
effect chain, shared motion vectors, tone mapping) and the automatic quality governor. The
architecture is described in the [root README](../../README.md#how-it-fits-together); this file
covers quality tiers.

## Quality tiers and `autoQuality`

```ts
const gov = pipeline.autoQuality({ targetFps: 60 });   // after the plugins are installed
```

1. **Start.** `detectGpuTier` classifies the GPU (renderer string + a ~10-30 ms fragment
   benchmark) as `potato | low | medium | high | ultra`, and every `QualityScalable` gets that tier
   (effects with `setQualityTier`, plus objects passed to `pipeline.registerScalable`, such as Horde).
2. **Every frame.** The governor reads GPU frame time (timer queries) and the frame interval. It
   moves `pipeline.renderScale` first, in 0.05 steps within `[0.5, 1]` with an upscaler such as
   Lens or `[0.7, 1]` without one. It changes tier only when the scale is at its limit. Down and
   up thresholds are separate, a change must be sustained, every change is followed by a settle
   period, and an up-step that has to be undone blocks further up-steps for exponentially longer.
3. **Not GPU-bound.** When frames are missed while the GPU is under 75 % of the budget, the
   bottleneck is the CPU or another GPU client. Cutting GPU quality would not help, so the governor
   holds; `gov.stats.bound` is `'cpu'` while this happens.

`pipeline.setQualityTier(tier)` applies a fixed tier instead, and `tierRenderScale(tier, upscaler)`
returns the scale the governor would start that tier at. Core's own potato behaviour stores HDR
colour as R11G11B10F.

## Testing on a slow GPU you do not have

`SlowGpuEffect` (debug) makes a fast GPU behave like a slower one. Each frame it burns a
calibrated amount of fragment work: `ms` at render scale 1 on the `high` tier, scaled by the
internal pixel count and by a per-tier factor (`tierCost`, potato 0.45 to ultra 1.2), so both
resolution and tier changes help as they would on real hardware. The burn time is corrected from
timer queries, and the burn is split into draws of 4 ms or less so GPU watchdogs are not triggered.
With `sync` (default on) the effect paces the CPU to the GPU the way a presenting browser does.
Headless Chrome otherwise lets rAF run far ahead of a busy GPU and then stalls for seconds.

```ts
pipeline.addEffect(new SlowGpuEffect(renderer, { ms: 25 }));
```

The demo pages expose it as `?slowgpu=25`, through `apps/demo/src/shared/quality.ts`:

```sh
node scripts/shot.mjs horde --vsync --trace --wait 40000 --query "slowgpu=25"   # governor trace
node scripts/shot.mjs horde --gpu igpu --trace --wait 30000                    # integrated GPU
node scripts/shot.mjs lens --gpu swiftshader                                   # software WebGL
```

`--vsync` keeps Chrome's 60 Hz frame clock, which you need when testing the governor. `--gpu igpu`
runs Chrome on Mesa's EGL with `DRI_PRIME=1`, which selects the integrated GPU on a hybrid
machine. `--trace` prints `window.__qtrace`: every governor action, a sample every 2 s, and the
worst frame interval within 1.5 s of each tier change. With `qtrace=2` it also prints a
screen-luminance trace around each tier change, to catch flashes.
