# threejs-nextgen-plugins

Rendering plugins for three.js that bring virtualized geometry, real-time global illumination,
weather and large crowds to the browser. They run on plain `WebGLRenderer` (WebGL2, three r187),
are written in TypeScript, and do their heavy CPU work in Rust compiled to WebAssembly (SIMD).

**[Live demos](https://duckaroundnfindout.github.io/threejs-nextgen-plugins/)** · **[llms.txt](llms.txt)** (setup facts and API summary for AI coding agents)

![Midnight Meet](docs/media/showcase.png)

| plugin | what it does | measured (RTX 4090, 1080p unless noted) |
|---|---|---|
| [**Strata**](packages/strata) | Virtualized micro-polygon geometry. Meshes are built into a cluster DAG; a crack-free cut is selected per frame in WASM and drawn through multi-draw. | 1.60 billion source triangles drawn as 6–8 M, 4.2–5.6 ms per frame including shadows |
| [**Lumina**](packages/lumina) | Global illumination, ambient occlusion, soft shadows and reflections from a WASM-built voxel distance field plus screen-space tracing. | about 2.7 ms on the high tier with 131 shadowed local lights |
| [**Atmos**](packages/atmos) | Physically based sky, volumetric clouds, fog, rain, wet surfaces with puddles, time of day, bloom. | about 0.2 ms per frame with everything on |
| [**Horde**](packages/horde) | Crowds: instanced GPU skinning from baked animation textures, with steering, avoidance, culling and LOD in WASM. | 50,000 animated agents; simulation + culling about 3.5 ms per frame at 120 Hz |
| [**Lens**](packages/lens) | Temporal anti-aliasing, temporal upscaling from a lower internal resolution, depth of field, motion blur, colour grading. | upscale 0.1–0.15 ms; with Lumina + Atmos, rendering at 50 % cut the frame from about 3 ms to about 1.6 ms |
| [**Patina**](packages/patina) | Procedural weathered PBR surfaces baked in WASM (asphalt, concrete, brick, metal and more), mapped without UVs or visible tiling, plus decals and car paint. | about 0.1 ms extra for a full-screen surface |
| [**Verdant**](packages/verdant) | Terrain, grass and forests: eroded heightfields generated in WASM, crack-free terrain LOD, wind-blown grass, impostor trees. | about 1.0 ms in the Highland demo; 831 fps on the potato tier |
| [**core**](packages/core) | The shared pipeline the plugins plug into: HDR scene pass with a thin G-buffer, effect chain, shared motion vectors, automatic quality tiers (`pipeline.autoQuality()`), tone mapping. | |

Each plugin works on its own and has an on/off switch, so you can adopt one without the others.
Each package README covers the algorithm, the full API, the measured numbers and the known
limitations.

## Install

The packages are not on npm yet. Clone the repository (or add it as a git submodule) and include
its `packages/*` in your pnpm workspace:

```yaml
# pnpm-workspace.yaml
packages: ['vendor/threejs-nextgen-plugins/packages/*', '.']
```

```jsonc
// package.json
"dependencies": { "@threejs-nextgen/core": "workspace:*", "@threejs-nextgen/lumina": "workspace:*" }
```

Requirements: three 0.180 or newer with `WebGLRenderer` (WebGL2), and a bundler that compiles
TypeScript and supports ES module workers (Vite works; set `worker: { format: 'es' }`). The built
`.wasm` files are committed, so Rust is only needed to rebuild them.

## Quick start

```ts
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';
import { Atmos } from '@threejs-nextgen/atmos';
import { Strata } from '@threejs-nextgen/strata';
import { Lens } from '@threejs-nextgen/lens';
import { Patina } from '@threejs-nextgen/patina';

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', targetFps: 120 });

const lumina = await Lumina.create(pipeline, { quality: 'high' });
const atmos = await Atmos.create(pipeline, scene, { preset: 'rainyNight' });
lumina.sun = atmos.sunLight;
const lens = Lens.install(pipeline, { quality: 'quality' });   // TAA + upscaling
const patina = pipeline.addEffect(new Patina());
ground.material = patina.surface('asphalt', { projection: 'top', wear: 0.7 });

const strata = await Strata.create();
await strata.virtualize(gltf.scene);       // dense meshes become virtualized in place

renderer.setAnimationLoop(() => {
  strata.update(camera, renderer);
  pipeline.render(scene, camera);
});
```

Rules that matter:

- Render with `pipeline.render(scene, camera)`, not `renderer.render`.
- Create Lumina before Atmos, so fog, clouds and rain are composited over the lit image.
- Call `strata.update(camera, renderer)` and `horde.update(dt, camera)` every frame.
- Switch a plugin off with its own `enabled` flag.

[`apps/demo/src/showcase/main.ts`](apps/demo/src/showcase/main.ts) is a complete integration of
every plugin.

## For AI coding agents

[`llms.txt`](llms.txt) is the short, accurate entry point: install facts, a full setup snippet,
the essential API of each plugin, and the common mistakes. It is also served at the root of the
demo site. Agents changing this repository should read
[`CONTRIBUTING-AGENTS.md`](CONTRIBUTING-AGENTS.md).

## Demos

```sh
pnpm install
pnpm dev            # open the printed URL
```

| page | shows |
|---|---|
| `showcase.html` | **Midnight Meet**: a rainy night car meet using every plugin, with a toggle for each |
| `canyon.html` | **Canyon Run**: a playable 2.5 km desert canyon drive over 334 million triangles of virtualized rock |
| `verdant.html` | **Highland**: generated alpine terrain, grass and forest, down to a potato tier |
| `strata.html` | a 1.6-billion-triangle sculpture park, with a brute-force A/B switch |
| `lumina.html` | GI, AO, shadows and reflections with debug views |
| `atmos.html` | time of day, weather presets, clouds, rain and puddles |
| `horde.html` | up to 50,000 animated agents |
| `lens.html` | native vs TAA vs upscaled-from-50 %, with a zoom loupe |
| `patina.html` | a street-corner material gallery with a wear slider and decals |

| | |
|---|---|
| ![Canyon Run](docs/media/canyon.png) | ![Highland](docs/media/verdant.png) |
| ![Strata](docs/media/strata.png) | ![Lumina](docs/media/lumina.png) |
| ![Horde](docs/media/horde.png) | ![Patina](docs/media/patina.png) |

### Canyon Run controls

| | keyboard | gamepad |
|---|---|---|
| drive | WASD or arrows | RT / LT, left stick |
| handbrake / boost | Space / Shift | A or RB / X or B |
| reset / camera | R / C | Y / LB |
| autopilot / sound / hide UI | Tab / M / H | Start |
| toggle plugins / compare | 1–5 / hold B | |

On touch screens, drag on the left to steer and use the buttons on the right. Add `?drive=0` to watch
it drive itself.

## How it fits together

- **One scene pass.** `NextGenPipeline` renders the scene once into an HDR target with two extra
  attachments (view normal + roughness, albedo + metalness). Built-in materials are patched
  automatically; there is no separate deferred renderer and your materials keep working.
- **Effects** implement a small `Effect` interface and are chained after the scene pass.
- **A shared blackboard** (`ctx.shared`) carries sun direction, sky colour, wetness and similar
  values between plugins, so Atmos can drive Lumina's lighting without either importing the other.
- **WASM is the compute shader.** WebGL2 has no compute, so distance fields, cluster-cut
  selection, crowd simulation and noise baking run in Rust/WASM, in workers where possible.
  The modules are raw `wasm32-unknown-unknown` with no bindgen layer, and are small (the largest, Patina, is about 263 KiB).

## Limitations

These are stated in more detail in each package README.

- WebGL2 only for now; there is no WebGPU path.
- Strata has no occlusion culling, streaming or skinned-mesh support, and its cut selection runs
  on the main thread.
- Lumina supports up to 256 local lights per frame. Objects thinner than a voxel get only short
  screen-space shadows from them. Moving objects need analytic occluders to cast shadows.
- Lens has camera-only motion vectors for morph targets and custom vertex animation (including
  Verdant's wind), so those can smear.
- Verdant's terrain is not in Lumina's voxel volume, its trees are card conifers only, and its
  quality tier is fixed at creation.
- The automatic quality tiers were tested on one desktop GPU, one integrated GPU (Radeon 610M)
  and an emulated slow GPU. Phones have not been tested, and render-scale changes can hitch for a
  frame or two.
- Lumina's analytic occluders get expensive when hundreds are in view at once.
- Patina's glass has no refraction, and its grass and gravel look weak at grazing angles.
- Atmos has a single cloud layer, and its light shafts are screen-space.
- Performance figures were taken in headless Chrome on one desktop GPU. Mobile GPUs have not been tested.

## Building

```sh
pnpm typecheck
pnpm build:wasm     # needs Rust with the wasm32-unknown-unknown target; built .wasm files are committed
pnpm build          # static demo site
```

The demo cars, props and people are original, unbadged models generated by the scripts in
`tools/blender`.
Third-party demo assets and their licences are listed in
[`apps/demo/public/ASSETS.md`](apps/demo/public/ASSETS.md).

## Licence

MIT
