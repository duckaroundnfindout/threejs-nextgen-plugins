# @threejs-nextgen/horde

Large animated crowds for three.js, plus GPU instancing. You load a glTF character, bake its animations
into a texture, and spawn tens of thousands of agents. A Rust/WASM (SIMD) simulation steers, animates,
culls and LODs them. Each agent costs a few bytes per frame on the GPU and well under a microsecond of CPU
per update.

```ts
import { Horde } from '@threejs-nextgen/horde';

const horde = await Horde.create({ renderer });
const robot = await horde.createArchetype(gltf, {            // any glTF with skinned / bone-parented meshes
  height: 1.75, lods: 4,
  actions: [{ clip: 'Wave' }, { clip: 'Dance', loop: true, min: 4, max: 10 }],
});
const crowd = horde.createCrowd([robot], { capacity: 50_000, bounds: { minX: -150, minZ: -150, maxX: 150, maxZ: 150 } });
scene.add(crowd.object3d);

crowd.addObstacle({ type: 'circle', x: 0, z: 0, radius: 9 });
crowd.rebuildNavigation();
crowd.addFlowGoal({ x: 120, z: 40 });                           // shared flow field ("commuters")
crowd.addPointOfInterest({ position: { x: 0, z: -90 }, halfExtents: { x: 15, z: 7 }, ring: 16, capacity: 4000 });

for (let i = 0; i < 20_000; i++)
  crowd.spawn({ position: { x: rand(), z: rand() }, tint: palette[i % 8], behavior: i % 2 ? 'flow' : 'poi' });
const id = crowd.spawn({ position: { x: 3, z: 4 } });
crowd.setGoal(id, { x: 40, z: 10 });
crowd.play(id, 'Wave', { fade: 0.2 });

// per frame
horde.update(dt, camera);                 // simulate (fixed step, staggered), cull, LOD, upload
renderer.render(scene, camera);           // or pipeline.render(scene, camera)
const hit = horde.pick(ndc, camera);      // { crowd, id } | null
```

Demo: `apps/demo/horde.html` (`src/horde/main.ts`). URL parameters: `count=50000`, `cam=mid|street|stage|far|top|truck`,
`debug=lod`, `freeze=1`, `mode=naive&naive=300`, `sim=0`, `anim=0`, `shadows=0`, `pipeline=0`, `simlod=0`,
`prepass=1`, `fox=0`, `grass=N`, `trees=N`, `lodscale=1`, `pick=1`, `test=lineup|orient|xfade`.
`await __horde.bench(5)` in the console prints averaged timings.

## How it works

### 1. Baking (`bakeCharacter`, `HordeArchetype`)
- Every clip is sampled with an `AnimationMixer` at 30 fps (`fps` option). The joint matrices go into
  an RGBA32F `DataTexture`:
  - **one row per frame**, **3 texels per joint** (a 3×4 affine matrix);
  - each clip also stores its end pose as an extra row.
  - The shader interpolates between frames with *hardware bilinear filtering* (1 fetch per texel,
    not 2). Half-float is the fallback when `OES_texture_float_linear` is missing.
    `stats.halfFloatError` reports the error that fallback would cause. For RobotExpressive it is 7 cm at the feet, so float is the default.
- Multi-mesh characters are supported:
  - Skinned meshes keep their skin.
  - Meshes parented to bones (RobotExpressive's head and hands, for example) become rigid "skinned"
    vertices bound to their animated ancestor.
  - Parts are merged per material. Material colours become a per-vertex colour, so the whole robot is
    **one draw call per LOD**.
  - `tint: 'auto'` marks the saturated / textured materials as tintable.
- The character is normalised to `height`, placed with its feet on y = 0 and rotated (`rotateY`) to face +Z.
- Ground speeds for walk and run are **estimated from the planted foot**. The simulation scales the
  playback rate by `speed / clipSpeed` so the feet do not skate.

### 2. Rendering (`patchHordeMaterial`)
- One `InstancedInterleavedBuffer` per (archetype, LOD) holds 32 bytes per visible agent:
  `x, y, z, yaw | rowA, rowB, blend(10 bits) + flags, tint565 + scale`.
  - The buffer is a **view straight into WASM memory**. Culling writes the compacted records, and
    upload is a single `bufferSubData` covering only the visible range.
- The material patch is an `onBeforeCompile` injection into **ordinary three materials**: Standard,
  Physical, Lambert and so on. PBR, fog, shadows and the NextGen G-buffer keep working.
  - It *wraps* any previous `onBeforeCompile` and extends `customProgramCacheKey`. Patches that other
    plugins apply later (Atmos wetness, the core G-buffer) chain on top.
  - The vertex shader blends pose A and pose B, which gives **cross-fades** with 6 texel fetches per joint
    influence and an early-out on zero weights.
  - It also decodes tint (luma-preserving recolour of tintable texels), scale, LOD debug colour and highlight.
- Depth materials for the shadow map (`customDepthMaterial`, `customDistanceMaterial`) and for the core
  prepass (`userData.nextgenDepthMaterial`) use the same patch.
- `castShadow` is per LOD. By default the coarsest LOD does not cast shadows.

### 3. Simulation + culling (Rust → `wasm/horde.wasm`, `simd128`, 162 KiB)
- Agent state is SoA in WASM memory. Despawn is a swap-remove, and IDs stay stable.
- **Steering**:
  - Behaviours: `idle`, `wander`, `goal` (seek/arrive), `flow` (shared Dijkstra flow fields to a few
    goals) and `poi`. A POI is a circle or ellipse ring with a capacity; agents gather on it, face it,
    perform idle actions (wave, dance…) and eventually leave for another POI.
  - Local avoidance runs on a counting-sort spatial hash and combines four parts:
    separation inside personal space; predictive time-to-collision avoidance with a keep-right bias;
    braking when following slower agents; and Jacobi positional de-penetration (2 sweeps near the camera, 1 far away).
  - Neighbour loops run 4 lanes at a time over contiguous sorted runs (SIMD).
  - Obstacles (circles and oriented boxes) are a hard SDF constraint. Agents are also projected back inside the bounds.
- **Animation state machine**:
  - Idle, walk and run with hysteresis, speed-matched playback rate, and phase-synchronised
    walk↔run blends.
  - One-shot and looped actions with durations, smoothstep cross-fades, and look-at on idle.
- **Fixed timestep, staggered**: with `simRate` 24 Hz and `substeps` 8, each sub-tick updates 1/8 of
  the crowd. Every agent still runs at 24 Hz, but each frame pays only for a slice.
  - Rendering interpolates positions and yaw per agent, which also covers the sim-LOD rates below.
  - `stepBudgetMs` (2.5 ms) caps simulation work per frame. A backlog left by a hitch is dropped
    instead of caught up.
- **Simulation LOD**: agents beyond `simLodNear` update at 1/2 rate and beyond `simLodFar` at 1/4.
  Agents outside the view (shadow-extended frustum) update at `1/simLodHidden`.
- **Culling**:
  - The frustum test runs 4 agents at a time and is **extruded along the sun direction**
    (`shadowLength`), so off-screen agents whose shadows reach the view still cast them.
  - It is followed by a max-distance test and distance LOD with hysteresis (`lodHysteresis`, `lodScale`).
  - Survivors are compacted straight into the per-LOD instance buffers. A parallel buffer
    (`crowd_prev_out`) receives each survivor's *previous* record (last cull's interpolated
    transform and animation state, or the current one if it was not drawn last cull / was
    teleported), in the same compacted order, for motion vectors.
- **Picking**: ray against vertical capsules at interpolated positions.

### 4. Automatic LODs (`simplifyGeometry`, Rust quadric simplifier)
- The simplifier uses quadric edge collapse (half-edge collapse, so attributes are never interpolated).
  - It welds by position plus skin key and maps wedges across UV seams. Seam corners are locked.
  - Borders get boundary quadrics. Collapses are rejected if they break the link condition or flip triangles.
  - Collapses that would cross joint-influence boundaries are penalised.
- In JS, components that are tiny for the target LOD are dropped (bolts, rivets), normal seams are
  ignored, and normals are regenerated with a crease angle.
- Error metrics use rest-pose positions in bake space.
- RobotExpressive goes from **3237 to 1293, 453 and 160** triangles; Fox goes from **576 to 230 and 122**.
  - Baking plus simplifying both characters takes about 70 ms at startup.

### 4b. Motion vectors
Each crowd mesh carries a core `VelocityProvider` (`userData.nextgenVelocity`) whose vertex shader
(`SKIN_VELOCITY_VERT`) skins the vertex twice: current record + pose, previous record + pose. With
Lens (or any effect with `needsVelocity`) every walking agent therefore gets exact per-vertex
vectors, including limb motion; previously crowds had camera-only vectors and left short trails
under TAA. The previous-record range is uploaded only on frames the velocity buffer actually draws
the crowd (32 bytes per visible agent). Disable with `crowd.motionVectors = false`. The velocity
draw skins every agent again, which matters on weak GPUs. On a Radeon 610M iGPU with Lens, at the
medium tier at 1280×720, it cost +12.5 ms for all LODs, +5 ms for LOD0-2 and +1 ms for LOD0-1.
`crowd.motionVectorLods` limits it to near LODs; the tiers use 2/2/3/4/4 from potato to ultra.
Distant agents are a few pixels tall, and Lens's clamp handles them without vectors. Before this,
potato turned crowd motion vectors off entirely, so near agents smeared under TAA.

### 5. `HordeInstances` (static props / foliage)
- `horde.createInstances(geometry, material, { capacity, lods, lodDistances, maxDistance, wind, castShadow })`
  creates an instance set. Add instances with `add({ position, yaw, scale, tint, phase })`.
- It uses the same WASM frustum, LOD and compaction path. **Culling is skipped while the view and
  settings are unchanged.**
- Wind sway is computed in the vertex shader (height-weighted, per-instance phase).
- The demo uses it for 2.5k trees (3 automatic LODs) and 60k grass tufts.

## API reference (short)
| | |
|---|---|
| `Horde.create({ renderer?, wasmUrl?, pipeline? })` | loads the shared WASM instance (one per page); `pipeline` registers the Horde with `pipeline.registerScalable` so `autoQuality` / `setQualityTier` reach it |
| `horde.setQualityTier(tier)`, `horde.qualityTier`, `HORDE_TIERS` | potato/low/medium/high/ultra: `lodScale` ×0.45/0.65/0.85/1/1.25, `shadowLength` ×0/0.5/1/1/1, `motionVectorLods` 2/2/3/4/4, `simLod` (reduced-rate simulation distances) ×0.5/0.75/1/1/1, `shadowLods` 4 everywhere. Tiers apply on top of the values found when the first tier is applied, and also to crowds and instances created later. Set crowd params **before** `pipeline.autoQuality()` / `setQualityTier()`. |
| `crowd.motionVectors`, `crowd.motionVectorLods` | default `true` / 4; per-vertex motion vectors through core's velocity buffer, only for LODs below `motionVectorLods` |
| `crowd.shadowLods` | default 4; only LODs below it cast shadows. Tiers leave it at 4: at potato it saved under 1 ms on the iGPU, and dropping LOD3 casters made the overall image visibly brighter (+8/255 mean luma) at the moment the tier changed |
| `horde.createArchetype(gltf, opts)` | opts: `height`, `clips`, `fps`, `rotateY`, `tint`, `lods` (1–4), `lodLevels`, `lodDistances`, `castShadow`, `locomotion {idle, walk, run, walkSpeed, runSpeed}`, `actions [{clip, loop, min, max, weight}]`, `radius`, `precision`, `material(m, part)` hook |
| `horde.createCrowd(archetypes, { capacity, bounds, cellSize, flowCellSize, simRate, substeps })` | up to 8 archetypes per crowd |
| `crowd.spawn({ position, heading, tint, scale, archetype, speed, radius, behavior })` → id | `despawn`, `teleport`, `warpToGoal`, `setBehavior`, `setGoal(id, p, flowField?)`, `play(id, clip, {fade, loop, rate, duration})`, `stop`, `lookAt`, `setTint`, `setHighlight`, `setSpeed`, `getPosition`, `getBehavior`, `archetypeOf` |
| environment | `addObstacle`, `clearObstacles`, `rebuildNavigation(inflate)`, `addFlowGoal(p, radius, shared)`, `addPointOfInterest({position, radius \| halfExtents, angle, ring, capacity, weight})`, `setPointOfInterestEnabled`, `pointOfInterestCount` |
| switches | `crowd.enabled`, `simulate`, `animate`, `timeScale`, `simRate`, `substeps`, `stepBudgetMs`, `refreshLods()` |
| `crowd.params.*` (live, in WASM) | `separation, avoidance, horizon, maxAccel, turnRate, personalSpace, projection, projectionIterations, obstacleStrength, sideBias, arriveRadius, stuckTime, actionRate, leaveProbability, watchMin/Max, wanderRadius, restProbability/Min/Max, simLodNear/Far/Hidden, lodHysteresis, lodScale, maxDistance, frustum, shadowLength, shadowX/Y/Z, fade, idleSpeed, animRate` |
| `horde.update(dt, camera, { cullCamera? })` | `horde.stats`: agents, visible, lod[4], simulated, simMs, cullMs, uploadMs, triangles, props, propsVisible |
| `horde.pick(ray)` / `horde.pick(ndc, camera)` | → `{ crowd, id }` |
| `horde.debugView = 'lod'` | LOD colour view |

## Integration with the other plugins
- **Lens / core velocity**: crowds write exact motion vectors (see 4b). `HordeInstances` wind sway is
  not tracked (camera-only vectors for swaying foliage).
- **NextGenPipeline**: works out of the box. The pipeline's G-buffer patch chains on top of the Horde patch.
  - Each crowd mesh sets `userData.nextgenDepthMaterial`, so depth-prepass effects (SSAO, Lumina) see
    skinned, instanced, animated depth. Tested with a forced prepass (`?prepass=1`).
- **Lumina**: crowd meshes set `userData.luminaIgnore = true`, because dynamic skinned instances
  shouldn't be voxelised. If you want crowds to occlude or bounce light coarsely, put a static
  stand-in such as a low box over a dense POI into the scene with `userData.luminaProxyGeometry`, or
  remove `luminaIgnore` from the LOD3 meshes (`crowd.object3d.children`).
- **Atmos wetness / other material patches**: patch `archetype.parts[i].material` (or use the
  `material` hook in `createArchetype`) *after* Horde. Horde's patch wraps the existing
  `onBeforeCompile`, and later patches wrap Horde's, so they compose. Shadow and prepass materials do
  not need it.
- **Lines through the pipeline**: the core pipeline only auto-patches *mesh* materials for its MRT. The
  demo calls `patchMaterialForGBuffer(cameraHelper.material)`. Without that call, a `CameraHelper`
  produces `GL_INVALID_OPERATION: missing fragment shader outputs`.

## Performance

Measured in the demo plaza with shadows on, NextGenPipeline on, and 2.5k trees plus 60k grass props, mid
camera. Headless Chromium on an RTX 4090 (ANGLE/GL), on a shared machine with other GPU jobs running,
so frame rates vary ±30%. Sim and cull times are main-thread CPU, averaged over 5 s.

| agents | fps (uncapped) | visible | sim ms/frame | cull ms/frame | sim cost (ms per second of wall time) |
|---|---|---|---|---|---|
| 1 000 | ~1 570 | 400 | 0.01 | 0.30 (incl. props) | 13 |
| 10 000 | ~1 120 | 4 200 | 0.08 | 0.46 | 88 |
| 20 000 | ~810–900 | 9 500 | 0.19 | 0.66 | 155 |
| 50 000 | ~420–560 | 20 600 | 0.52–0.78 | 0.91–1.19 | 285–325 |
| 50 000, far view (all visible, 8M tris) | ~260–310 | 49 900 | 0.9–1.2 | 1.5 | 290–306 |

- Simulation cost scales with **simulated time, not frames**.
  - At 50k agents the simulation costs about 300 ms per second, which is **about 2.4 ms per frame at 120 Hz**.
  - Culling 50k agents (crowd only) adds about 0.9 ms. Advancing the animation clocks adds 0.15 ms.
  - **50k sim + cull is about 3.5 ms per frame at 120 Hz.** It is under 4 ms, but not "well under".
  - 20k agents need about 1.3 + 0.7 ms.
  - The largest single-frame sim spike was 2.3–5.7 ms, including one with GC; the budget caps the steady state.
- Native bench (`cargo test --release bench_50k -- --ignored --nocapture`), 50k agents, all at full rate:
  - about 0.34 µs per agent update;
  - 0.56 ms to rebuild the grid;
  - about 1.6 ms for advance plus cull.
- **A/B against the naive approach** (`SkeletonUtils.clone` + `AnimationMixer` per robot, same scene):
  - 300 robots: **11–15 fps**, 8 900 draw calls, about 3 ms of mixer updates plus about 65 ms of CPU submission per frame.
  - 1 000 robots: 10 fps.
  - Horde with 1 000 agents runs at about 1 570 fps; with 50 000 agents it runs at 400+ fps, about 160 draw calls for the whole frame (shadows and props included).
- GPU: each visible agent is 32 bytes of upload. With mostly LOD2/3 visible, 20k visible agents is about 6M triangles.

## Implemented vs not
Implemented:
- baking of multi-mesh characters, including bone-parented rigid parts, with float or half bone textures
  and bilinear frame interpolation;
- instanced GPU skinning with A/B cross-fades, tint, scale, highlight and LOD debug;
- shadow and prepass depth materials;
- the WASM simulation: behaviours, flow fields, POIs, avoidance, obstacles, the animation state machine,
  simulation LOD, stagger, fixed step with interpolation, and a budget;
- WASM culling: frustum, shadow extrusion, distance LOD with hysteresis, compaction;
- picking;
- the automatic LOD simplifier;
- `HordeInstances` with wind;
- per-vertex motion vectors (previous record + previous pose from WASM) and quality tiers;
- the demo, with GUI, URL parameters, HUD, naive A/B, frozen-cull view and click-to-wave.

Not implemented:
- **Impostor / billboard tier.** The coarsest LOD is a mesh of about 160 triangles.
- Root motion. Locomotion is speed-matched in place.
- Running the simulation in a Web Worker. The demo server has no COOP/COEP headers, so there is no
  `SharedArrayBuffer`. The simulation runs on the main thread instead, staggered and budgeted.
- GPU-driven culling.

## Known issues / limitations
- **Avoidance is force-based plus projection, not ORCA.**
  - In very dense POI rings agents still touch. In the unit test, 400 agents of 0.6 m width piled onto one point overlap by at most 12 cm.
  - Jostled spectators can briefly turn away from the POI.
  - When every POI is full, `poi` agents stroll and retry on arrival.
- **Flow fields and POI fields are static grids.** Call `rebuildNavigation()` after changing obstacles.
  In the demo, 6 flow goals plus 10 POI fields at 1.5 m cells take about 50 ms.
- **Bone texture size** is rows = total frames (+1 per clip). RobotExpressive has 9 clips at 30 fps,
  which is 491 rows. Very long clip libraries need a lower `fps`, or will hit `MAX_TEXTURE_SIZE`.
- **Limits**: 8 archetypes per crowd, 4 LODs, 4 influences per vertex, scale range 0.5–2.0, tint stored as RGB565.
- **Shadow-caster culling only knows one directional light** (`shadowX/Y/Z`, `shadowLength`).
- **The LOD3 silhouette can pop on fine details** such as antennas. Use `lodDistances`, `lodScale`
  and `lodLevels` to tune it.
- **A disabled crowd is frozen.** `crowd.enabled = false` costs nothing but also stops simulating.
