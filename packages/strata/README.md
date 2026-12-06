# @threejs-nextgen/strata

Virtualized micro-polygon geometry for three.js (r187, `WebGLRenderer`).

Strata turns a dense triangle mesh into a **cluster DAG**: a hierarchy of ~128-triangle clusters
at many levels of detail. Every frame it picks, per instance, the set of clusters whose
simplification error projects to less than about one pixel, and draws that set. The result is
watertight and continuous: there are no discrete LOD pops between meshes, and no cracks
between neighbouring regions at different detail. Building runs in Rust compiled to WebAssembly
inside Web Workers. Selection runs in the same WASM module (SIMD) on the main thread. Drawing
uses three's own `BatchedMesh` multi-draw path, so **any built-in material works unchanged**,
including shadows, the core depth prepass and `onBeforeCompile` patches.

It solves the same problem as UE5's Nanite, with a much smaller scope. See
[Comparison with Nanite](#comparison-with-nanite) for what it does and does not do.

```
                    worker (wasm)                                main thread (wasm SIMD)
 BufferGeometry ─► weld ─► quantize ─► clusters ─► DAG ─► blob ─► per-frame cut ─► (start,count) ranges
                                                                   │                 │
                                                       IndexedDB cache       one gl.multiDrawElements
```

## Quick start

```ts
import { Strata, StrataMesh } from '@threejs-nextgen/strata';

const strata = await Strata.create();                        // loads the wasm runtime
const asset = await strata.build(geometry, {                 // worker build, cached in IndexedDB
  onProgress: (p, stage) => console.log(stage, p),
});
const rock = new StrataMesh(asset, new MeshStandardMaterial({ vertexColors: true }), 500);
for (let i = 0; i < 500; i++) rock.setMatrixAt(i, matrices[i]);   // instances share all buffers
rock.castShadow = rock.receiveShadow = true;
scene.add(rock);

strata.shadowLight = sun;        // optional: cull shadow cuts to this light's shadow camera

renderer.setAnimationLoop(() => {
  strata.update(camera, renderer); // select every StrataMesh's cut for THIS camera, once per frame
  renderer.render(scene, camera);  // or pipeline.render(scene, camera)
});
```

### Virtualizing a loaded .glb

```ts
const gltf = await new GLTFLoader().loadAsync('statue.glb');
scene.add(gltf.scene);
const { meshes, assets } = await strata.virtualize(gltf.scene, {
  minTriangles: 20000,                       // leave small meshes alone
  onProgress: (p) => (bar.value = p),
});
```

`virtualize` replaces each dense `Mesh` in place with a `StrataMesh`. It keeps the name,
transform, material, shadow flags, visibility, renderOrder, userData and sibling order. Builds
run in parallel across the worker pool. It skips skinned, morphed, instanced, batched and
multi-material meshes (`geometry.groups` plus a material array). Put the meshes in the scene
first; the replacement keeps the same parent.

### Saving / loading

```ts
const blob = asset.serialize();          // ArrayBuffer, the .strata format below
const again = strata.load(blob);         // synchronous, no rebuild
asset.releaseCpuData();                  // drop the CPU copy once uploaded (serialize() then fails)
```

`strata.generate({ kind: 'boulder' | 'spire' | 'ring' | 'terrain', seed, triangles })`
generates and builds a procedural test mesh entirely inside a worker. The demo uses it.

## Using StrataMesh with materials and the core pipeline

- `StrataMesh extends Mesh` and reports `isBatchedMesh = true`, so `WebGLRenderer` compiles
  every built-in material (Standard, Physical, Lambert, Basic, Depth, Distance, Normal…) with
  three's `USE_BATCHING` chunks. `onBeforeCompile` patches keep working.
- **Custom `ShaderMaterial`s** need the same chunks a `BatchedMesh` needs:
  `batching_pars_vertex` and `batching_vertex`, plus the usual `skinbase`/`project` order.
- Vertex data is quantized: `position` is snorm16 (`Int16x4`, normalized), `normal` is snorm8
  (`Int8x4`), `uv` is f32, `color` is unorm8 RGBA. The dequantization is folded into the
  per-instance matrix texture, so it is transparent to materials. Materials that read
  `position` as raw object-space units in a custom shader will see values in [-1, 1].
- Shadows: set `castShadow`/`receiveShadow` as usual. The shadow pass draws the shadow cut via
  `onBeforeShadow`, and the main and prepass draws use the main cut via `onBeforeRender`.
- NextGenPipeline's depth prepass and G-buffer passes render the scene with override
  materials, and they get the main cut automatically. This was verified in the demo
  (`?prepass=1`).
- **One cut per frame**: `update(camera, renderer)` selects for that camera. Other cameras
  rendered in the same frame (reflections, cube maps, shadow cameras) reuse that cut. That is
  correct for shadows and usually fine for low-res probes. If you need a high-quality second
  view, call `update` again for it.
- Raycasting a `StrataMesh` is a no-op, because the geometry is view dependent. Raycast
  `asset.createReferenceMesh()` (full-resolution level 0) or a proxy instead.
- Frustum culling of the object is replaced by "does this frame's cut have any draws".

## Knobs

All knobs are runtime switches. The demo exposes all of them in the GUI.

| `Strata` property | default | meaning |
|---|---|---|
| `enabled` | `true` | `false` = brute force: every instance draws its full-resolution level 0 (A/B switch) |
| `pixelError` | `1` | target screen-space error τ in pixels |
| `triangleBudget` | `0` | `> 0`: auto-tune τ (never below `pixelError`) to keep main-pass triangles ≤ budget |
| `hysteresis` | `0.15` | refined groups only collapse again below τ/(1+h): temporal stability |
| `freeze` | `false` | keep the current cut (fly around to inspect LOD / culling) |
| `frustumCulling` | `true` | BVH and per-cluster sphere frustum culling |
| `backfaceCulling` | `true` | per-cluster normal-cone culling (only for `FrontSide` materials) |
| `shadows` | `true` | build shadow lists for `castShadow` meshes |
| `shadowLight` | `null` | directional/spot light: cull shadow lists to its shadow camera frustum |
| `shadowErrorScale` | `2` | shadow cut uses τ × scale (1 = reuse the main cut exactly) |
| `debug` | `'none'` | `'clusters'` (random colour per cluster), `'lod'` (heat map by DAG level), `'wireframe'` |
| `viewportHeight` | `0` | override the pixel height used for error projection |
| `cache` | `true` | IndexedDB cache of built blobs (`clearStrataCache()` clears it) |

`StrataMesh.virtualized = false` forces brute force for one mesh. `strata.stats` reports
`sourceTriangles`, `drawnTriangles`, `drawnClusters`, `draws` (multi-draw ranges after
merging), `shadowTriangles`, `instances`, `selectionMs` and `pixelError` (the τ actually used).
`mesh.stats` reports the same per mesh.

## How it works

### Builder (Rust → wasm32 + SIMD128, one fresh instance per worker job)

1. **Weld** exact duplicate vertices (position and all attributes). Seams therefore stay as
   separate vertices that share a *position id*. Degenerate triangles and exact duplicates are
   dropped, and NaNs are zeroed.
2. **Quantize** positions to snorm16 inside the mesh bounds *before* building. Errors and
   bounding spheres are computed on exactly the positions the GPU will see.
3. **Clusters**: the triangle dual graph (edges via shared position ids, so clusters ignore
   UV/normal seams) is cut into ~128-triangle parts. This uses recursive spatial bisection with
   median splits on the longest axis, followed by an FM-style boundary refinement pass that
   moves nodes with positive edge-cut gain.
4. **DAG rounds** (repeated until one group remains or nothing reduces):
   - Cluster adjacency is weighted by shared boundary edges. Clusters are partitioned into
     groups of ~8 with the same partitioner.
   - Every position shared by two or more groups is **locked**, as are open borders and
     non-manifold edges (with special rules).
   - Per group (merged), the mesh is **simplified to 50%** with a quadric-error edge-collapse
     queue that only collapses onto *existing* vertices (vertex-restricted).
     - All LOD levels therefore share one vertex buffer, and attributes come along for free.
     - Collapses are rejected if they would break the link condition, flip a normal, create
       a zero-area "ear" at a locked vertex, or tear a UV/normal seam. A wedge map moves
       every attribute wedge of a vertex consistently.
     - Open borders only collapse along the border.
   - The group's **error** is a measured one-sided Hausdorff sample (removed vertices →
     nearest surviving triangle in their fan) plus the maximum child error. It is forced to
     be strictly greater than every child error.
   - The group's **bounding sphere** encloses the children's spheres. Both properties are
     what make the runtime predicate exact.
   - The simplified group is re-split into ~128-triangle clusters, which become the next
     round's input.
   - Groups that reduce by less than 15% are dissolved, and their clusters re-enter the next
     round in new groups. This handles stalls on long thin parts, locked seams and
     non-manifold fans. When a whole round stalls, the remaining clusters become roots.
5. **Layout**:
   - Clusters are stored by parent group (members contiguous), and groups by round and then
     BVH leaf order.
   - Vertices are renumbered by first use, and indices are u32.
   - A 4-wide BVH per round is built over group spheres. Each node stores 4 children's
     sphere and max-error bounds as SoA (96 bytes).
6. **Progress** is reported through a wasm import (`env.strata_progress`) and forwarded as
   worker messages. Output is one ArrayBuffer, which is transferred and never copied.

### Runtime selection (per frame, per instance)

- `collapsed(G) := err(G)·K ≤ τ · max(0, |cam − c_G| − r_G·aniso)`, with
  `K = proj[5]·height/2`. Draw cluster `c` iff
  `collapsed(selfGroup(c)) && !collapsed(parentGroup(c))`. Errors grow strictly and spheres
  nest, so `collapsed` is monotone up the DAG. Each source surface point is therefore covered
  by **exactly one** drawn cluster, and borders always match (watertight).
- The camera is transformed into object space per instance. Non-uniform scale is handled
  conservatively: the `aniso = maxScale/minScale` factor inflates sphere radii and errors.
- Traversal walks the BVH4 with WASM SIMD (4 children per op). A child is skipped when its
  *upper bound* error already projects below τ/(1+h) (everything below is too fine), or when
  it is outside the frustum (main) or outside the shadow frustum (shadow). Leaves test their
  clusters 4 at a time against the sphere frustum and the **normal cone** (backface).
- **Hysteresis** uses a per (instance, group) 1-bit state plus frame stamp. A group refined last
  frame only collapses below τ/(1+h). A group collapsed last frame stays collapsed up to τ, but
  in that band only if all its child groups are collapsed too. This monotone closure is
  evaluated lazily with a per-frame memo, and it keeps the hysteretic cut exactly-once. The
  test `hysteresis_cut_stays_watertight_along_a_path` checks this along a 240-frame fly path.
- **Triangle budget**: drawn triangles scale ~τ⁻², so τ is multiplied by √(drawn/budget)
  each frame. The step is clamped to [0.92, 1.25] with a 0.85–1.0 dead band, never goes below
  `pixelError`, and the hysteresis smooths it.
- Output is two lists of `(byteStart, count)`, main and shadow. Adjacent clusters of the same
  instance are merged into one range. Lists live in WASM memory, and JS points
  `Int32Array` views at them (no copy).
- **Drawing**: each `StrataMesh` is one `gl.multiDrawElements` per pass. Instance transforms
  are in a float matrix texture (local × dequant). For multi-instance meshes, a per-draw
  instance-id texture (three's `_indirectTexture`) maps each range to its instance. The shared
  index buffer is uploaded once and never re-uploaded.

### Caching

`build` hashes the mesh (64-bit hash over positions, indices and attributes, plus the build
options and format version) inside the worker. It looks up IndexedDB `strata-cache/assets`
before building and stores the blob after. `generate` keys on `(kind, seed, triangles,
options, generator version)`.

## `.strata` blob format (version 1, little endian, sections 16-byte aligned)

| bytes | content |
|---|---|
| 0..256 | header: 64 × u32 words (below) |
| `OFF_CLUSTERS` | cluster SoA, `nc` padded to ×4: `bx by bz br` (f32 sphere), `ax ay az cut` (f32 normal cone; `cut = 1` = no cone), `self` (u32 group that produced it, `0xFFFFFFFF` = level 0), `istart` (u32 first index), `icount` (u32 index count), `level` (u32) |
| `OFF_GROUPS` | group SoA, `ng` padded to ×4: `gx gy gz gr` (f32 sphere), `gerr` (f32, object units of the quantized mesh), `mstart mcount` (u32 member clusters, contiguous), `round` (u32) |
| `OFF_NODES` | BVH4 nodes, 96 B: `cx[4] cy[4] cz[4] r[4] err[4]` (f32) + `child[4]` (i32: ≥0 node, <0 = `-(group+1)`, `i32::MIN` empty) |
| — | everything above is the **selection part** `[0, SEL_END)`; only this is copied into runtime memory |
| `OFF_POSITIONS` | `vertexCount` × snorm16×4 (xyz, w = 0); `p = quant.xyz + q/32767 · quant.w` |
| `OFF_NORMALS` | `vertexCount` × snorm8×4 |
| `OFF_UVS` | `vertexCount` × f32×2 (flag 2) |
| `OFF_COLORS` | `vertexCount` × unorm8×4 (flag 4) |
| `OFF_INDICES` | `indexCount` × u32: every cluster's triangles at every level |

Header words:

| word | field |
|---|---|
| 0 | magic `0x41525453` ("STRA") |
| 1 | version (1) |
| 2 | flags: 1 normals, 2 uvs, 4 colours |
| 3 | vertex count |
| 4 | index count |
| 5 | cluster count |
| 6 | group count |
| 7 | node count |
| 8 | root node |
| 9 | source triangles |
| 10 | max level |
| 11 | rounds |
| 12–15 | quant (f32 centre xyz, scale) |
| 16–19 | bounds sphere (f32) |
| 20 | welded triangles |
| 21 | root triangles |
| 22 | DAG triangles |
| 23 | failed groups |
| 24 | `SEL_END` |
| 32–39 | section offsets (clusters, groups, nodes, positions, normals, uvs, colours, indices) |
| 40 | total bytes |

`parseStrataHeader(buf)` returns all of this as `StrataBlobInfo`.

## Measured numbers

All numbers below are on the machine the brief targets: headless Chrome, ANGLE on GL, an RTX
4090, at 1600×900. They come from `scripts/shot.mjs` runs of `apps/demo/strata.html`, which
reports the demo HUD values. FPS is uncapped (`--disable-gpu-vsync`).

**Build** (procedural meshes, WASM in workers, 4 workers in parallel, each job single threaded):

| mesh | source tris | clusters | DAG levels | build (in parallel with the others) |
|---|---|---|---|---|
| ring (arch) | 2.0 M | 32,980 | 15 | 6.1 s |
| boulder A / B | 2.5 M | 41,4xx | 16 | 7.0 s |
| spire | 3.0 M | 50,938 | 17 | 8.9 s |
| mesa terrain (open borders, uvs) | 4.0 M | 67,509 | 16 | 10.4 s |
| **all five (14.5 M tris)** | | | | **16.4 s wall** |

- Native, single thread: ~1.3–1.7 s per 1 M triangles.
- WASM in Node, single job: 1 M in 2.5 s, 3 M in 6.3 s.
- Blob size is ≈ 33 bytes per source triangle (3 M tris → 99 MB). Most of that is u32 indices
  for all levels (the DAG holds ~2× the source triangles).

**Runtime**, demo scene (622 instances of 5 assets, **1.60 B source triangles**, default knobs:
τ = 1 px, hysteresis 0.15, shadow frustum culling on, `shadowErrorScale` 2).
"frame ms" is measured with `window.__strataBench(40)`: `update` + `pipeline.render` +
a 1-pixel `readPixels` that waits for the GPU, median of 40 frames. The demo's FPS counter is
rAF-based and is not reliable for GPU-bound brute force runs.

| view | drawn tris | clusters → ranges | shadow tris | selection ms | frame ms (GPU-synced) |
|---|---|---|---|---|---|
| mid | 8.31 M | 75.6 k → 10.9 k | 7.06 M | 3.8 | 5.5 |
| near (hero spire fills the screen) | 7.80 M | 64.6 k → 9.4 k | 7.81 M | 3.8 | 5.6 |
| far (whole park) | 6.38 M | 57.6 k → 8.3 k | 0.89 M | 1.9 | 4.2 |
| ground, `budget=3000000` | 3.00 M (τ auto = 2.13 px) | 27.7 k → 4.1 k | 2.31 M | 2.6 | – |

That is 190–250× fewer triangles than the source, in 5 multi-draw calls per pass.

Shadow lists at the mid view (LOD from the main camera):

| shadow options | shadow tris | selection ms (HUD) |
|---|---|---|
| no shadow-frustum culling, same cut as main | 33.8 M | 7.9 |
| culled to the sun's 140 m shadow box, same cut | 23.1 M | 8.2 |
| culled + `shadowErrorScale` 2 (default) | 7.06 M | 6.7 → 4.3 after the shadow-only LOD cull |

The difference between the scale-2 and scale-1 renders is a mean of 0.02/255 per pixel. In
the Node micro-benchmark (600 boulder instances, unculled shadows), traversal of shadow-only
subtrees at the coarser shadow threshold cut selection from 4.1 to 1.85 ms. Main-only
selection there is 0.97 ms for 33.7 k clusters.

**Strata vs brute force**, same 42-instance central subset (`?subset=1`, 107.8 M source tris),
mid camera, GPU-synced:

| | drawn tris (main + shadow) | frame ms |
|---|---|---|
| brute force (`strata=0`) | 107.8 M + 107.8 M | 10.4 |
| Strata | 3.18 M + 1.27 M | 1.8 (of which 1.1 ms selection) |

Strata vs brute force screenshots (before the shadow-scale change) differ by a mean absolute
0.63/255 per pixel. 0.9% of pixels differ by more than 16/255, all of it sub-pixel shading
noise on rock surfaces, with no silhouette changes (`shots/strata-ab-diff.png`). With all 622
instances, brute force would be 3.2 B triangles per frame (main + shadow), which the demo does
not attempt.

**Loading / caching**:
- A cached 400 k-triangle asset comes back from IndexedDB in 26 ms.
- `strata.load()` of its 13 MB blob takes 0.4 ms (GPU upload happens at first render).
- A `.glb` with a 384 k-triangle knot, built in memory via `?glbtest=1`, goes through
  `GLTFLoader` → `strata.virtualize` and renders with its own material.

## Limitations and known issues

- **No streaming.** The whole blob (all levels) is resident on the GPU. Memory is ~33 B per
  source triangle, so a 4 M-triangle asset is ~130 MB of GPU buffers. Instances are free, but
  unique detail is not. A page-based streaming layer on top of the existing cluster layout is
  the obvious next step.
- **Hardware rasterization only.** There is no software rasterizer and no visibility buffer.
  Clusters near the 1-pixel error target still produce many small triangles, and GPU quad
  overdraw makes those inefficient. Use `pixelError` of 1–2.
- **No occlusion culling.** Only frustum, normal-cone and LOD culling. A two-pass HZB scheme
  was not implemented: it needs a GPU readback or GPU-driven draws that WebGL2 does not offer
  without latency, and a non-conservative version would pop. It is skipped rather than shipped
  half-right.
- **Vertex-restricted simplification.** Collapses only target existing vertices, which means
  one shared vertex buffer and exact attributes, but slightly worse error than optimal QEM
  placement.
  - Hard UV/normal seams are preserved, and they stall reduction locally. A mesh made of
    thousands of tiny UV islands simplifies poorly; it stays correct, just bigger. Failed
    groups are retried and reported in `info.failedGroups`.
- **Error metric is geometric only.** Normals and UVs do not contribute to the error, so a
  coarse level can shade differently (normals are carried through but not re-fitted).
- **Shadow LOD comes from the main camera.** This is by design (stable, cheap), but shadows
  from far-away casters into a near receiver use the casters' coarse cut. With
  `shadowErrorScale > 1`, the caster can deviate from the visible surface by that many pixels;
  normal bias hides it in the demo.
- **One cut per `update()`.** A second camera in the same frame (reflection probes etc.) draws
  the main camera's cut.
- **Main-thread selection cost** is ~O(drawn clusters + instances): 1.9–3.8 ms for the
  622-instance / 1.6 B-triangle demo scene. Bigger scenes or `debug` views go past the 4 ms
  guideline. Selection is single threaded; it could move to a worker with SharedArrayBuffer,
  but that needs COOP/COEP headers.
- **First render after `build`/`load` uploads the whole blob** (positions, normals and indices
  for all levels) in one `bufferData`. For a 100 MB asset that is a visible hitch. There is no
  incremental upload.
- **Not supported**: skinned or morphed meshes, raycasting (`raycast` is a no-op; use
  `asset.createReferenceMesh()`), multi-material meshes in `virtualize`, and per-instance
  colours. Building one asset uses one worker; parallelism is across assets.
- Indices are u32 for every level.
- In `debug` modes, merging is off and a per-draw matrix and colour texture is rebuilt every
  frame (≈ 7 ms for 65 k draws in the demo). They are for inspection only.
- In wireframe debug, `renderer.info.render.triangles` under-reports (three counts the
  multi-draw as one range).

## Comparison with Nanite

Nanite (UE5) is the reference design for this idea. Strata borrows its central insight: a
cluster DAG with group-locked simplification and an order-independent, parent/child error
predicate for selecting a crack-free cut. What is the same, and what differs:

| | Nanite | Strata |
|---|---|---|
| hierarchy | clusters of 128 tris, groups, DAG, locked group borders | same idea; own partitioner (spatial bisection + FM refine, not METIS) |
| simplifier | QEM with optimal placement, attribute-aware | vertex-restricted QEM (shared vertex buffer), geometric error only, measured Hausdorff-sample error |
| cut selection | GPU, persistent-threads BVH traversal | CPU (WASM SIMD BVH4) per instance, main thread |
| temporal stability | — | hysteresis band with a monotone closure that keeps the cut exact-once |
| culling | frustum + two-pass HZB occlusion | frustum + normal cone (+ shadow-camera frustum); **no occlusion** |
| raster | hardware + software micro-raster, visibility buffer, deferred material passes | hardware only, normal forward/deferred three.js materials via multi-draw |
| streaming | page streaming from disk, fixed GPU pool | none; whole asset resident |
| shadows | virtual shadow maps | regular three.js shadow maps; LOD from the main camera |
| compression | heavy (variable bit-width positions, etc.) | snorm16 positions, snorm8 normals, u32 indices |
| materials | any via material passes | any three.js material that works on BatchedMesh, unchanged |

In practice Strata gives Nanite-like **LOD and instance scaling** (hundreds of millions to
billions of source triangles reduced to a few million drawn), within what WebGL2 and three.js
offer today. It does **not** attempt Nanite's micro-triangle rasterization or streaming.

### Things that are (as far as I know) specific to this implementation

These are ideas tried here, not claims of novelty:

- **Hysteresis with a monotone closure**: per-group thresholds that would normally break the
  DAG cut's exactly-once property are made safe by requiring a "sticky" collapsed group to have
  all children collapsed. This is tested.
- **Separate coarser shadow cut from the same DAG**: the shadow predicate uses τ·s with s ≥ 1,
  which implies "main collapsed ⇒ shadow collapsed". One traversal produces both cuts, and
  each is watertight on its own. This is tested.
- **Building on quantized positions**, so error bounds hold for what is actually rasterized.
- **Zero-copy multi-draw through three's BatchedMesh path**, so no custom shaders or material
  forks are needed.

## Development

```sh
cargo test -p nextgen-strata --release      # 8 tests: DAG monotonicity/nesting, cut == reference predicate,
                                            # watertight + exactly-once edge census, hysteresis path,
                                            # coarse shadow cut, open borders, seams, garbage input, round trip
node scripts/build-wasm.mjs strata          # -> packages/strata/wasm/strata.wasm
node scripts/shot.mjs strata --query "cam=near&debug=clusters" --wait 60000 --out shots/x.png
```

The demo lives at `apps/demo/strata.html` (`apps/demo/src/strata/main.ts`). It takes these
URL params:

- `strata=0|1`
- `debug=clusters|lod|wireframe`
- `freeze=1&freezeCam=top`
- `error=<px>`
- `budget=<tris>`
- `instances=<scale>`
- `detail=<mesh size scale>`
- `subset=1` (fair A/B)
- `cam=near|mid|far|top|ground`
- `shadows=0`
- `shadowcull=0`
- `shadowscale=<x>`
- `prepass=1`
- `hyst=<h>`
- `nocache=1`
- `cull=0`
- `backface=0`

Drop a `.glb` on the page to virtualize it.
