import {
  BufferAttribute,
  FrontSide,
  Matrix4,
  Quaternion,
  Vector2,
  Vector3,
  type BufferGeometry,
  type Camera,
  type InterleavedBufferAttribute,
  type Light,
  type LightShadow,
  type Material,
  type Mesh,
  type Object3D,
  type WebGLRenderer,
} from 'three';
import { StrataAsset } from './asset';
import { StrataMesh, type StrataDebugMode } from './mesh';
import { loadStrataWasm, SEL_CONE, SEL_FRUSTUM, SEL_MAIN, SEL_MERGE, SEL_SHADOW, WASM_URL, type StrataWasm } from './wasm';
import type { BuildJobOptions, RawMesh, WorkerRequest, WorkerResponse } from './build.worker';
import type { SelectItem, SelectRequest, SelectResponse, SelectResult } from './select.worker';

/** Raw indexed triangle mesh accepted by {@link Strata.build}. */
export interface StrataSourceMesh {
  positions: Float32Array;
  /** Triangle list. Omit for non-indexed meshes. */
  indices?: Uint32Array;
  normals?: Float32Array;
  uvs?: Float32Array;
  /** unorm8 RGBA per vertex */
  colors?: Uint8Array;
}

export interface StrataBuildOptions {
  /** (stage, 0..1) */
  onProgress?: (progress: number, stage: string) => void;
  /** Use the IndexedDB cache (keyed by a hash of the mesh + options). Default: Strata.cache. */
  cache?: boolean;
  /** Target triangles per cluster (default 128). */
  clusterSize?: number;
  /** Target clusters per group (default 8). */
  groupSize?: number;
  /** Transfer (detach) the source arrays to the worker instead of copying them. Default false. */
  transfer?: boolean;
}

export type ProceduralKind = 'boulder' | 'spire' | 'ring' | 'terrain';
const KIND_ID: Record<ProceduralKind, number> = { boulder: 0, spire: 1, ring: 2, terrain: 3 };

export interface StrataOptions {
  /** Number of build workers (default: min(4, cores - 1)). */
  workers?: number;
  wasmUrl?: string | URL;
  /** Default for StrataBuildOptions.cache (default true). */
  cache?: boolean;
}

export interface StrataStats {
  /** Triangles all visible instances would have at full resolution. */
  sourceTriangles: number;
  /** Triangles in the main-pass cut (after culling). */
  drawnTriangles: number;
  drawnClusters: number;
  /** Multi-draw ranges after merging adjacent clusters. */
  draws: number;
  /** Triangles in the shadow cut (no backface culling; culled to shadowLight's frustum if set). */
  shadowTriangles: number;
  instances: number;
  visibleInstances: number;
  meshes: number;
  /** CPU time of the last update() (selection + list upload). */
  selectionMs: number;
  /** Pixel error threshold actually used last frame (differs from pixelError in budget mode). */
  pixelError: number;
  /**
   * Asynchronous selection only: age in ms of the cut drawn this frame (time since its camera
   * was sent to the worker), the worker's selection time, and the frustum guard band (degrees
   * per side) / camera-motion slack (world units) the last request used.
   */
  asyncAgeMs: number;
  workerSelectionMs: number;
  guardDegrees: number;
  guardSlack: number;
}

interface SelEntry {
  mesh: StrataMesh;
  flags: number;
  world: Float32Array;
}
interface SelRequest {
  frame: Float32Array;
  entries: SelEntry[];
}

interface Job {
  resolve: (r: { blob: ArrayBuffer; cached: boolean; ms: number }) => void;
  reject: (e: Error) => void;
  onProgress?: (p: number, stage: string) => void;
  req: WorkerRequest;
  transfer: Transferable[];
}

const _vp = new Matrix4();
const _svp = new Matrix4();
const _pw = new Matrix4();
const _size = new Vector2();
const _q = new Quaternion();
const _p = new Vector3();

/**
 * Strata runtime + build service. One per renderer is typical.
 *
 * ```ts
 * const strata = await Strata.create();
 * const asset = await strata.build(geometry, { onProgress: (p) => bar.value = p });
 * scene.add(new StrataMesh(asset, material));
 * // per frame, before rendering:
 * strata.update(camera, renderer);
 * ```
 */
export class Strata {
  /** Target screen-space error in pixels (quality knob). ~1 = sub-pixel. */
  pixelError = 1;
  /** If > 0, auto-tune the error threshold (never below pixelError) to hold this many main-pass triangles. */
  triangleBudget = 0;
  /** Keep the current cut (fly around to inspect culling / LOD from outside). */
  freeze = false;
  /** false = every StrataMesh draws its full-resolution mesh (brute-force A/B). */
  enabled = true;
  /** Hysteresis band: a refined group only collapses again below pixelError/(1+h). 0 = off. */
  hysteresis = 0.15;
  frustumCulling = true;
  /** Normal-cone cluster backface culling (only for FrontSide materials). */
  backfaceCulling = true;
  /** Compute shadow cuts for meshes with castShadow (LOD always from the main camera). */
  shadows = true;
  /**
   * Optional shadow-casting light (directional or spot) whose shadow camera frustum culls the
   * shadow lists. null = shadow lists are LOD-selected but not culled (needed for several
   * shadow-casting lights or point lights, whose shadows share one list).
   */
  shadowLight: (Light & { shadow: LightShadow }) | null = null;
  /**
   * Shadow cut threshold = pixel threshold x this (still measured from the main camera).
   * 1 = shadows reuse the main cut exactly; > 1 selects an independent coarser cut for the
   * shadow lists (fewer shadow triangles, less CPU; the caster can differ from the visible
   * surface by up to that many pixels, which normalBias normally hides).
   */
  shadowErrorScale = 2;
  debug: StrataDebugMode = 'none';
  /** Override the viewport height used for error projection (default: drawing buffer height). */
  viewportHeight = 0;
  /**
   * Run cut selection in a dedicated worker instead of on the main thread. `update()` then
   * applies the newest finished selection (typically from the previous frame's camera) and
   * sends the current camera; the main thread only copies draw lists. To stay hole-free while
   * the camera moves, the worker selects with a widened frustum (guard band from the measured
   * camera angular speed x cut age, at least `asyncGuardDegrees`) and inflates frustum and
   * backface tests by the predicted camera translation. Supports one camera per frame; debug
   * views and brute-force meshes are selected synchronously. Meshes without a finished
   * worker cut yet (new, or instance count changed) are selected synchronously that frame.
   */
  asyncSelection = false;
  /** Minimum frustum guard band, degrees per side, for {@link asyncSelection}. */
  asyncGuardDegrees = 1;
  readonly stats: StrataStats = {
    sourceTriangles: 0,
    drawnTriangles: 0,
    drawnClusters: 0,
    draws: 0,
    shadowTriangles: 0,
    instances: 0,
    visibleInstances: 0,
    meshes: 0,
    selectionMs: 0,
    pixelError: 1,
    asyncAgeMs: 0,
    workerSelectionMs: 0,
    guardDegrees: 0,
    guardSlack: 0,
  };
  readonly wasm: StrataWasm;
  cache: boolean;

  private readonly assets = new Set<StrataAsset>();
  private readonly wasmUrl: string;
  private readonly workers: Worker[] = [];
  private readonly idle: Worker[] = [];
  private readonly queue: Job[] = [];
  private readonly jobs = new Map<number, Job>();
  private readonly maxWorkers: number;
  private nextJob = 1;
  private budgetTau = 1;
  private readonly active: StrataMesh[] = [];
  /** in-flight / finished builds per source geometry (see build()) */
  private readonly geomBuilds = new WeakMap<BufferGeometry, Map<string, Promise<StrataAsset>>>();
  // ---- asynchronous selection state
  private selWorker: Worker | null = null;
  private selSeq = 0;
  private selInFlight: { seq: number; time: number; meshes: Map<number, StrataMesh> } | null = null;
  private selQueued: SelRequest | null = null;
  private selResult: { time: number; ms: number; byMesh: Map<StrataMesh, SelectResult> } | null = null;
  private readonly selAssets = new Set<StrataAsset>();
  private selAge = 33;
  private camPrevQ = new Quaternion();
  private camPrevP = new Vector3();
  private camPrevT = -1;
  private camAngSpeed = 0; // rad / ms (decaying max)
  private camLinSpeed = 0; // world units / ms (decaying max)

  private constructor(wasm: StrataWasm, opts: StrataOptions) {
    this.wasm = wasm;
    this.wasmUrl = (opts.wasmUrl ?? WASM_URL).toString();
    this.cache = opts.cache ?? true;
    const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
    this.maxWorkers = Math.max(1, opts.workers ?? Math.min(4, cores - 1));
  }

  /** Load the wasm runtime. Build workers are spawned lazily. */
  static async create(opts: StrataOptions = {}): Promise<Strata> {
    const wasm = await loadStrataWasm(opts.wasmUrl ?? WASM_URL);
    return new Strata(wasm, opts);
  }

  // ---------------------------------------------------------------------------------------
  // building / loading
  // ---------------------------------------------------------------------------------------

  /**
   * Build a virtualized asset from a BufferGeometry or raw arrays (in a worker).
   *
   * Builds from a `BufferGeometry` are memoised per geometry (and build options / attribute
   * versions): building the same geometry again, or concurrently, returns the same asset
   * (one worker job). The entry is dropped when the asset is disposed or the build fails.
   * `cache: false` bypasses this memo as well as IndexedDB.
   */
  build(source: BufferGeometry | StrataSourceMesh, opts: StrataBuildOptions = {}): Promise<StrataAsset> {
    const useCache = opts.cache ?? this.cache;
    if (!('isBufferGeometry' in source) || !useCache) return this.buildUncached(source, opts);
    const g = source as BufferGeometry;
    const key = geometryKey(g, opts);
    let perGeom = this.geomBuilds.get(g);
    if (!perGeom) this.geomBuilds.set(g, (perGeom = new Map()));
    const hit = perGeom.get(key);
    if (hit) {
      // already built (or in flight): report completion to this caller too
      if (opts.onProgress) void hit.then(() => opts.onProgress!(1, 'done'), () => {});
      return hit;
    }
    const p = this.buildUncached(g, opts).then(
      (a) => {
        const dispose = a.dispose;
        a.dispose = () => {
          if (perGeom!.get(key) === p) perGeom!.delete(key);
          dispose();
        };
        return a;
      },
      (e) => {
        perGeom!.delete(key);
        throw e;
      },
    );
    perGeom.set(key, p);
    return p;
  }

  private async buildUncached(source: BufferGeometry | StrataSourceMesh, opts: StrataBuildOptions): Promise<StrataAsset> {
    const mesh = 'isBufferGeometry' in source ? geometryToRaw(source as BufferGeometry) : rawCopy(source as StrataSourceMesh, opts.transfer ?? false);
    const transfer: Transferable[] = [mesh.positions.buffer, mesh.indices.buffer];
    for (const a of [mesh.normals, mesh.uvs, mesh.colors]) if (a) transfer.push(a.buffer);
    const r = await this.run(
      { type: 'build', id: 0, url: this.wasmUrl, mesh, options: buildOpts(opts), cache: opts.cache ?? this.cache },
      transfer,
      opts.onProgress,
    );
    return this.adopt(new StrataAsset(this.wasm, r.blob, { buildMs: r.ms, cached: r.cached }));
  }

  /**
   * Generate + build a procedural test mesh entirely inside a worker (dense displaced rocks,
   * spires, rings, terrain tiles with sediment layers and vertex colours).
   */
  async generate(
    params: { kind: ProceduralKind; seed?: number; triangles: number },
    opts: StrataBuildOptions = {},
  ): Promise<StrataAsset> {
    const r = await this.run(
      {
        type: 'generate',
        id: 0,
        url: this.wasmUrl,
        kind: KIND_ID[params.kind],
        seed: params.seed ?? 1,
        triangles: params.triangles,
        options: buildOpts(opts),
        cache: opts.cache ?? this.cache,
      },
      [],
      opts.onProgress,
    );
    return this.adopt(new StrataAsset(this.wasm, r.blob, { buildMs: r.ms, cached: r.cached }));
  }

  /** Load a previously built `.strata` blob (from `asset.serialize()`), synchronously. */
  load(blob: ArrayBuffer): StrataAsset {
    return this.adopt(new StrataAsset(this.wasm, blob));
  }

  /**
   * Replace every sufficiently dense `Mesh` under `root` by a {@link StrataMesh} with the same
   * material, transform, name and shadow flags (e.g. a loaded glTF scene). Skinned, morphed,
   * instanced and multi-material meshes are left untouched. Builds run in parallel.
   */
  async virtualize(
    root: Object3D,
    opts: StrataBuildOptions & { minTriangles?: number } = {},
  ): Promise<{ meshes: StrataMesh[]; assets: StrataAsset[] }> {
    const min = opts.minTriangles ?? 20000;
    const targets: Mesh[] = [];
    root.traverse((o) => {
      const m = o as Mesh & { isSkinnedMesh?: boolean; isInstancedMesh?: boolean; isBatchedMesh?: boolean };
      if (!m.isMesh || m.isSkinnedMesh || m.isInstancedMesh || m.isBatchedMesh || Array.isArray(m.material)) return;
      const g = m.geometry;
      if (Object.keys(g.morphAttributes).length) return;
      const tris = (g.index ? g.index.count : g.attributes.position.count) / 3;
      if (tris >= min) targets.push(m);
    });
    // one build per distinct geometry (meshes sharing a BufferGeometry share the asset)
    const geoms = [...new Set(targets.map((m) => m.geometry))];
    const total = geoms.reduce((s, g) => s + triCount(g), 0) || 1;
    const progress = new Map<BufferGeometry, number>();
    const built = await Promise.all(
      geoms.map((g) =>
        this.build(g, {
          ...opts,
          onProgress: (p, stage) => {
            progress.set(g, p * triCount(g));
            let done = 0;
            for (const v of progress.values()) done += v;
            opts.onProgress?.(done / total, stage);
          },
        }),
      ),
    );
    const byGeom = new Map(geoms.map((g, i) => [g, built[i]]));
    // parallel to `meshes` (as before): meshes sharing a geometry share the same asset object
    const assets = targets.map((m) => byGeom.get(m.geometry)!);
    const meshes: StrataMesh[] = [];
    targets.forEach((m) => {
      const s = new StrataMesh(byGeom.get(m.geometry)!, m.material as Material);
      s.name = m.name;
      s.position.copy(m.position);
      s.quaternion.copy(m.quaternion);
      s.scale.copy(m.scale);
      s.castShadow = m.castShadow;
      s.receiveShadow = m.receiveShadow;
      s.visible = m.visible;
      s.renderOrder = m.renderOrder;
      s.userData = { ...m.userData };
      const parent = m.parent;
      if (parent) {
        const idx = parent.children.indexOf(m);
        parent.remove(m);
        parent.add(s);
        // keep sibling order
        parent.children.splice(parent.children.indexOf(s), 1);
        parent.children.splice(idx, 0, s);
      }
      meshes.push(s);
    });
    return { meshes, assets };
  }

  private adopt(a: StrataAsset): StrataAsset {
    (a as unknown as { meshes: Set<StrataMesh> }).meshes = new Set();
    this.assets.add(a);
    const dispose = a.dispose.bind(a);
    a.dispose = () => {
      for (const m of [...(a as unknown as { meshes: Set<StrataMesh> }).meshes]) m.dispose();
      this.assets.delete(a);
      if (this.selAssets.delete(a)) this.selWorker?.postMessage({ t: 'freeAsset', id: a.runtimeId } satisfies SelectRequest);
      dispose();
    };
    return a;
  }

  // ---------------------------------------------------------------------------------------
  // per frame
  // ---------------------------------------------------------------------------------------

  /**
   * Select the cut of every StrataMesh for `camera`. Call once per frame BEFORE rendering
   * (shadow passes and the depth prepass reuse these lists).
   */
  update(camera: Camera, renderer: WebGLRenderer): void {
    if (this.freeze) {
      this.stats.selectionMs = 0;
      return;
    }
    const t0 = performance.now();
    const w = this.wasm;
    camera.updateMatrixWorld();
    renderer.getDrawingBufferSize(_size);
    const height = this.viewportHeight > 0 ? this.viewportHeight : _size.y;
    _vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const ortho = (camera as Camera & { isOrthographicCamera?: boolean }).isOrthographicCamera === true;
    const k = camera.projectionMatrix.elements[5] * height * 0.5;
    const budget = this.triangleBudget > 0 && this.enabled;
    const tau = budget ? Math.max(this.budgetTau, this.pixelError) : this.pixelError;
    const fptr = w.exports.rt_frame_ptr();
    let f = this.frameView(fptr);
    f.set(_vp.elements, 0);
    const e = camera.matrixWorld.elements;
    f[16] = e[12];
    f[17] = e[13];
    f[18] = e[14];
    f[19] = k;
    f[20] = Math.max(tau, 1e-6);
    f[21] = 1 + Math.max(0, this.hysteresis);
    f[22] = ortho ? 1 : 0;
    f[56] = this.shadowErrorScale > 1 ? Math.max(tau, 1e-6) * this.shadowErrorScale : 0;
    f[57] = 0;
    const sl = this.shadows && this.frustumCulling ? this.shadowLight : null;
    if (sl && sl.castShadow && sl.shadow && sl.shadow.camera) {
      sl.updateMatrixWorld();
      const tgt = (sl as Light & { target?: Object3D }).target;
      if (tgt) tgt.updateMatrixWorld();
      sl.shadow.updateMatrices(sl);
      const sc = sl.shadow.camera;
      _svp.multiplyMatrices(sc.projectionMatrix, sc.matrixWorldInverse);
      f.set(_svp.elements, 40);
      f[23] = 1;
    } else {
      f[23] = 0;
    }

    const useAsync = this.asyncSelection && this.enabled && this.debug === 'none';
    const fresh = useAsync ? this.takeSelResult() : null;
    const entries: SelEntry[] | null = useAsync ? [] : null;
    const active = this.active;
    active.length = 0;
    let source = 0;
    let instances = 0;
    for (const a of this.assets) {
      for (const m of (a as unknown as { meshes: Set<StrataMesh> }).meshes) {
        if (!visibleInScene(m)) continue;
        m.updateWorldMatrix(true, false);
        if (f.buffer !== w.memory.buffer) f = this.frameView(fptr);
        f.set(m.matrixWorld.elements, 24);
        const mat = m.material as Material & { wireframe?: boolean };
        let flags = SEL_MAIN;
        if (this.frustumCulling) flags |= SEL_FRUSTUM;
        if (this.debug === 'none') flags |= SEL_MERGE;
        if (this.shadows && m.castShadow) flags |= SEL_SHADOW;
        const debugMat = this.debug !== 'none';
        if (this.backfaceCulling && !mat.wireframe && (debugMat || mat.side === FrontSide)) flags |= SEL_CONE;
        if (entries && m.virtualized) {
          entries.push({ mesh: m, flags, world: new Float32Array(m.matrixWorld.elements) });
          const r = fresh?.get(m);
          // newest worker cut, else keep the previous worker cut, else select synchronously now
          if (!(r && m._applyAsync(r)) && !m._asyncLists) m._select(flags, false);
        } else {
          m._select(flags, !this.enabled || !m.virtualized);
        }
        active.push(m);
        source += a.info.weldedTriangles * m.instanceCount;
        instances += m.instanceCount;
      }
    }
    // read back after ALL selections (wasm memory may have grown and moved the lists)
    let tris = 0;
    let clusters = 0;
    let draws = 0;
    let shadow = 0;
    for (const m of active) {
      if (!m._asyncLists) m._readLists(this.debug);
      tris += m.stats.triangles;
      clusters += m.stats.clusters;
      draws += m.stats.draws;
      shadow += m.stats.shadowTriangles;
    }
    // triangle budget: drawn tris ~ tau^-2, so scale tau by sqrt(ratio), damped + dead band
    if (budget) {
      const ratio = tris / this.triangleBudget;
      if (ratio > 1.0) this.budgetTau *= Math.min(Math.sqrt(ratio), 1.25);
      else if (ratio < 0.85) this.budgetTau *= Math.max(Math.sqrt(Math.max(ratio, 1e-3)), 0.92);
      this.budgetTau = Math.min(Math.max(this.budgetTau, this.pixelError), 512);
    } else {
      this.budgetTau = this.pixelError;
    }
    const s = this.stats;
    s.sourceTriangles = source;
    s.drawnTriangles = tris;
    s.drawnClusters = clusters;
    s.draws = draws;
    s.shadowTriangles = shadow;
    s.instances = instances;
    s.meshes = active.length;
    s.visibleInstances = instances;
    s.pixelError = tau;
    if (entries) this.requestSelection(camera, this.frameView(fptr), entries); // (memory may have grown)
    s.selectionMs = performance.now() - t0;
  }

  // ---------------------------------------------------------------------------------------
  // asynchronous selection (worker)
  // ---------------------------------------------------------------------------------------

  /** Newest worker result not applied yet (per mesh), and its age bookkeeping. */
  private takeSelResult(): Map<StrataMesh, SelectResult> | null {
    const r = this.selResult;
    if (!r) return null;
    this.selResult = null;
    const age = performance.now() - r.time;
    this.selAge += (age - this.selAge) * 0.2;
    this.stats.asyncAgeMs = age;
    this.stats.workerSelectionMs = r.ms;
    return r.byMesh;
  }

  private ensureSelWorker(): Worker {
    if (this.selWorker) return this.selWorker;
    const wk = new Worker(new URL('./select.worker.ts', import.meta.url), { type: 'module' });
    wk.onmessage = (ev: MessageEvent<SelectResponse>) => {
      const msg = ev.data;
      if (msg.t === 'error') {
        console.error('strata selection worker:', msg.message);
        this.selInFlight = null;
        return;
      }
      const inf = this.selInFlight;
      if (!inf || inf.seq !== msg.seq) return;
      const byMesh = new Map<StrataMesh, SelectResult>();
      for (const it of msg.items) {
        const m = inf.meshes.get(it.batch);
        if (m && !m._isDisposed()) byMesh.set(m, it);
      }
      this.selResult = { time: inf.time, ms: msg.ms, byMesh };
      this.selInFlight = null;
      const q = this.selQueued;
      this.selQueued = null;
      if (q && this.asyncSelection) this.postSelection(q);
    };
    wk.postMessage({ t: 'init', url: this.wasmUrl } satisfies SelectRequest);
    this.selWorker = wk;
    return wk;
  }

  private requestSelection(camera: Camera, f: Float32Array, entries: SelEntry[]): void {
    this.ensureSelWorker();
    // camera motion estimate (decaying maxima, so a sudden start is covered quickly and a stop
    // releases the guard band over ~20 frames)
    const now = performance.now();
    camera.getWorldPosition(_p);
    camera.getWorldQuaternion(_q);
    if (this.camPrevT >= 0) {
      const dt = Math.max(now - this.camPrevT, 1);
      const dq = Math.min(1, Math.abs(_q.dot(this.camPrevQ)));
      const ang = 2 * Math.acos(dq) / dt;
      const lin = _p.distanceTo(this.camPrevP) / dt;
      this.camAngSpeed = Math.max(ang, this.camAngSpeed * 0.9);
      this.camLinSpeed = Math.max(lin, this.camLinSpeed * 0.9);
    }
    this.camPrevQ.copy(_q);
    this.camPrevP.copy(_p);
    this.camPrevT = now;
    // the cut will be displayed ~selAge ms from now (plus up to one frame): 1.5x safety
    const horizon = (this.selAge + 8) * 1.5;
    const guard = Math.min((this.asyncGuardDegrees * Math.PI) / 180 + this.camAngSpeed * horizon, 0.6);
    const slack = this.camLinSpeed * horizon;
    this.stats.guardDegrees = (guard * 180) / Math.PI;
    this.stats.guardSlack = slack;
    const fa = new Float32Array(64);
    fa.set(f);
    // widened projection for the frustum planes only (K for the LOD metric stays in fa[19])
    _pw.copy(camera.projectionMatrix);
    const e = _pw.elements;
    if ((camera as Camera & { isOrthographicCamera?: boolean }).isOrthographicCamera) {
      e[0] /= 1 + guard;
      e[5] /= 1 + guard;
    } else {
      e[0] = 1 / Math.tan(Math.min(Math.atan(1 / e[0]) + guard, 1.55));
      e[5] = 1 / Math.tan(Math.min(Math.atan(1 / e[5]) + guard, 1.55));
    }
    _pw.multiply(camera.matrixWorldInverse);
    fa.set(_pw.elements, 0);
    fa[57] = slack;
    const req: SelRequest = { frame: fa, entries };
    if (this.selInFlight) this.selQueued = req; // newest camera wins
    else this.postSelection(req);
  }

  private postSelection(req: SelRequest): void {
    const wk = this.selWorker!;
    const items: SelectItem[] = [];
    const transfer: Transferable[] = [];
    const meshes = new Map<number, StrataMesh>();
    for (const e of req.entries) {
      const m = e.mesh;
      if (m._isDisposed()) continue;
      const a = m.asset;
      if (!this.selAssets.has(a)) {
        const sel = a.selectionData();
        wk.postMessage({ t: 'asset', id: a.runtimeId, sel } satisfies SelectRequest, [sel]);
        this.selAssets.add(a);
      }
      if (!m._onDispose) {
        m._onDispose = (mm) => this.selWorker?.postMessage({ t: 'freeBatch', batch: mm._batch } satisfies SelectRequest);
      }
      const it: SelectItem = { batch: m._batch, asset: a.runtimeId, count: m.instanceCount, flags: e.flags, ver: m._ver, world: e.world };
      if (m._sentVer !== m._ver) {
        it.local = m._localMatrices().slice(0, m.instanceCount * 16);
        transfer.push(it.local.buffer);
        m._sentVer = m._ver;
      }
      transfer.push(e.world.buffer);
      items.push(it);
      meshes.set(m._batch, m);
    }
    const seq = ++this.selSeq;
    this.selInFlight = { seq, time: performance.now(), meshes };
    wk.postMessage({ t: 'frame', seq, frame: req.frame, items } satisfies SelectRequest, [req.frame.buffer, ...transfer]);
  }

  private _frame: Float32Array | null = null;
  private frameView(ptr: number): Float32Array {
    const f = this._frame;
    if (f && f.buffer === this.wasm.memory.buffer && f.byteOffset === ptr) return f;
    return (this._frame = this.wasm.f32(ptr, 64));
  }

  dispose(): void {
    for (const a of [...this.assets]) a.dispose();
    for (const wk of this.workers) wk.terminate();
    this.selWorker?.terminate();
    this.selWorker = null;
    this.workers.length = 0;
    this.idle.length = 0;
  }

  // ---------------------------------------------------------------------------------------
  // worker pool
  // ---------------------------------------------------------------------------------------

  private run(
    req: WorkerRequest,
    transfer: Transferable[],
    onProgress?: (p: number, stage: string) => void,
  ): Promise<{ blob: ArrayBuffer; cached: boolean; ms: number }> {
    req.id = this.nextJob++;
    return new Promise((resolve, reject) => {
      const job: Job = { resolve, reject, onProgress, req, transfer };
      this.jobs.set(req.id, job);
      this.queue.push(job);
      this.pump();
    });
  }

  private pump(): void {
    while (this.queue.length) {
      let wk = this.idle.pop();
      if (!wk && this.workers.length < this.maxWorkers) {
        wk = new Worker(new URL('./build.worker.ts', import.meta.url), { type: 'module' });
        wk.onmessage = (ev: MessageEvent<WorkerResponse>) => this.onWorkerMessage(wk!, ev.data);
        wk.onerror = (ev) => {
          for (const j of this.jobs.values()) if ((j as Job & { worker?: Worker }).worker === wk) j.reject(new Error(ev.message));
        };
        this.workers.push(wk);
      }
      if (!wk) return;
      const job = this.queue.shift()!;
      (job as Job & { worker?: Worker }).worker = wk;
      wk.postMessage(job.req, job.transfer);
    }
  }

  private onWorkerMessage(wk: Worker, msg: WorkerResponse): void {
    const job = this.jobs.get(msg.id);
    if (!job) return;
    if (msg.type === 'progress') {
      job.onProgress?.(msg.value, msg.stage);
      return;
    }
    this.jobs.delete(msg.id);
    this.idle.push(wk);
    if (msg.type === 'done') {
      job.onProgress?.(1, 'done');
      job.resolve({ blob: msg.blob, cached: msg.cached, ms: msg.ms });
    } else job.reject(new Error(msg.message));
    this.pump();
  }
}

function buildOpts(o: StrataBuildOptions): BuildJobOptions {
  return { clusterSize: o.clusterSize ?? 128, groupSize: o.groupSize ?? 8 };
}

function visibleInScene(o: Object3D): boolean {
  let p: Object3D | null = o;
  let last: Object3D = o;
  while (p) {
    if (!p.visible) return false;
    last = p;
    p = p.parent;
  }
  return (last as Object3D & { isScene?: boolean }).isScene === true;
}

/** Memo key of a geometry build: build options + versions of the attributes it reads. */
function geometryKey(g: BufferGeometry, o: StrataBuildOptions): string {
  const b = buildOpts(o);
  let k = `${b.clusterSize}:${b.groupSize}:${g.index ? g.index.version + '/' + g.index.count : '-'}`;
  for (const n of ['position', 'normal', 'uv', 'color']) {
    const a = g.getAttribute(n) as (BufferAttribute & { version: number }) | undefined;
    k += a ? `:${n}${a.version}/${a.count}` : ':';
  }
  return k;
}

function triCount(g: BufferGeometry): number {
  return (g.index ? g.index.count : g.attributes.position.count) / 3;
}

function toF32(a: BufferAttribute | InterleavedBufferAttribute, items: number): Float32Array {
  const n = a.count;
  const out = new Float32Array(n * items);
  for (let i = 0; i < n; i++) {
    out[i * items] = a.getX(i);
    if (items > 1) out[i * items + 1] = a.getY(i);
    if (items > 2) out[i * items + 2] = a.getZ(i);
  }
  return out;
}

/** Extract (copies of) the arrays the builder needs from a BufferGeometry. */
export function geometryToRaw(g: BufferGeometry): RawMesh {
  const pos = g.getAttribute('position');
  if (!pos) throw new Error('strata: geometry has no position attribute');
  const positions = toF32(pos, 3);
  const n = pos.count;
  let indices: Uint32Array;
  if (g.index) {
    indices = new Uint32Array(g.index.count);
    for (let i = 0; i < indices.length; i++) indices[i] = g.index.getX(i);
  } else {
    indices = new Uint32Array(n - (n % 3));
    for (let i = 0; i < indices.length; i++) indices[i] = i;
  }
  const nrm = g.getAttribute('normal');
  const uv = g.getAttribute('uv');
  const col = g.getAttribute('color');
  let colors: Uint8Array | undefined;
  if (col) {
    colors = new Uint8Array(n * 4);
    const norm = (v: number) => Math.round(Math.min(Math.max(v, 0), 1) * 255);
    for (let i = 0; i < n; i++) {
      colors[i * 4] = norm(col.getX(i));
      colors[i * 4 + 1] = norm(col.getY(i));
      colors[i * 4 + 2] = norm(col.getZ(i));
      colors[i * 4 + 3] = col.itemSize > 3 ? norm(col.getW(i)) : 255;
    }
  }
  return {
    positions,
    indices,
    normals: nrm ? toF32(nrm, 3) : undefined,
    uvs: uv ? toF32(uv, 2) : undefined,
    colors,
  };
}

function rawCopy(s: StrataSourceMesh, transfer: boolean): RawMesh {
  const c = <T extends Float32Array | Uint32Array | Uint8Array>(a: T | undefined): T | undefined => (a ? (transfer ? a : (a.slice() as T)) : undefined);
  let indices = s.indices;
  if (!indices) {
    const n = s.positions.length / 3;
    indices = new Uint32Array(n - (n % 3));
    for (let i = 0; i < indices.length; i++) indices[i] = i;
    transfer = true; // freshly created
  }
  return {
    positions: c(s.positions)!,
    indices: transfer ? indices : indices.slice(),
    normals: c(s.normals),
    uvs: c(s.uvs),
    colors: c(s.colors),
  };
}
