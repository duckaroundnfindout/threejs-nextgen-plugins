import {
  DataTexture,
  FloatType,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  RGBAFormat,
  RedIntegerFormat,
  UnsignedIntType,
  type BufferGeometry,
  type Camera,
  type Frustum,
  type Group,
  type Material,
  type Raycaster,
  type Intersection,
  type Scene,
  type WebGLRenderer,
} from 'three';
import type { StrataAsset } from './asset';
import type { StrataWasm } from './wasm';
import type { SelectList, SelectResult } from './select.worker';

export type StrataDebugMode = 'none' | 'clusters' | 'lod' | 'wireframe';

const IDX_W = 1024; // width of the per-draw index textures

/** Index texture (R32UI) with width IDX_W and enough rows for `cap` entries. */
function makeIndexTexture(cap: number, fill?: (a: Uint32Array) => void): DataTexture {
  const h = Math.max(1, Math.ceil(cap / IDX_W));
  const data = new Uint32Array(IDX_W * h);
  fill?.(data);
  const t = new DataTexture(data, IDX_W, h, RedIntegerFormat, UnsignedIntType);
  t.needsUpdate = true;
  return t;
}

/** Shared all-zero indirect texture (every draw -> instance 0), grown on demand. */
let zeroIndirect: DataTexture | null = null;
function zeroIndirectFor(draws: number): DataTexture {
  if (!zeroIndirect || zeroIndirect.image.width * zeroIndirect.image.height < draws) {
    zeroIndirect?.dispose();
    zeroIndirect = makeIndexTexture(Math.max(draws, 65536) * 1.5);
  }
  return zeroIndirect;
}
/** Shared identity indirect texture (draw i -> virtual instance i) for debug views. */
let identityIndirect: DataTexture | null = null;
function identityIndirectFor(draws: number): DataTexture {
  if (!identityIndirect || identityIndirect.image.width * identityIndirect.image.height < draws) {
    identityIndirect?.dispose();
    identityIndirect = makeIndexTexture(Math.max(draws, 65536) * 1.5, (a) => {
      for (let i = 0; i < a.length; i++) a[i] = i;
    });
  }
  return identityIndirect;
}

function matrixTexture(count: number): DataTexture {
  let size = Math.sqrt(count * 4);
  size = Math.max(4, Math.ceil(size / 4) * 4);
  const t = new DataTexture(new Float32Array(size * size * 4), size, size, RGBAFormat, FloatType);
  t.needsUpdate = true;
  return t;
}

/** Cached 12-word view of the wasm `out` scratch block (re-created only if memory moved). */
let outView: Uint32Array | null = null;
function listInfo(w: StrataWasm, ptr: number): Uint32Array {
  if (!outView || outView.buffer !== w.memory.buffer || outView.byteOffset !== ptr) outView = new Uint32Array(w.memory.buffer, ptr, 12);
  return outView;
}

/** Cached whole-memory u32 view (re-created only when wasm memory grows). */
let memU32: Uint32Array | null = null;
function heapU32(w: StrataWasm): Uint32Array {
  if (!memU32 || memU32.buffer !== w.memory.buffer) memU32 = new Uint32Array(w.memory.buffer);
  return memU32;
}

/** Per-asset RGBA colour per cluster for the debug views (built once per asset and mode). */
const debugTables = new WeakMap<StrataAsset, { clusters?: Float32Array; lod?: Float32Array }>();
function debugColorTable(asset: StrataAsset, mode: StrataDebugMode): Float32Array {
  let e = debugTables.get(asset);
  if (!e) debugTables.set(asset, (e = {}));
  const key = mode === 'lod' ? 'lod' : 'clusters';
  let t = e[key];
  if (t) return t;
  const levels = asset.clusterLevel;
  const nc = levels.length;
  const maxL = Math.max(1, asset.info.levels - 1);
  t = new Float32Array(nc * 4);
  for (let c = 0; c < nc; c++) {
    let rgb: [number, number, number];
    if (key === 'lod') rgb = heat(levels[c] / maxL);
    else {
      let h = Math.imul(c ^ 0x9e3779b9, 0x85ebca6b);
      h ^= h >>> 13;
      h = Math.imul(h, 0xc2b2ae35);
      rgb = hsv(((h >>> 0) % 997) / 997, 0.55 + ((h >>> 10) % 100) / 250, 0.95);
    }
    t.set(rgb, c * 4);
    t[c * 4 + 3] = 1;
  }
  e[key] = t;
  return t;
}

class List {
  starts: Int32Array<ArrayBufferLike> = new Int32Array(0);
  counts: Int32Array<ArrayBufferLike> = new Int32Array(0);
  n = 0;
  tris = 0;
  clusters = 0;
  private ptrS = -1;
  private ptrC = -1;
  private buf: ArrayBufferLike | null = null;
  /** per-draw instance ids (only for multi-instance meshes) */
  indirect: DataTexture | null = null;

  /** Point the views at the wasm-side vectors (re-created only when they moved / grew). */
  read(w: StrataWasm, info: Uint32Array): void {
    const ps = info[0];
    const pc = info[1];
    const n = info[4];
    const tlo = info[5];
    const thi = info[6];
    const clusters = info[7];
    const capS = info[10];
    const capC = info[11];
    const buf = w.memory.buffer;
    if (buf !== this.buf || ps !== this.ptrS || capS > this.starts.length) {
      this.starts = new Int32Array(buf, ps, capS);
      this.ptrS = ps;
    }
    if (buf !== this.buf || pc !== this.ptrC || capC > this.counts.length) {
      this.counts = new Int32Array(buf, pc, capC);
      this.ptrC = pc;
    }
    this.buf = buf;
    this.n = n;
    this.tris = tlo + thi * 4294967296;
    this.clusters = clusters;
  }
  /** Copy the per-draw instance ids into this list's indirect texture. */
  uploadInstances(w: StrataWasm, ptr: number): void {
    const need = this.n;
    if (!this.indirect || this.indirect.image.width * this.indirect.image.height < need) {
      this.indirect?.dispose();
      this.indirect = makeIndexTexture(Math.max(need * 1.5, 4096));
    }
    if (need > 0) {
      const dst = this.indirect.image.data as Uint32Array;
      const src = heapU32(w);
      const o = ptr >>> 2;
      for (let i = 0; i < need; i++) dst[i] = src[o + i];
      this.indirect.needsUpdate = true;
    }
  }
  /** Use lists computed by the selection worker (plain arrays, not wasm views). */
  setArrays(l: SelectList, multi: boolean): void {
    this.starts = l.starts;
    this.counts = l.counts;
    this.n = l.n;
    this.tris = l.tris;
    this.clusters = l.clusters;
    this.buf = null;
    if (multi && l.inst) {
      const need = l.n;
      if (!this.indirect || this.indirect.image.width * this.indirect.image.height < need) {
        this.indirect?.dispose();
        this.indirect = makeIndexTexture(Math.max(need * 1.5, 4096));
      }
      if (need > 0) {
        (this.indirect.image.data as Uint32Array).set(l.inst.subarray(0, need));
        this.indirect.needsUpdate = true;
      }
    }
  }
  invalidate(): void {
    this.buf = null;
  }
  dispose(): void {
    this.indirect?.dispose();
  }
}

const _m = new Matrix4();
const _debugMaterials = new Map<string, Material>();
function debugMaterial(mode: StrataDebugMode): Material {
  let m = _debugMaterials.get(mode);
  if (!m) {
    m = new MeshStandardMaterial({ color: 0xffffff, roughness: 0.75, metalness: 0, wireframe: mode === 'wireframe' });
    m.name = `strata-debug-${mode}`;
    _debugMaterials.set(mode, m);
  }
  return m;
}

/** Interface the {@link Strata} manager uses to drive meshes. @internal */
export interface StrataMeshInternals {
  _batch: number;
  _select(flags: number, brute: boolean): void;
  _readLists(debug: StrataDebugMode): void;
  _applyAsync(r: SelectResult): boolean;
}

/**
 * A virtualized mesh: a regular three.js `Mesh` (works with any built-in material, shadows, the
 * core depth prepass and G-buffer) that draws the per-frame cluster cut of its {@link StrataAsset}
 * in ONE multi-draw call, for one or many instances.
 *
 * Internally it presents itself to `WebGLRenderer` as a `BatchedMesh` (`isBatchedMesh`), so every
 * built-in shader takes three's `WEBGL_multi_draw` path; the draw ranges are views straight into
 * wasm memory (zero copy, no index re-upload). Selection happens in {@link Strata.update}.
 *
 * Set `castShadow` / `receiveShadow` as usual. Raycasting is not supported (use the asset's
 * reference mesh or a proxy).
 */
export class StrataMesh extends Mesh<BufferGeometry, Material> implements StrataMeshInternals {
  readonly isStrataMesh = true;
  /** Routes three's renderer through its multi-draw (BatchedMesh) path. */
  readonly isBatchedMesh = true;
  readonly asset: StrataAsset;

  // ---- fields read by WebGLRenderer for BatchedMesh objects
  _multiDrawStarts: Int32Array = new Int32Array(0);
  _multiDrawCounts: Int32Array = new Int32Array(0);
  _multiDrawCount = 0;
  _matricesTexture: DataTexture;
  _indirectTexture: DataTexture;
  _colorsTexture: DataTexture | null = null;

  /** @internal */
  _batch: number;
  /** Last frame's selection result for this mesh. */
  readonly stats = { triangles: 0, clusters: 0, draws: 0, shadowTriangles: 0, shadowDraws: 0 };
  /** Per-mesh switch; when false the mesh draws full-resolution level 0 (brute force). */
  virtualized = true;
  /** @internal instance-matrix version (asynchronous selection) */
  _ver = 0;
  /** @internal version last sent to the selection worker (-1 = never) */
  _sentVer = -1;
  /** @internal the current lists came from the selection worker */
  _asyncLists = false;
  /** @internal called once on dispose (Strata frees the worker-side batch) */
  _onDispose: ((m: StrataMesh) => void) | null = null;

  private _count: number;
  private gpuMatrices: DataTexture;
  private local: Float32Array; // count x 16, local instance matrices
  private matricesDirty = true;
  private readonly main = new List();
  private readonly shadow = new List();
  private wireStarts = new Int32Array(0);
  private wireCounts = new Int32Array(0);
  private debugMode: StrataDebugMode = 'none';
  private debugMatrices: DataTexture | null = null;
  private debugColors: DataTexture | null = null;
  private savedMaterial: Material | null = null;
  private disposed = false;

  constructor(asset: StrataAsset, material: Material = new MeshStandardMaterial(), count = 1) {
    super(asset.geometry, material);
    this.asset = asset;
    this._count = Math.max(1, count | 0);
    this.local = new Float32Array(this._count * 16);
    for (let i = 0; i < this._count; i++) _m.identity().toArray(this.local, i * 16);
    this.gpuMatrices = matrixTexture(this._count);
    this._matricesTexture = this.gpuMatrices;
    this._indirectTexture = zeroIndirectFor(1);
    const id = asset.wasm.exports.rt_batch_new(asset.runtimeId, this._count);
    if (id < 0) throw new Error('strata: failed to create batch');
    this._batch = id;
    this.syncLocal();
    this.frustumCulled = true; // see intersectsFrustum()
    (asset as unknown as { meshes: Set<StrataMesh> }).meshes.add(this);
  }

  /** Number of instances. */
  get instanceCount(): number {
    return this._count;
  }

  /** Change the instance count (new instances get identity matrices). */
  setInstanceCount(count: number): void {
    count = Math.max(1, count | 0);
    if (count === this._count) return;
    const old = this.local;
    this.local = new Float32Array(count * 16);
    this.local.set(old.subarray(0, Math.min(old.length, count * 16)));
    for (let i = this._count; i < count; i++) _m.identity().toArray(this.local, i * 16);
    this._count = count;
    this._ver++;
    this._asyncLists = false;
    this.asset.wasm.exports.rt_batch_resize(this._batch, count);
    const need = Math.max(4, Math.ceil(Math.sqrt(count * 4) / 4) * 4);
    if (need > this.gpuMatrices.image.width) {
      const t = matrixTexture(count);
      this.gpuMatrices.dispose();
      this.gpuMatrices = t;
    }
    this.syncLocal();
  }

  /** Set the local matrix of instance `i` (relative to this object's world matrix). */
  setMatrixAt(i: number, m: Matrix4): this {
    m.toArray(this.local, i * 16);
    this.matricesDirty = true;
    this._ver++;
    return this;
  }

  getMatrixAt(i: number, target: Matrix4): Matrix4 {
    return target.fromArray(this.local, i * 16);
  }

  private syncLocal(): void {
    const w = this.asset.wasm;
    w.f32(w.exports.rt_batch_local_ptr(this._batch), this._count * 16).set(this.local);
    const data = this.gpuMatrices.image.data as Float32Array;
    const dq = this.asset.dequant;
    for (let i = 0; i < this._count; i++) {
      _m.fromArray(this.local, i * 16).multiply(dq).toArray(data, i * 16);
    }
    this.gpuMatrices.needsUpdate = true;
    this.matricesDirty = false;
  }

  /** @internal */
  _isDisposed(): boolean {
    return this.disposed;
  }

  /** @internal local matrices for the selection worker (synchronises the GPU copy too). */
  _localMatrices(): Float32Array {
    if (this.matricesDirty) this.syncLocal();
    return this.local;
  }

  /**
   * @internal adopt lists selected by the worker. Returns false (caller selects synchronously)
   * when the instance count changed since the request.
   */
  _applyAsync(r: SelectResult): boolean {
    if (r.count !== this._count) return false;
    if (this.matricesDirty) this.syncLocal();
    const multi = this._count > 1;
    this.main.setArrays(r.main, multi);
    this.shadow.setArrays(r.shadow, multi);
    const s = this.stats;
    s.triangles = this.main.tris;
    s.clusters = this.main.clusters;
    s.draws = this.main.n;
    s.shadowTriangles = this.shadow.tris;
    s.shadowDraws = this.shadow.n;
    this.applyDebug('none', 0, 0);
    this._asyncLists = true;
    return true;
  }

  /** @internal run the wasm selection for this mesh (frame params already written). */
  _select(flags: number, brute: boolean): void {
    this._asyncLists = false;
    if (this.matricesDirty) this.syncLocal();
    this.asset.wasm.exports.rt_select(this._batch, flags, brute ? 1 : 0);
  }

  /** @internal read back the draw lists (after ALL meshes selected: memory may have grown). */
  _readLists(debug: StrataDebugMode): void {
    const w = this.asset.wasm;
    const info = listInfo(w, w.exports.rt_list(this._batch, 0));
    this.main.read(w, info);
    const mainInst = info[2];
    const mainCluster = info[3];
    if (this._count > 1 && debug === 'none') this.main.uploadInstances(w, mainInst);
    // (same scratch block: everything needed from the main list was read above)
    const sinfo = listInfo(w, w.exports.rt_list(this._batch, 1));
    this.shadow.read(w, sinfo);
    if (this._count > 1) this.shadow.uploadInstances(w, sinfo[2]);
    const s = this.stats;
    s.triangles = this.main.tris;
    s.clusters = this.main.clusters;
    s.draws = this.main.n;
    s.shadowTriangles = this.shadow.tris;
    s.shadowDraws = this.shadow.n;
    this.applyDebug(debug, mainInst, mainCluster);
  }

  private applyDebug(debug: StrataDebugMode, instPtr: number, clusterPtr: number): void {
    if (debug !== this.debugMode) {
      if (debug === 'none') {
        if (this.savedMaterial) this.material = this.savedMaterial;
        this.savedMaterial = null;
        this._colorsTexture = null;
      } else {
        if (!this.savedMaterial) this.savedMaterial = this.material;
        this.material = debugMaterial(debug);
      }
      this.debugMode = debug;
    }
    if (debug === 'none') return;
    // virtual instance per draw: matrix of its instance, colour from cluster id / level
    const n = this.main.n;
    const w = this.asset.wasm;
    const inst = w.u32(instPtr, n);
    const cl = w.u32(clusterPtr, n);
    const size = Math.max(4, Math.ceil(Math.sqrt(Math.max(n, 1) * 4) / 4) * 4);
    if (!this.debugMatrices || this.debugMatrices.image.width < size) {
      this.debugMatrices?.dispose();
      this.debugMatrices = matrixTexture(Math.max(n, 1) * 1.5);
    }
    const csize = Math.ceil(Math.sqrt(Math.max(n, 1) * 1.5));
    if (!this.debugColors || this.debugColors.image.width * this.debugColors.image.height < n) {
      this.debugColors?.dispose();
      this.debugColors = new DataTexture(new Float32Array(csize * csize * 4).fill(1), csize, csize, RGBAFormat, FloatType);
    }
    const md = this.debugMatrices.image.data as Float32Array;
    const src = this.gpuMatrices.image.data as Float32Array;
    const cd = this.debugColors.image.data as Float32Array;
    const table = debugColorTable(this.asset, debug);
    for (let d = 0; d < n; d++) {
      const so = inst[d] * 16;
      const dO = d * 16;
      for (let k = 0; k < 16; k++) md[dO + k] = src[so + k];
      const c = cl[d] * 4;
      const o = d * 4;
      cd[o] = table[c];
      cd[o + 1] = table[c + 1];
      cd[o + 2] = table[c + 2];
      cd[o + 3] = 1;
    }
    this.debugMatrices.needsUpdate = true;
    this.debugColors.needsUpdate = true;
    this._colorsTexture = this.debugColors;
  }

  // ---- three.js hooks --------------------------------------------------------------------

  /** Cull the whole object when this frame's cut is empty for both passes. */
  intersectsFrustum(_frustum: Frustum): boolean {
    return this.main.n > 0 || this.shadow.n > 0;
  }

  onBeforeRender = (_r: WebGLRenderer, _s: Scene, _c: Camera, _g: BufferGeometry, material: Material, _grp: Group): void => {
    const debug = this.debugMode !== 'none' && this.debugMatrices !== null;
    let starts = this.main.starts;
    let counts = this.main.counts;
    const n = this.main.n;
    if ((material as Material & { wireframe?: boolean }).wireframe) {
      // three draws wireframes from a derived line index buffer with 2 indices per triangle
      // index: scale our ranges accordingly (its element size depends on the vertex count)
      if (this.wireStarts.length < n) {
        this.wireStarts = new Int32Array(Math.ceil(n * 1.5));
        this.wireCounts = new Int32Array(Math.ceil(n * 1.5));
      }
      const f = this.asset.info.vertexCount >= 65535 ? 2 : 1;
      for (let i = 0; i < n; i++) {
        this.wireStarts[i] = starts[i] * f;
        this.wireCounts[i] = counts[i] * 2;
      }
      starts = this.wireStarts;
      counts = this.wireCounts;
    }
    this._multiDrawStarts = starts;
    this._multiDrawCounts = counts;
    this._multiDrawCount = n;
    if (debug) {
      this._matricesTexture = this.debugMatrices!;
      this._indirectTexture = identityIndirectFor(n);
    } else {
      this._matricesTexture = this.gpuMatrices;
      this._indirectTexture = this._count > 1 && this.main.indirect ? this.main.indirect : zeroIndirectFor(n);
    }
  };

  onBeforeShadow = (): void => {
    this._multiDrawStarts = this.shadow.starts;
    this._multiDrawCounts = this.shadow.counts;
    this._multiDrawCount = this.shadow.n;
    this._matricesTexture = this.gpuMatrices;
    this._indirectTexture = this._count > 1 && this.shadow.indirect ? this.shadow.indirect : zeroIndirectFor(this.shadow.n);
  };

  raycast(_raycaster: Raycaster, _intersects: Intersection[]): void {
    /* not supported: the cut is view dependent; raycast a proxy or createReferenceMesh() */
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this._onDispose?.(this);
    (this.asset as unknown as { meshes: Set<StrataMesh> }).meshes.delete(this);
    this.asset.wasm.exports.rt_batch_free(this._batch);
    this.gpuMatrices.dispose();
    this.main.dispose();
    this.shadow.dispose();
    this.debugMatrices?.dispose();
    this.debugColors?.dispose();
    this.main.invalidate();
  }
}

function hsv(h: number, s: number, v: number): [number, number, number] {
  const f = (n: number) => {
    const k = (n + h * 6) % 6;
    return v - v * s * Math.max(0, Math.min(k, 4 - k, 1));
  };
  return [f(5), f(3), f(1)];
}

/** Perceptual-ish heat map: 0 (finest) blue -> cyan -> green -> yellow -> red (coarsest). */
function heat(t: number): [number, number, number] {
  const stops: Array<[number, number, number]> = [
    [0.05, 0.15, 0.9],
    [0.0, 0.75, 0.9],
    [0.1, 0.85, 0.2],
    [0.95, 0.85, 0.1],
    [0.95, 0.25, 0.05],
    [0.6, 0.05, 0.35],
  ];
  const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
