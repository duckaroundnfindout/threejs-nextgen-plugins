/**
 * Camera-centred clipmap of distance field + surface + radiance 3D textures.
 *
 *  - Cascade c has N^3 voxels of size voxel*2^c. Textures use REPEAT wrapping so world position
 *    p maps to texel (p / voxel) mod N: scrolling never moves data, it only rewrites the slabs
 *    that entered the clipmap (toroidal addressing).
 *  - DF + surface data are produced by the WASM voxeliser in a worker, per region, and uploaded
 *    with texSubImage3D under a per-frame budget (no multi-ms hitches).
 *  - The radiance volume is lit on the GPU: every frame each cascade relights N/interval
 *    interleaved Z layers into a 2D atlas, which is then copied into the 3D texture
 *    (copyTexSubImage3D). Lighting reads the previous radiance -> infinite diffuse bounces.
 */
import {
  ClampToEdgeWrapping,
  Data3DTexture,
  FloatType,
  HalfFloatType,
  LinearFilter,
  NearestFilter,
  RedFormat,
  RepeatWrapping,
  RGBAFormat,
  UnsignedByteType,
  Vector3,
  Vector4,
  WebGLRenderTarget,
  type WebGLRenderer,
} from 'three';
import { FullscreenPass } from '@threejs-nextgen/core';
import { MAX_CASCADES, TRUNC_VOXELS, radianceUpdateFrag } from './glsl';
import type { IUniform } from 'three';

export interface VolumeConfig {
  cascades: number;
  resolution: number; // N
  voxelSize: number; // finest cascade voxel (m)
  rays: number; // indirect rays per voxel update
  interval: number; // frames per full radiance refresh
}

type Box = { min: [number, number, number]; max: [number, number, number] }; // [min, max) in voxels

interface Job {
  id: number;
  cascade: number;
  gen: number;
  epoch: number;
  origin: [number, number, number]; // absolute voxel
  size: [number, number, number];
  texOff: [number, number, number];
  zeroRadiance: boolean;
}

interface Built {
  job: Job;
  df: Uint8Array;
  surf: Uint8Array;
  group: Uint8Array;
}

class Cascade {
  readonly df: Data3DTexture;
  readonly surf: Data3DTexture;
  readonly rad: Data3DTexture;
  readonly group: Data3DTexture;
  readonly ind: Data3DTexture;
  /** origin (absolute voxel index of min corner) of the data resident in the textures */
  resident: [number, number, number] | null = null;
  /** origin being built (jobs in flight) */
  pending: [number, number, number] | null = null;
  pendingJobs = 0;
  epoch = 0;
  validBox: Box | null = null;
  radianceFrames = 0;
  updatePass: FullscreenPass | null = null;

  constructor(readonly index: number, readonly N: number, readonly voxel: number) {
    const mk = (data: ArrayBufferView, format: number, type: number, linear: boolean) => {
      const t = new Data3DTexture(data as Uint8Array, N, N, N);
      t.format = format as typeof RGBAFormat;
      t.type = type as typeof UnsignedByteType;
      t.minFilter = t.magFilter = linear ? LinearFilter : NearestFilter;
      t.wrapS = t.wrapT = t.wrapR = RepeatWrapping;
      t.unpackAlignment = 1;
      t.generateMipmaps = false;
      t.needsUpdate = true;
      return t;
    };
    const n3 = N * N * N;
    this.df = mk(new Uint8Array(n3).fill(255), RedFormat, UnsignedByteType, true);
    this.surf = mk(new Uint8Array(n3 * 4), RGBAFormat, UnsignedByteType, false);
    this.rad = mk(new Uint16Array(n3 * 4), RGBAFormat, HalfFloatType, true);
    this.group = mk(new Uint8Array(n3), RedFormat, UnsignedByteType, false);
    this.ind = mk(new Uint16Array(n3 * 4), RGBAFormat, HalfFloatType, false);
  }

  dispose(): void {
    this.df.dispose();
    this.surf.dispose();
    this.rad.dispose();
    this.group.dispose();
    this.ind.dispose();
    this.updatePass?.dispose();
  }
}

export interface VolumeStats {
  ready: boolean;
  cascadesValid: number;
  workerMs: number;
  uploadMs: number;
  queued: number;
  triangles: number;
}

const BRICK = 8;

export class LuminaVolume {
  readonly cascades: Cascade[] = [];
  readonly uniforms: Record<string, IUniform>;
  readonly stats: VolumeStats = { ready: false, cascadesValid: 0, workerMs: 0, uploadMs: 0, queued: 0, triangles: 0 };
  /** Upload budget in voxels per frame. */
  uploadBudget = 400_000;

  private worker: Worker | null = null;
  private workerReady: Promise<void>;
  private gen = 0;
  private sceneGen = -1;
  private nextJobId = 1;
  private jobs = new Map<number, Job>();
  private queue: Job[] = [];
  private inflight = 0;
  private built: Built[] = [];
  private scratch: WebGLRenderTarget | null = null;
  private zeroRad: Uint16Array | null = null;
  private initialised = false;
  private frame = 0;

  constructor(readonly config: VolumeConfig, wasmUrl: string, sharedUniforms: Record<string, IUniform>) {
    this.uniforms = sharedUniforms;
    for (let c = 0; c < config.cascades; c++) {
      this.cascades.push(new Cascade(c, config.resolution, config.voxelSize * 2 ** c));
    }
    let resolveReady!: () => void;
    let rejectReady!: (e: Error) => void;
    this.workerReady = new Promise((res, rej) => { resolveReady = res; rejectReady = rej; });
    try {
      this.worker = new Worker(new URL('./voxelizer.worker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === 'ready') resolveReady();
        else if (m.type === 'error') rejectReady(new Error(m.message));
        else if (m.type === 'scene') { this.sceneGen = m.gen; this.stats.triangles = m.triangles; this.stats.workerMs += m.ms; }
        else if (m.type === 'built') this.onBuilt(m);
      };
      this.worker.onerror = (e) => rejectReady(new Error(e.message));
      this.worker.postMessage({ type: 'init', wasmUrl });
    } catch (e) {
      rejectReady(e as Error);
    }
    this.updateUniforms();
  }

  ready(): Promise<void> {
    return this.workerReady;
  }

  /** Send new static geometry; all cascades rebuild (screen-space only meanwhile, per cascade). */
  setGeometry(positions: Float32Array, triMats: Uint32Array, mats: Float32Array, region?: { min: Vector3; max: Vector3 } | 'all'): void {
    if (!this.worker) return;
    this.gen++;
    this.worker.postMessage({ type: 'scene', positions, triMats, mats, gen: this.gen }, [positions.buffer, triMats.buffer, mats.buffer]);
    // drop queued jobs of the old generation; jobs in flight are discarded when they arrive
    this.queue.length = 0;
    this.built.length = 0;
    for (const c of this.cascades) {
      if (region && c.resident && !c.pending) {
        // local rebuild of the dirty region: keep the cascade valid (stale) meanwhile
        const r = c.resident;
        const lo = region === 'all' ? [...r] : [0, 1, 2].map((k) => Math.floor(region.min.getComponent(k) / c.voxel) - TRUNC_VOXELS - 1);
        const hi = region === 'all' ? [r[0] + c.N, r[1] + c.N, r[2] + c.N] : [0, 1, 2].map((k) => Math.ceil(region.max.getComponent(k) / c.voxel) + TRUNC_VOXELS + 1);
        const box: Box = {
          min: [Math.max(lo[0], r[0]), Math.max(lo[1], r[1]), Math.max(lo[2], r[2])],
          max: [Math.min(hi[0], r[0] + c.N), Math.min(hi[1], r[1] + c.N), Math.min(hi[2], r[2] + c.N)],
        };
        c.pending = null;
        c.pendingJobs = 0;
        c.epoch++;
        if (box.min.every((v, k) => v < box.max[k])) this.enqueueBox(c, box, false);
      } else {
        c.resident = null;
        c.pending = null;
        c.pendingJobs = 0;
        c.epoch++;
        c.validBox = null;
      }
    }
  }

  private desiredOrigin(c: Cascade, cam: Vector3): [number, number, number] {
    const s = c.voxel * BRICK;
    return [0, 1, 2].map((k) => Math.floor(cam.getComponent(k) / s) * BRICK - c.N / 2) as [number, number, number];
  }

  /** Split an absolute voxel box at the toroidal wrap and enqueue jobs (z-slabs of <=16 layers). */
  private enqueueBox(c: Cascade, box: Box, zeroRadiance: boolean): void {
    const N = c.N;
    const pieces: Array<[number, number]>[] = [0, 1, 2].map((k) => {
      const a = box.min[k], b = box.max[k];
      const out: Array<[number, number]> = [];
      let s = a;
      while (s < b) {
        const t0 = ((s % N) + N) % N;
        const e = Math.min(b, s + (N - t0));
        out.push([s, e]);
        s = e;
      }
      return out;
    });
    for (const [x0, x1] of pieces[0]) for (const [y0, y1] of pieces[1]) for (const [z0, z1] of pieces[2]) {
      const slab = Math.max(1, Math.floor(262144 / ((x1 - x0) * (y1 - y0))));
      for (let z = z0; z < z1; z += slab) {
        const ze = Math.min(z1, z + slab);
        const job: Job = {
          id: this.nextJobId++,
          cascade: c.index,
          gen: this.gen,
          epoch: c.epoch,
          origin: [x0, y0, z],
          size: [x1 - x0, y1 - y0, ze - z],
          texOff: [((x0 % N) + N) % N, ((y0 % N) + N) % N, ((z % N) + N) % N],
          zeroRadiance,
        };
        this.queue.push(job);
        c.pendingJobs++;
      }
    }
  }

  private pump(): void {
    if (!this.worker || this.sceneGen !== this.gen) return;
    // keep a couple of jobs in flight so the worker never idles, but keep the queue reorderable
    while (this.inflight < 2 && this.queue.length > 0) {
      const job = this.queue.shift()!;
      this.jobs.set(job.id, job);
      this.inflight++;
      const c = this.cascades[job.cascade];
      this.worker.postMessage({ type: 'build', id: job.id, voxel: c.voxel, origin: job.origin, size: job.size, trunc: TRUNC_VOXELS, gen: job.gen });
    }
  }

  private onBuilt(m: { id: number; gen: number; stale?: boolean; df?: Uint8Array; surf?: Uint8Array; group?: Uint8Array; ms?: number }): void {
    const job = this.jobs.get(m.id);
    this.jobs.delete(m.id);
    this.inflight = Math.max(0, this.inflight - 1);
    if (!job || m.stale || job.gen !== this.gen || job.epoch !== this.cascades[job.cascade].epoch) return;
    this.stats.workerMs = this.stats.workerMs * 0.8 + (m.ms ?? 0) * 0.2;
    this.built.push({ job, df: m.df!, surf: m.surf!, group: m.group! });
  }

  /** Per-frame: schedule clipmap moves, upload finished jobs within budget. */
  update(renderer: WebGLRenderer, cam: Vector3): void {
    this.frame++;
    if (!this.initialised) {
      for (const c of this.cascades) {
        renderer.initTexture(c.df);
        renderer.initTexture(c.surf);
        renderer.initTexture(c.rad);
        renderer.initTexture(c.group);
        renderer.initTexture(c.ind);
        (c.group.image as { data: unknown }).data = null;
        (c.ind.image as { data: unknown }).data = null;
        // free the CPU-side init arrays
        (c.df.image as { data: unknown }).data = null;
        (c.surf.image as { data: unknown }).data = null;
        (c.rad.image as { data: unknown }).data = null;
      }
      this.initialised = true;
    }
    if (this.sceneGen === this.gen && this.gen > 0) {
      // coarse cascades first: they cover everything and build fastest relative to coverage
      for (let i = this.cascades.length - 1; i >= 0; i--) {
        const c = this.cascades[i];
        if (c.pendingJobs > 0) continue;
        const want = this.desiredOrigin(c, cam);
        if (c.resident && want.every((v, k) => v === c.resident![k])) continue;
        const r = c.resident;
        c.epoch++;
        c.pending = want;
        const newBox: Box = { min: want, max: [want[0] + c.N, want[1] + c.N, want[2] + c.N] };
        if (!r || want.some((v, k) => Math.abs(v - r[k]) >= c.N)) {
          c.validBox = null;
          c.radianceFrames = 0;
          this.enqueueBox(c, newBox, true);
        } else {
          // valid = old ∩ new while the newly exposed slabs are built
          const inter: Box = {
            min: [Math.max(r[0], want[0]), Math.max(r[1], want[1]), Math.max(r[2], want[2])],
            max: [Math.min(r[0], want[0]) + c.N, Math.min(r[1], want[1]) + c.N, Math.min(r[2], want[2]) + c.N],
          };
          c.validBox = inter;
          // newly exposed region = new box minus intersection, as up to 3 disjoint slabs
          const cur: Box = { min: [...inter.min], max: [...inter.max] };
          for (let k = 0; k < 3; k++) {
            if (newBox.min[k] < cur.min[k]) {
              const b: Box = { min: [...cur.min], max: [...cur.max] };
              b.min[k] = newBox.min[k];
              b.max[k] = cur.min[k];
              this.enqueueBox(c, b, true);
              cur.min[k] = newBox.min[k];
            }
            if (newBox.max[k] > cur.max[k]) {
              const b: Box = { min: [...cur.min], max: [...cur.max] };
              b.min[k] = cur.max[k];
              b.max[k] = newBox.max[k];
              this.enqueueBox(c, b, true);
              cur.max[k] = newBox.max[k];
            }
          }
        }
        if (c.pendingJobs === 0) { c.resident = want; c.pending = null; c.validBox = newBox; }
      }
    }
    // prioritise fine cascades' scroll jobs? keep FIFO (coarse first on initial build).
    this.pump();

    // uploads under budget
    const t0 = performance.now();
    let budget = this.uploadBudget;
    while (this.built.length > 0 && budget > 0) {
      const b = this.built.shift()!;
      const c = this.cascades[b.job.cascade];
      if (b.job.epoch !== c.epoch) continue;
      const [w, h, d] = b.job.size;
      const [x, y, z] = b.job.texOff;
      this.texSub(renderer, c.df, x, y, z, w, h, d, b.df, false);
      this.texSub(renderer, c.surf, x, y, z, w, h, d, b.surf, false);
      this.texSub(renderer, c.group, x, y, z, w, h, d, b.group, false);
      if (b.job.zeroRadiance) {
        const n = w * h * d * 4;
        if (!this.zeroRad || this.zeroRad.length < n) this.zeroRad = new Uint16Array(n);
        this.texSub(renderer, c.rad, x, y, z, w, h, d, this.zeroRad.subarray(0, n), true);
        this.texSub(renderer, c.ind, x, y, z, w, h, d, this.zeroRad.subarray(0, n), true);
      }
      budget -= w * h * d;
      c.pendingJobs--;
      if (c.pendingJobs <= 0) {
        c.pendingJobs = 0;
        if (c.pending) {
          c.resident = c.pending;
          c.pending = null;
          c.validBox = { min: [...c.resident], max: [c.resident[0] + c.N, c.resident[1] + c.N, c.resident[2] + c.N] };
        }
      }
    }
    const up = performance.now() - t0;
    this.stats.uploadMs = this.stats.uploadMs * 0.9 + up * 0.1;
    this.stats.queued = this.queue.length + this.inflight + this.built.length;
    this.updateUniforms();
  }

  private texSub(renderer: WebGLRenderer, tex: Data3DTexture, x: number, y: number, z: number, w: number, h: number, d: number, data: ArrayBufferView, half: boolean): void {
    const gl = renderer.getContext() as WebGL2RenderingContext;
    const props = renderer.properties.get(tex) as { __webglTexture?: WebGLTexture };
    if (!props.__webglTexture) return;
    const state = renderer.state;
    state.activeTexture(gl.TEXTURE0);
    state.bindTexture(gl.TEXTURE_3D, props.__webglTexture);
    state.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    state.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    state.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    state.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
    state.pixelStorei(gl.UNPACK_IMAGE_HEIGHT, 0);
    state.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
    state.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
    state.pixelStorei(gl.UNPACK_SKIP_IMAGES, 0);
    const fmt = tex.format === RedFormat ? gl.RED : gl.RGBA;
    const type = half ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    gl.texSubImage3D(gl.TEXTURE_3D, 0, x, y, z, w, h, d, fmt, type, data);
  }

  private sweepFrames(): number {
    const N = this.config.resolution;
    const K = Math.max(1, Math.floor(N / this.config.interval));
    return Math.max(1, Math.floor(N / K));
  }

  /** Publish cascade boxes to shaders. */
  private updateUniforms(): void {
    const mins = this.uniforms.uCasMin.value as Vector4[];
    const maxs = this.uniforms.uCasMax.value as Vector4[];
    let valid = 0;
    for (let c = 0; c < MAX_CASCADES; c++) {
      const cas = this.cascades[c];
      // always point the samplers at live textures: after a tier switch they would otherwise keep
      // the disposed cascades of the previous volume, which three silently re-creates (leak)
      this.uniforms[`uDF${c}`].value = cas ? cas.df : null;
      this.uniforms[`uRad${c}`].value = cas ? cas.rad : null;
      if (!cas || !cas.validBox || cas.radianceFrames < this.sweepFrames()) {
        mins[c].set(1e9, 1e9, 1e9, cas ? cas.voxel : 1);
        maxs[c].set(-1e9, -1e9, -1e9, cas ? 1 / (cas.N * cas.voxel) : 1);
        continue;
      }
      valid++;
      const m = 2; // margin (voxels) for trilinear + gradient footprints at the wrap seam
      const v = cas.voxel;
      const b = cas.validBox;
      mins[c].set((b.min[0] + m) * v, (b.min[1] + m) * v, (b.min[2] + m) * v, v);
      maxs[c].set((b.max[0] - m) * v, (b.max[1] - m) * v, (b.max[2] - m) * v, 1 / (cas.N * v));
      this.uniforms[`uDF${c}`].value = cas.df;
      this.uniforms[`uRad${c}`].value = cas.rad;
    }
    this.stats.cascadesValid = valid;
    this.stats.ready = valid > 0;
  }

  /**
   * Relight N/interval layers of every resident cascade. `extra` uniforms (sun, sky, ...) are
   * already in the shared uniform record.
   */
  updateRadiance(renderer: WebGLRenderer, frame: number, extra: Record<string, IUniform>): void {
    const N = this.config.resolution;
    const K = Math.max(1, Math.floor(N / this.config.interval));
    const stride = Math.max(1, Math.floor(N / K));
    if (!this.scratch) {
      this.scratch = new WebGLRenderTarget(N, N * K, {
        type: HalfFloatType,
        format: RGBAFormat,
        minFilter: NearestFilter,
        magFilter: NearestFilter,
        depthBuffer: false,
        generateMipmaps: false,
        count: 2,
      });
      this.scratch.texture.wrapS = this.scratch.texture.wrapT = ClampToEdgeWrapping;
    }
    const gl = renderer.getContext() as WebGL2RenderingContext;
    // coarse first: fine cascades then read freshly lit coarse data for their far bounces
    for (let ci = this.cascades.length - 1; ci >= 0; ci--) {
      const c = this.cascades[ci];
      if (!c.resident) continue;
      if (!c.updatePass) {
        c.updatePass = new FullscreenPass({
          fragmentShader: radianceUpdateFrag(this.config.cascades, ci, this.config.rays),
          uniforms: {
            ...this.uniforms,
            ...extra,
            uSurf: { value: c.surf },
            uGroup: { value: c.group },
            uInd: { value: c.ind },
            uOrigin: { value: new Vector3() },
            uN: { value: N },
            uPhase: { value: 0 },
            uStride: { value: stride },
            uFrame: { value: 0 },
            uBlend: { value: 0.5 },
            uFireflyClamp: { value: 6 },
          },
        });
      }
      const u = c.updatePass.uniforms;
      // during a scroll the textures hold data for the *resident* origin's region intersected with
      // the pending one; relight with the resident origin (new slabs get relit once resident).
      const o = c.resident;
      (u.uOrigin.value as Vector3).set(o[0], o[1], o[2]);
      const phase = (frame + ci * 3) % stride;
      u.uPhase.value = phase;
      u.uFrame.value = frame;
      // first full sweep after (re)build converges faster
      u.uBlend.value = c.radianceFrames < stride * 2 ? 1.0 : 0.2;
      c.updatePass.render(renderer, this.scratch);
      // copy the K atlas tiles of both attachments into their 3D layers
      renderer.setRenderTarget(this.scratch);
      renderer.state.activeTexture(gl.TEXTURE0);
      const dsts = [c.rad, c.ind];
      for (let a = 0; a < 2; a++) {
        const props = renderer.properties.get(dsts[a]) as { __webglTexture?: WebGLTexture };
        if (!props.__webglTexture) continue;
        gl.readBuffer(gl.COLOR_ATTACHMENT0 + a);
        renderer.state.bindTexture(gl.TEXTURE_3D, props.__webglTexture);
        for (let k = 0; k < K; k++) {
          const layer = (phase + k * stride) % N;
          gl.copyTexSubImage3D(gl.TEXTURE_3D, 0, 0, 0, layer, 0, k * N, N, N);
        }
      }
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      renderer.setRenderTarget(null);
      c.radianceFrames++;
    }
    this.updateUniforms();
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    for (const c of this.cascades) c.dispose();
    this.scratch?.dispose();
  }
}

export const _unused = FloatType;
