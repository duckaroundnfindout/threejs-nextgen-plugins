/**
 * Decals without geometry. Each decal is an oriented box in world space; boxes are binned into a
 * 2D grid over XZ (a "cluster" list per cell) stored in float data textures. The surface patch
 * walks the list of the pixel's cell, transforms the world position into each box and samples
 * the procedural decal atlas. Everything happens before lighting, so lights, Atmos wetness and
 * the G-buffer (Lumina) see decal albedo / roughness / normal.
 *
 * Rebuild cost is O(decals × cells touched) on the CPU when the set changes (not per frame).
 */
import {
  Color,
  DataTexture,
  FloatType,
  LinearFilter,
  LinearMipmapLinearFilter,
  NearestFilter,
  NoColorSpace,
  RGBAFormat,
  RedFormat,
  SRGBColorSpace,
  UnsignedByteType,
  Vector3,
} from 'three';
import type { IUniform } from 'three';
import type { WorkerPool } from './pool';
import { cacheGet, cachePut } from './cache';
import { GENERATOR_VERSION } from './library';

export type DecalType =
  | 'line'
  | 'arrow'
  | 'arrowLeft'
  | 'giveWay'
  | 'crack'
  | 'crackLong'
  | 'oil'
  | 'stain'
  | 'tyre'
  | 'manhole'
  | 'drain'
  | 'puddle'
  | 'graffiti'
  | 'poster'
  | 'streak'
  | 'patch';

/** kind: 0 replace, 1 road paint, 2 puddle, 3 multiply */
const TYPES: Record<DecalType, { slot: number; kind: number; color: string; rough: number; normal: number }> = {
  line: { slot: 0, kind: 1, color: '#e9e8e2', rough: 0.55, normal: 1 },
  arrow: { slot: 1, kind: 1, color: '#e9e8e2', rough: 0.55, normal: 1 },
  arrowLeft: { slot: 2, kind: 1, color: '#e9e8e2', rough: 0.55, normal: 1 },
  giveWay: { slot: 3, kind: 1, color: '#e9e8e2', rough: 0.55, normal: 1 },
  crack: { slot: 4, kind: 3, color: '#ffffff', rough: 0.95, normal: 1 },
  crackLong: { slot: 5, kind: 3, color: '#ffffff', rough: 0.95, normal: 1 },
  oil: { slot: 6, kind: 3, color: '#ffffff', rough: 0.3, normal: 0 },
  stain: { slot: 7, kind: 3, color: '#ffffff', rough: 0.9, normal: 0 },
  tyre: { slot: 8, kind: 3, color: '#ffffff', rough: 0.55, normal: 0 },
  manhole: { slot: 9, kind: 0, color: '#ffffff', rough: 0.6, normal: 1 },
  drain: { slot: 10, kind: 0, color: '#ffffff', rough: 0.6, normal: 1 },
  puddle: { slot: 11, kind: 2, color: '#ffffff', rough: 0.03, normal: 0 },
  graffiti: { slot: 12, kind: 0, color: '#ffffff', rough: 0.55, normal: 0 },
  poster: { slot: 13, kind: 0, color: '#ffffff', rough: 0.75, normal: 1 },
  streak: { slot: 14, kind: 3, color: '#ffffff', rough: 0.75, normal: 0 },
  patch: { slot: 15, kind: 3, color: '#ffffff', rough: 0.6, normal: 1 },
};

export type Vec3Like = { x: number; y: number; z: number } | readonly [number, number, number];
const vx = (v: Vec3Like, i: 0 | 1 | 2): number => ('x' in v ? (i === 0 ? v.x : i === 1 ? v.y : v.z) : v[i]);

export interface DecalSpec {
  type: DecalType;
  /** centre of the decal on the surface (world) */
  position: Vec3Like;
  /** surface normal the decal projects along (default +Y, i.e. ground) */
  normal?: Vec3Like;
  /** rotation around the normal, radians (0: decal +y points along world -Z on the ground, up on walls) */
  rotation?: number;
  /** width (local x) and length (local y) in metres, or a single size */
  size: number | [number, number];
  /** projection depth in metres (default 0.25): how far off the surface the box reaches */
  depth?: number;
  color?: string | Color;
  opacity?: number;
  /** road paint: 0 = fresh .. 1 = almost gone */
  wear?: number;
  roughness?: number;
  /** atlas variation seed is global; use this to pick a different normal strength */
  normalStrength?: number;
}

interface Stored {
  spec: DecalSpec;
  rows: Float32Array; // 20 floats
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

const ATLAS_SLOTS = 16;
const SLOTS_PER_ROW = 4;

export class DecalSet {
  readonly uniforms: {
    ptDecalData: IUniform<DataTexture | null>;
    ptDecalCells: IUniform<DataTexture | null>;
    ptDecalIdx: IUniform<DataTexture | null>;
    ptDecalA: IUniform<DataTexture | null>;
    ptDecalB: IUniform<DataTexture | null>;
    ptDecalGrid: IUniform<{ x: number; y: number; z: number; w: number }>;
    ptDecalGrid2: IUniform<{ x: number; y: number; z: number; w: number }>;
  };
  /** master switch (uniform, no recompile) */
  private _enabled = true;
  private items = new Map<number, Stored>();
  private nextId = 1;
  private dirty = false;
  private atlasReady = false;
  readonly ready: Promise<void>;
  atlasMs = 0;
  /** stats of the last rebuild */
  stats = { decals: 0, cells: 0, maxPerCell: 0, avgPerCell: 0, rebuildMs: 0 };

  constructor(pool: WorkerPool, atlasSize = 512, seed = 7, useCache = true) {
    const dummyF = new DataTexture(new Float32Array(4), 1, 1, RGBAFormat, FloatType);
    dummyF.needsUpdate = true;
    const dummyR = new DataTexture(new Float32Array(1), 1, 1, RedFormat, FloatType);
    dummyR.needsUpdate = true;
    const dummyA = new DataTexture(new Uint8Array(4), 1, 1, RGBAFormat, UnsignedByteType);
    dummyA.needsUpdate = true;
    this.uniforms = {
      ptDecalData: { value: dummyF },
      ptDecalCells: { value: dummyF },
      ptDecalIdx: { value: dummyR },
      ptDecalA: { value: dummyA },
      ptDecalB: { value: dummyA },
      ptDecalGrid: { value: { x: 0, y: 0, z: 1, w: 0 } },
      ptDecalGrid2: { value: { x: 0, y: 0, z: SLOTS_PER_ROW, w: 0 } },
    };
    this.ready = this.buildAtlas(pool, atlasSize, seed, useCache);
  }

  get enabled(): boolean {
    return this._enabled;
  }
  set enabled(v: boolean) {
    this._enabled = v;
    this.uniforms.ptDecalGrid2.value.y = v && this.atlasReady && this.items.size > 0 ? 1 : 0;
  }

  get count(): number {
    return this.items.size;
  }

  add(spec: DecalSpec): number {
    const id = this.nextId++;
    this.items.set(id, this.encode(spec));
    this.dirty = true;
    return id;
  }

  update(id: number, spec: Partial<DecalSpec>): void {
    const s = this.items.get(id);
    if (!s) return;
    this.items.set(id, this.encode({ ...s.spec, ...spec }));
    this.dirty = true;
  }

  remove(id: number): void {
    if (this.items.delete(id)) this.dirty = true;
  }

  clear(): void {
    this.items.clear();
    this.dirty = true;
  }

  /** Rebuild GPU data if the set changed. Called by Patina.prepare(); cheap when clean. */
  flush(): void {
    if (!this.dirty) return;
    this.dirty = false;
    this.rebuild();
  }

  private encode(spec: DecalSpec): Stored {
    const t = TYPES[spec.type];
    const n = spec.normal ? new Vector3(vx(spec.normal, 0), vx(spec.normal, 1), vx(spec.normal, 2)).normalize() : new Vector3(0, 1, 0);
    // reference tangent: world -Z for ground decals, world up for walls
    const ref = Math.abs(n.y) > 0.7 ? new Vector3(0, 0, -1) : new Vector3(0, 1, 0);
    const yAx = ref.clone().addScaledVector(n, -ref.dot(n)).normalize();
    const xAx = new Vector3().crossVectors(yAx, n).normalize();
    const rot = spec.rotation ?? 0;
    if (rot !== 0) {
      const c = Math.cos(rot), s = Math.sin(rot);
      const x2 = xAx.clone().multiplyScalar(c).addScaledVector(yAx, s);
      const y2 = yAx.clone().multiplyScalar(c).addScaledVector(xAx, -s);
      xAx.copy(x2);
      yAx.copy(y2);
    }
    const [w, l] = Array.isArray(spec.size) ? spec.size : [spec.size, spec.size];
    const d = spec.depth ?? 0.25;
    const p = new Vector3(vx(spec.position, 0), vx(spec.position, 1), vx(spec.position, 2));
    const rows = new Float32Array(20);
    const row = (o: number, ax: Vector3, s: number) => {
      rows[o] = ax.x / s;
      rows[o + 1] = ax.y / s;
      rows[o + 2] = ax.z / s;
      rows[o + 3] = -ax.dot(p) / s;
    };
    row(0, xAx, w);
    row(4, yAx, l);
    row(8, n, d);
    rows[12] = t.slot;
    rows[13] = t.kind;
    rows[14] = spec.opacity ?? 1;
    rows[15] = t.kind === 1 ? spec.wear ?? 0.2 : spec.normalStrength ?? t.normal;
    const c = spec.color instanceof Color ? spec.color : new Color(spec.color ?? t.color);
    rows[16] = c.r;
    rows[17] = c.g;
    rows[18] = c.b;
    rows[19] = spec.roughness ?? t.rough;
    // world AABB (xz) of the box
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const sx of [-0.5, 0.5]) for (const sy of [-0.5, 0.5]) for (const sz of [-0.5, 0.5]) {
      const q = p.clone().addScaledVector(xAx, sx * w).addScaledVector(yAx, sy * l).addScaledVector(n, sz * d);
      minX = Math.min(minX, q.x); maxX = Math.max(maxX, q.x);
      minZ = Math.min(minZ, q.z); maxZ = Math.max(maxZ, q.z);
    }
    return { spec, rows, minX, maxX, minZ, maxZ };
  }

  private rebuild(): void {
    const t0 = performance.now();
    const u = this.uniforms;
    const list = [...this.items.values()];
    const N = list.length;
    if (N === 0) {
      u.ptDecalGrid2.value.y = 0;
      this.stats = { decals: 0, cells: 0, maxPerCell: 0, avgPerCell: 0, rebuildMs: 0 };
      return;
    }
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const s of list) {
      minX = Math.min(minX, s.minX); maxX = Math.max(maxX, s.maxX);
      minZ = Math.min(minZ, s.minZ); maxZ = Math.max(maxZ, s.maxZ);
    }
    minX -= 0.01; minZ -= 0.01; maxX += 0.01; maxZ += 0.01;
    // cell size: aim for ~N/2 occupied cells, 0.75 m minimum, at most 256 cells per side
    const area = (maxX - minX) * (maxZ - minZ);
    let cell = Math.max(0.75, Math.sqrt(area / Math.max(16, N * 2)));
    cell = Math.max(cell, (maxX - minX) / 256, (maxZ - minZ) / 256);
    const gw = Math.max(1, Math.ceil((maxX - minX) / cell));
    const gh = Math.max(1, Math.ceil((maxZ - minZ) / cell));
    const buckets: number[][] = Array.from({ length: gw * gh }, () => []);
    list.forEach((s, i) => {
      const x0 = Math.max(0, Math.floor((s.minX - minX) / cell)), x1 = Math.min(gw - 1, Math.floor((s.maxX - minX) / cell));
      const z0 = Math.max(0, Math.floor((s.minZ - minZ) / cell)), z1 = Math.min(gh - 1, Math.floor((s.maxZ - minZ) / cell));
      for (let z = z0; z <= z1; z++) for (let x = x0; x <= x1; x++) buckets[z * gw + x].push(i);
    });
    let total = 0, maxPer = 0, used = 0;
    for (const b of buckets) { total += b.length; maxPer = Math.max(maxPer, b.length); if (b.length) used++; }
    // data: 5 texels per decal, 256 decals per row
    const rowsN = Math.ceil(N / 256);
    const data = new Float32Array(256 * 5 * rowsN * 4);
    list.forEach((s, i) => data.set(s.rows, ((i >> 8) * 256 * 5 + (i & 255) * 5) * 4));
    const cells = new Float32Array(gw * gh * 4);
    const idxRows = Math.max(1, Math.ceil(total / 1024));
    const idx = new Float32Array(1024 * idxRows);
    let off = 0;
    buckets.forEach((b, c) => {
      cells[c * 4] = off;
      cells[c * 4 + 1] = Math.min(b.length, 48);
      for (const i of b) idx[off++] = i;
    });
    const ft = (arr: Float32Array, w: number, h: number, red = false) => {
      const t = new DataTexture(arr, w, h, red ? RedFormat : RGBAFormat, FloatType);
      t.minFilter = t.magFilter = NearestFilter;
      t.generateMipmaps = false;
      t.needsUpdate = true;
      return t;
    };
    const old = [u.ptDecalData.value, u.ptDecalCells.value, u.ptDecalIdx.value];
    u.ptDecalData.value = ft(data, 256 * 5, rowsN);
    u.ptDecalCells.value = ft(cells, gw, gh);
    u.ptDecalIdx.value = ft(idx, 1024, idxRows, true);
    for (const o of old) if (o && o.image.width > 1) o.dispose();
    u.ptDecalGrid.value = { x: minX, y: minZ, z: 1 / cell, w: gw };
    u.ptDecalGrid2.value = { x: gh, y: this._enabled && this.atlasReady ? 1 : 0, z: SLOTS_PER_ROW, w: 0 };
    this.stats = { decals: N, cells: gw * gh, maxPerCell: maxPer, avgPerCell: used ? total / used : 0, rebuildMs: performance.now() - t0 };
  }

  private async buildAtlas(pool: WorkerPool, size: number, seed: number, useCache: boolean): Promise<void> {
    const t0 = performance.now();
    const key = `v${GENERATOR_VERSION}|decals|${size}|${seed}`;
    let blob = useCache ? await cacheGet(key) : null;
    const W = size * SLOTS_PER_ROW;
    if (!blob) {
      const jobs = [];
      for (let s = 0; s < ATLAS_SLOTS; s++) jobs.push(pool.run({ kind: 'decal', slot: s, size, seed }).then((r) => ({ s, data: new Uint8Array(r.data) })));
      const parts = await Promise.all(jobs);
      const A = new Uint8Array(W * W * 4);
      const B = new Uint8Array(W * W * 4);
      for (const { s, data } of parts) {
        const ox = (s % SLOTS_PER_ROW) * size, oy = Math.floor(s / SLOTS_PER_ROW) * size;
        for (let y = 0; y < size; y++) {
          A.set(data.subarray(y * size * 4, (y + 1) * size * 4), ((oy + y) * W + ox) * 4);
          B.set(data.subarray(size * size * 4 + y * size * 4, size * size * 4 + (y + 1) * size * 4), ((oy + y) * W + ox) * 4);
        }
      }
      const both = new Uint8Array(W * W * 8);
      both.set(A, 0);
      both.set(B, W * W * 4);
      blob = both.buffer;
      if (useCache) void cachePut(key, blob);
    }
    const all = new Uint8Array(blob);
    const mk = (arr: Uint8Array, srgb: boolean) => {
      const t = new DataTexture(arr, W, W, RGBAFormat, UnsignedByteType);
      t.generateMipmaps = true;
      t.minFilter = LinearMipmapLinearFilter;
      t.magFilter = LinearFilter;
      t.anisotropy = 8;
      t.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
      t.needsUpdate = true;
      return t;
    };
    this.uniforms.ptDecalA.value = mk(all.subarray(0, W * W * 4), true);
    this.uniforms.ptDecalB.value = mk(all.subarray(W * W * 4), false);
    this.atlasReady = true;
    this.atlasMs = performance.now() - t0;
    this.uniforms.ptDecalGrid2.value.y = this._enabled && this.items.size > 0 ? 1 : 0;
  }
}
