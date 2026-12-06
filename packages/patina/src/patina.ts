/**
 * Patina: procedural, weathered, non-repeating PBR surfaces. Prepare-only Effect (no post pass):
 * it syncs time / rain / wetness from ctx.shared and flushes decal edits.
 */
import {
  Box3,
  Color,
  Data3DTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  NoColorSpace,
  RGBAFormat,
  RepeatWrapping,
  UnsignedByteType,
  Vector3,
} from 'three';
import type { BufferGeometry, IUniform, Material, Object3D } from 'three';
import type { Effect, FrameContext } from '@threejs-nextgen/core';
import { WorkerPool } from './pool';
import { bakeMaterial, KINDS, type BakeOptions, type SurfaceKind } from './library';
import { Surface, type SurfaceOptions } from './surface';
import { DecalSet } from './decals';
import { patchHero, type HeroKind, type HeroOptions } from './hero';

export interface PatinaOptions {
  /** texture resolution per material (default 1024) */
  resolution?: number;
  /** IndexedDB cache of baked textures (default true) */
  cache?: boolean;
  workers?: number;
}

export interface WeatheringBakeOptions {
  /** voxel size in metres (default 0.2) */
  voxel?: number;
  /** bounds; default = bounds of the objects, +1 m margin, +4 m on top */
  bounds?: Box3;
  /** max voxels per axis (default 256 xz / 96 y) */
  maxDim?: number;
}

export class Patina implements Effect {
  readonly name = 'patina';
  enabled = true;
  readonly pool: WorkerPool;
  readonly globals: Record<string, IUniform>;
  readonly decals: DecalSet;
  readonly surfaces: Surface[] = [];
  readonly resolution: number;
  private useCache: boolean;
  private grimeOn = false;
  readonly ready: Promise<void>;
  /** manual rain / wetness floor (max'd with ctx.shared 'rain' / 'wetness' from e.g. Atmos) */
  rain = 0;
  wetness = 0;
  /** stats for HUDs */
  stats = { noiseMs: 0, grimeMs: 0, grimeVoxels: 0, materials: 0, lastBakeMs: 0 };

  constructor(opts: PatinaOptions = {}) {
    this.resolution = opts.resolution ?? 1024;
    this.useCache = opts.cache ?? true;
    this.pool = new WorkerPool(opts.workers);
    const noise = new Data3DTexture(new Uint8Array([128, 128, 128, 128]), 1, 1, 1);
    noise.needsUpdate = true;
    const grime = new Data3DTexture(new Uint8Array([0, 0, 0, 255]), 1, 1, 1);
    grime.needsUpdate = true;
    this.globals = {
      ptTime: { value: 0 },
      ptRain: { value: 0 },
      ptWet: { value: 0 },
      ptSurfWet: { value: 0 },
      ptNoise: { value: noise },
      ptGrime: { value: grime },
      ptGrimeMin: { value: new Vector3() },
      ptGrimeInv: { value: new Vector3(1, 1, 1) },
      ptGrimeCal: { value: { x: 0.4, y: 0.45, z: 4, w: 0.2 } },
    };
    this.decals = new DecalSet(this.pool, 512, 7, this.useCache);
    Object.assign(this.globals, this.decals.uniforms);
    this.ready = this.bakeNoise();
  }

  private async bakeNoise(): Promise<void> {
    const t0 = performance.now();
    const size = 64;
    const r = await this.pool.run({ kind: 'noise3d', size, seed: 11 });
    const t = new Data3DTexture(new Uint8Array(r.data), size, size, size);
    t.format = RGBAFormat;
    t.type = UnsignedByteType;
    t.wrapS = t.wrapT = t.wrapR = RepeatWrapping;
    t.minFilter = LinearMipmapLinearFilter;
    t.magFilter = LinearFilter;
    t.generateMipmaps = true;
    t.colorSpace = NoColorSpace;
    t.needsUpdate = true;
    this.globals.ptNoise.value = t;
    this.stats.noiseMs = performance.now() - t0;
  }

  /** Create a new MeshStandardMaterial with a Patina surface. Textures stream in when baked. */
  surface(kind: SurfaceKind, opts: SurfaceOptions & { bake?: BakeOptions } = {}): MeshStandardMaterial & { patina: Surface } {
    const m = new MeshStandardMaterial({ color: 0xffffff, roughness: 1, metalness: 0 });
    m.name = `patina:${kind}`;
    const s = this.apply(m, kind, opts);
    return Object.assign(m, { patina: s });
  }

  /** Turn an existing MeshStandardMaterial / MeshPhysicalMaterial into a Patina surface. */
  apply(material: MeshStandardMaterial, kind: SurfaceKind, opts: SurfaceOptions & { bake?: BakeOptions } = {}): Surface {
    if (!KINDS[kind]) throw new Error(`Patina: unknown surface kind "${kind}"`);
    material.map = null;
    material.color.set(0xffffff);
    material.roughness = 1;
    material.metalness = 0;
    const baked = bakeMaterial(this.pool, kind, opts.bake ?? {}, this.resolution, this.useCache).then((b) => {
      this.stats.materials++;
      this.stats.lastBakeMs = b.bakeMs;
      return b;
    });
    const s = new Surface(kind, material, this.globals, baked, opts, { grime: () => this.grimeOn });
    this.surfaces.push(s);
    return s;
  }

  /** Set wear on every Patina surface. */
  setWear(w: number): void {
    for (const s of this.surfaces) s.wear = w;
  }

  /**
   * Bake the weathering volume (crevices, contact dirt, drip streaks, height above ground) from
   * the static meshes under `root`. Runs in a worker; surfaces pick it up when it lands.
   */
  async bakeWeathering(root: Object3D, opts: WeatheringBakeOptions = {}): Promise<void> {
    const t0 = performance.now();
    root.updateMatrixWorld(true);
    const tris: number[] = [];
    const v = new Vector3();
    const box = new Box3();
    root.traverse((o) => {
      const mesh = o as Mesh;
      if (!mesh.isMesh || o.userData.patinaIgnore) return;
      const g = mesh.geometry as BufferGeometry;
      const pos = g.getAttribute('position');
      if (!pos) return;
      const index = g.getIndex();
      const count = index ? index.count : pos.count;
      for (let i = 0; i < count; i++) {
        const k = index ? index.getX(i) : i;
        v.fromBufferAttribute(pos, k).applyMatrix4(mesh.matrixWorld);
        tris.push(v.x, v.y, v.z);
        box.expandByPoint(v);
      }
    });
    const b = opts.bounds ?? box.clone().expandByScalar(1);
    if (!opts.bounds) b.max.y += 3;
    let vox = opts.voxel ?? 0.2;
    const size = b.getSize(new Vector3());
    const maxD = opts.maxDim ?? 256;
    vox = Math.max(vox, size.x / maxD, size.z / maxD, size.y / 96);
    const nx = Math.ceil(size.x / vox), ny = Math.ceil(size.y / vox), nz = Math.ceil(size.z / vox);
    const cfg = new Float32Array([b.min.x, b.min.y, b.min.z, vox, nx, ny, nz, 2, 6, 2.5, 4, 0, 0, 0, 0, 0]);
    const t = new Float32Array(tris);
    const r = await this.pool.run({ kind: 'grime', tris: t, cfg }, [t.buffer]);
    const n = nx * ny * nz;
    const data = new Uint8Array(r.data, 0, n * 4);
    const cal = new Float32Array(r.data.slice(n * 4, n * 4 + 16));
    const tex = new Data3DTexture(data, nx, ny, nz);
    tex.format = RGBAFormat;
    tex.type = UnsignedByteType;
    tex.minFilter = tex.magFilter = LinearFilter;
    tex.generateMipmaps = false;
    tex.unpackAlignment = 1;
    tex.colorSpace = NoColorSpace;
    tex.needsUpdate = true;
    const old = this.globals.ptGrime.value as Data3DTexture;
    this.globals.ptGrime.value = tex;
    old.dispose();
    (this.globals.ptGrimeMin.value as Vector3).copy(b.min);
    (this.globals.ptGrimeInv.value as Vector3).set(1 / (nx * vox), 1 / (ny * vox), 1 / (nz * vox));
    this.globals.ptGrimeCal.value = { x: cal[0], y: cal[1], z: cal[2], w: cal[3] };
    if (!this.grimeOn) {
      this.grimeOn = true;
      for (const s of this.surfaces) s.material.needsUpdate = true;
    }
    this.stats.grimeMs = performance.now() - t0;
    this.stats.grimeVoxels = n;
  }

  /** Bake per-vertex convexity/cavity (attribute `patinaCurv`) for smooth meshes (WASM, worker). */
  async bakeCurvature(mesh: Mesh, radius = 0.05): Promise<void> {
    const g = mesh.geometry as BufferGeometry;
    const pos = g.getAttribute('position');
    const nrm = g.getAttribute('normal');
    const index = g.getIndex();
    if (!pos || !nrm || !index) return;
    const P = new Float32Array(pos.count * 3), N = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      P.set([pos.getX(i), pos.getY(i), pos.getZ(i)], i * 3);
      N.set([nrm.getX(i), nrm.getY(i), nrm.getZ(i)], i * 3);
    }
    const I = new Uint32Array(index.count);
    for (let i = 0; i < index.count; i++) I[i] = index.getX(i);
    const r = await this.pool.run({ kind: 'curv', pos: P, nrm: N, idx: I, radius }, [P.buffer, N.buffer, I.buffer]);
    const { BufferAttribute } = await import('three');
    g.setAttribute('patinaCurv', new BufferAttribute(new Float32Array(r.data), 2));
  }

  /** Apply a hero shader to one material. Returns the (possibly new, physical) material. */
  hero(material: Material, kind: HeroKind, opts: HeroOptions = {}): MeshPhysicalMaterial {
    return patchHero(material, kind, opts, this.globals);
  }

  /**
   * Upgrade every material under `root` whose name matches a key of `mapping` (exact, then
   * case-insensitive substring). Meshes are re-pointed at the upgraded physical materials.
   *   patina.upgrade(car, { CarPaint: { kind: 'carPaint', color: '#1d6f8a' }, CarGlass: 'glass' })
   */
  upgrade(root: Object3D, mapping: Record<string, HeroKind | (HeroOptions & { kind: HeroKind })>): number {
    const done = new Map<Material, MeshPhysicalMaterial>();
    const keys = Object.keys(mapping);
    let n = 0;
    const find = (name: string) => keys.find((k) => k === name) ?? keys.find((k) => name.toLowerCase().includes(k.toLowerCase()));
    root.traverse((o) => {
      const mesh = o as Mesh;
      if (!mesh.isMesh) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const out = mats.map((m) => {
        const key = find(m.name);
        if (!key) return m;
        let up = done.get(m);
        if (!up) {
          const spec = mapping[key];
          const s = typeof spec === 'string' ? { kind: spec } : spec;
          up = this.hero(m, s.kind, s);
          done.set(m, up);
          n++;
        }
        return up;
      });
      mesh.material = Array.isArray(mesh.material) ? out : out[0];
    });
    return n;
  }

  /** Standalone use (no NextGenPipeline): call once per frame. */
  update(time: number, rain = 0, wetness = 0): void {
    this.globals.ptTime.value = time;
    this.globals.ptRain.value = rain;
    this.globals.ptWet.value = wetness;
    this.globals.ptSurfWet.value = this.wetness;
    this.decals.flush();
  }

  prepare(ctx: FrameContext): void {
    const rain = ctx.shared.get('rain');
    const wet = ctx.shared.get('wetness');
    this.update(ctx.time, Math.max(this.rain, typeof rain === 'number' ? rain : 0), Math.max(this.wetness, typeof wet === 'number' ? wet : 0));
  }

  dispose(): void {
    for (const s of this.surfaces) s.dispose();
    this.pool.terminate();
  }
}

export { Color };
