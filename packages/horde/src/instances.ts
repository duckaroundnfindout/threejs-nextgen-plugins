import {
  BufferGeometry,
  Color,
  DynamicDrawUsage,
  Frustum,
  Group,
  InstancedBufferGeometry,
  InstancedInterleavedBuffer,
  InterleavedBufferAttribute,
  Matrix4,
  Mesh,
  Vector3,
  type Camera,
  type ColorRepresentation,
  type IUniform,
  type Material,
} from 'three';
import { DEFAULT_LODS, simplifyGeometry, type LodLevel } from './lod';
import { makePrepassDepthMaterial, makeShadowMaterials, patchHordeMaterial } from './material';
import type { HordeWasm } from './wasm';

export interface InstancesOptions {
  capacity: number;
  /** Explicit LOD geometries (finest first). Overrides `lods`. */
  lodGeometries?: BufferGeometry[];
  /** Number of automatic LODs (1..4) generated with the simplifier. Default 1. */
  lods?: number;
  lodLevels?: LodLevel[];
  /** Far edge of each LOD except the last (m). */
  lodDistances?: number[];
  /** Instances beyond this distance are culled (m). */
  maxDistance?: number;
  castShadow?: boolean | boolean[];
  receiveShadow?: boolean;
  /** Vertex-shader wind sway (foliage). */
  wind?: { direction?: { x: number; z: number }; strength?: number; frequency?: number } | boolean;
  name?: string;
}

export interface InstanceDesc {
  position: { x: number; y?: number; z: number };
  yaw?: number;
  scale?: number;
  tint?: ColorRepresentation | null;
  /** Wind phase offset (radians). Random by default. */
  phase?: number;
}

const _proj = new Matrix4();
const _frustum = new Frustum();
const _cam = new Vector3();
const _inv = new Matrix4();
const _color = new Color();

/**
 * Static instanced props / foliage on the same WASM frustum + LOD + compaction path as crowds
 * (no simulation). One instanced draw per LOD.
 */
export class HordeInstances {
  readonly object3d = new Group();
  readonly capacity: number;
  readonly handle: number;
  readonly lodCount: number;
  readonly uniforms: Record<string, IUniform>;
  readonly material: Material;
  lodDistances: number[];
  maxDistance: number;
  lodScale = 1;
  frustumCulling = true;
  readonly stats = { count: 0, visible: 0, lod: [0, 0, 0, 0], cullMs: 0, triangles: 0 };

  private readonly wasm: HordeWasm;
  private n = 0;
  private dirty = true;
  private readonly buffers: InstancedInterleavedBuffer[] = [];
  private readonly meshes: Mesh[] = [];
  private readonly tris: number[] = [];
  private planesPtr: number;
  private memBuffer: ArrayBuffer | SharedArrayBuffer | null = null;
  private planeView!: Float32Array;
  private countView!: Uint32Array;
  private readonly lastKey = new Float64Array(22).fill(NaN);
  private boundCY = 0;
  private boundR = 1;

  constructor(wasm: HordeWasm, geometry: BufferGeometry, material: Material, options: InstancesOptions, debug: IUniform<number>, time: IUniform<number>) {
    this.wasm = wasm;
    this.capacity = options.capacity;
    this.maxDistance = options.maxDistance ?? 1e6;
    const e = wasm.exports;

    // ---- LOD geometries
    geometry.computeBoundingBox();
    const box = geometry.boundingBox!;
    const height = Math.max(box.max.y - box.min.y, 1e-3);
    let lods: BufferGeometry[];
    if (options.lodGeometries?.length) lods = options.lodGeometries;
    else {
      const nl = Math.min(Math.max(options.lods ?? 1, 1), 4);
      const levels = (options.lodLevels ?? DEFAULT_LODS).slice(0, nl);
      const size = box.getSize(new Vector3()).length();
      lods = levels.map((lv, l) => (l === 0 ? geometry : simplifyGeometry(wasm, geometry.index ? geometry : withIndex(geometry), lv, size).geometry));
    }
    this.lodCount = lods.length;
    this.lodDistances = (options.lodDistances ?? [30, 80, 200]).slice();
    geometry.computeBoundingSphere();
    const bs = geometry.boundingSphere!;
    this.boundCY = bs.center.y;
    this.boundR = bs.radius + Math.hypot(bs.center.x, bs.center.z);

    const windOpt = options.wind === true ? {} : options.wind || null;
    const dir = windOpt?.direction ?? { x: 1, z: 0.3 };
    const dl = Math.hypot(dir.x, dir.z) || 1;
    this.uniforms = {
      hordeTime: time,
      hordeWind: { value: { x: dir.x / dl, y: dir.z / dl, z: windOpt?.strength ?? 0.08, w: windOpt?.frequency ?? 1.6 } },
      hordeWindHeight: { value: Math.max(box.max.y, 1e-3) },
      hordeDebug: debug,
    };
    const wind = !!windOpt;
    this.material = patchHordeMaterial(material, { kind: 'instance', uniforms: this.uniforms, color: true, wind });
    const prepass = makePrepassDepthMaterial('instance', this.uniforms, wind);
    const shadow = makeShadowMaterials('instance', this.uniforms, wind);

    this.handle = e.inst_new(this.capacity, this.lodCount);
    this.planesPtr = e.alloc(96);
    const outPtr = e.inst_out(this.handle);
    const cs = options.castShadow ?? true;
    lods.forEach((src, l) => {
      const view = wasm.f32(outPtr + l * this.capacity * 32, this.capacity * 8);
      const buffer = new InstancedInterleavedBuffer(view, 8, 1);
      buffer.setUsage(DynamicDrawUsage);
      const g = new InstancedBufferGeometry();
      g.setIndex(src.getIndex());
      for (const name of Object.keys(src.attributes)) g.setAttribute(name, src.getAttribute(name));
      g.setAttribute('hordeI0', new InterleavedBufferAttribute(buffer, 4, 0));
      g.setAttribute('hordeI1', new InterleavedBufferAttribute(buffer, 4, 4));
      g.instanceCount = 0;
      const mesh = new Mesh(g, this.material);
      mesh.name = `horde:${options.name ?? 'instances'}:lod${l}`;
      mesh.frustumCulled = false;
      mesh.visible = false;
      mesh.castShadow = Array.isArray(cs) ? cs[l] ?? false : cs;
      mesh.receiveShadow = options.receiveShadow ?? true;
      mesh.customDepthMaterial = shadow.depth;
      mesh.customDistanceMaterial = shadow.distance;
      mesh.userData.nextgenDepthMaterial = prepass;
      this.object3d.add(mesh);
      this.meshes.push(mesh);
      this.buffers.push(buffer);
      this.tris.push((src.getIndex()?.count ?? src.getAttribute('position').count) / 3);
    });
    this.memBuffer = null;
    this.object3d.name = options.name ?? 'HordeInstances';
  }

  get count(): number {
    return this.n;
  }

  /** Append an instance; returns its index (or -1 when full). */
  add(d: InstanceDesc): number {
    if (this.n >= this.capacity) return -1;
    const i = this.n++;
    this.set(i, d);
    return i;
  }

  set(i: number, d: InstanceDesc): void {
    const e = this.wasm.exports;
    const h = this.handle;
    const cap = this.capacity;
    this.wasm.f32(e.inst_ptr(h, 0), cap)[i] = d.position.x;
    this.wasm.f32(e.inst_ptr(h, 1), cap)[i] = d.position.y ?? 0;
    this.wasm.f32(e.inst_ptr(h, 2), cap)[i] = d.position.z;
    this.wasm.f32(e.inst_ptr(h, 3), cap)[i] = d.yaw ?? 0;
    this.wasm.f32(e.inst_ptr(h, 4), cap)[i] = d.scale ?? 1;
    this.wasm.f32(e.inst_ptr(h, 5), cap)[i] = d.phase ?? Math.random() * Math.PI * 2;
    let tint = 0;
    if (d.tint !== undefined && d.tint !== null) {
      tint = _color.set(d.tint).getHex() || 0x010101;
    }
    this.wasm.u32(e.inst_ptr(h, 6), cap)[i] = tint;
    this.dirty = true;
  }

  clear(): void {
    this.n = 0;
    this.dirty = true;
  }

  private keyPut(i: number, v: number): boolean {
    const same = this.lastKey[i] === v;
    this.lastKey[i] = v;
    return same;
  }

  update(time: number, cullCamera: Camera): void {
    const e = this.wasm.exports;
    const h = this.handle;
    const t0 = performance.now();
    if (!this.object3d.visible) {
      this.stats.cullMs = 0;
      return;
    }
    const d = this.lodDistances;
    this.object3d.updateWorldMatrix(true, false);
    cullCamera.updateMatrixWorld();
    _proj.multiplyMatrices(cullCamera.projectionMatrix, cullCamera.matrixWorldInverse).multiply(this.object3d.matrixWorld);
    // static set: nothing to do while the view and the settings are unchanged
    const key = this.lastKey;
    const pe = _proj.elements;
    let same = !this.dirty;
    for (let i = 0; i < 16; i++) {
      if (key[i] !== pe[i]) same = false;
      key[i] = pe[i];
    }
    same = this.keyPut(16, this.lodScale) && same;
    same = this.keyPut(17, this.maxDistance) && same;
    same = this.keyPut(18, this.frustumCulling ? 1 : 0) && same;
    same = this.keyPut(19, d[0] ?? 1e9) && same;
    same = this.keyPut(20, d[1] ?? 1e9) && same;
    same = this.keyPut(21, d[2] ?? 1e9) && same;
    if (same) {
      this.stats.cullMs = performance.now() - t0;
      return;
    }
    if (this.dirty) {
      e.inst_set_count(h, this.n);
      this.dirty = false;
    }
    e.inst_config(h, this.boundCY, this.boundR, d[0] ?? 1e9, d[1] ?? 1e9, d[2] ?? 1e9, 0.08, this.maxDistance, this.frustumCulling ? 1 : 0, this.lodScale);
    _frustum.setFromProjectionMatrix(_proj, cullCamera.coordinateSystem);
    if (this.wasm.memory.buffer !== this.memBuffer) {
      const outPtr = e.inst_out(h);
      this.buffers.forEach((b, l) => (b.array = this.wasm.f32(outPtr + l * this.capacity * 32, this.capacity * 8)));
      this.planeView = this.wasm.f32(this.planesPtr, 24);
      this.countView = this.wasm.u32(e.inst_counts(h), 4);
      this.memBuffer = this.wasm.memory.buffer;
    }
    const planes = this.planeView;
    for (let i = 0; i < 6; i++) {
      const p = _frustum.planes[i];
      planes[i * 4] = p.normal.x;
      planes[i * 4 + 1] = p.normal.y;
      planes[i * 4 + 2] = p.normal.z;
      planes[i * 4 + 3] = p.constant;
    }
    _cam.setFromMatrixPosition(cullCamera.matrixWorld).applyMatrix4(_inv.copy(this.object3d.matrixWorld).invert());
    e.inst_cull(h, this.planesPtr, _cam.x, _cam.y, _cam.z);
    const counts = this.countView;
    let vis = 0;
    let tris = 0;
    for (let l = 0; l < this.lodCount; l++) {
      const n = counts[l];
      vis += n;
      tris += n * this.tris[l];
      this.stats.lod[l] = n;
      if (n > 0) {
        this.buffers[l].clearUpdateRanges();
        this.buffers[l].addUpdateRange(0, n * 8);
        this.buffers[l].needsUpdate = true;
      }
      (this.meshes[l].geometry as InstancedBufferGeometry).instanceCount = n;
      this.meshes[l].visible = n > 0;
    }
    this.stats.count = this.n;
    this.stats.visible = vis;
    this.stats.triangles = tris;
    this.stats.cullMs = performance.now() - t0;
    void time;
  }

  dispose(): void {
    for (const m of this.meshes) {
      m.geometry.dispose();
      m.removeFromParent();
    }
    this.wasm.exports.inst_free(this.handle);
    this.wasm.free(this.planesPtr, 96);
  }
}

function withIndex(g: BufferGeometry): BufferGeometry {
  const n = g.getAttribute('position').count;
  const out = g.clone();
  out.setIndex(Array.from({ length: n }, (_, i) => i));
  return out;
}
