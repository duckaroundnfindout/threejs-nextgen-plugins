/**
 * `lumina.occluders`: analytic dynamic occluders (capsules, spheres, oriented boxes) for things
 * that move every frame and are not in the voxel scene: crowds, characters, cars, props.
 *
 * They give contact AO, soft sun shadows and soft local-light shadows (evaluated per pixel from a
 * tile-culled list, no noise, no history), and cost nothing when none are submitted.
 *
 * Ways to submit (all can be mixed; everything is gathered once per frame in `prepare()`):
 *  - immediate mode, valid for the next rendered frame: `sphere()`, `capsule()`, `box()`
 *  - retained handles: `add(desc)` / `remove(handle)`, optionally parented to an Object3D
 *  - per-frame callbacks: `addSource(fn)`
 *  - `object.userData.luminaOccluders = (occ, object) => { ... }` on any visible object
 *  - `object.userData.luminaOccluder = { type, radius, height, ... }`: one occluder per instance of
 *    an `InstancedMesh` (instanceMatrix) or of an `InstancedBufferGeometry` (an instanced position
 *    attribute named by `attribute`), else one occluder at the object's own transform.
 */
import {
  DataTexture,
  FloatType,
  Frustum,
  Matrix4,
  NearestFilter,
  Quaternion,
  RGBAFormat,
  Sphere,
  Vector3,
} from 'three';
import type { Vector4 } from 'three';
import type { BufferAttribute, InterleavedBufferAttribute, Object3D } from 'three';
import { MAX_OCCLUDERS, OCC_TEXELS } from './occluders-glsl';

type Vec3Like = Vector3 | readonly [number, number, number] | { x: number; y: number; z: number };

/** Effects an occluder takes part in (bitmask). */
export const OCCLUDE_AO = 1;
export const OCCLUDE_SUN = 2;
export const OCCLUDE_LIGHTS = 4;
export const OCCLUDE_ALL = 7;

export interface OccluderDesc {
  type: 'sphere' | 'capsule' | 'box';
  /** sphere / box centre, capsule start. Local to `parent` if given, else world. */
  position: Vec3Like;
  /** capsule end (same space as `position`) */
  end?: Vec3Like;
  /** sphere / capsule radius (m) */
  radius?: number;
  /** box half extents (m) */
  halfSize?: Vec3Like;
  /** box rotation (relative to `parent` if given) */
  quaternion?: Quaternion | readonly [number, number, number, number];
  parent?: Object3D | null;
  /** OCCLUDE_* bitmask, default OCCLUDE_ALL */
  flags?: number;
  visible?: boolean;
}

/** Mutable handle returned by `occluders.add()`. */
export interface OccluderHandle {
  type: 'sphere' | 'capsule' | 'box';
  position: Vector3;
  end: Vector3;
  radius: number;
  halfSize: Vector3;
  quaternion: Quaternion;
  parent: Object3D | null;
  flags: number;
  visible: boolean;
}

/** `object.userData.luminaOccluder`: shape template applied per instance (or to the object). */
export interface InstanceOccluderSpec {
  type?: 'capsule' | 'sphere' | 'box';
  /** capsule / sphere radius (default 0.3) */
  radius?: number;
  /** capsule: total height from the instance origin upwards (default 1.7) */
  height?: number;
  /** box half extents (default [0.5, 0.5, 0.5]) */
  halfSize?: readonly [number, number, number];
  /** offset of the shape from the instance origin, instance space (default [0, 0, 0]) */
  offset?: readonly [number, number, number];
  /** InstancedBufferGeometry: name of an instanced attribute whose xyz is the instance position */
  attribute?: string;
  flags?: number;
}

export interface OccluderStats {
  /** submitted this frame (before culling) */
  submitted: number;
  /** in the GPU table this frame (after frustum culling / importance cut) */
  packed: number;
}

/** Staging capacity before the importance cut (submissions beyond this are dropped). */
const STAGING = 16384;
const F = 12; // floats per staged occluder: kind, flags, p0(3), r, p1(3)|half(3), quat... (packed below)

const _v = new Vector3();
const _v2 = new Vector3();
const _q = new Quaternion();
const _m = new Matrix4();
const _s = new Vector3();
const _frustum = new Frustum();
const _vp = new Matrix4();

export class LuminaOccluders {
  /** Master switch (also skips all culling / table work). */
  enabled = true;
  readonly max = MAX_OCCLUDERS;
  /** Contact AO from occluders. `distance` = reach beyond the occluder surface (m). */
  readonly ao = { enabled: true, intensity: 1, distance: 1.0 };
  /**
   * Shadows from occluders. `sunLength`: maximum sun shadow length (m, faded over its last 30 %).
   * `lightLength`: reach of local-light shadows around an occluder (m). `softness`: penumbra scale.
   */
  readonly shadows = { sun: true, lights: true, sunLength: 6, lightLength: 3, softness: 1 };
  readonly stats: OccluderStats = { submitted: 0, packed: 0 };
  /** GPU table, OCC_TEXELS x max, RGBA32F. */
  readonly texture: DataTexture;

  private readonly staged = new Float32Array(STAGING * F);
  private readonly keys = new Float32Array(STAGING);
  private readonly sorted = new Float32Array(STAGING);
  private n = 0;
  private readonly handles: OccluderHandle[] = [];
  private readonly sources: Array<(occ: LuminaOccluders) => void> = [];
  private readonly seen = new WeakMap<object, number>();
  private frame = 0;
  // current instance template (avoids a closure per object per frame)
  private sType: 'capsule' | 'sphere' | 'box' = 'capsule';
  private sR = 0.3;
  private sH = 1.7;
  private sOff = [0, 0, 0];
  private sHalf = [0.5, 0.5, 0.5];
  private sFlags = OCCLUDE_ALL;
  private sWorld: Matrix4 = new Matrix4();

  constructor() {
    const data = new Float32Array(OCC_TEXELS * MAX_OCCLUDERS * 4);
    this.texture = new DataTexture(data, OCC_TEXELS, MAX_OCCLUDERS, RGBAFormat, FloatType);
    this.texture.minFilter = this.texture.magFilter = NearestFilter;
    this.texture.generateMipmaps = false;
    this.texture.needsUpdate = true;
  }

  /** Occluders in the GPU table this frame. */
  get count(): number {
    return this.stats.packed;
  }

  // ---- immediate mode ------------------------------------------------------------------------

  /** A sphere for the next rendered frame (world space). */
  sphere(x: number, y: number, z: number, radius: number, flags = OCCLUDE_ALL): void {
    this.capsule(x, y, z, x, y, z, radius, flags);
  }

  /** A capsule (segment a-b swept by `radius`) for the next rendered frame (world space). */
  capsule(ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number, flags = OCCLUDE_ALL): void {
    if (this.n >= STAGING || !(radius > 0)) return;
    const o = this.n++ * F, s = this.staged;
    s[o] = 0; s[o + 1] = flags;
    s[o + 2] = ax; s[o + 3] = ay; s[o + 4] = az; s[o + 5] = radius;
    s[o + 6] = bx; s[o + 7] = by; s[o + 8] = bz;
  }

  /**
   * An oriented box for the next rendered frame: centre, half extents and rotation quaternion
   * (world space, identity by default).
   */
  box(cx: number, cy: number, cz: number, hx: number, hy: number, hz: number, qx = 0, qy = 0, qz = 0, qw = 1, flags = OCCLUDE_ALL): void {
    if (this.n >= STAGING) return;
    const o = this.n++ * F, s = this.staged;
    s[o] = 1; s[o + 1] = flags;
    s[o + 2] = cx; s[o + 3] = cy; s[o + 4] = cz; s[o + 5] = -1;
    s[o + 6] = Math.abs(hx); s[o + 7] = Math.abs(hy); s[o + 8] = Math.abs(hz);
    s[o + 9] = qx; s[o + 10] = qy; s[o + 11] = qz;
    // qw is recovered as sqrt(1 - |xyz|^2) with the sign folded into xyz
    if (qw < 0) { s[o + 9] = -qx; s[o + 10] = -qy; s[o + 11] = -qz; }
  }

  // ---- retained ------------------------------------------------------------------------------

  add(desc: OccluderDesc): OccluderHandle {
    const h: OccluderHandle = {
      type: desc.type,
      position: toV3(desc.position, new Vector3()),
      end: desc.end ? toV3(desc.end, new Vector3()) : toV3(desc.position, new Vector3()),
      radius: desc.radius ?? 0.3,
      halfSize: desc.halfSize ? toV3(desc.halfSize, new Vector3()) : new Vector3(0.5, 0.5, 0.5),
      quaternion: desc.quaternion instanceof Quaternion ? desc.quaternion.clone()
        : desc.quaternion ? new Quaternion(desc.quaternion[0], desc.quaternion[1], desc.quaternion[2], desc.quaternion[3]) : new Quaternion(),
      parent: desc.parent ?? null,
      flags: desc.flags ?? OCCLUDE_ALL,
      visible: desc.visible ?? true,
    };
    this.handles.push(h);
    return h;
  }

  remove(h: OccluderHandle): void {
    const i = this.handles.indexOf(h);
    if (i >= 0) this.handles.splice(i, 1);
  }

  /** Remove all retained handles and sources (immediate submissions are per frame anyway). */
  clear(): void {
    this.handles.length = 0;
    this.sources.length = 0;
  }

  /** Call `fn` once per frame (inside `pipeline.render`) to submit immediate-mode occluders. */
  addSource(fn: (occ: LuminaOccluders) => void): () => void {
    this.sources.push(fn);
    return () => {
      const i = this.sources.indexOf(fn);
      if (i >= 0) this.sources.splice(i, 1);
    };
  }

  // ---- frame (internal) ----------------------------------------------------------------------

  /** @internal called at the start of Lumina.prepare(), before the scene traversal */
  beginFrame(): void {
    this.frame++;
    for (const fn of this.sources) fn(this);
    for (const h of this.handles) this.stageHandle(h);
  }

  /** @internal scene traversal visitor: userData hooks */
  visit(o: Object3D): void {
    const ud = o.userData;
    const fn = ud.luminaOccluders as ((occ: LuminaOccluders, obj: Object3D) => void) | undefined;
    if (typeof fn === 'function') fn(this, o);
    const spec = ud.luminaOccluder as InstanceOccluderSpec | undefined;
    if (spec && typeof spec === 'object') this.stageInstances(o, spec);
  }

  /** @internal dynamic proxies (luminaDynamic) are AO-only box/sphere occluders */
  stageProxy(invWorld: Matrix4, ext: Vector4): void {
    // the DF proxies store the inverse of a rigid world transform + (half extents | radius, isSphere)
    _m.copy(invWorld).invert().decompose(_v, _q, _s);
    if (ext.w > 0.5) this.sphere(_v.x, _v.y, _v.z, ext.x, OCCLUDE_AO);
    else this.box(_v.x, _v.y, _v.z, ext.x, ext.y, ext.z, _q.x, _q.y, _q.z, _q.w, OCCLUDE_AO);
  }

  /**
   * @internal Cull to the camera frustum (grown by the largest reach), keep the `max` most
   * important (size / distance), write the GPU table. Returns the packed count.
   */
  pack(viewProjection: Matrix4, camPos: Vector3, sunDir: Vector3): number {
    const n = this.n;
    this.stats.submitted = n;
    const s = this.staged;
    const data = this.texture.image.data as Float32Array;
    if (!this.enabled || n === 0) {
      this.n = 0;
      if (this.stats.packed !== 0) this.stats.packed = 0;
      return 0;
    }
    _frustum.setFromProjectionMatrix(_vp.copy(viewProjection));
    const reach = Math.max(this.ao.distance, this.shadows.lights ? this.shadows.lightLength : 0);
    const sunLen = this.shadows.sun ? this.shadows.sunLength : 0;
    let kept = 0;
    const keys = this.keys;
    for (let i = 0; i < n; i++) {
      const o = i * F;
      boundOf(s, o, _v);
      const R = _bR;
      // sphere around the occluder + its sun shadow segment, grown by the reach
      const sx = _v.x - sunDir.x * 0.5 * sunLen, sy = _v.y - sunDir.y * 0.5 * sunLen, sz = _v.z - sunDir.z * 0.5 * sunLen;
      _sphere.center.set(sx, sy, sz);
      _sphere.radius = R + reach + 0.5 * sunLen;
      if (!_frustum.intersectsSphere(_sphere)) { keys[i] = -1; continue; }
      const d = Math.max(Math.hypot(_v.x - camPos.x, _v.y - camPos.y, _v.z - camPos.z) - R, 0.25);
      keys[i] = R / d;
      kept++;
    }
    let threshold = 0;
    if (kept > MAX_OCCLUDERS) {
      const sorted = this.sorted;
      sorted.set(keys.subarray(0, n));
      sorted.subarray(0, n).sort();
      threshold = sorted[n - MAX_OCCLUDERS];
    }
    let p = 0;
    for (let i = 0; i < n && p < MAX_OCCLUDERS; i++) {
      if (keys[i] < 0 || keys[i] < threshold) continue;
      const o = i * F;
      const t = p * OCC_TEXELS * 4;
      boundOf(s, o, _v);
      data[t] = _v.x; data[t + 1] = _v.y; data[t + 2] = _v.z; data[t + 3] = _bR;
      data[t + 4] = s[o + 2]; data[t + 5] = s[o + 3]; data[t + 6] = s[o + 4]; data[t + 7] = s[o + 5];
      data[t + 8] = s[o + 6]; data[t + 9] = s[o + 7]; data[t + 10] = s[o + 8]; data[t + 11] = s[o + 1];
      if (s[o] === 1) {
        const qx = s[o + 9], qy = s[o + 10], qz = s[o + 11];
        data[t + 12] = qx; data[t + 13] = qy; data[t + 14] = qz; data[t + 15] = Math.sqrt(Math.max(0, 1 - qx * qx - qy * qy - qz * qz));
      }
      p++;
    }
    this.n = 0;
    this.stats.packed = p;
    this.texture.needsUpdate = true;
    return p;
  }

  dispose(): void {
    this.texture.dispose();
  }

  // ---- helpers -------------------------------------------------------------------------------

  private stageHandle(h: OccluderHandle): void {
    if (!h.visible) return;
    const par = h.parent;
    if (par) par.updateWorldMatrix(true, false);
    if (h.type === 'box') {
      _v.copy(h.position);
      _q.copy(h.quaternion);
      _s.copy(h.halfSize);
      if (par) {
        _v.applyMatrix4(par.matrixWorld);
        par.matrixWorld.decompose(_v2, _qp, _sp);
        _q.premultiply(_qp);
        _s.multiply(_sp);
      }
      this.box(_v.x, _v.y, _v.z, _s.x, _s.y, _s.z, _q.x, _q.y, _q.z, _q.w, h.flags);
      return;
    }
    _v.copy(h.position);
    _v2.copy(h.type === 'sphere' ? h.position : h.end);
    let r = h.radius;
    if (par) {
      _v.applyMatrix4(par.matrixWorld);
      _v2.applyMatrix4(par.matrixWorld);
      r *= par.matrixWorld.getMaxScaleOnAxis();
    }
    this.capsule(_v.x, _v.y, _v.z, _v2.x, _v2.y, _v2.z, r, h.flags);
  }

  private stageInstances(o: Object3D, spec: InstanceOccluderSpec): void {
    this.sType = spec.type ?? 'capsule';
    this.sR = spec.radius ?? 0.3;
    this.sH = spec.height ?? 1.7;
    const off = spec.offset, hs = spec.halfSize;
    this.sOff[0] = off ? off[0] : 0; this.sOff[1] = off ? off[1] : 0; this.sOff[2] = off ? off[2] : 0;
    this.sHalf[0] = hs ? hs[0] : 0.5; this.sHalf[1] = hs ? hs[1] : 0.5; this.sHalf[2] = hs ? hs[2] : 0.5;
    this.sFlags = spec.flags ?? OCCLUDE_ALL;
    this.sWorld = o.matrixWorld;
    const im = o as unknown as { isInstancedMesh?: boolean; count: number; instanceMatrix: { array: ArrayLike<number> } };
    const geo = (o as unknown as { geometry?: { isInstancedBufferGeometry?: boolean; instanceCount?: number; getAttribute?: (n: string) => unknown } }).geometry;
    if (im.isInstancedMesh) {
      if (this.seen.get(im.instanceMatrix) === this.frame) return;
      this.seen.set(im.instanceMatrix, this.frame);
      const a = im.instanceMatrix.array as number[];
      for (let i = 0; i < im.count; i++) this.emitInstance(_m.fromArray(a, i * 16), 0, 0, 0);
      return;
    }
    if (spec.attribute && geo?.isInstancedBufferGeometry && geo.getAttribute) {
      const attr = geo.getAttribute(spec.attribute) as (BufferAttribute | InterleavedBufferAttribute) | undefined;
      if (!attr) return;
      const key = (attr as InterleavedBufferAttribute).isInterleavedBufferAttribute ? (attr as InterleavedBufferAttribute).data : attr;
      if (this.seen.get(key) === this.frame) return;
      this.seen.set(key, this.frame);
      const cnt = Math.min(geo.instanceCount ?? attr.count, attr.count);
      for (let i = 0; i < cnt; i++) this.emitInstance(null, attr.getX(i), attr.getY(i), attr.getZ(i));
      return;
    }
    this.emitInstance(null, 0, 0, 0);
  }

  /** One occluder from the current template at instance-space origin (px, py, pz). */
  private emitInstance(m: Matrix4 | null, px: number, py: number, pz: number): void {
    const mw = this.sWorld, off = this.sOff, r = this.sR, type = this.sType;
    if (type === 'box') {
      _v.set(px + off[0], py + off[1], pz + off[2]);
      if (m) { _v.applyMatrix4(m); m.decompose(_v2, _q, _s); } else { _q.identity(); _s.set(1, 1, 1); }
      _v.applyMatrix4(mw);
      mw.decompose(_v2, _qp, _sp);
      _q.premultiply(_qp);
      _s.multiply(_sp);
      const h = this.sHalf;
      this.box(_v.x, _v.y, _v.z, h[0] * _s.x, h[1] * _s.y, h[2] * _s.z, _q.x, _q.y, _q.z, _q.w, this.sFlags);
      return;
    }
    const cap = type === 'capsule';
    _v.set(px + off[0], py + off[1] + (cap ? r : 0), pz + off[2]);
    _v2.set(px + off[0], py + off[1] + (cap ? Math.max(r, this.sH - r) : 0), pz + off[2]);
    let sc = 1;
    if (m) { _v.applyMatrix4(m); _v2.applyMatrix4(m); sc = m.getMaxScaleOnAxis(); }
    _v.applyMatrix4(mw); _v2.applyMatrix4(mw);
    sc *= mw.getMaxScaleOnAxis();
    this.capsule(_v.x, _v.y, _v.z, _v2.x, _v2.y, _v2.z, r * sc, this.sFlags);
  }
}

const _qp = new Quaternion();
const _sp = new Vector3();
let _bR = 0;
const _sphere = new Sphere();

/** Bounding sphere of staged occluder at offset o -> (out, _bR). */
function boundOf(s: Float32Array, o: number, out: Vector3): void {
  if (s[o] === 1) {
    out.set(s[o + 2], s[o + 3], s[o + 4]);
    _bR = Math.hypot(s[o + 6], s[o + 7], s[o + 8]);
  } else {
    const ax = s[o + 2], ay = s[o + 3], az = s[o + 4], bx = s[o + 6], by = s[o + 7], bz = s[o + 8];
    out.set((ax + bx) * 0.5, (ay + by) * 0.5, (az + bz) * 0.5);
    _bR = 0.5 * Math.hypot(bx - ax, by - ay, bz - az) + s[o + 5];
  }
}

function toV3(v: Vec3Like, out: Vector3): Vector3 {
  if (Array.isArray(v)) return out.set(v[0], v[1], v[2]);
  const o = v as { x: number; y: number; z: number };
  return out.set(o.x, o.y, o.z);
}
