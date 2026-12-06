/**
 * Collects static triangles (world space) + a compact material table for the voxeliser,
 * and dynamic objects for the analytic proxy list.
 *
 * Per-object flags (object.userData):
 *   luminaIgnore          skip this object and its children entirely
 *   luminaDynamic         not voxelised; stamped every frame as an analytic proxy
 *                         (rounded box from geometry bounds lifted by the estimated ground
 *                         clearance, or sphere for SphereGeometry)
 *   luminaProxyLift       dynamic box proxies: ground clearance (local units) overriding the
 *                         estimate (0 for crates / boxes that sit flat)
 *   luminaProxyGeometry   BufferGeometry voxelised instead of the render geometry
 *                         (use for Strata virtual geometry, instanced crowds, high-poly cars)
 *   luminaAlbedo          Color / hex overriding the material albedo used for bounce light
 *   luminaEmissive        Color / hex (linear radiance) overriding the emission
 *   luminaThickness       metres; thickness of an emitter (thin tubes are scaled down)
 *   luminaEmissiveGroup   1..15: emission in the radiance volume is scaled at runtime by
 *                         lumina.emissiveGroups[k] (blinking signs, headlights) - no re-voxelise
 */
import {
  Box3,
  BufferGeometry,
  Color,
  DoubleSide,
  Matrix4,
  Quaternion,
  SRGBColorSpace,
  Sphere,
  Vector3,
} from 'three';
import type { InstancedMesh, Material, Mesh, Object3D, Texture } from 'three';

export interface ExtractedScene {
  positions: Float32Array;
  triMats: Uint32Array;
  mats: Float32Array;
  triangles: number;
  bounds: Box3;
}

export interface DynamicProxy {
  object: Object3D;
  sphere: boolean;
  center: Vector3; // local
  halfExtents: Vector3; // local
  radius: number; // local (sphere)
  /** box: corner rounding radius (local units) of the soft core shape */
  rounding: number;
}

/**
 * Shape of a dynamic box proxy: the bounding box is a poor stand-in for e.g. a car (wheels reach
 * the ground, the body does not), so the proxy is a rounded "core" box lifted off the bottom by an
 * estimated ground clearance (override: `userData.luminaProxyLift`, local units). Ground under the
 * object then lies *outside* the proxy and gets soft occlusion instead of a hard-edged footprint.
 * Clearance = 40th percentile of the per-column lowest vertex over an 8x8 footprint grid.
 */
function proxyLift(geom: BufferGeometry, box: Box3, override: unknown): number {
  const sy = box.max.y - box.min.y;
  if (typeof override === 'number') return Math.min(Math.max(override, 0), 0.9 * sy);
  const pos = geom.getAttribute('position');
  if (!pos || sy <= 0) return 0;
  const G = 8, lo = new Float32Array(G * G).fill(Infinity);
  const sx = Math.max(box.max.x - box.min.x, 1e-6), sz = Math.max(box.max.z - box.min.z, 1e-6);
  for (let i = 0; i < pos.count; i++) {
    const gx = Math.min(G - 1, Math.floor(((pos.getX(i) - box.min.x) / sx) * G));
    const gz = Math.min(G - 1, Math.floor(((pos.getZ(i) - box.min.z) / sz) * G));
    const k = gz * G + gx;
    lo[k] = Math.min(lo[k], pos.getY(i) - box.min.y);
  }
  const vals = Array.from(lo).filter(Number.isFinite).sort((a, b) => a - b);
  if (vals.length < 4) return 0;
  return Math.min(vals[Math.floor(vals.length * 0.4)], 0.35 * sy);
}

const avgCache = new WeakMap<Texture, Color | null>();
let avgCanvas: OffscreenCanvas | HTMLCanvasElement | null = null;

/** Average colour of a texture image (linear), cached. Null if unavailable (e.g. not loaded). */
export function textureAverage(tex: Texture | null | undefined): Color | null {
  if (!tex) return null;
  if (avgCache.has(tex)) return avgCache.get(tex)!;
  const img = tex.image as { width?: number; height?: number; data?: ArrayLike<number> } | undefined;
  let out: Color | null = null;
  try {
    if (img && img.data && img.width && img.height) {
      const d = img.data;
      const ch = Math.max(1, Math.round(d.length / (img.width * img.height)));
      const step = Math.max(1, Math.floor(d.length / ch / 4096));
      let r = 0, g = 0, b = 0, n = 0;
      const scale = d instanceof Uint8Array || d instanceof Uint8ClampedArray ? 1 / 255 : 1;
      for (let i = 0; i < d.length / ch; i += step) {
        r += d[i * ch] * scale; g += d[i * ch + Math.min(1, ch - 1)] * scale; b += d[i * ch + Math.min(2, ch - 1)] * scale; n++;
      }
      out = new Color(r / n, g / n, b / n);
    } else if (img && img.width && img.height && typeof document !== 'undefined') {
      avgCanvas ??= typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(8, 8) : document.createElement('canvas');
      avgCanvas.width = avgCanvas.height = 8;
      const c2d = avgCanvas.getContext('2d') as CanvasRenderingContext2D | null;
      if (c2d) {
        c2d.drawImage(img as unknown as CanvasImageSource, 0, 0, 8, 8);
        const px = c2d.getImageData(0, 0, 8, 8).data;
        let r = 0, g = 0, b = 0;
        for (let i = 0; i < 64; i++) { r += px[i * 4]; g += px[i * 4 + 1]; b += px[i * 4 + 2]; }
        out = new Color(r / 64 / 255, g / 64 / 255, b / 64 / 255);
      }
    }
    if (out && tex.colorSpace === SRGBColorSpace) out.convertSRGBToLinear();
  } catch {
    out = null;
  }
  avgCache.set(tex, out);
  return out;
}

interface MatEntry {
  albedo: Color;
  emissive: Color;
  doubleSided: boolean;
  thickness: number;
  group: number;
}

function materialEntry(obj: Object3D, mat: Material, thickness: () => number): MatEntry {
  const m = mat as Material & {
    color?: Color; map?: Texture | null; emissive?: Color; emissiveIntensity?: number; emissiveMap?: Texture | null;
  };
  const albedo = new Color(0.5, 0.5, 0.5);
  if (obj.userData.luminaAlbedo !== undefined) albedo.set(obj.userData.luminaAlbedo);
  else if (m.color) {
    albedo.copy(m.color);
    const avg = textureAverage(m.map);
    if (avg) albedo.multiply(avg);
  }
  const emissive = new Color(0, 0, 0);
  if (obj.userData.luminaEmissive !== undefined) emissive.set(obj.userData.luminaEmissive);
  else if (m.emissive) {
    emissive.copy(m.emissive).multiplyScalar(m.emissiveIntensity ?? 1);
    const avg = textureAverage(m.emissiveMap);
    if (avg) emissive.multiply(avg);
  }
  const isEmissive = Math.max(emissive.r, emissive.g, emissive.b) > 1e-4;
  return {
    albedo,
    emissive,
    doubleSided: mat.side === DoubleSide,
    group: Math.max(0, Math.min(15, Math.floor((obj.userData.luminaEmissiveGroup ?? mat.userData?.luminaEmissiveGroup ?? 0) as number))),
    thickness: isEmissive ? (obj.userData.luminaThickness as number | undefined) ?? thickness() : 1,
  };
}

const _v = new Vector3();
const _a = new Vector3(), _b = new Vector3(), _c = new Vector3();
const _m = new Matrix4();
const _im = new Matrix4();

function isSkipped(o: Object3D): boolean {
  for (let p: Object3D | null = o; p; p = p.parent) if (p.userData.luminaIgnore || !p.visible) return true;
  return false;
}

/** Estimate the thickness of a (possibly thin) emitter: 4V/A for closed-ish meshes, clamped by bbox. */
function estimateThickness(geom: BufferGeometry, matrices: Matrix4[]): number {
  const pos = geom.getAttribute('position');
  if (!pos) return 1;
  const idx = geom.index;
  const m = matrices[0];
  const tri = idx ? idx.count / 3 : pos.count / 3;
  const box = new Box3();
  const centroid = new Vector3();
  for (let i = 0; i < pos.count; i++) {
    _v.fromBufferAttribute(pos, i).applyMatrix4(m);
    box.expandByPoint(_v);
    centroid.add(_v);
  }
  centroid.divideScalar(Math.max(1, pos.count));
  let vol = 0, area = 0;
  for (let t = 0; t < tri; t++) {
    const i0 = idx ? idx.getX(t * 3) : t * 3, i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1, i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
    _a.fromBufferAttribute(pos, i0).applyMatrix4(m).sub(centroid);
    _b.fromBufferAttribute(pos, i1).applyMatrix4(m).sub(centroid);
    _c.fromBufferAttribute(pos, i2).applyMatrix4(m).sub(centroid);
    vol += _a.dot(_v.copy(_b).cross(_c)) / 6;
    _b.sub(_a); _c.sub(_a);
    area += _v.copy(_b).cross(_c).length() * 0.5;
  }
  const size = box.getSize(new Vector3());
  const bboxMin = Math.min(size.x, size.y, size.z);
  const est = area > 0 ? (4 * Math.abs(vol)) / area : bboxMin;
  return Math.max(0.005, Math.min(bboxMin > 0 ? bboxMin : est, est > 0 ? est : bboxMin));
}

export function extractScene(root: Object3D): { scene: ExtractedScene; dynamics: DynamicProxy[] } {
  root.updateMatrixWorld(true);
  const chunks: Float32Array[] = [];
  const matChunks: Uint32Array[] = [];
  const mats: MatEntry[] = [];
  const matIndex = new Map<string, number>();
  const dynamics: DynamicProxy[] = [];
  const bounds = new Box3();
  let total = 0;

  const addMat = (key: string, make: () => MatEntry): number => {
    let i = matIndex.get(key);
    if (i === undefined) {
      i = mats.length;
      mats.push(make());
      matIndex.set(key, i);
    }
    return i;
  };

  root.traverse((obj) => {
    const mesh = obj as Mesh;
    if (!(mesh as unknown as { isMesh?: boolean }).isMesh) return;
    if ((mesh as unknown as { isSkinnedMesh?: boolean }).isSkinnedMesh) return;
    if (isSkipped(mesh)) return;
    const materials = (Array.isArray(mesh.material) ? mesh.material : [mesh.material]) as Material[];
    const first = materials[0];
    if (!first || !first.visible) return;
    if (first.transparent && ((first as Material & { opacity?: number }).opacity ?? 1) < 0.5) return;

    const geom = (mesh.userData.luminaProxyGeometry as BufferGeometry | undefined) ?? mesh.geometry;
    if (mesh.userData.luminaDynamic) {
      if (!geom.boundingBox) geom.computeBoundingBox();
      if (!geom.boundingSphere) geom.computeBoundingSphere();
      const sphere = geom.type === 'SphereGeometry' || geom.type === 'IcosahedronGeometry';
      const bb = geom.boundingBox!;
      const lift = sphere ? 0 : proxyLift(geom, bb, mesh.userData.luminaProxyLift);
      const center = sphere ? geom.boundingSphere!.center.clone() : bb.getCenter(new Vector3());
      const halfExtents = bb.getSize(new Vector3()).multiplyScalar(0.5);
      center.y += lift * 0.5;
      halfExtents.y -= lift * 0.5;
      dynamics.push({
        object: mesh,
        sphere,
        center,
        halfExtents,
        radius: geom.boundingSphere!.radius,
        rounding: 0.35 * Math.min(halfExtents.x, halfExtents.y, halfExtents.z),
      });
      return;
    }
    const pos = geom.getAttribute('position');
    if (!pos) return;
    const index = geom.index;

    // instance matrices
    const inst = mesh as unknown as InstancedMesh;
    const matrices: Matrix4[] = [];
    if ((inst as unknown as { isInstancedMesh?: boolean }).isInstancedMesh) {
      for (let i = 0; i < inst.count; i++) {
        inst.getMatrixAt(i, _im);
        matrices.push(new Matrix4().multiplyMatrices(mesh.matrixWorld, _im));
      }
    } else matrices.push(mesh.matrixWorld);
    if (matrices.length === 0) return;

    let thick = -1;
    const thickness = () => (thick >= 0 ? thick : (thick = estimateThickness(geom, matrices)));

    // groups -> material ids
    const groups = geom.groups.length > 0 && Array.isArray(mesh.material)
      ? geom.groups
      : [{ start: 0, count: index ? index.count : pos.count, materialIndex: 0 }];
    const triCount = groups.reduce((s, g) => s + Math.floor(Math.min(g.count, (index ? index.count : pos.count) - g.start) / 3), 0);
    const out = new Float32Array(triCount * 9 * matrices.length);
    const outMat = new Uint32Array(triCount * matrices.length);
    let o = 0;
    for (const m of matrices) {
      const flip = m.determinant() < 0;
      for (const g of groups) {
        const mat = materials[g.materialIndex ?? 0] ?? first;
        if (!mat || !mat.visible) continue;
        const emissiveObj = !!(mat as Material & { emissive?: Color }).emissive &&
          ((mat as Material & { emissive: Color }).emissive.getHex() !== 0 || obj.userData.luminaEmissive !== undefined);
        const key = mat.uuid + (emissiveObj || obj.userData.luminaAlbedo !== undefined ? '|' + mesh.uuid : '');
        const mi = addMat(key, () => materialEntry(mesh, mat, thickness));
        const end = Math.min(g.start + g.count, index ? index.count : pos.count);
        for (let i = g.start; i + 2 < end; i += 3) {
          const i0 = index ? index.getX(i) : i;
          const i1 = index ? index.getX(i + (flip ? 2 : 1)) : i + (flip ? 2 : 1);
          const i2 = index ? index.getX(i + (flip ? 1 : 2)) : i + (flip ? 1 : 2);
          _a.fromBufferAttribute(pos, i0).applyMatrix4(m);
          _b.fromBufferAttribute(pos, i1).applyMatrix4(m);
          _c.fromBufferAttribute(pos, i2).applyMatrix4(m);
          out[o * 9] = _a.x; out[o * 9 + 1] = _a.y; out[o * 9 + 2] = _a.z;
          out[o * 9 + 3] = _b.x; out[o * 9 + 4] = _b.y; out[o * 9 + 5] = _b.z;
          out[o * 9 + 6] = _c.x; out[o * 9 + 7] = _c.y; out[o * 9 + 8] = _c.z;
          bounds.expandByPoint(_a); bounds.expandByPoint(_b); bounds.expandByPoint(_c);
          outMat[o] = mi;
          o++;
        }
      }
    }
    chunks.push(out.subarray(0, o * 9));
    matChunks.push(outMat.subarray(0, o));
    total += o;
  });

  const positions = new Float32Array(total * 9);
  const triMats = new Uint32Array(total);
  let off = 0;
  for (let i = 0; i < chunks.length; i++) {
    positions.set(chunks[i], off * 9);
    triMats.set(matChunks[i], off);
    off += matChunks[i].length;
  }
  const matArr = new Float32Array(Math.max(1, mats.length) * 8);
  mats.forEach((m, i) => {
    matArr.set([m.albedo.r, m.albedo.g, m.albedo.b, m.emissive.r, m.emissive.g, m.emissive.b, (m.doubleSided ? 1 : 0) | (m.group << 1), m.thickness], i * 8);
  });
  return { scene: { positions, triMats, mats: matArr, triangles: total, bounds }, dynamics };
}

const _pos = new Vector3(), _quat = new Quaternion(), _scl = new Vector3();
const _sph = new Sphere();

/** Fill proxy uniforms (world->local rigid transform + metric extents) for dynamic objects. */
export function updateProxies(list: DynamicProxy[], mats: Matrix4[], exts: { set(x: number, y: number, z: number, w: number): unknown }[], max: number): number {
  let n = 0;
  for (const p of list) {
    if (n >= max) break;
    if (isSkipped(p.object)) continue;
    p.object.updateWorldMatrix(true, false);
    p.object.matrixWorld.decompose(_pos, _quat, _scl);
    const sx = Math.abs(_scl.x), sy = Math.abs(_scl.y), sz = Math.abs(_scl.z);
    if (p.sphere) {
      _sph.center.copy(p.center).applyMatrix4(p.object.matrixWorld);
      const r = p.radius * Math.max(sx, sy, sz);
      mats[n].makeTranslation(-_sph.center.x, -_sph.center.y, -_sph.center.z);
      exts[n].set(r, r, r, 1);
    } else {
      // world centre of the box
      _v.copy(p.center).applyMatrix4(p.object.matrixWorld);
      _m.compose(_v, _quat, _a.set(1, 1, 1));
      mats[n].copy(_m).invert();
      // w <= 0: box, -w = corner rounding (metres)
      exts[n].set(p.halfExtents.x * sx, p.halfExtents.y * sy, p.halfExtents.z * sz, -p.rounding * Math.min(sx, sy, sz));
    }
    n++;
  }
  return n;
}
