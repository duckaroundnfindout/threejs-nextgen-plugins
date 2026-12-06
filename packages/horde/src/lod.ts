/**
 * Automatic LODs via the Rust quadric half-edge-collapse simplifier (see simplify.rs).
 *
 * Per level:
 *  1. tiny disconnected components (rivets, bolts...) below `minComponent * size` are dropped,
 *  2. the mesh is simplified with uv / colour / skin seams respected but *normal* seams ignored
 *     (low-poly faceted assets are nothing but normal seams, which would lock every vertex),
 *  3. normals are regenerated with a crease angle, so faceted models stay faceted and smooth
 *     ones stay smooth.
 * Skinned parts pass joints/weights so welding and collapses respect skinning; attributes are
 * never interpolated (half-edge collapse), so LODs cannot produce garbage weights.
 */
import { BufferAttribute, BufferGeometry, Vector3, type TypedArray } from 'three';
import type { HordeWasm } from './wasm';

export interface LodLevel {
  /** Target fraction of the base triangle count. */
  ratio: number;
  /** Max geometric error as a fraction of the mesh size (height). */
  error: number;
  /** Crease angle (degrees) for the regenerated normals. Ignored for level 0. */
  crease?: number;
  /** Drop disconnected components smaller than this fraction of the mesh size. */
  minComponent?: number;
}

export const DEFAULT_LODS: LodLevel[] = [
  { ratio: 1, error: 0 },
  { ratio: 0.4, error: 0.012, crease: 40, minComponent: 0.025 },
  { ratio: 0.14, error: 0.035, crease: 50, minComponent: 0.06 },
  { ratio: 0.05, error: 0.09, crease: 60, minComponent: 0.12 },
];

export interface SimplifyResult {
  geometry: BufferGeometry;
  error: number;
  triangles: number;
}

const _a = new Vector3();
const _b = new Vector3();
const _c = new Vector3();

/** Position(+skin)-welded vertex ids. */
function weld(pos: Float32Array, skinKey: Uint32Array | null): Int32Array {
  const nv = pos.length / 3;
  const map = new Map<string, number>();
  const out = new Int32Array(nv);
  for (let v = 0; v < nv; v++) {
    const k = `${pos[v * 3]},${pos[v * 3 + 1]},${pos[v * 3 + 2]},${skinKey ? skinKey[v] : 0}`;
    let id = map.get(k);
    if (id === undefined) {
      id = map.size;
      map.set(k, id);
    }
    out[v] = id;
  }
  return out;
}

function dropSmallComponents(pos: Float32Array, idx: Uint32Array, welded: Int32Array, minSize: number): Uint32Array {
  if (minSize <= 0) return idx;
  const n = welded.reduce((m, v) => Math.max(m, v), 0) + 1;
  const parent = new Int32Array(n).map((_, i) => i);
  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (let i = 0; i < idx.length; i += 3) {
    const a = find(welded[idx[i]]), b = find(welded[idx[i + 1]]), c = find(welded[idx[i + 2]]);
    parent[a] = b;
    parent[find(b)] = find(c);
  }
  const box = new Map<number, number[]>();
  for (let i = 0; i < idx.length; i++) {
    const v = idx[i];
    const r = find(welded[v]);
    let bb = box.get(r);
    if (!bb) box.set(r, (bb = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]));
    const x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
    bb[0] = Math.min(bb[0], x); bb[1] = Math.min(bb[1], y); bb[2] = Math.min(bb[2], z);
    bb[3] = Math.max(bb[3], x); bb[4] = Math.max(bb[4], y); bb[5] = Math.max(bb[5], z);
  }
  const keep = new Set<number>();
  for (const [r, bb] of box) if (Math.hypot(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) >= minSize) keep.add(r);
  if (keep.size === 0) return idx;
  const out: number[] = [];
  for (let i = 0; i < idx.length; i += 3) if (keep.has(find(welded[idx[i]]))) out.push(idx[i], idx[i + 1], idx[i + 2]);
  return Uint32Array.from(out);
}

/**
 * @param metricPositions optional positions (3 floats per vertex) to measure error / components /
 *   creases in, when the `position` attribute is not in one consistent space (skinned bind space).
 */
export function simplifyGeometry(wasm: HordeWasm, geo: BufferGeometry, level: LodLevel, size: number, metricPositions?: Float32Array): SimplifyResult {
  const e = wasm.exports;
  const pos = geo.getAttribute('position');
  const uv = geo.getAttribute('uv');
  const col = geo.getAttribute('hordeColor') ?? geo.getAttribute('color');
  const joints = geo.getAttribute('hordeJoints');
  const weights = geo.getAttribute('hordeWeights');
  const nv = pos.count;
  const index = geo.getIndex();
  let idx: Uint32Array = index ? Uint32Array.from(index.array as ArrayLike<number>) : Uint32Array.from({ length: nv }, (_, i) => i);
  const baseTris = idx.length / 3;

  // skin signature (weld key) + dominant joint
  const key = new Uint32Array(nv);
  const dominant = new Uint32Array(nv);
  if (joints && weights) {
    for (let v = 0; v < nv; v++) {
      let h = 2166136261;
      let best = 0;
      let bw = -1;
      for (let k = 0; k < 4; k++) {
        const w = weights.getComponent(v, k);
        const j = joints.getComponent(v, k);
        if (w > bw) { bw = w; best = j; }
        h = Math.imul(h ^ (w > 0 ? j : 0xffff), 16777619);
        h = Math.imul(h ^ Math.round(w * 255), 16777619);
      }
      key[v] = h >>> 0;
      dominant[v] = best;
    }
  }
  let posArr = metricPositions;
  if (!posArr) {
    posArr = new Float32Array(nv * 3);
    for (let v = 0; v < nv; v++) {
      posArr[v * 3] = pos.getX(v);
      posArr[v * 3 + 1] = pos.getY(v);
      posArr[v * 3 + 2] = pos.getZ(v);
    }
  }
  const welded = weld(posArr, key);
  idx = dropSmallComponents(posArr, idx, welded, (level.minComponent ?? 0) * size);

  // wedge attributes: uv / colour must match exactly; normals are regenerated afterwards
  const stride = 6;
  const attrs = new Float32Array(nv * stride);
  for (let v = 0; v < nv; v++) {
    const o = v * stride;
    if (uv) {
      attrs[o] = uv.getX(v);
      attrs[o + 1] = uv.getY(v);
    }
    if (col) for (let k = 0; k < col.itemSize; k++) attrs[o + 2 + k] = col.getComponent(v, k);
  }
  const target = Math.max(3, Math.floor(baseTris * level.ratio) * 3);
  const pPos = wasm.copyIn(posArr);
  const pAttr = wasm.copyIn(attrs);
  const pKey = wasm.copyIn(key);
  const pJoint = wasm.copyIn(dominant);
  const pIdx = wasm.copyIn(idx);
  const pOut = e.alloc(Math.max(4, idx.byteLength));
  const n = e.simplify_mesh(pPos, nv, pAttr, stride, 1e-5, pKey, pJoint, pIdx, idx.length, target, level.error * size, 0.5, 0, pOut);
  const out = wasm.u32(pOut, n).slice();
  const err = e.simplify_last_error();
  wasm.free(pPos, posArr.byteLength);
  wasm.free(pAttr, attrs.byteLength);
  wasm.free(pKey, key.byteLength);
  wasm.free(pJoint, dominant.byteLength);
  wasm.free(pIdx, idx.byteLength);
  wasm.free(pOut, Math.max(4, idx.byteLength));

  const g = level.crease !== undefined && geo.getAttribute('normal') ? creaseNormals(geo, out, welded, level.crease, posArr) : compact(geo, out);
  return { geometry: g, error: err, triangles: n / 3 };
}

/**
 * Rebuild the vertex buffer for `indices` with normals regenerated per corner from the
 * area-weighted normals of adjacent faces within `creaseDeg` (hard edges beyond that).
 */
export function creaseNormals(geo: BufferGeometry, indices: Uint32Array, welded: Int32Array, creaseDeg: number, metric?: Float32Array): BufferGeometry {
  const pos = geo.getAttribute('position');
  const nt = indices.length / 3;
  const fn = new Float32Array(nt * 3); // area-weighted, in the attribute's (bind) space
  const fu = new Float32Array(nt * 3); // unit, in the metric space (crease tests)
  for (let t = 0; t < nt; t++) {
    _a.fromBufferAttribute(pos, indices[t * 3]);
    _b.fromBufferAttribute(pos, indices[t * 3 + 1]);
    _c.fromBufferAttribute(pos, indices[t * 3 + 2]);
    _b.sub(_a);
    _c.sub(_a);
    _b.cross(_c);
    const lb = _b.length() || 1;
    fn[t * 3] = _b.x / lb; fn[t * 3 + 1] = _b.y / lb; fn[t * 3 + 2] = _b.z / lb;
    if (metric) {
      const i0 = indices[t * 3] * 3, i1 = indices[t * 3 + 1] * 3, i2 = indices[t * 3 + 2] * 3;
      _a.set(metric[i0], metric[i0 + 1], metric[i0 + 2]);
      _b.set(metric[i1], metric[i1 + 1], metric[i1 + 2]).sub(_a);
      _c.set(metric[i2], metric[i2 + 1], metric[i2 + 2]).sub(_a);
      _b.cross(_c);
    } else _b.set(fn[t * 3], fn[t * 3 + 1], fn[t * 3 + 2]).multiplyScalar(lb);
    // area weight from the metric space, direction from the bind space
    const area = _b.length();
    fn[t * 3] *= area; fn[t * 3 + 1] *= area; fn[t * 3 + 2] *= area;
    const l = area || 1;
    fu[t * 3] = _b.x / l; fu[t * 3 + 1] = _b.y / l; fu[t * 3 + 2] = _b.z / l;
  }
  const incident = new Map<number, number[]>();
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) {
    const w = welded[indices[t * 3 + k]];
    let l = incident.get(w);
    if (!l) incident.set(w, (l = []));
    l.push(t);
  }
  const cosT = Math.cos((creaseDeg * Math.PI) / 180);
  // new vertices: (source vertex, quantised normal)
  const vmap = new Map<string, number>();
  const src: number[] = [];
  const nrm: number[] = [];
  const newIdx = new Uint32Array(indices.length);
  for (let t = 0; t < nt; t++) {
    for (let k = 0; k < 3; k++) {
      const v = indices[t * 3 + k];
      let nx = 0, ny = 0, nz = 0;
      for (const u of incident.get(welded[v])!) {
        if (fu[t * 3] * fu[u * 3] + fu[t * 3 + 1] * fu[u * 3 + 1] + fu[t * 3 + 2] * fu[u * 3 + 2] >= cosT) {
          nx += fn[u * 3]; ny += fn[u * 3 + 1]; nz += fn[u * 3 + 2];
        }
      }
      const l = Math.hypot(nx, ny, nz) || 1;
      nx /= l; ny /= l; nz /= l;
      const key = `${v}|${Math.round(nx * 512)},${Math.round(ny * 512)},${Math.round(nz * 512)}`;
      let id = vmap.get(key);
      if (id === undefined) {
        id = src.length;
        vmap.set(key, id);
        src.push(v);
        nrm.push(nx, ny, nz);
      }
      newIdx[t * 3 + k] = id;
    }
  }
  const out = new BufferGeometry();
  for (const name of Object.keys(geo.attributes)) {
    if (name === 'normal') continue;
    const a = geo.getAttribute(name) as BufferAttribute;
    const size = a.itemSize;
    const Ctor = (a.array as TypedArray).constructor as new (n: number) => TypedArray;
    const arr = new Ctor(src.length * size);
    for (let i = 0; i < src.length; i++) for (let c = 0; c < size; c++) arr[i * size + c] = a.getComponent(src[i], c);
    out.setAttribute(name, new BufferAttribute(arr, size, a.normalized));
  }
  out.setAttribute('normal', new BufferAttribute(new Float32Array(nrm), 3));
  out.setIndex(new BufferAttribute(src.length > 65535 ? newIdx : Uint16Array.from(newIdx), 1));
  return out;
}

/** Keep only referenced vertices (in first-use order, which is cache friendly). */
export function compact(geo: BufferGeometry, indices: Uint32Array): BufferGeometry {
  const remap = new Int32Array(geo.getAttribute('position').count).fill(-1);
  const order: number[] = [];
  const newIdx = new Uint32Array(indices.length);
  for (let i = 0; i < indices.length; i++) {
    const v = indices[i];
    if (remap[v] < 0) {
      remap[v] = order.length;
      order.push(v);
    }
    newIdx[i] = remap[v];
  }
  const out = new BufferGeometry();
  for (const name of Object.keys(geo.attributes)) {
    const a = geo.getAttribute(name) as BufferAttribute;
    const size = a.itemSize;
    const Ctor = (a.array as TypedArray).constructor as new (n: number) => TypedArray;
    const arr = new Ctor(order.length * size);
    for (let k = 0; k < order.length; k++) for (let c = 0; c < size; c++) arr[k * size + c] = a.getComponent(order[k], c);
    out.setAttribute(name, new BufferAttribute(arr, size, a.normalized));
  }
  out.setIndex(new BufferAttribute(order.length > 65535 ? newIdx : Uint16Array.from(newIdx), 1));
  return out;
}
