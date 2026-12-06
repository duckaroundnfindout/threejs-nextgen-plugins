import { BufferAttribute, BufferGeometry, Matrix4, Mesh, Sphere, Vector3, type Material } from 'three';
import { H, clusterLevels, parseHeader, type StrataBlobInfo } from './format';
import type { StrataWasm } from './wasm';

export interface StrataAssetInfo extends StrataBlobInfo {
  /** Wall-clock build time in ms (0 when loaded from a blob / cache). */
  buildMs: number;
  /** True when the blob came from the IndexedDB cache. */
  cached: boolean;
}

/**
 * A built, GPU-ready virtualized mesh. Geometry buffers are shared by every {@link StrataMesh}
 * (and every instance) that uses the asset; each mesh only owns its per-instance cut.
 *
 * Vertex format (quantised): position snorm16x4, normal snorm8x4, optional uv f32x2, optional
 * colour unorm8x4. Positions are in a normalised [-1,1] box; `dequant` maps them back to object
 * space (StrataMesh folds it into its per-instance matrices, so materials never notice).
 */
export class StrataAsset {
  readonly geometry: BufferGeometry;
  readonly info: StrataAssetInfo;
  /** object space <- quantised space (uniform scale + translation) */
  readonly dequant = new Matrix4();
  /** Object-space bounding sphere. */
  readonly boundingSphere: Sphere;
  /** DAG level per cluster (0 = full detail), for debug views. */
  readonly clusterLevel: Uint32Array;
  /** @internal wasm runtime asset id */
  readonly runtimeId: number;
  /** @internal */
  readonly wasm: StrataWasm;
  private blob: ArrayBuffer | null;
  private selCopy: ArrayBuffer | null = null;
  private readonly selEnd: number;
  private refGeometry: BufferGeometry | null = null;
  private disposed = false;

  constructor(wasm: StrataWasm, blob: ArrayBuffer, extra: { buildMs?: number; cached?: boolean } = {}) {
    const { hdr, info } = parseHeader(blob);
    this.wasm = wasm;
    this.blob = blob;
    this.info = { ...info, buildMs: extra.buildMs ?? 0, cached: extra.cached ?? false };
    // runtime part -> wasm
    const selEnd = hdr[H.SEL_END];
    this.selEnd = selEnd;
    const ptr = wasm.copyIn(new Uint8Array(blob, 0, selEnd));
    this.runtimeId = wasm.exports.rt_asset_load(ptr, selEnd);
    wasm.free(ptr, selEnd);
    if (this.runtimeId < 0) throw new Error('strata: failed to load asset into the runtime');

    const nv = info.vertexCount;
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Int16Array(blob, hdr[H.OFF_POSITIONS], nv * 4), 4, true));
    g.setAttribute('normal', new BufferAttribute(new Int8Array(blob, hdr[H.OFF_NORMALS], nv * 4), 4, true));
    if (info.hasUvs) g.setAttribute('uv', new BufferAttribute(new Float32Array(blob, hdr[H.OFF_UVS], nv * 2), 2));
    if (info.hasColors) g.setAttribute('color', new BufferAttribute(new Uint8Array(blob, hdr[H.OFF_COLORS], nv * 4), 4, true));
    g.setIndex(new BufferAttribute(new Uint32Array(blob, hdr[H.OFF_INDICES], info.indexCount), 1));
    const [qx, qy, qz, qs] = info.quant;
    this.dequant.makeScale(qs, qs, qs).setPosition(qx, qy, qz);
    const [bx, by, bz, br] = info.bounds;
    this.boundingSphere = new Sphere(new Vector3(bx, by, bz), br);
    // bounds in quantised space, for anything three computes on the raw geometry
    g.boundingSphere = new Sphere(new Vector3((bx - qx) / qs, (by - qy) / qs, (bz - qz) / qs), br / qs);
    this.geometry = g;
    this.clusterLevel = clusterLevels(blob, hdr);
  }

  /** The `.strata` blob (for caching / saving). Throws after {@link releaseCpuData}. */
  serialize(): ArrayBuffer {
    if (!this.blob) throw new Error('strata: CPU data was released');
    return this.blob;
  }

  /** @internal a fresh copy of the selection part `[0, SEL_END)` of the blob (for the selection worker). */
  selectionData(): ArrayBuffer {
    if (this.blob) return this.blob.slice(0, this.selEnd);
    if (this.selCopy) return this.selCopy.slice(0);
    throw new Error('strata: selection data unavailable');
  }

  /**
   * Drop the CPU copy of vertex/index data once it has been uploaded to the GPU (saves ~33 bytes
   * per source triangle of JS memory). Afterwards `serialize()` and wireframe debug views are
   * unavailable.
   */
  releaseCpuData(): void {
    // keep the (small) selection part: the asynchronous selection worker may still need it
    if (this.blob && !this.selCopy) this.selCopy = this.blob.slice(0, this.selEnd);
    const free = function (this: BufferAttribute) {
      (this as unknown as { array: null }).array = null;
    };
    for (const a of Object.values(this.geometry.attributes)) (a as BufferAttribute).onUpload(free);
    this.geometry.index?.onUpload(free);
    this.blob = null;
  }

  /**
   * A plain three.js `Mesh` drawing the full-resolution (level 0) triangles with its own index
   * buffer — a reference / brute-force baseline that shares the vertex buffers. Its matrix
   * includes the dequantisation; add it as a child of whatever you want to position.
   */
  createReferenceMesh(material: Material): Mesh {
    if (!this.refGeometry) {
      if (!this.blob) throw new Error('strata: CPU data was released');
      const { hdr } = parseHeader(this.blob);
      const idx = new Uint32Array(this.blob, hdr[H.OFF_INDICES], this.info.indexCount);
      const n = hdr[H.CLUSTER_COUNT];
      const pad = (n + 3) & ~3;
      const base = hdr[H.OFF_CLUSTERS];
      const istart = new Uint32Array(this.blob, base + 9 * pad * 4, n);
      const icount = new Uint32Array(this.blob, base + 10 * pad * 4, n);
      const out = new Uint32Array(this.info.weldedTriangles * 3);
      let o = 0;
      for (let c = 0; c < n; c++) {
        if (this.clusterLevel[c] !== 0) continue;
        out.set(idx.subarray(istart[c], istart[c] + icount[c]), o);
        o += icount[c];
      }
      const g = new BufferGeometry();
      for (const [k, v] of Object.entries(this.geometry.attributes)) g.setAttribute(k, v);
      g.setIndex(new BufferAttribute(out.subarray(0, o), 1));
      g.boundingSphere = this.geometry.boundingSphere!.clone();
      this.refGeometry = g;
    }
    const m = new Mesh(this.refGeometry, material);
    m.matrixAutoUpdate = false;
    m.matrix.copy(this.dequant);
    return m;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.geometry.dispose();
    this.refGeometry?.dispose();
    this.wasm.exports.rt_asset_free(this.runtimeId);
  }
}
