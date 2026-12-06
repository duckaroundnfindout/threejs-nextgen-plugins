/**
 * `.strata` blob layout (mirrors `crate/src/format.rs`). All little endian, sections 16-byte aligned.
 *
 *   [0, 256)          header: 64 x u32 (word indices below)
 *   [OFF_CLUSTERS ..) clusters, SoA: boundsX/Y/Z/R, coneX/Y/Z/cutoff (f32), selfGroup, indexStart,
 *                     indexCount, level (u32) — 12 arrays, each padded to a multiple of 4 entries
 *   [OFF_GROUPS ..)   groups, SoA: sphereX/Y/Z/R, error (f32), memberStart, memberCount, round (u32)
 *   [OFF_NODES ..)    BVH4 nodes, 96 B each: cx[4] cy[4] cz[4] r[4] err[4] (f32), child[4] (i32;
 *                     >=0 node, <0 leaf group -(g+1), INT_MIN empty)
 *   ---------------- SEL_END: everything above is what the CPU runtime needs
 *   [OFF_POSITIONS ..) snorm16 x4 per vertex   (p = quantCenter + q/32767 * quantScale)
 *   [OFF_NORMALS ..)   snorm8 x4 per vertex
 *   [OFF_UVS ..)       f32 x2 per vertex (optional, offset 0 = absent)
 *   [OFF_COLORS ..)    unorm8 x4 per vertex (optional)
 *   [OFF_INDICES ..)   u32 triangle list; every cluster is a contiguous range
 */
export const MAGIC = 0x41525453;
export const VERSION = 1;

export const H = {
  MAGIC: 0,
  VERSION: 1,
  FLAGS: 2,
  VERTEX_COUNT: 3,
  INDEX_COUNT: 4,
  CLUSTER_COUNT: 5,
  GROUP_COUNT: 6,
  NODE_COUNT: 7,
  ROOT: 8,
  SOURCE_TRIS: 9,
  MAX_LEVEL: 10,
  ROUNDS: 11,
  QUANT: 12,
  BOUNDS: 16,
  WELDED_TRIS: 20,
  ROOT_TRIS: 21,
  DAG_TRIS: 22,
  FAILED_GROUPS: 23,
  SEL_END: 24,
  OFF_CLUSTERS: 32,
  OFF_GROUPS: 33,
  OFF_NODES: 34,
  OFF_POSITIONS: 35,
  OFF_NORMALS: 36,
  OFF_UVS: 37,
  OFF_COLORS: 38,
  OFF_INDICES: 39,
  TOTAL: 40,
} as const;

export interface StrataBlobInfo {
  vertexCount: number;
  indexCount: number;
  clusterCount: number;
  groupCount: number;
  sourceTriangles: number;
  weldedTriangles: number;
  dagTriangles: number;
  rootTriangles: number;
  levels: number;
  rounds: number;
  failedGroups: number;
  bytes: number;
  /** p = center + q * scale, q in [-1, 1] */
  quant: [number, number, number, number];
  bounds: [number, number, number, number];
  hasUvs: boolean;
  hasColors: boolean;
}

const pad4 = (n: number) => (n + 3) & ~3;

export function parseHeader(buf: ArrayBuffer): { hdr: Uint32Array; f: Float32Array; info: StrataBlobInfo } {
  if (buf.byteLength < 256) throw new Error('strata: blob too small');
  const hdr = new Uint32Array(buf, 0, 64);
  const f = new Float32Array(buf, 0, 64);
  if (hdr[H.MAGIC] !== MAGIC) throw new Error('strata: not a .strata blob');
  if (hdr[H.VERSION] !== VERSION) throw new Error(`strata: unsupported blob version ${hdr[H.VERSION]}`);
  if (hdr[H.TOTAL] > buf.byteLength) throw new Error('strata: truncated blob');
  const info: StrataBlobInfo = {
    vertexCount: hdr[H.VERTEX_COUNT],
    indexCount: hdr[H.INDEX_COUNT],
    clusterCount: hdr[H.CLUSTER_COUNT],
    groupCount: hdr[H.GROUP_COUNT],
    sourceTriangles: hdr[H.SOURCE_TRIS],
    weldedTriangles: hdr[H.WELDED_TRIS],
    dagTriangles: hdr[H.DAG_TRIS],
    rootTriangles: hdr[H.ROOT_TRIS],
    levels: hdr[H.MAX_LEVEL] + 1,
    rounds: hdr[H.ROUNDS],
    failedGroups: hdr[H.FAILED_GROUPS],
    bytes: hdr[H.TOTAL],
    quant: [f[H.QUANT], f[H.QUANT + 1], f[H.QUANT + 2], f[H.QUANT + 3]],
    bounds: [f[H.BOUNDS], f[H.BOUNDS + 1], f[H.BOUNDS + 2], f[H.BOUNDS + 3]],
    hasUvs: hdr[H.OFF_UVS] !== 0,
    hasColors: hdr[H.OFF_COLORS] !== 0,
  };
  return { hdr, f, info };
}

/** Per-cluster level array (for debug colouring) as a view into the blob. */
export function clusterLevels(buf: ArrayBuffer, hdr: Uint32Array): Uint32Array {
  const n = hdr[H.CLUSTER_COUNT];
  return new Uint32Array(buf, hdr[H.OFF_CLUSTERS] + 11 * pad4(n) * 4, n);
}
