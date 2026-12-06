/// <reference lib="webworker" />
/**
 * Strata build worker. Each job gets a fresh wasm instance (the compiled module is cached), so
 * the hundreds of MB a big build touches are returned to the OS as soon as the job ends.
 */
import { loadStrataWasm, type StrataWasm } from './wasm';
import { cacheGet, cachePut } from './cache';
import { VERSION } from './format';

/** Bump when the procedural generator (crate/src/gen.rs) changes its output. */
const GEN_VERSION = 4;

export interface RawMesh {
  positions: Float32Array;
  indices: Uint32Array;
  normals?: Float32Array;
  uvs?: Float32Array;
  /** unorm8 x4 */
  colors?: Uint8Array;
}

export interface BuildJobOptions {
  clusterSize: number;
  groupSize: number;
}

export type WorkerRequest =
  | { type: 'build'; id: number; url: string; mesh: RawMesh; options: BuildJobOptions; cache: boolean }
  | { type: 'generate'; id: number; url: string; kind: number; seed: number; triangles: number; options: BuildJobOptions; cache: boolean };

export type WorkerResponse =
  | { type: 'progress'; id: number; stage: string; value: number }
  | { type: 'done'; id: number; blob: ArrayBuffer; cached: boolean; ms: number; key: string }
  | { type: 'error'; id: number; message: string };

const scope = self as unknown as DedicatedWorkerGlobalScope;
const STAGES = ['weld', 'cluster', 'simplify', 'finalize'];
const STAGE_SPAN: Array<[number, number]> = [
  [0.0, 0.05],
  [0.05, 0.2],
  [0.2, 0.97],
  [0.97, 1.0],
];

let current = -1;
let lastPost = 0;
const progress = (stage: number, v: number) => {
  const now = performance.now();
  if (now - lastPost < 60 && v < 1) return;
  lastPost = now;
  const [a, b] = STAGE_SPAN[stage] ?? [0, 1];
  scope.postMessage({ type: 'progress', id: current, stage: STAGES[stage] ?? 'build', value: a + (b - a) * v } satisfies WorkerResponse);
};

function copyIn(w: StrataWasm, a: ArrayBufferView | undefined): [number, number] {
  if (!a) return [0, 0];
  const ptr = w.copyIn(a);
  return [ptr, a.byteLength];
}

function hashRegion(w: StrataWasm, ptr: number, len: number, seed: [number, number]): [number, number] {
  w.exports.hash64(ptr, len, seed[0], seed[1]);
  const o = w.u32(w.exports.out_ptr(), 2);
  return [o[0], o[1]];
}

function finish(w: StrataWasm, id: number, t0: number, key: string, cache: boolean): void {
  const o = w.u32(w.exports.out_ptr(), 2);
  const blob = w.memory.buffer.slice(o[0], o[0] + o[1]);
  w.exports.blob_free();
  const msg: WorkerResponse = { type: 'done', id, blob, cached: false, ms: performance.now() - t0, key };
  if (cache) {
    // store a copy; the original is transferred to the main thread
    void cachePut(key, blob.slice(0));
  }
  scope.postMessage(msg, [blob]);
}

scope.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const job = ev.data;
  current = job.id;
  const t0 = performance.now();
  try {
    if (job.type === 'generate') {
      const key = `strata:v${VERSION}:gen${GEN_VERSION}:${job.kind}:${job.seed}:${job.triangles}:${job.options.clusterSize}:${job.options.groupSize}`;
      if (job.cache) {
        const hit = await cacheGet(key);
        if (hit) {
          scope.postMessage({ type: 'done', id: job.id, blob: hit, cached: true, ms: performance.now() - t0, key } satisfies WorkerResponse, [hit]);
          return;
        }
      }
      scope.postMessage({ type: 'progress', id: job.id, stage: 'generate', value: 0 } satisfies WorkerResponse);
      const w = await loadStrataWasm(job.url, progress);
      w.exports.generate(job.kind, job.seed, job.triangles);
      const g = w.u32(w.exports.out_ptr(), 8).slice();
      w.exports.build(g[0], g[1], g[2], g[3], g[4], g[6], g[5], job.options.clusterSize, job.options.groupSize);
      w.exports.generate_free();
      finish(w, job.id, t0, key, job.cache);
      return;
    }
    const m = job.mesh;
    const w = await loadStrataWasm(job.url, progress);
    const nverts = m.positions.length / 3;
    const pos = copyIn(w, m.positions);
    const idx = copyIn(w, m.indices);
    const nrm = copyIn(w, m.normals);
    const uv = copyIn(w, m.uvs);
    const col = copyIn(w, m.colors);
    let h: [number, number] = [VERSION, job.options.clusterSize * 65536 + job.options.groupSize];
    for (const [p, n] of [pos, idx, nrm, uv, col]) h = hashRegion(w, p, n, [h[0] ^ n, h[1]]);
    const key = `strata:v${VERSION}:mesh:${h[1].toString(16)}${h[0].toString(16).padStart(8, '0')}:${nverts}:${m.indices.length}`;
    if (job.cache) {
      const hit = await cacheGet(key);
      if (hit) {
        scope.postMessage({ type: 'done', id: job.id, blob: hit, cached: true, ms: performance.now() - t0, key } satisfies WorkerResponse, [hit]);
        return;
      }
    }
    w.exports.build(pos[0], nverts, idx[0], m.indices.length, nrm[0], uv[0], col[0], job.options.clusterSize, job.options.groupSize);
    for (const [p, n] of [pos, idx, nrm, uv, col]) if (p) w.free(p, n);
    finish(w, job.id, t0, key, job.cache);
  } catch (e) {
    scope.postMessage({ type: 'error', id: job.id, message: e instanceof Error ? e.message : String(e) } satisfies WorkerResponse);
  }
};
