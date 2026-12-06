/// <reference lib="webworker" />
/** Patina worker: runs the Rust/WASM generators off the main thread. One wasm instance per worker. */
import { loadWasm, type WasmBaseExports, type WasmModule } from '@threejs-nextgen/core';

interface PatinaWasm extends WasmBaseExports {
  pt_out_len(): number;
  pt_material_band(kind: number, size: number, seed: number, params: number, nParams: number, y0: number, y1: number): number;
  pt_finish(size: number, planes: number, scalars: number): number;
  pt_noise3d(size: number, seed: number): number;
  pt_grime(tris: number, nTris: number, cfg: number): number;
  pt_curvature(pos: number, nrm: number, nVerts: number, idx: number, nIdx: number, radius: number, out: number): void;
  pt_decal_slot(slot: number, size: number, seed: number): number;
}

export type Job =
  | { id: number; wasmUrl: string; kind: 'band'; mat: number; size: number; seed: number; params: Float32Array; y0: number; y1: number }
  | { id: number; wasmUrl: string; kind: 'finish'; size: number; planes: Float32Array; scalars: Float32Array }
  | { id: number; wasmUrl: string; kind: 'noise3d'; size: number; seed: number }
  | { id: number; wasmUrl: string; kind: 'grime'; tris: Float32Array; cfg: Float32Array }
  | { id: number; wasmUrl: string; kind: 'curv'; pos: Float32Array; nrm: Float32Array; idx: Uint32Array; radius: number }
  | { id: number; wasmUrl: string; kind: 'decal'; slot: number; size: number; seed: number };

export interface JobResult { id: number; data: ArrayBuffer; ms: number }

let wasmP: Promise<WasmModule<PatinaWasm>> | null = null;

function take(w: WasmModule<PatinaWasm>, ptr: number): ArrayBuffer {
  const len = w.exports.pt_out_len();
  const out = w.u8(ptr, len).slice().buffer;
  w.exports.dealloc(ptr, len);
  return out;
}

self.onmessage = async (ev: MessageEvent<Job>) => {
  const job = ev.data;
  wasmP ??= loadWasm<PatinaWasm>(job.wasmUrl);
  const w = await wasmP;
  const e = w.exports;
  const t0 = performance.now();
  let data: ArrayBuffer;
  if (job.kind === 'band') {
    const pp = w.copyIn(job.params);
    data = take(w, e.pt_material_band(job.mat, job.size, job.seed, pp, job.params.length, job.y0, job.y1));
    w.free(pp, job.params.byteLength);
  } else if (job.kind === 'finish') {
    const pl = w.copyIn(job.planes);
    const sc = w.copyIn(job.scalars);
    data = take(w, e.pt_finish(job.size, pl, sc));
    w.free(pl, job.planes.byteLength);
    w.free(sc, job.scalars.byteLength);
  } else if (job.kind === 'noise3d') {
    data = take(w, e.pt_noise3d(job.size, job.seed));
  } else if (job.kind === 'grime') {
    const tp = w.copyIn(job.tris);
    const cp = w.copyIn(job.cfg);
    data = take(w, e.pt_grime(tp, job.tris.length / 9, cp));
    w.free(tp, job.tris.byteLength);
    w.free(cp, job.cfg.byteLength);
  } else if (job.kind === 'curv') {
    const n = job.pos.length / 3;
    const pp = w.copyIn(job.pos);
    const np = w.copyIn(job.nrm);
    const ip = w.copyIn(job.idx);
    const op = e.alloc(n * 8);
    e.pt_curvature(pp, np, n, ip, job.idx.length, job.radius, op);
    data = w.u8(op, n * 8).slice().buffer;
    e.dealloc(op, n * 8);
    w.free(pp, job.pos.byteLength);
    w.free(np, job.nrm.byteLength);
    w.free(ip, job.idx.byteLength);
  } else {
    data = take(w, e.pt_decal_slot(job.slot, job.size, job.seed));
  }
  const res: JobResult = { id: job.id, data, ms: performance.now() - t0 };
  (self as unknown as Worker).postMessage(res, [data]);
};
