/// <reference lib="webworker" />
/** Verdant worker: terrain generation, scattering and ground-layer synthesis in Rust/WASM. */
import { loadWasm, type WasmBaseExports, type WasmModule } from '@threejs-nextgen/core';

interface VerdantWasm extends WasmBaseExports {
  vd_out_len(): number;
  vd_terrain(n: number, size: number, seed: number, p: number, np: number, c: number, nc: number, u: number, nu: number, r: number, nr: number): number;
  vd_buf(kind: number): number;
  vd_buf_len(kind: number): number;
  vd_scatter_reset(): void;
  vd_scatter(p: number, np: number, cell: number): number;
  vd_layers(res: number, seed: number): number;
}

export type VerdantJob =
  | { id: number; wasmUrl: string; kind: 'terrain'; n: number; size: number; seed: number; params: Float32Array; carve: Float32Array; user: Float32Array; rules: Float32Array }
  | { id: number; wasmUrl: string; kind: 'scatter'; species: Float32Array[]; cell: number }
  | { id: number; wasmUrl: string; kind: 'layers'; res: number; seed: number };

export interface TerrainResult { heights: Float32Array; normal: Uint8Array; control: Uint8Array; mips: Float32Array; leaf: Float32Array; noise: Uint8Array }
export interface VerdantResult { id: number; ms: number; terrain?: TerrainResult; scatter?: ArrayBuffer[]; layers?: ArrayBuffer }

let wasmP: Promise<WasmModule<VerdantWasm>> | null = null;

function copyIn(w: WasmModule<VerdantWasm>, a: Float32Array): [number, number] {
  if (a.length === 0) return [0, 0];
  return [w.copyIn(a), a.length];
}

self.onmessage = async (ev: MessageEvent<VerdantJob>) => {
  const job = ev.data;
  wasmP ??= loadWasm<VerdantWasm>(job.wasmUrl);
  const w = await wasmP;
  const e = w.exports;
  const t0 = performance.now();
  const res: VerdantResult = { id: job.id, ms: 0 };
  const transfer: Transferable[] = [];
  if (job.kind === 'terrain') {
    const ins = [job.params, job.carve, job.user, job.rules].map((a) => copyIn(w, a));
    e.vd_terrain(job.n, job.size, job.seed, ins[0][0], ins[0][1], ins[1][0], ins[1][1], ins[2][0], ins[2][1], ins[3][0], ins[3][1]);
    ins.forEach(([p, n], i) => { if (n) w.free(p, [job.params, job.carve, job.user, job.rules][i].byteLength); });
    const get = (k: number) => w.u8(e.vd_buf(k), e.vd_buf_len(k)).slice();
    const t: TerrainResult = {
      heights: new Float32Array(get(0).buffer),
      normal: get(1),
      control: get(2),
      mips: new Float32Array(get(3).buffer),
      leaf: new Float32Array(get(4).buffer),
      noise: get(5),
    };
    res.terrain = t;
    transfer.push(t.heights.buffer, t.normal.buffer, t.control.buffer, t.mips.buffer, t.leaf.buffer, t.noise.buffer);
  } else if (job.kind === 'scatter') {
    e.vd_scatter_reset();
    res.scatter = job.species.map((sp) => {
      const [p, n] = copyIn(w, sp);
      const out = e.vd_scatter(p, n, job.cell);
      if (n) w.free(p, sp.byteLength);
      const len = e.vd_out_len();
      const buf = w.u8(out, len).slice().buffer;
      e.dealloc(out, len);
      transfer.push(buf);
      return buf;
    });
  } else {
    const out = e.vd_layers(job.res, job.seed);
    const len = e.vd_out_len();
    res.layers = w.u8(out, len).slice().buffer;
    e.dealloc(out, len);
    transfer.push(res.layers);
  }
  res.ms = performance.now() - t0;
  (self as unknown as Worker).postMessage(res, transfer);
};
