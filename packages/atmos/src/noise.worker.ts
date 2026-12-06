/// <reference lib="webworker" />
/** Noise-baking worker: runs the Atmos Rust/WASM generators off the main thread. */
import { loadWasm, type WasmBaseExports } from '@threejs-nextgen/core';

interface AtmosWasm extends WasmBaseExports {
  cloud_shape(out: number, size: number, z0: number, z1: number, seed: number): void;
  cloud_detail(out: number, size: number, z0: number, z1: number, seed: number): void;
  noise2d(out: number, size: number, y0: number, y1: number, seed: number): void;
  ripples(out: number, size: number, cells: number, seed: number): void;
}

export interface NoiseJob {
  id: number;
  kind: 'shape' | 'detail' | 'noise2d' | 'ripples';
  size: number;
  /** slab start/end (z for volumes, y for 2D); `cells` for ripples */
  a: number;
  b: number;
  seed: number;
  wasmUrl: string;
}

let wasmP: Promise<Awaited<ReturnType<typeof loadWasm<AtmosWasm>>>> | null = null;

self.onmessage = async (ev: MessageEvent<NoiseJob>) => {
  const job = ev.data;
  wasmP ??= loadWasm<AtmosWasm>(job.wasmUrl);
  const wasm = await wasmP;
  const e = wasm.exports;
  let bytes: number;
  if (job.kind === 'shape' || job.kind === 'detail') bytes = (job.b - job.a) * job.size * job.size * 4;
  else if (job.kind === 'noise2d') bytes = (job.b - job.a) * job.size * 4;
  else bytes = job.size * job.size * 4;
  const ptr = e.alloc(bytes);
  if (job.kind === 'shape') e.cloud_shape(ptr, job.size, job.a, job.b, job.seed);
  else if (job.kind === 'detail') e.cloud_detail(ptr, job.size, job.a, job.b, job.seed);
  else if (job.kind === 'noise2d') e.noise2d(ptr, job.size, job.a, job.b, job.seed);
  else e.ripples(ptr, job.size, job.a, job.seed);
  const out = wasm.u8(ptr, bytes).slice();
  e.dealloc(ptr, bytes);
  (self as unknown as Worker).postMessage({ id: job.id, data: out }, [out.buffer]);
};
