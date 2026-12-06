import { loadWasm, type WasmBaseExports, type WasmModule } from '@threejs-nextgen/core';

/** Raw exports of `strata.wasm` (see `crate/src/lib.rs`). */
export interface StrataExports extends WasmBaseExports {
  out_ptr(): number;
  // builder
  build(pos: number, nverts: number, idx: number, nidx: number, nrm: number, uv: number, col: number, clusterSize: number, groupSize: number): number;
  blob_free(): void;
  generate(kind: number, seed: number, targetTris: number): number;
  generate_free(): void;
  hash64(ptr: number, len: number, seedLo: number, seedHi: number): void;
  // runtime
  rt_asset_load(ptr: number, len: number): number;
  rt_asset_free(id: number): void;
  rt_batch_new(asset: number, count: number): number;
  rt_batch_resize(id: number, count: number): void;
  rt_batch_free(id: number): void;
  rt_batch_local_ptr(id: number): number;
  rt_frame_ptr(): number;
  rt_select(batch: number, flags: number, brute: number): number;
  rt_list(batch: number, which: number): number;
}

export type StrataWasm = WasmModule<StrataExports>;

export const WASM_URL = new URL('../wasm/strata.wasm', import.meta.url);

export function loadStrataWasm(url: string | URL = WASM_URL, onProgress?: (stage: number, value: number) => void): Promise<StrataWasm> {
  return loadWasm<StrataExports>(url, { env: { strata_progress: (s: number, v: number) => onProgress?.(s, v) } });
}

// selection flags (runtime.rs)
export const SEL_SHADOW = 1;
export const SEL_CONE = 2;
export const SEL_MERGE = 4;
export const SEL_FRUSTUM = 8;
export const SEL_MAIN = 16;
