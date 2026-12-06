/// <reference lib="webworker" />
/**
 * Lumina voxeliser worker. Owns the WASM module + a copy of the static scene triangles.
 * Messages in:
 *   { type: 'init', wasmUrl }
 *   { type: 'scene', positions: Float32Array, triMats: Uint32Array, mats: Float32Array, gen }
 *   { type: 'build', id, voxel, origin: [x,y,z], size: [x,y,z], trunc, gen }
 * Messages out:
 *   { type: 'ready' }
 *   { type: 'scene', gen, triangles, ms }
 *   { type: 'built', id, df: Uint8Array, surf: Uint8Array, ms, gen }
 */
import { loadWasm, type WasmBaseExports, type WasmModule } from '@threejs-nextgen/core';

interface VoxelExports extends WasmBaseExports {
  scene_reserve(ntri: number, nmat: number): void;
  scene_pos_ptr(): number;
  scene_tri_mat_ptr(): number;
  scene_mats_ptr(): number;
  scene_commit(): number;
  build_region(voxel: number, ox: number, oy: number, oz: number, sx: number, sy: number, sz: number, trunc: number): number;
}

let wasm: WasmModule<VoxelExports> | null = null;
let wasmReady: Promise<unknown> | null = null;
let gen = -1;
const ctx = self as unknown as DedicatedWorkerGlobalScope;

ctx.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;
  if (msg.type === 'init') {
    wasmReady = loadWasm<VoxelExports>(msg.wasmUrl).then(
      (w) => { wasm = w; ctx.postMessage({ type: 'ready' }); },
      (err) => { ctx.postMessage({ type: 'error', message: String(err) }); },
    );
    return;
  }
  // messages that arrive while the module is still loading (e.g. a scene sent right after a
  // runtime quality switch) wait for it instead of being dropped
  if (!wasm && wasmReady) await wasmReady;
  if (!wasm) return;
  const e = wasm.exports;
  if (msg.type === 'scene') {
    const t0 = performance.now();
    const pos = msg.positions as Float32Array;
    const triMats = msg.triMats as Uint32Array;
    const mats = msg.mats as Float32Array;
    const ntri = triMats.length;
    e.scene_reserve(ntri, mats.length / 8);
    wasm.f32(e.scene_pos_ptr(), ntri * 9).set(pos);
    wasm.u32(e.scene_tri_mat_ptr(), ntri).set(triMats);
    wasm.f32(e.scene_mats_ptr(), mats.length).set(mats);
    const kept = e.scene_commit();
    gen = msg.gen;
    ctx.postMessage({ type: 'scene', gen, triangles: kept, ms: performance.now() - t0 });
    return;
  }
  if (msg.type === 'build') {
    if (msg.gen !== gen) {
      ctx.postMessage({ type: 'built', id: msg.id, gen: msg.gen, stale: true });
      return;
    }
    const t0 = performance.now();
    const [ox, oy, oz] = msg.origin as number[];
    const [sx, sy, sz] = msg.size as number[];
    const n = sx * sy * sz;
    const ptr = e.build_region(msg.voxel, ox, oy, oz, sx, sy, sz, msg.trunc);
    const all = wasm.u8(ptr, n * 6);
    const df = all.slice(0, n);
    const surf = all.slice(n, n * 5);
    const group = all.slice(n * 5, n * 6);
    ctx.postMessage({ type: 'built', id: msg.id, gen, df, surf, group, ms: performance.now() - t0 }, [df.buffer, surf.buffer, group.buffer]);
  }
};
