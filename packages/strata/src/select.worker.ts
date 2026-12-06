/// <reference lib="webworker" />
/**
 * Strata selection worker (`Strata.asyncSelection`). Holds its own wasm runtime with a copy of
 * every asset's selection part and one batch (with its own hysteresis state) per StrataMesh, runs
 * the same `rt_select` as the main thread and posts the draw lists back (transferred, not shared).
 */
import { loadStrataWasm, type StrataWasm } from './wasm';

export interface SelectItem {
  /** main-thread batch id (key of the worker batch) */
  batch: number;
  /** main-thread asset runtime id */
  asset: number;
  count: number;
  flags: number;
  /** instance matrix version; `local` is sent when it changed */
  ver: number;
  local?: Float32Array;
  world: Float32Array;
}

export interface SelectList {
  starts: Int32Array;
  counts: Int32Array;
  /** per-draw instance ids (only when count > 1) */
  inst: Uint32Array | null;
  n: number;
  tris: number;
  clusters: number;
}

export interface SelectResult {
  batch: number;
  count: number;
  ver: number;
  main: SelectList;
  shadow: SelectList;
}

export type SelectRequest =
  | { t: 'init'; url: string }
  | { t: 'asset'; id: number; sel: ArrayBuffer }
  | { t: 'freeAsset'; id: number }
  | { t: 'freeBatch'; batch: number }
  | { t: 'frame'; seq: number; frame: Float32Array; items: SelectItem[] };

export type SelectResponse = { t: 'result'; seq: number; ms: number; items: SelectResult[] } | { t: 'error'; message: string };

const scope = self as unknown as DedicatedWorkerGlobalScope;
let ready: Promise<StrataWasm> | null = null;
const assets = new Map<number, number>(); // main asset id -> worker asset id
const batches = new Map<number, { id: number; asset: number; count: number; ver: number }>();

function copyList(w: StrataWasm, info: Uint32Array, withInst: boolean, transfer: Transferable[]): SelectList {
  const n = info[4];
  const buf = w.memory.buffer;
  const starts = new Int32Array(buf, info[0], n).slice();
  const counts = new Int32Array(buf, info[1], n).slice();
  const inst = withInst ? new Uint32Array(buf, info[2], n).slice() : null;
  transfer.push(starts.buffer, counts.buffer);
  if (inst) transfer.push(inst.buffer);
  return { starts, counts, inst, n, tris: info[5] + info[6] * 4294967296, clusters: info[7] };
}

scope.onmessage = async (ev: MessageEvent<SelectRequest>) => {
  const m = ev.data;
  try {
    if (m.t === 'init') {
      ready = loadStrataWasm(m.url);
      return;
    }
    const w = await ready!;
    const x = w.exports;
    if (m.t === 'asset') {
      const bytes = new Uint8Array(m.sel);
      const ptr = w.copyIn(bytes);
      const id = x.rt_asset_load(ptr, bytes.byteLength);
      w.free(ptr, bytes.byteLength);
      if (id >= 0) assets.set(m.id, id);
      return;
    }
    if (m.t === 'freeAsset') {
      const id = assets.get(m.id);
      if (id !== undefined) x.rt_asset_free(id);
      assets.delete(m.id);
      return;
    }
    if (m.t === 'freeBatch') {
      const b = batches.get(m.batch);
      if (b) x.rt_batch_free(b.id);
      batches.delete(m.batch);
      return;
    }
    // frame
    const t0 = performance.now();
    const out: SelectResult[] = [];
    const transfer: Transferable[] = [];
    for (const it of m.items) {
      const aid = assets.get(it.asset);
      if (aid === undefined) continue;
      let b = batches.get(it.batch);
      if (b && b.asset !== aid) {
        x.rt_batch_free(b.id);
        b = undefined;
      }
      if (!b) {
        const id = x.rt_batch_new(aid, it.count);
        if (id < 0) continue;
        b = { id, asset: aid, count: it.count, ver: -1 };
        batches.set(it.batch, b);
      } else if (b.count !== it.count) {
        x.rt_batch_resize(b.id, it.count);
        b.count = it.count;
        b.ver = -1;
      }
      if (it.local) {
        w.f32(x.rt_batch_local_ptr(b.id), it.count * 16).set(it.local.subarray(0, it.count * 16));
        b.ver = it.ver;
      }
      if (b.ver !== it.ver) continue; // matrices not received yet (cannot happen with in-order messages)
      const f = w.f32(x.rt_frame_ptr(), 64);
      f.set(m.frame);
      f.set(it.world, 24);
      x.rt_select(b.id, it.flags, 0);
      out.push({ batch: it.batch, count: it.count, ver: it.ver, main: null!, shadow: null! });
    }
    // copy after ALL selections (memory may grow during selection)
    let k = 0;
    for (const it of m.items) {
      const r = out[k];
      if (!r || r.batch !== it.batch) continue;
      const b = batches.get(it.batch)!;
      r.main = copyList(w, w.u32(x.rt_list(b.id, 0), 12), it.count > 1, transfer);
      r.shadow = copyList(w, w.u32(x.rt_list(b.id, 1), 12), it.count > 1, transfer);
      k++;
    }
    scope.postMessage({ t: 'result', seq: m.seq, ms: performance.now() - t0, items: out } satisfies SelectResponse, transfer);
  } catch (e) {
    scope.postMessage({ t: 'error', message: e instanceof Error ? e.message : String(e) } satisfies SelectResponse);
  }
};
