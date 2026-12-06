/**
 * Bakes the tileable noise textures in Rust/WASM on a small worker pool (volumes are split into
 * z-slabs so all cores help). Textures are created immediately (1 texel placeholders) and filled
 * when the workers finish, so `Atmos.create()` never waits on them.
 */
import {
  Data3DTexture,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RGBAFormat,
  RepeatWrapping,
  UnsignedByteType,
} from 'three';
import type { NoiseJob } from './noise.worker';

const WASM_URL = new URL('../wasm/atmos.wasm', import.meta.url).href;

export interface NoiseSet {
  shape: Data3DTexture;
  detail: Data3DTexture;
  weather: DataTexture;
  puddle: DataTexture;
  ripple: DataTexture;
  ready: Promise<void>;
  /** ms spent until all textures were uploaded (wall clock, workers in parallel) */
  bakeMs: number;
  isReady: boolean;
}

function vol(size: number): Data3DTexture {
  const t = new Data3DTexture(new Uint8Array(size * size * size * 4), size, size, size);
  t.format = RGBAFormat;
  t.type = UnsignedByteType;
  t.wrapS = t.wrapT = t.wrapR = RepeatWrapping;
  t.minFilter = LinearFilter;
  t.magFilter = LinearFilter;
  t.generateMipmaps = false;
  t.unpackAlignment = 1;
  t.colorSpace = NoColorSpace;
  return t;
}
function tex2(size: number, mips: boolean): DataTexture {
  const t = new DataTexture(new Uint8Array(size * size * 4), size, size, RGBAFormat, UnsignedByteType);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.minFilter = mips ? LinearMipmapLinearFilter : LinearFilter;
  t.magFilter = LinearFilter;
  t.generateMipmaps = mips;
  t.anisotropy = 4;
  t.colorSpace = NoColorSpace;
  return t;
}

export function bakeNoise(opts: { shapeSize?: number; detailSize?: number; seed?: number } = {}): NoiseSet {
  const shapeSize = opts.shapeSize ?? 128;
  const detailSize = opts.detailSize ?? 32;
  const seed = opts.seed ?? 1337;
  const shape = vol(shapeSize);
  const detail = vol(detailSize);
  const weather = tex2(512, true);
  const puddle = tex2(256, true);
  const ripple = tex2(256, false);
  ripple.wrapS = ripple.wrapT = RepeatWrapping;

  const t0 = performance.now();
  const n = Math.max(2, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
  const workers: Worker[] = [];
  for (let i = 0; i < n; i++) workers.push(new Worker(new URL('./noise.worker.ts', import.meta.url), { type: 'module' }));

  let nextId = 0;
  let rr = 0;
  const pending = new Map<number, (d: Uint8Array) => void>();
  for (const w of workers) {
    w.onmessage = (ev: MessageEvent<{ id: number; data: Uint8Array }>) => {
      const cb = pending.get(ev.data.id);
      pending.delete(ev.data.id);
      cb?.(ev.data.data);
    };
  }
  const run = (kind: NoiseJob['kind'], size: number, a: number, b: number, s: number): Promise<Uint8Array> =>
    new Promise((resolve) => {
      const id = nextId++;
      pending.set(id, resolve);
      const job: NoiseJob = { id, kind, size, a, b, seed: s, wasmUrl: WASM_URL };
      workers[rr++ % workers.length].postMessage(job);
    });

  const slabs = async (kind: 'shape' | 'detail' | 'noise2d', size: number, s: number, rowBytes: number, target: Uint8Array, parts: number) => {
    const step = Math.max(4, Math.ceil(size / parts / 4) * 4);
    const jobs: Promise<void>[] = [];
    for (let a = 0; a < size; a += step) {
      const b = Math.min(size, a + step);
      jobs.push(run(kind, size, a, b, s).then((d) => target.set(d, a * rowBytes)));
    }
    await Promise.all(jobs);
  };

  const set: NoiseSet = {
    shape, detail, weather, puddle, ripple, bakeMs: 0, isReady: false,
    ready: Promise.resolve(),
  };
  set.ready = (async () => {
    await Promise.all([
      slabs('shape', shapeSize, seed, shapeSize * shapeSize * 4, shape.image.data as Uint8Array, n * 2).then(() => { shape.needsUpdate = true; }),
      slabs('detail', detailSize, seed + 1, detailSize * detailSize * 4, detail.image.data as Uint8Array, 2).then(() => { detail.needsUpdate = true; }),
      slabs('noise2d', 512, seed + 2, 512 * 4, weather.image.data as Uint8Array, n).then(() => { weather.needsUpdate = true; }),
      slabs('noise2d', 256, seed + 3, 256 * 4, puddle.image.data as Uint8Array, 2).then(() => { puddle.needsUpdate = true; }),
      run('ripples', 256, 6, 0, seed + 4).then((d) => { (ripple.image.data as Uint8Array).set(d); ripple.needsUpdate = true; }),
    ]);
    set.bakeMs = performance.now() - t0;
    set.isReady = true;
    for (const w of workers) w.terminate();
  })();
  return set;
}
