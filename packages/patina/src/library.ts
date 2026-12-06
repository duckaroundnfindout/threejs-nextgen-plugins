/**
 * Material library: recipe definitions, presets, bake orchestration (bands spread across the
 * worker pool, then one finish job), IndexedDB caching and texture creation.
 */
import {
  Color,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RGBAFormat,
  RepeatWrapping,
  SRGBColorSpace,
  UnsignedByteType,
  Vector4,
} from 'three';
import { cacheGet, cachePut } from './cache';
import type { WorkerPool } from './pool';

/** Bump when any recipe changes: invalidates the IndexedDB cache. */
export const GENERATOR_VERSION = 8;

export type SurfaceKind =
  | 'asphalt'
  | 'concrete'
  | 'kerb'
  | 'pavers'
  | 'brick'
  | 'plaster'
  | 'paintedMetal'
  | 'corrugated'
  | 'rust'
  | 'planks'
  | 'tiles'
  | 'gravel'
  | 'grass'
  | 'sand'
  | 'dirt'
  | 'rock'
  | 'snow'
  | 'mud';

export type Tiling = 'hex' | 'cells' | 'hexq' | 'hexu';

export interface KindDef {
  recipe: number;
  tile: number;
  tiling: Tiling;
  rotate: boolean;
  layout?: [cols: number, rows: number, stagger: number];
  /** named recipe params -> P index (11+) */
  names: Record<string, number>;
  /** default sRGB colours A / B */
  colorA: string;
  colorB: string;
  variants: Record<string, { age: number; wear: number; params: Record<string, number>; colorA?: string; colorB?: string; tile?: number; layout?: [number, number, number] }>;
  /** live shading response */
  fade0: [number, number, number, number];
  fade1: [number, number, number, number];
  weather: [dirt: number, streaks: number, moss: number, dust: number];
  edge: [reveal: number, lighten: number];
  hideNormal: number;
  cellJitter: number;
  hexScale: number;
  /** parallax occlusion depth multiplier on the baked height range (0 / absent = no parallax) */
  parallax?: number;
  /** grazing-angle coverage by the primary tint layer (blades, stones), far-field statistical */
  graze?: number;
  /** wet darkening strength (1 = default porous response) */
  porosity?: number;
  /** how readily water pools in low spots (1 = default, 0 = drains / never pools) */
  pooling?: number;
}

const grey = (k: number, r = 0): [number, number, number, number] => [k, k, k, r];

export const KINDS: Record<SurfaceKind, KindDef> = {
  asphalt: {
    recipe: 0, tile: 2, tiling: 'hex', rotate: true,
    names: { cracks: 11, seams: 12, patches: 13, aggregate: 14, pores: 15 },
    colorA: '#5c5a58', colorB: '#000000',
    variants: {
      fresh: { age: 0.15, wear: 0.12, params: { cracks: 0.0, seams: 0, patches: 0, aggregate: 0.45, pores: 0.3 } },
      worn: { age: 0.7, wear: 0.6, params: { cracks: 0.55, seams: 0.35, patches: 0, aggregate: 0.5, pores: 0.5 } },
      patched: { age: 0.85, wear: 0.72, params: { cracks: 0.65, seams: 0.55, patches: 0.45, aggregate: 0.5, pores: 0.6 } },
    },
    fade0: grey(0.42, -0.14), fade1: grey(1.0, 0.0),
    weather: [1.0, 0.3, 0.35, 0.5], edge: [0.5, 0.15], hideNormal: 0.55, cellJitter: 0, hexScale: 1.4,
  },
  concrete: {
    recipe: 1, tile: 2, tiling: 'hex', rotate: true,
    names: { broom: 11, pores: 12, aggregate: 13, stains: 14, cracks: 15 },
    colorA: '#9c9a93', colorB: '#000000',
    variants: {
      poured: { age: 0.5, wear: 0.45, params: { broom: 0.35, pores: 0.4, aggregate: 0.5, stains: 0.5, cracks: 0.45 } },
      smooth: { age: 0.3, wear: 0.3, params: { broom: 0.0, pores: 0.2, aggregate: 0.3, stains: 0.3, cracks: 0.2 } },
    },
    fade0: grey(1.06, -0.05), fade1: [0.93, 0.91, 0.87, 0.03],
    weather: [1.0, 1.0, 0.8, 0.6], edge: [1.0, 0.35], hideNormal: 0.8, cellJitter: 0, hexScale: 1.3,
  },
  kerb: {
    recipe: 1, tile: 1, tiling: 'hex', rotate: true,
    names: { broom: 11, pores: 12, aggregate: 13, stains: 14, cracks: 15 },
    colorA: '#8e8c86', colorB: '#000000',
    variants: {
      default: { age: 0.6, wear: 0.55, params: { broom: 0.0, pores: 0.8, aggregate: 0.85, stains: 0.35, cracks: 0.2 } },
    },
    fade0: grey(1.06, -0.05), fade1: [0.92, 0.9, 0.86, 0.03],
    weather: [1.0, 0.8, 0.9, 0.5], edge: [1.2, 0.45], hideNormal: 0.8, cellJitter: 0, hexScale: 1.3,
  },
  pavers: {
    recipe: 2, tile: 1.2, tiling: 'cells', rotate: false, layout: [4, 4, 0],
    names: { joint: 11, bevel: 12, variation: 13, jointDepth: 14 },
    colorA: '#9b9790', colorB: '#5f574d',
    variants: {
      square: { age: 0.5, wear: 0.45, params: { joint: 0.005, bevel: 0.004, variation: 0.5, jointDepth: 0.007 } },
      brick: { age: 0.5, wear: 0.45, tile: 1.2, layout: [6, 12, 0.5], params: { joint: 0.004, bevel: 0.003, variation: 0.6, jointDepth: 0.006 }, colorA: '#8a5e4c' },
    },
    fade0: grey(1.04, -0.04), fade1: grey(0.92, 0.03),
    weather: [1.0, 0.6, 1.0, 0.5], edge: [1.0, 0.3], hideNormal: 1.0, cellJitter: 0.12, hexScale: 1,
  },
  brick: {
    recipe: 3, tile: 0.9, tiling: 'cells', rotate: false, layout: [4, 12, 0.5],
    names: { variation: 11, recess: 12, burnt: 13, mortar: 14 },
    colorA: '#8c4d3b', colorB: '#8f8a80',
    variants: {
      red: { age: 0.5, wear: 0.5, params: { variation: 0.6, recess: 0.006, burnt: 0.12, mortar: 0.01 } },
      yellow: { age: 0.5, wear: 0.5, colorA: '#b89a6c', params: { variation: 0.45, recess: 0.006, burnt: 0.06, mortar: 0.01 } },
      dark: { age: 0.6, wear: 0.55, colorA: '#5a3a33', params: { variation: 0.5, recess: 0.008, burnt: 0.3, mortar: 0.01 } },
    },
    fade0: [1.05, 1.06, 1.08, -0.03], fade1: [0.9, 0.88, 0.86, 0.03],
    weather: [1.0, 1.0, 0.8, 0.4], edge: [1.2, 0.2], hideNormal: 1.0, cellJitter: 0.14, hexScale: 1,
  },
  plaster: {
    recipe: 4, tile: 1.5, tiling: 'hex', rotate: true,
    names: { knockdown: 11, cracks: 12, peel: 13 },
    colorA: '#dcd6cc', colorB: '#8f8c83',
    variants: {
      stucco: { age: 0.5, wear: 0.45, params: { knockdown: 0.7, cracks: 0.5, peel: 0.6 } },
      smooth: { age: 0.4, wear: 0.4, params: { knockdown: 0.0, cracks: 0.4, peel: 0.6 } },
    },
    fade0: grey(1.03, -0.03), fade1: [0.88, 0.86, 0.82, 0.04],
    weather: [1.0, 1.2, 0.8, 0.4], edge: [1.0, 0.1], hideNormal: 1.0, cellJitter: 0, hexScale: 1.2,
  },
  paintedMetal: {
    recipe: 5, tile: 1, tiling: 'hex', rotate: true,
    names: { chips: 11, rust: 12, scratches: 13 },
    colorA: '#cccccc', colorB: '#8c4a3a',
    variants: {
      default: { age: 0.5, wear: 0.4, params: { chips: 0.6, rust: 0.5, scratches: 0.5 } },
      rusty: { age: 0.8, wear: 0.7, params: { chips: 0.8, rust: 0.9, scratches: 0.6 } },
    },
    fade0: [1.0, 1.0, 1.0, -0.08], fade1: [0.9, 0.88, 0.86, 0.12],
    weather: [0.8, 1.0, 0.3, 0.6], edge: [1.4, 0.0], hideNormal: 1.0, cellJitter: 0, hexScale: 1.2,
  },
  corrugated: {
    recipe: 6, tile: 1, tiling: 'hexq', rotate: false, layout: [13, 1, 0],
    names: { amplitude: 11, painted: 12, rust: 13, whiteRust: 14 },
    colorA: '#a3a8a0', colorB: '#000000',
    variants: {
      galvanized: { age: 0.5, wear: 0.45, params: { amplitude: 0.009, painted: 0, rust: 0.6, whiteRust: 0.5 } },
      painted: { age: 0.5, wear: 0.45, colorA: '#4f6e63', params: { amplitude: 0.009, painted: 1, rust: 0.6, whiteRust: 0 } },
    },
    fade0: [1.0, 1.0, 1.0, -0.05], fade1: [0.92, 0.9, 0.88, 0.08],
    weather: [0.8, 1.3, 0.3, 0.5], edge: [1.0, 0.0], hideNormal: 1.0, cellJitter: 0, hexScale: 1.1,
  },
  rust: {
    recipe: 7, tile: 1, tiling: 'hex', rotate: true,
    names: { coverage: 11, flakes: 12, pitting: 13 },
    colorA: '#000000', colorB: '#000000',
    variants: { default: { age: 0.7, wear: 0.75, params: { coverage: 0.95, flakes: 0.6, pitting: 0.5 } } },
    fade0: grey(1, 0), fade1: grey(1, 0),
    weather: [0.7, 1.0, 0.2, 0.4], edge: [0.6, 0.0], hideNormal: 1.0, cellJitter: 0, hexScale: 1.3,
  },
  planks: {
    recipe: 8, tile: 2, tiling: 'cells', rotate: false, layout: [2, 14, 0.382],
    names: { grain: 11, weathering: 12, knots: 13, gap: 14 },
    colorA: '#9c7351', colorB: '#000000',
    variants: {
      default: { age: 0.4, wear: 0.4, params: { grain: 0.65, weathering: 0.25, knots: 0.5, gap: 0.005 } },
      weathered: { age: 0.8, wear: 0.7, params: { grain: 0.6, weathering: 0.85, knots: 0.6, gap: 0.007 } },
    },
    fade0: [1.06, 1.04, 1.0, -0.06], fade1: [0.86, 0.86, 0.88, 0.06],
    weather: [1.0, 0.9, 0.7, 0.6], edge: [1.0, 0.25], hideNormal: 1.0, cellJitter: 0.16, hexScale: 1,
  },
  tiles: {
    recipe: 9, tile: 0.6, tiling: 'cells', rotate: false, layout: [4, 4, 0],
    names: { grout: 11, variation: 12, crazing: 13 },
    colorA: '#e8e7e2', colorB: '#a39e95',
    variants: {
      default: { age: 0.4, wear: 0.35, params: { grout: 0.003, variation: 0.5, crazing: 0.5 } },
      subway: { age: 0.4, wear: 0.35, tile: 0.6, layout: [4, 8, 0.5], params: { grout: 0.003, variation: 0.5, crazing: 0.4 } },
    },
    fade0: grey(1.0, -0.02), fade1: grey(0.94, 0.06),
    weather: [1.0, 0.8, 0.4, 0.5], edge: [1.0, 0.0], hideNormal: 1.0, cellJitter: 0.05, hexScale: 1,
  },
  gravel: {
    recipe: 10, tile: 2, tiling: 'hex', rotate: true,
    names: { density: 11, size: 12, damp: 13 },
    colorA: '#000000', colorB: '#6b5a48',
    variants: {
      gravel: { age: 0.5, wear: 0.4, params: { density: 0.85, size: 1.0, damp: 0.25 } },
      dirt: { age: 0.5, wear: 0.4, params: { density: 0.3, size: 0.8, damp: 0.4 } },
    },
    fade0: grey(1.0, 0), fade1: grey(0.94, 0.02),
    weather: [0.6, 0.0, 0.8, 0.0], edge: [0.0, 0.0], hideNormal: 0, cellJitter: 0, hexScale: 1.4,
    parallax: 1, graze: 0.6, pooling: 0.5,
  },
  grass: {
    recipe: 11, tile: 2, tiling: 'hex', rotate: true,
    names: { density: 11, dryness: 12, clover: 13 },
    colorA: '#000000', colorB: '#4a3c2e',
    variants: {
      lawn: { age: 0.3, wear: 0.3, params: { density: 0.9, dryness: 0.2, clover: 0.3 } },
      dry: { age: 0.6, wear: 0.5, params: { density: 0.7, dryness: 0.65, clover: 0.1 } },
    },
    fade0: [0.95, 1.05, 0.9, 0], fade1: [1.25, 1.05, 0.6, 0.05],
    weather: [0.4, 0.0, 0.3, 0.0], edge: [0.0, 0.0], hideNormal: 0, cellJitter: 0, hexScale: 1.4,
    parallax: 1, graze: 1, pooling: 0.3, porosity: 0.6,
  },
  sand: {
    recipe: 12, tile: 2, tiling: 'hex', rotate: false,
    names: { ripples: 11, pebbles: 12, damp: 13 },
    colorA: '#c4a77d', colorB: '#000000',
    variants: {
      beach: { age: 0.3, wear: 0.3, params: { ripples: 0.6, pebbles: 0.12, damp: 0 } },
      dune: { age: 0.3, wear: 0.2, colorA: '#d0a46a', params: { ripples: 0.95, pebbles: 0, damp: 0 } },
      wet: { age: 0.3, wear: 0.3, params: { ripples: 0.35, pebbles: 0.2, damp: 0.85 } },
    },
    fade0: grey(1.0, 0), fade1: grey(0.95, 0.02),
    weather: [0.3, 0.0, 0.2, 0.0], edge: [0.0, 0.0], hideNormal: 1, cellJitter: 0, hexScale: 1.3,
    parallax: 0.6, porosity: 1.1, pooling: 0.35,
  },
  dirt: {
    recipe: 13, tile: 2, tiling: 'hex', rotate: true,
    names: { clods: 11, stones: 12, cracks: 13, litter: 14 },
    colorA: '#8b6f55', colorB: '#000000',
    variants: {
      path: { age: 0.5, wear: 0.45, params: { clods: 0.5, stones: 0.4, cracks: 0.25, litter: 0.15 } },
      dry: { age: 0.6, wear: 0.6, colorA: '#a48a6c', params: { clods: 0.3, stones: 0.3, cracks: 0.85, litter: 0.05 } },
      forest: { age: 0.5, wear: 0.4, colorA: '#5e4a38', params: { clods: 0.6, stones: 0.15, cracks: 0, litter: 0.85 } },
    },
    fade0: grey(1.0, 0), fade1: grey(0.94, 0.02),
    weather: [0.5, 0.0, 0.7, 0.0], edge: [0.0, 0.0], hideNormal: 1, cellJitter: 0, hexScale: 1.4,
    parallax: 0.9, porosity: 1, pooling: 1,
  },
  rock: {
    recipe: 14, tile: 4, tiling: 'hexu', rotate: false,
    names: { strata: 11, crossBedding: 12, joints: 13, erosion: 14 },
    colorA: '#dfc3a4', colorB: '#c3a084',
    variants: {
      sandstone: { age: 0.5, wear: 0.5, params: { strata: 0.7, crossBedding: 0.5, joints: 0.5, erosion: 0.4 } },
      redSandstone: { age: 0.5, wear: 0.5, colorA: '#c08a6a', colorB: '#8e5a44', params: { strata: 0.8, crossBedding: 0.6, joints: 0.5, erosion: 0.5 } },
      limestone: { age: 0.5, wear: 0.5, colorA: '#c9c5bb', colorB: '#a8a398', params: { strata: 0.5, crossBedding: 0.1, joints: 0.7, erosion: 0.2 } },
    },
    fade0: grey(1.03, -0.03), fade1: [0.9, 0.88, 0.86, 0.03],
    weather: [1.0, 1.2, 0.8, 0.5], edge: [1.0, 0.25], hideNormal: 1, cellJitter: 0, hexScale: 1.2,
    parallax: 0.5, porosity: 0.8, pooling: 0.5,
  },
  snow: {
    recipe: 15, tile: 3, tiling: 'hex', rotate: false,
    names: { drift: 11, sparkle: 12, grit: 13, crust: 14 },
    colorA: '#f4f6f9', colorB: '#000000',
    variants: {
      fresh: { age: 0.2, wear: 0.15, params: { drift: 0.5, sparkle: 0.7, grit: 0.1, crust: 0.1 } },
      packed: { age: 0.7, wear: 0.6, params: { drift: 0.2, sparkle: 0.3, grit: 0.6, crust: 0.6 } },
    },
    fade0: grey(1.0, 0), fade1: [0.93, 0.93, 0.92, -0.05],
    weather: [0.35, 0.0, 0.0, 0.0], edge: [0.0, 0.0], hideNormal: 1, cellJitter: 0, hexScale: 1.2,
    parallax: 0.6, porosity: 0.35, pooling: 0,
  },
  mud: {
    recipe: 16, tile: 2, tiling: 'hex', rotate: true,
    names: { prints: 11, water: 12, stones: 13 },
    colorA: '#5f4e3f', colorB: '#8a7764',
    variants: {
      default: { age: 0.5, wear: 0.5, params: { prints: 0.5, water: 0.5, stones: 0.2 } },
      dry: { age: 0.5, wear: 0.5, params: { prints: 0.35, water: 0.05, stones: 0.3 } },
    },
    fade0: grey(1.0, 0), fade1: grey(0.95, 0.02),
    weather: [0.4, 0.0, 0.3, 0.0], edge: [0.0, 0.0], hideNormal: 1, cellJitter: 0, hexScale: 1.4,
    parallax: 0.8, porosity: 0.6, pooling: 1.6,
  },
};

export interface BakeOptions {
  variant?: string;
  seed?: number;
  /** 0..1, intrinsic age baked into the texture (wear features available, crack widths...) */
  age?: number;
  /** override baked colours (sRGB hex). Usually leave these and use the live `color` instead. */
  colorA?: string;
  colorB?: string;
  /** recipe-specific named parameters (see KINDS[kind].names) */
  params?: Record<string, number>;
  /** texture resolution (default from Patina options) */
  resolution?: number;
  tile?: number;
  layout?: [number, number, number];
}

export interface BakedMaterial {
  key: string;
  kind: SurfaceKind;
  def: KindDef;
  tile: number;
  layout: [number, number, number];
  baseColorA: Color;
  baseColorB: Color;
  /** linear reference colours of the primary / secondary tint layer (authored, else measured) */
  refA: Color;
  refB: Color;
  /** tint mask of the intact (un-revealed) state */
  intactTint: number;
  defaultWear: number;
  texA: DataTexture;
  texB: DataTexture;
  texC: DataTexture;
  meanA: Vector4;
  meanB: Vector4;
  meanC: Vector4;
  intact: Vector4;
  intact2: Vector4;
  featMode: number;
  heightRange: number;
  bakeMs: number;
  fromCache: boolean;
}

function hexToSrgb(hex: string): [number, number, number] {
  const c = new Color();
  c.setStyle(hex, NoColorSpace); // keep sRGB components as authored
  return [c.r, c.g, c.b];
}

function makeTex(levels: Array<{ data: Uint8Array; width: number; height: number }>, srgb: boolean): DataTexture {
  const l0 = levels[0];
  const t = new DataTexture(l0.data, l0.width, l0.height, RGBAFormat, UnsignedByteType);
  t.mipmaps = levels as unknown as typeof t.mipmaps;
  t.generateMipmaps = false;
  t.minFilter = LinearMipmapLinearFilter;
  t.magFilter = LinearFilter;
  t.wrapS = t.wrapT = RepeatWrapping;
  t.anisotropy = 8;
  t.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
  t.needsUpdate = true;
  return t;
}

export function resolveBake(kind: SurfaceKind, opts: BakeOptions, resolution: number) {
  const def = KINDS[kind];
  const variantName = opts.variant && def.variants[opts.variant] ? opts.variant : Object.keys(def.variants)[0];
  const v = def.variants[variantName];
  const tile = opts.tile ?? v.tile ?? def.tile;
  const layout: [number, number, number] = opts.layout ?? v.layout ?? def.layout ?? [1, 1, 0];
  const P = new Float32Array(32).fill(NaN);
  P[0] = tile;
  P[1] = layout[0];
  P[2] = layout[1];
  P[3] = layout[2];
  P[4] = opts.age ?? v.age;
  const cA = hexToSrgb(opts.colorA ?? v.colorA ?? def.colorA);
  const cB = hexToSrgb(opts.colorB ?? v.colorB ?? def.colorB);
  P.set(cA, 5);
  P.set(cB, 8);
  const params = { ...v.params, ...(opts.params ?? {}) };
  for (const [k, val] of Object.entries(params)) {
    const idx = def.names[k];
    if (idx !== undefined) P[idx] = val;
  }
  const seed = (opts.seed ?? 1) >>> 0;
  const size = opts.resolution ?? resolution;
  const key = `v${GENERATOR_VERSION}|${kind}|${size}|${seed}|${Array.from(P, (x) => (Number.isNaN(x) ? '-' : x.toFixed(5))).join(',')}`;
  return { def, variantName, v, tile, layout, P, seed, size, key, cA, cB };
}

/** Bake (or load from cache) one material. Bands go to all workers, finish to one. */
export async function bakeMaterial(pool: WorkerPool, kind: SurfaceKind, opts: BakeOptions, resolution: number, useCache: boolean): Promise<BakedMaterial> {
  const r = resolveBake(kind, opts, resolution);
  const t0 = performance.now();
  let blob = useCache ? await cacheGet(r.key) : null;
  const fromCache = blob !== null;
  if (!blob) {
    const n = r.size;
    const bands = Math.max(1, Math.min(pool.size * 2, n / 64));
    const jobs: Promise<{ y0: number; y1: number; data: ArrayBuffer }>[] = [];
    for (let k = 0; k < bands; k++) {
      const y0 = Math.floor((k * n) / bands);
      const y1 = Math.floor(((k + 1) * n) / bands);
      jobs.push(pool.run({ kind: 'band', mat: r.def.recipe, size: n, seed: r.seed, params: r.P, y0, y1 }).then((res) => ({ y0, y1, data: res.data })));
    }
    const parts = await Promise.all(jobs);
    const planes = new Float32Array(n * n * 9);
    let scalars = new Float32Array(8);
    for (const p of parts) {
      const f = new Float32Array(p.data);
      const rows = (p.y1 - p.y0) * n;
      for (let q = 0; q < 9; q++) planes.set(f.subarray(q * rows, (q + 1) * rows), q * n * n + p.y0 * n);
      scalars = f.slice(9 * rows, 9 * rows + 8);
    }
    const fin = await pool.run({ kind: 'finish', size: n, planes, scalars }, [planes.buffer, scalars.buffer]);
    blob = fin.data;
    if (useCache) void cachePut(r.key, blob);
  }
  return unpack(blob, kind, r, performance.now() - t0, fromCache);
}

function unpack(blob: ArrayBuffer, kind: SurfaceKind, r: ReturnType<typeof resolveBake>, ms: number, fromCache: boolean): BakedMaterial {
  const h = new Float32Array(blob, 0, 64);
  const n = h[1];
  const levels = h[2];
  let off = 256;
  const chain = () => {
    const out: Array<{ data: Uint8Array; width: number; height: number }> = [];
    for (let l = 0, s = n; l < levels; l++, s = Math.max(1, s >> 1)) {
      out.push({ data: new Uint8Array(blob, off, s * s * 4), width: s, height: s });
      off += s * s * 4;
    }
    return out;
  };
  const texA = makeTex(chain(), true);
  const texB = makeTex(chain(), false);
  const texC = makeTex(chain(), false);
  const v = r.v;
  const baseA = new Color().setRGB(r.cA[0], r.cA[1], r.cA[2], SRGBColorSpace);
  const baseB = new Color().setRGB(r.cB[0], r.cB[1], r.cB[2], SRGBColorSpace);
  // authored colour if the recipe uses one (non-black), else the measured layer mean (linear)
  const ref = (base: Color, o: number) => {
    const m = new Color(h[o], h[o + 1], h[o + 2]);
    return Math.max(base.r, base.g, base.b) > 1e-3 ? base.clone() : m.r + m.g + m.b > 1e-4 ? m : new Color(0.2, 0.2, 0.2);
  };
  return {
    key: r.key,
    kind,
    def: r.def,
    tile: r.tile,
    layout: r.layout,
    baseColorA: baseA,
    baseColorB: baseB,
    refA: ref(baseA, 29),
    refB: ref(baseB, 32),
    intactTint: h[28],
    defaultWear: v.wear,
    texA,
    texB,
    texC,
    meanA: new Vector4(h[8], h[9], h[10], h[11]),
    meanB: new Vector4(h[12], h[13], h[14], h[15]),
    meanC: new Vector4(h[16], h[17], h[18], h[19]),
    intact: new Vector4(h[20], h[21], h[22], h[23]),
    intact2: new Vector4(h[24], h[25], h[26], h[27]),
    featMode: h[3],
    heightRange: h[5] - h[4],
    bakeMs: ms,
    fromCache,
  };
}
