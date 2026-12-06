/**
 * Display-referred 3D LUTs for `pipeline.outputLut` (applied by core AFTER tone mapping, sRGB in
 * and out). Parse Adobe/Resolve `.cube` files or generate a few procedural looks.
 */
import { ClampToEdgeWrapping, Data3DTexture, LinearFilter, RGBAFormat, UnsignedByteType } from 'three';

function makeTexture(size: number, data: Uint8Array): Data3DTexture {
  const t = new Data3DTexture(data, size, size, size);
  t.format = RGBAFormat;
  t.type = UnsignedByteType;
  t.minFilter = t.magFilter = LinearFilter;
  t.wrapS = t.wrapT = t.wrapR = ClampToEdgeWrapping;
  t.unpackAlignment = 1;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}

/** Parse a `.cube` 3D LUT (LUT_3D_SIZE, DOMAIN_MIN/MAX supported; red varies fastest). */
export function parseCubeLut(text: string): Data3DTexture {
  let size = 0;
  let dmin = [0, 0, 0], dmax = [1, 1, 1];
  const values: number[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split(/\s+/);
    const key = parts[0].toUpperCase();
    if (key === 'LUT_3D_SIZE') size = parseInt(parts[1], 10);
    else if (key === 'DOMAIN_MIN') dmin = parts.slice(1, 4).map(Number);
    else if (key === 'DOMAIN_MAX') dmax = parts.slice(1, 4).map(Number);
    else if (key === 'TITLE' || key === 'LUT_1D_SIZE' || /^[A-Z_]+$/.test(key)) continue;
    else if (parts.length >= 3) values.push(Number(parts[0]), Number(parts[1]), Number(parts[2]));
  }
  if (!size || values.length < size * size * size * 3) throw new Error('Lens: invalid .cube LUT');
  const data = new Uint8Array(size * size * size * 4);
  for (let i = 0, n = size * size * size; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const v = (values[i * 3 + c] - dmin[c]) / (dmax[c] - dmin[c]);
      data[i * 4 + c] = Math.round(Math.min(Math.max(v, 0), 1) * 255);
    }
    data[i * 4 + 3] = 255;
  }
  return makeTexture(size, data);
}

export type LutLook = 'identity' | 'tealOrange' | 'warm' | 'cool' | 'bleach' | 'fade';

/** Procedural look LUT (display space). Allocates once; reuse the texture. */
export function createLookLut(look: LutLook, size = 32): Data3DTexture {
  const data = new Uint8Array(size * size * size * 4);
  const o = [0, 0, 0];
  for (let b = 0; b < size; b++) for (let g = 0; g < size; g++) for (let r = 0; r < size; r++) {
    const R = r / (size - 1), G = g / (size - 1), B = b / (size - 1);
    applyLook(look, R, G, B, o);
    const i = ((b * size + g) * size + r) * 4;
    data[i] = Math.round(clamp01(o[0]) * 255);
    data[i + 1] = Math.round(clamp01(o[1]) * 255);
    data[i + 2] = Math.round(clamp01(o[2]) * 255);
    data[i + 3] = 255;
  }
  return makeTexture(size, data);
}

function clamp01(x: number): number { return x < 0 ? 0 : x > 1 ? 1 : x; }
function smooth(a: number, b: number, x: number): number { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); }

function applyLook(look: LutLook, r: number, g: number, b: number, o: number[]): void {
  const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  switch (look) {
    case 'tealOrange': {
      // shadows towards teal, highlights / skin towards orange, mild S-curve
      const sh = 1 - smooth(0.0, 0.55, l), hi = smooth(0.35, 1.0, l);
      r += -0.05 * sh + 0.06 * hi; g += 0.02 * sh + 0.015 * hi; b += 0.06 * sh - 0.06 * hi;
      const s = (x: number) => x + 0.12 * (x - 0.5) * (1 - Math.abs(2 * x - 1));
      o[0] = s(r); o[1] = s(g); o[2] = s(b);
      return;
    }
    case 'warm': o[0] = r * 1.05 + 0.01; o[1] = g * 1.01; o[2] = b * 0.9; return;
    case 'cool': o[0] = r * 0.93; o[1] = g * 0.99 + 0.005; o[2] = b * 1.06 + 0.01; return;
    case 'bleach': {
      // bleach bypass: overlay of luminance, desaturated, more contrast
      const ov = (x: number) => (l < 0.5 ? 2 * x * l : 1 - 2 * (1 - x) * (1 - l));
      o[0] = r * 0.4 + ov(r) * 0.6; o[1] = g * 0.4 + ov(g) * 0.6; o[2] = b * 0.4 + ov(b) * 0.6;
      const m = 0.2126 * o[0] + 0.7152 * o[1] + 0.0722 * o[2];
      o[0] = m + (o[0] - m) * 0.55; o[1] = m + (o[1] - m) * 0.55; o[2] = m + (o[2] - m) * 0.55;
      return;
    }
    case 'fade': o[0] = 0.06 + r * 0.9; o[1] = 0.05 + g * 0.9; o[2] = 0.08 + b * 0.88; return;
    default: o[0] = r; o[1] = g; o[2] = b;
  }
}
