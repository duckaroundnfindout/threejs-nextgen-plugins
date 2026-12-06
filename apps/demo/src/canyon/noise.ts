/** Small, fast seeded noise used by the canyon generators (main thread and worker). */

export function rng(seed: number): () => number {
  let s = (seed * 2654435761) >>> 0 || 1;
  return () => {
    s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}

export class Noise {
  private p = new Uint8Array(512);
  constructor(seed: number) {
    const r = rng(seed + 17);
    const a = Array.from({ length: 256 }, (_, i) => i);
    for (let i = 255; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    for (let i = 0; i < 512; i++) this.p[i] = a[i & 255];
  }

  /** 2D gradient noise, roughly [-1, 1]. */
  n2(x: number, y: number): number {
    const p = this.p;
    const xi = Math.floor(x), yi = Math.floor(y);
    const xf = x - xi, yf = y - yi;
    const X = xi & 255, Y = yi & 255;
    const u = xf * xf * xf * (xf * (xf * 6 - 15) + 10), v = yf * yf * yf * (yf * (yf * 6 - 15) + 10);
    const g = (h: number, dx: number, dy: number) => {
      switch (h & 7) {
        case 0: return dx + dy; case 1: return dx - dy; case 2: return -dx + dy; case 3: return -dx - dy;
        case 4: return dx; case 5: return -dx; case 6: return dy; default: return -dy;
      }
    };
    const a = p[p[X] + Y], b = p[p[X + 1] + Y], c = p[p[X] + Y + 1], d = p[p[X + 1] + Y + 1];
    const x1 = g(a, xf, yf) + u * (g(b, xf - 1, yf) - g(a, xf, yf));
    const x2 = g(c, xf, yf - 1) + u * (g(d, xf - 1, yf - 1) - g(c, xf, yf - 1));
    return (x1 + v * (x2 - x1)) * 0.9;
  }

  /** 3D gradient noise (improved Perlin), roughly [-1, 1]. */
  n3(x: number, y: number, z: number): number {
    const p = this.p;
    const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
    const xf = x - xi, yf = y - yi, zf = z - zi;
    const X = xi & 255, Y = yi & 255, Z = zi & 255;
    const f = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
    const u = f(xf), v = f(yf), w = f(zf);
    const g = (h: number, x: number, y: number, z: number) => {
      const hh = h & 15, uu = hh < 8 ? x : y, vv = hh < 4 ? y : hh === 12 || hh === 14 ? x : z;
      return ((hh & 1) ? -uu : uu) + ((hh & 2) ? -vv : vv);
    };
    const A = p[X] + Y, AA = p[A] + Z, AB = p[A + 1] + Z, B = p[X + 1] + Y, BA = p[B] + Z, BB = p[B + 1] + Z;
    const l = (a: number, b: number, t: number) => a + t * (b - a);
    return l(
      l(l(g(p[AA], xf, yf, zf), g(p[BA], xf - 1, yf, zf), u), l(g(p[AB], xf, yf - 1, zf), g(p[BB], xf - 1, yf - 1, zf), u), v),
      l(l(g(p[AA + 1], xf, yf, zf - 1), g(p[BA + 1], xf - 1, yf, zf - 1), u), l(g(p[AB + 1], xf, yf - 1, zf - 1), g(p[BB + 1], xf - 1, yf - 1, zf - 1), u), v),
      w,
    );
  }

  fbm2(x: number, y: number, oct = 4, lac = 2.03, gain = 0.5): number {
    let s = 0, a = 1, n = 0;
    for (let i = 0; i < oct; i++) { s += a * this.n2(x, y); n += a; a *= gain; x = x * lac + 13.7; y = y * lac + 7.1; }
    return s / n;
  }

  fbm3(x: number, y: number, z: number, oct = 4, lac = 2.03, gain = 0.5): number {
    let s = 0, a = 1, n = 0;
    for (let i = 0; i < oct; i++) { s += a * this.n3(x, y, z); n += a; a *= gain; x = x * lac + 13.7; y = y * lac + 7.1; z = z * lac + 3.3; }
    return s / n;
  }

  /** Ridged multifractal, [0, 1]: sharp crests (erosion runnels, joints). */
  ridged2(x: number, y: number, oct = 4): number {
    let s = 0, a = 0.5, n = 0;
    for (let i = 0; i < oct; i++) { const r = 1 - Math.abs(this.n2(x, y)); s += a * r * r; n += a; a *= 0.5; x = x * 2.1 + 5.3; y = y * 2.1 + 1.9; }
    return s / n;
  }
}

export const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
