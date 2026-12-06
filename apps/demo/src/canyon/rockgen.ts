/**
 * Procedural canyon rock generators, run off the main thread:
 *  - `wall`: a 72 m wide sandstone cliff panel (stepped cliff/ledge profile, buttresses, joints,
 *    bedding, desert varnish, talus apron, a rounded rim that rolls back onto the plateau);
 *  - `mesa`: a terraced mesa heightfield (unit radius and height) for the far distance.
 * Both return dense indexed meshes with linear RGBA8 vertex colours, plus a coarse proxy of the
 * same surface for Lumina's voxel scene and the "Strata off" comparison.
 */
import { Noise, smoothstep, mix } from './noise';

export interface RockMesh { positions: Float32Array; indices: Uint32Array; colors: Uint8Array }
export interface RockJob { id: number; type: 'wall' | 'mesa'; seed: number; triangles: number }

export const WALL = { width: 72, height: 60, lip: 30, bury: 6 };

type V3 = [number, number, number];

function grid(nu: number, nv: number, at: (u: number, v: number, out: V3, col: V3) => void): RockMesh {
  const positions = new Float32Array(nu * nv * 3), colors = new Uint8Array(nu * nv * 4);
  const p: V3 = [0, 0, 0], c: V3 = [0, 0, 0];
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
    at(i / (nu - 1), j / (nv - 1), p, c);
    const k = j * nu + i;
    positions[k * 3] = p[0]; positions[k * 3 + 1] = p[1]; positions[k * 3 + 2] = p[2];
    colors[k * 4] = Math.min(255, c[0] * 255); colors[k * 4 + 1] = Math.min(255, c[1] * 255); colors[k * 4 + 2] = Math.min(255, c[2] * 255); colors[k * 4 + 3] = 255;
  }
  const indices = new Uint32Array((nu - 1) * (nv - 1) * 6);
  let o = 0;
  for (let j = 0; j < nv - 1; j++) for (let i = 0; i < nu - 1; i++) {
    const a = j * nu + i, b = a + 1, d = a + nu, e = d + 1;
    indices[o++] = a; indices[o++] = b; indices[o++] = e; indices[o++] = a; indices[o++] = e; indices[o++] = d;
  }
  return { positions, indices, colors };
}

// Sediment palette, bottom to top (linear RGB): dark maroon siltstone, red, orange-red cliff
// sandstone, salmon, then the cream cap rock.
const PAL: V3[] = [
  [0.17, 0.07, 0.045], [0.36, 0.13, 0.065], [0.55, 0.22, 0.095], [0.50, 0.22, 0.11],
  [0.62, 0.34, 0.18], [0.74, 0.55, 0.38], [0.66, 0.42, 0.26],
];
const SAND: V3 = [0.58, 0.38, 0.22];
function palette(l: number, out: V3) {
  const x = Math.min(PAL.length - 1.001, Math.max(0, l));
  const i = Math.floor(x), t = smoothstep(0.55, 1, x - i);
  for (let k = 0; k < 3; k++) out[k] = mix(PAL[i][k], PAL[i + 1][k], t);
}

export function wall(seed: number, nu: number, nv: number): RockMesh {
  const n = new Noise(seed);
  const { width: W, height: H, lip: LIP, bury: B } = WALL;
  const FACE = 0.84;
  // terrace breaks (normalised height, recession in metres)
  const steps: Array<[number, number]> = [[0.2, 4], [0.45, 7], [0.66, 3.5], [0.84, 6]];
  const so = seed * 3.7;
  const faceZ = (x: number, y: number): number => {
    const hn = y / H;
    let z = 0;
    const jit = 0.04 * n.fbm2(x / 70 + so, 3.1, 2);
    for (const [h, r] of steps) z -= r * smoothstep(h - 0.03, h + 0.03, hn + jit);
    // talus apron of fallen debris at the foot
    const ap = 1 - smoothstep(-0.12, 0.14, hn + 0.03 * n.fbm2(x / 9, 1.7, 2));
    z += 11 * ap * ap;
    // buttresses and alcoves: vertically elongated, joint-controlled
    const bt = n.fbm2(x / 20 + so, y / 75, 4);
    z += 8 * bt;
    // vertical jointing / rain runnels
    z += 1.6 * n.ridged2(x / 5 + so, y / 34, 3) - 0.6 * n.ridged2(x / 1.6, y / 12, 2);
    // bedding: individual beds weather back by different amounts
    const bed = y / 1.7 + 1.5 * n.fbm2(x / 35, y / 20, 2);
    z += 0.55 * n.n2(bed, so + Math.floor(x / 25)) * (1 - ap);
    // surface roughness at two scales
    z += 0.32 * n.fbm2(x / 1.4, y / 1.4, 4) + 0.07 * n.fbm2(x / 0.32, y / 0.32, 3);
    // panel ends roll back into the cliff so neighbouring panels overlap without visible edges
    const e = smoothstep(0.3 * W, 0.5 * W, Math.abs(x));
    return z - 34 * e * e;
  };
  const col = (x: number, y: number, z: number, slope: number, out: V3) => {
    const hn = y / H;
    const l = hn * 5.6 + 0.5 * n.fbm2(x / 45, y / 9 + so, 3) + 0.15;
    palette(l, out);
    // ledges hold sand and dust, the foot is debris
    const ledge = smoothstep(0.5, 1.8, slope);
    const deb = 1 - smoothstep(0.0, 0.1, hn + 0.03 * n.n2(x / 6, 9.1));
    const sand = Math.max(ledge * 0.75, deb * 0.85);
    for (let k = 0; k < 3; k++) out[k] = mix(out[k], SAND[k] * (0.85 + 0.25 * n.n2(x / 3, y / 3)), sand);
    // desert varnish: dark streaks running down below the ledges
    const st = smoothstep(0.1, 0.65, n.fbm2(x / 2.2 + so, y / 30, 3)) * smoothstep(0.08, 0.3, hn) * (1 - ledge);
    // alcoves are darker and redder, buttress noses bleached
    const cav = smoothstep(-0.6, 0.5, n.fbm2(x / 20 + so, y / 75, 4) + z * 0.02);
    const v = (0.8 + 0.3 * n.fbm2(x / 0.9, y / 0.9, 3)) * (1 - 0.5 * st) * (0.72 + 0.32 * cav);
    out[0] *= v; out[1] *= v * (0.97 - 0.06 * st); out[2] *= v * (0.95 - 0.08 * st);
  };
  const zTop = (x: number) => faceZ(x, H);
  // u runs along +x and v up the face (then back over the rim): the grid winds towards +z
  return grid(nu, nv, (u, v, p, c) => {
    const x = (u - 0.5) * W;
    if (v <= FACE) {
      const y = -B + (v / FACE) * (H + B);
      const z = faceZ(x, y);
      const dy = 0.6, slope = (faceZ(x, y - dy) - faceZ(x, y + dy)) / (2 * dy);
      p[0] = x; p[1] = y; p[2] = z;
      col(x, y, z, slope, c);
    } else {
      // rim rolling back onto the plateau
      const t = (v - FACE) / (1 - FACE);
      const z0 = zTop(x);
      const a = Math.min(1, t * 2.2) * Math.PI / 2;
      const R = 3.5;
      const zr = z0 - R * Math.sin(a), yr = H + R * (1 - Math.cos(a));
      const tb = Math.max(0, t - 0.45) / 0.55;
      const z = zr - tb * (LIP + z0);
      const y = yr + 1.5 * tb * n.fbm2(x / 14, z / 14, 3) + 0.25 * n.fbm2(x / 1.3, z / 1.3, 3) * Math.min(1, t * 4) - 2.5 * tb * tb;
      p[0] = x; p[1] = y; p[2] = z;
      palette(5.5 + 0.6 * n.fbm2(x / 30, z / 30, 2), c);
      const s = 0.5 + 0.5 * smoothstep(-0.2, 0.5, n.fbm2(x / 8, z / 8, 3));
      for (let k = 0; k < 3; k++) c[k] = mix(c[k], SAND[k] * 1.1, s * tb) * (0.85 + 0.25 * n.n2(x / 1.1, z / 1.1));
    }
  });
}

export function mesa(seed: number, res: number): RockMesh {
  const n = new Noise(seed);
  return grid(res, res, (u, v, p, c) => {
    const x = (u - 0.5) * 2.6, z = (0.5 - v) * 2.6; // v runs towards -z so the grid winds upwards
    const r = Math.hypot(x, z), th = Math.atan2(z, x);
    const R = 0.78 + 0.34 * n.fbm2(Math.cos(th) * 1.3 + seed, Math.sin(th) * 1.3, 5) + 0.08 * n.ridged2(Math.cos(th) * 7, Math.sin(th) * 7, 3) + 0.1 * n.fbm2(x * 1.5 + 4, z * 1.5, 3);
    const d = (R - r) / R; // > 0 inside
    // cap cliff, a debris slope, a lower cliff, then the skirt
    let h = 0.04 * smoothstep(-0.55, 0.1, d);
    h += 0.36 * smoothstep(-0.12, -0.04, d + 0.02 * n.n2(x * 20, z * 20));
    h += 0.22 * smoothstep(-0.04, 0.06, d);
    h += 0.38 * smoothstep(0.06, 0.09, d + 0.015 * n.n2(x * 25, z * 25));
    h += 0.02 * n.fbm2(x * 6, z * 6, 3) * smoothstep(0.05, 0.15, d) + 0.006 * n.fbm2(x * 40, z * 40, 3);
    h += 0.015 * n.ridged2(th * 6, h * 30, 3) * smoothstep(-0.3, 0.0, d) * (1 - smoothstep(0.08, 0.12, d));
    h *= smoothstep(1.3, 1.1, Math.max(Math.abs(x), Math.abs(z)));
    p[0] = x; p[1] = h - 0.01; p[2] = z;
    palette(h * 5.2 + 0.4 * n.fbm2(x * 3, h * 20, 2) + 0.6, c);
    const top = smoothstep(0.08, 0.12, d), skirt = 1 - smoothstep(-0.3, -0.1, d);
    for (let k = 0; k < 3; k++) c[k] = mix(c[k], SAND[k], Math.max(top * 0.5, skirt * 0.8)) * (0.85 + 0.25 * n.n2(x * 30, z * 30));
  });
}

