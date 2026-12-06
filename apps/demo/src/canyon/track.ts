/**
 * The canyon road (a closed loop around a central massif) and the landform derived from it:
 * a signed distance field to the road centre line and the terrain height function that the
 * ground mesh, the cliff placement and every scattered prop share.
 */
import { CatmullRomCurve3, Vector3 } from 'three';
import { Noise, smoothstep, mix } from './noise';

const PTS: Array<[number, number]> = [
  [0, -540], [95, -480], [150, -330], [118, -175], [168, -20], [126, 140], [158, 300], [98, 455],
  [10, 535], [-88, 482], [-148, 340], [-112, 178], [-162, 10], [-120, -150], [-155, -320], [-92, -470],
];

export const ROAD_HALF = 4.2; // two 3.6 m lanes + 0.5 m paved edge
export const SHOULDER = 6.6;

export interface RoadSample { x: number; z: number; tx: number; tz: number; s: number }

export class Track {
  readonly curve: CatmullRomCurve3;
  readonly length: number;
  readonly samples: RoadSample[] = [];
  readonly step: number;
  /** +1 when the right-hand normal (-tz, tx) points out of the loop. */
  readonly outSign: number;
  readonly noise = new Noise(7);
  // distance field
  private df: Float32Array;
  private di: Int32Array;
  private dfMin = [0, 0];
  private dfN = [0, 0];
  private readonly cell = 4;

  constructor() {
    this.curve = new CatmullRomCurve3(PTS.map(([x, z]) => new Vector3(x, 0, z)), true, 'centripetal');
    this.length = this.curve.getLength();
    const n = Math.round(this.length / 2);
    this.step = this.length / n;
    const p = new Vector3(), t = new Vector3();
    let area = 0;
    for (let i = 0; i < n; i++) {
      this.curve.getPointAt(i / n, p); this.curve.getTangentAt(i / n, t);
      t.y = 0; t.normalize();
      this.samples.push({ x: p.x, z: p.z, tx: t.x, tz: t.z, s: i * this.step });
    }
    for (let i = 0; i < n; i++) { const a = this.samples[i], b = this.samples[(i + 1) % n]; area += a.x * b.z - b.x * a.z; }
    // area > 0: counter-clockwise in (x, z); then the right normal (-tz, tx) points inwards
    this.outSign = area > 0 ? -1 : 1;

    // signed distance field by splatting every sample into a 4 m grid
    let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (const s of this.samples) { x0 = Math.min(x0, s.x); z0 = Math.min(z0, s.z); x1 = Math.max(x1, s.x); z1 = Math.max(z1, s.z); }
    const R = 260, c = this.cell;
    this.dfMin = [x0 - R, z0 - R];
    const nx = Math.ceil((x1 - x0 + 2 * R) / c) + 1, nz = Math.ceil((z1 - z0 + 2 * R) / c) + 1;
    this.dfN = [nx, nz];
    const d2 = new Float32Array(nx * nz).fill(R * R), idx = new Int32Array(nx * nz).fill(-1);
    const rc = Math.ceil(R / c);
    this.samples.forEach((s, si) => {
      const ci = Math.round((s.x - this.dfMin[0]) / c), cj = Math.round((s.z - this.dfMin[1]) / c);
      for (let j = Math.max(0, cj - rc); j <= Math.min(nz - 1, cj + rc); j++) {
        const dz = this.dfMin[1] + j * c - s.z;
        for (let i = Math.max(0, ci - rc); i <= Math.min(nx - 1, ci + rc); i++) {
          const dx = this.dfMin[0] + i * c - s.x, q = dx * dx + dz * dz, k = j * nx + i;
          if (q < d2[k]) { d2[k] = q; idx[k] = si; }
        }
      }
    });
    this.df = new Float32Array(nx * nz);
    for (let k = 0; k < nx * nz; k++) {
      const si = idx[k];
      if (si < 0) { this.df[k] = R; continue; }
      const s = this.samples[si];
      const i = k % nx, j = (k / nx) | 0;
      const dx = this.dfMin[0] + i * c - s.x, dz = this.dfMin[1] + j * c - s.z;
      // perpendicular offset from the tangent line is smoother than the point distance
      const side = (-s.tz * dx + s.tx * dz) * this.outSign;
      const along = dx * s.tx + dz * s.tz;
      this.df[k] = Math.sign(side || 1) * Math.sqrt(Math.max(0, d2[k] - along * along * 0.999));
    }
    // cells never reached: classify by inside/outside of the loop polygon
    for (let k = 0; k < nx * nz; k++) if (idx[k] < 0) {
      const i = k % nx, j = (k / nx) | 0;
      this.df[k] = this.insideLoop(this.dfMin[0] + i * c, this.dfMin[1] + j * c) ? -R : R;
    }
    this.di = idx;
  }

  private insideLoop(x: number, z: number): boolean {
    let inside = false;
    const S = this.samples;
    for (let i = 0, j = S.length - 1; i < S.length; j = i++) {
      if ((S[i].z > z) !== (S[j].z > z) && x < ((S[j].x - S[i].x) * (z - S[i].z)) / (S[j].z - S[i].z) + S[i].x) inside = !inside;
    }
    return inside;
  }

  /** Signed distance to the road centre line (positive outside the loop), bilinear. */
  dist(x: number, z: number): number {
    const c = this.cell, [nx, nz] = this.dfN;
    const fx = (x - this.dfMin[0]) / c, fz = (z - this.dfMin[1]) / c;
    if (fx < 0 || fz < 0 || fx >= nx - 1 || fz >= nz - 1) {
      // beyond the field: always outside the loop, distance grows with the distance to the field
      const ex = Math.max(0, -fx, fx - (nx - 1)) * c, ez = Math.max(0, -fz, fz - (nz - 1)) * c;
      return 260 + Math.hypot(ex, ez);
    }
    const i = Math.floor(fx), j = Math.floor(fz), u = fx - i, v = fz - j, k = j * nx + i;
    const D = this.df;
    return mix(mix(D[k], D[k + 1], u), mix(D[k + nx], D[k + nx + 1], u), v);
  }

  /** Nearest road sample to a point (or null when far away). */
  nearest(x: number, z: number): RoadSample | null {
    const c = this.cell, [nx, nz] = this.dfN;
    const i = Math.round((x - this.dfMin[0]) / c), j = Math.round((z - this.dfMin[1]) / c);
    if (i < 0 || j < 0 || i >= nx || j >= nz) return null;
    const si = this.di[j * nx + i];
    return si >= 0 ? this.samples[si] : null;
  }

  /** Point, unit tangent and outward normal at arc length s (wraps). */
  frame(s: number, p = new Vector3(), t = new Vector3(), out = new Vector3()) {
    const u = (((s / this.length) % 1) + 1) % 1;
    this.curve.getPointAt(u, p); this.curve.getTangentAt(u, t);
    t.y = 0; t.normalize(); p.y = 0;
    out.set(-t.z * this.outSign, 0, t.x * this.outSign);
    return { p, t, out };
  }

  /** Signed curvature (1/m) at s; positive = bending towards the outside of the loop. */
  curvature(s: number): number {
    const a = this.frame(s - 6).t.clone(), b = this.frame(s + 6).t.clone();
    const cross = a.x * b.z - a.z * b.x;
    return (cross / 12) * this.outSign;
  }

  // ---------------- river ----------------
  /** River centre line (x, z pairs, 4 m apart) and where it crosses the road. */
  river: Float32Array = new Float32Array(0);
  bridge = { s0: 0, s1: 0, s: 0 };
  private rb = [0, 0, 0, 0];
  static readonly WATER_Y = -1.7;

  /** Lay a river along an open valley stretch; it crosses under the road and dies in a slot canyon in the massif. */
  buildRiver(sCross: number) {
    const ctrl: Vector3[] = [];
    const key: Array<[number, number]> = [[-470, 300], [-400, 190], [-320, 70], [-250, 22], [-180, 16], [-110, 17], [-55, 15], [-24, 9], [0, 0], [12, -12], [24, -30], [38, -58], [52, -95], [70, -130]];
    for (const [ds, d] of key) {
      const { p, out } = this.frame(sCross + ds);
      const m = Math.abs(d) > 12 ? 3 * Math.sin((sCross + ds) / 31) : 0;
      ctrl.push(p.clone().addScaledVector(out, d + m));
    }
    const c = new CatmullRomCurve3(ctrl, false, 'centripetal');
    const n = Math.round(c.getLength() / 4);
    this.river = new Float32Array((n + 1) * 2);
    const v = new Vector3();
    let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (let i = 0; i <= n; i++) {
      c.getPointAt(i / n, v); this.river[i * 2] = v.x; this.river[i * 2 + 1] = v.z;
      x0 = Math.min(x0, v.x); z0 = Math.min(z0, v.z); x1 = Math.max(x1, v.x); z1 = Math.max(z1, v.z);
    }
    this.rb = [x0 - 30, z0 - 30, x1 + 30, z1 + 30];
    // bridge span: where the channel (half width ~11 m) is under the road
    let s0 = Infinity, s1 = -Infinity;
    for (let s = sCross - 60; s < sCross + 60; s += 1) {
      const { p } = this.frame(s);
      if (this.riverDist(p.x, p.z) < 12) { s0 = Math.min(s0, s); s1 = Math.max(s1, s); }
    }
    this.bridge = { s0: s0 - 2, s1: s1 + 2, s: sCross };
  }

  /** Distance to the river centre line (large when far). Second value: 0..1 along the river. */
  riverDist(x: number, z: number): number {
    const [bx0, bz0, bx1, bz1] = this.rb;
    if (x < bx0 || z < bz0 || x > bx1 || z > bz1) return 1e4;
    const R = this.river;
    let best = 1e8;
    for (let i = 0; i < R.length / 2 - 1; i++) {
      const ax = R[i * 2], az = R[i * 2 + 1], bx = R[i * 2 + 2], bz = R[i * 2 + 3];
      const dx = bx - ax, dz = bz - az, px = x - ax, pz = z - az;
      const t = Math.max(0, Math.min(1, (px * dx + pz * dz) / (dx * dx + dz * dz)));
      const ex = px - dx * t, ez = pz - dz * t, q = ex * ex + ez * ez;
      if (q < best) best = q;
    }
    return Math.sqrt(best);
  }

  /** True for arc lengths on the bridge deck. */
  onBridge(s: number): boolean {
    const L = this.length, b = this.bridge;
    const w = ((s % L) + L) % L;
    return w >= b.s0 && w <= b.s1;
  }

  // ---------------- landform ----------------

  /** 0 = open valley, 1 = deep narrows (outside of the loop). Smooth in space. */
  narrows(x: number, z: number): number {
    const th = Math.atan2(z / 2.4, x);
    return smoothstep(-0.25, 0.35, Math.sin(th * 2 + 0.55) + 0.35 * Math.sin(th * 5 + 1.3));
  }

  /** Distance from the road centre to the foot of the cliffs. */
  footDist(x: number, z: number): number {
    return 30 + 12 * this.noise.fbm2(x / 110 + 3, z / 110, 3);
  }

  /** Plateau height above the cliffs on either side (0 where the outside opens to a valley). */
  topHeight(x: number, z: number, inside: boolean): number {
    const n = this.noise;
    if (inside) return 54 + 24 * n.fbm2(x / 260, z / 260, 3);
    return (64 + 28 * n.fbm2(x / 240 + 9, z / 240, 3)) * this.narrows(x, z);
  }

  /** Terrain height (the road surface is y = 0), with the river channel carved in. */
  height(x: number, z: number): number {
    const h = this.landHeight(x, z);
    const rd = this.riverDist(x, z);
    if (rd > 16) return h;
    const bed = -2.9 + 0.25 * this.noise.n2(x / 5, z / 5);
    const t = smoothstep(5, 15, rd + 1.2 * this.noise.n2(x / 11, z / 11));
    return mix(bed, Math.min(h, mix(-1.2, h, smoothstep(10, 16, rd))), t);
  }

  private landHeight(x: number, z: number): number {
    const n = this.noise;
    const d = this.dist(x, z), a = Math.abs(d), inside = d < 0;
    if (a < SHOULDER - 0.4) return -0.05;
    const foot = this.footDist(x, z);
    const dune = 0.5 * n.fbm2(x / 9, z / 9, 3) + 1.4 * n.fbm2(x / 45, z / 45, 3);
    let h = 2.4 * Math.pow(smoothstep(SHOULDER - 0.4, foot, a), 1.4) + dune * smoothstep(SHOULDER, 16, a) - 0.05;
    // the valley floor keeps rising gently towards distant hills
    const far = Math.max(0, a - foot);
    const valley = h + 9 * smoothstep(0, 260, far) + 16 * smoothstep(80, 900, far) * (0.6 + 0.6 * n.fbm2(x / 400, z / 400, 3)) + 4 * n.fbm2(x / 130, z / 130, 3) * smoothstep(0, 40, far);
    const top = this.topHeight(x, z, inside);
    const cliff = smoothstep(foot + 3, foot + 15, a);
    const rim = top + 1.2 * n.fbm2(x / 30, z / 30, 3) + 3 * n.fbm2(x / 120, z / 120, 2);
    return inside ? mix(h, rim, cliff) : mix(valley, Math.max(valley, rim), cliff * smoothstep(0.05, 0.3, top / 80));
  }
}
