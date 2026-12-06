/**
 * Arcade-but-convincing car: a dynamic bicycle model (saturating tyre forces, front/rear weight
 * transfer, handbrake drops rear grip), blended to kinematic steering at walking pace; terrain
 * following from the analytic height field; soft collisions against rock, boulders and rails.
 * Simulated at a fixed 120 Hz; `pose(alpha)` interpolates for rendering.
 */
import { Euler, Vector3 } from 'three';
import type { Car } from '../shared/cars';
import { Track, ROAD_HALF, SHOULDER } from './track';
import type { Circle } from './rocks';
import type { Segment } from './world';

export interface Controls { throttle: number; brake: number; steer: number; handbrake: boolean; boost: boolean }
export const DT = 1 / 120;

const G = 9.81, M = 1350, A = 1.22, B = 1.38, WB = A + B, IZ = 2100, TRACK_W = 1.6;

export type Surface = 'road' | 'gravel' | 'dirt' | 'water';

interface State { x: number; z: number; y: number; yaw: number; pitch: number; roll: number; gp: number; gr: number }

export class Vehicle {
  // integrated state
  x = 0; z = 0; y = 0; yaw = 0;
  vx = 0; vy = 0; // body frame: forward, left (m/s)
  r = 0; // yaw rate (rad/s, + = left)
  delta = 0; // front wheel angle (rad, + = left)
  // suspension / body
  vyH = 0; pitch = 0; pitchV = 0; roll = 0; rollV = 0; gp = 0; gr = 0;
  // outputs for effects, audio, HUD
  ax = 0; ay = 0; slipF = 0; slipR = 0; surface: Surface = 'road'; braking = false; airborne = false;
  rpm = 900; gear = 1; boosting = false; wheelDist = 0; impact = 0; s = 0;
  private prev: State = { x: 0, z: 0, y: 0, yaw: 0, pitch: 0, roll: 0, gp: 0, gr: 0 };
  private cur: State = { x: 0, z: 0, y: 0, yaw: 0, pitch: 0, roll: 0, gp: 0, gr: 0 };
  private grid = new Map<number, Circle[]>();
  private segs: Segment[] = [];

  constructor(readonly track: Track, readonly car: Car, colliders: Circle[], rails: Segment[]) {
    for (const c of colliders) {
      const k = this.key(Math.floor(c.x / 16), Math.floor(c.z / 16));
      (this.grid.get(k) ?? this.grid.set(k, []).get(k)!).push(c);
    }
    this.segs = rails;
  }
  private key(i: number, j: number) { return (i + 4096) * 8192 + (j + 4096); }

  get speed() { return Math.hypot(this.vx, this.vy); }
  /** World-space forward unit vector (model nose is +X). */
  fwd(out = new Vector3()) { return out.set(Math.cos(this.yaw), 0, -Math.sin(this.yaw)); }

  /** Put the car on the right-hand lane at arc length s, facing the direction of travel. */
  place(s: number, dir = 1) {
    const { p, t, out } = this.track.frame(s);
    const lane = this.track.outSign * 1.85 * dir;
    this.x = p.x + out.x * lane; this.z = p.z + out.z * lane;
    this.yaw = Math.atan2(-t.z * dir, t.x * dir);
    this.vx = this.vy = this.r = this.delta = 0;
    this.y = this.groundY(this.x, this.z); this.vyH = 0; this.pitch = this.roll = this.pitchV = this.rollV = 0;
    this.s = s;
    this.snap(); this.snap();
  }

  /** Height of the drivable surface (road and bridge deck at y = 0). */
  groundY(x: number, z: number): number {
    const d = Math.abs(this.track.dist(x, z));
    if (d < ROAD_HALF + 0.6) {
      const n = this.track.nearest(x, z);
      if (n && this.track.onBridge(n.s)) return 0;
    }
    if (d < SHOULDER - 0.4 && this.track.riverDist(x, z) > 16) return 0;
    return Math.max(this.track.height(x, z), this.track.riverDist(x, z) < 12 ? Track.WATER_Y - 0.35 : -1e3);
  }

  private snap() {
    this.prev = this.cur;
    this.cur = { x: this.x, z: this.z, y: this.y, yaw: this.yaw, pitch: this.pitch, roll: this.roll, gp: this.gp, gr: this.gr };
  }

  step(c: Controls) {
    const dt = DT;
    const tr = this.track;
    const d = Math.abs(tr.dist(this.x, this.z));
    const inWater = tr.riverDist(this.x, this.z) < 9 && this.y < -0.8;
    this.surface = inWater ? 'water' : d < ROAD_HALF + 0.3 || (tr.onBridge(this.s) && d < ROAD_HALF + 0.6) ? 'road' : d < SHOULDER ? 'gravel' : 'dirt';
    const mu = { road: 1.08, gravel: 0.82, dirt: 0.72, water: 0.45 }[this.surface];
    const roll = { road: 0.012, gravel: 0.03, dirt: 0.045, water: 0.25 }[this.surface];

    const v = this.vx, vabs = Math.abs(v);
    // speed-sensitive steering, smoothed
    // (lock falls off faster with speed so full keyboard steer at 110 km/h is a hard turn at the
    // grip limit, not a spin)
    const maxSteer = 0.6 / (1 + vabs / 11);
    const target = -c.steer * maxSteer;
    this.delta += Math.max(-dt * 3.2, Math.min(dt * 3.2, target - this.delta));

    // longitudinal: power-limited drive (RWD), brakes, reverse, drag
    this.boosting = c.boost && c.throttle > 0.1;
    const power = (this.boosting ? 360 : 230) * 1000;
    const nr = M * G * (A / WB) + M * this.ax * 0.12; // rear load grows under acceleration
    const nf = M * G - nr;
    let fx = 0;
    this.braking = false;
    if (c.throttle > 0) fx += Math.min(c.throttle * power / Math.max(vabs, 4), mu * nr * 1.4) * (v < -0.5 ? 2 : 1);
    if (c.brake > 0) {
      if (v > 0.6) { fx -= c.brake * mu * M * G * 0.95; this.braking = true; }
      else if (c.throttle <= 0.05) fx -= c.brake * 5200 * (v > -13 ? 1 : 0); // reverse
    }
    if (c.handbrake) { fx -= Math.sign(v) * Math.min(vabs * M * 2, mu * nr * 0.3); this.braking = this.braking || vabs > 1; }
    fx -= 0.42 * v * vabs + roll * M * G * Math.sign(v) * Math.min(1, vabs);

    // lateral: saturating tyres on slip angles
    const vs = Math.max(vabs, 0.5);
    this.slipF = Math.atan2(this.vy + A * this.r, vs) - this.delta * Math.sign(v || 1);
    this.slipR = Math.atan2(this.vy - B * this.r, vs);
    const tyre = (slip: number, n: number, m: number) => -m * n * Math.tanh(slip * 7) * (1 - 0.12 * Math.min(1, Math.abs(slip) * 2));
    const rearMu = c.handbrake ? mu * 0.5 : mu * (this.boosting ? 0.95 : 1.07);
    const fyf = tyre(this.slipF, nf, mu), fyr = tyre(this.slipR, nr, rearMu);
    const cd = Math.cos(this.delta);
    const axb = fx / M + this.r * this.vy;
    const ayb = (fyf * cd + fyr) / M - this.r * v;
    const rdot = (A * fyf * cd - B * fyr) / IZ;
    // at walking pace the tyre model is stiff: blend to kinematic steering
    const k = Math.min(1, vabs / 5);
    const rKin = (v * Math.tan(this.delta)) / WB;
    this.vx += axb * dt;
    this.vy = (this.vy + ayb * dt) * k;
    this.r = (this.r + rdot * dt) * k + rKin * (1 - k);
    // stability assist: pull the yaw rate back towards what the steering and grip allow, gently,
    // and not while the handbrake or a power slide is asked for (drifts stay possible)
    if (!c.handbrake && !(this.boosting && c.throttle > 0.5) && vabs > 8) {
      const rMax = (mu * G) / vabs, rWant = Math.max(-rMax, Math.min(rMax, (v * Math.tan(this.delta)) / WB));
      const over = Math.abs(this.r) > Math.abs(rWant) && Math.sign(this.r) === Math.sign(rWant || this.r);
      if (over) this.r += (rWant - this.r) * Math.min(1, dt * 2.2);
    }
    if (c.throttle <= 0 && c.brake <= 0 && vabs < 0.3) this.vx *= 0.9;
    this.ax = axb; this.ay = (fyf * cd + fyr) / M;

    // integrate in world space
    this.yaw += this.r * dt;
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    // forward (cy, -sy), left (-sy, -cy)
    let wx = cy * this.vx - sy * this.vy, wz = -sy * this.vx - cy * this.vy;
    this.x += wx * dt; this.z += wz * dt;

    // collisions
    this.impact = Math.max(0, this.impact - dt * 3);
    const push = (nx: number, nz: number, pen: number) => {
      this.x += nx * pen; this.z += nz * pen;
      const vn = wx * nx + wz * nz;
      if (vn < 0) {
        this.impact = Math.max(this.impact, Math.min(1, -vn / 15));
        wx -= nx * vn * 1.25; wz -= nz * vn * 1.25;
        wx *= 0.985; wz *= 0.985;
        this.vx = cy * wx - sy * wz; this.vy = -sy * wx - cy * wz;
        this.r *= 0.85;
      }
    };
    const pts: Array<[number, number]> = [[1.35, 0], [-1.35, 0]];
    for (const [ox] of pts) {
      const px = this.x + cy * ox, pz = this.z - sy * ox, R = 1.0;
      // circles (boulders, hoodoos, arch legs)
      const ci = Math.floor(px / 16), cj = Math.floor(pz / 16);
      for (let i = ci - 1; i <= ci + 1; i++) for (let j = cj - 1; j <= cj + 1; j++) for (const o of this.grid.get(this.key(i, j)) ?? []) {
        const dx = px - o.x, dz = pz - o.z, dd = Math.hypot(dx, dz);
        if (dd < o.r + R && dd > 1e-4) push(dx / dd, dz / dd, o.r + R - dd);
      }
      // rails and gate posts
      for (const sg of this.segs) {
        if (Math.abs(sg.ax - px) > 8 || Math.abs(sg.az - pz) > 8) continue;
        const ex = sg.bx - sg.ax, ez = sg.bz - sg.az, l2 = ex * ex + ez * ez || 1;
        const t = Math.max(0, Math.min(1, ((px - sg.ax) * ex + (pz - sg.az) * ez) / l2));
        const qx = px - (sg.ax + ex * t), qz = pz - (sg.az + ez * t), dd = Math.hypot(qx, qz);
        if (dd < R * 0.9 && dd > 1e-4) push(qx / dd, qz / dd, R * 0.9 - dd);
      }
      // rock: steep terrain is a soft wall
      const h0 = this.groundY(px, pz);
      if (h0 - this.y > 1.1) {
        const e = 1.0;
        const gx = this.groundY(px + e, pz) - this.groundY(px - e, pz), gz = this.groundY(px, pz + e) - this.groundY(px, pz - e);
        const gl = Math.hypot(gx, gz) || 1;
        push(-gx / gl, -gz / gl, 0.12);
      }
    }

    // suspension: follow the four contact patches
    const fx2 = cy * 1.3, fz2 = -sy * 1.3, lx = -sy * TRACK_W / 2, lz = -cy * TRACK_W / 2;
    const hF = (this.groundY(this.x + fx2 + lx, this.z + fz2 + lz) + this.groundY(this.x + fx2 - lx, this.z + fz2 - lz)) / 2;
    const hR = (this.groundY(this.x - fx2 + lx, this.z - fz2 + lz) + this.groundY(this.x - fx2 - lx, this.z - fz2 - lz)) / 2;
    const hL = (this.groundY(this.x + fx2 + lx, this.z + fz2 + lz) + this.groundY(this.x - fx2 + lx, this.z - fz2 + lz)) / 2;
    const hRt = (this.groundY(this.x + fx2 - lx, this.z + fz2 - lz) + this.groundY(this.x - fx2 - lx, this.z - fz2 - lz)) / 2;
    const hg = (hF + hR) / 2;
    this.gp = Math.atan2(hF - hR, 2.6); this.gr = Math.atan2(hL - hRt, TRACK_W);
    // vertical: spring onto the ground, free fall when it drops away (crests)
    this.vyH -= G * dt;
    this.y += this.vyH * dt;
    this.airborne = this.y > hg + 0.05;
    if (this.y <= hg) { if (this.vyH < -6) this.impact = Math.max(this.impact, Math.min(1, -this.vyH / 14)); this.y = hg; this.vyH = 0; }
    // body weight transfer: springs towards the accelerations
    const pt = Math.max(-0.07, Math.min(0.07, this.ax * 0.0075)), rt = Math.max(-0.09, Math.min(0.09, this.ay * 0.011));
    this.pitchV += ((pt - this.pitch) * 90 - this.pitchV * 11) * dt; this.pitch += this.pitchV * dt;
    this.rollV += ((rt - this.roll) * 80 - this.rollV * 10) * dt; this.roll += this.rollV * dt;

    // drivetrain readout
    this.wheelDist += this.vx * dt;
    const kmh = vabs * 3.6;
    const ups = [0, 50, 90, 130, 170, 215, 1e9];
    if (v < -0.5) this.gear = -1;
    else { let g = 1; while (kmh > ups[g] && g < 6) g++; this.gear = g; }
    const lo = this.gear > 0 ? ups[this.gear - 1] : 0, hi = this.gear > 0 ? Math.min(ups[this.gear], 260) : 30;
    const spin = (this.surface !== 'road' || c.handbrake) && c.throttle > 0.5 ? 0.25 : 0;
    this.rpm += ((900 + Math.min(1, Math.max(0, (kmh - lo * 0.75) / Math.max(1, hi - lo * 0.75)) + spin) * 6300 * (0.3 + 0.7 * Math.max(c.throttle, 0.3)) - this.rpm) * Math.min(1, dt * 10));

    const n = tr.nearest(this.x, this.z);
    if (n) this.s = n.s;
    this.snap();
  }

  /** Interpolated pose for rendering; applies the car transform and wheel animation. */
  apply(alpha: number) {
    const a = this.prev, b = this.cur;
    const lerp = (p: number, q: number) => p + (q - p) * alpha;
    let dy = b.yaw - a.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy));
    const root = this.car.root;
    root.position.set(lerp(a.x, b.x), lerp(a.y, b.y), lerp(a.z, b.z));
    _e.set(lerp(a.gr, b.gr) + lerp(a.roll, b.roll), a.yaw + dy * alpha, lerp(a.gp, b.gp) + lerp(a.pitch, b.pitch), 'YZX');
    root.quaternion.setFromEuler(_e);
    root.updateMatrixWorld(true);
  }

  /** Interpolated world position. */
  position(out = new Vector3()) { return out.copy(this.car.root.position); }
}
const _e = new Euler();

/** Autopilot: follows the right-hand lane at a speed the next bends allow. */
export function autopilot(v: Vehicle, track: Track, aggression = 1): Controls {
  const spd = v.speed;
  const look = 9 + spd * 0.55;
  const { p, out } = track.frame(v.s + look);
  const lane = track.outSign * 1.85;
  const tx = p.x + out.x * lane - v.x, tz = p.z + out.z * lane - v.z;
  const cy = Math.cos(v.yaw), sy = Math.sin(v.yaw);
  const fwd = tx * cy - tz * sy, left = -tx * sy - tz * cy;
  const ang = Math.atan2(left, Math.max(0.5, fwd));
  const maxSteer = 0.6 / (1 + spd / 11);
  const steer = Math.max(-1, Math.min(1, (-ang * 1.6) / maxSteer));
  let vmax = 40 * aggression;
  for (let ds = 10; ds < 140; ds += 10) {
    const k = Math.abs(track.curvature(v.s + ds));
    const lim = Math.sqrt((7.2 * aggression) / Math.max(k, 1e-4)) + ds * 0.12;
    vmax = Math.min(vmax, lim);
  }
  const e = vmax - spd;
  return { throttle: e > 0 ? Math.min(1, e * 0.25) : 0, brake: e < -2 ? Math.min(1, -e * 0.12) : 0, steer, handbrake: false, boost: false };
}
