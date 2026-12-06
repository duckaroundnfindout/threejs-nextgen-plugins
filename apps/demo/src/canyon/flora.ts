/**
 * Desert vegetation, all procedural geometry with baked vertex colour: sagebrush and creosote
 * (twigs + hundreds of small leaf cards with outward "foliage" normals, so they shade like a soft
 * volume instead of a blob), dead brush, dry bunchgrass tufts, saguaros with ribbed arms that
 * elbow upwards, barrel cacti, prickly pear pads, yucca rosettes and ocotillo whips.
 * Each kind is one InstancedMesh with per-instance tint; shrubs and cacti submit a soft analytic
 * Lumina occluder per instance so they ground themselves with contact shadows.
 */
import {
  BufferGeometry, Color, Float32BufferAttribute, Group, InstancedMesh, Matrix4, MeshStandardMaterial, Quaternion, Vector3,
} from 'three';
import { Track, SHOULDER } from './track';
import { Noise, rng, smoothstep } from './noise';

type RGB = [number, number, number];

/** Non-indexed triangle soup with explicit normals and colours. */
class Soup {
  p: number[] = []; n: number[] = []; c: number[] = []; both = false;
  tri(a: Vector3, b: Vector3, c: Vector3, na: Vector3, nb: Vector3, nc: Vector3, ca: RGB, cb: RGB = ca, cc: RGB = cb) {
    this.p.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
    this.n.push(na.x, na.y, na.z, nb.x, nb.y, nb.z, nc.x, nc.y, nc.z);
    this.c.push(...ca, ...cb, ...cc);
    // cards: also the reverse winding with the same normal (a DoubleSide material would flip it)
    if (this.both) {
      this.p.push(a.x, a.y, a.z, c.x, c.y, c.z, b.x, b.y, b.z);
      this.n.push(na.x, na.y, na.z, nc.x, nc.y, nc.z, nb.x, nb.y, nb.z);
      this.c.push(...ca, ...cc, ...cb);
    }
  }
  geometry(): BufferGeometry {
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(this.p, 3));
    g.setAttribute('normal', new Float32BufferAttribute(this.n, 3));
    g.setAttribute('color', new Float32BufferAttribute(this.c, 3));
    g.computeBoundingSphere(); g.computeBoundingBox();
    return g;
  }
}

const v = (x = 0, y = 0, z = 0) => new Vector3(x, y, z);
const lerpC = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const mulC = (a: RGB, k: number): RGB => [a[0] * k, a[1] * k, a[2] * k];

/** Tapered 3-sided stem from a to b (radius ra -> rb). */
function stem(s: Soup, a: Vector3, b: Vector3, ra: number, rb: number, ca: RGB, cb: RGB, sides = 3) {
  const d = b.clone().sub(a).normalize();
  const u = Math.abs(d.y) < 0.9 ? v(0, 1, 0).cross(d).normalize() : v(1, 0, 0).cross(d).normalize();
  const w = d.clone().cross(u);
  const ring = (c: Vector3, r: number, k: number) => {
    const ang = (k / sides) * Math.PI * 2;
    const n = u.clone().multiplyScalar(Math.cos(ang)).addScaledVector(w, Math.sin(ang));
    return [c.clone().addScaledVector(n, r), n] as const;
  };
  for (let k = 0; k < sides; k++) {
    const [a0, n0] = ring(a, ra, k), [a1, n1] = ring(a, ra, k + 1), [b0] = ring(b, rb, k), [b1] = ring(b, rb, k + 1);
    s.tri(a0, a1, b1, n0, n1, n1, ca, ca, cb);
    s.tri(a0, b1, b0, n0, n1, n0, ca, cb, cb);
  }
}

export interface ShrubStyle { leaves: number; twigs: number; w: number; h: number; leaf: number; colA: RGB; colB: RGB; dry: number; open: number }

/** A woody shrub: twigs from the crown base, small leaf triangles in an ellipsoidal shell. */
export function shrubGeometry(seed: number, st: ShrubStyle): BufferGeometry {
  const r = rng(seed), s = new Soup();
  const bark: RGB = [0.16, 0.12, 0.09], barkTip: RGB = [0.3, 0.25, 0.2];
  const tips: Vector3[] = [];
  for (let i = 0; i < st.twigs; i++) {
    const a = r() * Math.PI * 2, el = 0.35 + r() * 0.9;
    const len = 0.55 + r() * 0.45;
    const tip = v(Math.cos(a) * Math.cos(el) * st.w * len, Math.sin(el) * st.h * len * 1.05 + 0.05, Math.sin(a) * Math.cos(el) * st.w * len);
    const base = v((r() - 0.5) * 0.08, 0, (r() - 0.5) * 0.08);
    const mid = base.clone().lerp(tip, 0.5).add(v((r() - 0.5) * 0.12, 0.06, (r() - 0.5) * 0.12));
    stem(s, base, mid, 0.022, 0.014, bark, bark);
    stem(s, mid, tip, 0.014, 0.004, bark, barkTip);
    tips.push(tip, mid.clone().lerp(tip, 0.6));
  }
  const c = v(0, st.h * 0.45, 0);
  s.both = true;
  const t1 = v(), t2 = v(), t3 = v(), n = v();
  for (let i = 0; i < st.leaves; i++) {
    // clump around twig tips, some fill inside
    const at = tips[Math.floor(r() * tips.length)];
    const p = at.clone().add(v((r() - 0.5), (r() - 0.35), (r() - 0.5)).multiplyScalar(st.w * (0.25 + st.open * 0.3)));
    // keep inside the crown ellipsoid
    const e = Math.hypot(p.x / st.w, (p.y - c.y) / (st.h * 0.62), p.z / st.w);
    if (e > 1.05) p.sub(c).multiplyScalar(1.02 / e).add(c);
    if (p.y < 0.04) p.y = 0.04 + r() * 0.05;
    n.copy(p).sub(c).multiply(v(1, 1.4, 1)).normalize();
    n.y = n.y * 0.7 + 0.3; n.normalize();
    const sz = st.leaf * (0.6 + r() * 0.8);
    const ax = v(r() - 0.5, r() - 0.5, r() - 0.5).normalize();
    const ay = n.clone().cross(ax).normalize();
    // narrow leaves (sage / creosote), not confetti
    t1.copy(p).addScaledVector(ax, sz);
    t2.copy(p).addScaledVector(ay, sz * 0.22).addScaledVector(ax, -sz * 0.5);
    t3.copy(p).addScaledVector(ay, -sz * 0.22).addScaledVector(ax, -sz * 0.5);
    // darker inside (self-occlusion), drier at the bottom
    const inner = Math.min(1, e);
    let col = lerpC(st.colA, st.colB, r());
    if (r() < st.dry) col = lerpC(col, [0.42, 0.33, 0.21], 0.6 + r() * 0.4);
    col = mulC(col, 0.68 + 0.38 * inner * (0.6 + 0.4 * Math.min(1, p.y / st.h + 0.3)));
    s.tri(t1, t2, t3, n, n, n, col);
  }
  return s.geometry();
}

/** Dry bunchgrass: curved tapered blades fanning out from a tight base. */
export function grassGeometry(seed: number, blades = 18, height = 0.45): BufferGeometry {
  const r = rng(seed), s = new Soup();
  s.both = true;
  const base: RGB = [0.36, 0.3, 0.18];
  for (let i = 0; i < blades; i++) {
    const a = r() * Math.PI * 2, lean = 0.15 + r() * 0.55, h = height * (0.55 + r() * 0.6), w = 0.012 + r() * 0.01;
    const dir = v(Math.cos(a), 0, Math.sin(a));
    const side = v(-dir.z, 0, dir.x);
    const o = dir.clone().multiplyScalar(r() * 0.05);
    const tipC: RGB = r() < 0.25 ? [0.78, 0.7, 0.5] : lerpC([0.66, 0.55, 0.33], [0.74, 0.64, 0.42], r());
    const pts: Vector3[] = [];
    for (let k = 0; k <= 3; k++) {
      const t = k / 3;
      pts.push(o.clone().addScaledVector(dir, lean * h * t * t).setY(h * (t - 0.25 * lean * t * t)));
    }
    const nrm = v(0, 1, 0).addScaledVector(dir, 0.35).normalize();
    for (let k = 0; k < 3; k++) {
      const t0 = k / 3, t1 = (k + 1) / 3, w0 = w * (1 - t0), w1 = w * (1 - t1);
      const a0 = pts[k].clone().addScaledVector(side, w0), a1 = pts[k].clone().addScaledVector(side, -w0);
      const b0 = pts[k + 1].clone().addScaledVector(side, w1), b1 = pts[k + 1].clone().addScaledVector(side, -w1);
      const c0 = lerpC(base, tipC, t0), c1 = lerpC(base, tipC, t1);
      s.tri(a0, a1, b1, nrm, nrm, nrm, c0, c0, c1);
      if (k < 2) s.tri(a0, b1, b0, nrm, nrm, nrm, c0, c1, c1);
    }
  }
  return s.geometry();
}

/** Ribbed tube along a polyline with per-point radius; ends taper to domes. */
function ribTube(s: Soup, path: Vector3[], radius: number[], col: (t: number, rib: number) => RGB, sides = 16, ribs = 12, ribDepth = 0.08) {
  const rings: Array<{ p: Vector3[]; n: Vector3[]; c: RGB[] }> = [];
  let u = v(1, 0, 0);
  for (let i = 0; i < path.length; i++) {
    const d = path[Math.min(path.length - 1, i + 1)].clone().sub(path[Math.max(0, i - 1)]).normalize();
    u = u.clone().sub(d.clone().multiplyScalar(u.dot(d))).normalize(); // parallel transport
    if (!Number.isFinite(u.x) || u.lengthSq() < 0.5) u = Math.abs(d.y) < 0.9 ? v(0, 1, 0).cross(d).normalize() : v(1, 0, 0).cross(d).normalize();
    const w = d.clone().cross(u);
    const ring = { p: [] as Vector3[], n: [] as Vector3[], c: [] as RGB[] };
    for (let k = 0; k <= sides; k++) {
      const a = (k / sides) * Math.PI * 2, rib = 0.5 + 0.5 * Math.cos(a * ribs);
      const n = u.clone().multiplyScalar(Math.cos(a)).addScaledVector(w, Math.sin(a));
      ring.p.push(path[i].clone().addScaledVector(n, radius[i] * (1 - ribDepth + ribDepth * rib)));
      ring.n.push(n.clone().addScaledVector(d, radius[i] < radius[Math.max(0, i - 1)] * 0.8 ? 0.6 : 0).normalize());
      ring.c.push(col(i / (path.length - 1), rib));
    }
    rings.push(ring);
  }
  for (let i = 0; i < rings.length - 1; i++) for (let k = 0; k < sides; k++) {
    const A = rings[i], B = rings[i + 1];
    s.tri(A.p[k], A.p[k + 1], B.p[k + 1], A.n[k], A.n[k + 1], B.n[k + 1], A.c[k], A.c[k + 1], B.c[k + 1]);
    s.tri(A.p[k], B.p[k + 1], B.p[k], A.n[k], B.n[k + 1], B.n[k], A.c[k], B.c[k + 1], B.c[k]);
  }
}

/** Dome cap points appended to a path ending at `end` heading `dir`. */
function domed(path: Vector3[], radius: number[], r: number, dir: Vector3) {
  const end = path[path.length - 1];
  for (const [f, k] of [[0.35, 0.92], [0.65, 0.7], [0.88, 0.4], [1, 0.04]] as const) { path.push(end.clone().addScaledVector(dir, r * f * 0.85)); radius.push(r * k); }
}

const cactusCol = (base: RGB, foot = true) => (t: number, rib: number): RGB => {
  const c = mulC(base, 0.62 + 0.45 * rib);
  // corky brown foot on the trunk, paler new growth at the crowns
  return foot && t < 0.08 ? lerpC(c, [0.42, 0.36, 0.24], 0.6 * (1 - t / 0.08)) : t > 0.95 ? lerpC(c, [0.5, 0.52, 0.32], 0.3) : c;
};

export function saguaroGeometry(seed: number): BufferGeometry {
  const r = rng(seed), s = new Soup();
  const H = 3.6 + r() * 2.2, R = 0.24 + r() * 0.06;
  const base: RGB = [0.23, 0.33, 0.16];
  const trunk: Vector3[] = [], tr: number[] = [];
  for (let i = 0; i <= 10; i++) { const t = i / 10; trunk.push(v(Math.sin(t * 2 + seed) * 0.05, H * t, Math.cos(t * 3 + seed) * 0.04)); tr.push(R * (1.08 - 0.12 * t)); }
  domed(trunk, tr, tr[tr.length - 1], v(0, 1, 0));
  ribTube(s, trunk, tr, cactusCol(base), 18, 13, 0.1);
  const arms = Math.floor(r() * 4);
  for (let i = 0; i < arms; i++) {
    const a = r() * Math.PI * 2, h0 = H * (0.35 + r() * 0.3), out = 0.45 + r() * 0.35, up = 0.6 + r() * (H - h0) * 0.55, ar = R * (0.62 + r() * 0.15);
    const d = v(Math.cos(a), 0, Math.sin(a));
    const p: Vector3[] = [], rr: number[] = [];
    // out, elbow (quarter circle), up
    p.push(d.clone().multiplyScalar(R * 0.5).setY(h0)); rr.push(ar * 0.95);
    for (let k = 0; k <= 6; k++) {
      const t = (k / 6) * Math.PI / 2;
      p.push(d.clone().multiplyScalar(R * 0.5 + out * (1 - Math.cos(t)) + 0.15).setY(h0 + out * Math.sin(t) * 0.9)); rr.push(ar);
    }
    const top = p[p.length - 1].clone();
    for (let k = 1; k <= 4; k++) { p.push(top.clone().setY(top.y + up * k / 4)); rr.push(ar * (1 - 0.06 * k / 4)); }
    domed(p, rr, rr[rr.length - 1], v(0, 1, 0));
    ribTube(s, p, rr, cactusCol(base, false), 14, 10, 0.1);
  }
  return s.geometry();
}

export function barrelGeometry(seed: number): BufferGeometry {
  const r = rng(seed), s = new Soup();
  const H = 0.45 + r() * 0.35, R = 0.26 + r() * 0.08;
  const p: Vector3[] = [], rr: number[] = [];
  for (let i = 0; i <= 6; i++) { const t = i / 6; p.push(v(0, H * t, 0)); rr.push(R * (0.85 + 0.2 * Math.sin(t * Math.PI * 0.9))); }
  domed(p, rr, rr[rr.length - 1], v(0, 1, 0));
  ribTube(s, p, rr, (t, rib) => {
    const c = mulC([0.3, 0.38, 0.17], 0.55 + 0.5 * rib);
    // reddish spines on the ridges, yellow fruit crown
    const sp = lerpC(c, [0.62, 0.32, 0.18], rib > 0.85 ? 0.55 : 0);
    return t > 0.88 ? lerpC(sp, [0.78, 0.66, 0.2], 0.7) : sp;
  }, 22, 18, 0.16);
  return s.geometry();
}

export function pricklyPearGeometry(seed: number): BufferGeometry {
  const r = rng(seed), s = new Soup();
  const pad = (c: Vector3, yaw: number, tilt: number, sz: number, col: RGB) => {
    // flat lens: rim of 12 points, two faces
    const q = new Quaternion().setFromAxisAngle(v(0, 1, 0), yaw).multiply(new Quaternion().setFromAxisAngle(v(1, 0, 0), tilt));
    const rim: Vector3[] = [];
    for (let k = 0; k < 12; k++) { const a = (k / 12) * Math.PI * 2; rim.push(v(Math.sin(a) * sz * 0.78, Math.cos(a) * sz + sz, 0).applyQuaternion(q).add(c)); }
    const fn = v(0, 0, 1).applyQuaternion(q), bn = fn.clone().negate();
    const f = v(0, sz, sz * 0.12).applyQuaternion(q).add(c), b = v(0, sz, -sz * 0.12).applyQuaternion(q).add(c);
    for (let k = 0; k < 12; k++) {
      const a = rim[k], bb = rim[(k + 1) % 12];
      const na = a.clone().sub(c).normalize(), nb = bb.clone().sub(c).normalize();
      const nfa = fn.clone().add(na.clone().multiplyScalar(0.6)).normalize(), nfb = fn.clone().add(nb.clone().multiplyScalar(0.6)).normalize();
      const nba = bn.clone().add(na.clone().multiplyScalar(0.6)).normalize(), nbb = bn.clone().add(nb.clone().multiplyScalar(0.6)).normalize();
      const edge = mulC(col, 0.8);
      s.tri(f, a, bb, fn, nfa, nfb, col, edge, edge);
      s.tri(b, bb, a, bn, nbb, nba, col, edge, edge);
    }
    return v(0, sz * 2, 0).applyQuaternion(q).add(c);
  };
  const grow = (c: Vector3, yaw: number, depth: number, sz: number) => {
    const col: RGB = lerpC([0.3, 0.42, 0.2], [0.42, 0.46, 0.22], r());
    const tip = pad(c, yaw, (r() - 0.5) * 0.7, sz, r() < 0.15 ? lerpC(col, [0.45, 0.28, 0.32], 0.5) : col);
    if (depth > 0) for (let k = 0; k < 1 + Math.floor(r() * 2.4); k++) grow(tip.clone().lerp(c, 0.15), yaw + (r() - 0.5) * 2.2, depth - 1, sz * (0.75 + r() * 0.2));
  };
  for (let i = 0; i < 3; i++) grow(v((r() - 0.5) * 0.4, 0, (r() - 0.5) * 0.4), r() * 6.28, 2, 0.17 + r() * 0.05);
  return s.geometry();
}

export function yuccaGeometry(seed: number): BufferGeometry {
  const r = rng(seed), s = new Soup();
  s.both = true;
  const n = 46;
  for (let i = 0; i < n; i++) {
    const a = r() * Math.PI * 2, el = 0.25 + Math.pow(r(), 0.7) * 1.2, len = 0.45 + r() * 0.35, w = 0.025 + r() * 0.012;
    const d = v(Math.cos(a) * Math.cos(el), Math.sin(el), Math.sin(a) * Math.cos(el));
    const side = v(-Math.sin(a), 0, Math.cos(a));
    const b = v(0, 0.12, 0), tip = b.clone().addScaledVector(d, len).add(v(0, -0.05 * (1 - d.y), 0));
    const mid = b.clone().addScaledVector(d, len * 0.4);
    const nrm = v(0, 1, 0).addScaledVector(d, 0.5).normalize();
    const col: RGB = lerpC([0.3, 0.4, 0.3], [0.42, 0.48, 0.34], r());
    const dry: RGB = el < 0.45 ? [0.45, 0.38, 0.26] : col;
    s.tri(b.clone().addScaledVector(side, w), mid.clone().addScaledVector(side, w), tip, nrm, nrm, nrm, mulC(col, 0.6), col, dry);
    s.tri(b.clone().addScaledVector(side, -w), tip, mid.clone().addScaledVector(side, -w), nrm, nrm, nrm, mulC(col, 0.6), dry, col);
    s.tri(b.clone().addScaledVector(side, w), tip, b.clone().addScaledVector(side, -w), nrm, nrm, nrm, mulC(col, 0.6), dry, mulC(col, 0.6));
  }
  // a short shaggy trunk of dead leaves
  s.both = false;
  stem(s, v(0, 0, 0), v(0, 0.16, 0), 0.09, 0.08, [0.36, 0.3, 0.22], [0.42, 0.36, 0.26], 6);
  return s.geometry();
}

export function ocotilloGeometry(seed: number): BufferGeometry {
  const r = rng(seed), s = new Soup();
  const n = 9 + Math.floor(r() * 6);
  for (let i = 0; i < n; i++) {
    const a = r() * Math.PI * 2, lean = 0.12 + r() * 0.3, h = 2.2 + r() * 2;
    const pts: Vector3[] = [v((r() - 0.5) * 0.15, 0, (r() - 0.5) * 0.15)];
    for (let k = 1; k <= 4; k++) { const t = k / 4; pts.push(pts[0].clone().add(v(Math.cos(a) * lean * h * t * (0.6 + 0.4 * t), h * t, Math.sin(a) * lean * h * t * (0.6 + 0.4 * t)))); }
    for (let k = 0; k < 4; k++) stem(s, pts[k], pts[k + 1], 0.035 * (1 - k / 4.6), 0.035 * (1 - (k + 1) / 4.6), [0.26, 0.26, 0.2], k > 1 ? [0.3, 0.36, 0.2] : [0.27, 0.27, 0.2], 4);
    // red flower tip
    stem(s, pts[4], pts[4].clone().add(v(0, 0.18, 0)), 0.02, 0.005, [0.75, 0.22, 0.12], [0.85, 0.3, 0.12], 4);
  }
  return s.geometry();
}

// ---------------------------------------------------------------------------------- placement

export interface FloraSet { mesh: InstancedMesh; kind: string }

export function buildFlora(track: Track, opts: { detail: number; seed?: number }): { group: Group; count: number } {
  const D = opts.detail;
  const group = new Group(); group.name = 'flora';
  const rand = rng(opts.seed ?? 401), noise = new Noise(91);
  const N = track.samples.length;
  const UP = v(0, 1, 0);
  const flat = (x: number, z: number, k = 1.2) => Math.abs(track.height(x + 1.5, z) - track.height(x - 1.5, z)) + Math.abs(track.height(x, z + 1.5) - track.height(x, z - 1.5)) < k;
  const clear = (x: number, z: number, m = 1) => track.riverDist(x, z) > 9 && Math.abs(track.dist(x, z)) > SHOULDER + m;
  // patchy vegetation: denser along the road (runoff) and in noise-driven clumps
  const patch = (x: number, z: number) => smoothstep(-0.35, 0.45, noise.fbm2(x / 45, z / 45, 3));

  type Accept = (x: number, z: number, h: number, d: number) => boolean;
  const place = (count: number, accept: Accept, near: number, range: number, scale: [number, number], squash = 0.25) => {
    const out: Matrix4[] = [];
    let tries = 0;
    while (out.length < count && tries++ < count * 40) {
      const sm = track.samples[Math.floor(rand() * N)];
      const d = (rand() < 0.5 ? -1 : 1) * (SHOULDER + near + Math.pow(rand(), 1.6) * range);
      const x = sm.x - sm.tz * track.outSign * d + (rand() - 0.5) * 6, z = sm.z + sm.tx * track.outSign * d + (rand() - 0.5) * 6;
      const h = track.height(x, z);
      if (!accept(x, z, h, Math.abs(track.dist(x, z)))) continue;
      const sc = scale[0] + Math.pow(rand(), 1.5) * (scale[1] - scale[0]);
      const tilt = new Quaternion().setFromAxisAngle(v(rand() - 0.5, 0, rand() - 0.5).normalize(), (rand() - 0.5) * 0.12);
      out.push(new Matrix4().compose(v(x, h - 0.04, z), new Quaternion().setFromAxisAngle(UP, rand() * 6.28).premultiply(tilt), v(sc * (1 + (rand() - 0.5) * squash), sc * (1 + (rand() - 0.5) * squash), sc * (1 + (rand() - 0.5) * squash))));
    }
    return out;
  };

  const mat = (name: string, rough: number) => new MeshStandardMaterial({ vertexColors: true, roughness: rough, name });
  const foliage = mat('foliage', 0.9), cactus = mat('cactus', 0.62), grass = mat('grass', 0.95);
  const tint = new Color();
  let count = 0;
  const add = (geos: BufferGeometry[], m: MeshStandardMaterial, list: Matrix4[], tints: RGB[], occl?: { type: 'sphere' | 'capsule'; radius: number; height?: number; offset?: [number, number, number] }) => {
    // split the instances across the geometry variants
    geos.forEach((g, gi) => {
      const mine = list.filter((_, i) => i % geos.length === gi);
      if (!mine.length) return;
      const im = new InstancedMesh(g, m, mine.length);
      mine.forEach((mm, i) => {
        im.setMatrixAt(i, mm);
        const t = tints[Math.floor(rand() * tints.length)], k = 0.85 + rand() * 0.3;
        im.setColorAt(i, tint.setRGB(t[0] * k, t[1] * k, t[2] * k));
      });
      im.castShadow = true; im.receiveShadow = true; im.userData.luminaIgnore = true;
      if (occl) im.userData.luminaOccluder = { ...occl, flags: 1 | 2 };
      im.computeBoundingSphere();
      group.add(im); count += mine.length;
    });
  };

  const sage: ShrubStyle = { leaves: 230, twigs: 14, w: 0.75, h: 0.75, leaf: 0.115, colA: [0.45, 0.48, 0.38], colB: [0.56, 0.58, 0.46], dry: 0.15, open: 0.4 };
  const creo: ShrubStyle = { leaves: 220, twigs: 16, w: 0.8, h: 1.25, leaf: 0.095, colA: [0.26, 0.31, 0.13], colB: [0.36, 0.4, 0.18], dry: 0.1, open: 0.9 };
  const dead: ShrubStyle = { leaves: 120, twigs: 22, w: 0.7, h: 0.6, leaf: 0.08, colA: [0.48, 0.38, 0.25], colB: [0.56, 0.46, 0.32], dry: 0.6, open: 0.8 };
  const ripa: ShrubStyle = { leaves: 280, twigs: 16, w: 0.95, h: 1.1, leaf: 0.14, colA: [0.2, 0.3, 0.1], colB: [0.3, 0.4, 0.14], dry: 0.05, open: 0.6 };
  const dryLand = (x: number, z: number, h: number) => h < 12 && flat(x, z) && clear(x, z);

  add([shrubGeometry(1, sage), shrubGeometry(2, sage), shrubGeometry(3, { ...sage, w: 0.6, h: 0.55 })], foliage,
    place(Math.round(1100 * D), (x, z, h) => dryLand(x, z, h) && rand() < 0.35 + 0.65 * patch(x, z), 1.5, 70, [0.6, 1.5]),
    [[1, 1, 1], [0.95, 0.98, 1.05], [1.05, 1, 0.9]]);
  add([shrubGeometry(4, creo), shrubGeometry(5, creo)], foliage,
    place(Math.round(650 * D), (x, z, h) => dryLand(x, z, h) && rand() < patch(x, z), 3, 90, [0.7, 1.6]),
    [[1, 1, 1], [1.08, 1.04, 0.9]]);
  add([shrubGeometry(6, dead), shrubGeometry(7, dead)], foliage,
    place(Math.round(320 * D), (x, z, h) => dryLand(x, z, h), 1, 60, [0.5, 1.2]), [[1, 1, 1], [0.9, 0.85, 0.8]]);
  add([shrubGeometry(8, ripa), shrubGeometry(9, ripa)], foliage,
    place(Math.round(300 * D), (x, z, h) => h < 2 && track.riverDist(x, z) > 8 && track.riverDist(x, z) < 18 && Math.abs(track.dist(x, z)) > SHOULDER + 1, 1, 40, [0.8, 1.7]),
    [[1, 1, 1], [0.9, 1.05, 0.85]]);

  // bunchgrass: thick along the shoulders and in clumps
  add([grassGeometry(11, 14), grassGeometry(12, 18, 0.55), grassGeometry(13, 10, 0.35)], grass,
    place(Math.round(7000 * D), (x, z, h, d) => h < 14 && flat(x, z, 2) && clear(x, z, 0.4) && rand() < (d < SHOULDER + 8 ? 0.8 : 0.15 + 0.85 * patch(x, z)), 0.3, 55, [0.6, 1.5], 0.4),
    [[1, 1, 1], [1.05, 1, 0.92], [0.9, 0.88, 0.8], [1.1, 1.05, 0.95]]);

  // cacti
  const cactusLand = (x: number, z: number, h: number, m = 3) => h < 9 && flat(x, z) && track.narrows(x, z) < 0.5 && track.riverDist(x, z) > 14 && Math.abs(track.dist(x, z)) > SHOULDER + m;
  add([saguaroGeometry(21), saguaroGeometry(22), saguaroGeometry(23), saguaroGeometry(24)], cactus,
    place(Math.round(110 * D), (x, z, h) => cactusLand(x, z, h), 3, 70, [0.75, 1.25], 0.15),
    [[1, 1, 1], [0.92, 1, 0.9]]);
  add([barrelGeometry(31), barrelGeometry(32)], cactus,
    place(Math.round(260 * D), (x, z, h) => cactusLand(x, z, h, 1.5), 1.5, 40, [0.7, 1.4]), [[1, 1, 1]]);
  add([pricklyPearGeometry(41), pricklyPearGeometry(42)], cactus,
    place(Math.round(240 * D), (x, z, h) => cactusLand(x, z, h, 1.5), 1.5, 50, [0.8, 1.5]), [[1, 1, 1], [1.05, 1, 0.85]]);
  add([yuccaGeometry(51), yuccaGeometry(52)], foliage,
    place(Math.round(280 * D), (x, z, h) => cactusLand(x, z, h, 1.5) && rand() < patch(x, z) + 0.3, 1.5, 60, [0.8, 1.5]), [[1, 1, 1], [0.95, 1, 1.08]]);
  add([ocotilloGeometry(61), ocotilloGeometry(62)], cactus,
    place(Math.round(70 * D), (x, z, h) => cactusLand(x, z, h), 4, 60, [0.85, 1.2]), [[1, 1, 1]]);
  return { group, count };
}
