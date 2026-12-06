/**
 * Procedural vegetation and rock meshes. Conifers are a tapered trunk plus whorls of drooping,
 * V-folded branch cards textured with a canvas-drawn needle spray (alpha tested); normals are
 * bent towards the crown's outward direction so foliage shades softly. Rocks are noise-displaced
 * icospheres. Every species has two mesh LODs; far trees use impostors (impostor.ts).
 */
import {
  BufferGeometry,
  CanvasTexture,
  Color,
  Float32BufferAttribute,
  IcosahedronGeometry,
  LinearMipmapLinearFilter,
  SRGBColorSpace,
  Vector3,
  type Texture,
} from 'three';

export type SpeciesKind = 'conifer' | 'shrub' | 'rock';

export interface ConiferShape {
  height: number;
  /** crown starts at this fraction of the height */
  crownBase: number;
  /** crown radius / height */
  crownRatio: number;
  /** whorl spacing in metres */
  tier: number;
  branches: number;
  droop: number;
  /** exponent of the crown profile (1 = cone, < 1 = fuller, > 1 = spire) */
  profile: number;
  trunk: Color;
  needles: Color;
  tips: Color;
  /** needle density in the card texture 0..1 */
  fullness: number;
  seed: number;
}

export interface BuiltSpecies {
  kind: SpeciesKind;
  lod0: BufferGeometry;
  lod1: BufferGeometry;
  texture: Texture | null;
  /** bounding sphere centre height and radius at scale 1 */
  centerY: number;
  radius: number;
  height: number;
}

function rng(seed: number) {
  let s = (seed * 2654435761) >>> 0 || 1;
  return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return (s >>> 0) / 4294967296; };
}

/** Branch spray texture: stem along +u, twigs and needles, alpha-tested. Top 8 px are solid white (trunk). */
export function branchTexture(needles: Color, tips: Color, fullness: number, seed: number): CanvasTexture {
  const W = 512, H = 256;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const g = c.getContext('2d')!;
  g.clearRect(0, 0, W, H);
  g.fillStyle = '#ffffff';
  g.fillRect(0, 0, W, 8);
  const r = rng(seed);
  const col = (k: number, t: number) => {
    const a = needles.clone().convertLinearToSRGB(), b = tips.clone().convertLinearToSRGB();
    const m = a.lerp(b, t);
    return `rgb(${Math.round(m.r * 255 * k)},${Math.round(m.g * 255 * k)},${Math.round(m.b * 255 * k)})`;
  };
  const cy = H * 0.56;
  // main stem
  g.strokeStyle = '#3a2a1c';
  g.lineWidth = 5;
  g.beginPath(); g.moveTo(0, cy); g.quadraticCurveTo(W * 0.5, cy + 6, W * 0.97, cy - 4); g.stroke();
  const twigs = Math.round(22 + fullness * 16);
  for (let i = 0; i < twigs; i++) {
    const t = 0.03 + (i / twigs) * 0.92;
    const x0 = t * W * 0.97, y0 = cy + 6 * Math.sin(t * 3.14);
    const side = i % 2 ? 1 : -1;
    const len = (0.2 + 0.34 * Math.sin(Math.min(1, t * 1.2) * 3.14)) * H * (0.75 + 0.3 * r());
    const ang = side * (0.7 + 0.35 * r());
    const x1 = x0 + Math.cos(ang) * len * 0.5 + len * 0.5, y1 = y0 + Math.sin(ang) * len;
    // needle mass: an irregular filled blob along the twig keeps alpha-tested cards full
    const nx = -(y1 - y0), ny = x1 - x0, nl = Math.hypot(nx, ny) || 1;
    const bw = (0.16 + 0.12 * fullness) * len;
    g.fillStyle = col(0.55 + 0.2 * r(), 0.05);
    g.beginPath();
    const pts = 9;
    for (let k = 0; k <= pts; k++) {
      const s2 = k / pts, w2 = Math.sin(s2 * Math.PI) * bw * (0.75 + 0.5 * r());
      g.lineTo(x0 + (x1 - x0) * s2 + (nx / nl) * w2, y0 + (y1 - y0) * s2 + (ny / nl) * w2);
    }
    for (let k = pts; k >= 0; k--) {
      const s2 = k / pts, w2 = Math.sin(s2 * Math.PI) * bw * (0.75 + 0.5 * r());
      g.lineTo(x0 + (x1 - x0) * s2 - (nx / nl) * w2, y0 + (y1 - y0) * s2 - (ny / nl) * w2);
    }
    g.closePath(); g.fill();
    g.strokeStyle = '#2e2418'; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    // needles: jagged outline and lighter new growth towards the tip
    const n = Math.round(16 + fullness * 18);
    for (let k = 0; k < n; k++) {
      const s2 = k / n;
      const px = x0 + (x1 - x0) * s2, py = y0 + (y1 - y0) * s2;
      const tipT = Math.max(0, s2 - 0.55) / 0.45;
      for (const sgn of [-1, 1]) {
        const na = Math.atan2(y1 - y0, x1 - x0) + sgn * (0.8 + 0.5 * r());
        const nlen = bw * (0.9 + 0.7 * r()) + 3;
        g.strokeStyle = col(0.7 + 0.5 * r(), tipT * 0.95 + 0.15 * r());
        g.lineWidth = 2.6;
        g.beginPath(); g.moveTo(px, py); g.lineTo(px + Math.cos(na) * nlen, py + Math.sin(na) * nlen); g.stroke();
      }
    }
  }
  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.anisotropy = 4;
  tex.generateMipmaps = true;
  return tex;
}

class Builder {
  pos: number[] = []; nrm: number[] = []; uv: number[] = []; col: number[] = []; idx: number[] = [];
  v(p: Vector3, n: Vector3, u: number, v: number, c: Color, k = 1): number {
    this.pos.push(p.x, p.y, p.z); this.nrm.push(n.x, n.y, n.z); this.uv.push(u, v); this.col.push(c.r * k, c.g * k, c.b * k);
    return this.pos.length / 3 - 1;
  }
  build(): BufferGeometry {
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new Float32BufferAttribute(this.nrm, 3));
    g.setAttribute('uv', new Float32BufferAttribute(this.uv, 2));
    g.setAttribute('color', new Float32BufferAttribute(this.col, 3));
    g.setIndex(this.idx);
    g.computeBoundingSphere();
    g.computeBoundingBox();
    return g;
  }
}

function trunk(b: Builder, h: number, r0: number, sides: number, rings: number, color: Color, rand: () => number) {
  const base = b.pos.length / 3;
  const lean = new Vector3((rand() - 0.5) * 0.02 * h, 0, (rand() - 0.5) * 0.02 * h);
  const p = new Vector3(), n = new Vector3();
  for (let i = 0; i <= rings; i++) {
    const t = i / rings;
    const r = r0 * (1 - t * 0.92) * (i === 0 ? 1.35 : 1);
    for (let s = 0; s <= sides; s++) {
      const a = (s / sides) * Math.PI * 2;
      n.set(Math.cos(a), 0.15, Math.sin(a)).normalize();
      p.set(Math.cos(a) * r + lean.x * t * t, t * h - (i === 0 ? 0.25 : 0), Math.sin(a) * r + lean.z * t * t);
      b.v(p, n, s / sides, 0.985, color, 0.8 + 0.3 * t);
    }
  }
  for (let i = 0; i < rings; i++) for (let s = 0; s < sides; s++) {
    const a = base + i * (sides + 1) + s, c = a + sides + 1;
    b.idx.push(a, c, a + 1, a + 1, c, c + 1);
  }
}

/** Conifer (spruce, fir, larch, pine-ish): whorls of drooping V-folded branch cards. */
export function buildConifer(sh: ConiferShape, detail: 0 | 1): BufferGeometry {
  const b = new Builder();
  const rand = rng(sh.seed + detail * 31);
  const H = sh.height;
  trunk(b, H * 0.98, Math.max(0.12, H * 0.018), detail ? 5 : 8, detail ? 2 : 5, sh.trunk, rand);
  const yb = H * sh.crownBase;
  const Rmax = H * sh.crownRatio;
  const tier = sh.tier * (detail ? 1.9 : 1);
  const tiers = Math.max(3, Math.round((H - yb) / tier));
  const segs = detail ? 1 : 3;
  const center = new Vector3(0, yb + (H - yb) * 0.35, 0);
  const white = new Color(1, 1, 1);
  const P = new Vector3(), N = new Vector3(), out = new Vector3(), dir = new Vector3(), perp = new Vector3(), up = new Vector3(), card = new Vector3();
  for (let t = 0; t < tiers; t++) {
    const f = (t + rand() * 0.4) / tiers;
    const y = yb + (H - yb) * f * 0.97;
    const R = Math.max(0.25, Rmax * Math.pow(1 - f, sh.profile) * (0.85 + rand() * 0.3));
    const nb = Math.max(3, Math.round((sh.branches + (detail ? -1 : 0)) * (0.55 + 0.45 * (1 - f))));
    const phase = rand() * Math.PI * 2;
    for (let k = 0; k < nb; k++) {
      const a = phase + (k / nb) * Math.PI * 2 + (rand() - 0.5) * 0.5;
      dir.set(Math.cos(a), 0, Math.sin(a));
      perp.set(-dir.z, 0, dir.x);
      const L = R * (0.85 + rand() * 0.25) * (detail ? 1.15 : 1);
      const Wd = Math.max(0.45, L * 0.8) * (detail ? 1.3 : 1);
      const droop = sh.droop * (0.7 + 0.6 * rand());
      const fold = 0.18 + 0.1 * rand();
      const ao = 0.45 + 0.55 * Math.min(1, f * 1.3 + 0.2);
      const rows: number[][] = [];
      for (let s = 0; s <= segs; s++) {
        const u = s / segs;
        // branch spine: out from the trunk, sagging then lifting slightly at the tip
        P.copy(dir).multiplyScalar(L * u);
        P.y = y - droop * L * (0.55 * u * u) + 0.12 * L * u * u * u * u;
        const w = Wd * (0.35 + 0.65 * Math.sin(Math.min(1, u * 1.1 + 0.08) * Math.PI * 0.62)) * 0.5;
        const row: number[] = [];
        for (const side of [-1, 0, 1]) {
          card.copy(P).addScaledVector(perp, side * w);
          card.y -= Math.abs(side) * w * fold * 2;
          // normals: outward from the crown, lifted to the sky
          out.copy(card).sub(center).normalize();
          up.set(0, 1, 0);
          N.copy(out).multiplyScalar(0.75).addScaledVector(up, 0.45).normalize();
          const shade = ao * (0.7 + 0.3 * u);
          row.push(b.v(card, N, u * 0.98, 0.06 + (side + 1) * 0.43, white, shade));
        }
        rows.push(row);
      }
      for (let s = 0; s < segs; s++) {
        const r0 = rows[s], r1 = rows[s + 1];
        for (let c = 0; c < 2; c++) b.idx.push(r0[c], r1[c], r0[c + 1], r0[c + 1], r1[c], r1[c + 1]);
      }
    }
  }
  return b.build();
}

/** Low shrub (juniper / dwarf pine): cards radiating from a short base. */
export function buildShrub(seed: number, detail: 0 | 1): BufferGeometry {
  const b = new Builder();
  const rand = rng(seed + detail * 17);
  const white = new Color(1, 1, 1);
  const n = detail ? 9 : 22;
  const segs = detail ? 1 : 2;
  const dir = new Vector3(), perp = new Vector3(), P = new Vector3(), N = new Vector3();
  for (let k = 0; k < n; k++) {
    const a = rand() * Math.PI * 2;
    const elev = 0.15 + rand() * 0.9;
    dir.set(Math.cos(a) * Math.cos(elev), Math.sin(elev), Math.sin(a) * Math.cos(elev));
    perp.set(-Math.sin(a), 0, Math.cos(a));
    const L = (0.7 + rand() * 0.6) * (detail ? 1.15 : 1);
    const W = L * 0.55 * (detail ? 1.3 : 1);
    const rows: number[][] = [];
    for (let s = 0; s <= segs; s++) {
      const u = s / segs;
      const row: number[] = [];
      for (const side of [-1, 0, 1]) {
        P.copy(dir).multiplyScalar(L * u).addScaledVector(perp, side * W * 0.5 * (0.4 + 0.6 * Math.sin(Math.min(1, u + 0.1) * 2.2)));
        P.y = P.y * 0.8 - u * u * 0.15 - Math.abs(side) * 0.08 + 0.05;
        N.set(P.x, P.y + 0.6, P.z).normalize();
        row.push(b.v(P, N, u * 0.98, 0.06 + (side + 1) * 0.43, white, 0.55 + 0.45 * u));
      }
      rows.push(row);
    }
    for (let s = 0; s < segs; s++) {
      const r0 = rows[s], r1 = rows[s + 1];
      for (let c = 0; c < 2; c++) b.idx.push(r0[c], r1[c], r0[c + 1], r0[c + 1], r1[c], r1[c + 1]);
    }
  }
  return b.build();
}

// small 3D value noise for rocks
function hash3(x: number, y: number, z: number, s: number): number {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 2147483647) ^ Math.imul(s, 1274126177);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
function vnoise(x: number, y: number, z: number, s: number): number {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy), w = fz * fz * (3 - 2 * fz);
  let r = 0;
  for (let k = 0; k < 8; k++) {
    const dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
    r += hash3(ix + dx, iy + dy, iz + dz, s) * (dx ? u : 1 - u) * (dy ? v : 1 - v) * (dz ? w : 1 - w);
  }
  return r;
}

/** Boulder: displaced icosphere, flattened underside, slightly faceted. */
export function buildRock(seed: number, detail: 0 | 1): BufferGeometry {
  const g = new IcosahedronGeometry(1, detail ? 1 : 3).toNonIndexed();
  const p = g.attributes.position as Float32BufferAttribute;
  const v = new Vector3();
  const r = rng(seed);
  const sx = 1.2 + r() * 0.6, sy = 0.7 + r() * 0.3, sz = 0.9 + r() * 0.4;
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    let d = 0, amp = 0.35, f = 1.3;
    for (let o = 0; o < 4; o++) { d += (vnoise(v.x * f + 10, v.y * f, v.z * f, seed + o) - 0.5) * amp; amp *= 0.5; f *= 2.1; }
    // a couple of planar cuts make it read as fractured stone
    v.multiplyScalar(1 + d);
    v.set(v.x * sx, v.y * sy, v.z * sz);
    if (v.y < -0.1) v.y = -0.1 + (v.y + 0.1) * 0.25;
    p.setXYZ(i, v.x, v.y + 0.12, v.z);
  }
  g.computeVertexNormals();
  // smooth-ish normals for the high LOD (merge by position), faceted for the low LOD looks fine far away
  const out = new BufferGeometry();
  out.setAttribute('position', p);
  out.setAttribute('normal', g.attributes.normal);
  const cols = new Float32Array(p.count * 3).fill(1);
  out.setAttribute('color', new Float32BufferAttribute(cols, 3));
  const uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) { uv[i * 2] = 0.5; uv[i * 2 + 1] = 0.985; }
  out.setAttribute('uv', new Float32BufferAttribute(uv, 2));
  out.computeBoundingSphere();
  out.computeBoundingBox();
  return out;
}

export function finish(kind: SpeciesKind, lod0: BufferGeometry, lod1: BufferGeometry, texture: Texture | null): BuiltSpecies {
  const bb = lod0.boundingBox!;
  const centerY = (bb.min.y + bb.max.y) / 2;
  const ext = new Vector3().subVectors(bb.max, bb.min);
  const radius = Math.max(ext.x, ext.y, ext.z) * 0.5 * 1.04;
  return { kind, lod0, lod1, texture, centerY, radius, height: bb.max.y };
}
