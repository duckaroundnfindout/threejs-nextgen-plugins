/**
 * Procedural vegetation and rock meshes plus their canvas-drawn textures.
 *
 * Every tree species gets one 512×640 texture atlas: the top 256 rows are a bark tile (tileable in
 * both directions, sampled with `fract` in the shader so it repeats along the trunk), the rest is
 * foliage: a conifer branch spray (stem along +u at v = FOL_MID) or a broadleaf leaf cluster
 * (attached at the left edge). Trunk vertices carry uv.y > 1 (bark), foliage cards uv.y ≤ 0.6.
 *
 * - Conifers: tapered bark trunk, whorls of drooping V-folded branch cards with a random roll,
 *   hanging "curtain" cards under the branches (spruce), a crossed leader at the top.
 * - Broadleaf: bole + limbs + twigs as tapered tubes, leaf-cluster cards along the twigs and on
 *   the crown shell.
 * - Foliage normals are bent to the crown envelope (soft, volumetric shading); vertex colours
 *   carry crown-depth ambient occlusion.
 * - Rocks: noise-displaced icospheres.
 *
 * Every species has two mesh LODs; far trees use impostors (impostor.ts).
 */
import {
  BufferGeometry,
  CanvasTexture,
  Color,
  Float32BufferAttribute,
  IcosahedronGeometry,
  LinearMipmapLinearFilter,
  RepeatWrapping,
  SRGBColorSpace,
  Vector3,
  type Texture,
} from 'three';

export type SpeciesKind = 'conifer' | 'broadleaf' | 'shrub' | 'rock';
export type BarkStyle = 'scaly' | 'furrowed' | 'birch' | 'smooth';

/** Atlas layout (v = 1 at the canvas top). */
export const TEX_W = 512, TEX_H = 640, BARK_PX = 256;
/** v above this is bark */
export const BARK_V = 1 - BARK_PX / TEX_H;
const FOL_TOP = 0.585, FOL_MID = 0.3, FOL_BOT = 0.015;
/** metres of trunk per bark tile (vertical) and per u repeat around */
const BARK_TILE = 0.5;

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
  /** hanging branchlet curtains under each branch 0..1 (spruce ≈ 1) */
  hang: number;
  /** random roll of the branch cards about their spine (radians) */
  roll: number;
  /** upward lift of the branch at the trunk (slope) */
  lift: number;
  bark: BarkStyle;
  seed: number;
}

export interface BroadleafShape {
  height: number;
  /** clear bole as a fraction of the height */
  bole: number;
  /** crown radius / height */
  crownRatio: number;
  /** main limbs */
  limbs: number;
  /** limb angle from vertical (radians) */
  spread: number;
  /** twigs per limb */
  twigs: number;
  /** leaf-cluster card size (m) */
  leafSize: number;
  /** 0..1 pendulous twigs (birch) */
  weep: number;
  /** leaf cards on the crown shell */
  shell: number;
  trunk: Color;
  leaves: Color;
  leavesAlt: Color;
  bark: BarkStyle;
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
  /** max horizontal distance from the trunk axis */
  radiusXZ: number;
  height: number;
}

export function rng(seed: number) {
  let s = (seed * 2654435761) >>> 0 || 1;
  return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return (s >>> 0) / 4294967296; };
}

// ---------------------------------------------------------------------------------------------
// textures
// ---------------------------------------------------------------------------------------------

const css = (c: Color, k = 1, a = 1) => {
  const s = c.clone().convertLinearToSRGB();
  return `rgba(${Math.round(Math.min(1, s.r * k) * 255)},${Math.round(Math.min(1, s.g * k) * 255)},${Math.round(Math.min(1, s.b * k) * 255)},${a})`;
};

/** Draw a tileable bark strip into rows [0, BARK_PX). */
function drawBark(g: CanvasRenderingContext2D, style: BarkStyle, base: Color, r: () => number): void {
  const W = TEX_W, H = BARK_PX;
  g.save();
  g.beginPath(); g.rect(0, 0, W, H); g.clip();
  g.fillStyle = css(base);
  g.fillRect(0, 0, W, H);
  const wrap = (fn: (dx: number, dy: number) => void) => { for (const dy of [-H, 0, H]) for (const dx of [-W, 0, W]) fn(dx, dy); };
  const blob = (x: number, y: number, rx: number, ry: number, col: string) => wrap((dx, dy) => {
    g.fillStyle = col; g.beginPath(); g.ellipse(x + dx, y + dy, rx, ry, 0, 0, Math.PI * 2); g.fill();
  });
  if (style === 'scaly') {
    // small overlapping flakes, dark gaps between them
    for (let i = 0; i < 520; i++) {
      const x = r() * W, y = r() * H, rx = 9 + r() * 16, ry = 5 + r() * 8, k = 0.6 + r() * 0.75;
      blob(x, y + 1.5, rx + 1.5, ry + 1.5, css(base, 0.35));
      blob(x, y, rx, ry, css(base, k));
    }
  } else if (style === 'furrowed') {
    // vertical plates split by deep wavy furrows (periodic in y so the tile repeats)
    for (let i = 0; i < 300; i++) blob(r() * W, r() * H, 6 + r() * 14, 10 + r() * 22, css(base, 0.75 + r() * 0.6));
    for (let i = 0; i < 26; i++) {
      const x0 = r() * W, a = 4 + r() * 8, ph = r() * 6.28, w = 2 + r() * 4;
      wrap((dx) => {
        g.strokeStyle = css(base, 0.22); g.lineWidth = w;
        g.beginPath();
        for (let y = -4; y <= H + 4; y += 8) g.lineTo(x0 + dx + Math.sin((y / H) * Math.PI * 2 * 2 + ph) * a, y);
        g.stroke();
      });
    }
    for (let i = 0; i < 160; i++) {
      const x = r() * W, y = r() * H, w = 6 + r() * 16;
      wrap((dx, dy) => { g.strokeStyle = css(base, 0.35); g.lineWidth = 1.5; g.beginPath(); g.moveTo(x + dx, y + dy); g.lineTo(x + dx + w, y + dy + (r() - 0.5) * 3); g.stroke(); });
    }
  } else if (style === 'birch') {
    for (let i = 0; i < 200; i++) blob(r() * W, r() * H, 10 + r() * 30, 3 + r() * 6, css(base, 0.88 + r() * 0.15));
    // lenticels: short dark horizontal dashes
    for (let i = 0; i < 260; i++) {
      const x = r() * W, y = r() * H, w = 6 + r() * 30, h = 1.2 + r() * 2.5;
      wrap((dx, dy) => { g.fillStyle = `rgba(30,26,24,${0.55 + r() * 0.4})`; g.fillRect(x + dx, y + dy, w, h); });
    }
    // a few black scars
    for (let i = 0; i < 9; i++) blob(r() * W, r() * H, 8 + r() * 22, 4 + r() * 10, 'rgba(22,20,18,0.92)');
  } else {
    for (let i = 0; i < 420; i++) blob(r() * W, r() * H, 6 + r() * 26, 4 + r() * 16, css(base, 0.8 + r() * 0.4, 0.5));
    for (let i = 0; i < 40; i++) blob(r() * W, r() * H, 10 + r() * 30, 2 + r() * 3, css(base, 0.6, 0.6));
  }
  // grain
  for (let i = 0; i < 2600; i++) {
    g.fillStyle = r() < 0.5 ? 'rgba(0,0,0,0.18)' : 'rgba(255,255,255,0.08)';
    g.fillRect(r() * W, r() * H, 1 + r() * 2, 1 + r() * 2);
  }
  g.restore();
}

/** Conifer branch spray: stem along +u at v = FOL_MID, twigs and needles both sides. */
function drawSpray(g: CanvasRenderingContext2D, needles: Color, tips: Color, fullness: number, r: () => number): void {
  const W = TEX_W, y0 = BARK_PX, H = TEX_H - BARK_PX;
  const cy = TEX_H - FOL_MID * TEX_H;
  const maxHalf = Math.min(cy - (TEX_H - FOL_TOP * TEX_H), (TEX_H - FOL_BOT * TEX_H) - cy) - 6;
  g.save();
  g.beginPath(); g.rect(0, y0, W, H); g.clip();
  const col = (k: number, t: number, a = 1) => {
    const c = needles.clone().lerp(tips, Math.min(1, Math.max(0, t)));
    return css(c, k, a);
  };
  g.lineCap = 'round';
  // main stem
  g.strokeStyle = '#3a2a1c';
  g.lineWidth = 6;
  g.beginPath(); g.moveTo(0, cy); g.quadraticCurveTo(W * 0.5, cy + 5, W * 0.98, cy - 3); g.stroke();
  const twigs = Math.round(26 + fullness * 18);
  // back layer (darker, older growth) then front layer
  for (const layer of [0, 1]) {
    for (let i = 0; i < twigs; i++) {
      const t = 0.03 + ((i + layer * 0.5) / twigs) * 0.93;
      const x0 = t * W * 0.97, yy = cy + 5 * Math.sin(t * 3.14);
      const side = (i + layer) % 2 ? 1 : -1;
      const env = Math.sin(Math.min(1, t * 1.15 + 0.05) * Math.PI) * 0.75 + 0.25;
      const len = maxHalf * env * (0.8 + 0.25 * r()) * (layer ? 1 : 0.92);
      const ang = side * (0.62 + 0.3 * r());
      const x1 = x0 + Math.cos(ang) * len * 0.55 + len * 0.45, y1 = yy + Math.sin(ang) * len;
      const dx = x1 - x0, dy = y1 - yy, dl = Math.hypot(dx, dy) || 1;
      const nx = -dy / dl, ny = dx / dl;
      // needle mass keeps the alpha-tested card full
      const bw = (0.14 + 0.12 * fullness) * len;
      g.fillStyle = col(0.42 + 0.15 * r() + layer * 0.12, 0.05);
      g.beginPath();
      for (let k = 0; k <= 10; k++) { const s = k / 10, w = Math.sin(s * Math.PI) * bw * (0.7 + 0.5 * r()); g.lineTo(x0 + dx * s + nx * w, yy + dy * s + ny * w); }
      for (let k = 10; k >= 0; k--) { const s = k / 10, w = Math.sin(s * Math.PI) * bw * (0.7 + 0.5 * r()); g.lineTo(x0 + dx * s - nx * w, yy + dy * s - ny * w); }
      g.closePath(); g.fill();
      g.strokeStyle = '#2e2418'; g.lineWidth = 2;
      g.beginPath(); g.moveTo(x0, yy); g.lineTo(x1, y1); g.stroke();
      // needles: short strokes along the twig, lighter new growth towards the tip
      const n = Math.round(18 + fullness * 22);
      for (let k = 0; k < n; k++) {
        const s = k / n;
        const px = x0 + dx * s, py = yy + dy * s;
        const tipT = Math.max(0, s - 0.5) / 0.5;
        for (const sgn of [-1, 1]) {
          const na = Math.atan2(dy, dx) + sgn * (0.55 + 0.5 * r());
          const nl = bw * (0.9 + 0.7 * r()) + 4;
          g.strokeStyle = col(0.6 + 0.55 * r() + layer * 0.15, tipT * 0.9 + 0.1 * r());
          g.lineWidth = 2.2 + r();
          g.beginPath(); g.moveTo(px, py); g.lineTo(px + Math.cos(na) * nl, py + Math.sin(na) * nl); g.stroke();
        }
      }
      // fresh tufts at the twig end
      for (let k = 0; k < 6; k++) {
        const na = Math.atan2(dy, dx) + (r() - 0.5) * 1.6, nl = 6 + r() * 9;
        g.strokeStyle = col(1.0 + 0.3 * r(), 0.85 + 0.15 * r());
        g.lineWidth = 2.4;
        g.beginPath(); g.moveTo(x1, y1); g.lineTo(x1 + Math.cos(na) * nl, y1 + Math.sin(na) * nl); g.stroke();
      }
    }
  }
  g.restore();
}

/** Broadleaf cluster: a twig from the left edge (at v = FOL_MID) branching to the right, covered in leaves. */
function drawLeaves(g: CanvasRenderingContext2D, leaf: Color, alt: Color, small: boolean, r: () => number): void {
  const W = TEX_W, y0 = BARK_PX, H = TEX_H - BARK_PX;
  const cy = TEX_H - FOL_MID * TEX_H;
  g.save();
  g.beginPath(); g.rect(0, y0, W, H); g.clip();
  g.lineCap = 'round';
  type Seg = [number, number, number, number, number];
  const segs: Seg[] = [];
  const branch = (x: number, y: number, a: number, len: number, w: number, depth: number) => {
    const x1 = x + Math.cos(a) * len, y1 = y + Math.sin(a) * len;
    g.strokeStyle = '#4a3a2a'; g.lineWidth = w;
    g.beginPath(); g.moveTo(x, y); g.quadraticCurveTo((x + x1) / 2 + (r() - 0.5) * 20, (y + y1) / 2 + (r() - 0.5) * 20, x1, y1); g.stroke();
    segs.push([x, y, x1, y1, depth]);
    if (depth < 3) {
      const kids = depth === 0 ? 4 : 2;
      for (let k = 0; k < kids; k++) {
        const t = 0.35 + 0.6 * (k + r() * 0.5) / kids;
        const side = k % 2 ? 1 : -1;
        branch(x + (x1 - x) * t, y + (y1 - y) * t, a + side * (0.45 + 0.35 * r()), len * (0.5 + 0.15 * r()), Math.max(1.2, w * 0.6), depth + 1);
      }
    }
  };
  branch(0, cy, (r() - 0.5) * 0.2, W * 0.78, 5, 0);
  const leafCount = small ? 300 : 210;
  const Ls = small ? 26 : 40;
  for (let i = 0; i < leafCount; i++) {
    const s = segs[Math.floor(r() * segs.length)];
    const t = 0.2 + 0.8 * r();
    const px = s[0] + (s[2] - s[0]) * t, py = s[1] + (s[3] - s[1]) * t;
    const a0 = Math.atan2(s[3] - s[1], s[2] - s[0]);
    const a = a0 + (r() < 0.5 ? -1 : 1) * (0.5 + 0.9 * r());
    const L = Ls * (0.7 + 0.6 * r()), Wd = L * (small ? 0.62 : 0.5);
    const stem = L * 0.25;
    const bx = px + Math.cos(a) * stem, by = py + Math.sin(a) * stem;
    const m = L * 1.05;
    if (by - m < y0 + 2 || by + m > TEX_H - 2 || bx + m > W - 2) continue;
    const c = leaf.clone().lerp(alt, r() * r());
    const k = 0.7 + 0.6 * r();
    g.save();
    g.translate(bx, by); g.rotate(a);
    // leaf blade: ovate with a pointed tip, darker half on one side of the midrib
    g.fillStyle = css(c, k);
    g.beginPath();
    g.moveTo(0, 0);
    g.bezierCurveTo(L * 0.25, -Wd * 0.75, L * 0.75, -Wd * 0.6, L, 0);
    g.bezierCurveTo(L * 0.75, Wd * 0.6, L * 0.25, Wd * 0.75, 0, 0);
    g.fill();
    g.fillStyle = css(c, k * 0.78);
    g.beginPath();
    g.moveTo(0, 0);
    g.bezierCurveTo(L * 0.25, Wd * 0.75, L * 0.75, Wd * 0.6, L, 0);
    g.closePath(); g.fill();
    g.strokeStyle = css(c, k * 1.25, 0.7); g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, 0); g.lineTo(L * 0.92, 0); g.stroke();
    g.restore();
    g.strokeStyle = '#3e4a22'; g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(px, py); g.lineTo(bx, by); g.stroke();
  }
  g.restore();
}

function canvasTexture(draw: (g: CanvasRenderingContext2D) => void): CanvasTexture {
  const c = document.createElement('canvas');
  c.width = TEX_W; c.height = TEX_H;
  const g = c.getContext('2d')!;
  g.clearRect(0, 0, TEX_W, TEX_H);
  draw(g);
  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.wrapS = RepeatWrapping;
  tex.anisotropy = 8;
  tex.generateMipmaps = true;
  return tex;
}

export function coniferTexture(sh: ConiferShape): CanvasTexture {
  const r = rng(sh.seed * 7 + 1);
  return canvasTexture((g) => { drawBark(g, sh.bark, sh.trunk, r); drawSpray(g, sh.needles, sh.tips, sh.fullness, r); });
}

export function broadleafTexture(sh: BroadleafShape): CanvasTexture {
  const r = rng(sh.seed * 7 + 2);
  return canvasTexture((g) => { drawBark(g, sh.bark, sh.trunk, r); drawLeaves(g, sh.leaves, sh.leavesAlt, sh.bark === 'birch', r); });
}

// ---------------------------------------------------------------------------------------------
// geometry
// ---------------------------------------------------------------------------------------------

class Builder {
  pos: number[] = []; nrm: number[] = []; uv: number[] = []; col: number[] = []; idx: number[] = [];
  v(p: Vector3, n: Vector3, u: number, v: number, k = 1): number {
    this.pos.push(p.x, p.y, p.z); this.nrm.push(n.x, n.y, n.z); this.uv.push(u, v); this.col.push(k, k, k);
    return this.pos.length / 3 - 1;
  }
  quad(a: number, b: number, c: number, d: number) { this.idx.push(a, b, c, a, c, d); }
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

const _a = new Vector3(), _b = new Vector3(), _c = new Vector3(), _n = new Vector3(), _p = new Vector3();

/**
 * Tapered tube along a polyline (bark uv: u around × repeats, v = 1 + length / BARK_TILE).
 * `radius(t)` gives the radius at fraction t of the length.
 */
function tube(b: Builder, pts: Vector3[], radius: (t: number) => number, sides: number, ao: (t: number) => number, v0 = 0): number {
  const base = b.pos.length / 3;
  let acc = v0;
  const ref = new Vector3(1, 0, 0);
  for (let i = 0; i < pts.length; i++) {
    const t = i / (pts.length - 1);
    const dir = _a.subVectors(pts[Math.min(i + 1, pts.length - 1)], pts[Math.max(i - 1, 0)]).normalize();
    if (Math.abs(dir.dot(ref)) > 0.9) ref.set(0, 0, 1);
    const ex = _b.crossVectors(dir, ref).normalize();
    const ey = _c.crossVectors(ex, dir).normalize();
    if (i > 0) acc += pts[i].distanceTo(pts[i - 1]) / BARK_TILE;
    const rr = radius(t);
    const rep = Math.max(1, Math.round((2 * Math.PI * radius(0)) / BARK_TILE));
    for (let s = 0; s <= sides; s++) {
      const a = (s / sides) * Math.PI * 2;
      _n.copy(ex).multiplyScalar(Math.cos(a)).addScaledVector(ey, Math.sin(a));
      _p.copy(pts[i]).addScaledVector(_n, rr);
      b.v(_p, _n, (s / sides) * rep, 1 + acc, ao(t));
    }
  }
  for (let i = 0; i < pts.length - 1; i++) for (let s = 0; s < sides; s++) {
    const a = base + i * (sides + 1) + s, c = a + sides + 1;
    b.idx.push(a, c, a + 1, a + 1, c, c + 1);
  }
  return acc;
}

/** Conifer (spruce, fir, larch): whorls of drooping V-folded branch cards with hanging curtains. */
export function buildConifer(sh: ConiferShape, detail: 0 | 1): BufferGeometry {
  const b = new Builder();
  const rand = rng(sh.seed + detail * 31);
  const H = sh.height;
  const r0 = Math.max(0.12, H * 0.02);
  // trunk: slight lean and flare
  const lean = new Vector3((rand() - 0.5) * 0.015 * H, 0, (rand() - 0.5) * 0.015 * H);
  const rings = detail ? 4 : 10;
  const spine: Vector3[] = [];
  for (let i = 0; i <= rings; i++) { const t = i / rings; spine.push(new Vector3(lean.x * t * t, t * H * 0.985 - (i === 0 ? 0.3 : 0), lean.z * t * t)); }
  tube(b, spine, (t) => r0 * (1 - t * 0.93) * (1 + 0.45 * Math.exp(-t * 30)), detail ? 5 : 9, (t) => 0.55 + 0.4 * t);
  const yb = H * sh.crownBase;
  const Rmax = H * sh.crownRatio;
  const tier = sh.tier * (detail ? 1.8 : 1);
  const tiers = Math.max(3, Math.round((H - yb) / tier));
  const segs = detail ? 2 : 3;
  const yc = yb + (H - yb) * 0.33;
  const up = new Vector3(0, 1, 0);
  const P = new Vector3(), N = new Vector3(), out = new Vector3(), dir = new Vector3(), perp = new Vector3(), wv = new Vector3(), card = new Vector3(), fold = new Vector3();
  const crownN = (p: Vector3, o: Vector3) => {
    out.set(p.x, (p.y - yc) * 0.35, p.z);
    if (out.lengthSq() < 1e-6) out.set(0, 1, 0);
    out.normalize();
    return o.copy(out).multiplyScalar(0.8).addScaledVector(up, 0.42).normalize();
  };
  for (let t = 0; t < tiers; t++) {
    const f = (t + rand() * 0.4) / tiers;
    const y = yb + (H - yb) * f * 0.955;
    const R = Math.max(0.28, Rmax * Math.pow(1 - f, sh.profile) * (0.85 + rand() * 0.3));
    const whorl = Math.max(3, Math.round((sh.branches + (detail ? -1 : 0)) * (0.5 + 0.5 * (1 - f))));
    // internodal branches (smaller, between the whorls) break up the shelf look
    const inter = detail ? 0 : Math.round(whorl * 0.5);
    const nb = whorl + inter;
    const phase = rand() * Math.PI * 2;
    const aoH = 0.55 + 0.45 * Math.min(1, f * 1.25 + 0.15);
    for (let k = 0; k < nb; k++) {
      const isInter = k >= whorl;
      const a = phase + ((isInter ? k - whorl + 0.5 : k) / (isInter ? inter : whorl)) * Math.PI * 2 + (rand() - 0.5) * 0.6;
      dir.set(Math.cos(a), 0, Math.sin(a));
      perp.set(-dir.z, 0, dir.x);
      const L = R * (0.85 + rand() * 0.25) * (detail ? 1.12 : 1) * (isInter ? 0.6 : 1);
      const yk = y + (isInter ? tier * (0.35 + 0.3 * rand()) : (rand() - 0.5) * tier * 0.25);
      const Wd = Math.max(0.45, L * 0.78) * (detail ? 1.3 : 1);
      const droop = sh.droop * (0.7 + 0.6 * rand()) * (0.6 + 0.6 * (1 - f));
      const lift = sh.lift * (0.4 + 0.8 * f);
      const roll = (rand() - 0.5) * 2 * sh.roll;
      wv.copy(perp).multiplyScalar(Math.cos(roll)).addScaledVector(up, Math.sin(roll));
      fold.crossVectors(dir, wv).normalize();
      if (fold.y > 0) fold.negate();
      const foldK = 0.16 + 0.12 * rand();
      const rows: number[][] = [];
      const spineAt = (u: number, o: Vector3) => {
        o.copy(dir).multiplyScalar(L * u);
        o.y = yk + L * (lift * u - droop * 0.6 * u * u + 0.14 * u * u * u * u);
        return o;
      };
      for (let s = 0; s <= segs; s++) {
        const u = s / segs;
        spineAt(u, P);
        const w = Wd * (0.38 + 0.62 * Math.sin(Math.min(1, u * 1.1 + 0.1) * Math.PI * 0.6)) * 0.5;
        const row: number[] = [];
        for (const side of [-1, 0, 1]) {
          card.copy(P).addScaledVector(wv, side * w).addScaledVector(fold, Math.abs(side) * w * foldK * 2);
          crownN(card, N);
          const shade = aoH * (0.65 + 0.35 * u);
          row.push(b.v(card, N, 0.01 + u * 0.97, side < 0 ? FOL_BOT : side > 0 ? FOL_TOP : FOL_MID, shade));
        }
        rows.push(row);
      }
      for (let s = 0; s < segs; s++) {
        const r0_ = rows[s], r1 = rows[s + 1];
        for (let c = 0; c < 2; c++) b.idx.push(r0_[c], r1[c], r0_[c + 1], r0_[c + 1], r1[c], r1[c + 1]);
      }
      // hanging branchlets: a vertical card under the outer part of the branch (half the spray)
      if (!detail && sh.hang > 0 && L > 0.7 && rand() < sh.hang) {
        const hs = 3;
        const top: number[] = [], bot: number[] = [];
        const hk = 0.7 + 0.5 * rand();
        for (let s = 0; s <= hs; s++) {
          const u = 0.22 + 0.76 * (s / hs);
          spineAt(u, P);
          const hl = Math.min(tier * 1.6, L * 0.42) * sh.hang * (0.45 + 0.55 * u) * hk;
          card.copy(P).addScaledVector(perp, (rand() - 0.5) * 0.15);
          card.y -= 0.04;
          crownN(card, N);
          top.push(b.v(card, N, 0.2 + 0.77 * (s / hs), FOL_MID, aoH * 0.85));
          card.addScaledVector(dir, hl * 0.18);
          card.y -= hl;
          crownN(card, N);
          bot.push(b.v(card, N, 0.2 + 0.77 * (s / hs), FOL_BOT + 0.02, aoH * 0.7));
        }
        for (let s = 0; s < hs; s++) b.quad(top[s], bot[s], bot[s + 1], top[s + 1]);
      }
    }
  }
  // leader: two crossed vertical cards at the apex
  const lh = Math.max(0.6, tier * 1.6);
  for (let k = 0; k < 2; k++) {
    const a = k * Math.PI * 0.5;
    perp.set(Math.cos(a), 0, Math.sin(a));
    const w = lh * 0.13;
    const ids: number[] = [];
    for (const [s, side] of [[0, -1], [0, 1], [1, 1], [1, -1]] as const) {
      card.set(lean.x, H * 0.985 - lh * 0.6 + s * lh, lean.z).addScaledVector(perp, side * w * (1 - s * 0.7));
      N.set(perp.z * side, 0.6, -perp.x * side).normalize();
      ids.push(b.v(card, N, 0.02 + s * 0.95, side < 0 ? FOL_BOT : FOL_TOP, 1));
    }
    b.quad(ids[0], ids[1], ids[2], ids[3]);
  }
  return b.build();
}

/** Broadleaf tree (birch, maple, beech-like): bole, limbs, twigs, leaf-cluster cards. */
export function buildBroadleaf(sh: BroadleafShape, detail: 0 | 1): BufferGeometry {
  const b = new Builder();
  const rand = rng(sh.seed + detail * 41);
  const H = sh.height;
  const r0 = Math.max(0.1, H * 0.022);
  const CR = H * sh.crownRatio;
  const cy = H * (sh.bole + (1 - sh.bole) * 0.5);
  const cH = H * (1 - sh.bole) * 0.55;
  const center = new Vector3(0, cy, 0);
  const up = new Vector3(0, 1, 0);
  // crown-envelope normal and depth AO
  const N = new Vector3(), Q = new Vector3();
  const crown = (p: Vector3) => {
    Q.set(p.x / CR, (p.y - cy) / cH, p.z / CR);
    const d = Math.min(1, Q.length());
    N.set(p.x / CR, (p.y - cy) / cH * 0.6 + 0.35, p.z / CR);
    if (N.lengthSq() < 1e-6) N.set(0, 1, 0);
    N.normalize();
    return 0.4 + 0.6 * Math.pow(d, 1.5) * (0.75 + 0.25 * Math.min(1, Math.max(0, (p.y - cy) / cH + 0.6)));
  };
  // bole + leader
  const lean = new Vector3((rand() - 0.5) * 0.03 * H, 0, (rand() - 0.5) * 0.03 * H);
  const spine: Vector3[] = [];
  const top = 0.82;
  const n = detail ? 3 : 7;
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    spine.push(new Vector3(lean.x * t + Math.sin(t * 5 + sh.seed) * 0.08 * H * 0.1, t * H * top - (i === 0 ? 0.3 : 0), lean.z * t));
  }
  const trunkR = (t: number) => r0 * (1 - t * 0.8) * (1 + 0.5 * Math.exp(-t * 25));
  tube(b, spine, trunkR, detail ? 5 : 8, (t) => 0.6 + 0.35 * t);
  const along = (pts: Vector3[], t: number, o: Vector3) => {
    const f = t * (pts.length - 1), i = Math.min(pts.length - 2, Math.floor(f));
    return o.copy(pts[i]).lerp(pts[i + 1], f - i);
  };
  const leafCard = (at: Vector3, dirHint: Vector3, size: number) => {
    // card attached at its left edge, facing roughly outwards, random roll
    const ao = crown(at);
    const cn = new Vector3().copy(N).multiplyScalar(0.8).add(new Vector3(rand() - 0.5, rand() - 0.5, rand() - 0.5).multiplyScalar(1.1)).normalize();
    const ua = new Vector3().copy(dirHint).addScaledVector(cn, -dirHint.dot(cn));
    if (ua.lengthSq() < 1e-4) ua.set(1, 0, 0);
    ua.normalize();
    ua.y -= sh.weep * 0.6; ua.normalize();
    const va = new Vector3().crossVectors(cn, ua).normalize();
    const w = size, h = size * 0.74;
    const corners: Array<[number, number, number, number]> = [[0, -1, 0, FOL_BOT], [1, -1, 1, FOL_BOT], [1, 1, 1, FOL_TOP], [0, 1, 0, FOL_TOP]];
    const ids = corners.map(([su, sv, u, v]) => {
      const p = new Vector3().copy(at).addScaledVector(ua, su * w).addScaledVector(va, sv * h * 0.5);
      p.y -= su * su * sh.weep * w * 0.35;
      const k = crown(p) * (su ? 1 : 0.85);
      return b.v(p, N, 0.005 + u * 0.99, v, (ao + k) * 0.5);
    });
    b.quad(ids[0], ids[1], ids[2], ids[3]);
  };
  const limbs = sh.limbs + (detail ? -1 : 0);
  const golden = 2.39996;
  const ph = rand() * 6.28;
  const P0 = new Vector3(), D = new Vector3(), T = new Vector3();
  for (let k = 0; k < limbs; k++) {
    const hf = sh.bole + (top - sh.bole) * (0.05 + 0.85 * (k + rand() * 0.6) / limbs);
    along(spine, hf / top, P0);
    const az = ph + k * golden;
    const lowK = 1 - (hf - sh.bole) / (top - sh.bole);
    const ang = sh.spread * (0.75 + 0.5 * lowK) * (0.85 + 0.3 * rand());
    D.set(Math.cos(az) * Math.sin(ang), Math.cos(ang), Math.sin(az) * Math.sin(ang));
    const L1 = Math.max(CR * 0.5, (CR * (1.0 + 0.2 * rand()) * (0.6 + 0.6 * lowK)) / Math.max(0.35, Math.sin(ang)));
    const pts: Vector3[] = [];
    const ls = detail ? 2 : 4;
    for (let i = 0; i <= ls; i++) {
      const t = i / ls;
      const p = new Vector3().copy(P0).addScaledVector(D, L1 * t);
      p.y += -sh.weep * L1 * 0.25 * t * t + (1 - sh.weep) * L1 * 0.08 * t * (1 - t);
      pts.push(p);
    }
    const lr = trunkR(hf / top) * 0.42;
    tube(b, pts, (t) => lr * (1 - t * 0.85), detail ? 3 : 5, (t) => 0.5 + 0.3 * t);
    // twigs
    const tw = sh.twigs + (detail ? -1 : 0);
    for (let j = 0; j < tw; j++) {
      const t0 = 0.35 + 0.6 * (j + rand() * 0.6) / tw;
      along(pts, t0, T);
      const ta = az + (j % 2 ? 1 : -1) * (0.6 + 0.5 * rand());
      const td = new Vector3(Math.cos(ta) * 0.75, 0.35 + 0.4 * rand() - sh.weep * 0.7, Math.sin(ta) * 0.75).add(D).normalize();
      const L2 = L1 * (0.38 + 0.2 * rand());
      const end = new Vector3().copy(T).addScaledVector(td, L2);
      end.y -= sh.weep * L2 * 0.3;
      if (!detail) tube(b, [T.clone(), T.clone().lerp(end, 0.5).add(new Vector3(0, -sh.weep * L2 * 0.08, 0)), end], (t) => lr * 0.35 * (1 - t * 0.8), 3, () => 0.6);
      const cards = detail ? 3 : 6;
      for (let c = 0; c < cards; c++) {
        const tt = 0.3 + 0.7 * (c + rand()) / cards;
        const at = new Vector3().copy(T).lerp(end, tt);
        leafCard(at, td, sh.leafSize * (0.85 + 0.35 * rand()) * (detail ? 1.5 : 1));
      }
    }
    // limb tip cluster
    leafCard(pts[pts.length - 1], D, sh.leafSize * (detail ? 1.6 : 1.1));
  }
  // crown shell: fill the envelope so the silhouette reads full
  const shell = Math.round(sh.shell * (detail ? 0.4 : 1));
  for (let i = 0; i < shell; i++) {
    const u = rand() * 2 - 1, a = rand() * Math.PI * 2, s = Math.sqrt(1 - u * u);
    const rr = 0.6 + 0.38 * Math.sqrt(rand());
    const p = new Vector3(Math.cos(a) * s * CR * rr, cy + u * cH * rr, Math.sin(a) * s * CR * rr);
    if (p.y < H * sh.bole + 0.5) continue;
    D.set(p.x, (p.y - cy) * 0.5, p.z).normalize();
    T.copy(p).addScaledVector(D, -sh.leafSize * 0.4);
    leafCard(T, D.add(up.clone().multiplyScalar(0.2)).normalize(), sh.leafSize * (0.8 + 0.4 * rand()) * (detail ? 1.5 : 1));
  }
  void center;
  return b.build();
}

/** Low shrub (juniper / dwarf pine): branch cards radiating from a short base. */
export function buildShrub(seed: number, detail: 0 | 1): BufferGeometry {
  const b = new Builder();
  const rand = rng(seed + detail * 17);
  const n = detail ? 10 : 26;
  const segs = detail ? 1 : 2;
  const dir = new Vector3(), perp = new Vector3(), P = new Vector3(), N = new Vector3(), up = new Vector3(0, 1, 0), wv = new Vector3();
  for (let k = 0; k < n; k++) {
    const a = rand() * Math.PI * 2;
    const elev = 0.1 + rand() * 0.85;
    dir.set(Math.cos(a) * Math.cos(elev), Math.sin(elev), Math.sin(a) * Math.cos(elev));
    perp.set(-Math.sin(a), 0, Math.cos(a));
    const roll = (rand() - 0.5) * 1.2;
    wv.copy(perp).multiplyScalar(Math.cos(roll)).addScaledVector(up, Math.sin(roll) * 0.6).normalize();
    const L = (0.7 + rand() * 0.6) * (detail ? 1.15 : 1);
    const W = L * 0.6 * (detail ? 1.3 : 1);
    const rows: number[][] = [];
    for (let s = 0; s <= segs; s++) {
      const u = s / segs;
      const row: number[] = [];
      for (const side of [-1, 0, 1]) {
        P.copy(dir).multiplyScalar(L * u).addScaledVector(wv, side * W * 0.5 * (0.4 + 0.6 * Math.sin(Math.min(1, u + 0.1) * 2.2)));
        P.y = P.y * 0.8 - u * u * 0.15 - Math.abs(side) * 0.08 + 0.05;
        N.set(P.x, P.y + 0.6, P.z).normalize();
        row.push(b.v(P, N, 0.01 + u * 0.97, side < 0 ? FOL_BOT : side > 0 ? FOL_TOP : FOL_MID, 0.5 + 0.5 * u));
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
    v.multiplyScalar(1 + d);
    v.set(v.x * sx, v.y * sy, v.z * sz);
    if (v.y < -0.1) v.y = -0.1 + (v.y + 0.1) * 0.25;
    p.setXYZ(i, v.x, v.y + 0.12, v.z);
  }
  g.computeVertexNormals();
  const out = new BufferGeometry();
  out.setAttribute('position', p);
  out.setAttribute('normal', g.attributes.normal);
  const cols = new Float32Array(p.count * 3).fill(1);
  out.setAttribute('color', new Float32BufferAttribute(cols, 3));
  const uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) { uv[i * 2] = 0.5; uv[i * 2 + 1] = 0.5; }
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
  const p = lod0.attributes.position.array as Float32Array;
  let rxz = 0;
  for (let i = 0; i < p.length; i += 3) rxz = Math.max(rxz, Math.hypot(p[i], p[i + 2]));
  return { kind, lod0, lod1, texture, centerY, radius, radiusXZ: Math.min(radius, rxz * 1.03), height: bb.max.y };
}
