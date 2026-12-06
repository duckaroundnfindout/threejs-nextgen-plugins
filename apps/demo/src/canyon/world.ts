/**
 * Everything in the canyon that is not virtualized rock: terrain, road, river and bridge, road
 * furniture (rails, delineators, signs, power line, start gate), vegetation, and the material
 * list Patina upgrades. Also the static collision set the car drives against.
 */
import {
  BufferGeometry, CanvasTexture, Color, CylinderGeometry, DoubleSide, Float32BufferAttribute, Group, IcosahedronGeometry,
  InstancedMesh, Matrix4, Mesh, MeshStandardMaterial, Quaternion, RepeatWrapping, SRGBColorSpace,
  BoxGeometry, Vector3, PlaneGeometry, type Material,
} from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { Track, ROAD_HALF, SHOULDER } from './track';
import { Noise, rng, smoothstep, mix } from './noise';
import { buildFlora } from './flora';

export interface Segment { ax: number; az: number; bx: number; bz: number }
export interface DecalSpec { type: string; position: [number, number, number]; size: number | [number, number]; rotation?: number; color?: string; opacity?: number }

export interface World {
  group: Group;
  ground: Mesh;
  road: Mesh;
  shoulder: Mesh;
  water: Mesh;
  /** Meshes whose material Patina replaces: [mesh, kind, options]. */
  patinaTargets: Array<[Mesh, string, Record<string, unknown>]>;
  decals: DecalSpec[];
  rails: Segment[];
  pulloff: { s: number; side: number };
  update(t: number): void;
}

const tmpM = new Matrix4(), tmpQ = new Quaternion(), tmpS = new Vector3(), tmpP = new Vector3(), UP = new Vector3(0, 1, 0);

function axis(inner: number, step: number, far: number): number[] {
  const a: number[] = [];
  for (let x = 0; x <= inner; x += step) a.push(x);
  let s = step, x = a[a.length - 1];
  while (x < far) { s *= 1.075; x += s; a.push(x); }
  return [...a.slice(1).reverse().map((v) => -v), ...a];
}

function canvasTex(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void): CanvasTexture {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  draw(c.getContext('2d')!);
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.anisotropy = 8;
  return t;
}

export function buildWorld(track: Track, opts: { detail: number }): World {
  const group = new Group(); group.name = 'canyon-world';
  const noise = new Noise(31);
  const rand = rng(5);
  const patinaTargets: World['patinaTargets'] = [];
  const decals: DecalSpec[] = [];
  const rails: Segment[] = [];
  const L = track.length;

  // ---------------------------------------------------------------- terrain colour
  // sand -> red slickrock on plateaus and steep ground, pale wind-blown flats, dark desert-varnish
  // gravel pavement, light dry washes, a compacted dusty verge with tyre spray along the road,
  // wet dark sand + green along the river
  const cc: [number, number, number] = [0, 0, 0];
  const groundColor = (x: number, z: number, h: number, slope: number, out: [number, number, number]) => {
    const d = Math.abs(track.dist(x, z)), rd = track.riverDist(x, z);
    const v = 0.86 + 0.26 * noise.fbm2(x / 3, z / 3, 3);
    const red = Math.max(smoothstep(12, 40, h), smoothstep(0.5, 1.2, slope));
    let r = mix(0.56, 0.47, red), g = mix(0.38, 0.2, red), b = mix(0.22, 0.11, red);
    // ochre / rose hue drift over hundreds of metres
    const hue = noise.fbm2(x / 160 + 7, z / 160, 2);
    r += 0.05 * hue; b -= 0.025 * hue;
    const pale = smoothstep(0.2, 0.7, noise.fbm2(x / 60, z / 60, 3)) * (1 - red);
    r = mix(r, 0.66, pale * 0.5); g = mix(g, 0.5, pale * 0.5); b = mix(b, 0.34, pale * 0.5);
    // desert pavement: patches of dark varnished gravel
    const varnish = smoothstep(0.1, 0.5, noise.fbm2(x / 24 + 3, z / 24 - 5, 3)) * (1 - red * 0.7) * smoothstep(SHOULDER + 2, SHOULDER + 10, d);
    r = mix(r, 0.34, varnish * 0.55); g = mix(g, 0.25, varnish * 0.55); b = mix(b, 0.17, varnish * 0.55);
    // dry washes: thin meandering bands of fine pale sand
    const wash = 1 - smoothstep(0.0, 0.07, Math.abs(noise.fbm2(x / 90 - 11, z / 90 + 4, 3)));
    r = mix(r, 0.7, wash * 0.45 * (1 - red)); g = mix(g, 0.56, wash * 0.45 * (1 - red)); b = mix(b, 0.4, wash * 0.45 * (1 - red));
    // the verge: compacted pale dust, mottled with dark gravel spray thrown off the tyres
    const verge = 1 - smoothstep(SHOULDER - 0.5, SHOULDER + 6 + 3 * noise.n2(x / 13, z / 13), d);
    const spray = smoothstep(0.0, 0.5, noise.fbm2(x / 2.2, z / 2.2, 2)) * (1 - smoothstep(SHOULDER, SHOULDER + 3.5, d));
    r = mix(r, 0.64, verge * 0.55); g = mix(g, 0.52, verge * 0.55); b = mix(b, 0.38, verge * 0.55);
    r = mix(r, 0.38, spray * 0.4); g = mix(g, 0.31, spray * 0.4); b = mix(b, 0.24, spray * 0.4);
    const wet = 1 - smoothstep(6, 13, rd), green = smoothstep(9, 13, rd) * (1 - smoothstep(13, 22, rd)) * smoothstep(-0.2, 0.4, noise.n2(x / 4, z / 4));
    r = mix(r, 0.2, wet * 0.7); g = mix(g, 0.15, wet * 0.7); b = mix(b, 0.1, wet * 0.7);
    r = mix(r, 0.17, green * 0.6); g = mix(g, 0.21, green * 0.6); b = mix(b, 0.08, green * 0.6);
    out[0] = r * v; out[1] = g * v; out[2] = b * v;
  };

  // ---------------------------------------------------------------- terrain
  const ax = axis(430, 3.2 / Math.sqrt(opts.detail), 3200), az = axis(780, 3.2 / Math.sqrt(opts.detail), 3200);
  const nx = ax.length, nz = az.length;
  const pos = new Float32Array(nx * nz * 3), col = new Float32Array(nx * nz * 3);
  const H = new Float32Array(nx * nz);
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) H[j * nx + i] = track.height(ax[i], az[j]);
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
    const k = j * nx + i, x = ax[i], z = az[j], h = H[k];
    pos[k * 3] = x; pos[k * 3 + 1] = h; pos[k * 3 + 2] = z;
    const hx = H[j * nx + Math.min(nx - 1, i + 1)] - H[j * nx + Math.max(0, i - 1)], hz = H[Math.min(nz - 1, j + 1) * nx + i] - H[Math.max(0, j - 1) * nx + i];
    const dx = ax[Math.min(nx - 1, i + 1)] - ax[Math.max(0, i - 1)], dz = az[Math.min(nz - 1, j + 1)] - az[Math.max(0, j - 1)];
    const slope = Math.hypot(hx / dx, hz / dz);
    groundColor(x, z, h, slope, cc);
    col[k * 3] = cc[0]; col[k * 3 + 1] = cc[1]; col[k * 3 + 2] = cc[2];
  }
  const gridIndex = (nx: number, nz: number, keep?: (a: number, b: number, c: number) => boolean) => {
    const idx: number[] = [];
    for (let j = 0; j < nz - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
      if (!keep || keep(a, b, c)) idx.push(a, c, b, b, c, d);
    }
    return idx;
  };
  const groundGeo = new BufferGeometry();
  groundGeo.setAttribute('position', new Float32BufferAttribute(pos, 3));
  groundGeo.setAttribute('color', new Float32BufferAttribute(col, 3));
  groundGeo.setIndex(gridIndex(nx, nz));
  groundGeo.computeVertexNormals();
  const groundMat = new MeshStandardMaterial({ vertexColors: true, roughness: 0.95, name: 'ground' });
  const ground = new Mesh(groundGeo, groundMat);
  ground.name = 'ground'; ground.receiveShadow = true; ground.castShadow = true;
  // Lumina voxelises a quarter-resolution copy
  {
    // half resolution, sunk 0.7 m: a coarse proxy must never rise above the real ground, or the
    // shaded pixels sit inside the voxel solid and pick up black/orange GI blotches
    const ST = 2, sx = Math.ceil(nx / ST), sz = Math.ceil(nz / ST), p = new Float32Array(sx * sz * 3);
    for (let j = 0; j < sz; j++) for (let i = 0; i < sx; i++) {
      const si = Math.min(nx - 1, i * ST), sj = Math.min(nz - 1, j * ST), k = (j * sx + i) * 3, s = (sj * nx + si) * 3;
      let lo = pos[s + 1];
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const ii = Math.min(nx - 1, Math.max(0, si + di)), jj = Math.min(nz - 1, Math.max(0, sj + dj));
        lo = Math.min(lo, pos[(jj * nx + ii) * 3 + 1]);
      }
      p[k] = pos[s]; p[k + 1] = lo - 0.7; p[k + 2] = pos[s + 2];
    }
    // steep cells are left out: the cliff panels' own proxies stand for them, and a coarse ramp
    // poking out in front of a shaded cliff face would bounce sunlight onto it
    const steep = (a: number, b: number, c: number) => Math.max(p[a * 3 + 1], p[b * 3 + 1], p[c * 3 + 1], p[(c + 1) * 3 + 1]) - Math.min(p[a * 3 + 1], p[b * 3 + 1], p[c * 3 + 1], p[(c + 1) * 3 + 1]) < 5;
    const pg = new BufferGeometry(); pg.setAttribute('position', new Float32BufferAttribute(p, 3)); pg.setIndex(gridIndex(sx, sz, steep));
    ground.userData.luminaProxyGeometry = pg;
    ground.userData.luminaAlbedo = new Color(0.5, 0.3, 0.18);
  }
  group.add(ground);
  patinaTargets.push([ground, 'concrete', { projection: 'triplanar', color: '#ffffff', scale: 2.5, wear: 0.2, roughness: 1.3 }]);

  // ---------------------------------------------------------------- road ribbons
  const N = track.samples.length;
  const pullS = track.length * 0.62, pullSide = 1; // pull-off on the outside
  const pullW = (s: number) => {
    let ds = Math.abs(s - pullS); ds = Math.min(ds, L - ds);
    return 7.5 * (1 - smoothstep(22, 40, ds));
  };
  const ribbon = (inner: (s: number) => number, outer: (s: number) => number, y: number, vScale: number) => {
    const P: number[] = [], U: number[] = [], I: number[] = [];
    for (let i = 0; i <= N; i++) {
      const sm = track.samples[i % N], s = i * track.step;
      const rx = -sm.tz * track.outSign, rz = sm.tx * track.outSign; // outward
      const a = inner(s), b = outer(s);
      P.push(sm.x + rx * a, y, sm.z + rz * a, sm.x + rx * b, y, sm.z + rz * b);
      U.push(s / vScale, 0, s / vScale, 1);
      if (i < N) { const k = i * 2; I.push(k, k + 2, k + 1, k + 1, k + 2, k + 3); }
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(P, 3));
    g.setAttribute('uv', new Float32BufferAttribute(U, 2));
    g.setIndex(I); g.computeVertexNormals();
    // all ribbons face up regardless of loop orientation
    const nrm = g.getAttribute('normal');
    if (nrm.getY(0) < 0) { for (let k = 0; k < I.length; k += 3) [I[k + 1], I[k + 2]] = [I[k + 2], I[k + 1]]; g.setIndex(I); g.computeVertexNormals(); }
    return g;
  };
  const roadMat = new MeshStandardMaterial({ color: 0x3a3836, roughness: 0.85, name: 'asphalt' });
  const road = new Mesh(ribbon(() => -ROAD_HALF, () => ROAD_HALF, 0, 8), roadMat);
  road.name = 'road'; road.receiveShadow = true;
  group.add(road);
  patinaTargets.push([road, 'asphalt', { projection: 'top', wear: 0.75, scale: 1 }]);
  // gravel shoulders: several columns across, coloured so the asphalt edge is dark grit and the
  // outer edge melts into the dusty verge of the terrain (no hard seam)
  const shoulderRibbon = (side: number) => {
    const P: number[] = [], C: number[] = [], U: number[] = [], I: number[] = [];
    const cols = [0, 0.18, 0.45, 0.75, 1], nc = cols.length;
    for (let i = 0; i <= N; i++) {
      const sm = track.samples[i % N], s = i * track.step;
      const rx = -sm.tz * track.outSign, rz = sm.tx * track.outSign;
      const a = ROAD_HALF, b = SHOULDER + (side > 0 ? pullW(s) : 0);
      for (const u of cols) {
        const o = side * (a + (b - a) * u), x = sm.x + rx * o, z = sm.z + rz * o;
        P.push(x, -0.02, z); U.push(s / 8, u);
        groundColor(x, z, -0.05, 0, cc);
        const grit = 0.5 + 0.5 * noise.fbm2(x / 1.7, z / 1.7, 2), tyre = Math.exp(-(((u - 0.35) / 0.18) ** 2)) * smoothstep(0, 0.6, noise.n2(s / 23, side * 3));
        // gravel colour, darker with tyre-polished ruts where cars pull over
        let r = mix(0.4, 0.5, grit), g = mix(0.33, 0.4, grit), bb = mix(0.26, 0.3, grit);
        r *= 1 - 0.25 * tyre; g *= 1 - 0.25 * tyre; bb *= 1 - 0.22 * tyre;
        const t = smoothstep(0.35, 1, u);
        C.push(mix(r, cc[0], t), mix(g, cc[1], t), mix(bb, cc[2], t));
      }
      if (i < N) for (let c = 0; c < nc - 1; c++) { const k = i * nc + c; I.push(k, k + nc, k + 1, k + 1, k + nc, k + nc + 1); }
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(P, 3)); g.setAttribute('color', new Float32BufferAttribute(C, 3)); g.setAttribute('uv', new Float32BufferAttribute(U, 2));
    g.setIndex(I); g.computeVertexNormals();
    if (g.getAttribute('normal').getY(0) < 0) { for (let k = 0; k < I.length; k += 3) [I[k + 1], I[k + 2]] = [I[k + 2], I[k + 1]]; g.setIndex(I); g.computeVertexNormals(); }
    return g;
  };
  const shoulderMat = new MeshStandardMaterial({ vertexColors: true, roughness: 0.95, name: 'shoulder' });
  const shoulder = new Mesh(mergeGeometries([shoulderRibbon(1), shoulderRibbon(-1)]), shoulderMat);
  shoulder.name = 'shoulder'; shoulder.receiveShadow = true;
  group.add(shoulder);
  // (not 'gravel': its colorA is black, so any `color` tint divides by ~0 and blows out)
  patinaTargets.push([shoulder, 'concrete', { projection: 'top', color: '#ffffff', scale: 0.6, wear: 0.7, roughness: 1.25 }]);
  // ribbons are thin: Lumina sees the ground under them
  road.userData.luminaIgnore = true; shoulder.userData.luminaIgnore = true;

  // ---------------------------------------------------------------- lane markings and road wear (Patina decals)
  const F = (s: number) => track.frame(s);
  const markLine = (offset: number, color: string, dash: number, gap: number, w: number, from = 0, to = L, double = 0) => {
    const seg = dash || 7;
    for (let s = from; s < to; s += dash ? dash + gap : seg) {
      const { p, t, out } = F(s + seg / 2);
      const rot = Math.atan2(-t.z, t.x);
      for (const o of double ? [offset - double, offset + double] : [offset]) {
        decals.push({ type: 'line', position: [p.x + out.x * o, 0, p.z + out.z * o], size: [seg + (dash ? 0 : 0.25), w], rotation: rot, color });
      }
    }
  };
  markLine(ROAD_HALF - 0.32, '#dedad0', 0, 0, 0.15);
  markLine(-(ROAD_HALF - 0.32), '#dedad0', 0, 0, 0.15);
  // centre: double solid yellow through the curves, a dashed passing line on the straights
  for (let s = 0; s < L; s += 7) {
    const k = Math.abs(track.curvature(s + 3.5));
    if (k > 1 / 260) markLine(0, '#d9a522', 0, 0, 0.11, s, s + 7, 0.13);
    else if (Math.floor(s / 7) % 2 === 0) markLine(0, '#d9a522', 3, 4, 0.12, s, s + 7);
  }
  // cracks, patches, tyre marks and oil
  for (let i = 0; i < 520; i++) {
    const s = rand() * L, { p, t, out } = F(s), rot = Math.atan2(-t.z, t.x);
    const o = (rand() - 0.5) * 2 * (ROAD_HALF - 0.6);
    const r = rand();
    const position: [number, number, number] = [p.x + out.x * o, 0, p.z + out.z * o];
    const wheel = (rand() < 0.5 ? 1 : -1) * (rand() < 0.5 ? 1.0 : 2.7);
    if (r < 0.4) decals.push({ type: rand() < 0.5 ? 'crackLong' : 'crack', position, size: [2 + rand() * 4, 0.6 + rand() * 0.6], rotation: rot + (rand() - 0.5) * 0.6, opacity: 0.35 + rand() * 0.3 });
    else if (r < 0.52) {
      // patched asphalt: darker fresh rectangles over old repairs, a lane wide at most
      const lane = (rand() < 0.5 ? 1 : -1) * 1.85;
      decals.push({ type: 'patch', position: [p.x + out.x * lane, 0, p.z + out.z * lane], size: [1.5 + rand() * 5, 1.2 + rand() * 2], rotation: rot + (rand() - 0.5) * 0.06, opacity: 0.75 + rand() * 0.25 });
    } else if (r < 0.6) decals.push({ type: 'stain', position, size: 1 + rand() * 2, rotation: rand() * 6 });
    else if (r < 0.88) decals.push({ type: 'tyre', position: [p.x + out.x * wheel, 0, p.z + out.z * wheel], size: [6 + rand() * 14, 0.45], rotation: rot + (rand() - 0.5) * 0.08, opacity: 0.5 + rand() * 0.4 });
    else decals.push({ type: 'oil', position: [p.x + out.x * wheel * 0.3, 0, p.z + out.z * wheel * 0.3], size: 0.8 + rand() * 1.2, rotation: rand() * 6 });
  }
  // tar-sealed longitudinal joints and edge cracks
  for (let s = 0; s < L; s += 9 + rand() * 30) {
    const { p, t, out } = F(s), rot = Math.atan2(-t.z, t.x);
    const o = rand() < 0.5 ? (rand() - 0.5) * 0.4 : (rand() < 0.5 ? 1 : -1) * (ROAD_HALF - 0.5 - rand() * 0.3);
    decals.push({ type: 'crackLong', position: [p.x + out.x * o, 0, p.z + out.z * o], size: [6 + rand() * 8, 0.6], rotation: rot + (rand() - 0.5) * 0.05, opacity: 0.55 });
  }
  // sand blown onto the asphalt edge, and tyre tracks where cars pulled onto the shoulder
  for (let s = 0; s < L; s += 6 + rand() * 18) {
    const { p, t, out } = F(s), rot = Math.atan2(-t.z, t.x), side = rand() < 0.5 ? 1 : -1;
    const o = side * (ROAD_HALF - 0.15 + rand() * 0.3);
    decals.push({ type: 'stain', position: [p.x + out.x * o, 0, p.z + out.z * o], size: [4 + rand() * 7, 0.9 + rand() * 1.4], rotation: rot + (rand() - 0.5) * 0.1, color: '#b89270', opacity: 0.55 + rand() * 0.35 });
    if (rand() < 0.3) {
      const o2 = side * (ROAD_HALF + 1 + rand() * 1.2);
      decals.push({ type: 'tyre', position: [p.x + out.x * o2, 0, p.z + out.z * o2], size: [8 + rand() * 10, 0.5], rotation: rot + side * (rand() - 0.3) * 0.15, color: '#5a4636', opacity: 0.5 });
    }
  }

  // ---------------------------------------------------------------- guard rails (outside of tight curves, both sides of the bridge)
  const railGeos: BufferGeometry[] = [];
  const postM: Matrix4[] = [];
  const railMat = new MeshStandardMaterial({ color: 0xaeb2b4, metalness: 0.75, roughness: 0.38, name: 'rail' });
  const profile = [[0, 0.52], [0.05, 0.56], [0.03, 0.62], [0.05, 0.68], [0.03, 0.74], [0.05, 0.8], [0, 0.84]];
  const addRail = (s0: number, s1: number, off: number) => {
    const P: number[] = [], I: number[] = [];
    const cols = profile.length;
    let rows = 0;
    for (let s = s0; s <= s1 + 0.01; s += 2, rows++) {
      const { p, out } = F(s);
      const side = Math.sign(off);
      for (const [dz, y] of profile) P.push(p.x + out.x * (off - side * dz), y, p.z + out.z * (off - side * dz));
      if (Math.round((s - s0) / 2) % 2 === 0) {
        tmpP.set(p.x + out.x * (off + side * 0.12), 0.4, p.z + out.z * (off + side * 0.12));
        tmpQ.setFromAxisAngle(UP, Math.atan2(-out.z, out.x));
        postM.push(new Matrix4().compose(tmpP, tmpQ, tmpS.set(1, 1, 1)));
      }
    }
    for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c, b = a + 1, d = a + cols, e = d + 1;
      I.push(a, d, b, b, d, e);
    }
    const g = new BufferGeometry(); g.setAttribute('position', new Float32BufferAttribute(P, 3)); g.setIndex(I); g.computeVertexNormals();
    railGeos.push(g);
    for (let s = s0; s < s1; s += 4) {
      const a = F(s).p.clone().addScaledVector(F(s).out, off), b = F(Math.min(s1, s + 4)).p.clone().addScaledVector(F(Math.min(s1, s + 4)).out, off);
      rails.push({ ax: a.x, az: a.z, bx: b.x, bz: b.z });
    }
  };
  for (const side of [-1, 1]) {
    // on the outside of tight bends: a bend towards `out` (k > 0) has its outside on the inner side
    let start = -1;
    for (let s = 0; s < L; s += 4) {
      const k = track.curvature(s);
      const nearPull = Math.min(Math.abs(s - pullS), L - Math.abs(s - pullS)) < 60;
      const want = -side * k > 1 / 170 && !nearPull && !track.onBridge(s) && !track.onBridge(s + 16) && !track.onBridge(s - 16);
      if (want && start < 0) start = s;
      if ((!want || s + 4 >= L) && start >= 0) { if (s - start > 20) addRail(start - 12, s + 12, side * (ROAD_HALF + 1.4)); start = -1; }
    }
  }
  // ---------------------------------------------------------------- bridge
  const bridgeGroup = new Group(); bridgeGroup.name = 'bridge';
  const concrete = new MeshStandardMaterial({ color: 0xb8ab9a, roughness: 0.8, name: 'bridgeConcrete' });
  {
    const { s0, s1 } = track.bridge;
    const geos: BufferGeometry[] = [];
    const box = (s: number, len: number, off: number, w: number, y: number, h: number) => {
      const { p, t } = F(s), g = new BoxGeometry(len, h, w);
      const out = F(s).out;
      g.applyMatrix4(new Matrix4().compose(new Vector3(p.x + out.x * off, y, p.z + out.z * off), new Quaternion().setFromAxisAngle(UP, Math.atan2(-t.z, t.x)), new Vector3(1, 1, 1)));
      geos.push(g);
    };
    for (let s = s0 - 4; s < s1 + 4; s += 2) {
      box(s + 1, 2.05, 0, ROAD_HALF * 2 + 1.6, -0.5, 0.98); // deck slab
      box(s + 1, 2.05, ROAD_HALF + 0.55, 0.4, 0.45, 0.9); // parapets
      box(s + 1, 2.05, -(ROAD_HALF + 0.55), 0.4, 0.45, 0.9);
      box(s + 1, 2.05, ROAD_HALF + 0.55, 0.5, 0.92, 0.08);
      box(s + 1, 2.05, -(ROAD_HALF + 0.55), 0.5, 0.92, 0.08);
    }
    for (const s of [s0 + (s1 - s0) * 0.33, s0 + (s1 - s0) * 0.66]) for (const o of [-3, 3]) {
      const { p, out } = F(s), g = new CylinderGeometry(0.55, 0.7, 4, 16);
      g.translate(p.x + out.x * o, -3, p.z + out.z * o); geos.push(g);
    }
    for (const o of [ROAD_HALF + 0.55, -(ROAD_HALF + 0.55)]) for (let s = s0 - 4; s < s1 + 4; s += 4) {
      const a = F(s).p.clone().addScaledVector(F(s).out, o), b = F(s + 4).p.clone().addScaledVector(F(s + 4).out, o);
      rails.push({ ax: a.x, az: a.z, bx: b.x, bz: b.z });
    }
    const m = new Mesh(mergeGeometries(geos), concrete);
    m.castShadow = m.receiveShadow = true;
    bridgeGroup.add(m);
    patinaTargets.push([m, 'concrete', { wear: 0.6 }]);
  }
  group.add(bridgeGroup);
  if (railGeos.length) {
    const rm = new Mesh(mergeGeometries(railGeos), railMat); rm.castShadow = true; rm.receiveShadow = true; rm.name = 'guardrails';
    rm.userData.luminaIgnore = true;
    group.add(rm);
    const pg = new BoxGeometry(0.1, 0.8, 0.15);
    const posts = new InstancedMesh(pg, railMat, postM.length);
    postM.forEach((m, i) => posts.setMatrixAt(i, m));
    posts.castShadow = true; posts.userData.luminaIgnore = true;
    group.add(posts);
  }

  // ---------------------------------------------------------------- river
  const water = (() => {
    const R = track.river, n = R.length / 2;
    const P: number[] = [], U: number[] = [], I: number[] = [];
    let acc = 0;
    for (let i = 0; i < n; i++) {
      const x = R[i * 2], z = R[i * 2 + 1];
      const j = Math.min(n - 1, i + 1), k = Math.max(0, i - 1);
      let tx = R[j * 2] - R[k * 2], tz = R[j * 2 + 1] - R[k * 2 + 1];
      const l = Math.hypot(tx, tz) || 1; tx /= l; tz /= l;
      const w = 9.5;
      if (i > 0) acc += Math.hypot(x - R[k * 2], z - R[k * 2 + 1]);
      P.push(x - tz * w, Track.WATER_Y, z + tx * w, x + tz * w, Track.WATER_Y, z - tx * w);
      U.push(acc / 6, 0, acc / 6, w * 2 / 6);
      if (i < n - 1) { const a = i * 2; I.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(P, 3)); g.setAttribute('uv', new Float32BufferAttribute(U, 2)); g.setIndex(I); g.computeVertexNormals();
    if (g.getAttribute('normal').getY(0) < 0) { for (let k = 0; k < I.length; k += 3) [I[k + 1], I[k + 2]] = [I[k + 2], I[k + 1]]; g.setIndex(I); g.computeVertexNormals(); }
    // tileable ripple normal map, drawn as soft noise
    const nm = canvasTex(256, 256, (c) => {
      const img = c.createImageData(256, 256), nn = new Noise(3);
      const hgt = (x: number, y: number) => nn.fbm2((x / 256) * 8, (y / 256) * 8, 4) ;
      for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
        // tile by blending wrapped samples
        const f = (xx: number, yy: number) => {
          const u = xx / 256, v = yy / 256;
          return hgt(xx, yy) * (1 - u) * (1 - v) + hgt(xx - 256, yy) * u * (1 - v) + hgt(xx, yy - 256) * (1 - u) * v + hgt(xx - 256, yy - 256) * u * v;
        };
        const dx = f(x + 1, y) - f(x - 1, y), dy = f(x, y + 1) - f(x, y - 1);
        const k = (y * 256 + x) * 4;
        img.data[k] = 128 - dx * 300; img.data[k + 1] = 128 - dy * 300; img.data[k + 2] = 255; img.data[k + 3] = 255;
      }
      c.putImageData(img, 0, 0);
    });
    nm.colorSpace = ''; nm.wrapS = nm.wrapT = RepeatWrapping;
    const mat = new MeshStandardMaterial({ color: 0x1f2c24, roughness: 0.06, metalness: 0.0, normalMap: nm, name: 'water' });
    mat.normalScale.set(0.35, 0.35);
    mat.userData.atmosNoWet = true;
    const m = new Mesh(g, mat); m.name = 'river'; m.receiveShadow = true;
    m.userData.luminaIgnore = true;
    return m;
  })();
  group.add(water);

  // ---------------------------------------------------------------- delineators, signs, power line, start gate
  const white = new MeshStandardMaterial({ color: 0xe8e6e0, roughness: 0.5, name: 'post' });
  const amber = new MeshStandardMaterial({ color: 0xffa31a, emissive: 0x662a00, emissiveIntensity: 0.4, roughness: 0.2, name: 'reflector' });
  amber.userData.atmosNoWet = true;
  const delM: Matrix4[] = [], refM: Matrix4[] = [];
  for (let s = 10; s < L; s += 50) for (const side of [-1, 1]) {
    if (track.onBridge(s)) continue;
    const { p, t, out } = F(s);
    const o = side * (SHOULDER + 0.3 + (side > 0 ? pullW(s) : 0));
    tmpP.set(p.x + out.x * o, 0.55, p.z + out.z * o);
    tmpQ.setFromAxisAngle(UP, Math.atan2(-t.z, t.x));
    delM.push(new Matrix4().compose(tmpP, tmpQ, tmpS.set(1, 1, 1)));
    refM.push(new Matrix4().compose(tmpP.setY(0.95), tmpQ, tmpS.set(1, 1, 1)));
  }
  const delis = new InstancedMesh(new BoxGeometry(0.08, 1.1, 0.12), white, delM.length);
  delM.forEach((m, i) => delis.setMatrixAt(i, m));
  const refl = new InstancedMesh(new BoxGeometry(0.1, 0.16, 0.13), amber, refM.length);
  refM.forEach((m, i) => refl.setMatrixAt(i, m));
  delis.userData.luminaIgnore = refl.userData.luminaIgnore = true;
  delis.castShadow = true;
  group.add(delis, refl);

  // signs: curve warnings, chevrons on the tightest bends, and a viewpoint pictogram at the pull-off
  const yellow = '#f2c12e';
  const curveTex = (left: boolean) => canvasTex(256, 256, (g) => {
    g.translate(128, 128); g.rotate(Math.PI / 4);
    g.fillStyle = '#111'; g.fillRect(-88, -88, 176, 176);
    g.fillStyle = yellow; g.fillRect(-80, -80, 160, 160);
    g.rotate(-Math.PI / 4); if (left) g.scale(-1, 1);
    g.strokeStyle = '#111'; g.lineWidth = 16; g.lineCap = 'butt';
    g.beginPath(); g.moveTo(-10, 70); g.lineTo(-10, 10); g.quadraticCurveTo(-10, -30, 30, -40); g.stroke();
    g.fillStyle = '#111'; g.beginPath(); g.moveTo(28, -70); g.lineTo(62, -40); g.lineTo(28, -10); g.fill();
  });
  const chevTex = (left: boolean) => canvasTex(128, 160, (g) => {
    g.fillStyle = '#111'; g.fillRect(0, 0, 128, 160);
    g.fillStyle = yellow; g.fillRect(6, 6, 116, 148);
    if (left) { g.translate(128, 0); g.scale(-1, 1); }
    g.fillStyle = '#111'; g.beginPath(); g.moveTo(30, 20); g.lineTo(62, 20); g.lineTo(100, 80); g.lineTo(62, 140); g.lineTo(30, 140); g.lineTo(68, 80); g.fill();
  });
  const viewTex = canvasTex(256, 256, (g) => {
    g.fillStyle = '#5a3a22'; g.fillRect(0, 0, 256, 256);
    g.strokeStyle = '#efe6d6'; g.lineWidth = 8; g.strokeRect(12, 12, 232, 232);
    g.fillStyle = '#efe6d6';
    g.fillRect(64, 96, 128, 84); g.fillRect(100, 80, 44, 20);
    g.fillStyle = '#5a3a22'; g.beginPath(); g.arc(128, 138, 28, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#efe6d6'; g.beginPath(); g.arc(128, 138, 18, 0, Math.PI * 2); g.fill();
  });
  const signMats = new Map<CanvasTexture, Material>();
  const signMat = (t: CanvasTexture) => { let m = signMats.get(t); if (!m) { m = new MeshStandardMaterial({ map: t, roughness: 0.45, metalness: 0.1 }); m.userData.atmosNoWet = false; signMats.set(t, m); } return m; };
  const pipeGeos: BufferGeometry[] = [];
  const galv = new MeshStandardMaterial({ color: 0x9a9fa3, metalness: 0.8, roughness: 0.45, name: 'signpost' });
  const backMat = new MeshStandardMaterial({ color: 0x8e9396, metalness: 0.7, roughness: 0.5 });
  const sign = (s: number, side: number, tex: CanvasTexture, w: number, h: number, y: number, facing = 1) => {
    const { p, t, out } = F(s);
    const o = side * (SHOULDER + 0.9);
    const x = p.x + out.x * o, z = p.z + out.z * o;
    const panel = new Mesh(new PlaneGeometry(w, h), signMat(tex));
    panel.position.set(x, y, z);
    // face oncoming traffic (travel direction is +t for the right-hand lane)
    panel.lookAt(x - t.x * facing, y, z - t.z * facing);
    const back = new Mesh(new PlaneGeometry(w, h), backMat); back.rotation.y = Math.PI; back.position.z = -0.01; panel.add(back);
    panel.castShadow = true; panel.userData.luminaIgnore = true;
    group.add(panel);
    const pole = new CylinderGeometry(0.04, 0.04, y, 8); pole.translate(x - t.x * facing * 0.03, y / 2, z - t.z * facing * 0.03); pipeGeos.push(pole);
  };
  {
    const cTexL = curveTex(true), cTexR = curveTex(false), chL = chevTex(true), chR = chevTex(false);
    let last = -1e9;
    for (let s = 0; s < L; s += 10) {
      const k = track.curvature(s + 120);
      if (Math.abs(k) > 1 / 150 && s - last > 300 && !track.onBridge(s)) {
        // right-hand traffic: the right side is `out * outSign`; a bend towards `out` (k > 0) is a
        // right-hander when outSign > 0
        const right = (k > 0) === (track.outSign > 0);
        sign(s, track.outSign, right ? cTexR : cTexL, 0.9, 0.9, 1.9, 1);
        last = s;
        // chevrons on the outside of the bend
        for (let c = 0; c < 4; c++) sign(s + 105 + c * 18, k > 0 ? -1 : 1, right ? chR : chL, 0.5, 0.62, 1.4, 1);
      }
    }
    sign(pullS - 60, track.outSign, viewTex, 0.9, 0.9, 1.9, 1);
  }
  const posts = new Mesh(mergeGeometries(pipeGeos), galv); posts.castShadow = true; posts.userData.luminaIgnore = true;
  group.add(posts);

  // power line: timber poles with a cross arm and three sagging conductors, on the outside of the loop
  {
    const wood = new MeshStandardMaterial({ color: 0x4a3626, roughness: 0.9, name: 'pole' });
    const poleGeos: BufferGeometry[] = [], wireGeos: BufferGeometry[] = [];
    const tops: Vector3[][] = [];
    for (let s = 0; s < L; s += 58) {
      const { p, t, out } = F(s);
      const o = 12.5 + 1.5 * noise.n2(s / 40, 1);
      const x = p.x + out.x * o, z = p.z + out.z * o;
      if (track.riverDist(x, z) < 12 || Math.abs(s - pullS) < 30) { tops.push([]); continue; }
      const y0 = track.height(x, z);
      const pole = new CylinderGeometry(0.14, 0.18, 10.5, 8); pole.translate(x, y0 + 5.1, z); poleGeos.push(pole);
      const yaw = Math.atan2(-t.z, t.x) + Math.PI / 2;
      const arm = new BoxGeometry(2.6, 0.14, 0.14);
      arm.applyMatrix4(new Matrix4().compose(new Vector3(x, y0 + 9.6, z), new Quaternion().setFromAxisAngle(UP, yaw), new Vector3(1, 1, 1)));
      poleGeos.push(arm);
      const ends: Vector3[] = [];
      for (const a of [-1.15, 0, 1.15]) {
        const ex = x + Math.cos(yaw) * a, ez = z - Math.sin(yaw) * a, ey = y0 + (a === 0 ? 10.35 : 9.85);
        const ins = new CylinderGeometry(0.05, 0.07, 0.28, 6); ins.translate(ex, ey - 0.1, ez); poleGeos.push(ins);
        ends.push(new Vector3(ex, ey, ez));
      }
      tops.push(ends);
    }
    for (let i = 0; i < tops.length; i++) {
      const a = tops[i], b = tops[(i + 1) % tops.length];
      if (!a.length || !b.length) continue;
      for (let w = 0; w < 3; w++) {
        const P: number[] = [];
        const A = a[w], B = b[w], span = A.distanceTo(B), sag = span * 0.03;
        const seg = 14, rad = 0.014;
        const pts: Vector3[] = [];
        for (let k = 0; k <= seg; k++) { const u = k / seg; pts.push(new Vector3().lerpVectors(A, B, u).setY(mix(A.y, B.y, u) - sag * 4 * u * (1 - u))); }
        // 4-sided tube
        const I: number[] = [];
        pts.forEach((p) => { for (let r = 0; r < 4; r++) { const ang = (r / 4) * Math.PI * 2; P.push(p.x + Math.cos(ang) * rad, p.y + Math.sin(ang) * rad, p.z); } });
        for (let k = 0; k < seg; k++) for (let r = 0; r < 4; r++) { const a0 = k * 4 + r, a1 = k * 4 + ((r + 1) % 4); I.push(a0, a1, a0 + 4, a1, a1 + 4, a0 + 4); }
        const g = new BufferGeometry(); g.setAttribute('position', new Float32BufferAttribute(P, 3)); g.setIndex(I); g.computeVertexNormals();
        wireGeos.push(g);
      }
    }
    const pm = new Mesh(mergeGeometries(poleGeos), wood); pm.castShadow = true; pm.receiveShadow = true; pm.name = 'powerPoles';
    pm.userData.luminaIgnore = true;
    const wm = new Mesh(mergeGeometries(wireGeos), new MeshStandardMaterial({ color: 0x2a2a2a, roughness: 0.5, metalness: 0.6, side: DoubleSide }));
    wm.userData.luminaIgnore = true; wm.name = 'wires';
    group.add(pm, wm);
  }

  // start / finish gate at s = 0: two lattice towers and a chequered banner
  {
    const { p, t, out } = F(0);
    const g = new Group();
    const steel = new MeshStandardMaterial({ color: 0x2b2e33, metalness: 0.6, roughness: 0.4, name: 'gateSteel' });
    const check = canvasTex(512, 64, (c) => { for (let i = 0; i < 32; i++) for (let j = 0; j < 4; j++) { c.fillStyle = (i + j) % 2 ? '#111' : '#f4f1ea'; c.fillRect(i * 16, j * 16, 16, 16); } });
    for (const side of [-1, 1]) {
      const tower = new Mesh(new BoxGeometry(0.5, 7, 0.5), steel);
      tower.position.set(p.x + out.x * side * 7.4, 3.5, p.z + out.z * side * 7.4); tower.castShadow = true;
      g.add(tower);
      rails.push({ ax: tower.position.x - 0.3, az: tower.position.z, bx: tower.position.x + 0.3, bz: tower.position.z });
    }
    const banner = new Mesh(new BoxGeometry(15.2, 1.1, 0.25), [steel, steel, steel, steel, new MeshStandardMaterial({ map: check, roughness: 0.6 }), new MeshStandardMaterial({ map: check, roughness: 0.6 })]);
    banner.position.set(p.x, 6.7, p.z); banner.rotation.y = Math.atan2(-out.z, out.x); banner.castShadow = true;
    g.add(banner);
    g.traverse((o) => (o.userData.luminaIgnore = true));
    // finish line across the road
    decals.push({ type: 'line', position: [p.x, 0, p.z], size: [0.6, ROAD_HALF * 2 - 0.3], rotation: Math.atan2(-t.z, t.x), color: '#eeeae0' });
    group.add(g);
  }

  // ---------------------------------------------------------------- vegetation (see flora.ts)
  group.add(buildFlora(track, { detail: opts.detail }).group);

  const waterMat = water.material as MeshStandardMaterial;
  return {
    group, ground, road, shoulder, water, patinaTargets, decals, rails,
    pulloff: { s: pullS, side: pullSide },
    update(t: number) { if (waterMat.normalMap) waterMat.normalMap.offset.set(-t * 0.18, Math.sin(t * 0.3) * 0.02); },
  };
}

