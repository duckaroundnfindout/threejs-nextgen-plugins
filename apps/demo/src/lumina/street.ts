/**
 * Lumina many-lights demo: a wet city street at night. Everything is procedural.
 *
 *  - 26 street lamps: plain three.js SpotLights, *adopted* by Lumina (deferred, physical size,
 *    DF soft shadows, bounce). Toggle `adopt` to hand them back to three's forward pass (A/B).
 *  - 2 moving cars: headlights (spot) + tail lights (sphere) added with `lumina.lights.add()`,
 *    parented to the car body.
 *  - shop windows: rect area lights (`lumina.lights.add({ type: 'rect' })`), pedestrian lights.
 *  - neon signs, lamp heads, tail-light lenses: emissive meshes. Lumina fits specular area lights
 *    to them automatically (tubes along TubeGeometry paths, rects for thin panels).
 *  - a cube-camera probe as `scene.environment` (what Atmos provides in the showcase), used by the
 *    reflection fallback; it is captured with Lumina's forward light path.
 *
 * URL params: lumina=0  lights=0  lshadows=0  bounce=0  emissive=0  adopt=none  probe=0
 *   quality=low|medium|high|ultra  view=<debug view>  cam=street|curb|high|puddle|car
 *   anim=0  orbit=<rad/s>  strafe=<speed>  refl=0  gi=0  ui=0
 *   reject=0 (no variance-guided history restart)  vel=1 (request core motion vectors)
 *   walkers=<n> (pedestrians: one InstancedMesh + `userData.luminaOccluder` capsules)  occ=0
 */
import {
  BoxGeometry,
  CanvasTexture,
  CapsuleGeometry,
  CatmullRomCurve3,
  Color,
  CubeCamera,
  CylinderGeometry,
  DirectionalLight,
  Group,
  HalfFloatType,
  HemisphereLight,
  InstancedMesh,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PlaneGeometry,
  RepeatWrapping,
  SRGBColorSpace,
  SphereGeometry,
  SpotLight,
  TubeGeometry,
  Vector3,
  WebGLCubeRenderTarget,
} from 'three';
import type { Material, Object3D } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina, type DebugView, type QualityTier } from '@threejs-nextgen/lumina';
import { createDemo } from '../shared/demo';
import { loadCars, type Car } from '../shared/cars';

const q = new URLSearchParams(location.search);
const qb = (k: string, d: boolean) => (q.has(k) ? q.get(k) !== '0' && q.get(k) !== 'false' : d);
const qn = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);

const demo = createDemo({
  title: 'Lumina · night street',
  subtitle: '~100 local lights: deferred area lights with DF soft shadows, bounce, emissive speculars, hi-Z reflections.',
  fov: 55,
  near: 0.1,
  far: 400,
});
const { renderer, scene, camera, controls, gui } = demo;
const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: 1.3 });

// ------------------------------------------------------------------------------------------
// procedural textures
// ------------------------------------------------------------------------------------------
function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}
function valueNoise(size: number, cells: number, seed: number): Float32Array {
  const r = rng(seed);
  const g = new Float32Array((cells + 1) * (cells + 1));
  for (let i = 0; i < g.length; i++) g[i] = r();
  for (let i = 0; i <= cells; i++) { g[i * (cells + 1) + cells] = g[i * (cells + 1)]; g[cells * (cells + 1) + i] = g[i]; }
  const out = new Float32Array(size * size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const fx = (x / size) * cells, fy = (y / size) * cells;
    const ix = Math.floor(fx), iy = Math.floor(fy);
    const tx = fx - ix, ty = fy - iy;
    const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
    const a = g[iy * (cells + 1) + ix], b = g[iy * (cells + 1) + ix + 1];
    const c = g[(iy + 1) * (cells + 1) + ix], d = g[(iy + 1) * (cells + 1) + ix + 1];
    out[y * size + x] = a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
  }
  return out;
}
function canvasTex(size: number, draw: (img: ImageData, s: number) => void, srgb: boolean, repeat: [number, number]): CanvasTexture {
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  const c = cv.getContext('2d')!;
  const img = c.createImageData(size, size);
  draw(img, size);
  c.putImageData(img, 0, 0);
  const t = new CanvasTexture(cv);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.repeat.set(repeat[0], repeat[1]);
  t.anisotropy = 8;
  if (srgb) t.colorSpace = SRGBColorSpace;
  return t;
}
// asphalt albedo + roughness with puddles (roughness 0.02 in puddles, 0.35-0.6 wet tarmac)
const asphaltMap = canvasTex(512, (img, s) => {
  const n = valueNoise(s, 128, 5), n2 = valueNoise(s, 8, 9);
  const r = rng(3);
  for (let i = 0; i < s * s; i++) {
    const v = 18 + n[i] * 10 + n2[i] * 8 + r() * 14;
    img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = v * 1.05; img.data[i * 4 + 3] = 255;
  }
}, true, [4, 40]);
const puddleMap = canvasTex(512, (img, s) => {
  const n1 = valueNoise(s, 5, 13), n2 = valueNoise(s, 20, 17), n3 = valueNoise(s, 64, 19);
  for (let i = 0; i < s * s; i++) {
    const m = n1[i] * 0.7 + n2[i] * 0.3;
    let r = m > 0.6 ? 0.02 : m > 0.54 ? 0.02 + (0.6 - m) * 3.5 : 0.23 + (0.54 - m) * 0.5 + n3[i] * 0.12;
    r = Math.min(1, Math.max(0.02, r));
    const v = r * 255;
    img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255;
  }
}, false, [1, 8]);
function windowsTex(seed: number, cols: number, rows: number): CanvasTexture {
  const cv = document.createElement('canvas');
  cv.width = 256; cv.height = 512;
  const c = cv.getContext('2d')!;
  c.fillStyle = '#000'; c.fillRect(0, 0, 256, 512);
  const r = rng(seed);
  const cw = 256 / cols, rh = 512 / rows;
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    if (r() < 0.62) continue;
    const warm = r() < 0.75;
    const k = 0.35 + r() * 0.65;
    c.fillStyle = warm ? `rgb(${255 * k | 0},${190 * k | 0},${120 * k | 0})` : `rgb(${150 * k | 0},${190 * k | 0},${255 * k | 0})`;
    c.fillRect(x * cw + cw * 0.18, y * rh + rh * 0.2, cw * 0.64, rh * 0.55);
  }
  const t = new CanvasTexture(cv);
  t.colorSpace = SRGBColorSpace;
  return t;
}

// ------------------------------------------------------------------------------------------
// scene
// ------------------------------------------------------------------------------------------
const std = (color: string | number, roughness = 0.8, metalness = 0, extra: Partial<MeshStandardMaterial> = {}) =>
  new MeshStandardMaterial({ color, roughness, metalness, ...extra });
const emissive = (color: string | number, intensity: number) =>
  new MeshStandardMaterial({ color: 0x050505, emissive: color, emissiveIntensity: intensity, roughness: 0.5 });
function add<T extends Object3D>(o: T, x = 0, y = 0, z = 0, parent: Object3D = scene): T {
  o.position.set(x, y, z);
  parent.add(o);
  return o;
}
const mesh = (g: ConstructorParameters<typeof Mesh>[0], m: Material) => new Mesh(g, m);

const ROAD_W = 14, LEN = 170;
const road = add(mesh(new PlaneGeometry(ROAD_W, LEN).rotateX(-Math.PI / 2), std('#ffffff', 1, 0, { map: asphaltMap, roughnessMap: puddleMap })), 0, 0, 0);
road.name = 'road';
const kerb = std('#5f5d5a', 0.55);
const pavement = std('#6e6b67', 0.45, 0, { roughnessMap: puddleMap });
for (const s of [-1, 1]) {
  add(mesh(new BoxGeometry(3.2, 0.16, LEN), pavement), s * (ROAD_W / 2 + 1.6), 0.08, 0);
  add(mesh(new BoxGeometry(0.2, 0.18, LEN), kerb), s * (ROAD_W / 2 + 0.1), 0.09, 0);
}
add(mesh(new PlaneGeometry(200, 300).rotateX(-Math.PI / 2), std('#1a1a1c', 0.9)), 0, -0.02, 0);
// lane markings
const paint = std('#d8d6cc', 0.45);
for (let z = -LEN / 2 + 2; z < LEN / 2; z += 6) add(mesh(new BoxGeometry(0.14, 0.012, 3), paint), 0, 0.006, z);
for (const s of [-1, 1]) add(mesh(new BoxGeometry(0.12, 0.012, LEN), paint), s * (ROAD_W / 2 - 0.35), 0.006, 0);
// zebra crossing
for (let i = -5; i <= 5; i++) add(mesh(new BoxGeometry(0.5, 0.012, 3.2), paint), i * 1.2, 0.007, 22);

// buildings with lit windows; ground floor shop fronts
const facadeMats = ['#3b302b', '#2f3236', '#46403a', '#2a2a30'].map((c) => std(c, 0.85));
const shopColors = ['#ffcf8a', '#9fd8ff', '#ffb0d8', '#d0ffb8', '#ffe2b0'];
const neonColors = ['#ff2a8a', '#20e0ff', '#ff8a1a', '#7a5cff', '#7dff6a'];
const shopLights: Array<{ x: number; z: number; s: number; color: string }> = [];
const r = rng(42);
for (const s of [-1, 1]) {
  let z = -LEN / 2 + 4;
  let bi = 0;
  while (z < LEN / 2 - 6) {
    const w = 10 + Math.floor(r() * 7);
    const h = 9 + r() * 22;
    const x = s * (ROAD_W / 2 + 3.2 + 6);
    const b = add(mesh(new BoxGeometry(12, h, w - 0.4), facadeMats[bi % 4]), x, h / 2, z + w / 2);
    b.userData.luminaLight = false;
    // window grid on the street-facing side
    const win = mesh(new PlaneGeometry(w - 1.4, h - 5), new MeshStandardMaterial({
      color: 0x0a0a0c, roughness: 0.15, metalness: 0.2, emissive: 0xffffff, emissiveIntensity: 1.6,
      emissiveMap: windowsTex(bi * 7 + (s > 0 ? 3 : 0), Math.round(w / 1.6), Math.round((h - 5) / 1.5)),
    }));
    win.rotation.y = -s * Math.PI / 2;
    win.userData.luminaLight = false; // big, dim: the radiance volume handles it
    add(win, x - s * 6.02, 4.4 + (h - 5) / 2, z + w / 2);
    // shop front: glowing window (its light is declared below as a rect light)
    if (r() < 0.75) {
      const col = shopColors[Math.floor(r() * shopColors.length)];
      const glass = mesh(new PlaneGeometry(w - 3, 2.6), new MeshStandardMaterial({ color: 0x050505, emissive: col, emissiveIntensity: 1.3, roughness: 0.1 }));
      glass.rotation.y = -s * Math.PI / 2;
      glass.userData.luminaLight = false;
      add(glass, x - s * 6.03, 1.6, z + w / 2);
      shopLights.push({ x: x - s * 6.25, z: z + w / 2, s, color: col });
      // awning
      add(mesh(new BoxGeometry(1.4, 0.08, w - 2.6), std('#202024', 0.6, 0.3)), x - s * 6.7, 3.2, z + w / 2);
    }
    // neon sign: a TubeGeometry along a zig-zag / arc -> fitted tube lights
    if (r() < 0.6) {
      const col = neonColors[Math.floor(r() * neonColors.length)];
      const pts: Vector3[] = [];
      const kind = r();
      const sx = x - s * 6.15, sz = z + w / 2, sy = 4.4;
      if (kind < 0.5) for (let i = 0; i <= 6; i++) pts.push(new Vector3(sx, sy + (i % 2) * 0.7, sz - 1.8 + i * 0.6));
      else for (let i = 0; i <= 12; i++) { const a = Math.PI * i / 12; pts.push(new Vector3(sx, sy + Math.sin(a) * 0.9, sz - 1.6 * Math.cos(a))); }
      add(mesh(new TubeGeometry(new CatmullRomCurve3(pts), 80, 0.035, 8, false), emissive(col, 40)));
    }
    z += w;
    bi++;
  }
}

// street lamps: three.js SpotLights (adopted by Lumina)
const poleMat = std('#2a2c30', 0.4, 0.8);
const lampMats = [emissive('#ffb46b', 30), emissive('#e6eeff', 30)];
const lamps: SpotLight[] = [];
for (const s of [-1, 1]) {
  for (let i = 0; i < 13; i++) {
    const z = -72 + i * 12 + (s > 0 ? 6 : 0);
    const px = s * (ROAD_W / 2 + 0.6);
    add(mesh(new CylinderGeometry(0.07, 0.1, 8, 10), poleMat), px, 4, z);
    add(mesh(new BoxGeometry(1.9, 0.08, 0.1), poleMat), px - s * 0.9, 7.95, z);
    const warm = (i + (s > 0 ? 1 : 0)) % 3 !== 0;
    const head = add(mesh(new BoxGeometry(0.7, 0.06, 0.26), lampMats[warm ? 0 : 1]), px - s * 1.65, 7.86, z);
    head.userData.luminaLight = false; // the spot light below represents it
    const sl = new SpotLight(warm ? '#ffb46b' : '#e6eeff', warm ? 300 : 260, 22, 0.9, 0.6, 2);
    sl.position.set(px - s * 1.65, 7.78, z);
    sl.target.position.set(px - s * 2.6, 0, z);
    sl.userData.luminaRadius = 0.16;
    scene.add(sl, sl.target);
    lamps.push(sl);
  }
}

// pedestrian lights at the crossing
const ped: Array<{ m: MeshStandardMaterial; light: ReturnType<Lumina['lights']['add']> | null; pos: Vector3; col: string }> = [];
for (const s of [-1, 1]) {
  const px = s * (ROAD_W / 2 + 0.5), pz = 22 - s * 2.2;
  add(mesh(new CylinderGeometry(0.06, 0.06, 3, 8), poleMat), px, 1.5, pz);
  add(mesh(new BoxGeometry(0.3, 0.7, 0.3), poleMat), px, 3.1, pz);
  for (const [k, col] of [[0, '#ff2020'], [1, '#20ff60']] as const) {
    const m = emissive(col, 0);
    const lens = add(mesh(new SphereGeometry(0.09, 16, 8), m), px - s * 0.16, 3.3 - k * 0.32, pz);
    lens.userData.luminaLight = false;
    ped.push({ m, light: null, pos: lens.position.clone(), col });
  }
}

// cars: the shared demo models, nose towards +Z
const carLib = await loadCars();
const paints = ['#8a0d14', '#0d2a8c', '#d8dade', '#0b0b0d', '#c25a00', '#127a3a', '#5a5f66'];
let carCount = 0;
function car(color: string, lit: boolean): Car {
  const c = carLib.make(carCount++, { paint: { color: new Color(color).getHex(), metalness: 0.55, roughness: 0.3 }, lights: lit, forward: 'z' });
  return c;
}
const parked: Group[] = [];
for (const s of [-1, 1]) {
  for (let i = 0; i < 9; i++) {
    if (r() < 0.25) continue;
    const c = car(paints[Math.floor(r() * paints.length)], false).root;
    c.position.set(s * (ROAD_W / 2 - 1.3), 0, -60 + i * 14 + r() * 3);
    c.rotation.y = s > 0 ? Math.PI : 0;
    scene.add(c);
    parked.push(c);
  }
}

// moon + faint sky light
const moon = new DirectionalLight('#9fb4ff', 0.12);
moon.position.set(-30, 60, -20);
scene.add(moon, moon.target);
const hemi = new HemisphereLight('#1a2238', '#0a0a0a', 0.25);
scene.add(hemi);
scene.background = new Color('#05070d');

// ------------------------------------------------------------------------------------------
// Lumina
// ------------------------------------------------------------------------------------------
const params = {
  lumina: qb('lumina', true),
  quality: (q.get('quality') ?? 'high') as QualityTier,
  view: (q.get('view') ?? 'none') as DebugView,
  animate: qb('anim', true),
  orbit: qn('orbit', 0),
  strafe: qn('strafe', 0),
  exposure: qn('exposure', 1.3),
  probe: qb('probe', true),
  adopt: (q.get('adopt') ?? 'all') as 'all' | 'none',
  scene: 'street',
};
const lumina = await Lumina.create(pipeline, { quality: params.quality, sun: moon });
lumina.enabled = params.lumina;
lumina.debugView = params.view;
lumina.sky.auto = false;
lumina.sky.zenith.setRGB(0.004, 0.006, 0.012);
lumina.sky.horizon.setRGB(0.012, 0.012, 0.016);
lumina.sky.ground.setRGB(0.003, 0.003, 0.003);
lumina.gi.enabled = qb('gi', true);
lumina.reflections.enabled = qb('refl', true);
const L = lumina.lights;
L.enabled = qb('lights', true);
L.shadows.enabled = qb('lshadows', true);
L.bounce = qb('bounce', true);
L.emissive.enabled = qb('emissive', true);
L.adopt = params.adopt;

for (const sh of shopLights) {
  L.add({
    type: 'rect', color: sh.color, intensity: 1.3, width: 7, height: 2.4,
    position: [sh.x, 1.6, sh.z], direction: [-sh.s, 0, 0], up: [0, 1, 0], range: 16,
  });
}
for (const p of ped) {
  p.light = L.add({ type: 'sphere', color: p.col, intensity: 0, radius: 0.09, position: p.pos.clone().add(new Vector3(0, 0, 0)), range: 9 });
}

// moving cars with headlights / tail lights parented to them
const movers: Array<{ g: Group; model: Car; lane: number; speed: number; z0: number }> = [];
for (const [lane, speed, z0, col] of [[-3.4, 9, -40, '#c0c4cc'], [3.4, -7, 30, '#9a1a10']] as const) {
  const model = car(col, true);
  const g = model.root;
  g.position.set(lane, 0, z0);
  g.rotation.y = speed > 0 ? 0 : Math.PI;
  scene.add(g);
  model.markMoving();
  for (const x of [-0.6, 0.6]) {
    L.add({ type: 'spot', parent: g, position: [x, 0.72, 2.15], direction: [x * 0.08, -0.1, 1], angle: 0.42, penumbra: 0.45, intensity: 2600, radius: 0.07, range: 45, color: '#fff2dc' });
    L.add({ type: 'sphere', parent: g, position: [x * 0.92, 0.78, -2.16], intensity: 3, radius: 0.08, range: 6, color: '#ff1a10' });
  }
  movers.push({ g, model, lane, speed, z0 });
}
// pedestrians: one InstancedMesh, not voxelised (they move), each instance a dynamic capsule
// occluder (contact AO + soft lamp / headlight shadows) via userData.luminaOccluder
const nWalk = qn('walkers', 60);
const walkGeo = new CapsuleGeometry(0.21, 1.2, 4, 12).translate(0, 0.81, 0);
const walkers = new InstancedMesh(walkGeo, std('#ffffff', 0.7, 0), Math.max(1, nWalk));
walkers.count = nWalk;
walkers.userData.luminaIgnore = true;
walkers.userData.luminaOccluder = { type: 'capsule', radius: 0.22, height: 1.62 };
walkers.frustumCulled = false;
const walk = Array.from({ length: nWalk }, (_, i) => ({
  x: (i & 1 ? 1 : -1) * (ROAD_W / 2 + 0.9 + r() * 2.0), z0: -40 + r() * 80, v: (r() < 0.5 ? -1 : 1) * (0.9 + r() * 0.7), ph: r() * 6.28,
}));
const wcol = new Color();
walk.forEach((_, i) => walkers.setColorAt(i, wcol.setHSL(r(), 0.35, 0.25 + r() * 0.35)));
scene.add(walkers);
const wm = new Matrix4();
function updateWalkers(t: number): void {
  for (let i = 0; i < nWalk; i++) {
    const w = walk[i];
    const z = ((((w.z0 + w.v * t) + 45) % 90) + 90) % 90 - 45;
    wm.makeTranslation(w.x + 0.05 * Math.sin(t * 7 + w.ph), 0.16, z);
    walkers.setMatrixAt(i, wm);
  }
  walkers.instanceMatrix.needsUpdate = true;
}
updateWalkers(0);
lumina.occluders.enabled = qb('occ', true);
lumina.temporal.rejection = qb('reject', true);
lumina.temporal.requestVelocity = qb('vel', false);
lumina.setScene(scene);

// cube-camera probe as scene.environment (Atmos' job in the showcase)
const envRT = new WebGLCubeRenderTarget(128, { type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter });
const cubeCam = new CubeCamera(0.1, 300, envRT);
scene.add(cubeCam);
let probeAge = 1e9;
function updateProbe(): void {
  if (!params.probe) { scene.environment = null; return; }
  probeAge++;
  const p = camera.position;
  if (probeAge > 60 || cubeCam.position.distanceToSquared(p) > 4) {
    cubeCam.position.set(p.x, Math.max(p.y, 1.2), p.z);
    cubeCam.update(renderer, scene);
    probeAge = 0;
  }
  scene.environment = envRT.texture;
}
lumina.reflections.probePosition = cubeCam.position;

// cameras
const cams: Record<string, [Vector3, Vector3]> = {
  street: [new Vector3(1.5, 1.7, 46), new Vector3(-0.5, 1.2, 10)],
  curb: [new Vector3(-2.6, 1.15, 12.5), new Vector3(-6.2, 0.6, 7.5)],
  high: [new Vector3(16, 14, 40), new Vector3(0, 0, 8)],
  puddle: [new Vector3(0.8, 0.6, 30), new Vector3(0, 0.6, 0)],
  car: [new Vector3(-3.0, 1.25, 4.2), new Vector3(-5.6, 0.6, 1.6)],
  walkers: [new Vector3(3.5, 3.2, 27), new Vector3(8.4, 0.2, 17.5)],
};
function setCam(k: string): void {
  const [p, t] = cams[k] ?? cams.street;
  camera.position.copy(p);
  controls.target.copy(t);
  controls.update();
}
setCam(q.get('cam') ?? 'street');

Object.assign(window as unknown as Record<string, unknown>, { __movers: movers, __lumina: lumina, __camera: camera, __controls: controls, __setCam: setCam, __params: params, __pipeline: pipeline, __scene: scene });

// ------------------------------------------------------------------------------------------
// GUI
// ------------------------------------------------------------------------------------------
gui.add(params, 'scene', ['street', 'atrium']).onChange((v: string) => { const u = new URL(location.href); u.searchParams.set('scene', v); location.href = u.href; });
gui.add(params, 'lumina').name('Lumina (A/B)').onChange((v: boolean) => { lumina.enabled = v; });
gui.add(params, 'quality', ['potato', 'low', 'medium', 'high', 'ultra']).onChange((v: QualityTier) => { lumina.quality = v; });
gui.add(params, 'view', ['none', 'lights', 'lightShadows', 'ao', 'gi', 'reflections', 'reflectionRaw', 'shadows', 'df', 'radiance']).name('debug view').onChange((v: DebugView) => { lumina.debugView = v; });
gui.add(params, 'exposure', 0.2, 4, 0.01);
gui.add(params, 'animate');
gui.add(params, 'probe').name('env probe');
const fL = gui.addFolder('Local lights');
fL.add(L, 'enabled').name('many-lights path');
fL.add(L, 'intensity', 0, 3, 0.01);
fL.add(params, 'adopt', ['all', 'none']).name('adopt three lights').onChange((v: 'all' | 'none') => { L.adopt = v; });
fL.add(L.shadows, 'enabled').name('DF soft shadows');
fL.add(L.shadows, 'softness', 0.2, 4, 0.01).name('penumbra scale');
fL.add(L.shadows, 'contact').name('contact shadows');
fL.add(L, 'bounce').name('bounce (volume)');
fL.add(L.emissive, 'enabled').name('emissive speculars');
fL.add(L.emissive, 'specular', 0, 3, 0.01).name('emissive spec');
fL.add(L, 'forward').name('forward (glass, probe)');
const fO = gui.addFolder('Dynamic occluders');
fO.add(lumina.occluders, 'enabled').name('occluders (walkers)');
fO.add(lumina.occluders.ao, 'enabled').name('contact AO');
fO.add(lumina.occluders.ao, 'distance', 0.2, 3, 0.01).name('AO reach (m)');
fO.add(lumina.occluders.shadows, 'sun').name('moon shadows');
fO.add(lumina.occluders.shadows, 'lights').name('light shadows');
fO.add(lumina.occluders.shadows, 'lightLength', 0.5, 8, 0.1).name('light shadow reach');
fO.add(lumina.occluders.shadows, 'softness', 0.2, 4, 0.01);
const fT = gui.addFolder('Temporal');
fT.add(lumina.temporal, 'rejection').name('variance rejection');
fT.add(lumina.temporal, 'requestVelocity').name('request motion vectors');
fT.add(lumina.temporal, 'useVelocity').name('use motion vectors');
const fR = gui.addFolder('Reflections / GI');
fR.add(lumina.reflections, 'enabled').name('reflections');
fR.add(lumina.reflections, 'environment').name('probe fallback');
fR.add(lumina.reflections, 'screenHits').name('screen lookups');
fR.add(lumina.gi, 'enabled').name('GI');
fR.add(lumina.radianceVolume, 'enabled').name('world volume');
gui.add({ cam: q.get('cam') ?? 'street' }, 'cam', Object.keys(cams)).name('camera').onChange(setCam);
if (!qb('ui', true)) {
  gui.hide();
  (document.querySelector('.ng-header') as HTMLElement | null)?.style.setProperty('display', 'none');
  (document.querySelector('.ng-hud') as HTMLElement | null)?.style.setProperty('display', 'none');
}

// ------------------------------------------------------------------------------------------
// loop
// ------------------------------------------------------------------------------------------
let simT = qn('t', 0);
let hudT = 0;
const tmp = new Vector3();
demo.start((dt) => {
  if (params.animate) simT += dt;
  if (params.strafe) {
    const dx = Math.cos(simT * params.strafe) * dt * params.strafe * 3.0;
    camera.position.x += dx;
    controls.target.x += dx;
  }
  if (params.orbit) {
    tmp.copy(camera.position).sub(controls.target).applyAxisAngle(new Vector3(0, 1, 0), dt * params.orbit);
    camera.position.copy(controls.target).add(tmp);
    camera.lookAt(controls.target);
  }
  for (const m of movers) {
    const span = LEN - 30;
    const z = ((((m.z0 + m.speed * simT) + span / 2) % span) + span) % span - span / 2;
    m.g.position.z = z;
    m.model.roll(Math.abs(m.speed) * dt);
  }
  updateWalkers(simT);
  // pedestrian lights: 6 s cycle, emissive + Lumina light in sync
  const red = (simT % 12) < 7;
  for (const p of ped) {
    const on = (p.col === '#ff2020') === red;
    p.m.emissiveIntensity = on ? 18 : 0.2;
    if (p.light) p.light.intensity = on ? 1.5 : 0;
  }
  pipeline.exposure = params.exposure;
  updateProbe();
  pipeline.render(scene, camera);
  hudT += dt;
  if (hudT > 0.25) {
    hudT = 0;
    const s = lumina.stats;
    let total = 0;
    for (const [k, v] of Object.entries(s.gpu)) { demo.stat(`gpu.${k}`, Number(v.toFixed(3))); total += v; }
    demo.stat('gpu.lumina', Number(total.toFixed(3)));
    demo.stat('lights', `${s.lights.packed} (${s.lights.adopted} adopted, ${s.lights.emitters} emissive)`);
    demo.stat('volume', s.volumeReady ? `${s.cascadesValid} cascades` : 'building…');
    demo.stat('occluders', s.occluders);
  }
});
void lamps;
void parked;
