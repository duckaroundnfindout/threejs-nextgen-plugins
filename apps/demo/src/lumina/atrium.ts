/**
 * Lumina demo: a procedural sunlit atrium with coloured walls, a skylight shaft, a colonnade,
 * a wet glossy floor, metal/rough spheres, a neon-only side room and moving objects.
 *
 * URL params (for headless A/B captures):
 *   lumina=0|1  quality=low|medium|high|ultra  view=none|ao|gi|reflections|shadows|df|radiance
 *   gi=0 ao=0 refl=0 shadows=0 contact=0 volume=0   time=0..1 (sun)  night=1  anim=0  cam=0..4
 */
import {
  BoxGeometry,
  CanvasTexture,
  CatmullRomCurve3,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Group,
  HemisphereLight,
  Mesh,
  MeshStandardMaterial,
  MeshPhysicalMaterial,
  PCFSoftShadowMap,
  PlaneGeometry,
  RepeatWrapping,
  SRGBColorSpace,
  SphereGeometry,
  TorusKnotGeometry,
  TubeGeometry,
  Vector3,
} from 'three';
import type { Material } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina, type DebugView, type QualityTier } from '@threejs-nextgen/lumina';
import { createDemo } from '../shared/demo';

const q = new URLSearchParams(location.search);
const qb = (k: string, d: boolean) => (q.has(k) ? q.get(k) !== '0' && q.get(k) !== 'false' : d);
const qn = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);

const demo = createDemo({
  title: 'Lumina',
  subtitle: 'Hybrid screen-space + distance-field GI, soft shadows, AO and reflections. No light maps, no light probes, no baking.',
  fov: 60,
  near: 0.1,
  far: 300,
});
const { renderer, scene, camera, controls, gui } = demo;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFSoftShadowMap;

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: 1.0 });

// ------------------------------------------------------------------------------------------
// Procedural textures
// ------------------------------------------------------------------------------------------
function canvasTex(size: number, draw: (c: CanvasRenderingContext2D, s: number) => void, srgb = true): CanvasTexture {
  const cv = document.createElement('canvas');
  cv.width = cv.height = size;
  draw(cv.getContext('2d')!, size);
  const t = new CanvasTexture(cv);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.anisotropy = 8;
  if (srgb) t.colorSpace = SRGBColorSpace;
  return t;
}
function valueNoise(size: number, cells: number, seed: number): Float32Array {
  const g = new Float32Array((cells + 1) * (cells + 1));
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < g.length; i++) g[i] = rnd();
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
const tileTex = canvasTex(512, (c, s) => {
  const n = valueNoise(s, 16, 7);
  const img = c.createImageData(s, s);
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
    const tile = ((Math.floor(x / (s / 4)) + Math.floor(y / (s / 4))) & 1) === 0;
    const grout = x % (s / 4) < 3 || y % (s / 4) < 3;
    const v = grout ? 70 : (tile ? 196 : 172) + n[y * s + x] * 22;
    const i = (y * s + x) * 4;
    img.data[i] = v; img.data[i + 1] = v * 0.97; img.data[i + 2] = v * 0.92; img.data[i + 3] = 255;
  }
  c.putImageData(img, 0, 0);
});
tileTex.repeat.set(6, 4);
// wet asphalt: dark albedo, roughness map with puddles (green channel)
const puddleRough = canvasTex(512, (c, s) => {
  const n1 = valueNoise(s, 6, 3), n2 = valueNoise(s, 24, 11);
  const img = c.createImageData(s, s);
  for (let i = 0; i < s * s; i++) {
    const m = n1[i] * 0.75 + n2[i] * 0.25;
    const r = m > 0.55 ? 0.02 : m > 0.5 ? 0.02 + (0.55 - m) * 5 : 0.27 + (0.5 - m) * 0.6;
    const v = Math.min(255, Math.max(0, r * 255));
    img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255;
  }
  c.putImageData(img, 0, 0);
}, false);
puddleRough.repeat.set(2, 2);
const asphaltTex = canvasTex(512, (c, s) => {
  const n = valueNoise(s, 128, 5), n2 = valueNoise(s, 8, 9);
  let seed = 3;
  const img = c.createImageData(s, s);
  for (let i = 0; i < s * s; i++) {
    seed = (seed * 16807) % 2147483647;
    const grain = (seed / 2147483647) * 18;
    const v = 22 + n[i] * 10 + n2[i] * 10 + grain;
    img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = v * 1.04; img.data[i * 4 + 3] = 255;
  }
  c.putImageData(img, 0, 0);
});
asphaltTex.repeat.set(3, 3);

// ------------------------------------------------------------------------------------------
// Scene
// ------------------------------------------------------------------------------------------
const std = (color: number | string, roughness = 0.85, metalness = 0, extra: Partial<MeshStandardMaterial> = {}) =>
  new MeshStandardMaterial({ color, roughness, metalness, ...extra });
const mats = {
  white: std('#d8d2c8', 0.9),
  red: std('#b3241b', 0.85),
  green: std('#2f8f3a', 0.85),
  blue: std('#2a4fa8', 0.8),
  stone: std('#a89f8f', 0.92),
  dark: std('#2b2a2a', 0.85),
  floor: std('#ffffff', 0.55, 0, { map: tileTex }),
  wet: std('#ffffff', 1.0, 0, { map: asphaltTex, roughnessMap: puddleRough }),
  ground: std('#7d7466', 0.95),
};
function add(geo: THREE_Geo, mat: Material, x: number, y: number, z: number, opts: { cast?: boolean; receive?: boolean; parent?: Group; ry?: number } = {}): Mesh {
  const m = new Mesh(geo, mat);
  m.position.set(x, y, z);
  if (opts.ry) m.rotation.y = opts.ry;
  m.castShadow = opts.cast ?? true;
  m.receiveShadow = opts.receive ?? true;
  (opts.parent ?? scene).add(m);
  return m;
}
type THREE_Geo = ConstructorParameters<typeof Mesh>[0];
const box = (w: number, h: number, d: number) => new BoxGeometry(w, h, d);

// Hall: x in [-12, 12], z in [-8, 8], height 9. Walls 0.5 thick.
const H = 9, W = 24, D = 16, T = 0.5;
add(new PlaneGeometry(80, 80).rotateX(-Math.PI / 2), mats.ground, 0, -0.01, 0, { cast: false });
// floor: tiled half (z<0 back), wet asphalt half (front)
add(box(W, 0.2, D / 2), mats.floor, 0, -0.1, -D / 4);
add(box(W, 0.2, D / 2), mats.wet, 0, -0.1, D / 4);
// walls
add(box(T, H, D + T * 2), mats.red, -W / 2 - T / 2, H / 2, 0);                  // left: red
add(box(T, H, D + T * 2), mats.green, W / 2 + T / 2, H / 2, 0);                 // right: green
// back wall with a doorway into the neon room (x in [6, 9])
add(box(18, H, T), mats.white, -3, H / 2, -D / 2 - T / 2);
add(box(3, H - 3.2, T), mats.white, 7.5, 3.2 + (H - 3.2) / 2, -D / 2 - T / 2);
add(box(3, H, T), mats.white, 10.5, H / 2, -D / 2 - T / 2);
// front wall: big opening (the camera looks in from there) -> only side piers + lintel
add(box(5, H, T), mats.stone, -9.5, H / 2, D / 2 + T / 2);
add(box(5, H, T), mats.stone, 9.5, H / 2, D / 2 + T / 2);
add(box(14, 2.2, T), mats.stone, 0, H - 1.1, D / 2 + T / 2);
// roof with a skylight strip over the nave (x in [-9, 9], z in [-2, 2])
const roofY = H + T / 2;
add(box(W + 2 * T, T, 6.5), mats.stone, 0, roofY, -5.25);   // z [-8.5, -2]
add(box(W + 2 * T, T, 6.5), mats.stone, 0, roofY, 5.25);    // z [2, 8.5]
add(box(3.5, T, 4), mats.stone, -10.75, roofY, 0);
add(box(3.5, T, 4), mats.stone, 10.75, roofY, 0);
// colonnade: two rows of columns with an architrave
const colGeo = new CylinderGeometry(0.35, 0.4, H - 1.6, 20);
for (let i = 0; i < 6; i++) {
  const x = -8.75 + i * 3.5;
  add(colGeo, mats.white, x, (H - 1.6) / 2, -3.2);
  add(colGeo, mats.white, x, (H - 1.6) / 2, 3.2);
}
add(box(19, 0.8, 0.9), mats.stone, 0, H - 1.2, -3.2);
add(box(19, 0.8, 0.9), mats.stone, 0, H - 1.2, 3.2);
// blue alcove block + plinths
add(box(3, 4, 2), mats.blue, -9.5, 2, -6.5);
add(box(1.2, 0.8, 1.2), mats.stone, 4, 0.4, -5.5);
add(box(1.2, 0.8, 1.2), mats.stone, -4, 0.4, -5.5);

// neon room behind the back wall (x in [5, 12], z in [-14, -8.5]), closed, no sun
add(box(7.5, 0.2, 6), mats.dark, 8.75, -0.1, -11.5);
add(box(T, H, 6), mats.dark, 4.75, H / 2, -11.5);
add(box(7.5 + T, H, T), mats.dark, 8.75 + T / 2, H / 2, -14.5 - T / 2);
add(box(T, H, 6 + T), mats.dark, 12.5 + T / 2, H / 2, -11.75);
add(box(8.5, T, 6.5), mats.stone, 8.75, roofY, -11.5);

// ------------------------------------------------------------------------------------------
// Feature props
// ------------------------------------------------------------------------------------------
const chrome = new MeshStandardMaterial({ color: '#e8e8ec', metalness: 1, roughness: 0.04 });
const gold = new MeshStandardMaterial({ color: '#e7b24a', metalness: 1, roughness: 0.28 });
const roughWhite = std('#e6e2da', 0.95);
const paint = new MeshPhysicalMaterial({ color: '#8a0d14', metalness: 0.4, roughness: 0.45, clearcoat: 1, clearcoatRoughness: 0.05 });
const sph = new SphereGeometry(1, 64, 32);
add(sph, chrome, -2.5, 1, 4.2).scale.setScalar(1);
add(sph, gold, 1.5, 0.8, 4.8).scale.setScalar(0.8);
add(sph, roughWhite, -6, 1.1, 0).scale.setScalar(1.1);
add(sph, paint, 5.5, 1.0, 0.5).scale.setScalar(1.0);
add(new TorusKnotGeometry(0.7, 0.22, 160, 24), std('#d9d4ca', 0.6), 4, 1.9, -5.5);
add(box(1.4, 1.4, 1.4), std('#e0b030', 0.7), -4, 1.5, -5.5).rotation.y = 0.6;

// emissive: neon tubes + panels (no light objects!)
const neon = (color: string, intensity: number) =>
  new MeshStandardMaterial({ color: '#000000', emissive: color, emissiveIntensity: intensity, roughness: 0.4 });
function neonTube(points: Vector3[], color: string, intensity: number, radius = 0.045): Mesh {
  const curve = new CatmullRomCurve3(points);
  return add(new TubeGeometry(curve, 96, radius, 10, false), neon(color, intensity), 0, 0, 0, { cast: false });
}
// pink arc on the left wall, cyan zig-zag on the green wall
const arc: Vector3[] = [];
for (let i = 0; i <= 16; i++) {
  const a = Math.PI * (i / 16);
  arc.push(new Vector3(-W / 2 + 0.12, 3.6 + Math.sin(a) * 2.2, -5 + i * 0.6));
}
neonTube(arc, '#ff2a8a', 60);
neonTube([new Vector3(W / 2 - 0.12, 1.2, 6), new Vector3(W / 2 - 0.12, 2.6, 4.2), new Vector3(W / 2 - 0.12, 1.2, 2.4), new Vector3(W / 2 - 0.12, 2.6, 0.6), new Vector3(W / 2 - 0.12, 1.2, -1.2)], '#20e0ff', 60);
// neon room: magenta + orange tubes and a big "screen"
neonTube([new Vector3(5.2, 0.4, -9.2), new Vector3(5.2, 0.4, -14)], '#ff3cf0', 80, 0.05);
neonTube([new Vector3(12.2, 4.5, -9.2), new Vector3(12.2, 4.5, -14)], '#ff8a1a', 80, 0.05);
neonTube([new Vector3(5.4, 3.0, -14.2), new Vector3(12, 3.0, -14.2)], '#7a5cff', 60, 0.04);
const screen = add(box(3.2, 1.8, 0.08), new MeshStandardMaterial({ color: '#000000', emissive: '#4fa4ff', emissiveIntensity: 10 }), 8.75, 2.2, -14.4, { cast: false });
screen.userData.luminaThickness = 0.4;
// warm panel high on the back wall of the hall
add(box(4, 0.25, 0.08), new MeshStandardMaterial({ color: '#000', emissive: '#ffb060', emissiveIntensity: 14 }), -3, 6.5, -7.95, { cast: false }).userData.luminaThickness = 0.15;

// ceiling light strips in the aisles: emissive group 1 -> switched at runtime without re-voxelising
const stripMat = new MeshStandardMaterial({ color: '#000', emissive: '#ffd9a8', emissiveIntensity: 0 });
for (const z of [-5.6, 5.6]) {
  const strip = add(box(17, 0.06, 0.3), stripMat, 0, H - 0.03, z, { cast: false });
  strip.userData.luminaEmissiveGroup = 1;
  strip.userData.luminaEmissive = new Color('#ffd9a8').multiplyScalar(10);
  strip.userData.luminaThickness = 0.3;
}

// moving objects (analytic proxies in the distance field)
const movers: Array<{ mesh: Mesh; update: (t: number) => void }> = [];
const orbA = add(new SphereGeometry(0.55, 48, 24), std('#f2f2f2', 0.3, 0), 0, 0.55, 0);
orbA.userData.luminaDynamic = true;
movers.push({ mesh: orbA, update: (t) => orbA.position.set(Math.cos(t * 0.6) * 4.0, 0.55 + Math.abs(Math.sin(t * 1.8)) * 1.6, -1.5 + Math.sin(t * 0.6) * 2.2) });
const orbB = add(new SphereGeometry(0.45, 48, 24), neon('#7dff6a', 12), 0, 2, 0, { cast: false });
orbB.userData.luminaDynamic = true;
movers.push({ mesh: orbB, update: (t) => orbB.position.set(8.5 + Math.cos(t * 0.9) * 1.6, 1.0 + Math.sin(t * 1.3) * 0.4, -11.5 + Math.sin(t * 0.9) * 1.6) });
const spinner = add(box(1.2, 2.4, 0.3), std('#e8e0d0', 0.5), 7, 1.4, -1.5);
spinner.userData.luminaDynamic = true;
movers.push({ mesh: spinner, update: (t) => { spinner.rotation.y = t * 0.7; } });

// ------------------------------------------------------------------------------------------
// Lights: one sun (Lumina's key light) + a hemisphere for the plain three.js A/B path
// ------------------------------------------------------------------------------------------
const sun = new DirectionalLight('#fff3e0', 6.5);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
const sc = sun.shadow.camera;
sc.left = -20; sc.right = 20; sc.top = 20; sc.bottom = -20; sc.near = 1; sc.far = 80;
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.03;
scene.add(sun, sun.target);
const hemi = new HemisphereLight('#9fb7d8', '#5a4c3c', 0.9);
scene.add(hemi);
scene.background = new Color('#7fa6d6');

const params = {
  lumina: qb('lumina', true),
  quality: (q.get('quality') ?? 'high') as QualityTier,
  view: (q.get('view') ?? 'none') as DebugView,
  time: qn('time', 0.36),
  night: qb('night', false),
  animate: qb('anim', true),
  orbit: qn('orbit', 0),
  strafe: qn('strafe', 0),
  exposure: 1.0,
};

function updateSun(): void {
  const t = params.time; // 0..1 sunrise..sunset; the sun swings across the open front (+z)
  const az = (0.5 - t) * 2.4;
  const el = 0.12 + Math.sin(Math.PI * t) * 0.78;
  const dir = new Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).normalize();
  sun.position.copy(dir).multiplyScalar(40).add(new Vector3(-1, 0, -2.5));
  sun.target.position.set(-1, 0, -2.5);
  const warm = 1 - Math.min(1, el / 0.6);
  sun.color.setRGB(1, 0.93 - warm * 0.3, 0.85 - warm * 0.55);
  sun.intensity = params.night ? 0 : 6.5 * Math.min(1, el / 0.25 + 0.1);
  const day = params.night ? 0.004 : 1;
  const zen = new Color(0.32, 0.5, 0.9).multiplyScalar(day);
  const hor = new Color(0.75, 0.78, 0.85).lerp(new Color(1.0, 0.6, 0.35), warm).multiplyScalar(day * 0.9);
  if (params.night) { zen.setRGB(0.004, 0.006, 0.014); hor.setRGB(0.008, 0.01, 0.018); }
  lumina.sky.zenith.copy(zen);
  lumina.sky.horizon.copy(hor);
  lumina.sky.ground.copy(new Color(0.12, 0.1, 0.08).multiplyScalar(day));
  (scene.background as Color).copy(zen).lerp(hor, 0.35).convertLinearToSRGB();
  hemi.intensity = params.night ? 0.04 : 0.9;
  // night: ceiling strips on (material + Lumina emissive group in sync), brighter exposure
  stripMat.emissiveIntensity = params.night ? 10 : 0;
  lumina.emissiveGroups[1] = params.night ? 1 : 0;
  pipeline.exposure = params.exposure * (params.night ? 1.8 : 1);
}

// ------------------------------------------------------------------------------------------
// Lumina
// ------------------------------------------------------------------------------------------
const lumina = await Lumina.create(pipeline, { quality: params.quality, sun });
lumina.enabled = params.lumina;
lumina.debugView = params.view;
lumina.gi.enabled = qb('gi', true);
lumina.ao.enabled = qb('ao', true);
lumina.reflections.enabled = qb('refl', true);
lumina.softShadows.enabled = qb('shadows', true);
lumina.contactShadows.enabled = qb('contact', true);
lumina.radianceVolume.enabled = qb('volume', true);
lumina.setScene(scene);
updateSun();

// cameras
const cams: Array<[Vector3, Vector3]> = [
  [new Vector3(0.5, 2.6, 12.5), new Vector3(-0.5, 2.2, -4)],     // 0: overview from the open front
  [new Vector3(-7.5, 1.6, 6.5), new Vector3(1, 1.2, -2)],         // 1: low, across the wet floor
  [new Vector3(6.5, 1.8, -5.5), new Vector3(9, 1.6, -12)],        // 2: into the neon room
  [new Vector3(9, 6.5, 6), new Vector3(-3, 1, -3)],               // 3: high corner
  [new Vector3(-1.5, 1.2, 7.8), new Vector3(-2.5, 0.8, 0)],       // 4: reflections close-up
];
function setCam(i: number): void {
  const [p, t] = cams[Math.max(0, Math.min(cams.length - 1, i))];
  camera.position.copy(p);
  controls.target.copy(t);
  controls.update();
}
setCam(qn('cam', 0));

// expose for headless tests
Object.assign(window as unknown as Record<string, unknown>, {
  __lumina: lumina, __camera: camera, __controls: controls, __setCam: setCam, __params: params, __pipeline: pipeline,
  __setTime: (t: number) => { params.time = t; updateSun(); },
});

// ------------------------------------------------------------------------------------------
// GUI
// ------------------------------------------------------------------------------------------
gui.add(params, 'lumina').name('Lumina (A/B)').onChange((v: boolean) => { lumina.enabled = v; });
gui.add(params, 'quality', ['potato', 'low', 'medium', 'high', 'ultra']).onChange((v: QualityTier) => { lumina.quality = v; });
gui.add(params, 'view', ['none', 'ao', 'gi', 'reflections', 'shadows', 'df', 'radiance', 'reflectionRaw']).name('debug view').onChange((v: DebugView) => { lumina.debugView = v; });
gui.add(params, 'time', 0, 1, 0.001).name('time of day').onChange(updateSun);
gui.add(params, 'night').onChange(updateSun);
gui.add(params, 'animate');
gui.add(params, 'orbit', -1, 1, 0.01).name('camera orbit');
gui.add(params, 'exposure', 0.2, 3, 0.01).onChange(updateSun);
const fGI = gui.addFolder('GI / AO');
fGI.add(lumina.gi, 'enabled').name('GI');
fGI.add(lumina.gi, 'intensity', 0, 3, 0.01);
fGI.add(lumina.gi, 'radius', 0.5, 6, 0.1).name('screen radius (m)');
fGI.add(lumina.gi, 'thickness', 0.05, 2, 0.01);
fGI.add(lumina.ao, 'enabled').name('AO');
fGI.add(lumina.ao, 'intensity', 0, 1, 0.01).name('AO intensity');
fGI.add(lumina.gi, 'aoOnGI', 0, 1, 0.01).name('extra AO on GI');
const fV = gui.addFolder('Radiance volume');
fV.add(lumina.radianceVolume, 'enabled').name('world volume');
fV.add(lumina.radianceVolume, 'bounce', 0, 1.5, 0.01).name('bounce');
fV.add(lumina.radianceVolume, 'emissive', 0, 4, 0.01).name('emissive GI');
fV.add(lumina.sky, 'intensity', 0, 3, 0.01).name('sky');
const fR = gui.addFolder('Reflections');
fR.add(lumina.reflections, 'enabled');
fR.add(lumina.reflections, 'intensity', 0, 2, 0.01);
fR.add(lumina.reflections, 'maxRoughness', 0.1, 1, 0.01);
const fS = gui.addFolder('Shadows');
fS.add(lumina.softShadows, 'enabled').name('DF soft shadows');
fS.add(lumina.softShadows, 'softness', 0.1, 6, 0.05).name('sun size (deg)');
fS.add(lumina.contactShadows, 'enabled').name('contact shadows');
fS.add(lumina.contactShadows, 'length', 0.05, 1.5, 0.01);
gui.add({ cam: qn('cam', 0) }, 'cam', [0, 1, 2, 3, 4]).name('camera preset').onChange(setCam);

if (!qb('ui', true)) {
  gui.hide();
  (document.querySelector('.ng-header') as HTMLElement | null)?.style.setProperty('display', 'none');
  (document.querySelector('.ng-hud') as HTMLElement | null)?.style.setProperty('display', 'none');
}

// ------------------------------------------------------------------------------------------
// Loop
// ------------------------------------------------------------------------------------------
let simT = 0;
let hudT = 0;
demo.start((dt) => {
  if (params.animate) simT += dt;
  if (params.strafe) {
    // sideways dolly (camera + target), for motion / ghosting captures
    const dx = Math.cos(simT * params.strafe) * dt * params.strafe * 3.0;
    camera.position.x += dx;
    controls.target.x += dx;
  }
  if (params.orbit) {
    // slow orbit around the controls target (for motion / ghosting captures)
    const tgt = controls.target;
    const off = camera.position.clone().sub(tgt);
    off.applyAxisAngle(new Vector3(0, 1, 0), dt * params.orbit);
    camera.position.copy(tgt).add(off);
    camera.lookAt(tgt);
  }
  for (const m of movers) m.update(simT);
  pipeline.render(scene, camera);
  hudT += dt;
  if (hudT > 0.25) {
    hudT = 0;
    const s = lumina.stats;
    for (const [k, v] of Object.entries(s.gpu)) demo.stat(`gpu.${k}`, Number(v.toFixed(3)));
    const total = Object.values(s.gpu).reduce((a, b) => a + b, 0);
    demo.stat('gpu.lumina', Number(total.toFixed(3)));
    demo.stat('volume', s.volumeReady ? `${s.cascadesValid} cascades` : 'building…');
    demo.stat('voxelise ms', Number(s.workerMs.toFixed(1)));
    demo.stat('upload ms', Number(s.uploadMs.toFixed(2)));
    demo.stat('jobs', s.queuedJobs);
    demo.stat('tris', s.triangles);
  }
});
