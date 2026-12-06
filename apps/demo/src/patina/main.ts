/**
 * Patina demo: a street corner built only from boxes, every surface procedural (no textures, no UVs).
 * URL: ?kind=brick&wear=0.6&decals=0&tiling=0&night=1&cam=near&bench=1
 */
import {
  BoxGeometry,
  CylinderGeometry,
  DirectionalLight,
  Group,
  HemisphereLight,
  Mesh,
  MeshStandardMaterial,
  OrthographicCamera,
  PCFShadowMap,
  PlaneGeometry,
  PMREMGenerator,
  PointLight,
  Scene,
  SphereGeometry,
  WebGLRenderTarget,
  HalfFloatType,
} from 'three';
import type { BufferGeometry, Material } from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { NextGenPipeline } from '@threejs-nextgen/core';
// NOTE: relative import until apps/demo/package.json gains "@threejs-nextgen/patina": "workspace:*"
import { Patina, KINDS, type SurfaceKind, type Surface } from '@threejs-nextgen/patina';
import { createDemo } from '../shared/demo';

const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);

const demo = createDemo({ title: 'Patina', subtitle: 'procedural weathered PBR · zero UVs · zero textures downloaded', near: 0.05, far: 500 });
const { renderer, scene, camera, controls, gui } = demo;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFShadowMap;
const pmrem = new PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.35;

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx' });
const patina = pipeline.addEffect(new Patina({ resolution: num('res', 1024) }));

// ---------------- scene ----------------
const add = (g: BufferGeometry, m: Material, x: number, y: number, z: number, parent: Scene | Group = scene) => {
  const mesh = new Mesh(g, m);
  mesh.position.set(x, y, z);
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
};
const opts = { wear: num('wear', 0.5), stochastic: q.get('tiling') !== '0', decals: q.get('decals') !== '0' };

const asphalt = patina.surface('asphalt', { projection: 'top', ...opts });
const ground = add(new PlaneGeometry(80, 80), asphalt, 0, 0, 0);
ground.rotation.x = -Math.PI / 2;
ground.castShadow = false;
// sidewalk (z -9..-3), kerb, buildings at z = -9
add(new BoxGeometry(60, 0.15, 6), patina.surface('concrete', opts), 0, 0.075, -6);
add(new BoxGeometry(60, 0.16, 0.3), patina.surface('kerb', opts), 0, 0.08, -2.9);
add(new BoxGeometry(14, 9, 1), patina.surface('brick', opts), -6, 4.5, -9.6);
add(new BoxGeometry(10, 7, 1), patina.surface('plaster', opts), 6, 3.5, -9.6);
const shed = add(new BoxGeometry(1, 3.4, 8), patina.surface('corrugated', { ...opts, color: '#6b7f86' }), 11.5, 1.85, -5);
shed.rotation.y = 0;
add(new BoxGeometry(1.8, 1.3, 1.1), patina.surface('paintedMetal', { ...opts, color: '#2f5d3a' }), 2.5, 0.8, -7.8);
add(new BoxGeometry(0.9, 0.08, 0.9), patina.surface('rust', opts), -1, 0.19, -4.6);

// gallery pedestal: the material picker drives this one
let pickKind = (q.get('kind') as SurfaceKind) ?? 'brick';
const pick = new Map<SurfaceKind, ReturnType<typeof patina.surface>>();
const pickMat = (k: SurfaceKind) => {
  let m = pick.get(k);
  if (!m) { m = patina.surface(k, opts); pick.set(k, m); }
  return m;
};
const pedestal = add(new BoxGeometry(2, 2, 2), pickMat(pickKind), -3, 1.15, -6.2);
const ball = add(new SphereGeometry(0.7, 64, 32), pickMat(pickKind), -0.6, 0.85, -6.2);

// a "car" made of named materials, upgraded by name like a GLB would be
const car = new Group();
const named = (name: string) => new MeshStandardMaterial({ name, color: 0x888888 });
add(new BoxGeometry(4.2, 0.7, 1.8), named('CarPaint'), 0, 0.75, 0, car);
add(new BoxGeometry(2.3, 0.6, 1.6), named('CarGlass'), -0.2, 1.4, 0, car);
add(new BoxGeometry(4.3, 0.12, 1.86), named('CarTrim'), 0, 0.45, 0, car);
add(new BoxGeometry(0.06, 0.12, 1.2), named('CarChrome'), 2.12, 0.8, 0, car);
for (const [x, z] of [[1.35, 0.85], [-1.35, 0.85], [1.35, -0.85], [-1.35, -0.85]]) {
  const t = add(new CylinderGeometry(0.36, 0.36, 0.24, 40), named('CarRubber'), x, 0.36, z, car);
  t.rotation.x = Math.PI / 2;
  const r = add(new CylinderGeometry(0.22, 0.22, 0.25, 32), named('CarRim'), x, 0.36, z, car);
  r.rotation.x = Math.PI / 2;
}
car.position.set(3, 0, -1.4);
scene.add(car);
patina.upgrade(car, {
  CarPaint: { kind: 'carPaint', color: '#8a1420' },
  CarGlass: 'glass',
  CarRubber: 'rubber',
  CarRim: 'brushed',
  CarChrome: 'chrome',
  CarTrim: 'trim',
});
const neon = patina.hero(new MeshStandardMaterial(), 'neon', { color: '#ff2a7a', intensity: 8 });
add(new CylinderGeometry(0.05, 0.05, 3, 16), neon, 6, 5, -9.05).rotation.z = Math.PI / 2;

// decals: road markings, manhole, oil, cracks, puddle, graffiti, poster
for (let x = -36; x < 36; x += 6) patina.decals.add({ type: 'line', position: [x, 0, 2], size: [3, 0.15], rotation: 0 });
patina.decals.add({ type: 'line', position: [0, 0, -2.4], size: [70, 0.12], color: '#d8b020' });
patina.decals.add({ type: 'arrow', position: [-8, 0, 4.5], size: [1.4, 4], rotation: Math.PI / 2 });
patina.decals.add({ type: 'giveWay', position: [-14, 0, 1], size: [3, 1.4], rotation: Math.PI / 2 });
patina.decals.add({ type: 'manhole', position: [-4, 0, 0.5], size: [0.9, 0.9] });
patina.decals.add({ type: 'drain', position: [-10, 0, -2.6], size: [0.9, 0.45] });
patina.decals.add({ type: 'oil', position: [2.8, 0, -1.2], size: [2.2, 1.6] });
patina.decals.add({ type: 'tyre', position: [-6, 0, 2.5], size: [6, 1.6], rotation: 0.15 });
patina.decals.add({ type: 'crackLong', position: [6, 0, 5], size: [8, 1.5], rotation: 0.4 });
patina.decals.add({ type: 'puddle', position: [-1.5, 0, 3.5], size: [3.5, 2.4] });
patina.decals.add({ type: 'graffiti', position: [-8, 1.6, -9.1], normal: [0, 0, 1], size: [4, 2] });
patina.decals.add({ type: 'poster', position: [4, 1.8, -9.1], normal: [0, 0, 1], size: [1.2, 1.7] });
patina.decals.add({ type: 'streak', position: [8, 4, -9.1], normal: [0, 0, 1], size: [1.5, 6] });
patina.decals.add({ type: 'stain', position: [-3, 0.15, -5], size: [2, 2] });

// weathering volume from the static scene (car excluded: it moves)
car.traverse((o) => { o.userData.patinaIgnore = true; });
const tW = performance.now();
patina.bakeWeathering(scene, { voxel: 0.15 }).then(() => demo.stat('weathering bake', `${(performance.now() - tW).toFixed(0)} ms`)).catch((e) => console.error(e));

// lights
const sun = new DirectionalLight(0xfff1dd, 3.2);
sun.position.set(-12, 18, 10);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -25, right: 25, top: 25, bottom: -25, near: 1, far: 80 });
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.03;
scene.add(sun);
const hemi = new HemisphereLight(0xbcd2ff, 0x3a3530, 0.6);
scene.add(hemi);
const lamps = [new PointLight(0xffb070, 0, 18, 1.6), new PointLight(0xffb070, 0, 18, 1.6)];
lamps[0].position.set(-5, 4.5, -3.5);
lamps[1].position.set(7, 4.5, -3.5);
for (const l of lamps) scene.add(l);

const setNight = (n: boolean) => {
  sun.intensity = n ? 0.05 : 3.2;
  hemi.intensity = n ? 0.04 : 0.6;
  scene.environmentIntensity = n ? 0.04 : 0.35;
  for (const l of lamps) l.intensity = n ? 40 : 0;
  scene.background = null;
  renderer.setClearColor(n ? 0x05070c : 0x9fb6cc);
};

// ---------------- cameras ----------------
const cams: Record<string, [number, number, number, number, number, number]> = {
  default: [-9, 3.2, 9, 1, 1, -5],
  near: [-1.5, 1.4, -1.6, -3, 0.8, -7.5],
  ground: [-2, 1.2, 6, 2, 0, -2],
  far: [-30, 10, 30, 0, 0, -5],
  car: [6.5, 1.3, 2.2, 3, 0.8, -1.4],
};
const setCam = (k: string) => {
  const c = cams[k] ?? cams.default;
  camera.position.set(c[0], c[1], c[2]);
  controls.target.set(c[3], c[4], c[5]);
  controls.update();
};
setCam(q.get('cam') ?? 'default');
setNight(q.get('night') === '1');

// ---------------- GUI ----------------
const params = { kind: pickKind, wear: opts.wear, decals: opts.decals, tiling: opts.stochastic, night: q.get('night') === '1', camera: q.get('cam') ?? 'default', rain: num('rain', 0), wet: num('wet', 0) };
gui.add(params, 'kind', Object.keys(KINDS)).name('material').onChange((k: SurfaceKind) => {
  pickKind = k;
  pedestal.material = ball.material = pickMat(k);
  pickMat(k).patina.set({ wear: params.wear });
});
gui.add(params, 'wear', 0, 1, 0.01).onChange((w: number) => patina.setWear(w));
gui.add(params, 'decals').onChange((v: boolean) => { patina.decals.enabled = v; });
gui.add(params, 'tiling').name('non-tiling (hex)').onChange((v: boolean) => { for (const s of patina.surfaces) s.set({ stochastic: v }); });
gui.add(params, 'night').name('night').onChange(setNight);
gui.add(params, 'camera', Object.keys(cams)).onChange(setCam);
gui.add(params, 'rain', 0, 1, 0.01).name('rain (glass)');
gui.add(params, 'wet', 0, 1, 0.01).name('wetness');
if (!opts.decals) patina.decals.enabled = false;

// ---------------- GPU timing: full-screen 1080p surface, Patina vs plain ----------------
const gl = renderer.getContext() as WebGL2RenderingContext;
const ext = gl.getExtension('EXT_disjoint_timer_query_webgl2') as { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null;
const bench = q.get('bench') === '1';
const rt = new WebGLRenderTarget(1920, 1080, { type: HalfFloatType, depthBuffer: true });
const bScene = new Scene();
bScene.environment = scene.environment;
const bCam = new OrthographicCamera(-9.6, 9.6, 5.4, -5.4, 0.1, 50);
bCam.position.set(-2, 10, 0);
bCam.lookAt(-2, 0, 0);
const bPlane = new Mesh<PlaneGeometry, Material>(new PlaneGeometry(19.2, 10.8), asphalt);
bPlane.rotation.x = -Math.PI / 2;
bPlane.position.set(-2, 0, 0);
bScene.add(bPlane, sun.clone(), hemi.clone());
const plain = new MeshStandardMaterial({ color: 0x444444, roughness: 0.8 });
const benchMats: Record<string, Material> = { plain, asphalt, brick: pickMat('brick') };
type Q = { q: WebGLQuery; name: string };
const pending: Q[] = [];
const ema: Record<string, number> = {};
const timed = (name: string, mat: Material) => {
  if (!ext) return;
  bPlane.material = mat;
  const qq = gl.createQuery()!;
  gl.beginQuery(ext.TIME_ELAPSED_EXT, qq);
  renderer.setRenderTarget(rt);
  renderer.render(bScene, bCam);
  renderer.setRenderTarget(null);
  gl.endQuery(ext.TIME_ELAPSED_EXT);
  pending.push({ q: qq, name });
};
const pollTimers = () => {
  if (!ext) return;
  const disjoint = gl.getParameter(ext.GPU_DISJOINT_EXT);
  while (pending.length && gl.getQueryParameter(pending[0].q, gl.QUERY_RESULT_AVAILABLE)) {
    const p = pending.shift()!;
    const ms = Number(gl.getQueryParameter(p.q, gl.QUERY_RESULT)) / 1e6;
    gl.deleteQuery(p.q);
    if (!disjoint) ema[p.name] = ema[p.name] === undefined ? ms : ema[p.name] * 0.95 + ms * 0.05;
  }
};

Object.assign(window, { patina, camera, controls, setCam, pipeline, scene });

let frame = 0;
demo.start(() => {
  // standalone weather inputs for the glass demo (Atmos would publish these via ctx.shared)
  patina.rain = params.rain;
  patina.wetness = params.wet;
  pipeline.render(scene, camera);
  frame++;
  if (bench && frame > 30) {
    for (const k in benchMats) timed(k, benchMats[k]);
    pollTimers();
    if (frame % 30 === 0) {
      for (const k in ema) demo.stat(`gpu ${k} 1080p`, `${ema[k].toFixed(3)} ms`);
      if (ema.plain !== undefined && ema.asphalt !== undefined) demo.stat('patina asphalt cost', `${(ema.asphalt - ema.plain).toFixed(3)} ms`);
      if (ema.plain !== undefined && ema.brick !== undefined) demo.stat('patina brick cost', `${(ema.brick - ema.plain).toFixed(3)} ms`);
    }
  }
  if (frame % 60 === 0) {
    demo.stat('materials baked', patina.stats.materials);
    demo.stat('last bake', `${patina.stats.lastBakeMs.toFixed(0)} ms`);
    demo.stat('noise3d', `${patina.stats.noiseMs.toFixed(0)} ms`);
    demo.stat('decals', patina.decals.count);
    demo.stat('timer query', ext ? 'yes' : 'unavailable');
  }
});
