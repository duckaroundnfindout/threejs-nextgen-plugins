import { Box3, Color, Matrix4 } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';
import { Atmos } from '@threejs-nextgen/atmos';
import { Lens, createLookLut } from '@threejs-nextgen/lens';
import { Patina } from '@threejs-nextgen/patina';
import { createDemo } from '../shared/demo';
import { buildWorld } from './scene';
import { createCrowd } from './crowd';
import { createShowcaseUI, type PluginEntry } from '../shared/showcase-ui';

const q = new URLSearchParams(location.search);
const flag = (k: string, d = true) => (q.has(k) ? q.get(k) !== '0' : d);

const demo = createDemo({ title: 'Midnight Meet', subtitle: 'All plugins, one scene.', far: 600, fov: 40 });
const { scene, camera, renderer, gui } = demo;
if (q.get('ui') === '0') document.body.classList.add('ng-noui');
scene.background = new Color(0x020308);
/** Camera shots: [position, target, vertical fov, depth of field [focus u, v, f-stop] or 0]. */
type Shot = [number[], number[], number, [number, number, number] | 0];
const cams: Record<string, Shot> = {
  hero: [[-1.7, 0.95, 16.4], [1.1, 0.8, 10.2], 36, [0.6, 0.45, 2.8]],
  low: [[2.2, 0.32, 15.6], [-0.2, 0.75, 10.2], 42, [0.5, 0.42, 2.0]],
  canopy: [[-10.5, 1.7, 1.2], [1.5, 1.6, -8.5], 44, [0.6, 0.5, 4]],
  street: [[9.5, 2.1, 31.5], [-1, 1.7, 9], 34, [0.55, 0.45, 5.6]],
  shop: [[-5.2, 1.55, -13.2], [3, 1.3, 8], 46, [0.5, 0.4, 4]],
  wide: [[-22, 9, 30], [0, 1, 4], 45, 0],
};
let pendingDof: Shot[3] = 0;
const applyDof = (d: Shot[3]) => {
  pendingDof = d;
  if (!lensRef) return;
  lensRef.dof.enabled = !!d && flag('dof');
  if (d) { lensRef.dof.autofocus = true; lensRef.dof.focusPoint.set(d[0], d[1]); lensRef.dof.fStop = d[2]; }
};
let lensRef: Lens | null = null;
const setCam = (c: Shot) => { camera.position.fromArray(c[0]); demo.controls.target.fromArray(c[1]); camera.fov = c[2]; camera.updateProjectionMatrix(); applyDof(c[3]); };
setCam(cams[q.get('cam') ?? 'hero'] ?? cams.hero);
if (q.get('pos')) camera.position.fromArray(q.get('pos')!.split(',').map(Number));
if (q.get('tgt')) demo.controls.target.fromArray(q.get('tgt')!.split(',').map(Number));
if (q.get('fov')) { camera.fov = Number(q.get('fov')); camera.updateProjectionMatrix(); }

demo.loading('Loading cars and building the lot…');
const world = await buildWorld(scene);
Object.assign(window as any, { world, camera, controls: demo.controls, scene });

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: 1 });
demo.loading('Starting lighting and weather…');
const lumina = await Lumina.create(pipeline, { quality: (q.get('quality') as any) ?? 'high' });
lumina.enabled = flag('lumina');
const atmos = await Atmos.create(pipeline, scene, { quality: (q.get('quality') as any) ?? 'high', preset: (q.get('preset') as any) ?? 'rainyNight' });
lumina.sun = atmos.sunLight;
if (!flag('atmos')) for (const k of Object.keys(atmos.features) as (keyof typeof atmos.features)[]) if (k !== 'sky' && k !== 'environment' && k !== 'moon' && k !== 'stars') (atmos.features as any)[k] = false;
atmos.weather.rain = 0.45; atmos.rainSystem.opacity = 0.15; atmos.rainSystem.streak = 1 / 45; atmos.rainSystem.dropWidth = 0.0022;
atmos.fog.density *= 0.8; atmos.exposureBias = -0.6;
if (atmos.bloom) atmos.bloom.strength = 0.055;
(window as any).atmos = atmos;
const lens = flag('lens') ? Lens.install(pipeline, { quality: (q.get('upscale') as any) ?? 'ultraQuality' }) : null;
if (lens && flag('grade')) {
  // cinematic finish: gentle teal/orange split, a whisper of anamorphic streak on the brightest lamps, grain
  lens.grading.lut = createLookLut('tealOrange'); lens.grading.lutIntensity = 0.35;
  lens.film.streak = 0.12; lens.film.grain = 0.035; lens.film.chromaticAberration = 0.12;
}
if (lens) { lens.film.vignette = 0.3; lens.taa.sharpness = 0.6; (window as any).lens = lens; lensRef = lens; applyDof(pendingDof); }
(window as any).lumina = lumina; (window as any).pipeline = pipeline;
if (q.get('view')) lumina.debugView = q.get('view') as any;

// Headlights: the car lamp meshes only glow, so lit cars get explicit Lumina spot lights parented to the car.
const headlights: any[] = [];
{
  const inv = new Matrix4(), box = new Box3(), tmp = new Box3();
  for (const car of flag('heads') ? world.lit : []) {
    car.root.updateMatrixWorld(true); inv.copy(car.root.matrixWorld).invert(); box.makeEmpty();
    car.root.traverse((o: any) => {
      if (!o.isMesh || Array.isArray(o.material) || o.material.name !== 'CarHeadlight') return;
      o.geometry.computeBoundingBox(); tmp.copy(o.geometry.boundingBox).applyMatrix4(new Matrix4().multiplyMatrices(inv, o.matrixWorld)); box.union(tmp);
    });
    if (box.isEmpty()) { box.setFromObject(car.root).applyMatrix4(inv); box.min.y = box.max.y = 0.7; box.min.z *= 0.7; box.max.z *= 0.7; }
    const y = (box.min.y + box.max.y) / 2, dz = box.max.z - box.min.z;
    for (const z of [box.min.z + dz * 0.12, box.max.z - dz * 0.12]) {
      headlights.push(lumina.lights.add({ type: 'spot', parent: car.root, position: [box.max.x + 0.05, y, z], direction: [1, -0.05, z * 0.04],
        color: 0xeef2ff, intensity: 320, angle: 0.5, penumbra: 0.55, radius: 0.05, range: 26, castShadow: false }));
    }
  }
}

const state = { practicalLights: !lumina.enabled || flag('practical', true) };
const applyLights = () => { for (const l of world.practicalLights) l.visible = state.practicalLights; };
applyLights();

// Patina: procedural weathered surfaces, road-marking decals and car shaders
const patinaSwaps: Array<[any, any, any]> = [];
let patinaRef: Patina | null = null;
if (flag('patina')) {
  const patina = pipeline.addEffect(new Patina()); patinaRef = patina;
  (window as any).patina = patina;
  const kinds: Record<string, [string, any]> = {
    lot: ['asphalt', { projection: 'top', wear: 0.65 }], asphalt: ['asphalt', { projection: 'top', wear: 0.8 }],
    brick: ['brick', { wear: 0.55 }], concrete: ['concrete', { wear: 0.6 }], kerb: ['kerb', { wear: 0.5 }], plaster: ['plaster', { wear: 0.4 }],
    pavers: ['pavers', { wear: 0.5 }], tiles: ['tiles', { wear: 0.25 }], planks: ['planks', { wear: 0.7 }],
    paintedMetal: ['paintedMetal', { wear: 0.1, color: '#e4e5e7' }],
    paintGreen: ['paintedMetal', { wear: 0.8, color: '#1f4a35' }], paintYellow: ['paintedMetal', { wear: 0.6, color: '#d9a514' }],
  };
  const made = new Map<string, any>();
  scene.traverse((o: any) => {
    const k = o.isMesh && !Array.isArray(o.material) ? kinds[o.material.name] : undefined;
    if (!k) return;
    if (!made.has(o.material.name)) made.set(o.material.name, patina.surface(k[0] as any, k[1]));
    const pm = made.get(o.material.name); patinaSwaps.push([o, o.material, pm]); o.material = pm;
  });
  const line = (x: number, z: number, len: number, w: number, rot = 0, color = '#d4d2c6') => patina.decals.add({ type: 'line', position: [x, 0, z], size: [len, w], rotation: rot, color });
  for (let i = -5; i <= 5; i++) { line(i * 3.2 - 1.6, 6, 5.6, 0.12, Math.PI / 2); line(i * 3.2 - 1.6, 17, 5.6, 0.12, Math.PI / 2); }
  line(0, 3.2, 35.2, 0.12); line(0, 19.8, 35.2, 0.12);
  line(0, -1.4, 22, 0.16, 0, '#d6aa28'); line(0, 0.6, 22, 0.16, 0, '#d6aa28');
  for (const [x, z, s] of [[-3, 13, 1.6], [7, 9.5, 1.2], [-9, 20.5, 1.4], [2, 22, 1.1]] as const) patina.decals.add({ type: 'oil', position: [x, 0, z], size: s });
  for (const [x, z] of [[-14, 12], [14, 12]] as const) patina.decals.add({ type: 'drain', position: [x, 0, z], size: 0.8 });
  patina.decals.add({ type: 'manhole', position: [5, 0, 14.5], size: 0.9 });
  for (const [x, z, r] of [[-5, 12, 0.3], [3, 16, -0.2], [9, 12.5, 0.9]] as const) patina.decals.add({ type: 'crack', position: [x, 0, z], size: [4, 1.2], rotation: r });
  for (const root of world.props.roots) patina.upgrade(root, { chrome: 'chrome', brushed: 'brushed', rubber: 'rubber', trim: 'trim' });
  for (const car of world.cars) patina.upgrade(car.root, {
    CarPaint: { kind: 'carPaint', color: '#' + car.paint.color.getHexString(), flakes: 0.6, orangePeel: 0.4 },
    CarRubber: 'rubber', CarRim: 'brushed', CarChrome: 'chrome', CarTrim: 'trim',
  });
}

const crowdState = { count: Number(q.get('crowd') ?? 30) };
demo.loading('Gathering the crowd…');
const meet = await createCrowd(scene, renderer, world, crowdState.count);
(window as any).meet = meet;
const fH = gui.addFolder('Horde');
fH.add(crowdState, 'count', 0, 6000, 10).name('spectators').onChange((n: number) => meet.setCount(n));
fH.add(meet.crowd, 'simulate');

const fL = gui.addFolder('Lumina');
fL.add(lumina, 'enabled').name('enabled (A/B)');
fL.add(lumina, 'quality', ['low', 'medium', 'high', 'ultra']);
fL.add(lumina, 'debugView', ['none', 'ao', 'gi', 'reflections', 'shadows', 'df', 'radiance']);
fL.add(lumina.gi, 'enabled').name('GI'); fL.add(lumina.reflections, 'enabled').name('reflections'); fL.add(lumina.ao, 'enabled').name('AO');
const fA = gui.addFolder('Atmos');
for (const k of ['rain', 'wetness', 'clouds', 'fog', 'shafts', 'bloom'] as const) if (k in atmos.features) fA.add(atmos.features as any, k);
fA.add(atmos.weather, 'rain', 0, 1).name('rain amount'); fA.add(atmos.weather, 'wetness', 0, 1).name('wetness amount'); fA.add(atmos.weather, 'puddles', 0, 1);
fA.add(atmos, 'timeOfDay', 0, 24);
if (lens) {
  const fN = gui.addFolder('Lens');
  fN.add(lens, 'enabled'); fN.add(lens.dof, 'enabled').name('depth of field'); fN.add(lens.motionBlur, 'enabled').name('motion blur');
}
gui.add(state, 'practicalLights').onChange(applyLights);
fA.add(atmos, 'exposureBias', -3, 3);

gui.hide();

// ---- showcase UI: plugin dock, compare, shots, views ---------------------------------------------
const atmosKeys = ['clouds', 'cloudShadows', 'aerial', 'fog', 'shafts', 'rain', 'splashes', 'wetness'] as const;
let atmosOn = flag('atmos'), patinaOn = !!patinaRef;
const plugins: PluginEntry[] = [
  { id: 'lumina', name: 'Lumina', color: '#ffd36b', tagline: 'Bounce light, soft shadows, reflections, many lights',
    get: () => lumina.enabled, set: (on) => { lumina.enabled = on; },
    readout: () => { const g = (lumina as any).stats?.gpu?.lumina; return g !== undefined ? `${Number(g).toFixed(1)} ms GPU` : 'on'; } },
  { id: 'atmos', name: 'Atmos', color: '#6bc8ff', tagline: 'Rain, puddles, wet surfaces, fog and bloom',
    get: () => atmosOn, set: (on) => { atmosOn = on; for (const k of atmosKeys) atmos.features[k] = on; if (atmos.bloom) atmos.bloom.enabled = on; },
    readout: () => `rain ${Math.round(atmos.weather.rain * 100)}%` },
  ...(lens ? [{ id: 'lens', name: 'Lens', color: '#c49bff', tagline: 'Anti-aliasing and upscaling from fewer pixels',
    get: () => lens.enabled, set: (on: boolean) => { lens.enabled = on; },
    readout: () => `${Math.round(lens.stats.renderScale * 100)}% res` } as PluginEntry] : []),
  ...(patinaRef ? [{ id: 'patina', name: 'Patina', color: '#ff9d6b', tagline: 'Procedural asphalt, brick and concrete, road decals',
    get: () => patinaOn, set: (on: boolean) => { patinaOn = on; for (const [o, a, b] of patinaSwaps) o.material = on ? b : a; patinaRef!.decals.enabled = on; },
    readout: () => `${patinaSwaps.length} surfaces` } as PluginEntry] : []),
  { id: 'horde', name: 'Horde', color: '#7dffb0', tagline: 'Animated spectators simulated in WebAssembly',
    get: () => meet.crowd.object3d.visible, set: (on) => { meet.crowd.object3d.visible = on; },
    readout: () => `${meet.count} agents` },
];
const shotNames: Record<string, string> = { Hero: 'hero', Puddle: 'low', Forecourt: 'canopy', Street: 'street', Shop: 'shop', Wide: 'wide' };
let tween: { t: number; p0: number[]; t0: number[]; f0: number; c: Shot } | null = null;
// Slow cinematic tour: a closed Catmull-Rom path through hand-placed keys, ~70 s per loop.
const tourKeys: Array<[number[], number[]]> = [
  [[4.6, 1.15, 17.4], [-0.3, 0.8, 9.6]], [[9.5, 0.9, 12.5], [0, 0.8, 9.5]], [[11, 2.6, 2.5], [0, 1.4, -6]],
  [[4.5, 2.0, 1.8], [-4, 1.4, -9]], [[-7.5, 1.8, 0.8], [2, 1.5, -10]], [[-11.5, 2.2, 8], [0, 1, 10]],
  [[-8, 4.5, 21], [0, 1, 8]], [[-1, 1.0, 19.5], [0.2, 0.8, 10]],
];
const tour = { on: false, t: 0 };
const cr = (a: number, b: number, c: number, d: number, t: number) => 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t * t * t);
const tourAt = (u: number, k: 0 | 1, out: number[]) => {
  const n = tourKeys.length, f = ((u % 1) + 1) % 1 * n, i = Math.floor(f), t = f - i;
  for (let j = 0; j < 3; j++) out[j] = cr(tourKeys[(i + n - 1) % n][k][j], tourKeys[i][k][j], tourKeys[(i + 1) % n][k][j], tourKeys[(i + 2) % n][k][j], t);
  return out;
};
const viewNames: Record<string, string> = { Final: 'none', 'Bounce light': 'gi', Occlusion: 'ao', Reflections: 'reflections', Lights: 'lights' };
const ui = createShowcaseUI({
  plugins,
  shots: Object.keys(shotNames),
  onShot: (n) => { tour.on = false; applyDof(cams[shotNames[n]][3]); tween = { t: 0, p0: camera.position.toArray(), t0: demo.controls.target.toArray(), f0: camera.fov, c: cams[shotNames[n]] }; },
  onTour: (on) => { tour.on = on; tween = null; if (on) { tour.t = 0; applyDof([0.5, 0.5, 4]); lens?.reset(); } },
  views: Object.keys(viewNames),
  onView: (n) => { lumina.debugView = viewNames[n] as any; },
  onAdvanced: (show) => (show ? gui.show() : gui.hide()),
  perf: () => { const st = (window as any).__stats ?? {}; return { fps: st.fps ?? 0, ms: st.fps ? 1000 / st.fps : 0, res: lens?.stats.internal || `${renderer.domElement.width}x${renderer.domElement.height}`, tris: st.triangles ?? 0 }; },
});

const tmpA = [0, 0, 0], tmpB = [0, 0, 0];
if (q.get('tour') === '1') { tour.on = true; tour.t = Number(q.get('tourt') ?? 0); applyDof([0.5, 0.5, 4]); }
demo.start((dt) => {
  if (tween) {
    tween.t = Math.min(1, tween.t + dt / 1.4);
    const e = tween.t * tween.t * (3 - 2 * tween.t), c = tween.c;
    for (let i = 0; i < 3; i++) { camera.position.setComponent(i, tween.p0[i] + (c[0][i] - tween.p0[i]) * e); demo.controls.target.setComponent(i, tween.t0[i] + (c[1][i] - tween.t0[i]) * e); }
    camera.fov = tween.f0 + (c[2] - tween.f0) * e; camera.updateProjectionMatrix();
    if (tween.t >= 1) tween = null;
  }
  if (tour.on) {
    tour.t += dt / 70;
    camera.position.fromArray(tourAt(tour.t, 0, tmpA)); demo.controls.target.fromArray(tourAt(tour.t, 1, tmpB));
    if (camera.fov !== 40) { camera.fov = 40; camera.updateProjectionMatrix(); }
  }
  ui.update(dt);
  meet.horde.update(dt, camera);
  demo.stat('spectators', meet.count);
  pipeline.render(scene, camera);
  const g = (lumina as any).stats?.gpu; if (g?.lumina !== undefined) demo.stat('lumina ms', Number(g.lumina.toFixed?.(2) ?? g.lumina));
});
