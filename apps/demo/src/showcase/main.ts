import { Color } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';
import { Atmos } from '@threejs-nextgen/atmos';
import { Lens } from '@threejs-nextgen/lens';
import { Patina } from '@threejs-nextgen/patina';
import { createDemo } from '../shared/demo';
import { buildWorld } from './scene';
import { createCrowd } from './crowd';
import { createShowcaseUI, type PluginEntry } from '../shared/showcase-ui';

const q = new URLSearchParams(location.search);
const flag = (k: string, d = true) => (q.has(k) ? q.get(k) !== '0' : d);

const demo = createDemo({ title: 'Midnight Meet', subtitle: 'All plugins, one scene.', far: 600 });
const { scene, camera, renderer, gui } = demo;
if (q.get('ui') === '0') document.body.classList.add('ng-noui');
scene.background = new Color(0x020308);
camera.position.set(4.5, 1.9, 22.5); demo.controls.target.set(0, 0.9, 10);
const cams: Record<string, [number[], number[]]> = {
  hero: [[4.5, 1.9, 22.5], [0, 0.9, 10]], low: [[3.6, 0.45, 15.2], [0, 0.7, 11]], canopy: [[-9, 2.2, 2.5], [0, 1.2, -8]], wide: [[-22, 9, 30], [0, 1, 4]],
};
const cam = cams[q.get('cam') ?? 'hero'] ?? cams.hero;
camera.position.fromArray(cam[0]); demo.controls.target.fromArray(cam[1]);
if (q.get('pos')) camera.position.fromArray(q.get('pos')!.split(',').map(Number));
if (q.get('tgt')) demo.controls.target.fromArray(q.get('tgt')!.split(',').map(Number));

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
atmos.weather.rain = 0.3; atmos.rainSystem.opacity = 0.14; atmos.rainSystem.streak = 1 / 110;
atmos.fog.density *= 0.45; atmos.exposureBias = -0.6;
(window as any).atmos = atmos;
const lens = flag('lens') ? Lens.install(pipeline, { quality: (q.get('upscale') as any) ?? 'ultraQuality' }) : null;
if (lens) { lens.film.vignette = 0.25; lens.taa.sharpness = 0.6; (window as any).lens = lens; }
(window as any).lumina = lumina; (window as any).pipeline = pipeline;
if (q.get('view')) lumina.debugView = q.get('view') as any;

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
  for (const car of world.cars) patina.upgrade(car.root, {
    CarPaint: { kind: 'carPaint', color: '#' + car.paint.color.getHexString(), flakes: 0.6, orangePeel: 0.4 },
    CarRubber: 'rubber', CarRim: 'brushed', CarChrome: 'chrome', CarTrim: 'trim',
  });
}

const crowdState = { count: Number(q.get('crowd') ?? 36) };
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
const shotNames: Record<string, string> = { Hero: 'hero', Low: 'low', Forecourt: 'canopy', Wide: 'wide' };
cams.low = [[3.6, 1.0, 16.4], [0, 0.7, 11.2]];
let tween: { t: number; p0: number[]; t0: number[]; p1: number[]; t1: number[] } | null = null;
const viewNames: Record<string, string> = { Final: 'none', 'Bounce light': 'gi', Occlusion: 'ao', Reflections: 'reflections', Lights: 'lights' };
const ui = createShowcaseUI({
  plugins,
  shots: Object.keys(shotNames),
  onShot: (n) => { const c = cams[shotNames[n]]; tween = { t: 0, p0: camera.position.toArray(), t0: demo.controls.target.toArray(), p1: c[0], t1: c[1] }; },
  onTour: (on) => { demo.controls.autoRotate = on; demo.controls.autoRotateSpeed = 0.6; if (on) demo.controls.target.set(0, 0.8, 11.2); },
  views: Object.keys(viewNames),
  onView: (n) => { lumina.debugView = viewNames[n] as any; },
  onAdvanced: (show) => (show ? gui.show() : gui.hide()),
  perf: () => { const st = (window as any).__stats ?? {}; return { fps: st.fps ?? 0, ms: st.fps ? 1000 / st.fps : 0, res: lens?.stats.internal || `${renderer.domElement.width}x${renderer.domElement.height}`, tris: st.triangles ?? 0 }; },
});

demo.start((dt) => {
  if (tween) {
    tween.t = Math.min(1, tween.t + dt / 1.4);
    const e = tween.t * tween.t * (3 - 2 * tween.t);
    for (let i = 0; i < 3; i++) { camera.position.setComponent(i, tween.p0[i] + (tween.p1[i] - tween.p0[i]) * e); demo.controls.target.setComponent(i, tween.t0[i] + (tween.t1[i] - tween.t0[i]) * e); }
    if (tween.t >= 1) tween = null;
  }
  ui.update(dt);
  meet.horde.update(dt, camera);
  demo.stat('spectators', meet.count);
  pipeline.render(scene, camera);
  const g = (lumina as any).stats?.gpu; if (g?.lumina !== undefined) demo.stat('lumina ms', Number(g.lumina.toFixed?.(2) ?? g.lumina));
});
