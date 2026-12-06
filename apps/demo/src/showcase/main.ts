import { Color } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';
import { Atmos } from '@threejs-nextgen/atmos';
import { Lens } from '@threejs-nextgen/lens';
import { Patina } from '@threejs-nextgen/patina';
import { createDemo } from '../shared/demo';
import { buildWorld } from './scene';
import { createCrowd } from './crowd';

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

const world = await buildWorld(scene);
Object.assign(window as any, { world, camera, controls: demo.controls, scene });

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: 1 });
const lumina = await Lumina.create(pipeline, { quality: (q.get('quality') as any) ?? 'high' });
lumina.enabled = flag('lumina');
const atmos = await Atmos.create(pipeline, scene, { quality: (q.get('quality') as any) ?? 'high', preset: (q.get('preset') as any) ?? 'rainyNight' });
lumina.sun = atmos.sunLight;
if (!flag('atmos')) for (const k of Object.keys(atmos.features) as (keyof typeof atmos.features)[]) if (k !== 'sky' && k !== 'environment' && k !== 'moon' && k !== 'stars') (atmos.features as any)[k] = false;
atmos.weather.rain = 0.3; atmos.rainSystem.opacity = 0.14; atmos.rainSystem.streak = 1 / 110;
atmos.fog.density *= 0.45; atmos.exposureBias = -0.6;
(window as any).atmos = atmos;
const lens = flag('lens') ? Lens.install(pipeline, { quality: (q.get('upscale') as any) ?? 'quality' }) : null;
if (lens) { lens.film.vignette = 0.25; (window as any).lens = lens; }
(window as any).lumina = lumina; (window as any).pipeline = pipeline;
if (q.get('view')) lumina.debugView = q.get('view') as any;

const state = { practicalLights: !lumina.enabled || flag('practical', true) };
const applyLights = () => { for (const l of world.practicalLights) l.visible = state.practicalLights; };
applyLights();

// Patina: procedural weathered surfaces, road-marking decals and car shaders
if (flag('patina')) {
  const patina = pipeline.addEffect(new Patina());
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
    o.material = made.get(o.material.name);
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

demo.start((dt) => {
  meet.horde.update(dt, camera);
  demo.stat('spectators', meet.count);
  pipeline.render(scene, camera);
  const g = (lumina as any).stats?.gpu; if (g?.lumina !== undefined) demo.stat('lumina ms', Number(g.lumina.toFixed?.(2) ?? g.lumina));
});
