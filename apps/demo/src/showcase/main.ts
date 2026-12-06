import { Color } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';
import { Atmos } from '@threejs-nextgen/atmos';
import { Lens } from '@threejs-nextgen/lens';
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
atmos.weather.rain = 0.3; atmos.rainSystem.opacity = 0.22; atmos.rainSystem.streak = 1 / 70;
atmos.fog.density *= 0.45; atmos.exposureBias = -0.6;
(window as any).atmos = atmos;
const lens = flag('lens') ? Lens.install(pipeline, { quality: (q.get('upscale') as any) ?? 'quality' }) : null;
if (lens) { lens.film.vignette = 0.25; (window as any).lens = lens; }
(window as any).lumina = lumina; (window as any).pipeline = pipeline;
if (q.get('view')) lumina.debugView = q.get('view') as any;

const state = { practicalLights: !lumina.enabled || flag('practical', true) };
const applyLights = () => { for (const l of world.practicalLights) l.visible = state.practicalLights; };
applyLights();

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
