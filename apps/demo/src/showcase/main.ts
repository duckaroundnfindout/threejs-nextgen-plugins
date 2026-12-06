import { Color, DirectionalLight, HemisphereLight } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';
import { createDemo } from '../shared/demo';
import { buildWorld } from './scene';

const q = new URLSearchParams(location.search);
const flag = (k: string, d = true) => (q.has(k) ? q.get(k) !== '0' : d);

const demo = createDemo({ title: 'Midnight Meet', subtitle: 'All plugins, one scene.', far: 600 });
const { scene, camera, renderer, gui } = demo;
if (q.get('ui') === '0') document.body.classList.add('ng-noui');
scene.background = new Color(0x020308);
const hemi = new HemisphereLight(0x1a2440, 0x0a0806, 0.5); scene.add(hemi);
const moon = new DirectionalLight(0x8fa8ff, 0.35); moon.position.set(-30, 60, 20); scene.add(moon);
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
lumina.sun = moon;
lumina.enabled = flag('lumina');
(window as any).lumina = lumina; (window as any).pipeline = pipeline;
if (q.get('view')) lumina.debugView = q.get('view') as any;

const state = { practicalLights: !lumina.enabled || flag('practical', true) };
const applyLights = () => { for (const l of world.practicalLights) l.visible = state.practicalLights; };
applyLights();

const fL = gui.addFolder('Lumina');
fL.add(lumina, 'enabled').name('enabled (A/B)');
fL.add(lumina, 'quality', ['low', 'medium', 'high', 'ultra']);
fL.add(lumina, 'debugView', ['none', 'ao', 'gi', 'reflections', 'shadows', 'df', 'radiance']);
fL.add(lumina.gi, 'enabled').name('GI'); fL.add(lumina.reflections, 'enabled').name('reflections'); fL.add(lumina.ao, 'enabled').name('AO');
gui.add(state, 'practicalLights').onChange(applyLights);
gui.add(pipeline, 'exposure', 0.2, 4);

demo.start(() => {
  pipeline.render(scene, camera);
  const g = (lumina as any).stats?.gpu; if (g?.lumina !== undefined) demo.stat('lumina ms', Number(g.lumina.toFixed?.(2) ?? g.lumina));
});
