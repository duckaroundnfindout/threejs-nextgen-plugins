/**
 * Highland: an alpine valley at golden hour. Verdant (terrain, grass, forests, lake) lit by
 * Lumina, under Atmos sky/clouds/fog, through Lens.
 * URL: ui=0 quality=potato|low|medium|high cam=meadow|shore|lake|valley|peaks pos=x,y,z tgt=x,y,z
 *      time=17.3 wind=0.35 seed=7 tour=1 lumina=0 atmos=0 clouds=0 lens=0 grass=0 trees=0 shadows=0
 *      auto=1 (pipeline.autoQuality, fps=60 target)
 */
import { Color } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina } from '@threejs-nextgen/lumina';
import { Atmos } from '@threejs-nextgen/atmos';
import { Lens } from '@threejs-nextgen/lens';
import { Verdant, ALPINE_SPECIES, type Quality, type SpeciesOptions } from '@threejs-nextgen/verdant';
import { createDemo } from '../shared/demo';
import { createShowcaseUI, type PluginEntry } from '../shared/showcase-ui';

const q = new URLSearchParams(location.search);
const flag = (k: string, d = true) => (q.has(k) ? q.get(k) !== '0' : d);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);
const quality = (['potato', 'low', 'medium', 'high'].includes(q.get('quality') ?? '') ? q.get('quality') : 'high') as Quality;

const demo = createDemo({ title: 'Highland', subtitle: 'Verdant terrain and vegetation', near: 0.25, far: 14000, fov: 50 });
const { scene, camera, renderer, gui } = demo;
if (q.get('ui') === '0') document.body.classList.add('ng-noui');
scene.background = new Color(0x8fa6c0);

const WATER = 100;
const species: SpeciesOptions[] = ALPINE_SPECIES.map((s) => ({ ...s }));

demo.loading('Starting lighting and sky…');
const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx' });
const lq = quality === 'potato' ? 'low' : quality === 'low' ? 'low' : quality === 'medium' ? 'medium' : 'high';
const lumina = await Lumina.create(pipeline, { quality: lq });
lumina.enabled = flag('lumina');
const atmos = await Atmos.create(pipeline, scene, { quality: lq, preset: 'goldenHour', environmentMode: quality === 'potato' ? 'sky' : 'scene' });
lumina.sun = atmos.sunLight;
atmos.northOffset = 63; // sun sets down the valley axis
atmos.timeOfDay = num('time', 17.3);
// mountain-scale haze: thin layer anchored at the valley floor
atmos.fog.height = 100; atmos.fog.density = 0.0001; atmos.fog.haze = 0.2;
atmos.clouds.coverage = 0.3;
atmos.exposureBias = 0.25;
if (!flag('atmos')) for (const k of ['clouds', 'cloudShadows', 'aerial', 'fog', 'shafts'] as const) atmos.features[k] = false;

const verdant = await Verdant.create(pipeline, scene, {
  quality,
  seed: num('seed', 7),
  size: 4096,
  water: WATER,
  terrain: {
    height: 1100, featureScale: 2400, ridges: 0.6, warp: 0.45, erosion: 1, erosionStrength: 2, thermal: 10,
    edgeRise: 400, edgeWidth: 500, baseHeight: 150, detail: 2,
    valleys: [{ width: 1100, floor: 0.18, points: [[-1800, 1500, 190], [-900, 600, 128], [-350, 250, 86], [250, -250, 90], [900, -900, 118], [1700, -1800, 210]] }],
  },
  rules: { snowLine: 790, snowBlend: 60, rockSlope: 0.3, treeLine: 520, alpineRange: 320 },
  species,
  onProgress: (m) => demo.loading(m),
});
const wind = num('wind', -1);
if (wind >= 0) verdant.wind.strength = wind;
Object.assign(window as any, { verdant, atmos, lumina, pipeline, camera, controls: demo.controls, scene });

const lens = flag('lens') ? Lens.install(pipeline, { quality: quality === 'potato' ? 'performance' : quality === 'low' ? 'balanced' : 'quality' }) : null;
if (lens) { lens.film.vignette = 0.22; (window as any).lens = lens; }
if (verdant.grass) verdant.grass.settings.enabled = flag('grass');
if (verdant.forest) verdant.forest.enabled = flag('trees');
if (!flag('shadows')) verdant.shadows.horizonEnabled = verdant.shadows.vegetationEnabled = false;
if (!flag('clouds')) atmos.clouds.coverage = 0;

// ---- cameras ---------------------------------------------------------------------------------
const ground = (x: number, z: number) => Math.max(verdant.heightAt(x, z), WATER);
/** [x, z, height above ground] for the eye and the target */
type Key = [number, number, number];
const place = (k: Key) => [k[0], ground(k[0], k[1]) + k[2], k[1]];
const cams: Record<string, [Key, Key]> = {
  meadow: [[-900, 700, 3], [200, -300, 100]],
  shore: [[-640, 420, 1.5], [400, -500, 130]],
  lake: [[-500, 250, 1.6], [400, -500, 120]],
  valley: [[-1700, 1650, 120], [300, -300, 0]],
  peaks: [[-300, -200, 300], [800, -1200, 300]],
};
const shotNames: Record<string, string> = { Meadow: 'meadow', Shore: 'shore', Lake: 'lake', Valley: 'valley', Peaks: 'peaks' };
const pick = cams[q.get('cam') ?? 'meadow'] ?? cams.meadow;
camera.position.fromArray(place(pick[0])); demo.controls.target.fromArray(place(pick[1]));
if (q.get('pos')) camera.position.fromArray(q.get('pos')!.split(',').map(Number));
if (q.get('tgt')) demo.controls.target.fromArray(q.get('tgt')!.split(',').map(Number));
demo.controls.maxDistance = 9000;

// Fly-through: closed Catmull-Rom loop over the valley, ~90 s, eye kept above the ground.
const tourKeys: Array<[Key, Key]> = [
  [[-1700, 1650, 140], [300, -300, 0]], [[-1250, 1150, 45], [-200, 100, 30]], [[-900, 700, 4], [200, -300, 100]],
  [[-640, 420, 2.5], [400, -500, 130]], [[-200, 120, 10], [600, -600, 120]], [[350, -300, 40], [1000, -900, 150]],
  [[700, -250, 220], [-300, -200, 300]], [[-200, -300, 330], [800, -1200, 300]], [[-1100, 300, 380], [-1700, 1650, 150]],
];
const tourPts = tourKeys.map(([e, t]) => [place(e), place(t)]);
const cr = (a: number, b: number, c: number, d: number, t: number) => 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t * t * t);
const tourAt = (u: number, k: 0 | 1, out: number[]) => {
  const n = tourPts.length, f = (((u % 1) + 1) % 1) * n, i = Math.floor(f), t = f - i;
  for (let j = 0; j < 3; j++) out[j] = cr(tourPts[(i + n - 1) % n][k][j], tourPts[i][k][j], tourPts[(i + 1) % n][k][j], tourPts[(i + 2) % n][k][j], t);
  return out;
};
const tour = { on: q.get('tour') === '1', t: 0 };
let tween: { t: number; p0: number[]; t0: number[]; p1: number[]; t1: number[] } | null = null;

// ---- GUI (advanced) ----------------------------------------------------------------------------
const fV = gui.addFolder('Verdant');
fV.add(verdant, 'enabled');
fV.add(verdant.wind, 'strength', 0, 1).name('wind');
fV.add(verdant.wind, 'direction', 0, 360).name('wind dir');
fV.add(verdant.wind, 'gustiness', 0, 1);
if (verdant.grass) {
  fV.add(verdant.grass.settings, 'enabled').name('grass');
  fV.add(verdant.grass.settings, 'density', 0.1, 2);
  fV.add(verdant.grass.settings, 'radius', 5, 120);
  fV.add(verdant.grass.settings, 'height', 0.1, 1.2);
  fV.add(verdant.grass.settings, 'flowers', 0, 0.3);
}
if (verdant.forest) { fV.add(verdant.forest, 'enabled').name('forest'); fV.add(verdant.forest, 'impostors'); }
fV.add(verdant.shadows, 'horizonEnabled').name('terrain shadows');
fV.add(verdant.shadows, 'vegetationEnabled').name('tree shadows');
fV.add(verdant.rules, 'snowLine', 300, 1400);
fV.add(verdant.rules, 'rockSlope', 0.1, 0.6);
fV.add(verdant, 'waterLevel', 60, 160);
const fA = gui.addFolder('Atmos');
fA.add(atmos, 'timeOfDay', 0, 24).listen();
fA.add(atmos.clouds, 'coverage', 0, 1);
fA.add(atmos.fog, 'density', 0, 0.002);
fA.add(atmos, 'exposureBias', -3, 3);
const fL = gui.addFolder('Lumina');
fL.add(lumina, 'enabled');
gui.hide();

// ---- showcase UI -------------------------------------------------------------------------------
const atmosKeys = ['clouds', 'cloudShadows', 'aerial', 'fog', 'shafts'] as const;
let atmosOn = flag('atmos');
const shadowsOn = () => verdant.shadows.horizonEnabled || verdant.shadows.vegetationEnabled;
const plugins: PluginEntry[] = [
  ...(verdant.grass ? [{ id: 'grass', name: 'Verdant grass', color: '#9be26b', tagline: 'Instanced blades with wind, bending and distance thinning',
    get: () => verdant.grass!.settings.enabled, set: (on: boolean) => { verdant.grass!.settings.enabled = on; },
    readout: () => `${Math.round(verdant.stats.grassBlades / 1000)} k blades` } as PluginEntry] : []),
  ...(verdant.forest ? [{ id: 'forest', name: 'Verdant forest', color: '#5fd08a', tagline: 'WASM scatter, mesh LODs and runtime impostors',
    get: () => verdant.forest!.enabled, set: (on: boolean) => { verdant.forest!.enabled = on; },
    readout: () => `${verdant.stats.trees} mesh · ${Math.round(verdant.stats.impostors / 1000)} k far` } as PluginEntry] : []),
  { id: 'shadows', name: 'Verdant shadows', color: '#e2c36b', tagline: 'Terrain horizon map and tree shadow map',
    get: shadowsOn, set: (on) => { verdant.shadows.horizonEnabled = verdant.shadows.vegetationEnabled = on; },
    readout: () => (shadowsOn() ? `${verdant.shadows.stats.shadowMs.toFixed(2)} ms CPU` : 'off') },
  { id: 'lumina', name: 'Lumina', color: '#ffd36b', tagline: 'Bounce light, soft shadows and reflections',
    get: () => lumina.enabled, set: (on) => { lumina.enabled = on; } },
  { id: 'atmos', name: 'Atmos', color: '#6bc8ff', tagline: 'Sky, clouds, aerial perspective and fog',
    get: () => atmosOn, set: (on) => { atmosOn = on; for (const k of atmosKeys) atmos.features[k] = on; },
    readout: () => `${atmos.timeOfDay.toFixed(1)} h` },
  ...(lens ? [{ id: 'lens', name: 'Lens', color: '#c49bff', tagline: 'Temporal anti-aliasing and upscaling',
    get: () => lens.enabled, set: (on: boolean) => { lens.enabled = on; },
    readout: () => `${Math.round(lens.stats.renderScale * 100)}% res` } as PluginEntry] : []),
];
const viewNames: Record<string, string> = { Final: 'none', 'Bounce light': 'gi', Occlusion: 'ao', Reflections: 'reflections' };
const ui = createShowcaseUI({
  title: 'Highland',
  subtitle: 'An alpine valley grown in WebAssembly. Switch plugins off to see what each one does.',
  plugins,
  shots: Object.keys(shotNames),
  onShot: (n) => {
    tour.on = false;
    const c = cams[shotNames[n]];
    tween = { t: 0, p0: camera.position.toArray(), t0: demo.controls.target.toArray(), p1: place(c[0]), t1: place(c[1]) };
  },
  onTour: (on) => { tour.on = on; tween = null; if (on) tour.t = 0; },
  views: Object.keys(viewNames),
  onView: (n) => { lumina.debugView = viewNames[n] as any; },
  onAdvanced: (show) => (show ? gui.show() : gui.hide()),
  perf: () => {
    const st = (window as any).__stats ?? {};
    return { fps: st.fps ?? 0, ms: st.fps ? 1000 / st.fps : 0, res: lens?.stats.internal || `${renderer.domElement.width}x${renderer.domElement.height}`, tris: st.triangles ?? 0 };
  },
});

// time-of-day and wind pills, added to the showcase's right-hand column
let timeTarget = atmos.timeOfDay;
const pills = (label: string, items: Array<[string, () => void]>, initial: number) => {
  const right = document.querySelector('.mm-right');
  if (!right) return;
  const g = document.createElement('div'); g.className = 'mm-group mm-glass';
  const l = document.createElement('label'); l.textContent = label; g.appendChild(l);
  const btns = items.map(([name, fn], i) => {
    const b = document.createElement('button'); b.className = 'mm-pill' + (i === initial ? ' on' : ''); b.textContent = name;
    b.onclick = () => { btns.forEach((x) => x.classList.toggle('on', x === b)); fn(); };
    g.appendChild(b); return b;
  });
  right.insertBefore(g, right.lastElementChild);
};
const times: Array<[string, number]> = [['Afternoon', 15.5], ['Golden', 17.3], ['Sunset', 18.3], ['Dusk', 19.0]];
pills('Time', times.map(([n, t]) => [n, () => { timeTarget = t; }]), times.findIndex(([, t]) => Math.abs(t - atmos.timeOfDay) < 0.05));
const winds: Array<[string, number, number]> = [['Calm', 0.06, 0.2], ['Breeze', 0.35, 0.6], ['Gusty', 0.8, 0.9]];
pills('Wind', winds.map(([n, s, g]) => [n, () => { verdant.wind.strength = s; verdant.wind.gustiness = g; }]), winds.findIndex(([, s]) => Math.abs(s - verdant.wind.strength) < 0.01));

// quality tier at runtime: every QualityScalable (Verdant, Lumina, Atmos, Lens) follows the pipeline
const tiers: Array<[string, Quality]> = [['Potato', 'potato'], ['Low', 'low'], ['Medium', 'medium'], ['High', 'high']];
pills('Quality', tiers.map(([n, t]) => [n, () => { pipeline.autoQuality(false); pipeline.setQualityTier(t); }]), tiers.findIndex(([, t]) => t === quality));
if (q.get('auto') === '1') pipeline.autoQuality({ targetFps: num('fps', 60) });

const tmpA = [0, 0, 0], tmpB = [0, 0, 0];
demo.start((dt) => {
  // ease time-of-day changes so the sun sweeps rather than jumps
  if (Math.abs(timeTarget - atmos.timeOfDay) > 1e-3) atmos.timeOfDay += Math.sign(timeTarget - atmos.timeOfDay) * Math.min(Math.abs(timeTarget - atmos.timeOfDay), dt * 0.8);
  if (tween) {
    tween.t = Math.min(1, tween.t + dt / 2);
    const e = tween.t * tween.t * (3 - 2 * tween.t);
    for (let i = 0; i < 3; i++) {
      camera.position.setComponent(i, tween.p0[i] + (tween.p1[i] - tween.p0[i]) * e);
      demo.controls.target.setComponent(i, tween.t0[i] + (tween.t1[i] - tween.t0[i]) * e);
    }
    if (tween.t >= 1) tween = null;
  }
  if (tour.on) {
    tour.t += dt / 90;
    camera.position.fromArray(tourAt(tour.t, 0, tmpA)); demo.controls.target.fromArray(tourAt(tour.t, 1, tmpB));
    camera.position.y = Math.max(camera.position.y, ground(camera.position.x, camera.position.z) + 1.5);
  }
  ui.update(dt);
  verdant.update(camera, dt);
  pipeline.render(scene, camera);
  const s = verdant.stats;
  demo.stat('patches', s.terrainPatches);
  demo.stat('blades', s.grassBlades);
  demo.stat('trees', s.trees);
  demo.stat('impostors', s.impostors);
  demo.stat('vdTris', Math.round(s.triangles));
  demo.stat('vdCpuMs', Number(s.updateMs.toFixed(2)));
});
(window as any).__verdantReady = true;
