import { PCFShadowMap } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Atmos, PRESETS, type AtmosPresetName, type AtmosQuality } from '@threejs-nextgen/atmos';
import { createDemo } from '../shared/demo';
import { buildScene } from './scene';
import { loadCars } from '../shared/cars';

const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);

const demo = createDemo({ title: 'Atmos', subtitle: 'sky · clouds · fog · rain · wet surfaces', far: 20000, near: 0.1 });
const { renderer, scene, camera, controls, gui } = demo;
renderer.shadowMap.enabled = q.get('shadows') !== '0';
renderer.shadowMap.type = PCFShadowMap;

const pipeline = new NextGenPipeline(renderer, { toneMapping: (q.get('tone') as 'agx' | 'aces' | 'neutral') ?? 'agx' });
demo.loading('Loading cars…');
const set = buildScene(scene, await loadCars());

const atmos = await Atmos.create(pipeline, scene, {
  quality: (q.get('quality') as AtmosQuality) ?? 'high',
  preset: (q.get('preset') as AtmosPresetName) ?? 'clearNoon',
  environmentMode: q.get('envmode') === 'sky' ? 'sky' : 'scene',
});
const sun = atmos.sunLight;
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
const sc = sun.shadow.camera;
sc.left = -45; sc.right = 45; sc.top = 45; sc.bottom = -45; sc.near = 1; sc.far = 300;
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.03;
atmos.lightDistance = 120;

// URL overrides
if (q.has('time')) atmos.timeOfDay = num('time', 12);
if (q.has('clouds')) { const c = num('clouds', 0.5); if (c === 0) atmos.features.clouds = false; else atmos.clouds.coverage = c; }
if (q.has('rain')) atmos.weather.rain = num('rain', 0);
if (q.has('wet')) atmos.weather.wetness = num('wet', 0);
if (q.has('puddles')) atmos.weather.puddles = num('puddles', 0.6);
if (q.has('ripples')) atmos.state.ripples = num('ripples', 1);
if (q.has('fog')) atmos.fog.density = num('fog', 0.002);
if (q.has('speed')) atmos.timeSpeed = num('speed', 0);
if (q.has('moon')) atmos.moonPhase = num('moon', 0.36);
for (const f of (q.get('off') ?? '').split(',').filter(Boolean)) {
  if (f in atmos.features) (atmos.features as Record<string, boolean>)[f] = false;
  if (f === 'bloom' && atmos.bloom) atmos.bloom.enabled = false;
  if (f === 'atmos') { for (const e of pipeline.effects) e.enabled = false; }
}

// camera presets
const cams: Record<string, [number, number, number, number, number, number]> = {
  default: [-14, 2.6, 16, 6, 3, -8],
  plaza: [-6, 1.7, 9, 10, 1.2, -4],
  up: [0, 1.6, 10, 6, 40, -30],
  horizon: [0, 3, 20, -120, 30, -400],
  roof: [14.5, 1.4, 9.5, 6, 0.4, 1.5],
  wet: [-4, 1.5, 6, 6, 0, -6],
  street: [-12, 1.6, 4, 12, 3, -16],
  high: [-60, 60, 80, 0, 0, -10],
  open: [-2, 2.2, -2, 60, 14, 120],
  sky: [0, 1.6, 0, 40, 25, 100],
  under: [9.5, 1.5, 3.8, -8, 2.2, 14],
};
const camKey = q.get('cam') ?? 'default';
const setCam = (k: string) => {
  const c = cams[k] ?? cams.default;
  camera.position.set(c[0], c[1], c[2]);
  controls.target.set(c[3], c[4], c[5]);
  controls.update();
};
setCam(camKey);

// --- GUI ---
const params = {
  preset: (q.get('preset') as AtmosPresetName) ?? 'clearNoon',
  blend: 4,
  quality: atmos.quality,
  camera: camKey,
  bloom: atmos.bloom?.enabled ?? false,
  bloomStrength: atmos.bloom?.strength ?? 0.04,
  fogGlow: atmos.bloom?.fogGlow ?? 0.35,
  pipeline: true,
};
const fTime = gui.addFolder('Time');
fTime.add(atmos.state, 'timeOfDay', 0, 24, 0.01).name('time of day').listen();
fTime.add(atmos, 'timeSpeed', -2, 2, 0.01).name('auto advance (h/s)');
fTime.add(atmos, 'moonPhase', 0, 1, 0.01).name('moon phase');
fTime.add(atmos, 'latitude', -70, 70, 1);
fTime.add(atmos, 'dayOfYear', 1, 365, 1);
const fPreset = gui.addFolder('Presets');
fPreset.add(params, 'preset', Object.keys(PRESETS)).onChange((v: AtmosPresetName) => atmos.applyPreset(v, params.blend));
fPreset.add(params, 'blend', 0, 20, 0.5).name('blend seconds');
fPreset.add(params, 'quality', ['low', 'medium', 'high', 'ultra']).onChange((v: AtmosQuality) => { atmos.quality = v; });
fPreset.add(params, 'camera', Object.keys(cams)).onChange(setCam);
const fCloud = gui.addFolder('Clouds');
fCloud.add(atmos.state, 'cloudCoverage', 0, 1, 0.01).name('coverage').listen();
fCloud.add(atmos.state, 'cloudDensity', 0.1, 3, 0.01).name('density').listen();
fCloud.add(atmos.state, 'cloudType', 0, 1, 0.01).name('stratus→cumulus').listen();
fCloud.add(atmos.state, 'cloudBase', 300, 4000, 10).name('base (m)').listen();
fCloud.add(atmos.state, 'cloudThickness', 300, 5000, 10).name('thickness (m)').listen();
fCloud.add(atmos.state, 'windSpeed', 0, 60, 0.5).name('wind (m/s)').listen();
fCloud.add(atmos.state, 'windDirection', -180, 180, 1).name('wind dir').listen();
const fWeather = gui.addFolder('Rain & wet');
fWeather.add(atmos.state, 'rain', 0, 1, 0.01).listen();
fWeather.add(atmos.state, 'wetness', 0, 1, 0.01).listen();
fWeather.add(atmos.state, 'puddles', 0, 1, 0.01).listen();
fWeather.add(atmos.state, 'ripples', 0, 1, 0.01).listen();
fWeather.add(atmos.state, 'lightning', 0, 1, 0.01).listen();
const fFog = gui.addFolder('Fog & sky');
fFog.add(atmos.state, 'fogDensity', 0, 0.05, 0.0005).name('fog density').listen();
fFog.add(atmos.state, 'fogFalloff', 0.002, 0.3, 0.001).name('fog falloff').listen();
fFog.add(atmos.state, 'haze', 0.2, 8, 0.05).listen();
fFog.add(atmos.state, 'cityGlow', 0, 3, 0.01).name('city glow').listen();
fFog.add(atmos.state, 'starBrightness', 0, 3, 0.01).name('stars').listen();
fFog.add(atmos.composite, 'shaftStrength', 0, 1, 0.01).name('shaft strength');
fFog.add(atmos, 'exposureBias', -4, 4, 0.1).name('exposure EV');
fFog.add(atmos, 'autoExposure');
const fBloom = gui.addFolder('Bloom');
fBloom.add(params, 'bloom').onChange((v: boolean) => { if (atmos.bloom) atmos.bloom.enabled = v; });
fBloom.add(params, 'bloomStrength', 0, 0.2, 0.005).onChange((v: number) => { if (atmos.bloom) atmos.bloom.strength = v; });
fBloom.add(params, 'fogGlow', 0, 1, 0.01).onChange((v: number) => { if (atmos.bloom) atmos.bloom.fogGlow = v; });
const fFeat = gui.addFolder('Features');
for (const k of Object.keys(atmos.features)) fFeat.add(atmos.features, k as keyof typeof atmos.features);
fFeat.add(params, 'pipeline').name('pipeline (all)').onChange((v: boolean) => { pipeline.enabled = v; });
fFeat.close();

(window as unknown as { atmos: Atmos; camera: typeof camera; controls: typeof controls; setCam: typeof setCam }).atmos = atmos;
Object.assign(window, { camera, controls, setCam, pipeline });

demo.start((dt) => {
  atmos.update(dt);
  // drive the demo's practical lights from the sky darkness
  const night = atmos.nightFactor;
  set.setNight(Math.max(night, atmos.state.cloudCoverage > 0.9 && atmos.state.rain > 0.5 ? 0.6 : 0));
  pipeline.render(scene, camera);
  const info = atmos.info;
  for (const k in info) demo.stat(k, info[k]);
});
