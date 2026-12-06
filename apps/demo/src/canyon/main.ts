/**
 * Canyon Run: a playable desert canyon drive at golden hour, built to show the plugins in daylight.
 *
 *  Strata  hundreds of millions of source triangles of cliffs, arches, boulders, hoodoos and mesas
 *  Lumina  soft sun shadows, red-rock bounce light, AO, reflections on wet asphalt, water and paint
 *  Atmos   physical sky, volumetric clouds, aerial perspective, sun shafts, time of day, storms
 *  Patina  asphalt with lane lines / cracks / patches, gravel and rock surfaces without UVs
 *  Lens    temporal upscaling, speed-scaled motion blur, depth of field, colour grading
 *
 * URL: quality=low|medium|high  ui=0  drive=0 (attract mode: autopilot + cinematic cameras)
 *      cam=chase|orbit|flyover|free|cinematic  pos=x,y,z  tgt=x,y,z  s=<metres along the road>
 *      time=<hours>  preset=goldenHour|clearNoon|dusk|clearNight|storm  car=<name>  paint=<0..9>
 *      strata=0 lumina=0 atmos=0 patina=0 lens=0  view=gi|ao|reflections|lod|clusters  touch=1  mute=1
 */
import { Box3, Color, Vector3, type Mesh, type Material, type MeshStandardMaterial } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { Lumina, type OccluderHandle } from '@threejs-nextgen/lumina';
import { Atmos, type AtmosPresetName } from '@threejs-nextgen/atmos';
import { Lens, createLookLut } from '@threejs-nextgen/lens';
import { Patina } from '@threejs-nextgen/patina';
import { Strata, type StrataDebugMode } from '@threejs-nextgen/strata';
import { createDemo } from '../shared/demo';
import { createShowcaseUI, type PluginEntry } from '../shared/showcase-ui';
import { loadCars, CAR_PAINTS, type Car } from '../shared/cars';
import { Track, SHOULDER } from './track';
import { buildWorld } from './world';
import { buildRocks } from './rocks';
import { Vehicle, autopilot, DT, type Controls } from './vehicle';
import { CameraRig, CAM_MODES, type CamMode } from './camera';
import { Input } from './input';
import { Dust, Skids, CarAudio } from './fx';
import { createHud } from './hud';

const q = new URLSearchParams(location.search);
const flag = (k: string, d = true) => (q.has(k) ? q.get(k) !== '0' : d);
const vec = (k: string) => q.get(k)?.split(',').map(Number) as [number, number, number] | undefined;
type Quality = 'low' | 'medium' | 'high';
const quality: Quality = (['low', 'medium', 'high'] as const).find((x) => x === q.get('quality')) ?? 'high';
const Q = {
  low: { detail: 0.5, pixelError: 3, budget: 2_000_000, lumina: 'low', atmos: 'low', lens: 'performance' },
  medium: { detail: 0.75, pixelError: 2, budget: 4_000_000, lumina: 'medium', atmos: 'medium', lens: 'balanced' },
  high: { detail: 1, pixelError: 1.5, budget: 6_000_000, lumina: 'high', atmos: 'high', lens: 'quality' },
}[quality];
const fmt = (n: number) => (n >= 1e9 ? (n / 1e9).toFixed(2) + ' B' : n >= 1e6 ? (n / 1e6).toFixed(1) + ' M' : n >= 1e3 ? (n / 1e3).toFixed(0) + ' k' : String(Math.round(n)));

const demo = createDemo({ title: 'Canyon Run', subtitle: 'Drive a desert canyon at golden hour.', fov: 56, near: 0.1, far: 9000 });
const { scene, camera, renderer, gui, controls } = demo;
if (q.get('ui') === '0') document.body.classList.add('ng-noui');
gui.hide();

// ------------------------------------------------------------------------------------------ world
demo.loading('Laying out the canyon…');
await new Promise((r) => setTimeout(r, 0));
const track = new Track();
const L = track.length;
{
  // the river crosses under the road on an open-valley stretch
  let best = -1e9, bs = L * 0.25;
  for (let s = 300; s < L - 300; s += 10) {
    if (Math.abs(s - L * 0.62) < 160) continue;
    const { p, out } = track.frame(s);
    const v = 1 - track.narrows(p.x + out.x * 60, p.z + out.z * 60);
    const score = v * 2 - Math.abs(track.curvature(s)) * 150 - Math.abs(track.curvature(s - 200)) * 60;
    if (score > best) { best = score; bs = s; }
  }
  track.buildRiver(bs);
}
// rock builds run in workers while the main thread lays out the terrain and road
const strata = await Strata.create({ workers: Math.max(2, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)) });
strata.pixelError = Number(q.get('error') ?? Q.pixelError);
strata.triangleBudget = Number(q.get('budget') ?? Q.budget);
strata.shadowErrorScale = 3;
const rocksP = buildRocks(strata, track, { detail: Number(q.get('detail') ?? Q.detail), onProgress: (m) => demo.loading(m) });
const carsP = loadCars();
const world = buildWorld(track, { detail: Q.detail });
scene.add(world.group);
demo.loading('Building virtualized rock…');

// ------------------------------------------------------------------------------------------ plugins
const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: 1 });
const lumina = await Lumina.create(pipeline, { quality: Q.lumina as 'high', voxelSize: quality === 'high' ? 0.3 : 0.45 } as never);
lumina.enabled = flag('lumina');
// Lumina traces sun shadows through its distance field, so Strata's shadow-map cut is only needed without it
const syncShadows = () => { strata.shadows = !lumina.enabled || q.get('shadows') === '1'; };
syncShadows();
const presetName = (q.get('preset') as AtmosPresetName) ?? 'goldenHour';
const atmos = await Atmos.create(pipeline, scene, { quality: Q.atmos as 'high', preset: presetName });
lumina.sun = atmos.sunLight;
strata.shadowLight = atmos.sunLight;
// a low sun raking across the canyon at about 40 degrees to the main straights: one wall lit, the
// other throwing long shadows over the road, and the sun in frame on the southbound leg
if (q.has('time')) atmos.timeOfDay = Number(q.get('time')); else if (presetName === 'goldenHour') atmos.timeOfDay = 18.5;
atmos.northOffset = Number(q.get('north') ?? 150);
atmos.exposureBias = Number(q.get('ev') ?? 0.35);
lumina.gi.intensity = Number(q.get('gi') ?? 1.6);
// the car's analytic occluders: long low-sun shadows, a wide soft contact shadow
lumina.occluders.shadows.sunLength = 12; lumina.occluders.ao.distance = 1.3;
const lens = flag('lens') ? Lens.install(pipeline, { quality: (q.get('upscale') as 'quality') ?? (Q.lens as 'quality') }) : null;
if (lens) {
  lens.film.vignette = 0.28; lens.film.grain = 0.04; lens.taa.sharpness = 0.55;
  lens.grading.lut = createLookLut('tealOrange'); lens.grading.lutIntensity = 0.45;
  // warm highlights, cool lifted shadows, deeper blacks: golden-hour punch through AgX
  lens.grading.contrast = 1.14; lens.grading.saturation = 1.12; lens.grading.temperature = 0.06;
  lens.grading.lift.set(-0.012, -0.008, 0.004); lens.grading.gain.set(1.04, 1.0, 0.95);
  lens.motionBlur.enabled = true; lens.dof.enabled = true; lens.dof.autofocus = false; lens.dof.fStop = 4;
}
let patina: Patina | null = null;
if (flag('patina')) patina = pipeline.addEffect(new Patina());

demo.loading('Building virtualized rock and loading cars…');
const [rocks, lib] = await Promise.all([rocksP, carsP]);
scene.add(rocks.group);

// Patina: surfaces, decals, rock micro-detail (kept as swaps so the dock can turn it off)
const swaps: Array<[Mesh, Material, Material]> = [];
if (patina) {
  for (const [mesh, kind, o] of world.patinaTargets) {
    // patch a clone of the original so the dock can swap back; keeps vertex colours (ground)
    const m = (mesh.material as MeshStandardMaterial).clone();
    if (!m.vertexColors) m.color.set(0xffffff);
    patina.apply(m, kind as 'asphalt', o as never);
    swaps.push([mesh, mesh.material as Material, m]); mesh.material = m;
  }
  const rockP = rocks.material.clone();
  patina.apply(rockP, 'concrete', { projection: 'triplanar', color: '#ffffff', scale: 2.2, wear: 0.35, normalStrength: 1.4 } as never);
  for (const m of rocks.meshes) { swaps.push([m, rocks.material, rockP]); m.material = rockP; }
  for (const d of world.decals) patina.decals.add(d as never);
}

// ------------------------------------------------------------------------------------------ cars
const carName = lib.names.includes(q.get('car') ?? '') ? q.get('car')! : lib.names.includes('jdm') ? 'jdm' : lib.names[0];
let paintIdx = Number(q.get('paint') ?? 4);
const upgradeCar = (car: Car) => patina?.upgrade(car.root, {
  CarPaint: { kind: 'carPaint', color: '#' + car.paint.color.getHexString(), flakes: 0.6, orangePeel: 0.35 },
  CarRubber: 'rubber', CarRim: 'brushed', CarChrome: 'chrome', CarTrim: 'trim',
} as never);
// parked at the scenic pull-off
{
  const ps = world.pulloff.s;
  [[-7, 1, 0.45], [6, 6, -0.35]].forEach(([ds, paint, ang], i) => {
    const c = lib.make(i + 1, { paint, lights: false });
    const { p, t, out } = track.frame(ps + ds);
    const o = SHOULDER + 3.6;
    c.root.position.set(p.x + out.x * o, -0.02, p.z + out.z * o);
    c.root.rotation.y = Math.atan2(-t.z, t.x) + ang;
    upgradeCar(c);
    scene.add(c.root);
  });
}
let hero!: Car;
let vehicle!: Vehicle;
const heads: Array<{ intensity: number; visible: boolean }> = [];
const occ: OccluderHandle[] = [];
let tail: MeshStandardMaterial[] = [];
const makeHero = (name: string, paint: number) => {
  const prev = vehicle;
  if (hero) { scene.remove(hero.root); for (const h of heads.splice(0)) lumina.lights.remove(h as never); for (const o of occ.splice(0)) lumina.occluders.remove(o); }
  hero = lib.make(name, { paint });
  // the moving car is not voxelised (luminaDynamic stamps a hard-edged box into the AO); instead
  // two rounded capsules along the body and a cabin sphere give a soft contact shadow + sun shadow
  hero.root.traverse((o) => { if ((o as Mesh).isMesh) o.userData.luminaIgnore = true; });
  {
    hero.root.updateMatrixWorld(true);
    const b = new Box3().setFromObject(hero.root), sz = b.getSize(new Vector3()), c = b.getCenter(new Vector3());
    const hl = sz.x / 2, hw = sz.z / 2, r = Math.min(hw * 0.62, sz.y * 0.36);
    const y = b.min.y + Math.max(r, sz.y * 0.4);
    for (const zs of [-1, 1]) occ.push(lumina.occluders.add({ type: 'capsule', parent: hero.root, position: [c.x - hl + r * 1.1, y, c.z + zs * (hw - r * 0.95)], end: [c.x + hl - r * 1.1, y, c.z + zs * (hw - r * 0.95)], radius: r }));
    occ.push(lumina.occluders.add({ type: 'capsule', parent: hero.root, position: [c.x - hl * 0.35, b.min.y + sz.y * 0.68, c.z], end: [c.x + hl * 0.15, b.min.y + sz.y * 0.68, c.z], radius: Math.min(hw * 0.7, sz.y * 0.3) }));
  }
  upgradeCar(hero);
  scene.add(hero.root);
  atmos.probeHidden.push(hero.root);
  tail = hero.emissive.filter((m) => m.name === 'CarTaillight');
  for (const m of tail) m.userData.base = m.emissiveIntensity;
  for (const z of [-0.62, 0.62]) {
    heads.push(lumina.lights.add({ type: 'spot', parent: hero.root, position: [2.05, 0.68, z], direction: [1, -0.07, z * 0.04], angle: 0.5, penumbra: 0.45, intensity: 0, radius: 0.06, range: 70, color: 0xfff0dc } as never) as never);
  }
  vehicle = new Vehicle(track, hero, rocks.colliders, world.rails);
  if (prev) vehicle.place(prev.s, prev.fwd(new Vector3()).dot(track.frame(prev.s).t) >= 0 ? 1 : -1);
  else vehicle.place(Number(q.get('s') ?? L - 90));
  lumina.invalidate(hero.root);
};
makeHero(carName, paintIdx);
lumina.setScene(scene);
if (q.get('view')) {
  const v = q.get('view')!;
  if (v === 'lod' || v === 'clusters' || v === 'wireframe') strata.debug = v as StrataDebugMode; else lumina.debugView = v as never;
}

// ------------------------------------------------------------------------------------------ effects
const dust = new Dust(3000), skids = new Skids();
scene.add(dust.points, skids.mesh);
const audio = new CarAudio();
audio.muted = flag('mute', false);

// ------------------------------------------------------------------------------------------ state
const driveParam = flag('drive', true);
const still = flag('still', false); // freeze the car (benchmarks, stills)
let autopilotOn = !driveParam;
let attract = !driveParam;
const rig = new CameraRig(camera, controls, track);
const camParam = q.get('cam') as CamMode | null;
let userCam: CamMode = camParam && camParam !== 'cinematic' ? camParam : 'chase';
const pickCam = () => (attract && !camParam ? 'cinematic' : camParam === 'cinematic' ? 'cinematic' : userCam);
rig.set(pickCam(), vehicle);
if (vec('pos')) { rig.set('free', vehicle); camera.position.fromArray(vec('pos')!); controls.target.fromArray(vec('tgt') ?? [0, 0, 0]); userCam = 'free'; }
let lastSeen = performance.now();

const input = new Input((a) => {
  if (a === 'reset') respawn();
  else if (a === 'camera') { userCam = CAM_MODES[(CAM_MODES.indexOf(userCam) + 1) % CAM_MODES.length]; if (!attract) rig.set(userCam, vehicle); hud.syncShot(userCam); }
  else if (a === 'autopilot') { autopilotOn = !autopilotOn; hud.setAutopilot(autopilotOn); }
  else if (a === 'mute') { audio.setMuted(!audio.muted); hud.setMuted(audio.muted); }
}, () => audio.start());

function respawn() {
  const n = track.nearest(vehicle.x, vehicle.z);
  const s = n ? n.s : vehicle.s;
  const f = vehicle.fwd(new Vector3()), t = track.frame(s).t;
  vehicle.place(s, f.dot(t) >= 0 ? 1 : -1);
  skids.mark(0, null, f, 0); skids.mark(1, null, f, 0);
  rig.set(rig.mode, vehicle);
  lens?.reset();
}

// laps: start/finish at s = 0, sectors at thirds
const BEST_KEY = 'canyonRun.best';
const lap = { start: -1, last: 0, best: Number(localStorage.getItem(BEST_KEY) ?? 0), sector: 0, splits: [] as number[], prevS: vehicle.s, flash: '' };
let simTime = 0;
function lapUpdate() {
  const s = vehicle.s, p = lap.prevS;
  lap.prevS = s;
  if (Math.abs(s - p) > L / 2) {
    // wrapped past the gate
    if (p > L / 2 && s < L / 2) {
      if (lap.start >= 0 && lap.sector >= 2) {
        lap.last = simTime - lap.start;
        if (!autopilotOn && (!lap.best || lap.last < lap.best)) { lap.best = lap.last; localStorage.setItem(BEST_KEY, String(lap.best)); lap.flash = 'NEW BEST'; }
        else lap.flash = 'LAP';
      }
      lap.start = simTime; lap.sector = 0; lap.splits = [];
    } else { lap.start = -1; }
    return;
  }
  if (lap.start >= 0) for (const k of [1, 2]) if (lap.sector === k - 1 && p < (L * k) / 3 && s >= (L * k) / 3) { lap.sector = k; lap.splits.push(simTime - lap.start); lap.flash = `S${k}`; }
}

// ------------------------------------------------------------------------------------------ UI
const atmosKeys = ['clouds', 'cloudShadows', 'aerial', 'fog', 'shafts', 'rain', 'splashes', 'wetness'] as const;
let storm = presetName === 'storm';
let atmosOn = flag('atmos'), patinaOn = !!patina, strataOn = flag('strata');
// cloud shadows only with the storm: a golden-hour sun 8 degrees up reaches the canyon through
// kilometres of cloud layer, so with them on the sun is nearly always blocked and the scene goes flat
const setAtmos = (on: boolean) => { atmosOn = on; for (const k of atmosKeys) if (k in atmos.features) (atmos.features as Record<string, boolean>)[k] = on && (k !== 'cloudShadows' || storm); if (atmos.bloom) atmos.bloom.enabled = on; };
const setPatina = (on: boolean) => { patinaOn = on; for (const [o, a, b] of swaps) o.material = on ? b : a; if (patina) patina.decals.enabled = on; };
const setStrata = (on: boolean) => { strataOn = on; rocks.setStrata(on); };
setAtmos(atmosOn); setStrata(strataOn);
const hhmm = (h: number) => `${String(Math.floor(h) % 24).padStart(2, '0')}:${String(Math.floor((h % 1) * 60)).padStart(2, '0')}`;
const plugins: PluginEntry[] = [
  { id: 'strata', name: 'Strata', color: '#ff9d6b', tagline: 'Virtualized rock: hundreds of millions of triangles',
    get: () => strataOn, set: setStrata, readout: () => `${fmt(strata.stats.drawnTriangles)} of ${fmt(strata.stats.sourceTriangles)}` },
  { id: 'lumina', name: 'Lumina', color: '#ffd36b', tagline: 'Soft shadows, red-rock bounce, reflections',
    get: () => lumina.enabled, set: (on) => { lumina.enabled = on; syncShadows(); },
    readout: () => { const g = (lumina as unknown as { stats?: { gpu?: { lumina?: number } } }).stats?.gpu?.lumina; return g !== undefined ? `${Number(g).toFixed(1)} ms GPU` : 'on'; } },
  { id: 'atmos', name: 'Atmos', color: '#6bc8ff', tagline: 'Sky, clouds, haze, sun shafts, storms',
    get: () => atmosOn, set: setAtmos, readout: () => `${hhmm(atmos.timeOfDay)}${atmos.weather.rain > 0.05 ? ' · rain' : ''}` },
  ...(patina ? [{ id: 'patina', name: 'Patina', color: '#e3b27a', tagline: 'Asphalt, lane lines, cracks, rock without UVs',
    get: () => patinaOn, set: setPatina, readout: () => `${world.decals.length} decals` } as PluginEntry] : []),
  ...(lens ? [{ id: 'lens', name: 'Lens', color: '#c49bff', tagline: 'Upscaling, motion blur, depth of field, grade',
    get: () => lens.enabled, set: (on: boolean) => { lens.enabled = on; }, readout: () => `${Math.round(lens.stats.renderScale * 100)}% res` } as PluginEntry] : []),
];
const shotNames: Record<string, CamMode> = { Chase: 'chase', Orbit: 'orbit', Flyover: 'flyover', Free: 'free' };
const viewNames: Record<string, [string, string]> = {
  Final: ['none', 'none'], 'Bounce light': ['gi', 'none'], Occlusion: ['ao', 'none'], Reflections: ['reflections', 'none'], 'Strata LOD': ['none', 'lod'], Clusters: ['none', 'clusters'],
};
const ui = createShowcaseUI({
  title: 'Canyon Run',
  subtitle: 'A playable desert canyon at golden hour. Drive, then switch plugins off (1-5) or hold B to compare.',
  plugins,
  shots: Object.keys(shotNames),
  onShot: (n) => { userCam = shotNames[n]; attract = false; lastSeen = performance.now(); rig.set(userCam, vehicle); lens?.reset(); },
  onTour: (on) => { attract = on; if (on) autopilotOn = true; rig.set(on ? 'cinematic' : userCam, vehicle); hud.setAutopilot(autopilotOn); },
  views: Object.keys(viewNames),
  onView: (n) => { lumina.debugView = viewNames[n][0] as never; strata.debug = viewNames[n][1] as StrataDebugMode; },
  onAdvanced: (show) => (show ? gui.show() : gui.hide()),
  perf: () => { const st = (window as unknown as { __stats?: Record<string, number> }).__stats ?? {}; return { fps: st.fps ?? 0, ms: st.fps ? 1000 / st.fps : 0, res: lens?.stats.internal || `${renderer.domElement.width}x${renderer.domElement.height}`, tris: st.triangles ?? 0 }; },
});
const hud = createHud({
  cars: lib.names, car: carName, paints: CAR_PAINTS.map((p) => '#' + new Color(p.color).getHexString()), paint: paintIdx,
  time: atmos.timeOfDay, muted: audio.muted, autopilot: autopilotOn,
  onCar: (n) => { makeHero(n, paintIdx); lens?.reset(); },
  onPaint: (i) => { paintIdx = i; makeHero(hero.model, i); },
  onTime: (h) => { atmos.timeOfDay = h; },
  onPreset: (p) => {
    if (p === 'storm') { storm = !storm; atmos.applyPreset(storm ? 'storm' : basePreset, storm ? 10 : 6, false); setAtmos(atmosOn); return storm; }
    storm = false; basePreset = p as AtmosPresetName; atmos.applyPreset(basePreset, 4, true); setAtmos(atmosOn); return false;
  },
  onAutopilot: () => { autopilotOn = !autopilotOn; hud.setAutopilot(autopilotOn); },
  onMute: () => { audio.start(); audio.setMuted(!audio.muted); hud.setMuted(audio.muted); },
  touch: flag('touch', matchMedia('(pointer: coarse)').matches),
  input,
});
let basePreset: AtmosPresetName = presetName === 'storm' ? 'goldenHour' : presetName;
hud.syncShot(userCam);

// advanced GUI
{
  const f = gui.addFolder('Strata');
  f.add(strata, 'pixelError', 0.5, 8, 0.1); f.add(strata, 'triangleBudget', 0, 30_000_000, 250_000); f.add(strata, 'debug', ['none', 'lod', 'clusters', 'wireframe']);
  const fl = gui.addFolder('Lumina'); fl.add(lumina, 'enabled'); fl.add(lumina, 'quality', ['low', 'medium', 'high', 'ultra']);
  const fa = gui.addFolder('Atmos'); fa.add(atmos, 'timeOfDay', 0, 24, 0.01); fa.add(atmos, 'northOffset', 0, 360, 1); fa.add(atmos, 'exposureBias', -3, 3, 0.05);
  fa.add(atmos.weather, 'rain', 0, 1); fa.add(atmos.weather, 'wetness', 0, 1); fa.add(atmos.clouds, 'coverage', 0, 1);
  if (lens) { const fn = gui.addFolder('Lens'); fn.add(lens.dof, 'enabled').name('dof'); fn.add(lens.motionBlur, 'enabled').name('motion blur'); fn.add(lens.grading, 'lutIntensity', 0, 1); }
}

Object.assign(window as unknown as Record<string, unknown>, { __canyon: { track, world, rocks, strata, lumina, atmos, lens, patina, rig, get vehicle() { return vehicle; }, pipeline, scene, camera } });

// GPU-synchronised frame timing for scripted measurements (scripts/shot.mjs --eval "__canyonBench(60)")
(window as unknown as Record<string, unknown>).__canyonBench = (n = 60) => {
  const gl = renderer.getContext(), px = new Uint8Array(4), t: number[] = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    strata.update(camera, renderer); pipeline.render(scene, camera);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    t.push(performance.now() - t0);
  }
  t.sort((a, b) => a - b);
  return { medianMs: Number(t[n >> 1].toFixed(2)), p90Ms: Number(t[Math.floor(n * 0.9)].toFixed(2)), drawn: strata.stats.drawnTriangles, selectMs: strata.stats.selectionMs, tris: renderer.info.render.triangles };
};

// ------------------------------------------------------------------------------------------ frame loop
let acc = 0, statT = 0, t = 0;
const idle: Controls = { throttle: 0, brake: 0, steer: 0, handbrake: false, boost: false };
const tmp = new Vector3(), fwdV = new Vector3(), rnd = new Vector3(), side = new Vector3(), vel = new Vector3();
const dustCol = new Color(0.62, 0.45, 0.3), smokeCol = new Color(0.8, 0.79, 0.77), light = new Color();
let prevWheel = 0, lastCtl = idle;
demo.start((dt) => {
  if (t === 0) demo.stat('ready s', Number((performance.now() / 1000).toFixed(1)));
  t += dt;
  // attract mode after 15 s without input
  if (driveParam) {
    if (input.lastInput > lastSeen) lastSeen = input.lastInput;
    const idleFor = (performance.now() - lastSeen) / 1000;
    if (!attract && idleFor > 15 && !autopilotOn) { attract = true; autopilotOn = true; rig.set(pickCam(), vehicle); hud.setAutopilot(true); }
    else if (attract && idleFor < 0.5 && input.engaged) { attract = false; autopilotOn = false; rig.set(userCam, vehicle); hud.setAutopilot(false); lens?.reset(); }
  }
  // fixed-step simulation
  const player = input.read(dt);
  acc += Math.min(dt, 0.1);
  while (acc >= DT) {
    const c = still ? idle : autopilotOn ? autopilot(vehicle, track, attract ? 0.95 : 1.05) : player;
    lastCtl = c;
    vehicle.step(c);
    simTime += DT;
    acc -= DT;
  }
  vehicle.apply(acc / DT);
  lapUpdate();
  if (vehicle.y < -12 || Math.abs(track.dist(vehicle.x, vehicle.z)) > 600) respawn();

  // wheels: roll and steer
  hero.roll(vehicle.wheelDist - prevWheel); prevWheel = vehicle.wheelDist;
  for (const w of hero.wheels) if (w.position.x > 0) w.rotation.y = vehicle.delta;

  // lamps: brake lights flare; headlights after sunset
  const brake = vehicle.braking || lastCtl.brake > 0.1;
  for (const m of tail) m.emissiveIntensity = (m.userData.base as number) * (brake ? 4.5 : 1);
  const night = Math.max(0, Math.min(1, (0.03 - atmos.sunDirection.y) / 0.08));
  for (const h of heads) { h.intensity = 2600 * night; h.visible = night > 0.01; }

  // dust, tyre smoke, skid marks
  const sp = vehicle.speed;
  const f = vehicle.fwd(fwdV);
  side.set(-f.z, 0, f.x);
  const slide = Math.max(0, Math.abs(vehicle.slipR) - 0.12) * 3 + (lastCtl.handbrake && sp > 4 ? 0.6 : 0) + (brake && sp > 18 && lastCtl.brake > 0.9 ? 0.3 : 0);
  const offroad = vehicle.surface === 'road' ? 0 : 1;
  for (const w of [-1, 1]) {
    tmp.copy(hero.root.position).addScaledVector(f, -1.3).addScaledVector(side, w * 0.78);
    tmp.y = vehicle.groundY(tmp.x, tmp.z) + 0.05;
    vel.copy(f).multiplyScalar(-sp * 0.15).add(rnd.set((Math.random() - 0.5) * 1.5, 0.6 + Math.random(), (Math.random() - 0.5) * 1.5));
    if (offroad && sp > 3 && Math.random() < Math.min(1, sp / 25) * dt * 60) dust.emit(tmp, vel, 0.8, 2.2 + sp * 0.04, 2.6, 0.45, dustCol);
    if (slide > 0.15 && sp > 3 && Math.random() < dt * 50) dust.emit(tmp, vel, 0.5, 2.6, 2.2, Math.min(0.5, slide * 0.4), offroad ? dustCol : smokeCol);
    skids.mark(w > 0 ? 1 : 0, !vehicle.airborne && slide > 0.2 && !offroad ? tmp : null, side, Math.min(1, slide));
  }
  const sunI = atmos.sunLight.intensity, sc = atmos.sunLight.color;
  light.setRGB(sc.r * sunI * 0.32 + 0.4 * sunI * 0.06 + 0.05, sc.g * sunI * 0.32 + 0.4 * sunI * 0.065 + 0.05, sc.b * sunI * 0.32 + 0.4 * sunI * 0.08 + 0.06);
  dust.update(dt, camera, renderer.domElement.height * (lens?.stats.renderScale ?? 1), light);
  audio.update(vehicle.rpm, lastCtl.throttle, sp, (slide > 0.2 && !offroad ? slide : 0), offroad);

  // camera + lens
  rig.update(dt, vehicle);
  if (rig.cut) { lens?.reset(); rig.cut = false; }
  if (lens) {
    lens.motionBlur.shutter = 0.2 + 0.45 * Math.min(1, sp / 42);
    lens.dof.enabled = rig.mode === 'cinematic';
    lens.dof.focusDistance = camera.position.distanceTo(rig.focus);
    lens.dof.fStop = rig.mode === 'cinematic' ? 2.8 : 5.6;
  }
  world.update(t);
  hud.update(dt, { speed: sp, gear: vehicle.gear, boost: vehicle.boosting, rpm: vehicle.rpm, lapTime: lap.start >= 0 ? simTime - lap.start : -1, last: lap.last, best: lap.best, sector: lap.sector, flash: lap.flash, attract, time: atmos.timeOfDay });
  lap.flash = '';

  strata.update(camera, renderer);
  pipeline.render(scene, camera);

  ui.update(dt);
  statT += dt;
  if (statT > 0.25) {
    statT = 0;
    const s = strata.stats;
    demo.stat('strata source', fmt(s.sourceTriangles)); demo.stat('strata drawn', fmt(s.drawnTriangles));
    demo.stat('strata instances', s.instances); demo.stat('select ms', Number(s.selectionMs.toFixed(2)));
    demo.stat('speed', Math.round(sp * 3.6)); demo.stat('s', Math.round(vehicle.s)); demo.stat('cam', rig.mode);
    hud.setStrata(s.sourceTriangles, s.drawnTriangles, rocks.info.assets);
  }
});
