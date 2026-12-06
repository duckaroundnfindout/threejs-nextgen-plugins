/**
 * Horde showcase: tens of thousands of individually animated, steered, avoiding robots (+ a few
 * foxes) on a plaza with a stage, food trucks, a fountain, totems and gates.
 *
 * URL params (for headless capture):
 *   count=20000      agents                     fox=0          no foxes
 *   cam=mid|street|stage|far|top|truck          debug=lod      LOD colour view
 *   freeze=1         freeze the cull camera and pull the view out to show culling
 *   mode=naive&naive=300   A/B: cloned SkinnedMesh + AnimationMixer per character
 *   sim=0 anim=0 shadows=0 pipeline=0 simlod=0 grass=N trees=N lodscale=1 pick=1
 *   test=lineup|orient|xfade                    close-up correctness checks
 *   lens=1 upscale=quality|native|...  Lens TAA/upscaling on top (crowd motion vectors)
 *   lensdebug=velocity|trust|reactive   mv=0  crowd motion vectors off (A/B ghosting)
 *   auto=60          pipeline.autoQuality({ targetFps: 60 }) (GPU tier detection + governor)
 *   tier=potato|low|medium|high|ultra   fixed quality tier
 */
import { CameraHelper, PCFShadowMap, PerspectiveCamera, Vector2, Vector3, type Material, type Mesh } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { NextGenPipeline, patchMaterialForGBuffer, type QualityTier } from '@threejs-nextgen/core';
import { Horde, type Behavior, type HordeCrowd } from '@threejs-nextgen/horde';
import { Lens, type LensQuality } from '@threejs-nextgen/lens';
import { createDemo } from '../shared/demo';
import { buildPlaza, PLAZA_R } from './scene';
import { NaiveCrowd } from './naive';

const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);
const flag = (k: string, d: boolean) => (q.has(k) ? q.get(k) !== '0' : d);

const demo = createDemo({
  title: 'Horde',
  subtitle: 'Massive animated crowds: baked GPU skinning, WASM SIMD steering + culling, automatic LODs. Click an agent to make it wave.',
  far: 3000,
  fov: 50,
});
const { scene, camera, renderer, controls, gui } = demo;
camera.near = 0.25; // generous: the top / far views span ~1 km
camera.updateProjectionMatrix();
renderer.shadowMap.enabled = flag('shadows', true);
renderer.shadowMap.type = PCFShadowMap;

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: 1.05 });
pipeline.enabled = flag('pipeline', true);
pipeline.vignette = 0.25;
// Effects such as SSAO / Lumina request a depth prepass; this no-op effect forces one so the
// crowd's prepass material (`userData.nextgenDepthMaterial`) path can be exercised from the GUI.
const prepassProbe = pipeline.addEffect({ name: 'prepass-probe', enabled: flag('prepass', false), needsDepthPrepass: true, dispose() {} });
// Optional Lens on top: TAA / temporal upscaling fed by the crowd's per-pixel motion vectors.
const lens = flag('lens', false) ? Lens.install(pipeline, { quality: (q.get('upscale') as LensQuality) ?? 'quality' }) : null;
if (lens && q.get('lensdebug')) lens.debugView = q.get('lensdebug') as typeof lens.debugView;
Object.assign(window, { lens, pipeline });

// ---------------------------------------------------------------------------------------------
// load + bake
// ---------------------------------------------------------------------------------------------
const loader = new GLTFLoader();
const [robotGltf, foxGltf] = await Promise.all([loader.loadAsync('./horde/RobotExpressive.glb'), loader.loadAsync('./horde/Fox.glb')]);
const horde = await Horde.create({ renderer, pipeline });
const layout = buildPlaza(scene, horde, { grass: num('grass', 60000), trees: num('trees', 2500) });

const robot = await horde.createArchetype(robotGltf, {
  name: 'robot',
  height: 1.75,
  clips: ['Idle', 'Walking', 'Running', 'Dance', 'Wave', 'ThumbsUp', 'Yes', 'No', 'Jump'],
  lods: 4,
  lodDistances: [16, 45, 110],
  locomotion: { idle: 'Idle', walk: 'Walking', run: 'Running' },
  actions: [
    { clip: 'Wave', weight: 3 },
    { clip: 'Dance', loop: true, min: 4, max: 12, weight: 2.5 },
    { clip: 'ThumbsUp', weight: 2 },
    { clip: 'Yes', weight: 1 },
    { clip: 'No', weight: 0.6 },
    { clip: 'Jump', weight: 1 },
  ],
});
const fox = await horde.createArchetype(foxGltf, { name: 'fox', height: 0.62, lods: 3, lodDistances: [12, 35], radius: 0.25 });
console.log('[horde] robot', JSON.stringify(robot.stats), 'loco', JSON.stringify(robot.locomotion));
console.log('[horde] fox', JSON.stringify(fox.stats), 'loco', JSON.stringify(fox.locomotion));

const crowd: HordeCrowd = horde.createCrowd([robot, fox], {
  capacity: 64_000,
  bounds: { minX: -PLAZA_R - 10, minZ: -PLAZA_R - 10, maxX: PLAZA_R + 10, maxZ: PLAZA_R + 10 },
  cellSize: 1.5,
  flowCellSize: 1.5,
  simRate: 24,
  substeps: 8,
});
scene.add(crowd.object3d);

const tNav = performance.now();
for (const o of layout.obstacles) crowd.addObstacle(o);
crowd.rebuildNavigation(0.5);
for (const g of layout.gates) crowd.addFlowGoal(g, 7, true);
const pois = layout.pois.map((p) => crowd.addPointOfInterest(p));
console.log(`[horde] nav: ${layout.obstacles.length} obstacles, ${layout.gates.length} flow goals + ${pois.length} POI fields in ${(performance.now() - tNav).toFixed(1)} ms`);

// ---------------------------------------------------------------------------------------------
// population
// ---------------------------------------------------------------------------------------------
const settings = {
  count: num('count', 20000),
  flow: 0.42,
  poi: 0.43,
  wander: 0.15,
  foxes: flag('fox', true),
  mode: q.get('mode') === 'naive' ? 'naive' : 'horde',
  naiveCount: num('naive', 300),
  debugLod: q.get('debug') === 'lod',
  freeze: flag('freeze', false),
  shadows: renderer.shadowMap.enabled,
  lodScale: num('lodscale', 1),
  simLod: flag('simlod', true),
};
const palette = [0xe85d4a, 0x3fa7d6, 0xf4d35e, 0x59cd90, 0xee6c4d, 0xb084cc, 0xf2a541, 0x5bc0be, 0xff8fab, 0x8d99ae, 0xc6e05a, 0x4f6d7a];
let seed = 1234;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const ids: number[] = [];
const performers: number[] = [];

function inObstacle(x: number, z: number, m: number): boolean {
  for (const o of layout.obstacles) {
    if (o.type === 'circle') {
      if (Math.hypot(x - o.x, z - o.z) < o.radius + m) return true;
    } else {
      const c = Math.cos(o.angle ?? 0), s = Math.sin(o.angle ?? 0);
      const dx = x - o.x, dz = z - o.z;
      if (Math.abs(c * dx - s * dz) < o.halfX + m && Math.abs(s * dx + c * dz) < o.halfZ + m) return true;
    }
  }
  return false;
}

function pickBehavior(): Behavior {
  const r = rnd() * (settings.flow + settings.poi + settings.wander);
  return r < settings.flow ? 'flow' : r < settings.flow + settings.poi ? 'poi' : 'wander';
}

function populate(n: number): void {
  for (const id of ids) crowd.despawn(id);
  for (const id of performers) crowd.despawn(id);
  ids.length = 0;
  performers.length = 0;
  seed = 1234;
  const t = performance.now();
  for (let i = 0; i < n; i++) {
    const isFox = settings.foxes && rnd() < 0.03;
    let x = 0, z = 0;
    for (let k = 0; k < 20; k++) {
      const a = rnd() * Math.PI * 2;
      const r = Math.sqrt(rnd()) * (PLAZA_R - 6);
      x = Math.cos(a) * r;
      z = Math.sin(a) * r;
      if (!inObstacle(x, z, 0.6)) break;
    }
    const kid = rnd() < 0.08;
    const id = crowd.spawn({
      archetype: isFox ? fox : robot,
      position: { x, z },
      heading: rnd() * Math.PI * 2,
      tint: isFox ? null : rnd() < 0.8 ? palette[Math.floor(rnd() * palette.length)] : null,
      scale: isFox ? 0.85 + rnd() * 0.3 : kid ? 0.68 + rnd() * 0.08 : 0.88 + rnd() * 0.26,
      speed: !isFox && rnd() < 0.06 ? 3.0 + rnd() * 0.8 : undefined, // a few joggers
      behavior: isFox ? 'wander' : pickBehavior(),
    });
    if (id < 0) break;
    // most spectators start in place at their POI so the scene is "already happening"
    if (crowd.getBehavior(id) === 'poi' && rnd() < 0.85) crowd.warpToGoal(id, 0.6);
    ids.push(id);
  }
  for (const p of layout.stagePerformers) {
    const id = crowd.spawn({ archetype: robot, position: p, heading: 0, tint: 0xffffff, scale: 1.25, behavior: 'idle' });
    crowd.play(id, 'Dance', { loop: true, fade: 0, duration: -1 });
    performers.push(id);
  }
  console.log(`[horde] spawned ${crowd.count} in ${(performance.now() - t).toFixed(1)} ms`);
}

function reassignBehaviors(): void {
  seed = 99;
  for (const id of ids) if (crowd.getBehavior(id) !== null && crowd.archetypeOf(id) === robot) crowd.setBehavior(id, pickBehavior());
}

// ---------------------------------------------------------------------------------------------
// test scenes (close-up correctness checks)
// ---------------------------------------------------------------------------------------------
const test = q.get('test');
if (test === 'lineup') {
  ['Idle', 'Walking', 'Running', 'Dance', 'Wave', 'ThumbsUp'].forEach((c, i) => {
    const id = crowd.spawn({ archetype: robot, position: { x: 20 + (i - 2.5) * 1.7, z: 20 }, heading: 0, tint: palette[i] });
    crowd.play(id, c, { loop: true, fade: 0, duration: -1 });
    ids.push(id);
  });
} else if (test === 'orient') {
  [1.0, 1.5, 2.6, 3.6].forEach((sp, i) => {
    const id = crowd.spawn({ archetype: robot, position: { x: 12, z: 16 + i * 2 }, speed: sp, heading: Math.PI / 2 });
    crowd.setGoal(id, { x: 70, z: 16 + i * 2 });
    ids.push(id);
  });
} else if (test === 'xfade') {
  const id = crowd.spawn({ archetype: robot, position: { x: 20, z: 20 }, heading: 0 });
  ids.push(id);
  let k = 0;
  setInterval(() => crowd.play(id, ['Wave', 'Dance', 'ThumbsUp'][k++ % 3], { fade: 0.4 }), 1500);
} else {
  populate(settings.count);
}

// ---------------------------------------------------------------------------------------------
// camera presets
// ---------------------------------------------------------------------------------------------
const cams: Record<string, [Vector3, Vector3]> = {
  mid: [new Vector3(-26, 14, 40), new Vector3(2, 0, 2)],
  street: [new Vector3(14, 1.65, 26), new Vector3(-6, 1.3, 6)],
  stage: [new Vector3(12, 5.5, -56), new Vector3(0, 2, -88)],
  far: [new Vector3(-150, 95, 170), new Vector3(0, 0, -10)],
  top: [new Vector3(0, 330, 1), new Vector3(0, 0, 0)],
  truck: [new Vector3(-50, 4, 32), new Vector3(-62, 1, 18)],
  test: [new Vector3(20, 1.7, 26.5), new Vector3(20, 1.0, 20)],
};
const [cp, ct] = cams[q.get('cam') ?? (test ? 'test' : 'mid')] ?? cams.mid;
camera.position.copy(cp);
controls.target.copy(ct);
controls.maxPolarAngle = Math.PI * 0.495;
controls.update();

// frozen cull camera (inspect frustum culling / LOD selection from outside)
const cullCamera = new PerspectiveCamera();
const cullHelper = new CameraHelper(cullCamera);
cullHelper.visible = false;
// lines are not auto-patched by the pipeline (it only patches meshes): opt in to the G-buffer MRT
for (const m of Array.isArray(cullHelper.material) ? cullHelper.material : [cullHelper.material]) patchMaterialForGBuffer(m);
scene.add(cullHelper);
function setFreeze(on: boolean): void {
  settings.freeze = on;
  if (on) {
    cullCamera.copy(camera);
    cullCamera.far = 300;
    cullCamera.updateProjectionMatrix();
    cullCamera.updateMatrixWorld();
    cullHelper.update();
  }
  cullHelper.visible = on;
}
if (settings.freeze) {
  setFreeze(true);
  camera.position.set(-170, 200, 160);
  controls.target.set(-10, 0, 0);
  controls.update();
}

// ---------------------------------------------------------------------------------------------
// naive A/B
// ---------------------------------------------------------------------------------------------
const naive = new NaiveCrowd(robotGltf, 1.75);
scene.add(naive.object3d);
function applyMode(): void {
  const naiveOn = settings.mode === 'naive';
  crowd.enabled = !naiveOn;
  naive.object3d.visible = naiveOn;
  naive.setCount(naiveOn ? settings.naiveCount : 0);
}
applyMode();

// ---------------------------------------------------------------------------------------------
// picking: click -> wave + highlight
// ---------------------------------------------------------------------------------------------
const ndc = new Vector2();
const downAt = new Vector2();
let selected = -1;
let highlightTimer = 0;
renderer.domElement.addEventListener('pointerdown', (e) => downAt.set(e.clientX, e.clientY));
renderer.domElement.addEventListener('pointerup', (e) => {
  if (Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) > 4) return; // orbit drag
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  pickAt(ndc);
});
function pickAt(p: Vector2): number {
  const hit = horde.pick(p, camera);
  if (selected >= 0) crowd.setHighlight(selected, false);
  selected = -1;
  if (!hit) return -1;
  selected = hit.id;
  crowd.setHighlight(hit.id, true);
  crowd.lookAt(hit.id, camera.position);
  crowd.play(hit.id, 'Wave', { fade: 0.2 });
  highlightTimer = 3.5;
  return hit.id;
}
// measurement helper for headless runs: `await __horde.bench(4)`
const benchAcc = { on: false, frames: 0, time: 0, sim: 0, cull: 0, upload: 0, updates: 0, worst: 0 };
function bench(seconds: number): Promise<Record<string, number>> {
  Object.assign(benchAcc, { on: true, frames: 0, time: 0, sim: 0, cull: 0, upload: 0, updates: 0, worst: 0 });
  return new Promise((resolve) =>
    setTimeout(() => {
      const b = benchAcc;
      b.on = false;
      const f = Math.max(1, b.frames);
      resolve({
        fps: Math.round(f / (b.time / 1000)),
        frameMs: +(b.time / f).toFixed(2),
        simMsPerFrame: +(b.sim / f).toFixed(3),
        cullMsPerFrame: +(b.cull / f).toFixed(3),
        uploadMsPerFrame: +(b.upload / f).toFixed(3),
        simMsPerSecond: +(b.sim / (b.time / 1000)).toFixed(1),
        simMsPer30HzTick: +(b.sim / (b.time / 1000) / 30).toFixed(2),
        worstSimMs: +b.worst.toFixed(2),
        agentUpdatesPerSecond: Math.round(b.updates / (b.time / 1000)),
        agents: horde.stats.agents,
        visible: horde.stats.visible,
        triangles: horde.stats.triangles,
      });
    }, seconds * 1000),
  );
}
if (!flag('mv', true)) crowd.motionVectors = false;
// quality tiers: a fixed tier, or the automatic governor (tier detection + render scale + tiers)
if (q.get('tier')) pipeline.setQualityTier(q.get('tier') as QualityTier);
const governor = q.get('auto') ? pipeline.autoQuality({ targetFps: num('auto', 60) }) : null;
{
  const fQ = gui.addFolder('Quality governor').close();
  const qs = { auto: !!governor, targetFps: num('auto', 60), tier: pipeline.qualityTier as QualityTier };
  fQ.add(qs, 'auto').name('autoQuality').onChange((v: boolean) => pipeline.autoQuality(v ? { targetFps: qs.targetFps } : false));
  fQ.add(qs, 'targetFps', 30, 240, 1).onChange((v: number) => { if (pipeline.qualityGovernor) pipeline.qualityGovernor.targetFps = v; });
  fQ.add(qs, 'tier', ['potato', 'low', 'medium', 'high', 'ultra']).name('tier (manual)').onChange((t: QualityTier) => pipeline.setQualityTier(t));
}
(window as unknown as Record<string, unknown>).__horde = { horde, crowd, robot, fox, pickAt: (x: number, y: number) => pickAt(new Vector2(x, y)), setFreeze, populate, bench, settings, applyMode };

// ---------------------------------------------------------------------------------------------
// GUI
// ---------------------------------------------------------------------------------------------
crowd.params.lodScale = settings.lodScale;
for (const i of horde.instances) i.lodScale = settings.lodScale;
crowd.params.simLodNear = settings.simLod ? 60 : 0;
crowd.params.simLodFar = 120;
crowd.params.shadowLength = 8;
crowd.params.maxDistance = 600;
const sunDir = layout.sun.position.clone().normalize();
crowd.params.shadowX = sunDir.x;
crowd.params.shadowY = sunDir.y;
crowd.params.shadowZ = sunDir.z;

const fCrowd = gui.addFolder('Crowd');
fCrowd.add(settings, 'count', 1000, 60000, 1000).name('agents').onFinishChange(() => populate(settings.count));
fCrowd.add(settings, 'foxes').onFinishChange(() => populate(settings.count));
fCrowd.add(settings, 'flow', 0, 1, 0.01).name('commuters (flow)').onFinishChange(reassignBehaviors);
fCrowd.add(settings, 'poi', 0, 1, 0.01).name('spectators (POI)').onFinishChange(reassignBehaviors);
fCrowd.add(settings, 'wander', 0, 1, 0.01).name('wanderers').onFinishChange(reassignBehaviors);
fCrowd.add(crowd, 'simulate').name('simulation');
fCrowd.add(crowd, 'animate').name('animation');
fCrowd.add(crowd, 'timeScale', 0, 3, 0.05).name('time scale');
const fSim = gui.addFolder('Simulation').close();
fSim.add(crowd, 'simRate', 10, 60, 1).name('sim rate (Hz)');
fSim.add(crowd, 'substeps', 1, 16, 1).name('stagger sub-ticks');
fSim.add(crowd, 'stepBudgetMs', 0.5, 8, 0.25).name('sim budget / frame (ms)');
fSim.add(settings, 'simLod').name('sim LOD').onChange((v: boolean) => (crowd.params.simLodNear = v ? 60 : 0));
fSim.add(crowd.params, 'simLodFar', 20, 400, 5).name('sim LOD 1/4 rate beyond (m)');
fSim.add(crowd.params, 'simLodHidden', 1, 8, 1).name('off-screen rate divisor');
fSim.add(crowd.params, 'separation', 0, 30, 0.5);
fSim.add(crowd.params, 'avoidance', 0, 10, 0.1).name('predictive avoidance');
fSim.add(crowd.params, 'horizon', 0.2, 4, 0.1).name('avoid horizon (s)');
fSim.add(crowd.params, 'personalSpace', 0, 1, 0.05).name('personal space (m)');
fSim.add(crowd.params, 'projection', 0, 1, 0.05).name('de-penetration');
fSim.add(crowd.params, 'projectionIterations', 0, 4, 1).name('de-penetration iters');
fSim.add(crowd.params, 'sideBias', 0, 1, 0.05).name('keep-right bias');
fSim.add(crowd.params, 'turnRate', 1, 20, 0.5).name('turn rate');
fSim.add(crowd.params, 'actionRate', 0, 0.5, 0.01).name('POI actions / s');
fSim.add(crowd.params, 'leaveProbability', 0, 1, 0.05).name('POI leave prob.');
fSim.add(crowd.params, 'fade', 0, 1, 0.05).name('cross-fade (s)');
fSim.add(crowd.params, 'animRate', 0, 3, 0.05).name('animation rate');
const fRender = gui.addFolder('Rendering');
fRender.add(settings, 'debugLod').name('LOD colours').onChange((v: boolean) => (horde.debugView = v ? 'lod' : 'none'));
fRender.add(settings, 'lodScale', 0.2, 3, 0.05).name('LOD distance scale').onChange((v: number) => {
  crowd.params.lodScale = v;
  for (const i of horde.instances) i.lodScale = v;
});
const lodDist = { d0: robot.lodDistances[0], d1: robot.lodDistances[1], d2: robot.lodDistances[2] };
const setLodDist = () => {
  robot.lodDistances.splice(0, 3, lodDist.d0, lodDist.d1, lodDist.d2);
  crowd.refreshLods();
};
fRender.add(lodDist, 'd0', 2, 60, 1).name('robot LOD0→1 (m)').onChange(setLodDist);
fRender.add(lodDist, 'd1', 10, 150, 1).name('robot LOD1→2 (m)').onChange(setLodDist);
fRender.add(lodDist, 'd2', 30, 400, 5).name('robot LOD2→3 (m)').onChange(setLodDist);
fRender.add(crowd.params, 'maxDistance', 50, 800, 10).name('max draw distance');
fRender.add(crowd.params, 'frustum', 0, 1, 1).name('frustum culling');
fRender.add(settings, 'freeze').name('freeze culling').onChange(setFreeze);
fRender.add(settings, 'shadows').onChange((v: boolean) => {
  renderer.shadowMap.enabled = v;
  scene.traverse((o) => {
    const m = (o as Mesh).material as Material | Material[] | undefined;
    if (m) for (const mm of Array.isArray(m) ? m : [m]) mm.needsUpdate = true;
  });
});
fRender.add(crowd.params, 'shadowLength', 0, 30, 0.5).name('shadow caster reach (m)');
fRender.add(pipeline, 'enabled').name('NextGenPipeline');
fRender.add(prepassProbe, 'enabled').name('force depth prepass');
for (const inst of horde.instances) fRender.add(inst.object3d, 'visible').name(inst.object3d.name);
if (lens) {
  const fLens = gui.addFolder('Lens (TAA / upscaling)');
  fLens.add(lens, 'enabled');
  fLens.add(lens, 'quality', ['native', 'ultraQuality', 'quality', 'balanced', 'performance']);
  fLens.add(crowd, 'motionVectors').name('crowd motion vectors');
  fLens.add(lens.taa, 'objectMotion').name('object motion (all)');
  fLens.add(lens, 'debugView', ['none', 'velocity', 'trust', 'reactive']);
}
const fAB = gui.addFolder('A/B: Horde vs naive SkinnedMesh');
fAB.add(settings, 'mode', ['horde', 'naive']).onChange(applyMode);
fAB.add(settings, 'naiveCount', 50, 3000, 50).name('naive count').onFinishChange(applyMode);

if (settings.debugLod) horde.debugView = 'lod';
if (!flag('sim', true) || test === 'lineup') crowd.simulate = false;
if (!flag('anim', true)) crowd.animate = false;

// ---------------------------------------------------------------------------------------------
// frame loop
// ---------------------------------------------------------------------------------------------
const sunOffset = layout.sun.position.clone();
let simAvg = 0, cullAvg = 0, upAvg = 0, naiveAvg = 0, simPerSec = 0;
let pickedOnce = !flag('pick', false);
demo.start((dt) => {
  // keep the (tight, high-res) shadow frustum centred on what we're looking at
  layout.sun.target.position.copy(controls.target);
  layout.sun.position.copy(controls.target).add(sunOffset);
  layout.sun.target.updateMatrixWorld();

  if (highlightTimer > 0) {
    highlightTimer -= dt;
    if (highlightTimer <= 0 && selected >= 0) {
      crowd.setHighlight(selected, false);
      crowd.lookAt(selected, null);
      selected = -1;
    }
  }
  if (!pickedOnce) {
    pickedOnce = true;
    ndc.set(0, 0);
    pickAt(ndc);
  }

  let naiveMs = 0;
  if (settings.mode === 'naive') {
    const t = performance.now();
    naive.update(dt);
    naiveMs = performance.now() - t;
    naiveAvg += (naiveMs - naiveAvg) * 0.1;
  }
  horde.update(dt, camera, settings.freeze ? { cullCamera } : undefined);
  simAvg += (horde.stats.simMs - simAvg) * 0.1;
  cullAvg += (horde.stats.cullMs - cullAvg) * 0.1;
  upAvg += (horde.stats.uploadMs - upAvg) * 0.1;
  const ups = horde.stats.simulated / Math.max(dt, 1e-4);
  if (Number.isFinite(ups)) simPerSec += (ups - simPerSec) * 0.05;
  if (benchAcc.on) {
    benchAcc.frames++;
    benchAcc.time += dt * 1000;
    benchAcc.sim += settings.mode === 'naive' ? naiveMs : horde.stats.simMs;
    benchAcc.cull += horde.stats.cullMs;
    benchAcc.upload += horde.stats.uploadMs;
    benchAcc.updates += horde.stats.simulated;
    benchAcc.worst = Math.max(benchAcc.worst, horde.stats.simMs);
  }
  pipeline.render(scene, camera);

  const s = horde.stats;
  const isNaive = settings.mode === 'naive';
  demo.stat('mode', settings.mode);
  demo.stat('agents', isNaive ? naive.count : s.agents);
  demo.stat('visible', isNaive ? naive.count : s.visible);
  demo.stat('lod0/1/2/3', isNaive ? '-' : `${s.lod[0]}/${s.lod[1]}/${s.lod[2]}/${s.lod[3]}`);
  demo.stat('agent updates/s', Math.round(simPerSec));
  demo.stat('simMs', isNaive ? Number(naiveAvg.toFixed(2)) : Number(simAvg.toFixed(2)));
  demo.stat('cullMs', Number(cullAvg.toFixed(2)));
  demo.stat('uploadMs', Number(upAvg.toFixed(2)));
  demo.stat('props', `${s.propsVisible}/${s.props}`);
  const gv = pipeline.qualityGovernor;
  if (gv) {
    demo.stat('tier', gv.tier);
    demo.stat('scale', Number(pipeline.renderScale.toFixed(2)));
    demo.stat('gpuMs', Number(gv.stats.gpuMs.toFixed(2)));
    demo.stat('gov', gv.stats.lastAction);
  }
});
