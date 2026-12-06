/**
 * Lens demo: temporal AA + temporal upscaling + camera effects.
 *
 * Compare modes (each runs its own NextGenPipeline so histories stay valid in split view):
 *   native   - native resolution, no anti-aliasing
 *   taa      - native resolution + Lens TAA
 *   bilinear - 50 % per axis, plain bilinear upscale (what core does without Lens)
 *   upscale  - Lens temporal upscale from the quality tier's render scale (default 50 %)
 *   ssaa     - 2x2 supersampled reference (render scale 2, box downsample): the ground truth
 *
 * URL params (headless captures):
 *   mode=native|taa|bilinear|upscale   split=a,b (e.g. split=native,upscale)   splitx=0..1
 *   loupe=x,y (uv, y down)   zoom=4   tier=performance|balanced|quality|ultraQuality|native
 *   cam=0..3   move=1 (camera strafes)   anim=0   freeze=T (fixed animation time)   night=1
 *   dof=1 mb=1 ae=1 grade=1 film=1 streak=1   sharp=0.6   kernel=2   upsharp=0.8   lowq=1
 *   flicker=1.5   dyn=120 (targetFps)   lensdebug=velocity|trust|reactive
 *   full=1 (single pipeline with Lumina + Atmos + Lens: integration test)   preset=<atmos preset>
 *   gpu=frame|passes|both (default both: alternate frames)   ui=0
 *   quality=auto|potato..ultra|off  fps=60 slowgpu=N qtrace=1   (shared/quality.ts, governs the
 *             upscale pipeline; default auto unless tier=/dyn=/split= pin the comparison)
 */
import { Vector3 } from 'three';
import { NextGenPipeline } from '@threejs-nextgen/core';
import { GpuTimer, LENS_TIERS, Lens, createLookLut } from '@threejs-nextgen/lens';
import type { LensQuality, LutLook } from '@threejs-nextgen/lens';
import { createDemo } from '../shared/demo';
import { setupQuality } from '../shared/quality';
import { buildLensWorld } from './scene';
import { loadCars } from '../shared/cars';

const q = new URLSearchParams(location.search);
const qb = (k: string, d: boolean) => (q.has(k) ? q.get(k) !== '0' && q.get(k) !== 'false' : d);
const qn = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);

type Mode = 'native' | 'taa' | 'bilinear' | 'upscale' | 'ssaa';
const MODES: Mode[] = ['native', 'taa', 'bilinear', 'upscale', 'ssaa'];
const LABEL: Record<Mode, string> = {
  native: 'Native · no AA',
  taa: 'Native · Lens TAA',
  bilinear: '50% · bilinear',
  upscale: 'Lens upscale',
  ssaa: 'SSAA 2×2 reference',
};

const full = qb('full', false);
const night = qb('night', false);
const demo = createDemo({
  title: 'Lens',
  subtitle: 'Temporal AA + temporal upscaling (TSR-class) + camera effects. Render ~¼ of the pixels, look better than native.',
  fov: 50,
  near: 0.1,
  far: 900,
});
const { renderer, scene, camera, controls, gui } = demo;
if (q.get('ui') === '0') document.body.classList.add('ng-noui');
renderer.shadowMap.enabled = true;

const world = buildLensWorld(scene, night, full, renderer, await loadCars(['hatch']));
const CAMS: Array<[number[], number[]]> = [
  [[-2.4, 1.7, 15.5], [1.5, 2.6, -4]],     // road, power lines, fence, foliage, speculars
  [[-3.2, 1.3, 9], [-10, 1.8, -5]],        // chain-link + picket fence + trees
  [[4, 2.0, 12.5], [10.5, 3.2, 1.5]],      // corrugated shed + neon
  [[0.5, 0.9, 8.5], [2.5, 0.5, 2]],        // speculars close-up
];
const cam = CAMS[Math.min(qn('cam', 0), CAMS.length - 1)];
camera.position.fromArray(cam[0]);
controls.target.fromArray(cam[1]);

// ------------------------------------------------------------------------------------------
// Pipelines
// ------------------------------------------------------------------------------------------
interface Slot { pipeline: NextGenPipeline; lens: Lens | null }
const slots = new Map<Mode, Slot>();
const state = {
  mode: (q.get('mode') as Mode) ?? 'upscale',
  split: q.has('split'),
  a: (q.get('split')?.split(',')[0] as Mode) ?? 'native',
  b: (q.get('split')?.split(',')[1] as Mode) ?? 'upscale',
  splitX: qn('splitx', 0.5),
  tier: (q.get('tier') as LensQuality) ?? 'performance',
  dynamic: q.has('dyn'),
  targetFps: qn('dyn', 144),
  anim: qb('anim', true),
  move: qb('move', false),
  zoom: qn('zoom', 4),
  look: 'tealOrange' as LutLook | 'none',
};
if (!MODES.includes(state.mode)) state.mode = 'upscale';

// shared Lens knobs, copied into every Lens instance each frame (references, no allocation)
const knobs = {
  taa: { sharpness: qn('sharp', 0.6), kernelSharpness: qn('kernel', 2), upscaleSharpening: qn('upsharp', 0.8), lowQuality: qb('lowq', false), clipGamma: qn('gamma', 1.25), antiFlicker: qn('flicker', 1.5), specularClip: 1, reactive: qn('reactive', 1), disocclusion: 1, objectMotion: true, lockThreshold: qn('lock', 0.12), mipBias: qn('mipbias', -0.5), maxWeight: qn('weight', 12) },
  dof: { enabled: qb('dof', false), autofocus: true, fStop: 1.8, maxRadius: 24, focusDistance: 8, samples: 56 },
  motionBlur: { enabled: qb('mb', false), shutter: 0.5, referenceFps: 60, samples: 10 },
  exposure: { auto: qb('ae', false), strength: 0.6, compensation: 0 },
  grading: { temperature: 0, tint: 0, contrast: 1, saturation: 1, lutIntensity: 0.8 },
  film: { chromaticAberration: 0, vignette: 0, grain: 0, streak: 0 },
};
if (qb('grade', false)) Object.assign(knobs.grading, { temperature: 8, contrast: 1.08, saturation: 1.1 });
if (qb('film', false)) Object.assign(knobs.film, { chromaticAberration: 0.25, vignette: 0.35, grain: 0.06 });
if (qb('streak', false)) knobs.film.streak = 0.25;
let lut = qb('grade', false) ? createLookLut('tealOrange') : null;
const debugView = { view: (q.get('lensdebug') ?? 'none') as 'none' | 'velocity' | 'trust' | 'reactive' };

function createSlot(mode: Mode): Slot {
  const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: night ? 1.6 : 1 });
  let lens: Lens | null = null;
  if (mode === 'taa' || mode === 'upscale') {
    lens = Lens.install(pipeline, { quality: mode === 'upscale' ? state.tier : 'native' });
    if (state.dynamic && mode === 'upscale') lens.setTargetFps(state.targetFps);
  } else {
    pipeline.renderScale = mode === 'bilinear' ? 0.5 : mode === 'ssaa' ? 2 : 1;
  }
  return { pipeline, lens };
}

// full=1: one pipeline with Lumina + Atmos + Lens; modes reconfigure that single Lens
let fullSlot: Slot | null = null;
let atmos: { exposureBias: number } | null = null;
// other plugins' GPU profilers (they do not check for an already-open query, so they must be
// paused on frames where the demo wraps the whole pipeline in one timer query)
const pluginTimers: Array<{ enabled: boolean }> = [];
if (full) {
  const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: 1 });
  try {
    const { Lumina } = await import('@threejs-nextgen/lumina');
    const lumina = await Lumina.create(pipeline, { quality: 'high' });
    lumina.sun = world.sun;
    const prof = (lumina as unknown as { profiler?: { enabled: boolean } }).profiler;
    if (prof) pluginTimers.push(prof);
  } catch (e) {
    console.warn('[lens demo] Lumina unavailable:', e);
  }
  const { Atmos } = await import('@threejs-nextgen/atmos');
  const a = await Atmos.create(pipeline, scene, { quality: 'high', preset: (q.get('preset') as never) ?? 'goldenHour', sunLight: world.sun });
  atmos = a;
  pluginTimers.push(a.gpuTimer);
  const lens = Lens.install(pipeline, { quality: state.tier });
  fullSlot = { pipeline, lens };
  state.split = false;
  (window as unknown as Record<string, unknown>).atmos = a;
}

function slot(mode: Mode): Slot {
  if (fullSlot) {
    const lens = fullSlot.lens!;
    const on = mode === 'taa' || mode === 'upscale';
    if (lens.enabled !== on) { lens.enabled = on; lens.reset(); }
    const tier: LensQuality = mode === 'upscale' ? state.tier : 'native';
    if (on && lens.quality !== tier) lens.quality = tier;
    if (!on) fullSlot.pipeline.renderScale = mode === 'bilinear' ? 0.5 : mode === 'ssaa' ? 2 : 1;
    return fullSlot;
  }
  let s = slots.get(mode);
  if (!s) { s = createSlot(mode); slots.set(mode, s); }
  return s;
}

function applyKnobs(lens: Lens): void {
  Object.assign(lens.taa, knobs.taa);
  lens.debugView = debugView.view;
  Object.assign(lens.dof, knobs.dof);
  Object.assign(lens.motionBlur, knobs.motionBlur);
  Object.assign(lens.exposure, knobs.exposure);
  Object.assign(lens.grading, knobs.grading);
  Object.assign(lens.film, knobs.film);
  lens.grading.lut = lut;
}

// quality tiers + governor on the upscale pipeline. The page's knobs are copied into Lens every
// frame, so the tier-driven ones are synced into the knobs.
{
  const governed = fullSlot ?? slot('upscale');
  setupQuality(demo, governed.pipeline, {
    default: q.has('tier') || q.has('dyn') || q.has('split') ? 'off' : 'auto',
    onTier: (t) => {
      const lt = LENS_TIERS[t];
      if (!q.has('lowq')) knobs.taa.lowQuality = lt.lowQualityTaa;
      knobs.dof.samples = lt.dofSamples;
      knobs.motionBlur.samples = lt.mbSamples;
    },
  });
}

// ------------------------------------------------------------------------------------------
// Split overlay + loupes
// ------------------------------------------------------------------------------------------
const css = document.createElement('style');
css.textContent = `
.lens-overlay{position:fixed;inset:0;pointer-events:none;z-index:2}
.lens-overlay canvas{position:absolute;left:0;top:0;width:100%;height:100%}
.lens-divider{position:fixed;top:0;bottom:0;width:3px;margin-left:-1px;background:#fff8;z-index:3;cursor:ew-resize;pointer-events:auto}
.lens-divider::after{content:'';position:absolute;top:50%;left:-9px;width:21px;height:42px;margin-top:-21px;border-radius:6px;background:#fffc}
.lens-tag{position:fixed;top:118px;z-index:3;font:600 13px system-ui;color:#fff;background:#000a;padding:4px 9px;border-radius:5px;pointer-events:none}
.lens-loupes{position:fixed;right:270px;bottom:64px;z-index:3;display:flex;gap:8px;pointer-events:none}
.lens-loupe{display:flex;flex-direction:column;align-items:center;font:600 12px system-ui;color:#fff;background:#000a;padding:6px;border-radius:6px}
.lens-loupe canvas{width:220px;height:220px;image-rendering:pixelated;border:1px solid #fff4}
.lens-mark{position:fixed;width:20px;height:20px;margin:-10px 0 0 -10px;border:2px solid #ff0b;z-index:3;pointer-events:none}
.ng-noui .lens-divider,.ng-noui .lens-tag,.ng-noui .lens-loupes,.ng-noui .lens-mark{display:none}
`;
document.head.appendChild(css);
const overlay = document.createElement('div');
overlay.className = 'lens-overlay';
const overlayCanvas = document.createElement('canvas');
overlay.appendChild(overlayCanvas);
document.body.appendChild(overlay);
const octx = overlayCanvas.getContext('2d')!;
const divider = document.createElement('div');
divider.className = 'lens-divider';
document.body.appendChild(divider);
const tagA = document.createElement('div');
const tagB = document.createElement('div');
tagA.className = tagB.className = 'lens-tag';
document.body.append(tagA, tagB);
const mark = document.createElement('div');
mark.className = 'lens-mark';
document.body.appendChild(mark);
const loupes = document.createElement('div');
loupes.className = 'lens-loupes';
document.body.appendChild(loupes);
function makeLoupe(): { el: HTMLDivElement; label: HTMLSpanElement; ctx: CanvasRenderingContext2D } {
  const el = document.createElement('div');
  el.className = 'lens-loupe';
  const c = document.createElement('canvas');
  c.width = c.height = 240;
  const label = document.createElement('span');
  el.append(c, label);
  loupes.appendChild(el);
  const ctx = c.getContext('2d')!;
  ctx.imageSmoothingEnabled = false;
  return { el, label, ctx };
}
const loupeA = makeLoupe();
const loupeB = makeLoupe();
const loupePt = (q.get('loupe') ?? '0.56,0.21').split(',').map(Number) as [number, number];

let dragging = false;
divider.addEventListener('pointerdown', (e) => { dragging = true; divider.setPointerCapture(e.pointerId); e.stopPropagation(); });
divider.addEventListener('pointermove', (e) => { if (dragging) state.splitX = Math.min(Math.max(e.clientX / window.innerWidth, 0.02), 0.98); });
divider.addEventListener('pointerup', () => { dragging = false; });
renderer.domElement.addEventListener('dblclick', (e) => { loupePt[0] = e.clientX / window.innerWidth; loupePt[1] = e.clientY / window.innerHeight; });
window.addEventListener('keydown', (e) => {
  if (e.key === 'l' || e.key === 'L') loupeFollow = !loupeFollow;
  const i = Number(e.key) - 1;
  if (i >= 0 && i < MODES.length) { state.mode = MODES[i]; state.split = false; }
});
let loupeFollow = false;
window.addEventListener('pointermove', (e) => {
  if (loupeFollow) { loupePt[0] = e.clientX / window.innerWidth; loupePt[1] = e.clientY / window.innerHeight; }
});

function grab(target: CanvasRenderingContext2D): void {
  const cv = renderer.domElement;
  const src = 240 / state.zoom;
  const x = loupePt[0] * cv.width - src / 2, y = loupePt[1] * cv.height - src / 2;
  target.drawImage(cv, x, y, src, src, 0, 0, 240, 240);
}

// ------------------------------------------------------------------------------------------
// GPU timing: frame-level (per pipeline) and Lens per-pass alternate frames (queries can't nest)
// ------------------------------------------------------------------------------------------
const frameTimer = new GpuTimer(renderer);
const gpuMode = q.get('gpu') ?? 'both';
let frameNo = 0;

function renderMode(mode: Mode, timeFrame: boolean): Slot {
  const s = slot(mode);
  if (s.lens) applyKnobs(s.lens);
  const began = timeFrame && frameTimer.begin(`frame.${mode}`);
  s.pipeline.render(scene, camera);
  if (began) frameTimer.end();
  return s;
}

// ------------------------------------------------------------------------------------------
// GUI
// ------------------------------------------------------------------------------------------
const fC = gui.addFolder('Compare');
fC.add(state, 'mode', MODES).name('mode (1-5)').listen();
fC.add(state, 'split').name('split view').listen();
fC.add(state, 'a', MODES).name('left');
fC.add(state, 'b', MODES).name('right');
fC.add(state, 'splitX', 0.02, 0.98).name('split position').listen();
fC.add(state, 'zoom', 2, 12, 1).name('loupe zoom');
fC.add({ follow: () => { loupeFollow = !loupeFollow; } }, 'follow').name('loupe follows mouse (L)');
const fQ = gui.addFolder('Upscaler');
fQ.add(state, 'tier', ['performance', 'balanced', 'quality', 'ultraQuality', 'native']).name('quality tier').onChange((t: LensQuality) => {
  const s = fullSlot ?? slots.get('upscale');
  if (s?.lens) s.lens.quality = t;
});
fQ.add(state, 'dynamic').name('dynamic resolution').onChange((v: boolean) => {
  const s = fullSlot ?? slots.get('upscale');
  s?.lens?.setTargetFps(v ? state.targetFps : undefined);
});
fQ.add(state, 'targetFps', 30, 360, 1).onChange((v: number) => {
  const s = fullSlot ?? slots.get('upscale');
  if (state.dynamic) s?.lens?.setTargetFps(v);
});
const fT = gui.addFolder('TAA');
fT.add(knobs.taa, 'sharpness', 0, 1);
fT.add(knobs.taa, 'upscaleSharpening', 0, 2).name('extra sharpening / upscale');
fT.add(knobs.taa, 'kernelSharpness', 1, 4).name('reconstruction kernel sharpness');
fT.add(knobs.taa, 'lowQuality').name('low-quality resolve (potato)');
fT.add(debugView, 'view', ['none', 'velocity', 'trust', 'reactive']).name('debug view');
fT.add(knobs.taa, 'maxWeight', 2, 32).name('history weight');
fT.add(knobs.taa, 'clipGamma', 0.75, 2.5);
fT.add(knobs.taa, 'antiFlicker', 0, 4);
fT.add(knobs.taa, 'specularClip', 0, 1).name('gloss clip (G-buffer)');
fT.add(knobs.taa, 'reactive', 0, 2).name('overlay reactive');
fT.add(knobs.taa, 'disocclusion', 0, 1);
fT.add(knobs.taa, 'objectMotion').name('object motion vectors');
fT.add(knobs.taa, 'lockThreshold', 0, 0.5).name('thin-feature locks');
fT.add(knobs.taa, 'mipBias', -2, 1).name('extra mip bias');
const fD = gui.addFolder('Depth of field');
fD.add(knobs.dof, 'enabled');
fD.add(knobs.dof, 'autofocus');
fD.add(knobs.dof, 'focusDistance', 0.5, 100);
fD.add(knobs.dof, 'fStop', 0.7, 16);
fD.add(knobs.dof, 'maxRadius', 4, 48);
fD.add(knobs.dof, 'samples', 16, 128, 1);
const fM = gui.addFolder('Motion blur');
fM.add(knobs.motionBlur, 'enabled');
fM.add(knobs.motionBlur, 'shutter', 0, 1);
fM.add(knobs.motionBlur, 'referenceFps', 0, 240, 1).name('reference fps (0=real)');
fM.add(knobs.motionBlur, 'samples', 4, 32, 1);
const fE = gui.addFolder('Exposure + grading');
fE.add(knobs.exposure, 'auto').name('auto exposure');
fE.add(knobs.exposure, 'strength', 0, 1);
fE.add(knobs.exposure, 'compensation', -3, 3);
fE.add(knobs.grading, 'temperature', -100, 100);
fE.add(knobs.grading, 'tint', -100, 100);
fE.add(knobs.grading, 'contrast', 0.5, 1.6);
fE.add(knobs.grading, 'saturation', 0, 2);
fE.add(state, 'look', ['none', 'tealOrange', 'warm', 'cool', 'bleach', 'fade']).name('LUT look').onChange((v: LutLook | 'none') => {
  lut?.dispose();
  lut = v === 'none' ? null : createLookLut(v);
});
fE.add(knobs.grading, 'lutIntensity', 0, 1);
const fF = gui.addFolder('Film');
fF.add(knobs.film, 'chromaticAberration', 0, 1);
fF.add(knobs.film, 'vignette', 0, 1);
fF.add(knobs.film, 'grain', 0, 0.3);
fF.add(knobs.film, 'streak', 0, 1).name('anamorphic streak');
const fS = gui.addFolder('Scene');
fS.add(state, 'anim').name('animate objects');
fS.add(state, 'move').name('camera strafe');
for (const f of [fT, fD, fM, fE, fF]) f.close();

// ------------------------------------------------------------------------------------------
// Loop
// ------------------------------------------------------------------------------------------
const freeze = q.has('freeze') ? qn('freeze', 0) : null;
let animT = freeze ?? 0;
const base = new Vector3().fromArray(cam[0]);
const baseTarget = new Vector3().fromArray(cam[1]);
let moveT = 0;
const fmt = (v: number) => Number(v.toFixed(3));

demo.start((dt) => {
  frameNo++;
  if (state.anim && freeze === null) animT += dt;
  world.update(animT, state.anim && freeze === null ? dt : 0);
  if (state.move) {
    moveT += dt;
    const s = Math.sin(moveT * 0.6) * 2.5;
    camera.position.set(base.x + s, base.y, base.z);
    controls.target.set(baseTarget.x + s, baseTarget.y, baseTarget.z);
  }

  const timePasses = gpuMode === 'passes' || (gpuMode === 'both' && frameNo % 2 === 1);
  const timeFrame = gpuMode === 'frame' || (gpuMode === 'both' && frameNo % 2 === 0);
  for (const s of slots.values()) if (s.lens) s.lens.timer.enabled = timePasses;
  if (fullSlot?.lens) fullSlot.lens.timer.enabled = timePasses;
  for (const t of pluginTimers) t.enabled = !timeFrame;
  frameTimer.poll();

  const W = window.innerWidth, H = window.innerHeight;
  if (state.split && !full) {
    // A full frame -> copy its left part to the overlay + loupe A; then B full frame + loupe B
    renderMode(state.a, timeFrame);
    const cv = renderer.domElement;
    if (overlayCanvas.width !== cv.width || overlayCanvas.height !== cv.height) { overlayCanvas.width = cv.width; overlayCanvas.height = cv.height; }
    const sx = Math.round(state.splitX * cv.width);
    octx.clearRect(0, 0, cv.width, cv.height);
    octx.drawImage(cv, 0, 0, sx, cv.height, 0, 0, sx, cv.height);
    grab(loupeA.ctx);
    renderMode(state.b, timeFrame);
    grab(loupeB.ctx);
    overlay.style.display = '';
    divider.style.display = '';
    divider.style.left = `${state.splitX * W}px`;
    tagA.style.display = tagB.style.display = '';
    tagA.textContent = LABEL[state.a];
    tagB.textContent = LABEL[state.b];
    tagA.style.left = `${Math.max(8, state.splitX * W - tagA.offsetWidth - 12)}px`;
    tagB.style.left = `${state.splitX * W + 12}px`;
    loupeA.el.style.display = '';
    loupeA.label.textContent = LABEL[state.a];
    loupeB.label.textContent = LABEL[state.b];
  } else {
    renderMode(state.mode, timeFrame);
    grab(loupeB.ctx);
    overlay.style.display = 'none';
    divider.style.display = 'none';
    tagB.style.display = '';
    tagA.style.display = 'none';
    tagB.textContent = LABEL[state.mode];
    tagB.style.left = '12px';
    loupeA.el.style.display = 'none';
    loupeB.label.textContent = LABEL[state.mode];
  }
  mark.style.left = `${loupePt[0] * W}px`;
  mark.style.top = `${loupePt[1] * H}px`;

  // ---- HUD ----
  const shown: Mode[] = state.split && !full ? [state.a, state.b] : [state.mode];
  for (const m of shown) {
    const v = frameTimer.ms.get(`frame.${m}`);
    if (v !== undefined) demo.stat(`gpu ${m} ms`, fmt(v));
  }
  const ls = (fullSlot ?? slots.get(shown[shown.length - 1]) ?? slots.get('upscale'))?.lens;
  if (ls) {
    const st = ls.stats;
    demo.stat('internal', st.internal);
    demo.stat('output', st.output);
    demo.stat('scale', fmt(st.renderScale));
    demo.stat('phases', st.phases);
    demo.stat('moving objs', st.movingObjects);
    demo.stat('lens taa ms', fmt(st.taaMs));
    demo.stat('lens camera ms', fmt(st.cameraMs));
    for (const k of ['lens.velocity', 'lens.motion', 'lens.taa', 'lens.final', 'lens.dof', 'lens.mb', 'lens.finish']) {
      const v = st.gpu[k];
      if (v !== undefined) demo.stat(k.replace('lens.', 'ms '), fmt(v));
    }
  }
  if (atmos) demo.stat('atmos', 'on');
});

Object.assign(window as unknown as Record<string, unknown>, { state, knobs, slots, camera, controls, world, frameTimer });
