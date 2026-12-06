/**
 * Strata demo: a desert sculpture park of procedurally generated, multi-million-triangle rocks,
 * spires, rings and mesas, scattered by the hundreds (1-2 billion source triangles) and rendered
 * through Strata's cluster-DAG cut (a few million triangles, one draw per asset).
 *
 * URL params: strata=0|1  debug=clusters|lod|wireframe  freeze=1  error=<px>  budget=<tris>
 *             instances=<scale>  detail=<scale>  subset=1  cam=near|mid|far|top  shadows=0
 *             prepass=1  hyst=<h>  nocache=1  cull=0  backface=0  shadowcull=0
 *             shadowscale=<x>  async=1 (selection in a worker)
 */
import {
  CameraHelper,
  CanvasTexture,
  Color,
  DirectionalLight,
  FogExp2,
  HemisphereLight,
  MathUtils,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  PCFShadowMap,
  PerspectiveCamera,
  PlaneGeometry,
  Quaternion,
  RepeatWrapping,
  SRGBColorSpace,
  Vector3,
  Box3,
  Group,
  type Object3D,
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { NextGenPipeline, type Effect } from '@threejs-nextgen/core';
import { Strata, StrataMesh, clearStrataCache, type StrataAsset, type StrataDebugMode, type ProceduralKind } from '@threejs-nextgen/strata';
import { createDemo } from '../shared/demo';

const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);
const flag = (k: string, d: boolean) => (q.has(k) ? q.get(k) !== '0' && q.get(k) !== 'false' : d);

const demo = createDemo({
  title: 'Strata',
  subtitle: 'Virtualized micro-polygon geometry: a billion-triangle sculpture park, cut per frame from a cluster DAG in WASM and drawn with one multi-draw per asset.',
  fov: 50,
  near: 0.05,
  far: 4000,
});
const { renderer, scene, camera, controls, gui } = demo;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFShadowMap;

const pipeline = new NextGenPipeline(renderer, { toneMapping: 'agx', exposure: 1.05 });
// A do-nothing effect that requests the core depth prepass, so the A/B of StrataMesh inside the
// prepass (MeshDepthMaterial swap) can be verified live.
const prepassProbe: Effect = { name: 'prepass-probe', enabled: flag('prepass', false), needsDepthPrepass: true, dispose() {} };
pipeline.addEffect(prepassProbe);

// ------------------------------------------------------------------------------------------
// environment
// ------------------------------------------------------------------------------------------
const skyColor = new Color(0.62, 0.68, 0.78);
scene.background = skyColor.clone();
scene.fog = new FogExp2(new Color(0.7, 0.66, 0.62), 0.0022);

const hemi = new HemisphereLight(new Color(0.75, 0.82, 1.0), new Color(0.55, 0.42, 0.3), 0.9);
scene.add(hemi);
const sun = new DirectionalLight(new Color(1.0, 0.86, 0.7), 3.2);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.bias = -0.0002;
sun.shadow.normalBias = 0.03;
const sunDir = new Vector3(-0.55, 0.42, -0.72).normalize();
const SH = 70;
Object.assign(sun.shadow.camera, { left: -SH, right: SH, top: SH, bottom: -SH, near: 1, far: 600 });
scene.add(sun, sun.target);

function sandTexture(): CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const g = c.getContext('2d')!;
  const img = g.createImageData(512, 512);
  let s = 1234567;
  const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let i = 0; i < 512 * 512; i++) {
    const x = i % 512;
    const y = (i / 512) | 0;
    // tileable (integer frequencies over 512 px), wandering dune ripples
    const T = (Math.PI * 2) / 512;
    const ripple = Math.sin(T * (23 * x + 4 * y) + 1.6 * Math.sin(T * 3 * y) + 1.1 * Math.sin(T * (2 * x + 5 * y))) * 0.5 + 0.5;
    const v = 0.82 + 0.1 * ripple + 0.12 * (rnd() - 0.5);
    img.data[i * 4] = 205 * v;
    img.data[i * 4 + 1] = 170 * v;
    img.data[i * 4 + 2] = 128 * v;
    img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const t = new CanvasTexture(c);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.repeat.set(500, 500);
  t.colorSpace = SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
const ground = new Mesh(new PlaneGeometry(4000, 4000), new MeshStandardMaterial({ map: sandTexture(), roughness: 0.95 }));
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);

// ------------------------------------------------------------------------------------------
// camera presets
// ------------------------------------------------------------------------------------------
const presets: Record<string, [number[], number[]]> = {
  near: [[3.2, 1.6, 4.4], [0.4, 1.3, 0]],
  mid: [[22, 9, 30], [0, 2.5, 0]],
  far: [[95, 42, 125], [0, 0, -10]],
  top: [[0.01, 260, 0], [0, 0, 0]],
  ground: [[-14, 1.2, 22], [6, 3, -10]],
};
function setCam(name: string) {
  const p = presets[name] ?? presets.mid;
  camera.position.set(p[0][0], p[0][1], p[0][2]);
  controls.target.set(p[1][0], p[1][1], p[1][2]);
  controls.update();
}
setCam(q.get('cam') ?? 'mid');

// ------------------------------------------------------------------------------------------
// progress overlay
// ------------------------------------------------------------------------------------------
const overlay = document.createElement('div');
overlay.style.cssText =
  'position:fixed;right:16px;bottom:12px;z-index:6;font:11px/1.5 ui-monospace,Menlo,monospace;background:#000a;backdrop-filter:blur(8px);padding:8px 12px;border-radius:8px;border:1px solid #fff1;min-width:300px';
document.body.appendChild(overlay);
const bars = new Map<string, HTMLDivElement>();
function setProgress(name: string, p: number, label: string) {
  let el = bars.get(name);
  if (!el) {
    el = document.createElement('div');
    overlay.appendChild(el);
    bars.set(name, el);
  }
  const pct = Math.round(p * 100);
  el.innerHTML = `<div style="display:flex;justify-content:space-between;gap:12px"><span>${name}</span><span style="opacity:.7">${label}</span></div><div style="height:3px;background:#fff2;border-radius:2px;margin:2px 0 6px"><div style="height:3px;width:${pct}%;background:var(--ng-accent);border-radius:2px"></div></div>`;
}

const fmt = (n: number) => (n >= 1e9 ? (n / 1e9).toFixed(2) + ' B' : n >= 1e6 ? (n / 1e6).toFixed(2) + ' M' : n >= 1e3 ? (n / 1e3).toFixed(1) + ' k' : String(Math.round(n)));

// ------------------------------------------------------------------------------------------
// strata
// ------------------------------------------------------------------------------------------
const strata = await Strata.create({ cache: !flag('nocache', false) });
(window as unknown as { __strata: Strata }).__strata = strata;
// for scripted measurements (scripts/shot.mjs --eval): GPU-synchronised frame timing
(window as unknown as { __strataBench: (n: number) => object }).__strataBench = (n: number) => {
  const gl = renderer.getContext();
  const px = new Uint8Array(4);
  const t: number[] = [];
  const sel: number[] = [];
  // synchronous selection: this loop never yields, so worker results could not arrive
  const prevAsync = strata.asyncSelection;
  strata.asyncSelection = false;
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    strata.update(camera, renderer);
    sel.push(strata.stats.selectionMs);
    pipeline.render(scene, camera);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); // wait for the GPU
    t.push(performance.now() - t0);
  }
  strata.asyncSelection = prevAsync;
  const med = (a: number[]) => a.slice().sort((x, y) => x - y)[a.length >> 1];
  return { frameMsMedian: med(t), frameMsMin: Math.min(...t), selectMsMedian: med(sel), drawn: strata.stats.drawnTriangles, shadow: strata.stats.shadowTriangles };
};
strata.enabled = flag('strata', true);
strata.pixelError = num('error', 1);
strata.triangleBudget = num('budget', 0);
strata.hysteresis = num('hyst', 0.15);
strata.frustumCulling = flag('cull', true);
strata.backfaceCulling = flag('backface', true);
strata.shadows = flag('shadows', true);
strata.debug = (q.get('debug') as StrataDebugMode) ?? 'none';
sun.castShadow = strata.shadows;
// cull the shadow cut against the sun's shadow camera (LOD still comes from the main camera)
strata.shadowLight = flag('shadowcull', true) ? sun : null;
strata.shadowErrorScale = num('shadowscale', 2);
strata.asyncSelection = flag('async', true); // measured win: ~4 ms of main-thread selection per frame moves to a worker

const detail = num('detail', 1);
interface Kind {
  name: string;
  kind: ProceduralKind;
  seed: number;
  tris: number;
  base: number; // instance count at scale 1
  radius: number; // footprint radius at scale 1
  scale: [number, number];
  ring: [number, number]; // placement radius range
  tilt: number;
  stretch?: [number, number, number];
}
const kinds: Kind[] = [
  { name: 'boulder A', kind: 'boulder', seed: 3, tris: 2_500_000, base: 260, radius: 1.3, scale: [0.5, 3.2], ring: [3, 150], tilt: 0.25 },
  { name: 'boulder B', kind: 'boulder', seed: 17, tris: 2_500_000, base: 260, radius: 1.3, scale: [0.5, 3.0], ring: [3, 150], tilt: 0.3 },
  { name: 'spire', kind: 'spire', seed: 5, tris: 3_000_000, base: 70, radius: 0.7, scale: [0.8, 4.5], ring: [6, 150], tilt: 0.06 },
  { name: 'ring', kind: 'ring', seed: 9, tris: 2_000_000, base: 18, radius: 1.5, scale: [1.2, 3.2], ring: [9, 120], tilt: 0.0 },
  { name: 'mesa', kind: 'terrain', seed: 11, tris: 4_000_000, base: 14, radius: 40, scale: [1, 1], ring: [170, 330], tilt: 0.0, stretch: [42, 34, 42] },
];

const material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.88, metalness: 0.0 });
const meshes: StrataMesh[] = [];
const transforms: Matrix4[][] = [];
const assets: StrataAsset[] = [];
let totalBuildMs = 0;
let maxBuildMs = 0;
let anyCached = false;

// deterministic scatter with rejection against already placed footprints (central first)
function scatter(): void {
  let s = 99991;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const placed: Array<[number, number, number]> = [];
  const free = (x: number, z: number, r: number) => placed.every(([px, pz, pr]) => (x - px) ** 2 + (z - pz) ** 2 > (r + pr) ** 2);
  kinds.forEach((k, ki) => {
    const list: Matrix4[] = [];
    const max = Math.ceil(k.base * 2);
    // hero pieces near the origin for the 'near' / 'mid' presets
    if (ki === 2) list.push(compose(0, 0, 0, 0.2, 0, 3.4, 1, 0));
    if (ki === 0) list.push(compose(-3.5, 0, 3.0, 1.1, 0.08, 2.2, 1, 0));
    if (ki === 3) list.push(compose(9, 0, -6, 0.6, 0, 2.4, 1, 0));
    for (const m of list) placed.push([m.elements[12], m.elements[14], k.radius * 2.2]);
    let tries = 0;
    while (list.length < max && tries++ < max * 60) {
      const t = rnd();
      const r = k.ring[0] + (k.ring[1] - k.ring[0]) * Math.sqrt(t);
      const a = rnd() * Math.PI * 2;
      const x = Math.cos(a) * r;
      const z = Math.sin(a) * r;
      const sc = k.scale[0] * Math.pow(k.scale[1] / k.scale[0], Math.pow(rnd(), 1.6));
      if (!free(x, z, k.radius * sc)) continue;
      placed.push([x, z, k.radius * sc]);
      list.push(compose(x, 0, z, rnd() * Math.PI * 2, (rnd() - 0.5) * k.tilt, sc, rnd(), ki));
    }
    // central first: low instance counts / A-B subsets stay around the camera
    list.sort((a, b) => Math.hypot(a.elements[12], a.elements[14]) - Math.hypot(b.elements[12], b.elements[14]));
    transforms.push(list);
  });
}
const _q = new Quaternion();
function compose(x: number, y: number, z: number, yaw: number, tilt: number, s: number, r: number, ki: number): Matrix4 {
  const k = kinds[ki];
  const st = k.stretch ?? [1, 1, 1];
  const m = new Matrix4();
  _q.setFromAxisAngle(new Vector3(Math.cos(r * 6.28), 0, Math.sin(r * 6.28)), tilt);
  const yawQ = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), yaw);
  m.compose(new Vector3(x, y - (k.kind === 'boulder' ? 0.08 * s : 0), z), _q.multiply(yawQ), new Vector3(s * st[0], s * st[1], s * st[2]));
  return m;
}
scatter();

const params = {
  strata: strata.enabled,
  pixelError: strata.pixelError,
  budgetOn: strata.triangleBudget > 0,
  budget: strata.triangleBudget > 0 ? strata.triangleBudget : 4_000_000,
  hysteresis: strata.hysteresis,
  freeze: false,
  frustum: strata.frustumCulling,
  backface: strata.backfaceCulling,
  shadows: strata.shadows,
  shadowCull: strata.shadowLight !== null,
  shadowScale: strata.shadowErrorScale,
  async: strata.asyncSelection,
  debug: strata.debug,
  instances: num('instances', 1),
  subset: flag('subset', false),
  prepass: prepassProbe.enabled,
  camera: q.get('cam') ?? 'mid',
};

/** Instance count per kind for the current settings (A/B subset caps full-res triangles). */
function countFor(ki: number): number {
  const k = kinds[ki];
  const n = Math.min(transforms[ki].length, Math.round(k.base * params.instances));
  if (params.subset || !params.strata) {
    // a fixed central subset, identical for Strata on/off: ~120M full-res triangles in total
    const caps = [16, 16, 6, 3, 1];
    return Math.min(n, caps[ki]);
  }
  return n;
}
function applyInstances(): void {
  meshes.forEach((m, ki) => {
    if (!m) return;
    const n = Math.max(1, countFor(ki));
    m.setInstanceCount(n);
    for (let i = 0; i < n; i++) m.setMatrixAt(i, transforms[ki][i]);
    m.visible = countFor(ki) > 0;
  });
}

// build everything in parallel (workers), add meshes as they arrive
const t0 = performance.now();
await Promise.all(
  kinds.map(async (k, ki) => {
    const tris = Math.round(k.tris * detail);
    setProgress(k.name, 0, `${fmt(tris)} tris · queued`);
    const asset = await strata.generate(
      { kind: k.kind, seed: k.seed, triangles: tris },
      { onProgress: (p, stage) => setProgress(k.name, p, `${fmt(tris)} tris · ${stage}`) },
    );
    assets[ki] = asset;
    totalBuildMs += asset.info.buildMs;
    maxBuildMs = Math.max(maxBuildMs, asset.info.buildMs);
    anyCached ||= asset.info.cached;
    const mesh = new StrataMesh(asset, material, 1);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.name = k.name;
    meshes[ki] = mesh;
    scene.add(mesh);
    applyInstances();
    const i = asset.info;
    setProgress(
      k.name,
      1,
      `${fmt(i.weldedTriangles)} → ${i.clusterCount.toLocaleString()} clusters · ${i.levels} lv · ${i.cached ? 'cache' : (i.buildMs / 1000).toFixed(1) + ' s'}`,
    );
  }),
);
const wallMs = performance.now() - t0;
setTimeout(() => (overlay.style.opacity = '0.55'), 4000);

// ------------------------------------------------------------------------------------------
// GUI
// ------------------------------------------------------------------------------------------
const fs = gui.addFolder('Strata');
fs.add(params, 'strata').name('enabled (off = brute force)').onChange((v: boolean) => {
  strata.enabled = v;
  applyInstances();
});
fs.add(params, 'pixelError', 0.25, 16, 0.25).name('pixel error').onChange((v: number) => (strata.pixelError = v));
fs.add(params, 'budgetOn').name('triangle budget mode').onChange((v: boolean) => (strata.triangleBudget = v ? params.budget : 0));
fs.add(params, 'budget', 250_000, 30_000_000, 250_000).name('budget (tris)').onChange((v: number) => {
  if (params.budgetOn) strata.triangleBudget = v;
});
fs.add(params, 'hysteresis', 0, 0.6, 0.01).onChange((v: number) => (strata.hysteresis = v));
fs.add(params, 'freeze').name('freeze cut').onChange((v: boolean) => setFreeze(v));
fs.add(params, 'frustum').name('frustum culling').onChange((v: boolean) => (strata.frustumCulling = v));
fs.add(params, 'backface').name('cone backface culling').onChange((v: boolean) => (strata.backfaceCulling = v));
fs.add(params, 'shadows').name('shadows').onChange((v: boolean) => {
  strata.shadows = v;
  sun.castShadow = v;
});
fs.add(params, 'shadowCull').name('shadow frustum culling').onChange((v: boolean) => (strata.shadowLight = v ? sun : null));
fs.add(params, 'shadowScale', 1, 8, 0.25).name('shadow error scale').onChange((v: number) => (strata.shadowErrorScale = v));
fs.add(params, 'async').name('selection in worker').onChange((v: boolean) => (strata.asyncSelection = v));
const fv = gui.addFolder('View');
fv.add(params, 'debug', ['none', 'clusters', 'lod', 'wireframe']).name('debug view').onChange((v: StrataDebugMode) => (strata.debug = v));
fv.add(params, 'instances', 0, 2, 0.05).name('instance scale').onChange(applyInstances);
fv.add(params, 'subset').name('A/B subset (fair fps)').onChange(applyInstances);
fv.add(params, 'camera', Object.keys(presets)).name('camera preset').onChange(setCam);
fv.add(params, 'prepass').name('core depth prepass').onChange((v: boolean) => (prepassProbe.enabled = v));
fv.add({ clear: () => void clearStrataCache().then(() => location.reload()) }, 'clear').name('clear build cache + reload');

// freeze: keep the cut, show the frozen frustum so you can fly outside it
let frozenHelper: CameraHelper | null = null;
function setFreeze(v: boolean) {
  strata.freeze = v;
  if (frozenHelper) {
    scene.remove(frozenHelper);
    frozenHelper.dispose();
    frozenHelper = null;
  }
  if (v) {
    const c = (camera as PerspectiveCamera).clone();
    c.far = 160;
    c.updateProjectionMatrix();
    c.updateMatrixWorld();
    frozenHelper = new CameraHelper(c);
    scene.add(frozenHelper);
  }
}

// ------------------------------------------------------------------------------------------
// drag & drop a .glb to virtualize it
// ------------------------------------------------------------------------------------------
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', async (e) => {
  e.preventDefault();
  const file = e.dataTransfer?.files?.[0];
  if (!file || !/\.(glb|gltf)$/i.test(file.name)) return;
  await virtualizeGlb(await file.arrayBuffer(), file.name);
});

async function virtualizeGlb(data: ArrayBuffer, name: string): Promise<void> {
  overlay.style.opacity = '1';
  setProgress(name, 0, 'loading');
  const gltf = await new GLTFLoader().parseAsync(data, '');
  const root: Object3D = gltf.scene;
  const box = new Box3().setFromObject(root);
  const size = box.getSize(new Vector3());
  const s = 6 / Math.max(size.x, size.y, size.z, 1e-6);
  const holder = new Group();
  holder.add(root);
  root.position.set(-(box.min.x + box.max.x) / 2, -box.min.y, -(box.min.z + box.max.z) / 2);
  holder.scale.setScalar(s);
  // in front of the orbit target (towards the camera), so it does not sit inside the hero spire
  const toCam = new Vector3().subVectors(camera.position, controls.target).setY(0).normalize().multiplyScalar(5);
  holder.position.set(controls.target.x + toCam.x, 0, controls.target.z + toCam.z);
  scene.add(holder);
  root.traverse((o) => {
    o.castShadow = true;
    o.receiveShadow = true;
  });
  const { meshes: vm, assets: va } = await strata.virtualize(root, {
    minTriangles: 2000,
    onProgress: (p, stage) => setProgress(name, p, stage),
  });
  // meshes sharing a geometry share one asset (one build)
  const unique = [...new Set(va)];
  const tris = unique.reduce((a, x) => a + x.info.weldedTriangles, 0);
  setProgress(name, 1, `${vm.length} meshes · ${unique.length} builds · ${fmt(tris)} tris virtualized`);
  (window as unknown as { __virtualized: object }).__virtualized = { meshes: vm.length, builds: unique.length };
}

// ?glbtest=1: export a dense procedural knot to .glb in memory and run it through the same
// drag-and-drop path (GLTFLoader -> strata.virtualize), to verify it without a binary asset
if (flag('glbtest', false)) {
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js');
  const { TorusKnotGeometry } = await import('three');
  const knot = new Mesh(new TorusKnotGeometry(1, 0.32, 1200, 160), new MeshStandardMaterial({ color: 0x8a9bb0, roughness: 0.35, metalness: 0.6 }));
  knot.name = 'knot';
  // a second node instancing the same glTF mesh: GLTFLoader gives both one BufferGeometry, so
  // virtualize() must build it once
  const knot2 = new Mesh(knot.geometry, knot.material);
  knot2.name = 'knot2';
  knot2.position.set(3.2, 0, 0);
  knot2.scale.setScalar(0.6);
  const pair = new Group();
  pair.add(knot, knot2);
  const glb = (await new GLTFExporter().parseAsync(pair, { binary: true })) as ArrayBuffer;
  await virtualizeGlb(glb, 'knot.glb (2 nodes, 1 mesh, 384k tris)');
}

// ------------------------------------------------------------------------------------------
// frame loop
// ------------------------------------------------------------------------------------------
if (flag('freeze', false)) {
  // let one cut be selected from the preset camera, then freeze and move away
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      params.freeze = true;
      setFreeze(true);
      const back = presets[q.get('freezeCam') ?? 'far'];
      camera.position.set(back[0][0], back[0][1], back[0][2]);
      controls.target.set(back[1][0], back[1][1], back[1][2]);
      controls.update();
    }),
  );
}

// Scripted motion test (scripts/shot.mjs --eval): orbit the camera `deg` degrees per frame for
// `frames` frames (`ms` between frames, so worker results can arrive), with the given selection
// mode. Returns main-thread timings and compares the last frame against a synchronous selection
// for the same camera (holes from a lagging async cut would show up as large pixel differences).
let testing = false;
(window as unknown as { __strataMotionTest: (o: object) => Promise<object> }).__strataMotionTest = async (o: { frames?: number; deg?: number; ms?: number; async?: boolean; guard?: number; show?: boolean }) => {
  const frames = o.frames ?? 90;
  const deg = o.deg ?? 1.5;
  const ms = o.ms ?? 16;
  testing = true;
  const gl = renderer.getContext();
  const W = gl.drawingBufferWidth;
  const H = gl.drawingBufferHeight;
  const read = () => {
    const px = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  };
  const prevAsync = strata.asyncSelection;
  strata.asyncSelection = o.async ?? false;
  const prevGuard = strata.asyncGuardDegrees;
  if (o.guard !== undefined) strata.asyncGuardDegrees = o.guard;
  const tgt = controls.target.clone();
  const off = camera.position.clone().sub(tgt);
  const upd: number[] = [];
  const cpu: number[] = [];
  const tris: number[] = [];
  const ages: number[] = [];
  let a: Uint8Array | null = null;
  for (let i = 0; i < frames; i++) {
    off.applyAxisAngle(new Vector3(0, 1, 0), (deg * Math.PI) / 180);
    camera.position.copy(tgt).add(off);
    camera.lookAt(tgt);
    camera.updateMatrixWorld();
    sun.target.position.set(tgt.x, 0, tgt.z);
    sun.position.copy(sun.target.position).addScaledVector(sunDir, 300);
    const t0 = performance.now();
    strata.update(camera, renderer);
    const t1 = performance.now();
    pipeline.render(scene, camera);
    cpu.push(performance.now() - t0);
    upd.push(t1 - t0);
    tris.push(strata.stats.drawnTriangles);
    ages.push(strata.stats.asyncAgeMs);
    if (i === frames - 1) a = read();
    else await new Promise((r) => setTimeout(r, ms));
  }
  // reference: synchronous selection for exactly the same camera
  strata.asyncSelection = false;
  strata.update(camera, renderer);
  pipeline.render(scene, camera);
  const b = read();
  let big = 0;
  let sum = 0;
  for (let i = 0; i < W * H; i++) {
    const d = Math.abs(a![i * 4] - b[i * 4]) + Math.abs(a![i * 4 + 1] - b[i * 4 + 1]) + Math.abs(a![i * 4 + 2] - b[i * 4 + 2]);
    sum += d;
    if (d > 96) big++;
  }
  if (o.show) {
    // overlay: the tested frame, with pixels that differ from the synchronous reference in magenta
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    c.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;z-index:50;pointer-events:none';
    const g = c.getContext('2d')!;
    const img = g.createImageData(W, H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = ((H - 1 - y) * W + x) * 4;
        const o4 = (y * W + x) * 4;
        const d = Math.abs(a![i] - b[i]) + Math.abs(a![i + 1] - b[i + 1]) + Math.abs(a![i + 2] - b[i + 2]);
        const hot = d > 96;
        img.data[o4] = hot ? 255 : a![i] * 0.5;
        img.data[o4 + 1] = hot ? 0 : a![i + 1] * 0.5;
        img.data[o4 + 2] = hot ? 255 : a![i + 2] * 0.5;
        img.data[o4 + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    document.body.appendChild(c);
  }
  strata.asyncSelection = prevAsync;
  strata.asyncGuardDegrees = prevGuard;
  controls.target.copy(tgt);
  controls.update();
  testing = false;
  const med = (x: number[]) => x.slice(10).sort((p, q) => p - q)[(x.length - 10) >> 1];
  return {
    mode: o.async ? 'async' : 'sync',
    updateMsMedian: med(upd),
    cpuMsMedian: med(cpu),
    drawnMedian: med(tris),
    ageMsMedian: med(ages),
    guardDeg: strata.stats.guardDegrees,
    workerMs: strata.stats.workerSelectionMs,
    pixelsOver96: big,
    pixelFracOver96: big / (W * H),
    meanAbsDiff: sum / (W * H * 3),
  };
};

let fpsAcc = 0;
let fpsFrames = 0;
demo.start((dt) => {
  if (testing) return;
  // keep the sun's shadow frustum centred on what we look at
  const tgt = controls.target;
  sun.target.position.set(tgt.x, 0, tgt.z);
  sun.position.copy(sun.target.position).addScaledVector(sunDir, 300);
  strata.update(camera, renderer);
  pipeline.render(scene, camera);
  fpsAcc += dt;
  fpsFrames++;
  if (fpsAcc > 0.25) {
    const s = strata.stats;
    demo.stat('source tris', fmt(s.sourceTriangles));
    demo.stat('drawn tris', fmt(s.drawnTriangles));
    demo.stat('reduction', s.drawnTriangles > 0 ? `${Math.round(s.sourceTriangles / s.drawnTriangles)}x` : '-');
    demo.stat('clusters', s.drawnClusters);
    demo.stat('draw ranges', s.draws);
    demo.stat('shadow tris', fmt(s.shadowTriangles));
    demo.stat('instances', s.instances);
    demo.stat('select ms', Number(s.selectionMs.toFixed(2)));
    if (strata.asyncSelection) {
      demo.stat('worker ms', Number(s.workerSelectionMs.toFixed(2)));
      demo.stat('cut age ms', Number(s.asyncAgeMs.toFixed(1)));
      demo.stat('guard °', Number(s.guardDegrees.toFixed(2)));
    }
    demo.stat('τ px', Number(s.pixelError.toFixed(2)));
    demo.stat('build', anyCached && totalBuildMs < 1 ? 'cached' : `${(wallMs / 1000).toFixed(1)} s wall`);
    demo.stat('mode', strata.enabled ? (strata.freeze ? 'frozen' : 'strata') : 'brute force');
    fpsAcc = 0;
    fpsFrames = 0;
  }
});
void MathUtils;
