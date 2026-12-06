/**
 * Verdant: open-world terrain and vegetation. One `await Verdant.create(...)` builds an eroded
 * heightfield in a worker (Rust/WASM), the CDLOD terrain, GPU grass, scattered forests with
 * runtime impostors, a lake and terrain-scale sun shadows. Call `verdant.update(camera)` every
 * frame before `pipeline.render`. It is also a prepare-only pipeline Effect that syncs sun and
 * time from `ctx.shared` (Atmos) and renders its shadow maps.
 */
import { Color, Group, Vector3, Vector4, type Camera, type DirectionalLight, type Material, type Scene, type WebGLRenderer } from 'three';
import type { Effect, FrameContext, NextGenPipeline, QualityScalable, QualityTier } from '@threejs-nextgen/core';
import { patchMaterial, QUALITY, SharedUniforms, type Quality, type QualitySettings } from './shared';
import { TerrainMesh, type TerrainData } from './terrain';
import { Grass, type GrassSettings } from './grass';
import { Forest, type SpeciesOptions } from './forest';
import { Shadows } from './shadows';
import { Water } from './water';
import type { VerdantJob, VerdantResult } from './worker';

export interface TerrainOptions {
  /** relief in metres (default 1000) */
  height?: number;
  /** size of the largest landforms in metres (default 2200) */
  featureScale?: number;
  octaves?: number;
  /** 0..1 ridged-multifractal share (sharp peaks) */
  ridges?: number;
  /** 0..1 domain warp */
  warp?: number;
  /** hydraulic erosion droplet multiplier (0 = off) */
  erosion?: number;
  erosionStrength?: number;
  /** thermal erosion iterations */
  thermal?: number;
  /** talus angle in degrees */
  talus?: number;
  /** raise the borders into a rim of mountains (m) */
  edgeRise?: number;
  edgeWidth?: number;
  /** ridged crag relief on steep ground before erosion (0..2, default 1) */
  crags?: number;
  /** fine relief amplitude added after upsampling (m) */
  detail?: number;
  baseHeight?: number;
  /** U-shaped valleys carved along polylines ([x, z, floorHeight] points) */
  valleys?: Array<{ points: Array<[number, number, number]>; width: number; floor?: number }>;
  /** user heightmap (square, row-major, metres × scale) instead of noise */
  heightmap?: { data: Float32Array; scale?: number };
}

export interface RuleOptions {
  snowLine: number;
  snowBlend: number;
  /** slope (1 - n.y) where rock takes over */
  rockSlope: number;
  /** altitude where alpine conditions start (more rock and dirt, drier grass) */
  treeLine: number;
  alpineRange: number;
  /** snow-line difference (m) between slopes facing towards and away from the sun */
  snowAspect: number;
  /** compass direction (degrees, 0 = +X, 90 = +Z) that sunny slopes face; default: the sun's azimuth when Verdant starts */
  sunward: number | null;
}

export interface VerdantOptions {
  quality?: Quality;
  /** override individual tier settings */
  settings?: Partial<QualitySettings>;
  seed?: number;
  /** world size in metres (default 4096) */
  size?: number;
  terrain?: TerrainOptions;
  rules?: Partial<RuleOptions>;
  /** water level in metres, or false (default false) */
  water?: number | false;
  species?: SpeciesOptions[] | false;
  grass?: Partial<GrassSettings> | false;
  /** soft caps: total drawn triangles and vegetation instances */
  budget?: { triangles?: number; instances?: number };
  /** key light used when no Atmos publishes `sunDirection` */
  sun?: DirectionalLight;
  /** needed for impostor baking when created without a pipeline */
  renderer?: WebGLRenderer;
  onProgress?(message: string): void;
}

export interface WindSettings {
  /** degrees, direction the wind blows towards (0 = +X) */
  direction: number;
  /** 0..1 */
  strength: number;
  /** 0..1, how much travelling gusts modulate the wind */
  gustiness: number;
}

const LARCH = { height: 17, crownRatio: 0.19, tier: 0.48, branches: 7, droop: 0.38, profile: 1.05, fullness: 0.62, hang: 0.65, roll: 0.6, lift: 0.18, bark: 'furrowed' as const };
const LARCH_NEEDLES = new Color(0.13, 0.11, 0.025), LARCH_TIPS = new Color(0.4, 0.29, 0.05), LARCH_BARK = new Color(0.16, 0.08, 0.05);

/**
 * A default alpine set: spruce forest on slopes, larches near the tree line and on meadows, birch
 * and sycamore maple on the valley floor and lower slopes, dwarf pines, boulders.
 */
export const ALPINE_SPECIES: SpeciesOptions[] = [
  { name: 'spruce', kind: 'conifer', density: 260, altitude: [0, 560], altitudeFade: 50, maxSlope: 0.36, minSlope: 0.02, ground: 0.4, cluster: { scale: 260, coverage: 0.56, sharpness: 3 }, scale: [0.55, 1.25], spacing: 2.4, shape: { height: 19 },
    tints: [new Color(0.78, 0.92, 0.85), new Color(1.1, 1.06, 0.86)] },
  { name: 'larch', kind: 'conifer', density: 90, altitude: [330, 660], altitudeFade: 50, maxSlope: 0.36, minSlope: 0.02, ground: 0.45, cluster: { scale: 220, coverage: 0.55, sharpness: 2.5 }, scale: [0.6, 1.15], spacing: 2.6, shape: LARCH, needles: LARCH_NEEDLES, tips: LARCH_TIPS, bark: LARCH_BARK,
    tints: [new Color(0.75, 0.95, 0.7), new Color(1.2, 1.0, 0.75)] },
  { name: 'meadow-larch', kind: 'conifer', density: 9, altitude: [0, 520], maxSlope: 0.2, ground: 0.6, cluster: { scale: 150, coverage: 0.7, sharpness: 2 }, scale: [0.7, 1.3], spacing: 6, shape: { ...LARCH, seed: 9 }, needles: LARCH_NEEDLES, tips: LARCH_TIPS, bark: LARCH_BARK, seed: 77,
    tints: [new Color(0.8, 0.95, 0.7), new Color(1.2, 1.0, 0.75)] },
  { name: 'birch', kind: 'broadleaf', density: 26, altitude: [0, 430], altitudeFade: 40, maxSlope: 0.26, ground: 0.5, cluster: { scale: 170, coverage: 0.45, sharpness: 2.5 }, scale: [0.7, 1.2], spacing: 3.5, waterMargin: 0.8,
    broadleaf: { height: 15, bole: 0.32, crownRatio: 0.2, limbs: 8, spread: 0.42, twigs: 4, leafSize: 1.4, weep: 0.55, shell: 170, bark: 'birch' },
    bark: new Color(0.62, 0.6, 0.55), leaves: new Color(0.075, 0.15, 0.03), leavesAlt: new Color(0.32, 0.27, 0.04), tints: [new Color(0.85, 1.0, 0.8), new Color(1.25, 1.05, 0.7)], seed: 31 },
  { name: 'maple', kind: 'broadleaf', density: 12, altitude: [0, 400], altitudeFade: 40, maxSlope: 0.3, ground: 0.45, cluster: { scale: 240, coverage: 0.5, sharpness: 2 }, scale: [0.75, 1.25], spacing: 5, waterMargin: 1.5,
    broadleaf: { height: 16, bole: 0.27, crownRatio: 0.33, limbs: 6, spread: 0.72, twigs: 4, leafSize: 2.1, weep: 0.06, shell: 240, bark: 'smooth' },
    bark: new Color(0.17, 0.16, 0.14), leaves: new Color(0.055, 0.12, 0.022), leavesAlt: new Color(0.2, 0.17, 0.03), tints: [new Color(0.85, 0.98, 0.85), new Color(1.15, 1.05, 0.8)], seed: 53 },
  { name: 'dwarf-pine', kind: 'shrub', density: 140, altitude: [280, 820], maxSlope: 0.42, ground: 0.35, cluster: { scale: 90, coverage: 0.5 }, scale: [0.6, 1.4], spacing: 1.4, impostor: false, cullDistance: 280, needles: new Color(0.03, 0.055, 0.02), tips: new Color(0.07, 0.1, 0.03) },
  { name: 'boulder', kind: 'rock', density: 22, maxSlope: 0.5, ground: 0.25, rockAffinity: 0.85, scale: [0.4, 2.6], spacing: 3, cullDistance: 700, waterMargin: -0.5 },
];

const SPECIES_SLOTS = (s: SpeciesOptions, i: number): Float32Array => {
  const alt = s.altitude ?? [-1e6, 1e6];
  return new Float32Array([
    s.density, alt[0], alt[1], s.altitudeFade ?? 30, s.maxSlope ?? 0.35, 0.05, s.ground ?? 0.4, s.rockAffinity ?? 0,
    s.cluster?.scale ?? 300, s.cluster?.coverage ?? 1, s.cluster?.sharpness ?? 4, s.scale?.[0] ?? 1, s.scale?.[1] ?? 1,
    s.spacing ?? 1.5, (s.waterMargin ?? 1.5), (s.seed ?? i * 7919 + 13), s.align ?? 0, s.snowMax ?? 0.3, s.flowMax ?? 0.85,
    s.minSlope ?? -1, s.sedimentMax ?? 2,
  ]);
};

function makeWorker(): Worker {
  return new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
}
const WASM_URL = new URL('../wasm/verdant.wasm', import.meta.url).href;

type JobIn = VerdantJob extends infer J ? (J extends VerdantJob ? Omit<J, 'id' | 'wasmUrl'> : never) : never;

function run(w: Worker, job: JobIn, transfer: Transferable[] = []): Promise<VerdantResult> {
  return new Promise((resolve, reject) => {
    const onMsg = (ev: MessageEvent<VerdantResult>) => { w.removeEventListener('message', onMsg); resolve(ev.data); };
    w.addEventListener('message', onMsg);
    w.addEventListener('error', (e) => reject(e), { once: true });
    w.postMessage({ ...job, id: 1, wasmUrl: WASM_URL }, transfer);
  });
}

/** Settings fixed by generation (heightfield, CDLOD patch, layer textures): not changed by tier switches. */
const GENERATION_KEYS = ['heightRes', 'erosionRes', 'droplets', 'patch', 'layerRes'] as const;

export class Verdant implements Effect, QualityScalable {
  readonly name = 'verdant';
  enabled = true;
  readonly root = new Group();
  /** current tier (changes with setQualityTier) */
  quality: Quality;
  /** live settings object (shared by every subsystem; mutated in place by setQualityTier) */
  readonly settings: QualitySettings;
  private readonly userSettings: Partial<QualitySettings>;
  private readonly userBudget: { triangles?: number; instances?: number };
  private renderer: WebGLRenderer | null = null;
  readonly shared = new SharedUniforms();
  readonly terrain: TerrainMesh;
  readonly grass: Grass | null;
  readonly forest: Forest | null;
  readonly water: Water | null;
  readonly shadows: Shadows;
  readonly wind: WindSettings = { direction: 30, strength: 0.35, gustiness: 0.6 };
  readonly rules: RuleOptions;
  readonly budget: { triangles: number; instances: number };
  /** key light when Atmos is absent */
  sun: DirectionalLight | null;
  readonly sunDirection = new Vector3(0.4, 0.5, 0.3).normalize();
  readonly sunColor = new Color(3, 3, 3);
  readonly stats = {
    generateMs: 0, scatterMs: 0, layersMs: 0, impostorMs: 0, buildMs: 0,
    terrainPatches: 0, terrainTriangles: 0, grassBlades: 0, trees: 0, impostors: 0, instances: 0, triangles: 0, updateMs: 0,
  };
  waterLevel: number;
  private time = 0;
  private sunwardAuto: number | null = null;
  private jitter = 0;
  private lastT = performance.now();
  private updatedFrame = -1;
  private frame = 0;
  private lastCamera: Camera | null = null;
  private readonly camPos = new Vector3();
  private readonly camDir = new Vector3();

  private constructor(data: TerrainData, opts: VerdantOptions, q: QualitySettings, quality: Quality) {
    this.quality = quality;
    this.settings = q;
    this.userSettings = { ...opts.settings };
    this.userBudget = { ...opts.budget };
    this.sun = opts.sun ?? null;
    this.waterLevel = opts.water === false || opts.water === undefined ? -1e6 : opts.water;
    this.rules = { snowLine: 1e5, snowBlend: 40, rockSlope: 0.32, treeLine: 1e5, alpineRange: 300, snowAspect: 110, sunward: null, ...opts.rules };
    this.budget = { triangles: opts.budget?.triangles ?? Infinity, instances: opts.budget?.instances ?? q.maxInstances };
    this.shared.pcf = q.pcf;
    this.terrain = new TerrainMesh(data, this.shared, q);
    this.root.add(this.terrain.mesh);
    this.grass = opts.grass === false ? null : new Grass(this.shared, q, this.terrain);
    if (this.grass) {
      Object.assign(this.grass.settings, opts.grass ?? {});
      for (const m of this.grass.meshes) this.root.add(m);
    }
    this.forest = opts.species === false ? null : new Forest(this.shared, q, this.terrain);
    if (this.forest) this.root.add(this.forest.group);
    this.water = opts.water === false || opts.water === undefined ? null : new Water(this.shared, data.size, opts.water, this.terrain.uniforms);
    if (this.water) this.root.add(this.water.mesh);
    this.shadows = new Shadows(this.shared, q, this.terrain);
    this.root.name = 'verdant';
    this.syncUniforms();
  }

  /**
   * Generate everything and add it to `scene`. With a pipeline, Verdant also registers itself as a
   * prepare-only Effect (sun sync + shadow maps); without one, call `verdant.prepare` yourself.
   */
  static async create(pipeline: NextGenPipeline | null, scene: Scene, opts: VerdantOptions = {}): Promise<Verdant> {
    const t0 = performance.now();
    const quality = opts.quality ?? 'high';
    const q: QualitySettings = { ...QUALITY[quality], ...opts.settings };
    const size = opts.size ?? 4096;
    const n = q.heightRes;
    const t = opts.terrain ?? {};
    const water = opts.water === false || opts.water === undefined ? -1e6 : opts.water;
    const rules = { snowLine: 1e5, snowBlend: 40, rockSlope: 0.32, treeLine: 1e5, alpineRange: 300, ...opts.rules };
    const params = new Float32Array([
      t.height ?? 1000, t.featureScale ?? 2200, t.octaves ?? 9, t.ridges ?? 0.55, t.warp ?? 0.45,
      q.droplets * (t.erosion ?? 1), t.erosionStrength ?? 1, t.thermal ?? 10, t.talus ?? 38,
      t.edgeRise ?? 0, t.edgeWidth ?? 500, Math.min(q.erosionRes, n), t.detail ?? 2, t.baseHeight ?? 0,
      q.patch, t.heightmap?.scale ?? 1, 30, 0.3, 0.3, t.crags ?? 1,
    ]);
    const carve: number[] = [];
    if (t.valleys?.length) {
      carve.push(t.valleys.length);
      for (const v of t.valleys) {
        carve.push(v.points.length, v.width, v.floor ?? 0.3);
        for (const p of v.points) carve.push(p[0], p[1], p[2]);
      }
    }
    const ruleArr = new Float32Array([water, rules.snowLine, rules.snowBlend, rules.rockSlope, rules.treeLine, rules.alpineRange, 1024]);
    const w1 = makeWorker(), w2 = makeWorker();
    try {
      opts.onProgress?.('Generating and eroding terrain…');
      const layersP = run(w2, { kind: 'layers', res: q.layerRes, seed: (opts.seed ?? 1) + 5 });
      const tr = await run(w1, {
        kind: 'terrain', n, size, seed: opts.seed ?? 1, params, carve: new Float32Array(carve),
        user: t.heightmap?.data ?? new Float32Array(0), rules: ruleArr,
      });
      let mipCount = 0;
      for (let s = n; s >= 16; s >>= 1) mipCount++;
      const data: TerrainData = { ...tr.terrain!, n, size, mipCount, leafN: n / q.patch };
      const v = new Verdant(data, opts, q, quality);
      v.stats.generateMs = tr.ms;
      scene.add(v.root);
      const renderer = pipeline?.renderer ?? opts.renderer;
      v.renderer = renderer ?? null;
      if (v.forest) {
        opts.onProgress?.('Scattering forests and rocks…');
        const species = opts.species === false ? [] : opts.species ?? ALPINE_SPECIES;
        const sr = await run(w1, { kind: 'scatter', species: species.map((s, i) => SPECIES_SLOTS(s, i)), cell: v.forest.cellSize });
        v.stats.scatterMs = sr.ms;
        species.forEach((s, i) => v.forest!.addSpecies(s, sr.scatter![i], i));
      }
      if (v.forest) v.terrain.uniforms.vdForestTex.value = v.forest.canopyTexture();
      opts.onProgress?.('Synthesising ground materials…');
      const lr = await layersP;
      v.stats.layersMs = lr.ms;
      const [alb, nrm] = TerrainMesh.layerTextures(lr.layers!, q.layerRes);
      v.terrain.setLayers(alb, nrm);
      if (v.forest && renderer) {
        opts.onProgress?.('Baking impostors…');
        const ti = performance.now();
        v.forest.bakeImpostors(renderer);
        v.stats.impostorMs = performance.now() - ti;
      }
      if (renderer) v.shadows.bakeHorizonNow(renderer, v.sunDirection);
      v.stats.buildMs = performance.now() - t0;
      if (pipeline) pipeline.addEffect(v);
      return v;
    } finally {
      w1.terminate();
      w2.terminate();
    }
  }

  /** Terrain height at world (x, z), bilinear on the full-resolution heightfield. */
  heightAt(x: number, z: number): number {
    return this.terrain.heightAt(x, z);
  }

  normalAt(x: number, z: number, out = new Vector3()): Vector3 {
    return this.terrain.normalAt(x, z, out);
  }

  /**
   * Give a user MeshStandardMaterial/MeshPhysicalMaterial Verdant's terrain-horizon and vegetation
   * shadows (and access to the shared uniforms). Call before first render.
   */
  patchMaterial(material: Material): void {
    patchMaterial(material, this.shared, {
      key: 'user',
      vertexPars: 'varying vec3 vdWp;',
      vertex: [['#include <project_vertex>', '#include <project_vertex>\n{ vec4 wp = vec4(transformed, 1.0);\n#ifdef USE_INSTANCING\n wp = instanceMatrix * wp;\n#endif\n vdWp = (modelMatrix * wp).xyz; }']],
      fragmentPars: 'varying vec3 vdWp;',
      shadow: { pos: 'vdWp', normal: 'normalize((vec4(normal, 0.0) * viewMatrix).xyz)', above: 'max(vdWp.y - vdHeight(vdWp.xz), 0.0)' },
    });
  }

  private syncUniforms(): void {
    const u = this.shared.u;
    const r = this.rules;
    (u.vdRulesA.value as Vector4).set(this.waterLevel, r.snowLine, r.snowBlend, r.rockSlope);
    (u.vdRulesB.value as Vector4).set(r.treeLine, r.alpineRange, 1024, 0);
    if (r.sunward === null && (this.sunDirection.x !== 0 || this.sunDirection.z !== 0) && this.sunwardAuto === null) {
      this.sunwardAuto = (Math.atan2(this.sunDirection.z, this.sunDirection.x) * 180) / Math.PI;
    }
    const sw = (((r.sunward ?? this.sunwardAuto ?? 90) * Math.PI) / 180);
    (u.vdSnowAspect.value as Vector4).set(Math.cos(sw), Math.sin(sw), r.snowAspect, 0);
    const a = (this.wind.direction * Math.PI) / 180;
    (u.vdWind.value as Vector4).set(Math.cos(a), Math.sin(a), this.wind.strength, this.wind.gustiness);
    u.vdTime.value = this.time;
    (u.vdSunDir.value as Vector3).copy(this.sunDirection);
    (u.vdSunColor.value as Vector3).set(this.sunColor.r, this.sunColor.g, this.sunColor.b);
    if (this.water) (this.water.uniforms.vdWater.value as Vector4).x = this.waterLevel;
    if (this.water) this.water.mesh.position.y = this.waterLevel;
  }

  /** Per-frame CPU work: LOD selection, grass tiles, vegetation culling. Call before pipeline.render. */
  update(camera: Camera, dt?: number): void {
    const now = performance.now();
    const step = dt ?? Math.min((now - this.lastT) / 1000, 0.1);
    this.time += step;
    this.lastT = now;
    this.shared.u.vdTimeDelta.value = step;
    this.jitter = (this.jitter + 0.6180339887) % 1;
    this.shared.u.vdFrameJitter.value = this.jitter;
    if (this.forest) this.forest.swaying = this.wind.strength > 0.001;
    this.lastCamera = camera;
    this.updatedFrame = this.frame;
    this.root.visible = this.enabled;
    if (!this.enabled) return;
    const t0 = performance.now();
    this.syncUniforms();
    this.terrain.update(camera);
    this.grass?.update(camera);
    this.forest?.update(camera);
    if (this.forest) {
      // distant forest canopy on the terrain takes over where the impostors end
      const d = this.settings.impostorDistance * this.forest.distanceScale;
      const on = this.forest.enabled && this.forest.impostors;
      (this.terrain.uniforms.vdForestP.value as Vector4).set(on ? d * 0.8 : 1e8, on ? d * 0.97 : 1e9, 0, 0);
    }
    this.applyBudget();
    const s = this.stats;
    s.terrainPatches = this.terrain.patches;
    s.terrainTriangles = this.terrain.triangles;
    s.grassBlades = this.grass?.blades ?? 0;
    const fs = this.forest?.stats;
    s.trees = fs ? fs.lod0 + fs.lod1 : 0;
    s.impostors = fs?.impostors ?? 0;
    s.instances = fs?.instances ?? 0;
    const bladeTris = this.settings.grassSegments * 2 - 1;
    s.triangles = s.terrainTriangles + s.grassBlades * bladeTris * 0.5 + (fs?.triangles ?? 0);
    s.updateMs = performance.now() - t0;
  }

  private applyBudget(): void {
    const s = this.stats, b = this.budget;
    const f = this.forest, g = this.grass, t = this.terrain;
    // instance overage only pulls the forest in; triangle overage trims forest, grass and terrain
    const inst = (f?.stats.instances ?? 0) / b.instances, tri = s.triangles / b.triangles;
    const step = (v: number, over: number, min: number, down: number) =>
      over > 1 ? Math.max(min, v * down) : over < 0.85 ? Math.min(1, v * 1.01) : v;
    if (f) f.distanceScale = step(f.distanceScale, Math.max(inst, tri), 0.3, 0.96);
    if (g) g.radiusScale = step(g.radiusScale, tri, 0.4, 0.97);
    t.lodScale = step(t.lodScale, tri, 0.5, 0.98);
  }

  /**
   * Switch the quality tier at runtime (core `QualityScalable`: `pipeline.setQualityTier` and
   * `pipeline.autoQuality()` call this; 'ultra' maps to 'high'). Grass density, LOD and fade
   * distances, shadow maps, impostor resolution and shader switches follow the tier; the
   * heightfield resolution, CDLOD patch size and layer textures stay as generated.
   */
  setQualityTier(tier: QualityTier | Quality): void {
    const t: Quality = tier === 'ultra' ? 'high' : tier;
    if (t === this.quality) return;
    const q = this.settings;
    const prev = { ...q };
    const next: QualitySettings = { ...QUALITY[t], ...this.userSettings };
    for (const k of GENERATION_KEYS) (next as unknown as Record<string, unknown>)[k] = q[k];
    Object.assign(q, next);
    this.quality = t;
    this.shared.pcf = q.pcf;
    if (this.userBudget.instances === undefined) this.budget.instances = q.maxInstances;
    this.terrain.applyQuality();
    this.grass?.applyQuality();
    if (this.grass && prev.grassRadius !== q.grassRadius && this.grass.settings.radius === prev.grassRadius) this.grass.settings.radius = q.grassRadius;
    this.shadows.applyQuality();
    if (this.forest) {
      this.forest.resize(q.maxInstances);
      if (this.renderer && (prev.impostorRes !== q.impostorRes || prev.impostorFrames !== q.impostorFrames)) this.forest.bakeImpostors(this.renderer);
      (this.forest.atlas.uniforms.vdImp.value as Vector4).y = q.impostorBlend ? 1 : 0;
      this.forest.invalidate();
    }
    if (prev.pcf !== q.pcf) {
      const mats = new Set<Material>();
      const visit = (o: { material?: Material | Material[]; customDepthMaterial?: Material; userData: Record<string, unknown> }) => {
        for (const m of [o.material, o.customDepthMaterial, o.userData.nextgenDepthMaterial as Material | undefined].flat()) if (m) mats.add(m);
      };
      this.root.traverse((o) => visit(o as never));
      this.forest?.shadowScene.traverse((o) => visit(o as never));
      for (const m of mats) m.needsUpdate = true;
    }
  }

  // ---- Effect ---------------------------------------------------------------------------------
  prepare(ctx: FrameContext): void {
    this.frame++;
    if (this.updatedFrame !== this.frame - 1) this.update(ctx.camera);
    if (!this.enabled) return;
    const sd = ctx.shared.get('sunDirection') as Vector3 | undefined;
    const sc = ctx.shared.get('sunColor') as Color | undefined;
    if (sd) this.sunDirection.copy(sd).normalize();
    else if (this.sun) this.sunDirection.copy(this.sun.position).sub(this.sun.target.position).normalize();
    if (sc) this.sunColor.copy(sc);
    else if (this.sun) this.sunColor.copy(this.sun.color).multiplyScalar(this.sun.intensity);
    this.syncUniforms();
    this.shadows.updateHorizon(ctx.renderer, this.sunDirection);
    const cam = this.lastCamera ?? ctx.camera;
    this.camPos.setFromMatrixPosition(cam.matrixWorld);
    cam.getWorldDirection(this.camDir);
    this.shadows.updateVegetation(ctx.renderer, this.forest, this.camPos, this.camDir, this.sunDirection);
  }

  dispose(): void {
    this.root.removeFromParent();
    this.terrain.dispose();
    this.grass?.dispose();
    this.forest?.dispose();
    this.water?.dispose();
    this.shadows.dispose();
  }
}
