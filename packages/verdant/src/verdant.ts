/**
 * Verdant: open-world terrain and vegetation. One `await Verdant.create(...)` builds an eroded
 * heightfield in a worker (Rust/WASM), the CDLOD terrain, GPU grass, scattered forests with
 * runtime impostors, a lake and terrain-scale sun shadows. Call `verdant.update(camera)` every
 * frame before `pipeline.render`. It is also a prepare-only pipeline Effect that syncs sun and
 * time from `ctx.shared` (Atmos) and renders its shadow maps.
 */
import { Color, Group, Vector3, Vector4, type Camera, type DirectionalLight, type Material, type Scene, type WebGLRenderer } from 'three';
import type { Effect, FrameContext, NextGenPipeline } from '@threejs-nextgen/core';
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

const LARCH = { height: 17, crownRatio: 0.2, tier: 0.7, branches: 6, droop: 0.15, profile: 1.05, fullness: 0.45 };
const LARCH_NEEDLES = new Color(0.16, 0.12, 0.02), LARCH_TIPS = new Color(0.42, 0.28, 0.04);

/** A default alpine set: spruce forest on slopes, larches near the tree line and on meadows, dwarf pines, boulders. */
export const ALPINE_SPECIES: SpeciesOptions[] = [
  { name: 'spruce', kind: 'conifer', density: 260, altitude: [0, 560], altitudeFade: 50, maxSlope: 0.36, minSlope: 0.02, ground: 0.4, cluster: { scale: 260, coverage: 0.56, sharpness: 3 }, scale: [0.55, 1.25], spacing: 2.4, shape: { height: 19 } },
  { name: 'larch', kind: 'conifer', density: 90, altitude: [330, 660], altitudeFade: 50, maxSlope: 0.36, minSlope: 0.02, ground: 0.45, cluster: { scale: 220, coverage: 0.55, sharpness: 2.5 }, scale: [0.6, 1.15], spacing: 2.6, shape: LARCH, needles: LARCH_NEEDLES, tips: LARCH_TIPS },
  { name: 'meadow-larch', kind: 'conifer', density: 9, altitude: [0, 520], maxSlope: 0.2, ground: 0.6, cluster: { scale: 150, coverage: 0.7, sharpness: 2 }, scale: [0.7, 1.3], spacing: 6, shape: { ...LARCH, seed: 9 }, needles: LARCH_NEEDLES, tips: LARCH_TIPS, seed: 77 },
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

export class Verdant implements Effect {
  readonly name = 'verdant';
  enabled = true;
  readonly root = new Group();
  readonly quality: Quality;
  readonly settings: QualitySettings;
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
  private lastT = performance.now();
  private updatedFrame = -1;
  private frame = 0;
  private lastCamera: Camera | null = null;
  private readonly camPos = new Vector3();
  private readonly camDir = new Vector3();

  private constructor(data: TerrainData, opts: VerdantOptions, q: QualitySettings, quality: Quality) {
    this.quality = quality;
    this.settings = q;
    this.sun = opts.sun ?? null;
    this.waterLevel = opts.water === false || opts.water === undefined ? -1e6 : opts.water;
    this.rules = { snowLine: 1e5, snowBlend: 40, rockSlope: 0.32, treeLine: 1e5, alpineRange: 300, ...opts.rules };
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
    this.water = opts.water === false || opts.water === undefined ? null : new Water(this.shared, data.size, opts.water);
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
      if (v.forest) {
        opts.onProgress?.('Scattering forests and rocks…');
        const species = opts.species === false ? [] : opts.species ?? ALPINE_SPECIES;
        const sr = await run(w1, { kind: 'scatter', species: species.map((s, i) => SPECIES_SLOTS(s, i)), cell: v.forest.cellSize });
        v.stats.scatterMs = sr.ms;
        species.forEach((s, i) => v.forest!.addSpecies(s, sr.scatter![i], i));
      }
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
    this.time += dt ?? Math.min((now - this.lastT) / 1000, 0.1);
    this.lastT = now;
    this.lastCamera = camera;
    this.updatedFrame = this.frame;
    this.root.visible = this.enabled;
    if (!this.enabled) return;
    const t0 = performance.now();
    this.syncUniforms();
    this.terrain.update(camera);
    this.grass?.update(camera);
    this.forest?.update(camera);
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
