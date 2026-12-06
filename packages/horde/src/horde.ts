import type { QualityScalable, QualityTier } from '@threejs-nextgen/core';
import { Ray, Raycaster, type AnimationClip, type BufferGeometry, type Camera, type IUniform, type Material, type Object3D, type WebGLRenderer } from 'three';
import { HordeArchetype, type ArchetypeOptions } from './archetype';
import { HordeCrowd, type CrowdOptions } from './crowd';
import { HordeInstances, type InstancesOptions } from './instances';
import { loadHordeWasm, type HordeWasm } from './wasm';

export interface HordeOptions {
  /** Used to pick the bone-texture precision (float32 needs OES_texture_float_linear). */
  renderer?: WebGLRenderer;
  /**
   * A NextGenPipeline (or anything with `registerScalable`): Horde registers itself so
   * `pipeline.autoQuality()` / `pipeline.setQualityTier()` scale crowds and instances.
   */
  pipeline?: { registerScalable(s: QualityScalable): void };
  wasmUrl?: string | URL;
}

export interface HordeStats {
  agents: number;
  visible: number;
  /** Visible crowd instances per LOD. */
  lod: number[];
  simulated: number;
  /** Simulation (staggered sub-steps + animation clocks), cull+LOD+compaction, upload (ms). */
  simMs: number;
  cullMs: number;
  uploadMs: number;
  triangles: number;
  props: number;
  propsVisible: number;
}

export interface UpdateOptions {
  /** Cull / LOD against this camera instead (e.g. a frozen camera to inspect culling). */
  cullCamera?: Camera;
}

/**
 * Entry point. One instance per app:
 * ```ts
 * const horde = await Horde.create({ renderer });
 * const robot = await horde.createArchetype(gltf, { clips: ['Idle', 'Walking', 'Running', 'Wave'] });
 * const crowd = horde.createCrowd(robot, { capacity: 20_000 });
 * scene.add(crowd.object3d);
 * crowd.spawn({ position: { x: 0, z: 0 }, behavior: 'wander' });
 * // per frame
 * horde.update(dt, camera);
 * ```
 */
/**
 * Per-tier settings applied by `setQualityTier` (multiplied into each crowd's / instance set's
 * own LOD scale as configured when the tier is first applied).
 */
export interface HordeTierSettings {
  /** Multiplies LOD distances. */
  lodScale: number;
  /** Crowd motion vectors (only drawn when a consumer such as Lens TAA asks for them). */
  motionVectors: boolean;
  /** LODs below this index write motion vectors (`crowd.motionVectorLods`). */
  motionVectorLods: number;
  /** Multiplies the off-screen shadow-caster reach (`params.shadowLength`). */
  shadowLength: number;
  /** LODs below this index cast shadows (`crowd.shadowLods`). */
  shadowLods: number;
  /** Multiplies the reduced-rate simulation distances (`params.simLodNear` / `simLodFar`). */
  simLod: number;
}

export const HORDE_TIERS: Record<QualityTier, HordeTierSettings> = {
  potato: { lodScale: 0.45, motionVectors: true, motionVectorLods: 2, shadowLength: 0, shadowLods: 4, simLod: 0.5 },
  low: { lodScale: 0.65, motionVectors: true, motionVectorLods: 2, shadowLength: 0.5, shadowLods: 4, simLod: 0.75 },
  medium: { lodScale: 0.85, motionVectors: true, motionVectorLods: 3, shadowLength: 1, shadowLods: 4, simLod: 1 },
  high: { lodScale: 1, motionVectors: true, motionVectorLods: 4, shadowLength: 1, shadowLods: 4, simLod: 1 },
  ultra: { lodScale: 1.25, motionVectors: true, motionVectorLods: 4, shadowLength: 1, shadowLods: 4, simLod: 1 },
};

export class Horde implements QualityScalable {
  readonly wasm: HordeWasm;
  readonly crowds: HordeCrowd[] = [];
  readonly instances: HordeInstances[] = [];
  /** Shared by every Horde material: 0 = normal, 1 = LOD colour debug view. */
  readonly debugUniform: IUniform<number> = { value: 0 };
  /** Seconds, drives wind sway. */
  readonly timeUniform: IUniform<number> = { value: 0 };
  readonly stats: HordeStats = { agents: 0, visible: 0, lod: [0, 0, 0, 0], simulated: 0, simMs: 0, cullMs: 0, uploadMs: 0, triangles: 0, props: 0, propsVisible: 0 };
  private readonly floatLinear: boolean;
  private readonly raycaster = new Raycaster();
  private tier: QualityTier | null = null;
  /** User LOD scales / shadow reach captured before the first tier was applied (tiers multiply them). */
  private readonly baseLod = new WeakMap<object, { lod: number; shadow: number; simNear: number; simFar: number }>();

  private constructor(wasm: HordeWasm, floatLinear: boolean) {
    this.wasm = wasm;
    this.floatLinear = floatLinear;
  }

  static async create(options: HordeOptions = {}): Promise<Horde> {
    const wasm = await loadHordeWasm(options.wasmUrl);
    const floatLinear = options.renderer ? options.renderer.extensions.has('OES_texture_float_linear') : true;
    const horde = new Horde(wasm, floatLinear);
    options.pipeline?.registerScalable(horde);
    return horde;
  }

  /** Current quality tier (null until one was applied). */
  get qualityTier(): QualityTier | null { return this.tier; }

  /**
   * QualityScalable: scale LOD distances (crowds and instances), shadow-caster reach and crowd
   * motion vectors by tier (see HORDE_TIERS). Crowds / instances created later get the tier too.
   */
  setQualityTier(tier: QualityTier): void {
    this.tier = tier;
    for (const c of this.crowds) this.applyTierCrowd(c);
    for (const i of this.instances) this.applyTierInstances(i);
  }

  private applyTierCrowd(c: HordeCrowd): void {
    if (!this.tier) return;
    const t = HORDE_TIERS[this.tier];
    let b = this.baseLod.get(c);
    if (!b) {
      b = { lod: c.params.lodScale, shadow: c.params.shadowLength, simNear: c.params.simLodNear, simFar: c.params.simLodFar };
      this.baseLod.set(c, b);
    }
    c.params.lodScale = b.lod * t.lodScale;
    c.params.shadowLength = b.shadow * t.shadowLength;
    c.params.simLodNear = b.simNear * t.simLod;
    c.params.simLodFar = b.simFar * t.simLod;
    c.motionVectors = t.motionVectors;
    c.motionVectorLods = t.motionVectorLods;
    c.shadowLods = t.shadowLods;
  }

  private applyTierInstances(i: HordeInstances): void {
    if (!this.tier) return;
    let b = this.baseLod.get(i);
    if (!b) { b = { lod: i.lodScale, shadow: 0, simNear: 0, simFar: 0 }; this.baseLod.set(i, b); }
    i.lodScale = b.lod * HORDE_TIERS[this.tier].lodScale;
  }

  get debugView(): 'none' | 'lod' {
    return this.debugUniform.value === 1 ? 'lod' : 'none';
  }
  set debugView(v: 'none' | 'lod') {
    this.debugUniform.value = v === 'lod' ? 1 : 0;
  }

  /**
   * Bake a glTF character (any mix of skinned meshes and meshes parented to bones) into a
   * bone texture + LOD chain. The source scene is posed during baking and restored after.
   */
  async createArchetype(gltf: { scene: Object3D; animations: AnimationClip[] }, options: ArchetypeOptions = {}): Promise<HordeArchetype> {
    return new HordeArchetype(this.wasm, gltf, options, this.debugUniform, this.floatLinear);
  }

  createCrowd(archetypes: HordeArchetype | HordeArchetype[], options: CrowdOptions): HordeCrowd {
    const crowd = new HordeCrowd(this.wasm, Array.isArray(archetypes) ? archetypes : [archetypes], options);
    this.crowds.push(crowd);
    this.applyTierCrowd(crowd);
    return crowd;
  }

  createInstances(geometry: BufferGeometry, material: Material, options: InstancesOptions): HordeInstances {
    const inst = new HordeInstances(this.wasm, geometry, material, options, this.debugUniform, this.timeUniform);
    this.instances.push(inst);
    this.applyTierInstances(inst);
    return inst;
  }

  /** Simulate, cull, select LODs and upload instance data for everything. */
  update(dt: number, camera: Camera, options: UpdateOptions = {}): void {
    const cull = options.cullCamera ?? camera;
    this.timeUniform.value += dt;
    const s = this.stats;
    s.agents = s.visible = s.simulated = s.simMs = s.cullMs = s.uploadMs = s.triangles = s.props = s.propsVisible = 0;
    s.lod[0] = s.lod[1] = s.lod[2] = s.lod[3] = 0;
    for (const c of this.crowds) {
      c.update(dt, cull);
      const cs = c.stats;
      s.agents += cs.agents;
      s.visible += cs.visible;
      s.simulated += cs.simulated;
      s.simMs += cs.simMs;
      s.cullMs += cs.cullMs;
      s.uploadMs += cs.uploadMs;
      s.triangles += cs.triangles;
      for (let l = 0; l < 4; l++) s.lod[l] += cs.lod[l];
    }
    for (const i of this.instances) {
      i.update(this.timeUniform.value, cull);
      s.cullMs += i.stats.cullMs;
      s.props += i.stats.count;
      s.propsVisible += i.stats.visible;
      s.triangles += i.stats.triangles;
    }
  }

  /** Pick the closest agent under a ray / NDC point. */
  pick(ray: Ray): { crowd: HordeCrowd; id: number } | null;
  pick(ndc: { x: number; y: number }, camera: Camera): { crowd: HordeCrowd; id: number } | null;
  pick(a: Ray | { x: number; y: number }, camera?: Camera): { crowd: HordeCrowd; id: number } | null {
    let ray: Ray;
    if (a instanceof Ray) ray = a;
    else {
      this.raycaster.setFromCamera(a as never, camera!);
      ray = this.raycaster.ray;
    }
    let best: { crowd: HordeCrowd; id: number; d: number } | null = null;
    for (const c of this.crowds) {
      const id = c.pick(ray);
      if (id < 0) continue;
      const p = c.getPosition(id);
      if (!p) continue;
      c.object3d.localToWorld(p);
      const d = p.distanceTo(ray.origin);
      if (!best || d < best.d) best = { crowd: c, id, d };
    }
    return best ? { crowd: best.crowd, id: best.id } : null;
  }

  dispose(): void {
    for (const c of this.crowds) c.dispose();
    for (const i of this.instances) i.dispose();
    this.crowds.length = 0;
    this.instances.length = 0;
  }
}
