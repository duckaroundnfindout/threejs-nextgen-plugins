import { Ray, Raycaster, type AnimationClip, type BufferGeometry, type Camera, type IUniform, type Material, type Object3D, type WebGLRenderer } from 'three';
import { HordeArchetype, type ArchetypeOptions } from './archetype';
import { HordeCrowd, type CrowdOptions } from './crowd';
import { HordeInstances, type InstancesOptions } from './instances';
import { loadHordeWasm, type HordeWasm } from './wasm';

export interface HordeOptions {
  /** Used to pick the bone-texture precision (float32 needs OES_texture_float_linear). */
  renderer?: WebGLRenderer;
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
export class Horde {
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

  private constructor(wasm: HordeWasm, floatLinear: boolean) {
    this.wasm = wasm;
    this.floatLinear = floatLinear;
  }

  static async create(options: HordeOptions = {}): Promise<Horde> {
    const wasm = await loadHordeWasm(options.wasmUrl);
    const floatLinear = options.renderer ? options.renderer.extensions.has('OES_texture_float_linear') : true;
    return new Horde(wasm, floatLinear);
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
    return crowd;
  }

  createInstances(geometry: BufferGeometry, material: Material, options: InstancesOptions): HordeInstances {
    const inst = new HordeInstances(this.wasm, geometry, material, options, this.debugUniform, this.timeUniform);
    this.instances.push(inst);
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
