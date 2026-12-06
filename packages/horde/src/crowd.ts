import {
  Color,
  Frustum,
  Group,
  InstancedBufferGeometry,
  InstancedInterleavedBuffer,
  InterleavedBufferAttribute,
  Matrix4,
  Mesh,
  Vector3,
  DynamicDrawUsage,
  type Camera,
  type ColorRepresentation,
  type Ray,
} from 'three';
import type { VelocityProvider } from '@threejs-nextgen/core';
import type { HordeArchetype } from './archetype';
import { SKIN_VELOCITY_VERT } from './material';
import { P, type HordeWasm } from './wasm';

export type Behavior = 'idle' | 'wander' | 'goal' | 'flow' | 'poi';
const BEHAVIOR_ID: Record<Behavior, number> = { idle: 0, wander: 1, goal: 2, flow: 3, poi: 4 };
const BEHAVIOR_NAME: Behavior[] = ['idle', 'wander', 'goal', 'flow', 'poi'];

export interface Vec2Like { x: number; z: number }
export interface Vec3Like { x: number; y?: number; z: number }

export interface CrowdOptions {
  /** Maximum number of agents (memory is reserved up front). */
  capacity: number;
  /** World-space XZ bounds the crowd lives in (grid / flow fields cover this). */
  bounds?: { minX: number; minZ: number; maxX: number; maxZ: number };
  /** Spatial-hash cell size (m). ~2.5x the agent radius. Default 1.5. */
  cellSize?: number;
  /** Flow-field cell size (m). Default 1. */
  flowCellSize?: number;
  /** Base simulation rate (Hz). Default 30. */
  simRate?: number;
  /** Agents are updated staggered over this many sub-ticks per base step (spreads the cost). */
  substeps?: number;
}

export interface SpawnOptions {
  position: Vec3Like;
  /** Heading (radians, 0 = +Z). */
  heading?: number;
  /** Per-instance tint (palette shift of the tintable materials). `null` = none. */
  tint?: ColorRepresentation | null;
  /** 0.5..2.0 */
  scale?: number;
  /** Archetype (index into the crowd's archetypes, or the archetype itself). */
  archetype?: number | HordeArchetype;
  /** Preferred walking speed (m/s). Default: archetype walk speed * scale, +-15%. */
  speed?: number;
  /** Collision radius override (m at scale 1). */
  radius?: number;
  behavior?: Behavior;
}

export interface PlayOptions {
  /** Cross-fade duration (s). Default 0.25. */
  fade?: number;
  loop?: boolean;
  rate?: number;
  /** For looping actions: seconds before returning to locomotion (-1 = until `stop`). */
  duration?: number;
}

export type ObstacleDesc =
  | { type: 'circle'; x: number; z: number; radius: number }
  | { type: 'box'; x: number; z: number; halfX: number; halfZ: number; angle?: number };

export interface PointOfInterestDesc {
  position: Vec3Like;
  /** Inner ring: circle radius, or ellipse half-axes (e.g. a car's half length/width + margin). */
  radius?: number;
  halfExtents?: { x: number; z: number };
  angle?: number;
  /** Depth of the standing ring beyond the inner edge (m). Default 2. */
  ring?: number;
  capacity?: number;
  /** Relative attractiveness. Default 1. */
  weight?: number;
}

export interface CrowdStats {
  agents: number;
  visible: number;
  /** Visible instances per LOD (summed over archetypes). */
  lod: number[];
  /** Agents advanced by the simulation last frame (staggered). */
  simulated: number;
  simMs: number;
  cullMs: number;
  uploadMs: number;
  triangles: number;
}

interface Region {
  arch: number;
  lod: number;
  index: number;
  buffer: InstancedInterleavedBuffer;
  /** Previous-frame records (hordeP0/P1), uploaded only when motion vectors are consumed. */
  prevBuffer: InstancedInterleavedBuffer;
  meshes: Mesh[];
  triangles: number;
  count: number;
  prevFrame: number;
}

const _proj = new Matrix4();
const _frustum = new Frustum();
const _cam = new Vector3();
const _inv = new Matrix4();
const _color = new Color();
const _o = new Vector3();
const _d = new Vector3();

function packColor(c: ColorRepresentation | null | undefined): number {
  if (c === null || c === undefined) return 0;
  _color.set(c);
  const hex = _color.getHex(); // sRGB hex
  return hex === 0 ? 0x010101 : hex;
}

/**
 * A simulated, culled, LOD'ed crowd of one or more archetypes. Add `crowd.object3d` to your
 * scene and call `horde.update(dt, camera)` every frame.
 */
export class HordeCrowd {
  readonly object3d = new Group();
  readonly archetypes: HordeArchetype[];
  readonly capacity: number;
  readonly handle: number;
  /** Run the simulation (steering, behaviours, state machines). */
  simulate = true;
  /** Advance animation clocks. */
  animate = true;
  /** Multiplies simulation + animation time. */
  timeScale = 1;
  /**
   * Main-thread budget for simulation sub-ticks per frame (ms). When exceeded (slow device, or
   * a long frame left a backlog) the remaining time is dropped instead of caught up.
   */
  stepBudgetMs = 2.5;
  /** Master switch: when false the crowd is hidden and costs nothing per frame. */
  enabled = true;
  /**
   * Per-pixel motion vectors for the crowd (root motion + animated pose) in the pipeline's shared
   * velocity buffer, when a consumer asks for them (e.g. Lens TAA). Costs one extra skinned,
   * colour-only-to-velocity draw per visible region and an 8-float upload per visible agent.
   */
  motionVectors = true;
  /**
   * Only LODs below this index write motion vectors (the rest count as static: camera motion
   * only). Distant agents are a few pixels tall, so the potato tier limits this. Default 4 (all).
   */
  motionVectorLods = 4;
  simRate: number;
  substeps: number;
  readonly stats: CrowdStats;
  /** Typed accessors for the simulation parameters (live, written into wasm memory). */
  readonly params: Record<keyof typeof P, number>;

  private readonly wasm: HordeWasm;
  private readonly regions: Region[] = [];
  private _shadowLods = 4;
  private planesPtr: number;
  private memBuffer: ArrayBuffer | SharedArrayBuffer | null = null;
  // cached views into wasm memory (re-created only when memory grows)
  private paramView!: Float32Array;
  private statView!: Float32Array;
  private planeView!: Float32Array;
  private countView!: Uint32Array;
  private acc = 0;
  private alpha = 0;
  private outPtr = 0;
  private prevPtr = 0;
  private updates = 0;
  private readonly bounds: { minX: number; minZ: number; maxX: number; maxZ: number };

  constructor(wasm: HordeWasm, archetypes: HordeArchetype[], options: CrowdOptions) {
    this.wasm = wasm;
    this.archetypes = archetypes;
    this.capacity = options.capacity;
    this.simRate = options.simRate ?? 30;
    this.substeps = options.substeps ?? 8;
    const b = (this.bounds = options.bounds ?? { minX: -100, minZ: -100, maxX: 100, maxZ: 100 });
    const e = wasm.exports;
    this.handle = e.crowd_new(options.capacity, b.minX, b.minZ, b.maxX, b.maxZ, options.cellSize ?? 1.5, options.flowCellSize ?? 1);
    this.planesPtr = e.alloc(24 * 4);
    this.object3d.name = 'HordeCrowd';
    this.object3d.userData.hordeCrowd = this;
    // GPU-skinned instances: Lumina would otherwise voxelise the rest pose at the origin of each
    // instance buffer and light the crowd with blocky, stale occlusion.
    this.object3d.userData.luminaIgnore = true;

    const params = {} as Record<keyof typeof P, number>;
    for (const k of Object.keys(P) as (keyof typeof P)[]) {
      Object.defineProperty(params, k, {
        enumerable: true,
        get: () => this.wasm.f32(e.crowd_params(this.handle), 40)[P[k]],
        set: (v: number) => {
          this.wasm.f32(e.crowd_params(this.handle), 40)[P[k]] = v;
        },
      });
    }
    this.params = params;

    // ---- archetypes -> wasm
    archetypes.forEach((a) => {
      const ai = e.crowd_add_arch(this.handle);
      for (const c of a.clips) e.crowd_arch_clip(this.handle, ai, c.start, c.frames, c.duration);
      for (const i of a.locomotion.idle) e.crowd_arch_idle(this.handle, ai, i);
      e.crowd_arch_loco(this.handle, ai, a.locomotion.walk, a.locomotion.walkSpeed, a.locomotion.run, a.locomotion.runSpeed);
      for (const act of a.actions) e.crowd_arch_action(this.handle, ai, act.clip, act.loop ? 1 : 0, act.min, act.max, act.weight);
      e.crowd_arch_bounds(this.handle, ai, a.boundCenterY, a.boundRadius, a.height);
      const d = a.lodDistances;
      e.crowd_arch_lods(this.handle, ai, a.lodCount, d[0] ?? 1e9, d[1] ?? 1e9, d[2] ?? 1e9);
    });
    e.crowd_alloc(this.handle);
    this.outPtr = e.crowd_out(this.handle);
    this.prevPtr = e.crowd_prev_out(this.handle);

    // ---- one instanced draw per (archetype x part x LOD); parts of a (arch, LOD) share one
    // instance buffer (= one bufferSubData per LOD per frame)
    archetypes.forEach((a, ai) => {
      for (let l = 0; l < a.lodCount; l++) {
        const index = e.crowd_region(this.handle, ai, l);
        const view = wasm.f32(this.outPtr + index * this.capacity * 8 * 4, this.capacity * 8);
        const buffer = new InstancedInterleavedBuffer(view, 8, 1);
        buffer.setUsage(DynamicDrawUsage);
        const i0 = new InterleavedBufferAttribute(buffer, 4, 0);
        const i1 = new InterleavedBufferAttribute(buffer, 4, 4);
        const prevBuffer = new InstancedInterleavedBuffer(wasm.f32(this.prevPtr + index * this.capacity * 8 * 4, this.capacity * 8), 8, 1);
        prevBuffer.setUsage(DynamicDrawUsage);
        const p0 = new InterleavedBufferAttribute(prevBuffer, 4, 0);
        const p1 = new InterleavedBufferAttribute(prevBuffer, 4, 4);
        const region = { arch: ai, lod: l, index, buffer, prevBuffer, meshes: [] as Mesh[], triangles: 0, count: 0, prevFrame: -1 };
        const velocity: VelocityProvider = {
          vertexShader: SKIN_VELOCITY_VERT,
          uniforms: a.uniforms,
          isMoving: () => this.velocityFor(region),
        };
        const meshes: Mesh[] = [];
        let triangles = 0;
        for (const part of a.parts) {
          const src = part.lods[l];
          const g = new InstancedBufferGeometry();
          g.setIndex(src.getIndex());
          for (const name of Object.keys(src.attributes)) g.setAttribute(name, src.getAttribute(name));
          g.setAttribute('hordeI0', i0);
          g.setAttribute('hordeI1', i1);
          g.setAttribute('hordeP0', p0);
          g.setAttribute('hordeP1', p1);
          g.instanceCount = 0;
          triangles += (src.getIndex()?.count ?? 0) / 3;
          const mesh = new Mesh(g, part.material);
          mesh.name = `horde:${a.name}:${part.name}:lod${l}`;
          mesh.frustumCulled = false;
          mesh.castShadow = a.castShadow[l] && l < this._shadowLods;
          mesh.receiveShadow = true;
          mesh.visible = false;
          mesh.customDepthMaterial = part.depthMaterial;
          mesh.customDistanceMaterial = part.distanceMaterial;
          mesh.userData.nextgenDepthMaterial = part.prepassMaterial;
          // dynamic, instanced & skinned: keep it out of Lumina's static voxel/BVH scene
          mesh.userData.luminaIgnore = true;
          // ...and give it contact shadows / AO there through one analytic capsule per agent
          if (meshes.length === 0) mesh.userData.luminaOccluder = { type: 'capsule', radius: a.radius, height: a.height, attribute: 'hordeI0' };
          mesh.userData.hordeCrowd = this;
          mesh.userData.nextgenVelocity = velocity;
          meshes.push(mesh);
          this.object3d.add(mesh);
        }
        region.meshes = meshes;
        region.triangles = triangles;
        this.regions.push(region);
      }
    });
    this.rebindViews();
    this.stats = { agents: 0, visible: 0, lod: [0, 0, 0, 0], simulated: 0, simMs: 0, cullMs: 0, uploadMs: 0, triangles: 0 };
  }

  get count(): number {
    return this.wasm.exports.crowd_count(this.handle);
  }

  // -------------------------------------------------------------------------------------------
  // agents
  // -------------------------------------------------------------------------------------------

  private archIndex(a: number | HordeArchetype | undefined): number {
    if (a === undefined) return 0;
    if (typeof a === 'number') return a;
    const i = this.archetypes.indexOf(a);
    if (i < 0) throw new Error('Horde: archetype is not part of this crowd');
    return i;
  }

  /** Spawn an agent; returns its stable id (or -1 when full). */
  spawn(o: SpawnOptions): number {
    const ai = this.archIndex(o.archetype);
    const a = this.archetypes[ai];
    const scale = Math.min(2, Math.max(0.5, o.scale ?? 1));
    const id = this.wasm.exports.crowd_spawn(
      this.handle, ai, o.position.x, o.position.y ?? 0, o.position.z, o.heading ?? 0, scale,
      packColor(o.tint), o.radius ?? a.radius, o.speed ?? 0,
    );
    if (id >= 0 && o.behavior) this.setBehavior(id, o.behavior);
    return id;
  }

  despawn(id: number): boolean {
    return this.wasm.exports.crowd_despawn(this.handle, id) !== 0;
  }

  setBehavior(id: number, behavior: Behavior): void {
    this.wasm.exports.crowd_set_behavior(this.handle, id, BEHAVIOR_ID[behavior]);
  }

  /** Walk to a target (optionally following a flow field from `addFlowGoal`), then idle. */
  setGoal(id: number, target: Vec3Like, flowField = -1): void {
    this.wasm.exports.crowd_set_goal(this.handle, id, target.x, target.z, flowField);
  }

  /** Play a clip on one agent with a cross-fade; non-looping clips return to locomotion. */
  play(id: number, clip: string, opts: PlayOptions = {}): void {
    const slot = this.wasm.exports.crowd_slot(this.handle, id);
    if (slot < 0) return;
    const ai = this.wasm.u8(this.wasm.exports.crowd_ptr(this.handle, 13), this.capacity)[slot];
    const a = this.archetypes[ai];
    if (!a.hasClip(clip)) return;
    this.wasm.exports.crowd_play(this.handle, id, a.clipIndex(clip), opts.fade ?? 0.25, opts.loop ? 1 : 0, opts.rate ?? 1, opts.duration ?? -1);
  }

  /** End a looping action now (cross-fades back to locomotion). */
  stop(id: number): void {
    this.wasm.exports.crowd_stop_action(this.handle, id);
  }

  /** Make an idle agent face a point (null = stop facing). */
  lookAt(id: number, target: Vec3Like | null): void {
    this.wasm.exports.crowd_set_look(this.handle, id, target?.x ?? 0, target?.z ?? 0, target ? 1 : 0);
  }

  setTint(id: number, tint: ColorRepresentation | null): void {
    this.wasm.exports.crowd_set_tint(this.handle, id, packColor(tint));
  }

  setHighlight(id: number, on: boolean): void {
    this.wasm.exports.crowd_set_flags(this.handle, id, on ? 1 : 0);
  }

  setSpeed(id: number, speed: number): void {
    this.wasm.exports.crowd_set_speed(this.handle, id, speed);
  }

  teleport(id: number, position: Vec3Like, heading = 0): void {
    this.wasm.exports.crowd_set_transform(this.handle, id, position.x, position.y ?? 0, position.z, heading);
  }

  /** Teleport an agent onto its current goal / POI slot (arrived), e.g. to start "lived in". */
  warpToGoal(id: number, jitter = 0.5): void {
    this.wasm.exports.crowd_warp_to_goal(this.handle, id, jitter);
  }

  /** Re-send LOD distances after changing `archetype.lodDistances`. */
  refreshLods(): void {
    const e = this.wasm.exports;
    this.archetypes.forEach((a, ai) => {
      const d = a.lodDistances;
      e.crowd_arch_lods(this.handle, ai, a.lodCount, d[0] ?? 1e9, d[1] ?? 1e9, d[2] ?? 1e9);
    });
  }

  /** Current (simulation) position of an agent, or null if it does not exist. */
  getPosition(id: number, target = new Vector3()): Vector3 | null {
    const s = this.wasm.exports.crowd_slot(this.handle, id);
    if (s < 0) return null;
    const e = this.wasm.exports;
    const x = this.wasm.f32(e.crowd_ptr(this.handle, 0), this.capacity)[s];
    const z = this.wasm.f32(e.crowd_ptr(this.handle, 1), this.capacity)[s];
    const y = this.wasm.f32(e.crowd_ptr(this.handle, 2), this.capacity)[s];
    return target.set(x, y, z);
  }

  getBehavior(id: number): Behavior | null {
    const s = this.wasm.exports.crowd_slot(this.handle, id);
    if (s < 0) return null;
    return BEHAVIOR_NAME[this.wasm.u8(this.wasm.exports.crowd_ptr(this.handle, 8), this.capacity)[s]] ?? null;
  }

  archetypeOf(id: number): HordeArchetype | null {
    const s = this.wasm.exports.crowd_slot(this.handle, id);
    if (s < 0) return null;
    return this.archetypes[this.wasm.u8(this.wasm.exports.crowd_ptr(this.handle, 13), this.capacity)[s]] ?? null;
  }

  // -------------------------------------------------------------------------------------------
  // environment
  // -------------------------------------------------------------------------------------------

  /** Add a static collider. Call `rebuildNavigation()` after a batch of changes. */
  addObstacle(o: ObstacleDesc): number {
    const e = this.wasm.exports;
    if (o.type === 'circle') return e.crowd_add_circle(this.handle, o.x, o.z, o.radius);
    return e.crowd_add_box(this.handle, o.x, o.z, o.halfX, o.halfZ, o.angle ?? 0);
  }

  clearObstacles(): void {
    this.wasm.exports.crowd_clear_obstacles(this.handle);
  }

  /** Re-rasterise obstacles into the flow-field grid and recompute every flow field. */
  rebuildNavigation(inflate = 0.45): void {
    this.wasm.exports.crowd_rebuild_nav(this.handle, inflate);
  }

  /**
   * Add a Dijkstra flow field towards a point (routes around obstacles). With `shared`, the
   * point also becomes a destination for agents with the 'flow' behaviour. Returns its index.
   */
  addFlowGoal(position: Vec3Like, radius = 4, shared = true): number {
    return this.wasm.exports.crowd_add_flow(this.handle, position.x, position.z, radius, shared ? 1 : 0);
  }

  /**
   * A place agents with the 'poi' behaviour gather around (ring / ellipse), face, idle at,
   * occasionally perform actions, then move on. Returns its index.
   */
  addPointOfInterest(p: PointOfInterestDesc): number {
    const ax = p.halfExtents?.x ?? p.radius ?? 2;
    const az = p.halfExtents?.z ?? p.radius ?? 2;
    return this.wasm.exports.crowd_add_poi(this.handle, p.position.x, p.position.z, ax, az, p.angle ?? 0, p.ring ?? 2, p.capacity ?? 30, p.weight ?? 1);
  }

  setPointOfInterestEnabled(index: number, on: boolean): void {
    this.wasm.exports.crowd_poi_enable(this.handle, index, on ? 1 : 0);
  }

  pointOfInterestCount(index: number): number {
    return this.wasm.exports.crowd_poi_count(this.handle, index);
  }

  // -------------------------------------------------------------------------------------------
  // per frame
  // -------------------------------------------------------------------------------------------

  /** Simulate + cull + upload. Called by `Horde.update`. */
  update(dt: number, cullCamera: Camera): void {
    const e = this.wasm.exports;
    const h = this.handle;
    const stats = this.stats;
    this.object3d.visible = this.enabled;
    if (!this.enabled) {
      stats.visible = stats.simulated = stats.simMs = stats.cullMs = stats.uploadMs = stats.triangles = 0;
      stats.lod[0] = stats.lod[1] = stats.lod[2] = stats.lod[3] = 0;
      return;
    }
    const t0 = performance.now();
    this.updates++;
    if (this.wasm.memory.buffer !== this.memBuffer) this.rebindViews();
    this.paramView[P.substeps] = this.substeps;
    const sv = this.statView;
    sv[1] = 0;
    sv[2] = 0;
    const sdt = dt * this.timeScale;
    if (this.simulate) {
      const sub = 1 / (this.simRate * this.substeps);
      this.acc += sdt;
      let steps = 0;
      const maxSteps = this.substeps * 2;
      while (this.acc >= sub && steps < maxSteps) {
        e.crowd_step(h, sub);
        this.acc -= sub;
        steps++;
        if (performance.now() - t0 > this.stepBudgetMs) break;
      }
      // never "catch up" after a hitch (GC, tab switch...): drop the backlog so one slow frame
      // can't snowball into a burst of sub-ticks; the crowd just runs briefly slower.
      if (this.acc >= sub) this.acc = Math.min(this.acc, sub * 0.999);
      this.alpha = Math.min(1, this.acc / sub);
    }
    if (this.animate) e.crowd_advance(h, sdt);
    const t1 = performance.now();

    // frustum in crowd-local space
    this.object3d.updateWorldMatrix(true, false);
    cullCamera.updateMatrixWorld();
    _proj.multiplyMatrices(cullCamera.projectionMatrix, cullCamera.matrixWorldInverse).multiply(this.object3d.matrixWorld);
    _frustum.setFromProjectionMatrix(_proj, cullCamera.coordinateSystem);
    const planes = this.planeView;
    for (let i = 0; i < 6; i++) {
      const p = _frustum.planes[i];
      planes[i * 4] = p.normal.x;
      planes[i * 4 + 1] = p.normal.y;
      planes[i * 4 + 2] = p.normal.z;
      planes[i * 4 + 3] = p.constant;
    }
    _cam.setFromMatrixPosition(cullCamera.matrixWorld);
    _inv.copy(this.object3d.matrixWorld).invert();
    _cam.applyMatrix4(_inv);
    e.crowd_cull(h, this.planesPtr, _cam.x, _cam.y, _cam.z, this.alpha);
    const t2 = performance.now();

    // upload: one bufferSubData per (archetype, LOD) region
    const counts = this.countView;
    stats.lod[0] = stats.lod[1] = stats.lod[2] = stats.lod[3] = 0;
    let visible = 0;
    let tris = 0;
    for (const r of this.regions) {
      const n = counts[r.index];
      r.count = n;
      visible += n;
      stats.lod[r.lod] += n;
      tris += n * r.triangles;
      if (n > 0) {
        r.buffer.clearUpdateRanges();
        r.buffer.addUpdateRange(0, n * 8);
        r.buffer.needsUpdate = true;
      }
      for (const m of r.meshes) {
        (m.geometry as InstancedBufferGeometry).instanceCount = n;
        m.visible = n > 0;
      }
    }
    const t3 = performance.now();
    stats.agents = e.crowd_count(h);
    stats.visible = visible;
    stats.triangles = tris;
    stats.simulated = sv[1];
    stats.simMs = t1 - t0;
    stats.cullMs = t2 - t1;
    stats.uploadMs = t3 - t2;
  }

  /** Re-point instance buffers after wasm memory growth (views detach). */
  private rebindViews(): void {
    const e = this.wasm.exports;
    this.outPtr = e.crowd_out(this.handle);
    this.paramView = this.wasm.f32(e.crowd_params(this.handle), 40);
    this.statView = this.wasm.f32(e.crowd_stats(this.handle), 8);
    this.planeView = this.wasm.f32(this.planesPtr, 24);
    this.countView = this.wasm.u32(e.crowd_counts(this.handle), 32);
    this.prevPtr = e.crowd_prev_out(this.handle);
    for (const r of this.regions) {
      r.buffer.array = this.wasm.f32(this.outPtr + r.index * this.capacity * 8 * 4, this.capacity * 8);
      r.prevBuffer.array = this.wasm.f32(this.prevPtr + r.index * this.capacity * 8 * 4, this.capacity * 8);
    }
    this.memBuffer = this.wasm.memory.buffer;
  }

  /**
   * Velocity-provider hook (called by the core velocity pass, once per visible mesh per frame):
   * uploads this region's previous-frame records once per update and reports motion.
   */
  private velocityFor(r: Region): boolean {
    if (!this.motionVectors || r.lod >= this.motionVectorLods || r.count === 0 || (!this.simulate && !this.animate)) return false;
    if (r.prevFrame !== this.updates) {
      r.prevFrame = this.updates;
      r.prevBuffer.clearUpdateRanges();
      r.prevBuffer.addUpdateRange(0, r.count * 8);
      r.prevBuffer.needsUpdate = true;
    }
    return true;
  }

  /**
   * Only LODs below this index cast shadows (on top of each archetype's own `castShadow`).
   * Cuts shadow-map draws of distant agents; the potato / low tiers lower it. Default 4 (all).
   */
  get shadowLods(): number { return this._shadowLods; }
  set shadowLods(n: number) {
    if (n === this._shadowLods) return;
    this._shadowLods = n;
    for (const r of this.regions) {
      const cast = this.archetypes[r.arch].castShadow[r.lod] && r.lod < n;
      for (const m of r.meshes) m.castShadow = cast;
    }
  }

  /** Ray (crowd-local or world; world when `world` is true) -> agent id or -1. */
  pick(ray: Ray, world = true): number {
    _o.copy(ray.origin);
    _d.copy(ray.direction);
    if (world) {
      this.object3d.updateWorldMatrix(true, false);
      _inv.copy(this.object3d.matrixWorld).invert();
      _o.applyMatrix4(_inv);
      _d.transformDirection(_inv);
    }
    return this.wasm.exports.crowd_pick(this.handle, _o.x, _o.y, _o.z, _d.x, _d.y, _d.z);
  }

  dispose(): void {
    for (const r of this.regions) for (const m of r.meshes) {
      m.geometry.dispose();
      m.removeFromParent();
    }
    this.wasm.exports.crowd_free(this.handle);
    this.wasm.free(this.planesPtr, 96);
  }
}
