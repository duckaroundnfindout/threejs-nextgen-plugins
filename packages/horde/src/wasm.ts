import { loadWasm, type WasmBaseExports, type WasmModule } from '@threejs-nextgen/core';

/** Raw exports of `horde.wasm` (see packages/horde/crate/src/lib.rs). Handles are pointers. */
export interface HordeExports extends WasmBaseExports {
  crowd_new(cap: number, minX: number, minZ: number, maxX: number, maxZ: number, cell: number, flowCell: number): number;
  crowd_free(h: number): void;
  crowd_params(h: number): number;
  crowd_stats(h: number): number;
  crowd_add_arch(h: number): number;
  crowd_arch_clip(h: number, a: number, start: number, frames: number, dur: number): number;
  crowd_arch_loco(h: number, a: number, walk: number, walkSpeed: number, run: number, runSpeed: number): void;
  crowd_arch_idle(h: number, a: number, clip: number): void;
  crowd_arch_clear_actions(h: number, a: number): void;
  crowd_arch_action(h: number, a: number, clip: number, looped: number, minT: number, maxT: number, weight: number): void;
  crowd_arch_bounds(h: number, a: number, cy: number, r: number, height: number): void;
  crowd_arch_lods(h: number, a: number, n: number, d0: number, d1: number, d2: number): void;
  crowd_alloc(h: number): void;
  crowd_out(h: number): number;
  /** Previous-frame instance records (same layout/order as crowd_out), for motion vectors. */
  crowd_prev_out(h: number): number;
  crowd_counts(h: number): number;
  crowd_region(h: number, a: number, l: number): number;
  crowd_spawn(h: number, a: number, x: number, y: number, z: number, yaw: number, scale: number, tint: number, radius: number, speed: number): number;
  crowd_despawn(h: number, id: number): number;
  crowd_count(h: number): number;
  crowd_slot(h: number, id: number): number;
  crowd_ptr(h: number, field: number): number;
  crowd_set_behavior(h: number, id: number, beh: number): void;
  crowd_set_goal(h: number, id: number, x: number, z: number, field: number): void;
  crowd_play(h: number, id: number, clip: number, fade: number, looped: number, rate: number, duration: number): void;
  crowd_stop_action(h: number, id: number): void;
  crowd_set_look(h: number, id: number, x: number, z: number, on: number): void;
  crowd_set_tint(h: number, id: number, tint: number): void;
  crowd_set_flags(h: number, id: number, flags: number): void;
  crowd_set_speed(h: number, id: number, speed: number): void;
  crowd_set_transform(h: number, id: number, x: number, y: number, z: number, yaw: number): void;
  crowd_warp_to_goal(h: number, id: number, jitter: number): void;
  crowd_add_circle(h: number, x: number, z: number, r: number): number;
  crowd_add_box(h: number, x: number, z: number, hx: number, hz: number, angle: number): number;
  crowd_clear_obstacles(h: number): void;
  crowd_rebuild_nav(h: number, inflate: number): void;
  crowd_add_flow(h: number, x: number, z: number, radius: number, sharedGoal: number): number;
  crowd_add_poi(h: number, x: number, z: number, ax: number, az: number, angle: number, ring: number, capacity: number, weight: number): number;
  crowd_poi_enable(h: number, idx: number, on: number): void;
  crowd_poi_count(h: number, idx: number): number;
  crowd_step(h: number, dt: number): void;
  crowd_advance(h: number, dt: number): void;
  crowd_cull(h: number, planes: number, cx: number, cy: number, cz: number, alpha: number): void;
  crowd_pick(h: number, ox: number, oy: number, oz: number, dx: number, dy: number, dz: number): number;

  inst_new(cap: number, nlods: number): number;
  inst_free(h: number): void;
  inst_ptr(h: number, field: number): number;
  inst_set_count(h: number, n: number): void;
  inst_config(h: number, cy: number, r: number, d0: number, d1: number, d2: number, hyst: number, maxDist: number, frustum: number, lodScale: number): void;
  inst_cull(h: number, planes: number, cx: number, cy: number, cz: number): void;
  inst_out(h: number): number;
  inst_counts(h: number): number;

  simplify_mesh(
    pos: number, nv: number, attrs: number, stride: number, attrTol: number, weldKey: number, joint: number,
    idx: number, ni: number, target: number, maxError: number, jointPenalty: number, lockBorder: number, out: number,
  ): number;
  simplify_last_error(): number;
}

export type HordeWasm = WasmModule<HordeExports>;

let shared: Promise<HordeWasm> | null = null;

/** One wasm instance per page is enough: every crowd / instance set is a handle inside it. */
export function loadHordeWasm(url?: string | URL): Promise<HordeWasm> {
  if (url) return loadWasm<HordeExports>(url);
  shared ??= loadWasm<HordeExports>(new URL('../wasm/horde.wasm', import.meta.url));
  return shared;
}

/** Crowd param slots (must match `P_*` in crowd.rs). */
export const P = {
  separation: 0,
  avoidance: 1,
  horizon: 2,
  maxAccel: 3,
  turnRate: 4,
  personalSpace: 5,
  projection: 6,
  obstacleStrength: 7,
  actionRate: 8,
  leaveProbability: 9,
  watchMin: 10,
  watchMax: 11,
  wanderRadius: 12,
  restProbability: 13,
  restMin: 14,
  restMax: 15,
  simLodNear: 16,
  simLodFar: 17,
  lodHysteresis: 18,
  maxDistance: 19,
  fade: 20,
  idleSpeed: 21,
  frustum: 22,
  shadowLength: 23,
  shadowX: 24,
  shadowY: 25,
  shadowZ: 26,
  sideBias: 27,
  arriveRadius: 28,
  stuckTime: 29,
  animRate: 30,
  lodScale: 31,
  projectionIterations: 32,
  substeps: 33,
  simLodHidden: 34,
} as const;
