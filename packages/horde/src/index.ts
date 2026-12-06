/**
 * @threejs-nextgen/horde — massive animated crowds and GPU instancing for three.js.
 *
 *  - Animation baking: any glTF character -> bone-matrix texture with a clip table.
 *  - Instanced GPU skinning as an `onBeforeCompile` patch of standard three materials (PBR,
 *    shadows, core G-buffer and other plugins keep working) + matching depth materials.
 *  - Rust/WASM (simd128) crowd simulation: behaviours, flow fields, local avoidance, animation
 *    state machines with cross-fades, frustum culling + LOD + compaction.
 *  - Automatic LODs via a seam/skin-aware quadric simplifier.
 *  - `HordeInstances`: the same culling/LOD path for static props & foliage (with wind).
 */
export { Horde, HORDE_TIERS, type HordeTierSettings, type HordeOptions, type HordeStats, type UpdateOptions } from './horde';
export { HordeArchetype, type ArchetypeOptions, type ActionOptions, type LocomotionOptions, type ArchetypePart, type ArchetypeStats } from './archetype';
export {
  HordeCrowd,
  type Behavior,
  type CrowdOptions,
  type CrowdStats,
  type SpawnOptions,
  type PlayOptions,
  type ObstacleDesc,
  type PointOfInterestDesc,
  type Vec3Like,
} from './crowd';
export { HordeInstances, type InstancesOptions, type InstanceDesc } from './instances';
export { patchHordeMaterial, makePrepassDepthMaterial, makeShadowMaterials } from './material';
export { DEFAULT_LODS, simplifyGeometry, type LodLevel } from './lod';
export { bakeCharacter, type BakeOptions, type BakeResult, type BakedClip } from './bake';
export { loadHordeWasm, P as CrowdParam, type HordeWasm, type HordeExports } from './wasm';
