/**
 * @threejs-nextgen/lumina — ultrafast hybrid GI, soft shadows, AO and reflections for three.js.
 * See README.md for the algorithms, the cheats, and the scene setup Lumina expects.
 */
export { Lumina, QUALITY_TIERS } from './lumina';
export type { QualityTier, DebugView, LuminaOptions, LuminaStats } from './lumina';
export { patchMaterialForLumina } from './material-patch';
export { extractScene } from './scene-extract';
