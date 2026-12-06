/**
 * @threejs-nextgen/strata — virtualized micro-polygon geometry for three.js.
 *
 * Cluster-DAG continuous LOD (built in Rust/WASM workers), per-frame SIMD cut selection in WASM,
 * and material-agnostic rendering through three's multi-draw path: one draw call per StrataMesh,
 * however many clusters and instances it covers.
 */
export { Strata, geometryToRaw } from './strata';
export type { StrataOptions, StrataBuildOptions, StrataSourceMesh, StrataStats, ProceduralKind } from './strata';
export { StrataAsset } from './asset';
export type { StrataAssetInfo } from './asset';
export { StrataMesh } from './mesh';
export type { StrataDebugMode } from './mesh';
export { cacheClear as clearStrataCache } from './cache';
export { parseHeader as parseStrataHeader } from './format';
export type { StrataBlobInfo } from './format';
