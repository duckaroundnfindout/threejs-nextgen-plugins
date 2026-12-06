/** Uniforms shared by every Verdant material, plus the helper that patches built-in materials. */
import { Color, DataTexture, DepthTexture, Matrix4, Texture, Vector3, Vector4, type IUniform, type Material, type WebGLProgramParametersWithUniforms } from 'three';
import { VD_COMMON, VD_RE_DIRECT, VD_SHADOW_PARS } from './glsl';

export type Quality = 'potato' | 'low' | 'medium' | 'high';

export interface QualitySettings {
  /** heightfield samples per side (power of two) */
  heightRes: number;
  /** erosion grid samples per side */
  erosionRes: number;
  /** droplets per erosion texel */
  droplets: number;
  /** quads per CDLOD patch side */
  patch: number;
  /** LOD0 range in multiples of the leaf node size */
  lodRatio: number;
  layerRes: number;
  triplanar: boolean;
  twoScale: boolean;
  grassRadius: number;
  /** blades per m² right at the camera */
  grassDensity: number;
  grassSegments: number;
  meshDistance: number;
  lod1Distance: number;
  impostorDistance: number;
  impostorRes: number;
  impostorFrames: number;
  impostorBlend: boolean;
  shadowRes: number;
  shadowRadius: number;
  pcf: number;
  horizonRes: number;
  /** soft cap on drawn tree/rock/shrub instances (meshes + impostors) */
  maxInstances: number;
  /** width (m) of the dithered LOD crossfade bands (0 = hard switch) */
  fadeBand: number;
  /** wind-animated vegetation writes motion vectors into the core velocity buffer (for Lens) */
  motionVectors: boolean;
}

export const QUALITY: Record<Quality, QualitySettings> = {
  potato: {
    heightRes: 1024, erosionRes: 512, droplets: 0.5, patch: 16, lodRatio: 2.2, layerRes: 256, triplanar: false, twoScale: false,
    grassRadius: 30, grassDensity: 40, grassSegments: 2, meshDistance: 50, lod1Distance: 50, impostorDistance: 1100,
    impostorRes: 64, impostorFrames: 6, impostorBlend: false, shadowRes: 0, shadowRadius: 0, pcf: 1, horizonRes: 512, maxInstances: 12000, fadeBand: 0, motionVectors: false,
  },
  low: {
    heightRes: 1024, erosionRes: 512, droplets: 0.6, patch: 16, lodRatio: 2.4, layerRes: 512, triplanar: false, twoScale: true,
    grassRadius: 36, grassDensity: 40, grassSegments: 3, meshDistance: 80, lod1Distance: 45, impostorDistance: 1600,
    impostorRes: 96, impostorFrames: 8, impostorBlend: false, shadowRes: 1024, shadowRadius: 90, pcf: 1, horizonRes: 1024, maxInstances: 30000, fadeBand: 10, motionVectors: false,
  },
  medium: {
    heightRes: 2048, erosionRes: 640, droplets: 0.7, patch: 32, lodRatio: 2.6, layerRes: 512, triplanar: true, twoScale: true,
    grassRadius: 52, grassDensity: 64, grassSegments: 4, meshDistance: 120, lod1Distance: 55, impostorDistance: 2400,
    impostorRes: 128, impostorFrames: 8, impostorBlend: true, shadowRes: 2048, shadowRadius: 140, pcf: 1, horizonRes: 1024, maxInstances: 60000, fadeBand: 16, motionVectors: true,
  },
  high: {
    heightRes: 2048, erosionRes: 768, droplets: 0.7, patch: 32, lodRatio: 3, layerRes: 512, triplanar: true, twoScale: true,
    grassRadius: 68, grassDensity: 110, grassSegments: 5, meshDistance: 170, lod1Distance: 70, impostorDistance: 3200,
    impostorRes: 128, impostorFrames: 8, impostorBlend: true, shadowRes: 2048, shadowRadius: 180, pcf: 9, horizonRes: 1024, maxInstances: 90000, fadeBand: 24, motionVectors: true,
  },
};

const blank = new DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1);
blank.needsUpdate = true;

export class SharedUniforms {
  readonly u: Record<string, IUniform> = {
    vdHeightTex: { value: blank as Texture },
    vdNormalTex: { value: blank as Texture },
    vdControlTex: { value: blank as Texture },
    vdNoiseTex: { value: blank as Texture },
    vdTerrain: { value: new Vector4(4096, 4, 1, 0) },
    vdRulesA: { value: new Vector4(-1e9, 1e9, 40, 0.32) },
    vdRulesB: { value: new Vector4(1e9, 300, 1024, 0) },
    vdSnowAspect: { value: new Vector4(0, 1, 0, 0) },
    vdWind: { value: new Vector4(1, 0, 0.3, 0.6) },
    vdTime: { value: 0 },
    vdTimeDelta: { value: 0 },
    vdGrassCol: { value: new Color(0.06, 0.1, 0.025) },
    vdGrassDry: { value: new Color(0.2, 0.17, 0.07) },
    vdMeadowP: { value: new Vector4(0.6, 0.06, 0, 0) },
    vdFrameJitter: { value: 0 },
    vdHorizonTex: { value: blank as Texture },
    vdShadowMap: { value: null as DepthTexture | null },
    vdShadowMatrix: { value: new Matrix4() },
    vdShadowInfo: { value: new Vector4(0, 0, 1 / 2048, 100) },
    vdShadowInfo2: { value: new Vector4(0, 0, 80, 1) },
    vdSunDir: { value: new Vector3(0.3, 0.5, 0.2).normalize() },
    vdSunColor: { value: new Vector3(1, 1, 1) },
  };
  pcf = 1;
  /** defines applied to every Verdant material (tier switches) */
  readonly defines: Record<string, string | number> = {};
}

export interface PatchOptions {
  /** extra GLSL declarations (vertex) */
  vertexPars?: string;
  /** extra GLSL declarations (fragment) */
  fragmentPars?: string;
  /** replacements: [chunk include, code that replaces it (include the chunk yourself if needed)] */
  vertex?: Array<[string, string]>;
  fragment?: Array<[string, string]>;
  /** GLSL expressions for the sun-shadow lookup: world position, world normal, height above terrain */
  shadow?: { pos: string; normal: string; above: string } | null;
  uniforms?: Record<string, IUniform>;
  defines?: Record<string, string | number>;
  key: string;
}

/**
 * Patch a built-in three material. Chains any existing onBeforeCompile and cache key, so core's
 * G-buffer patch, Lumina and Atmos (which chain after us) keep working.
 */
export function patchMaterial(material: Material, shared: SharedUniforms, o: PatchOptions): void {
  const prev = material.onBeforeCompile;
  const prevKey = material.customProgramCacheKey;
  material.onBeforeCompile = function (shader: WebGLProgramParametersWithUniforms, renderer) {
    prev.call(this, shader, renderer);
    Object.assign(shader.uniforms, shared.u, o.uniforms ?? {});
    const defs = Object.entries({ VD_PCF: shared.pcf, ...shared.defines, ...(o.defines ?? {}) }).map(([k, v]) => `#define ${k} ${v}\n`).join('');
    let vs = shader.vertexShader;
    vs = vs.replace('#include <common>', `#include <common>\n${defs}${VD_COMMON}\n${o.vertexPars ?? ''}`);
    for (const [k, v] of o.vertex ?? []) vs = vs.replace(k, v);
    shader.vertexShader = vs;
    let fs = shader.fragmentShader;
    const isLit = fs.includes('#include <lights_physical_pars_fragment>');
    fs = fs.replace('#include <common>', `#include <common>\n${defs}${VD_COMMON}\n${isLit ? VD_SHADOW_PARS : ''}\n${o.fragmentPars ?? ''}`);
    for (const [k, v] of o.fragment ?? []) fs = fs.replace(k, v);
    if (isLit && o.shadow) {
      fs = fs.replace('#include <lights_physical_pars_fragment>', '#include <lights_physical_pars_fragment>\n' + VD_RE_DIRECT);
      fs = fs.replace(
        '#include <lights_fragment_begin>',
        `vdSunView = normalize((viewMatrix * vec4(vdSunDir, 0.0)).xyz);\nvdSunVis = vdSunShadow(${o.shadow.pos}, ${o.shadow.normal}, ${o.shadow.above});\n#include <lights_fragment_begin>`,
      );
    }
    shader.fragmentShader = fs;
  };
  material.customProgramCacheKey = function () {
    // defines are read live at compile time, so they are part of the key (tier changes recompile)
    return prevKey.call(this) + '|vd:' + o.key + shared.pcf + JSON.stringify(shared.defines) + (o.defines ? JSON.stringify(o.defines) : '');
  };
  material.needsUpdate = true;
}
