/**
 * Texture LOD bias for temporal upscaling. A frame rendered at 50 % per axis computes UV
 * derivatives twice as large, so textures are sampled one mip too blurry and alpha-tested
 * cut-outs (fences, foliage) lose coverage. Lens patches built-in three materials so that
 * every `texture2D(s, uv)` in their fragment shader becomes `texture(s, uv, lensMipBias)`, with
 * one shared uniform set to log2(renderScale) + taa.mipBias while the main pass renders, and
 * back to 0 right after it. Chains `onBeforeCompile` / `customProgramCacheKey` like core's
 * G-buffer patch. Custom ShaderMaterials are not touched (they can declare the same uniform).
 */
import type { Material, Mesh, Object3D } from 'three';

export const MIP_BIAS = { value: 0 };
const patched = new WeakSet<Material>();

const PREFIX = /* glsl */ `
uniform float lensMipBias;
#ifdef texture2D
#undef texture2D
#endif
#define texture2D(s, c) texture(s, c, lensMipBias)
`;

export function patchMaterialMipBias(material: Material): void {
  if (patched.has(material)) return;
  patched.add(material);
  const m = material as Material & { isShaderMaterial?: boolean; isRawShaderMaterial?: boolean };
  if (m.isShaderMaterial || m.isRawShaderMaterial) return;
  const prevCompile = material.onBeforeCompile;
  const prevKey = material.customProgramCacheKey;
  material.onBeforeCompile = function (shader, renderer) {
    prevCompile.call(this, shader, renderer);
    if (shader.fragmentShader.includes('lensMipBias')) return;
    shader.uniforms.lensMipBias = MIP_BIAS;
    shader.fragmentShader = PREFIX + shader.fragmentShader;
  };
  material.customProgramCacheKey = function () {
    return prevKey.call(this) + '|lensMip';
  };
  material.needsUpdate = true;
}

export function patchMipBias(obj: Object3D): void {
  const material = (obj as Mesh).material as Material | Material[] | undefined;
  if (!material) return;
  if (Array.isArray(material)) for (const m of material) patchMaterialMipBias(m);
  else patchMaterialMipBias(material);
}
