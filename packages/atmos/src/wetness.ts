/**
 * Wet-surface / puddle / ripple material patch for MeshStandardMaterial & MeshPhysicalMaterial,
 * after Lagarde 2013 ("Water drop 2b – Dynamic rain and its effects", "Water drop 3b – Physically
 * based wet surfaces"). Everything happens BEFORE three's lighting (right after
 * `normal_fragment_maps`), so three's own lights/IBL and the core G-buffer write (and therefore
 * Lumina) all see the wet albedo / roughness / normal.
 *
 * Also hooks the directional-light term to apply cloud shadows (via a macro redirect of
 * `getDirectionalLightInfo`, which leaves every `#include` token intact for other patches).
 *
 * All patched materials share ONE uniform set, so a frame's weather update is a handful of writes.
 */
import type { IUniform, Material, Object3D, Mesh, MeshStandardMaterial } from 'three';
import { OCCLUSION_GLSL } from './rain';

const PARS = /* glsl */ `
uniform float atmosWetness;
uniform float atmosPuddles;
uniform float atmosRipple;
uniform float atmosWetTime;
uniform float atmosPuddleScale;
uniform sampler2D atmosPuddleTex;
uniform sampler2D atmosRippleTex;
uniform sampler2D atmosCloudShadowTex;
uniform vec4 atmosCloudShadowRect;   // minX, minZ (m), 1/extent (m), enabled
${OCCLUSION_GLSL}
vec3 atmosWP;

vec2 atmosRippleLayer(vec2 uv, float t, float weight) {
  vec4 r = texture2D(atmosRippleTex, uv);
  r.yz = r.yz * 2.0 - 1.0;
  float dropFrac = fract(r.w + t);
  float timeFrac = dropFrac - 1.0 + r.x;
  float dropFactor = clamp(0.2 + weight * 0.8 - dropFrac, 0.0, 1.0);
  float f = dropFactor * r.x * sin(clamp(timeFrac * 9.0, 0.0, 3.0) * 3.14159265);
  return r.yz * f;
}
vec2 atmosRipples(vec2 xz, float intensity) {
  vec4 w = clamp((vec4(intensity) - vec4(0.0, 0.25, 0.5, 0.75)) * 4.0, 0.0, 1.0);
  vec2 uv = xz * 1.7;
  float t = atmosWetTime * 1.3;
  vec2 r = atmosRippleLayer(uv + vec2(0.25, 0.0), t, w.x) * w.x
         + atmosRippleLayer(uv * 1.13 + vec2(-0.55, 0.3), t + 0.2, w.y) * w.y
         + atmosRippleLayer(uv * 0.91 + vec2(0.6, 0.85), t + 0.45, w.z) * w.z
         + atmosRippleLayer(uv * 1.21 + vec2(0.5, -0.65), t + 0.7, w.w) * w.w;
  return r;
}
float atmosCloudShadow() {
  if (atmosCloudShadowRect.w < 0.5) return 1.0;
  vec2 uv = (atmosWP.xz - atmosCloudShadowRect.xy) * atmosCloudShadowRect.z;
  return texture2D(atmosCloudShadowTex, vec2(uv.x, uv.y)).r;
}
#if NUM_DIR_LIGHTS > 0
void atmosDirLightInfo(const in DirectionalLight directionalLight, out IncidentLight light) {
  getDirectionalLightInfo(directionalLight, light);
  light.color *= atmosCloudShadow();
}
#endif
`;

const MAIN_START = /* glsl */ `
  atmosWP = transpose(mat3(viewMatrix)) * (-vViewPosition - viewMatrix[3].xyz);
#if NUM_DIR_LIGHTS > 0
  #define getDirectionalLightInfo atmosDirLightInfo
#endif
`;

const AFTER_NORMAL_BEGIN = /* glsl */ `
  vec3 atmosGeoNormal = normal;
`;

const AFTER_NORMAL_MAPS = /* glsl */ `
#ifndef ATMOS_NO_WET
  if (atmosWetness > 0.001) {
    mat3 atmosInvView = transpose(mat3(viewMatrix));
    vec3 wGN = normalize(atmosInvView * atmosGeoNormal);
    vec3 wN = normalize(atmosInvView * normal);
    float exposure = atmosRainExposure(atmosWP + wGN * 0.05);
    float wet = atmosWetness * exposure;
    if (wet > 0.001) {
      float up = smoothstep(0.72, 0.96, wGN.y);
      vec2 pxz = atmosWP.xz * atmosPuddleScale;
      float hgt = texture2D(atmosPuddleTex, pxz).r * 0.7 + texture2D(atmosPuddleTex, pxz * 3.7 + 0.37).b * 0.3;
      float level = mix(0.2, 0.68, atmosPuddles) * smoothstep(0.35, 1.0, wet);
      // edge width grows with the pixel footprint (fwidth) so distant puddle borders don't alias
      float pw = 0.035 + 1.5 * fwidth(hgt);
      float puddle = smoothstep(0.0, pw, level - hgt) * up * step(0.001, atmosPuddles);
      float rim = smoothstep(-0.07, 0.0, level - hgt) * up;
      // porosity: rough dielectrics soak up water (darken), smooth / metallic ones only get a film
      float porosity = clamp((roughnessFactor - 0.2) * 1.5, 0.0, 1.0) * (1.0 - metalnessFactor);
      float soak = wet * mix(0.55, 1.0, rim);
      vec3 base = diffuseColor.rgb;
      vec3 darker = base * mix(1.0, 0.3, porosity);
      // saturation boost of wet porous materials (Lagarde)
      darker = mix(darker, darker * darker / max(dot(darker, vec3(0.333)), 1e-3) * 0.9, 0.35 * porosity);
      diffuseColor.rgb = mix(base, darker, soak);
      // water film: roughness falls towards a thin-water value; vertical faces drain (stay rougher)
      float filmRough = mix(0.34, 0.2, up);
      roughnessFactor = mix(roughnessFactor, min(roughnessFactor, filmRough), clamp(wet * 1.15, 0.0, 1.0));
      // puddles: standing water -> darker bed, mirror roughness, normal flattens to world up
      diffuseColor.rgb *= mix(1.0, 0.35, puddle);
      roughnessFactor = mix(roughnessFactor, 0.015, puddle);
      metalnessFactor = mix(metalnessFactor, 0.0, puddle * 0.7);
      vec3 n = normalize(mix(wN, vec3(0.0, 1.0, 0.0), puddle));
      if (atmosRipple > 0.001) {
        float rAmt = puddle + 0.35 * up * wet * (1.0 - puddle);
        // ripple rings are only resolvable near the camera: fade them by the texel/pixel footprint
        // (minified rings alias into dark specks) and replace them by their mean roughness
        // At grazing angles the footprint is a long thin ellipse: use its geometric mean (rings
        // stay visible, foreshortened, close to the camera instead of vanishing with the long
        // axis), and tilt the normal less, since a small slope swings a grazing reflection a lot.
        vec2 fw = fwidth(atmosWP.xz) * (1.7 * 256.0);
        float rFade = 1.0 - smoothstep(1.2, 3.5, sqrt(max(fw.x * fw.y, 1e-8)));
        float nv = clamp(dot(wN, normalize(cameraPosition - atmosWP)), 0.0, 1.0);
        float graze = mix(0.35, 1.0, smoothstep(0.05, 0.5, nv));
        roughnessFactor = min(1.0, roughnessFactor + atmosRipple * rAmt * 0.05 * (1.0 - rFade));
        if (rFade > 0.0) {
          vec2 rp = atmosRipples(atmosWP.xz, atmosRipple) * rAmt * rFade;
          n = normalize(n + vec3(rp.x, 0.0, rp.y) * (0.35 * graze));
          roughnessFactor = min(1.0, roughnessFactor + length(rp) * 0.05);
        }
      }
      normal = normalize(mat3(viewMatrix) * n);
    }
  }
#endif
`;

const patched = new WeakSet<Material>();

export interface WetnessUniforms {
  [k: string]: IUniform;
}

export function isPatchable(m: Material): boolean {
  return (m as MeshStandardMaterial).isMeshStandardMaterial === true;
}

/** Patch one material (idempotent). Chains existing onBeforeCompile / customProgramCacheKey. */
export function patchMaterial(material: Material, uniforms: WetnessUniforms): boolean {
  if (patched.has(material) || !isPatchable(material)) return false;
  patched.add(material);
  const prevCompile = material.onBeforeCompile;
  const prevKey = material.customProgramCacheKey;
  material.onBeforeCompile = function (shader, renderer) {
    prevCompile.call(this, shader, renderer);
    let fs = shader.fragmentShader;
    if (fs.includes('atmosWetness') || !fs.includes('#include <normal_fragment_maps>')) return;
    for (const k in uniforms) shader.uniforms[k] = uniforms[k];
    const noWet = this.userData.atmosNoWet ? '#define ATMOS_NO_WET\n' : '';
    fs = fs
      .replace('void main() {', noWet + PARS + '\nvoid main() {\n' + MAIN_START)
      .replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n' + AFTER_NORMAL_BEGIN)
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n' + AFTER_NORMAL_MAPS);
    shader.fragmentShader = fs;
  };
  material.customProgramCacheKey = function () {
    return prevKey.call(this) + '|atmosWet' + (this.userData.atmosNoWet ? '0' : '1');
  };
  material.needsUpdate = true;
  return true;
}

/** Patch a material or every standard material under an object. Returns the number patched. */
export function patchTree(target: Material | Object3D, uniforms: WetnessUniforms): number {
  if ((target as Material).isMaterial) return patchMaterial(target as Material, uniforms) ? 1 : 0;
  let n = 0;
  (target as Object3D).traverse((o) => {
    const m = (o as Mesh).material as Material | Material[] | undefined;
    if (!m || !(o as Mesh).isMesh) return;
    if (Array.isArray(m)) { for (const x of m) if (patchMaterial(x, uniforms)) n++; }
    else if (patchMaterial(m, uniforms)) n++;
  });
  return n;
}
