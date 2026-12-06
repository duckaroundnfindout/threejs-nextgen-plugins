/**
 * Shader patches. Horde never replaces three's shaders: it *wraps* `onBeforeCompile` and
 * `customProgramCacheKey` of standard materials so PBR lighting, shadows, env maps, the core
 * G-buffer patch and other plugins' patches (wetness, GI...) keep working.
 *
 * Skinned crowds: per-instance attributes
 *   hordeI0 = (x, y, z, yaw)
 *   hordeI1 = (rowA, rowB, weight10 | flags << 10, tint565 | scale8 << 16)
 * Static instances: hordeI0 = (x, y, z, yaw), hordeI1 = (scale, tint24, phase, lod)
 */
import { MeshDepthMaterial, MeshDistanceMaterial, type IUniform, type Material, type Texture, type WebGLProgramParametersWithUniforms, type WebGLRenderer } from 'three';

export interface SkinUniforms {
  hordeBones: IUniform<Texture | null>;
  hordeBoneTexel: IUniform<{ x: number; y: number }>;
  /** Shared across every Horde material: 0 = off, 1 = LOD colours. */
  hordeDebug: IUniform<number>;
}

const BONE_FUNCS = /* glsl */ `
uniform highp sampler2D hordeBones;
uniform vec2 hordeBoneTexel;
attribute vec4 hordeJoints;
attribute vec4 hordeWeights;
mat4 hordeBoneAt(float j, float row) {
  // 3 texels = 3 rows of a 3x4 matrix; v sits between two frames -> free bilinear frame blend
  float u = (j * 3.0 + 0.5) * hordeBoneTexel.x;
  float v = (row + 0.5) * hordeBoneTexel.y;
  vec4 r0 = textureLod(hordeBones, vec2(u, v), 0.0);
  vec4 r1 = textureLod(hordeBones, vec2(u + hordeBoneTexel.x, v), 0.0);
  vec4 r2 = textureLod(hordeBones, vec2(u + 2.0 * hordeBoneTexel.x, v), 0.0);
  return mat4(r0.x, r1.x, r2.x, 0.0, r0.y, r1.y, r2.y, 0.0, r0.z, r1.z, r2.z, 0.0, r0.w, r1.w, r2.w, 1.0);
}
mat4 hordePose(float row) {
  mat4 m = hordeWeights.x * hordeBoneAt(hordeJoints.x, row);
  if (hordeWeights.y > 0.0) {
    m += hordeWeights.y * hordeBoneAt(hordeJoints.y, row);
    if (hordeWeights.z > 0.0) {
      m += hordeWeights.z * hordeBoneAt(hordeJoints.z, row);
      if (hordeWeights.w > 0.0) m += hordeWeights.w * hordeBoneAt(hordeJoints.w, row);
    }
  }
  return m;
}
`;

const SKIN_VERTEX_PARS = BONE_FUNCS + /* glsl */ `
uniform int hordeDebug;
attribute vec4 hordeI0;
attribute vec4 hordeI1;
#ifdef HORDE_COLOR
attribute vec4 hordeColor;
varying vec3 vHordeColor;
varying vec3 vHordeEmissive;
#endif
mat4 hordeSkinMat;
mat3 hordeRot;
vec3 hordeOrigin;
float hordeScale;
void hordeSetup() {
  uint wf = uint(hordeI1.z + 0.5);
  float w = float(wf & 1023u) / 1023.0;
  uint flags = wf >> 10u;
  mat4 m = hordePose(hordeI1.x);
  if (w > 0.0) m = m * (1.0 - w) + hordePose(hordeI1.y) * w;
  hordeSkinMat = m;
  float c = cos(hordeI0.w), s = sin(hordeI0.w);
  hordeRot = mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
  uint ts = uint(hordeI1.w + 0.5);
  hordeScale = 0.5 + float(ts >> 16u) * (1.5 / 255.0);
  hordeOrigin = hordeI0.xyz;
#ifdef HORDE_COLOR
  vec3 base = hordeColor.rgb;
  uint t = ts & 65535u;
  if (t != 0u && hordeColor.a > 0.0) {
    vec3 tl = vec3(float((t >> 11u) & 31u) / 31.0, float((t >> 5u) & 63u) / 63.0, float(t & 31u) / 31.0);
    tl = pow(tl, vec3(2.2));
    const vec3 L = vec3(0.2126, 0.7152, 0.0722);
    float lb = dot(base, L);
    float lt = max(dot(tl, L), 1e-3);
    base = mix(base, tl * (lb / lt), hordeColor.a);
  }
  vHordeEmissive = vec3(0.0);
  if (hordeDebug == 1) {
    uint lod = flags & 3u;
    base = lod == 0u ? vec3(0.1, 0.8, 0.15) : lod == 1u ? vec3(0.9, 0.75, 0.05) : lod == 2u ? vec3(0.95, 0.3, 0.05) : vec3(0.7, 0.1, 0.9);
  }
  if ((flags & 4u) != 0u) {
    base = mix(base, vec3(1.0, 0.8, 0.2), 0.5);
    vHordeEmissive = vec3(0.6, 0.4, 0.05);
  }
  vHordeColor = base;
#endif
}
`;

const SKIN_NORMAL = /* glsl */ `
objectNormal = hordeRot * (mat3(hordeSkinMat) * objectNormal);
#ifdef USE_TANGENT
objectTangent = hordeRot * (mat3(hordeSkinMat) * objectTangent);
#endif
`;
const SKIN_POSITION = /* glsl */ `
transformed = hordeOrigin + hordeRot * ((hordeSkinMat * vec4(transformed, 1.0)).xyz * hordeScale);
`;

/**
 * Velocity vertex shader for skinned crowds (core `VelocityProvider`): skins the vertex with this
 * frame's instance record (hordeI0/I1) and with the previous frame's (hordeP0/P1, written by the
 * WASM cull in the same compacted order), so both the root motion and the animated pose produce
 * true per-pixel motion vectors.
 */
export const SKIN_VELOCITY_VERT = BONE_FUNCS + /* glsl */ `
attribute vec4 hordeI0;
attribute vec4 hordeI1;
attribute vec4 hordeP0;
attribute vec4 hordeP1;
vec3 hordeSkinPos(vec4 i0, vec4 i1, vec3 p) {
  uint wf = uint(i1.z + 0.5);
  float w = float(wf & 1023u) / 1023.0;
  mat4 m = hordePose(i1.x);
  if (w > 0.0) m = m * (1.0 - w) + hordePose(i1.y) * w;
  float c = cos(i0.w), s = sin(i0.w);
  mat3 rot = mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
  uint ts = uint(i1.w + 0.5);
  float sc = 0.5 + float(ts >> 16u) * (1.5 / 255.0);
  return i0.xyz + rot * ((m * vec4(p, 1.0)).xyz * sc);
}
void main() {
  nextgenVelocity(hordeSkinPos(hordeI0, hordeI1, position), hordeSkinPos(hordeP0, hordeP1, position));
}
`;

// ---------------------------------------------------------------------------------------------
// static instances (+ optional wind sway)
// ---------------------------------------------------------------------------------------------

export interface InstanceUniforms {
  hordeTime: IUniform<number>;
  /** (dirX, dirZ, strength, frequency) */
  hordeWind: IUniform<{ x: number; y: number; z: number; w: number }>;
  /** Height of the mesh (unit scale) used to weight sway (0 at base, 1 at top). */
  hordeWindHeight: IUniform<number>;
  hordeDebug: IUniform<number>;
}

const INST_VERTEX_PARS = /* glsl */ `
uniform float hordeTime;
uniform vec4 hordeWind;
uniform float hordeWindHeight;
uniform int hordeDebug;
attribute vec4 hordeI0;
attribute vec4 hordeI1;
#ifdef HORDE_COLOR
varying vec3 vHordeColor;
varying vec3 vHordeEmissive;
#endif
mat3 hordeRot;
float hordeScale;
vec3 hordeOrigin;
void hordeSetup() {
  float c = cos(hordeI0.w), s = sin(hordeI0.w);
  hordeRot = mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
  hordeScale = hordeI1.x;
  hordeOrigin = hordeI0.xyz;
#ifdef HORDE_COLOR
  uint t = uint(hordeI1.y + 0.5);
  vec3 tint = t == 0u ? vec3(1.0) : pow(vec3(float((t >> 16u) & 255u), float((t >> 8u) & 255u), float(t & 255u)) / 255.0, vec3(2.2));
  if (hordeDebug == 1) {
    float lod = hordeI1.w;
    tint = lod < 0.5 ? vec3(0.1, 0.8, 0.15) : lod < 1.5 ? vec3(0.9, 0.75, 0.05) : lod < 2.5 ? vec3(0.95, 0.3, 0.05) : vec3(0.7, 0.1, 0.9);
  }
  vHordeColor = tint;
  vHordeEmissive = vec3(0.0);
#endif
}
vec3 hordeSway(vec3 p) {
#ifdef HORDE_WIND
  float h = clamp(p.y / max(hordeWindHeight, 1e-3), 0.0, 1.5);
  float ph = hordeI1.z + dot(hordeOrigin.xz, vec2(0.13, 0.17));
  float gust = sin(hordeTime * hordeWind.w + ph) * 0.7 + sin(hordeTime * hordeWind.w * 2.3 + ph * 1.7) * 0.3;
  vec2 o = hordeWind.xy * hordeWind.z * h * h * (0.6 + 0.4 * gust);
  p.xz += o * hordeWindHeight;
  p.y -= dot(o, o) * hordeWindHeight * 0.25;
#endif
  return p;
}
`;
const INST_NORMAL = /* glsl */ `
objectNormal = hordeRot * objectNormal;
#ifdef USE_TANGENT
objectTangent = hordeRot * objectTangent;
#endif
`;
const INST_POSITION = /* glsl */ `
transformed = hordeOrigin + hordeRot * (hordeSway(transformed) * hordeScale);
`;

const COLOR_FRAG_PARS = /* glsl */ `
varying vec3 vHordeColor;
varying vec3 vHordeEmissive;
`;

// ---------------------------------------------------------------------------------------------

export type HordePatchKind = 'skin' | 'instance';

interface PatchOptions {
  kind: HordePatchKind;
  uniforms: Record<string, IUniform>;
  /** Write per-instance colour (main pass). Depth/shadow materials do not need it. */
  color: boolean;
  wind?: boolean;
}

const patched = new WeakMap<Material, string>();

/**
 * Patch a built-in three material for Horde instancing. Chains (wraps) any existing
 * `onBeforeCompile` / `customProgramCacheKey`, so it composes with the core G-buffer patch and
 * other plugins regardless of who patched first.
 */
export function patchHordeMaterial<T extends Material>(material: T, opts: PatchOptions): T {
  const key = `horde-${opts.kind}${opts.color ? '-c' : ''}${opts.wind ? '-w' : ''}`;
  if (patched.get(material) === key) return material;
  patched.set(material, key);
  const prevCompile = material.onBeforeCompile;
  const prevKey = material.customProgramCacheKey;
  material.onBeforeCompile = function (this: Material, shader: WebGLProgramParametersWithUniforms, renderer: WebGLRenderer) {
    Object.assign(shader.uniforms, opts.uniforms);
    const pars = opts.kind === 'skin' ? SKIN_VERTEX_PARS : INST_VERTEX_PARS;
    const normal = opts.kind === 'skin' ? SKIN_NORMAL : INST_NORMAL;
    const position = opts.kind === 'skin' ? SKIN_POSITION : INST_POSITION;
    const defines = (opts.color ? '#define HORDE_COLOR\n' : '') + (opts.wind ? '#define HORDE_WIND\n' : '');
    let vs = shader.vertexShader;
    vs = vs.replace('#include <common>', `#include <common>\n${defines}${pars}`);
    vs = vs.replace(/void\s+main\(\)\s*\{/, (m) => `${m}\n  hordeSetup();`);
    vs = vs.replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>\n${normal}`);
    vs = vs.replace('#include <begin_vertex>', `#include <begin_vertex>\n${position}`);
    shader.vertexShader = vs;
    if (opts.color) {
      let fs = shader.fragmentShader;
      fs = fs.replace('#include <common>', `#include <common>\n${COLOR_FRAG_PARS}`);
      fs = fs.replace('#include <color_fragment>', '#include <color_fragment>\n  diffuseColor.rgb *= vHordeColor;');
      if (fs.includes('#include <emissivemap_fragment>')) {
        fs = fs.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n  totalEmissiveRadiance += vHordeEmissive;');
      }
      shader.fragmentShader = fs;
    }
    // run previously installed hooks last so they see (and may further patch) our code;
    // the core G-buffer patch only touches the fragment output, so order is irrelevant for it
    prevCompile.call(this, shader, renderer);
  };
  material.customProgramCacheKey = function (this: Material) {
    return prevKey.call(this) + '|' + key;
  };
  material.needsUpdate = true;
  return material;
}

/** Depth material for the core depth prepass (no colour writes). */
export function makePrepassDepthMaterial(kind: HordePatchKind, uniforms: Record<string, IUniform>, wind = false): MeshDepthMaterial {
  const m = new MeshDepthMaterial();
  m.colorWrite = false;
  return patchHordeMaterial(m, { kind, uniforms, color: false, wind });
}

/** Depth / distance materials for three's shadow passes. */
export function makeShadowMaterials(kind: HordePatchKind, uniforms: Record<string, IUniform>, wind = false): { depth: MeshDepthMaterial; distance: MeshDistanceMaterial } {
  return {
    depth: patchHordeMaterial(new MeshDepthMaterial(), { kind, uniforms, color: false, wind }),
    distance: patchHordeMaterial(new MeshDistanceMaterial(), { kind, uniforms, color: false, wind }),
  };
}
