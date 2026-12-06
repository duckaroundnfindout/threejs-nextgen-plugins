/**
 * GLSL for Lumina. Every pass is a FullscreenPass (GLSL ES 3.00, core prepends precision + vUv).
 *
 * Conventions
 *   - "view" = three view space (camera looks down -Z). Linear depth = positive distance along -Z.
 *   - World volume: clipmap cascades, toroidally addressed 3D textures (REPEAT wrap does the
 *     toroidal mapping for free: uvw = worldPos / cascadeExtent).
 *   - Radiance volume stores premultiplied (rgb * w, w) with w = 1 for valid surface-adjacent
 *     voxels and 0 for empty / inside-geometry voxels, so trilinear lookups renormalise.
 */
import { GLSL_COMMON } from '@threejs-nextgen/core';
import { BITS_CHUNK, LIGHT_EVAL_CHUNK, LIGHT_TEXELS, LIGHT_UNIFORMS, MAX_LIGHTS, TILE_READ_CHUNK, TILE_SIZE, TILE_WORDS } from './lights-glsl';
import { OCC_CHUNK, OCC_TILE_LOOP_BEGIN, OCC_TILE_LOOP_END, OCC_UNIFORMS } from './occluders-glsl';

export const MAX_CASCADES = 4;
export const MAX_PROXIES = 16;
export const TRUNC_VOXELS = 4;

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** Uniform declarations + sampling / tracing helpers for the world volume. */
export function worldChunk(numCascades: number): string {
  const C = numCascades;
  return /* glsl */ `
#define NUM_CASCADES ${C}
#define LUMINA_TRUNC ${TRUNC_VOXELS.toFixed(1)}
#define MAX_PROXIES ${MAX_PROXIES}
uniform vec4 uCasMin[${MAX_CASCADES}];   // xyz: valid min (world), w: voxel size
uniform vec4 uCasMax[${MAX_CASCADES}];   // xyz: valid max (world), w: 1 / (N * voxel)
${range(C).map((c) => `uniform highp sampler3D uDF${c};\nuniform highp sampler3D uRad${c};`).join('\n')}
uniform int uNumProxies;
uniform mat4 uProxyMat[MAX_PROXIES];
uniform vec4 uProxyExt[MAX_PROXIES];
uniform vec3 uSkyZenith;
uniform vec3 uSkyHorizon;
uniform vec3 uSkyGround;
uniform vec3 uSunDir;     // world, towards the sun
uniform vec3 uSunColor;   // linear radiance scale (colour * intensity)
uniform float uSunTan;    // tan(angular radius) used for penumbrae

bool lInside(int c, vec3 p) {
  return all(greaterThan(p, uCasMin[c].xyz)) && all(lessThan(p, uCasMax[c].xyz));
}
int lCascade(vec3 p) {
  for (int c = 0; c < NUM_CASCADES; c++) if (lInside(c, p)) return c;
  return -1;
}
float lDFRaw(int c, vec3 p) {
  vec3 uvw = p * uCasMax[c].w;
  ${range(C).map((c) => `if (c == ${c}) return textureLod(uDF${c}, uvw, 0.0).r * (LUMINA_TRUNC * uCasMin[${c}].w);`).join('\n  ')}
  return 1e5;
}
vec4 lRadRaw(int c, vec3 p) {
  vec3 uvw = p * uCasMax[c].w;
  ${range(C).map((c) => `if (c == ${c}) return textureLod(uRad${c}, uvw, 0.0);`).join('\n  ')}
  return vec4(0.0);
}
// Analytic proxies (luminaDynamic): spheres, or rounded "core" boxes (w <= 0, -w = rounding).
// A ray that starts on / inside a proxy (the receiver is the proxied object itself, whose render
// surface never matches the proxy) ignores that proxy: lProxyBegin() sets the per-ray skip mask.
int gProxySkip = 0;
float lProxySD(int i, vec3 p) {
  vec3 q = (uProxyMat[i] * vec4(p, 1.0)).xyz;
  vec4 e = uProxyExt[i];
  if (e.w > 0.5) return length(q) - e.x;
  float r = -e.w;
  vec3 b = abs(q) - e.xyz + r;
  return length(max(b, 0.0)) + min(max(b.x, max(b.y, b.z)), 0.0) - r;
}
void lProxyBegin(vec3 P) {
  gProxySkip = 0;
  for (int i = 0; i < MAX_PROXIES; i++) {
    if (i >= uNumProxies) break;
    if (lProxySD(i, P) < 0.06) gProxySkip |= 1 << i;
  }
}
float lProxyDF(vec3 p) {
  float d = 1e5;
  for (int i = 0; i < MAX_PROXIES; i++) {
    if (i >= uNumProxies) break;
    if (((gProxySkip >> i) & 1) != 0) continue;
    d = min(d, lProxySD(i, p));
  }
  return d;
}
// Proxies are coarse stand-ins: their shadows get a minimum penumbra (tan) instead of the sun's
// razor-thin one, so a box proxy reads as a soft blob rather than a hard-edged rectangle.
#define LUMINA_PROXY_TAN 0.08
// Distance to the nearest surface, biased so that 0 ~ "on the surface": a sampled UDF never
// reaches 0 between voxel centres, it bottoms out around half a voxel.
float lSceneDist(int c, vec3 p) {
  float v = uCasMin[c].w;
  return min(lDFRaw(c, p) - 0.5 * v, lProxyDF(p));
}
// Safe step length: the fine field is truncated at LUMINA_TRUNC voxels, so in empty space climb
// to coarser cascades (whose truncation is 2x, 4x... larger) - a mip-chain style sphere trace.
float lStepDist(int c, vec3 p, float raw) {
  float d = raw - 0.5 * uCasMin[c].w;
  int k = c;
  float r = raw;
  for (int i = 0; i < NUM_CASCADES - 1; i++) {
    if (k >= NUM_CASCADES - 1 || r < 0.95 * LUMINA_TRUNC * uCasMin[k].w) break;
    k++;
    if (!lInside(k, p)) break;
    r = lDFRaw(k, p);
    d = max(d, r - 0.9 * uCasMin[k].w);
  }
  return d;
}
vec3 lSky(vec3 d) {
  float y = d.y;
  vec3 up = mix(uSkyHorizon, uSkyZenith, sqrt(clamp(y, 0.0, 1.0)));
  vec3 dn = mix(uSkyHorizon, uSkyGround, clamp(-y * 4.0, 0.0, 1.0));
  return y >= 0.0 ? up : dn;
}

// Sphere-traced soft shadow through the clipmap (+ analytic proxies). Penumbra estimate
// d / (t * tanA) gives contact hardening for free (UE4 DF shadows / Quilez).
float lSoftShadow(vec3 P, vec3 N, vec3 L, float tanA, float maxT, float normalBias, float startBias) {
  int c0 = lCascade(P);
  if (c0 < 0) return 1.0;
  float v0 = uCasMin[c0].w;
  lProxyBegin(P);
  vec3 ro = P + N * (v0 * normalBias);
  float t = v0 * startBias;
  float res = 1.0;
  for (int i = 0; i < SHADOW_STEPS; i++) {
    vec3 p = ro + L * t;
    int c = lCascade(p);
    if (c < 0) break;
    float v = uCasMin[c].w;
    float raw = lDFRaw(c, p);
    float dp = lProxyDF(p);
    // a truncated field says nothing beyond trunc: do not let "far" darken long rays
    if (raw < LUMINA_TRUNC * v * 0.95) res = min(res, (raw - 0.5 * v) / (t * tanA));
    res = min(res, dp / (t * max(tanA, LUMINA_PROXY_TAN)));
    if (res < 0.0) break;
    t += max(min(lStepDist(c, p, raw) + 0.5 * v, dp + 0.5 * v), 0.4 * v);
    if (t > maxT) break;
  }
  res = clamp(res, 0.0, 1.0);
  return res * res * (3.0 - 2.0 * res);
}

// Soft shadow towards a local light: march (0, maxT] from P along dir (unit). tanA = angular
// radius of the light as seen from P. Same estimator as the sun, bounded so the trace stops
// before it reaches the light's own housing / emitter geometry.
#ifdef LOCAL_SHADOW_STEPS
float lSoftShadowTo(vec3 P, vec3 N, vec3 dir, float maxT, float tanA) {
  int c0 = lCascade(P);
  if (c0 < 0) return 1.0;
  float v0 = uCasMin[c0].w;
  lProxyBegin(P);
  vec3 ro = P + N * v0;
  float t = v0 * 0.75;
  if (maxT <= t) return 1.0;
  float res = 1.0;
  for (int i = 0; i < LOCAL_SHADOW_STEPS; i++) {
    vec3 p = ro + dir * t;
    int c = lCascade(p);
    if (c < 0) break;
    float v = uCasMin[c].w;
    float raw = lDFRaw(c, p);
    float dp = lProxyDF(p);
    if (raw < LUMINA_TRUNC * v * 0.95) res = min(res, (raw - 0.5 * v) / (t * tanA));
    res = min(res, dp / (t * max(tanA, LUMINA_PROXY_TAN)));
    if (res < 0.0) break;
    t += max(min(lStepDist(c, p, raw) + 0.5 * v, dp + 0.5 * v), 0.4 * v);
    if (t > maxT) break;
  }
  res = clamp(res, 0.0, 1.0);
  return res * res * (3.0 - 2.0 * res);
}
#endif

// Distance to the first surface along a ray (-1 if none within tMax / the volume).
float lTraceDist(vec3 ro, vec3 rd, float t0, float tMax) {
  lProxyBegin(ro);
  float t = t0;
  for (int i = 0; i < 24; i++) {
    vec3 p = ro + rd * t;
    int c = lCascade(p);
    if (c < 0) return -1.0;
    float v = uCasMin[c].w;
    float raw = lDFRaw(c, p);
    float d = min(raw - 0.5 * v, lProxyDF(p));
    if (d < 0.15 * v) return t;
    t += max(lStepDist(c, p, raw), 0.35 * v);
    if (t > tMax) return -1.0;
  }
  return t;
}

// Trace a (fat) ray through the clipmap and return the radiance of the first surface hit.
// coneTan widens the footprint: wide cones step into coarser cascades (= prefiltered radiance).
// Returns vec4(rgb, 1) on hit, vec4(0) when the ray leaves the volume (caller adds the sky).
vec4 lTraceHit(vec3 ro, vec3 rd, float t0, float tMax, float coneTan, out float tHit);
vec4 lTraceRadiance(vec3 ro, vec3 rd, float t0, float tMax, float coneTan) {
  float th;
  return lTraceHit(ro, rd, t0, tMax, coneTan, th);
}
vec4 lTraceHit(vec3 ro, vec3 rd, float t0, float tMax, float coneTan, out float tHit) {
  lProxyBegin(ro);
  float t = t0;
  tHit = -1.0;
  for (int i = 0; i < TRACE_STEPS; i++) {
    vec3 p = ro + rd * t;
    int c = lCascade(p);
    if (c < 0) return vec4(0.0);
    float foot = coneTan * t;
    for (int k = 0; k < NUM_CASCADES - 1; k++) {
      if (c < NUM_CASCADES - 1 && foot > 2.0 * uCasMin[c].w && lInside(c + 1, p)) c++;
    }
    float v = uCasMin[c].w;
    float raw = lDFRaw(c, p);
    float dp = lProxyDF(p);
    float d = min(raw - 0.5 * v, dp);
    float eps = max(0.1 * v, 0.5 * foot);
    if (d < eps) {
      vec4 r = lRadRaw(c, p - rd * (0.75 * v));
      tHit = t;
      return vec4(r.a > 0.02 ? r.rgb / r.a : vec3(0.0), 1.0);
    }
    t += max(min(lStepDist(c, p, raw), dp), 0.35 * v);
    if (t > tMax) return vec4(0.0);
  }
  // ran out of steps: assume blocked (no sky leak), use whatever radiance is around
  tHit = t;
  vec3 p = ro + rd * t;
  int c = lCascade(p);
  if (c < 0) return vec4(0.0);
  vec4 r = lRadRaw(c, p);
  return vec4(r.a > 0.02 ? r.rgb / r.a : vec3(0.0), 1.0);
}
`;
}

/** Uniforms + helpers shared by the screen-space passes. */
export const VIEW_CHUNK = /* glsl */ `
${GLSL_COMMON}
uniform sampler2D tDepth;
uniform mat4 uProj;
uniform mat4 uInvProj;
uniform mat4 uView;
uniform mat4 uInvView;
uniform mat4 uPrevVP;
uniform vec2 uRes;      // full internal resolution
uniform vec2 uInvRes;
uniform float uNear;
uniform float uFar;
uniform float uFrame;
uniform vec3 uCamPos;

vec3 viewFromLinear(vec2 uv, float z) {
  // ray through uv at view depth z (positive)
  vec4 c = uInvProj * vec4(uv * 2.0 - 1.0, -1.0, 1.0);
  vec3 r = c.xyz / c.w;
  return r * (z / -r.z);
}
float linDepthAt(vec2 uv) { return linearizeDepth(texture(tDepth, uv).r, uNear, uFar); }
vec3 toWorld(vec3 pv) { return (uInvView * vec4(pv, 1.0)).xyz; }
vec3 dirToWorld(vec3 dv) { return mat3(uInvView) * dv; }
vec3 dirToView(vec3 dw) { return mat3(uView) * dw; }
vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}
// cheap bilateral weight for joint upsampling
float bilateralW(float zRef, float z, vec3 nRef, vec3 n) {
  float dz = abs(z - zRef) / max(zRef, 1e-3);
  return exp(-dz * 60.0) * pow(max(dot(nRef, n), 0.0), 8.0) + 1e-4;
}
`;

// ---------------------------------------------------------------------------------------------
// Radiance volume update (per cascade). Writes K layers into a 2D atlas (N x N*K).
// ---------------------------------------------------------------------------------------------
export function radianceUpdateFrag(numCascades: number, cascade: number, rays: number): string {
  return /* glsl */ `
#define SHADOW_STEPS 40
#define TRACE_STEPS 28
#define LOCAL_SHADOW_STEPS 24
${GLSL_COMMON}
${worldChunk(numCascades)}
${LIGHT_UNIFORMS}
${LIGHT_EVAL_CHUNK}
uniform float uLightsInject;   // 0 = local lights do not bounce
uniform int uLightDiffCount;   // lights with a diffuse term come first in the table
uniform float uLightIntensity;
uniform highp sampler3D uSurf;
uniform highp sampler3D uGroup;
uniform highp sampler3D uInd;
uniform float uEmissiveGroups[16];
uniform ivec3 uOrigin;
uniform int uN;
uniform int uPhase;
uniform int uStride;
uniform float uFrame;
uniform float uBlend;
uniform float uBounce;
uniform float uEmissive;
uniform float uSunOn;
uniform vec3 uAmbient;
uniform float uHasSky;
uniform float uFireflyClamp;
layout(location = 0) out vec4 outRad;
layout(location = 1) out vec4 outInd;

float dfAt(ivec3 t) {
  ivec3 w = (t % uN + uN) % uN;
  return texelFetch(uDF${cascade}, w, 0).r;
}
vec2 h2(vec3 p, float s) {
  return fract(sin(vec2(dot(p, vec3(12.9898, 78.233, 37.719)) + s, dot(p, vec3(39.346, 11.135, 83.155)) + s * 1.37)) * 43758.5453);
}
vec3 cosineDir(vec3 n, vec2 u) {
  float phi = TAU * u.x;
  float r = sqrt(u.y);
  vec3 t = normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
  vec3 b = cross(n, t);
  return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u.y)));
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  int tile = px.y / uN;
  ivec3 tex = ivec3(px.x, px.y - tile * uN, (uPhase + tile * uStride) % uN);
  ivec3 om = (uOrigin % uN + uN) % uN;
  ivec3 rel = ((tex - om) % uN + uN) % uN;
  vec3 vox = vec3(uOrigin + rel);
  float v = uCasMin[${cascade}].w;
  vec3 p = (vox + 0.5) * v;
  float dn = texelFetch(uDF${cascade}, tex, 0).r;
  float d = dn * LUMINA_TRUNC * v;
  vec4 surf = texelFetch(uSurf, tex, 0);
  int code = int(surf.a * 255.0 + 0.5);
  outInd = vec4(0.0);
  if (d > 2.25 * v || code == 0) { outRad = vec4(0.0); return; }

  float dxp = dfAt(tex + ivec3(1, 0, 0)), dxm = dfAt(tex - ivec3(1, 0, 0));
  float dyp = dfAt(tex + ivec3(0, 1, 0)), dym = dfAt(tex - ivec3(0, 1, 0));
  float dzp = dfAt(tex + ivec3(0, 0, 1)), dzm = dfAt(tex - ivec3(0, 0, 1));
  vec3 g = vec3(dxp - dxm, dyp - dym, dzp - dzm);
  float gl = length(g);
  if (gl < 1e-5) { outRad = vec4(0.0); return; }
  vec3 n = g / gl;

  vec3 Lo;
  if (code >= 2) {
    // emission lives on the surface: fade it across the voxel band so rays that merely pass
    // near a thin emitter (inside its voxelised "halo") do not see a fat glowing blob
    int grp = int(texelFetch(uGroup, tex, 0).r * 255.0 + 0.5);
    float gs = uEmissiveGroups[clamp(grp, 0, 15)];
    Lo = surf.rgb * exp2(float(code - 2) / 253.0 * 14.0 - 6.0) * uEmissive * gs * smoothstep(2.0 * v, 0.6 * v, d);
  } else {
    vec3 albedo = surf.rgb;
    vec3 ro = p + n * max(0.0, 1.0 * v - d);
    vec3 E = vec3(0.0);
    float ndl = dot(n, uSunDir);
    if (uSunOn > 0.5 && ndl > 0.0) {
      E += uSunColor * ndl * lSoftShadow(ro, n, uSunDir, max(uSunTan, 0.02), 200.0, 0.0, 0.75);
    }
    // indirect: a few stratified cosine rays through the clipmap (reads last frame's radiance:
    // infinite bounces by feedback)
    vec3 ind = vec3(0.0);
    for (int r = 0; r < ${rays}; r++) {
      vec2 u = fract(h2(vox, uFrame * 7.31) + vec2(float(r) / float(${rays}), float(r) * 0.618034));
      vec3 dir = cosineDir(n, u);
      vec4 h = lTraceRadiance(ro, dir, 0.75 * v, 60.0, 0.15);
      vec3 L = h.a > 0.5 ? h.rgb : (uHasSky > 0.5 ? lSky(dir) : uAmbient);
      // soft firefly clamp: rare hits on small, very bright emitters otherwise speckle the volume
      float lum = dot(L, vec3(0.2126, 0.7152, 0.0722));
      ind += L * (uFireflyClamp / max(uFireflyClamp, lum));
    }
    ind *= uBounce / float(${rays});
    // local lights (many-lights path): exact unshadowed sum, one DF shadow ray towards a light
    // picked proportionally to its contribution (weighted reservoir), unbiased per channel.
    // The estimate is noisy per voxel; it goes through the same spatio-temporal filter as the
    // indirect rays below.
    if (uLightsInject > 0.5 && uLightDiffCount > 0) {
      uint seed = uint(vox.x * 73.0 + vox.y * 9157.0 + vox.z * 31337.0) * 747796405u + uint(uFrame) * 2891336453u;
      vec3 exact = vec3(0.0);
      vec3 pickC = vec3(0.0);
      float pickF = 0.0, W = 0.0;
      int pick = -1;
      for (int i = 0; i < ${MAX_LIGHTS}; i++) {
        if (i >= uLightDiffCount) break;
        vec4 bs = texelFetch(tLights, ivec2(${LIGHT_TEXELS}, i), 0);
        vec3 dd = p - bs.xyz;
        if (dot(dd, dd) > bs.w * bs.w) continue;
        LLight Lt = lFetchLight(tLights, i);
        if (Lt.diffMul <= 0.0) continue;
        vec3 dI, sI;
        lEval(Lt, ro, n, n, n, 1.0, vec3(0.0), false, tLTC1, tLTC2, dI, sI);
        vec3 c = dI * Lt.diffMul;
        float f = dot(c, vec3(0.2126, 0.7152, 0.0722));
        if (f <= 0.0) continue;
        if ((Lt.flags & 1) == 0) { exact += c; continue; }
        W += f;
        seed = seed * 747796405u + 2891336453u;
        if (float(seed >> 8u) * (1.0 / 16777216.0) * W < f) { pick = i; pickC = c; pickF = f; }
      }
      vec3 El = exact;
      if (pick >= 0) {
        LLight Lt = lFetchLight(tLights, pick);
        float size;
        vec3 T = lShadowTarget(Lt, ro, size);
        vec3 Lv = T - ro;
        float D = length(Lv);
        int ct = lCascade(T);
        float vt = ct >= 0 ? uCasMin[ct].w : 4.0 * v;
        float vis = lSoftShadowTo(ro, n, Lv / max(D, 1e-4), D - size - 1.5 * vt, clamp(size / max(D, 1e-3), 0.02, 0.8));
        El += pickC * (W / pickF) * vis;
      }
      ind += El * (uLightIntensity / PI);
    }
    // spatio-temporal denoise of the indirect term: history of this voxel + its neighbours in
    // the surface's tangent plane (same side, similar distance), like a tiny irradiance cache
    vec4 h0 = texelFetch(uInd, tex, 0);
    vec3 hist = h0.a > 0.5 ? h0.rgb : vec3(0.0);
    float hw = h0.a > 0.5 ? 1.0 : 0.0;
    float dax[6] = float[6](dxp, dxm, dyp, dym, dzp, dzm);
    for (int k = 0; k < 6; k++) {
      int axis = k >> 1;
      if (abs(n[axis]) > 0.6) continue;
      if (abs(dax[k] - dn) * LUMINA_TRUNC > 0.6) continue;
      ivec3 o = ivec3(0); o[axis] = (k & 1) == 0 ? 1 : -1;
      vec4 hn = texelFetch(uInd, ((tex + o) % uN + uN) % uN, 0);
      if (hn.a > 0.5) { hist += hn.rgb; hw += 1.0; }
      // second ring (same side of the surface)
      ivec3 q2 = ((tex + 2 * o) % uN + uN) % uN;
      if (abs(texelFetch(uDF${cascade}, q2, 0).r - dn) * LUMINA_TRUNC < 0.6) {
        vec4 h2v = texelFetch(uInd, q2, 0);
        if (h2v.a > 0.5) { hist += h2v.rgb * 0.5; hw += 0.5; }
      }
    }
    vec3 indF = hw > 0.0 ? mix(hist / hw, ind, uBlend) : ind;
    outInd = vec4(indF, 1.0);
    Lo = albedo * (E * (1.0 / PI) + indF);
  }
  // voxels whose centre sits (almost) on the surface have unreliable gradients / sidedness:
  // give them little weight so lookups (which happen ~1 voxel off the surface) use cleaner ones
  float w = mix(0.08, 1.0, smoothstep(0.15, 0.5, dn * LUMINA_TRUNC)) * (gl > 0.25 ? 1.0 : gl * 4.0);
  outRad = vec4(max(Lo, 0.0) * w, w);
}`;
}

// ---------------------------------------------------------------------------------------------
// Screen-space shadow mask (prepare stage, prepass depth). DF soft shadow + contact shadow.
// ---------------------------------------------------------------------------------------------
export function shadowMaskFrag(numCascades: number, steps: number, contactSteps: number): string {
  return /* glsl */ `
#define SHADOW_STEPS ${steps}
#define TRACE_STEPS 1
${VIEW_CHUNK}
${numCascades > 0 ? worldChunk(numCascades) : 'uniform vec3 uSunDir;\nuniform float uSunTan;'}
uniform float uDFOn;
uniform float uContactOn;
uniform float uContactLen;
uniform float uNormalBias;
uniform float uStartBias;
uniform int uOccMask;
${OCC_UNIFORMS}
${BITS_CHUNK}
${OCC_CHUNK}
out vec4 fragColor;

float contactShadow(vec3 P, vec3 N, vec3 L, float jitter) {
  float z0 = -P.z;
  vec3 ro = P + N * (0.004 * z0);
  float len = uContactLen;
  float occ = 0.0;
  for (int i = 0; i < ${contactSteps}; i++) {
    float t = (float(i) + jitter) / float(${contactSteps});
    vec3 p = ro + L * (t * len);
    vec4 c = uProj * vec4(p, 1.0);
    vec2 uv = c.xy / c.w * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
    float sceneZ = linDepthAt(uv);
    float rayZ = -p.z;
    float dz = rayZ - sceneZ;
    float thick = 0.03 + 0.015 * rayZ;
    if (dz > 0.0015 * rayZ && dz < thick) {
      occ = 1.0 - smoothstep(0.6, 1.0, t);
      break;
    }
  }
  return 1.0 - occ;
}

void main() {
  float d = texture(tDepth, vUv).r;
  if (d >= 1.0) { fragColor = vec4(1.0); return; }
  vec3 Pv = viewPosFromDepth(vUv, d, uInvProj);
  vec3 Nv = viewNormalFromDepth(tDepth, vUv, uInvRes, uInvProj);
  vec3 Lv = normalize(dirToView(uSunDir));
  float s = 1.0;
  float ndl = dot(Nv, Lv);
  if (ndl <= 0.0) { fragColor = vec4(0.0); return; }
#if ${numCascades} > 0
  if (uDFOn > 0.5) {
    vec3 P = toWorld(Pv);
    vec3 N = dirToWorld(Nv);
    s = lSoftShadow(P, N, uSunDir, uSunTan, 300.0, uNormalBias, uStartBias);
    // at grazing N.L the voxelised receiver shadows itself in voxel-sized steps; shading is ~0
    // there anyway, so fade the DF term out (contact shadows still apply)
    s = max(s, 1.0 - smoothstep(0.04, 0.25, dot(N, uSunDir)));
  }
#endif
  if (uContactOn > 0.5 && s > 0.0) {
    float j = ign(gl_FragCoord.xy, 0.0);
    s = min(s, contactShadow(Pv, Nv, Lv, j));
  }
  // analytic dynamic occluders (characters, cars): cone-vs-capsule / box soft shadows
  if (uOccCount > 0 && (uOccMask & 2) != 0 && s > 0.0) {
    ivec2 fp = ivec2(vUv * uRes);   // full-res pixel (the mask may be half res)
    vec3 Po = toWorld(Pv) + dirToWorld(Nv) * 0.02;
    float tanA = uSunTan * uOccSoftness;
${OCC_TILE_LOOP_BEGIN}
        Occ o = occGet(occI);
        if ((o.flags & 2) != 0) s *= occVis(o, Po, uSunDir, uOccSunLen, tanA);
${OCC_TILE_LOOP_END}
  }
  fragColor = vec4(s, s, s, 1.0);
}`;
}

// ---------------------------------------------------------------------------------------------
// Half-res G-buffer: x = linear depth, yzw = view normal (from G-buffer, or reconstructed)
// ---------------------------------------------------------------------------------------------
export const GB_DOWN_FRAG = /* glsl */ `
${VIEW_CHUNK}
uniform sampler2D tNormal;
uniform float uHasNormal;
out vec4 fragColor;
void main() {
  ivec2 hp = ivec2(gl_FragCoord.xy);
  ivec2 fp = min(hp * 2, ivec2(uRes) - 1);
  float d = texelFetch(tDepth, fp, 0).r;
  if (d >= 1.0) { fragColor = vec4(0.0); return; }
  vec2 uv = (vec2(fp) + 0.5) * uInvRes;
  vec3 n = uHasNormal > 0.5 ? texelFetch(tNormal, fp, 0).xyz : vec3(0.0);
  if (dot(n, n) < 0.01) n = viewNormalFromDepth(tDepth, uv, uInvRes, uInvProj);
  fragColor = vec4(linearizeDepth(d, uNear, uFar), normalize(n));
}`;

// ---------------------------------------------------------------------------------------------
// Screen-space GI + AO with visibility bitmasks; free sectors are filled from the world volume.
// ---------------------------------------------------------------------------------------------
export function ssgiFrag(numCascades: number, slices: number, steps: number, traceSteps = 32): string {
  return /* glsl */ `
#define SHADOW_STEPS 1
#define TRACE_STEPS ${traceSteps}
${VIEW_CHUNK}
${numCascades > 0 ? worldChunk(numCascades) : `uniform vec3 uSkyZenith;\nuniform vec3 uSkyHorizon;\nuniform vec3 uSkyGround;\nvec3 lSky(vec3 d){ return mix(uSkyHorizon, uSkyZenith, clamp(d.y,0.0,1.0)); }`}
uniform sampler2D tGB;        // half-res (linZ, normal)
uniform sampler2D tLit;       // previous frame diffuse-lit HDR (mipmapped)
uniform vec2 uHalfRes;
uniform float uRadius;        // world radius
uniform float uMaxRadiusPx;
uniform float uThickness;
uniform float uWorldOn;
uniform float uSkyOn;
uniform vec3 uAmbient;        // fallback mean radiance (ambient lights / pi)
uniform vec3 uHemiSky;
uniform vec3 uHemiGround;
uniform float uSSOn;
out vec4 fragColor;

int popcnt(uint v) {
  v = v - ((v >> 1u) & 0x55555555u);
  v = (v & 0x33333333u) + ((v >> 2u) & 0x33333333u);
  return int((((v + (v >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u);
}
int lowestBit(uint v) { return popcnt((v & (~v + 1u)) - 1u); }
uint sectorBits(float u0, float u1) {
  uint start = uint(clamp(u0, 0.0, 1.0) * 32.0);
  uint count = uint(ceil(clamp(u1 - u0, 0.0, 1.0) * 32.0));
  if (count == 0u) return 0u;
  uint m = count >= 32u ? 0xFFFFFFFFu : ((1u << count) - 1u);
  return start >= 32u ? 0u : (m << start);
}
vec3 fallbackRadiance(vec3 dw) {
  return uAmbient + mix(uHemiGround, uHemiSky, dw.y * 0.5 + 0.5);
}

void main() {
  ivec2 hp = ivec2(gl_FragCoord.xy);
  vec4 g = texelFetch(tGB, hp, 0);
  if (g.x <= 0.0) { fragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
  vec2 fpx = vec2(hp * 2) + 0.5;
  vec2 uv = fpx * uInvRes;
  vec3 P = viewFromLinear(uv, g.x);
  vec3 N = g.yzw;
  vec3 V = normalize(-P);
  vec3 Pw = toWorld(P);
  vec3 Nw = dirToWorld(N);

  float n0 = ign(vec2(hp), uFrame);
  float n1 = ign(vec2(hp) + vec2(37.0, 11.0), uFrame + 13.0);
  vec2 rnd = hash22(vec2(hp) + fract(uFrame * 0.6180339) * 97.0);

  float radiusPx = uRadius * uProj[1][1] * 0.5 * uRes.y / g.x;
  radiusPx = min(radiusPx, uMaxRadiusPx);

  vec3 gi = vec3(0.0);
  float ao = 0.0;
  float wsum = 0.0;
  for (int s = 0; s < ${slices}; s++) {
    float phi = (float(s) + n0) * (PI / float(${slices}));
    vec2 dir = vec2(cos(phi), sin(phi));
    vec3 dirV = vec3(dir, 0.0);
    vec3 ortho = dirV - dot(dirV, V) * V;
    vec3 orthoU = normalize(ortho);
    vec3 axis = cross(dirV, V);
    vec3 projN = N - axis * dot(N, axis);
    float projLen = length(projN);
    if (projLen < 1e-4) continue;
    float cosN = clamp(dot(projN, V) / projLen, -1.0, 1.0);
    float nAng = sign(dot(projN, ortho)) * acos(cosN);
    uint mask = 0u;
    vec3 sliceGI = vec3(0.0);
    if (uSSOn > 0.5 && radiusPx > 2.0) {
      for (int side = 0; side < 2; side++) {
        float sgn = side == 0 ? 1.0 : -1.0;
        for (int i = 0; i < ${steps}; i++) {
          float t = (float(i) + fract(n1 + float(i) * 0.618034)) / float(${steps});
          t = t * t;
          float off = max(t * radiusPx, float(i + 1) * 2.0);
          vec2 spx = fpx + sgn * dir * off;
          if (any(lessThan(spx, vec2(0.0))) || any(greaterThanEqual(spx, uRes))) break;
          ivec2 shp = ivec2(spx * 0.5);
          vec4 sg = texelFetch(tGB, shp, 0);
          if (sg.x <= 0.0) continue;
          vec2 suv = (vec2(shp * 2) + 0.5) * uInvRes;
          vec3 S = viewFromLinear(suv, sg.x);
          vec3 delta = S - P;
          float dl = length(delta);
          if (dl < 1e-4) continue;
          vec3 Sb = S + normalize(S) * uThickness;
          vec3 deltaB = Sb - P;
          float hf = sgn * acos(clamp(dot(delta / dl, V), -1.0, 1.0));
          float hb = sgn * acos(clamp(dot(normalize(deltaB), V), -1.0, 1.0));
          float a = clamp(hf - nAng, -0.5 * PI, 0.5 * PI);
          float b = clamp(hb - nAng, -0.5 * PI, 0.5 * PI);
          float u0 = sin(min(a, b)) * 0.5 + 0.5;
          float u1 = sin(max(a, b)) * 0.5 + 0.5;
          uint bits = sectorBits(u0, u1);
          uint nb = bits & ~mask;
          if (nb != 0u) {
            vec3 Sw = toWorld(S);
            vec4 pc = uPrevVP * vec4(Sw, 1.0);
            vec2 puv = pc.xy / pc.w * 0.5 + 0.5;
            if (all(greaterThan(puv, vec2(0.0))) && all(lessThan(puv, vec2(1.0)))) {
              vec3 Ls = textureLod(tLit, puv, 1.0 + 2.0 * t).rgb;
              float facing = smoothstep(-0.05, 0.25, dot(sg.yzw, -delta / dl));
              sliceGI += Ls * facing * (float(popcnt(nb)) / 32.0);
            }
          }
          mask |= bits;
          if (mask == 0xFFFFFFFFu) break;
        }
      }
    }
    // fill the unoccluded part of the slice with one stochastic world-space ray
    uint freeBits = ~mask;
    int nf = popcnt(freeBits);
    if (nf > 0) {
      int k = min(int(rnd.x * float(nf)), nf - 1);
      uint b = freeBits;
      for (int j = 0; j < 32; j++) { if (j >= k) break; b &= b - 1u; }
      int bit = lowestBit(b);
      float u = (float(bit) + rnd.y) / 32.0;
      float h = asin(clamp(2.0 * u - 1.0, -1.0, 1.0)) + nAng;
      vec3 dv = cos(h) * V + sin(h) * orthoU;
      vec3 dw = normalize(dirToWorld(dv));
      vec3 Lw;
#if ${numCascades} > 0
      if (uWorldOn > 0.5) {
        int c0 = lCascade(Pw);
        float v0 = c0 >= 0 ? uCasMin[c0].w : 0.2;
        vec4 hit = lTraceRadiance(Pw + Nw * (0.5 * v0), dw, 0.75 * v0, 80.0, 0.1);
        Lw = hit.a > 0.5 ? hit.rgb : (uSkyOn > 0.5 ? lSky(dw) : fallbackRadiance(dw));
      } else
#endif
      Lw = fallbackRadiance(dw);
      sliceGI += Lw * (float(nf) / 32.0);
    }
    gi += sliceGI * projLen;
    ao += (1.0 - float(popcnt(mask)) / 32.0) * projLen;
    wsum += projLen;
  }
  if (wsum > 0.0) { gi /= wsum; ao /= wsum; } else { ao = 1.0; }
  fragColor = vec4(gi, ao);
}`;
}

// ---------------------------------------------------------------------------------------------
// Temporal accumulation (half res) with per-tap depth-validated bilinear history.
// ---------------------------------------------------------------------------------------------
export const TEMPORAL_FRAG = /* glsl */ `
${VIEW_CHUNK}
uniform sampler2D tCur;
uniform sampler2D tGB;
uniform sampler2D tGBPrev;
uniform sampler2D tHist;
uniform sampler2D tHistAge;
uniform vec2 uHalfRes;
uniform float uMaxAge;
uniform float uClamp;
uniform float uReset;
uniform sampler2D tVel;     // shared motion vectors (ctx.velocityTexture), when present
uniform float uVelOn;
uniform float uReject;      // 1 = variance-guided history restart
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outAge;

void main() {
  ivec2 hp = ivec2(gl_FragCoord.xy);
  vec4 cur = texelFetch(tCur, hp, 0);
  vec4 g = texelFetch(tGB, hp, 0);
  if (g.x <= 0.0 || uReset > 0.5) { outColor = cur; outAge = vec4(1.0); return; }
  vec2 uv = (vec2(hp * 2) + 0.5) * uInvRes;
  vec3 P = viewFromLinear(uv, g.x);
  vec3 Pw = toWorld(P);
  vec4 pc = uPrevVP * vec4(Pw, 1.0);
  vec2 puv = pc.xy / pc.w * 0.5 + 0.5;
  float pz = pc.w;
  // moving objects: camera reprojection lands on whatever was behind them last frame; follow the
  // object's own motion vector (and keep its history short: its lighting changes as it moves)
  float maxAge = uMaxAge;
  if (uVelOn > 0.5) {
    vec4 vel = texelFetch(tVel, min(hp * 2, ivec2(uRes) - 1), 0);
    if (vel.w > 0.5) { puv = uv - vel.xy; pz = vel.z; maxAge = min(maxAge, 6.0); }
  }
  vec4 hist = vec4(0.0);
  float age = 0.0;
  float wsum = 0.0;
  if (all(greaterThan(puv, vec2(0.0))) && all(lessThan(puv, vec2(1.0)))) {
    vec2 hpos = puv * uHalfRes - 0.5;
    vec2 f = fract(hpos);
    ivec2 b = ivec2(floor(hpos));
    for (int j = 0; j < 4; j++) {
      ivec2 o = ivec2(j & 1, j >> 1);
      ivec2 q = clamp(b + o, ivec2(0), ivec2(uHalfRes) - 1);
      vec4 pg = texelFetch(tGBPrev, q, 0);
      float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
      float dz = abs(pg.x - pz) / max(pz, 1e-3);
      w *= (pg.x > 0.0 && dz < 0.04 && dot(pg.yzw, g.yzw) > 0.8) ? 1.0 : 0.0;
      hist += texelFetch(tHist, q, 0) * w;
      age += texelFetch(tHistAge, q, 0).r * w;
      wsum += w;
    }
  }
  if (wsum < 0.05) { outColor = cur; outAge = vec4(1.0); return; }
  hist /= wsum;
  age /= wsum;
  // neighbourhood clamp (mean +- k*sigma of the noisy input) limits ghosting from moving lights
  vec4 m1 = vec4(0.0), m2 = vec4(0.0);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec4 s = texelFetch(tCur, clamp(hp + ivec2(x, y), ivec2(0), ivec2(uHalfRes) - 1), 0);
    m1 += s; m2 += s * s;
  }
  m1 /= 9.0; m2 /= 9.0;
  vec4 sigma = sqrt(max(m2 - m1 * m1, 0.0));
  vec4 histC = clamp(hist, m1 - uClamp * sigma, m1 + uClamp * sigma);
  // variance-guided response: history that had to be clamped far (moving shadows / lights,
  // disocclusions the depth test missed) is mostly stale, so restart its accumulation
  vec4 off = abs(hist - histC) / max(sigma, 0.02 * abs(m1) + 1e-4);
  float stale = uReject * smoothstep(0.5, 2.0, max(max(off.x, off.y), max(off.z, off.w)));
  age = min(age + 1.0, mix(maxAge, 3.0, stale));
  outColor = mix(histC, cur, 1.0 / age);
  outAge = vec4(age);
}`;

// Edge-aware spatial filter (one a-trous iteration, 5x5 taps at uStep spacing).
export const SPATIAL_FRAG = /* glsl */ `
${VIEW_CHUNK}
uniform sampler2D tIn;
uniform sampler2D tGB;
uniform sampler2D tAge;
uniform vec2 uHalfRes;
uniform float uStep;
out vec4 fragColor;
void main() {
  ivec2 hp = ivec2(gl_FragCoord.xy);
  vec4 g = texelFetch(tGB, hp, 0);
  vec4 c = texelFetch(tIn, hp, 0);
  if (g.x <= 0.0) { fragColor = c; return; }
  float age = texelFetch(tAge, hp, 0).r;
  // young history -> wider filter
  float stepPx = uStep * (age < 4.0 ? 2.0 : 1.0);
  vec4 acc = c;
  float wsum = 1.0;
  const float kw[3] = float[3](1.0, 0.66, 0.33);
  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
    if (x == 0 && y == 0) continue;
    ivec2 q = hp + ivec2(vec2(x, y) * stepPx);
    if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, ivec2(uHalfRes)))) continue;
    vec4 sg = texelFetch(tGB, q, 0);
    if (sg.x <= 0.0) continue;
    float w = kw[abs(x)] * kw[abs(y)] * bilateralW(g.x, sg.x, g.yzw, sg.yzw);
    acc += texelFetch(tIn, q, 0) * w;
    wsum += w;
  }
  fragColor = acc / wsum;
}`;

// ---------------------------------------------------------------------------------------------
// Diffuse composite: scene HDR + albedo * indirect diffuse (joint-bilateral upsampled).
// ---------------------------------------------------------------------------------------------
export const UPSAMPLE_CHUNK = /* glsl */ `
vec4 upsampleHalf(sampler2D tex, sampler2D gb, vec2 halfRes, vec2 fragPx, float z, vec3 n) {
  vec2 hpos = fragPx * 0.5 - 0.5;
  ivec2 b = ivec2(floor(hpos));
  vec2 f = fract(hpos);
  vec4 acc = vec4(0.0);
  float wsum = 0.0;
  for (int j = 0; j < 4; j++) {
    ivec2 o = ivec2(j & 1, j >> 1);
    ivec2 q = clamp(b + o, ivec2(0), ivec2(halfRes) - 1);
    vec4 g = texelFetch(gb, q, 0);
    float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) + 0.02;
    w *= g.x > 0.0 ? bilateralW(z, g.x, n, g.yzw) : 1e-4;
    acc += texelFetch(tex, q, 0) * w;
    wsum += w;
  }
  return acc / max(wsum, 1e-5);
}
// Jimenez et al. 2016 (GTAO): occlusion as seen through several bounces off surfaces of this
// albedo; bright materials lose less light in their creases, and the lost light is tinted.
vec3 aoMultiBounce(float v, vec3 albedo) {
  vec3 a = 2.0404 * albedo - 0.3324;
  vec3 b = -4.7951 * albedo + 0.6417;
  vec3 c = 2.7552 * albedo + 0.6903;
  return max(vec3(v), ((v * a + b) * v + c) * v);
}
vec2 envBRDFApprox(float NoV, float r) {
  const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
  const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
  vec4 q = r * c0 + c1;
  float a004 = min(q.x * q.x, exp2(-9.28 * NoV)) * q.x + q.y;
  return vec2(-1.04, 1.04) * a004 + q.zw;
}
`;

export const DIFFUSE_COMPOSITE_FRAG = /* glsl */ `
${VIEW_CHUNK}
${UPSAMPLE_CHUNK}
${LIGHT_UNIFORMS}
${LIGHT_EVAL_CHUNK}
${BITS_CHUNK}
${TILE_READ_CHUNK}
uniform sampler2D tInput;
uniform sampler2D tNormal;
uniform sampler2D tAlbedo;
uniform sampler2D tGI;
uniform sampler2D tGB;
uniform sampler2D tVis;
uniform vec2 uHalfRes;
uniform float uGIOn;
uniform float uAOOn;
uniform float uGIIntensity;
uniform float uAOIntensity;
uniform float uAOOnGI;
uniform vec3 uAmbient;
uniform vec3 uHemiSky;
uniform vec3 uHemiGround;
uniform float uIndirectOn;
uniform float uLightsOn;
uniform float uLightShadowOn;
uniform float uLightIntensity;
uniform int uLightDebug;      // 1: output local lights only
uniform sampler2D tOccOut;
uniform float uOccOn;
out vec4 fragColor;
void main() {
  ivec2 fp = ivec2(gl_FragCoord.xy);
  vec4 hdr = texelFetch(tInput, fp, 0);
  float d = texelFetch(tDepth, fp, 0).r;
  vec4 nr = texelFetch(tNormal, fp, 0);
  if (d >= 1.0 || dot(nr.xyz, nr.xyz) < 0.01) { fragColor = uLightDebug == 1 ? vec4(0.0) : hdr; return; }
  vec4 am = texelFetch(tAlbedo, fp, 0);
  vec3 N = normalize(nr.xyz);
  float z = linearizeDepth(d, uNear, uFar);
  vec3 P = viewFromLinear(gl_FragCoord.xy * uInvRes, z);
  vec3 outc = hdr.rgb;
  // dynamic occluders (half-res OCC pass): x = contact AO, y = local-light visibility ratio
  vec2 occ = uOccOn > 0.5 ? upsampleHalf(tOccOut, tGB, uHalfRes, gl_FragCoord.xy, z, N).xy : vec2(1.0);
  float occA = occ.x;
  if (uIndirectOn > 0.5) {
    vec4 gi = upsampleHalf(tGI, tGB, uHalfRes, gl_FragCoord.xy, z, N);
    float NoV = clamp(dot(N, normalize(-P)), 0.0, 1.0);
    vec2 ab = envBRDFApprox(NoV, nr.a);
    float specD = 0.04 * ab.x + ab.y;
    vec3 diffAlbedo = am.rgb * (1.0 - am.a) * (1.0 - specD);
    float ao = uAOOn > 0.5 ? mix(1.0, gi.a, uAOIntensity) : 1.0;
    vec3 irr;
    if (uGIOn > 0.5) {
      irr = gi.rgb * uGIIntensity * aoMultiBounce(mix(1.0, ao, uAOOnGI) * occA, am.rgb);
    } else {
      vec3 Nw = dirToWorld(N);
      irr = (uAmbient + mix(uHemiGround, uHemiSky, Nw.y * 0.5 + 0.5)) * aoMultiBounce(ao * occA, am.rgb);
    }
    outc += diffAlbedo * irr;
  }
  vec3 lights = vec3(0.0);
  if (uLightsOn > 0.5) {
    vec3 Pw = toWorld(P);
    vec3 Nw = normalize(dirToWorld(N));
    vec3 V = normalize(uCamPos - Pw);
    vec3 R = reflect(-V, Nw);
    float rough = nr.a;
    vec3 diffC = am.rgb * (1.0 - am.a) / PI;
    vec3 F0 = mix(vec3(0.04), am.rgb, am.a);
    ivec2 tile = fp / ${TILE_SIZE};
    uvec4 w0 = texelFetch(tTiles0, tile, 0);
    uvec4 w1 = texelFetch(tTiles1, tile, 0);
    for (int k = 0; k < ${TILE_WORDS * 4}; k++) {
      uint bits = lTileWord(w0, w1, k);
      for (int j = 0; j < 32; j++) {
        if (bits == 0u) break;
        int b = lLowestBit(bits);
        bits &= bits - 1u;
        LLight Lt = lFetchLight(tLights, k * 32 + b);
        vec3 dI, sI;
        lEval(Lt, Pw, Nw, V, R, rough, F0, true, tLTC1, tLTC2, dI, sI);
        float sw = (Lt.flags & 4) != 0 ? lEmitterSpecWeight(rough) : 1.0;
        lights += diffC * dI * Lt.diffMul + sI * (Lt.specMul * sw);
      }
    }
    vec3 vis = uLightShadowOn > 0.5 ? upsampleHalf(tVis, tGB, uHalfRes, gl_FragCoord.xy, z, N).rgb : vec3(1.0);
    lights *= vis * (occ.y * uLightIntensity);
  }
  fragColor = uLightDebug == 1 ? vec4(lights, occA) : vec4(outc + lights, occA);
}`;

// ---------------------------------------------------------------------------------------------
// Dynamic occluders, half res, noise-free (no temporal pass): x = contact AO of the analytic
// occluders; y = deterministic visibility ratio of the local lights: the two lights with the largest
// diffuse irradiance at the pixel get cone-traced occluder shadows, weighted against the sum of all
// lights in the tile (the full-res composite multiplies its exact light sum by it).
// ---------------------------------------------------------------------------------------------
export const OCC_PASS_FRAG = /* glsl */ `
${VIEW_CHUNK}
${LIGHT_UNIFORMS}
${LIGHT_EVAL_CHUNK}
${BITS_CHUNK}
${TILE_READ_CHUNK}
${OCC_UNIFORMS}
${OCC_CHUNK}
uniform sampler2D tGB;
uniform int uOccMask;
uniform float uLightsOn;
out vec4 fragColor;
void main() {
  ivec2 hp = ivec2(gl_FragCoord.xy);
  vec4 g = texelFetch(tGB, hp, 0);
  if (g.x <= 0.0) { fragColor = vec4(1.0); return; }
  ivec2 fp = min(hp * 2, ivec2(uRes) - 1);
  vec2 uv = (vec2(fp) + 0.5) * uInvRes;
  vec3 Pw = toWorld(viewFromLinear(uv, g.x));
  vec3 Nw = normalize(dirToWorld(g.yzw));
  float occA = 1.0;
  bool near = false;
${OCC_TILE_LOOP_BEGIN}
        Occ o = occGet(occI);
        float dc = length(Pw - o.c) - o.R;
        if ((o.flags & uOccMask & 1) != 0 && dc < uOccAODist) occA *= 1.0 - occOcclusion(o, Pw, Nw);
        if ((o.flags & uOccMask & 4) != 0 && dc < uOccLightLen) near = true;
${OCC_TILE_LOOP_END}
  occA = mix(1.0, occA, uOccAOIntensity);
  float ratio = 1.0;
  if (near && uLightsOn > 0.5) {
    ivec2 tile = fp / ${TILE_SIZE};
    uvec4 w0 = texelFetch(tTiles0, tile, 0);
    uvec4 w1 = texelFetch(tTiles1, tile, 0);
    float sum = 0.0, f0 = 0.0, f1 = 0.0;
    int i0 = -1, i1 = -1;
    for (int k = 0; k < ${TILE_WORDS * 4}; k++) {
      uint bits = lTileWord(w0, w1, k);
      for (int j = 0; j < 32; j++) {
        if (bits == 0u) break;
        int b = lLowestBit(bits);
        bits &= bits - 1u;
        int i = k * 32 + b;
        LLight Lt = lFetchLight(tLights, i);
        if (Lt.diffMul <= 0.0) continue;
        vec3 dI, sI;
        lEval(Lt, Pw, Nw, Nw, Nw, 1.0, vec3(0.04), false, tLTC1, tLTC2, dI, sI);
        float f = dot(dI, vec3(0.2126, 0.7152, 0.0722)) * Lt.diffMul;
        if (f <= 0.0) continue;
        sum += f;
        if ((Lt.flags & 1) == 0) continue;
        if (f > f0) { f1 = f0; i1 = i0; f0 = f; i0 = i; } else if (f > f1) { f1 = f; i1 = i; }
      }
    }
    float lost = 0.0;
    vec3 Po = Pw + Nw * 0.02;
    for (int t = 0; t < 2; t++) {
      int li = t == 0 ? i0 : i1;
      if (li < 0) break;
      LLight Lt = lFetchLight(tLights, li);
      float sz;
      vec3 Tl = lShadowTarget(Lt, Pw, sz);
      vec3 Ld = Tl - Pw;
      float D = length(Ld);
      Ld /= max(D, 1e-4);
      float tanA = clamp(sz / max(D, 1e-3) * uOccSoftness, 0.005, 0.8);
      float maxT = min(D - sz, uOccLightLen);
      float ov = 1.0;
${OCC_TILE_LOOP_BEGIN}
          Occ o = occGet(occI);
          if ((o.flags & 4) != 0 && length(Pw - o.c) - o.R < uOccLightLen) ov *= occVis(o, Po, Ld, maxT, tanA);
${OCC_TILE_LOOP_END}
      lost += (t == 0 ? f0 : f1) * (1.0 - ov);
    }
    ratio = sum > 0.0 ? clamp(1.0 - lost / sum, 0.0, 1.0) : 1.0;
  }
  fragColor = vec4(occA, ratio, 1.0, 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// Hi-Z pyramid of q = 1 / linearDepth (MAX = closest; sky = 0). q is linear in screen space, so a
// reflection ray is a straight line in (pixel, q). Level 0 is read straight from the depth buffer;
// odd levels live in atlas A, even levels (>= 2) in atlas B, so a level is always built from the
// other atlas (no feedback loop) and the tracer can index levels dynamically.
// ---------------------------------------------------------------------------------------------
export const HIZ_MAX_LEVELS = 9;
export const HIZ_BUILD_FRAG = /* glsl */ `
${GLSL_COMMON}
uniform highp sampler2D tSrc;
uniform vec4 uSrcOff;
uniform vec4 uDstOff;
uniform float uFromDepth;
uniform float uNear;
uniform float uFar;
out vec4 fragColor;
float q(ivec2 p) {
  p = min(p, ivec2(uSrcOff.zw) - 1);
  float v = texelFetch(tSrc, p + ivec2(uSrcOff.xy), 0).r;
  if (uFromDepth > 0.5) v = v >= 1.0 ? 0.0 : 1.0 / linearizeDepth(v, uNear, uFar);
  return v;
}
void main() {
  ivec2 o = (ivec2(gl_FragCoord.xy) - ivec2(uDstOff.xy)) * 2;
  fragColor = vec4(max(max(q(o), q(o + ivec2(1, 0))), max(q(o + ivec2(0, 1)), q(o + ivec2(1, 1)))));
}`;

// ---------------------------------------------------------------------------------------------
// Reflections: deterministic mirror ray. Screen space: hierarchical (hi-Z) trace, exact crossing
// per pixel, so no step banding on curved surfaces. Misses: DF cone trace; the hit point is then
// looked up (1) on screen, (2) in the scene probe (scene.environment), parallax-corrected through
// the hit and validated by a DF visibility trace from the probe centre, (3) in the radiance volume.
// Rays that leave the volume see the probe (or the analytic sky). Roughness = cone (lit mip chain
// on screen, probe mips / coarser cascades off screen).
// ---------------------------------------------------------------------------------------------
export function reflectionFrag(numCascades: number, steps: number, halfRes: boolean): string {
  return /* glsl */ `
#define SHADOW_STEPS 1
#define TRACE_STEPS 48
${VIEW_CHUNK}
${numCascades > 0 ? worldChunk(numCascades) : `uniform vec3 uSkyZenith;\nuniform vec3 uSkyHorizon;\nuniform vec3 uSkyGround;\nvec3 lSky(vec3 d){ vec3 up = mix(uSkyHorizon, uSkyZenith, sqrt(clamp(d.y,0.0,1.0))); return d.y >= 0.0 ? up : mix(uSkyHorizon, uSkyGround, clamp(-d.y*4.0,0.0,1.0)); }`}
uniform sampler2D tNormal;
uniform sampler2D tLit;
uniform highp sampler2D tHizA;
uniform highp sampler2D tHizB;
uniform vec4 uHizOff[${HIZ_MAX_LEVELS}];
uniform int uHizLevels;
uniform samplerCube tEnv;
uniform float uEnvOn;
uniform float uEnvMaxLod;
uniform float uEnvFlip;
uniform float uEnvIntensity;
uniform vec3 uProbePos;
uniform float uScreenHitOn;
uniform float uMaxRough;
uniform float uMaxDist;
uniform float uWorldOn;
uniform float uSkyOn;
uniform vec3 uAmbient;
uniform vec2 uLitSize;
out vec4 fragColor;

vec3 envSample(vec3 d, float lod) {
  return textureLod(tEnv, vec3(uEnvFlip * d.x, d.yz), lod).rgb * uEnvIntensity;
}
float hizQ(int level, ivec2 cell) {
  if (level == 0) {
    float d = texelFetch(tDepth, cell, 0).r;
    return d >= 1.0 ? 0.0 : 1.0 / linearizeDepth(d, uNear, uFar);
  }
  vec4 o = uHizOff[level];
  ivec2 c = min(cell, ivec2(o.zw) - 1) + ivec2(o.xy);
  return (level & 1) == 1 ? texelFetch(tHizA, c, 0).r : texelFetch(tHizB, c, 0).r;
}
// Returns the ray parameter of the first crossing (or -1). Cells where the ray is already
// behind the surface by more than the thickness are skipped one pixel at a time, so rays pass
// behind thin objects instead of stopping on them.
float hizTrace(vec2 s0, float q0, vec2 ds, float dq) {
  float len = length(ds);
  if (len < 2.0) return -1.0;
  vec2 inv = 1.0 / vec2(abs(ds.x) < 1e-5 ? 1e-5 : ds.x, abs(ds.y) < 1e-5 ? 1e-5 : ds.y);
  vec2 dir = step(0.0, ds);
  float eps = 0.02 / len;
  float t = 1.5 / len;
  int level = 0;
  int maxL = uHizLevels - 1;
  for (int i = 0; i < ${steps}; i++) {
    if (t >= 1.0) return -1.0;
    vec2 s = s0 + ds * t;
    float q = q0 + dq * t;
    float cs = exp2(float(level));
    vec2 cell = floor(s / cs);
    vec2 tb = ((cell + dir) * cs - s0) * inv;
    float tExit = min(tb.x, tb.y);
    float zq = hizQ(level, ivec2(cell));
    float tCross = q <= zq ? t : (dq < 0.0 ? (zq - q0) / dq : 2.0);
    if (tCross < tExit) {
      if (level == 0) {
        float tc = max(t, tCross);
        float rayZ = 1.0 / max(q0 + dq * tc, 1e-6);
        float sceneZ = 1.0 / max(zq, 1e-6);
        if (rayZ - sceneZ < 0.08 + 0.02 * sceneZ) return tc;
        t = tExit + eps;
      } else {
        t = max(t, tCross);
        level--;
      }
    } else {
      t = tExit + eps;
      level = min(level + 1, maxL);
    }
  }
  return -1.0;
}

vec3 missRadiance(vec3 Pw, vec3 Nw, vec3 Rw, float rough, float coneTan, out float dist) {
  float lod = uEnvMaxLod * (1.0 - (1.0 - rough) * (1.0 - rough));
  dist = 60.0;
#if ${numCascades} > 0
  if (uWorldOn > 0.5) {
    int c0 = lCascade(Pw);
    float v0 = c0 >= 0 ? uCasMin[c0].w : 0.2;
    vec3 ro = Pw + Nw * (0.6 * v0);
    float th;
    vec4 hit = lTraceHit(ro, Rw, 0.6 * v0, 120.0, coneTan, th);
    if (hit.a > 0.5) {
      vec3 H = ro + Rw * th;
      dist = th;
      int ch = lCascade(H);
      float vh = ch >= 0 ? uCasMin[ch].w : v0;
      vec3 base = hit.rgb;
      // (2) the scene probe, re-aimed through the hit point; only where the probe saw H
      if (uEnvOn > 0.5) {
        vec3 dP = H - uProbePos;
        float dl = length(dP);
        dP /= max(dl, 1e-4);
        float tc = lTraceDist(uProbePos, dP, 0.05, dl + 4.0 * vh);
        float tol = 2.0 * vh + 0.03 * dl;
        float valid = tc < 0.0 ? 0.0 : 1.0 - smoothstep(tol, 2.0 * tol, abs(tc - dl));
        base = mix(base, envSample(dP, lod), valid);
      }
      // (1) the hit point is often on screen even when the screen march could not reach it
      if (uScreenHitOn > 0.5) {
        vec3 Hv = (uView * vec4(H, 1.0)).xyz;
        if (Hv.z < -uNear) {
          vec4 hc = uProj * vec4(Hv, 1.0);
          vec2 huv = hc.xy / hc.w * 0.5 + 0.5;
          if (all(greaterThan(huv, vec2(0.0))) && all(lessThan(huv, vec2(1.0)))) {
            float hz = -Hv.z;
            float sz = linDepthAt(huv);
            float tol = 1.5 * vh + 0.02 * hz;
            float w = 1.0 - smoothstep(tol, 2.0 * tol, abs(sz - hz));
            vec2 e = smoothstep(vec2(0.0), vec2(0.05), huv) * smoothstep(vec2(0.0), vec2(0.05), 1.0 - huv);
            w *= e.x * e.y;
            if (w > 0.0) {
              float footPx = max(coneTan * th, 0.35 * vh) * uProj[1][1] * 0.5 * uRes.y / hz;
              float lodS = clamp(log2(max(footPx * (uLitSize.y / uRes.y), 1.0)), 0.0, 6.0);
              base = mix(base, textureLod(tLit, huv, lodS).rgb, w);
            }
          }
        }
      }
      return base;
    }
  }
#endif
  if (uEnvOn > 0.5) return envSample(Rw, lod);
  return uSkyOn > 0.5 ? lSky(Rw) : uAmbient;
}

void main() {
  ${halfRes ? 'ivec2 fp = min(ivec2(gl_FragCoord.xy) * 2, ivec2(uRes) - 1);' : 'ivec2 fp = ivec2(gl_FragCoord.xy);'}
  float d = texelFetch(tDepth, fp, 0).r;
  vec4 nr = texelFetch(tNormal, fp, 0);
  if (d >= 1.0 || dot(nr.xyz, nr.xyz) < 0.01 || nr.a > min(uMaxRough, 0.7)) { fragColor = vec4(0.0); return; }
  vec2 uv = (vec2(fp) + 0.5) * uInvRes;
  float z = linearizeDepth(d, uNear, uFar);
  vec3 P = viewFromLinear(uv, z);
  vec3 N = normalize(nr.xyz);
  float rough = nr.a;
  vec3 V = normalize(P);
  vec3 R = reflect(V, N);
  vec3 Pw = toWorld(P);
  vec3 Nw = dirToWorld(N);
  vec3 Rw = dirToWorld(R);
  // GGX lobe width -> cone half-angle tangent
  float a = rough * rough;
  float coneTan = clamp(a * 0.9, 0.0, 1.5);

  vec3 ssCol = vec3(0.0);
  float conf = 0.0;
  float ssDist = 60.0;
  if (rough < 0.62) {
    float maxLen = uMaxDist;
    if (R.z > 0.0) maxLen = min(maxLen, (-P.z - uNear * 1.5) / R.z);
    vec3 ro = P + N * (0.005 + 0.001 * z);
    vec3 re = ro + R * maxLen;
    vec4 c0 = uProj * vec4(ro, 1.0);
    vec4 c1 = uProj * vec4(re, 1.0);
    vec2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * uRes;
    vec2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * uRes;
    float q0 = 1.0 / -ro.z, q1 = 1.0 / -re.z;
    // clip the screen-space segment to the viewport
    vec2 ds = s1 - s0;
    float fmax = 1.0;
    if (ds.x > 0.0) fmax = min(fmax, (uRes.x - 0.5 - s0.x) / ds.x); else if (ds.x < 0.0) fmax = min(fmax, (0.5 - s0.x) / ds.x);
    if (ds.y > 0.0) fmax = min(fmax, (uRes.y - 0.5 - s0.y) / ds.y); else if (ds.y < 0.0) fmax = min(fmax, (0.5 - s0.y) / ds.y);
    fmax = clamp(fmax, 0.0, 1.0);
    float dq = (q1 - q0) * fmax;
    ds *= fmax;
    float th = hizTrace(s0, q0, ds, dq);
    if (th >= 0.0) {
      vec2 hs = s0 + ds * th;
      vec2 huv = hs * uInvRes;
      float hitZ = 1.0 / max(q0 + dq * th, 1e-6);
      vec3 Hv = viewFromLinear(huv, hitZ);
      float hitDist = length(Hv - ro);
      // reject back-face hits (we went through the far side of something)
      vec3 hn = texelFetch(tNormal, ivec2(hs), 0).xyz;
      float facing = dot(hn, hn) > 0.01 ? smoothstep(0.15, -0.05, dot(normalize(hn), R)) : 1.0;
      float footPx = coneTan * hitDist * uProj[1][1] * 0.5 * uRes.y / max(hitZ, 1e-3);
      float lod = clamp(log2(max(footPx * (uLitSize.y / uRes.y), 1.0)), 0.0, 6.0);
      ssCol = textureLod(tLit, huv, lod).rgb;
      vec2 e = smoothstep(vec2(0.0), vec2(0.08), huv) * smoothstep(vec2(0.0), vec2(0.08), 1.0 - huv);
      conf = e.x * e.y * facing * (1.0 - smoothstep(0.45, 0.62, rough));
      ssDist = hitDist;
    }
  }
  vec3 col = ssCol;
  float dist = ssDist;
  if (conf < 0.999) {
    float md;
    vec3 m = missRadiance(Pw, Nw, Rw, rough, max(coneTan, 0.02), md);
    col = mix(m, ssCol, conf);
    dist = mix(md, ssDist, conf);
  }
  fragColor = vec4(col, dist + 0.01);
}`;
}

export const FINAL_COMPOSITE_FRAG = /* glsl */ `
${VIEW_CHUNK}
${UPSAMPLE_CHUNK}
uniform sampler2D tLit;
uniform sampler2D tNormal;
uniform sampler2D tAlbedo;
uniform sampler2D tRefl;
uniform sampler2D tGI;
uniform sampler2D tGB;
uniform sampler2D tMask;
uniform sampler2D tVis;
uniform vec2 uHalfRes;
uniform float uReflOn;
uniform float uReflHalf;
uniform float uReflIntensity;
uniform float uMaxRough;
uniform float uAOOn;
uniform float uGIOn;
uniform vec3 uAmbient;
uniform vec3 uHemiSky;
uniform vec3 uHemiGround;
uniform int uDebug;
uniform float uReflProbe;     // 1: reflections = environment probe only (no traced buffer)
uniform samplerCube tEnv;
uniform float uEnvOn;
uniform float uEnvMaxLod;
uniform float uEnvFlip;
uniform float uEnvIntensity;
out vec4 fragColor;
void main() {
  ivec2 fp = ivec2(gl_FragCoord.xy);
  vec4 lit = texelFetch(tLit, fp, 0);
  float d = texelFetch(tDepth, fp, 0).r;
  vec4 nr = texelFetch(tNormal, fp, 0);
  bool surf = d < 1.0 && dot(nr.xyz, nr.xyz) > 0.01;
  vec3 N = surf ? normalize(nr.xyz) : vec3(0.0, 0.0, 1.0);
  float z = linearizeDepth(d, uNear, uFar);
  vec4 gi = surf ? upsampleHalf(tGI, tGB, uHalfRes, gl_FragCoord.xy, z, N) : vec4(0.0, 0.0, 0.0, 1.0);
  vec3 refl = vec3(0.0);
  vec3 spec = vec3(0.0);
  if (surf && uReflOn > 0.5 && nr.a <= uMaxRough) {
    vec4 am = texelFetch(tAlbedo, fp, 0);
    vec3 P = viewFromLinear(gl_FragCoord.xy * uInvRes, z);
    vec4 r;
    if (uReflProbe > 0.5) {
      vec3 Rw = reflect(normalize(dirToWorld(P)), dirToWorld(N));
      float lod = uEnvMaxLod * (1.0 - (1.0 - nr.a) * (1.0 - nr.a));
      r = vec4(uEnvOn > 0.5 ? textureLod(tEnv, vec3(uEnvFlip * Rw.x, Rw.yz), lod).rgb * uEnvIntensity
        : uAmbient + mix(uHemiGround, uHemiSky, Rw.y * 0.5 + 0.5), 1.0);
      // a reflection ray leaving into the floor / walls sees the (dimmer) diffuse GI, not the sky
      // occluded places see nearby geometry, not the probe's distant view: lean on the diffuse GI
      r.rgb = mix(r.rgb, gi.rgb, (1.0 - gi.a * lit.a) * 0.7);
    } else {
      r = uReflHalf > 0.5 ? upsampleHalf(tRefl, tGB, uHalfRes, gl_FragCoord.xy, z, N) : texelFetch(tRefl, fp, 0);
    }
    float NoV = clamp(dot(N, normalize(-P)), 0.0, 1.0);
    vec2 ab = envBRDFApprox(NoV, nr.a);
    vec3 F0 = mix(vec3(0.04), am.rgb, am.a);
    float ao = (uAOOn > 0.5 ? gi.a : 1.0) * lit.a;
    float so = clamp(pow(NoV + ao, exp2(-16.0 * nr.a - 1.0)) - 1.0 + ao, 0.0, 1.0);
    float fade = 1.0 - smoothstep(uMaxRough * 0.8, uMaxRough, nr.a);
    spec = (F0 * ab.x + ab.y) * so * fade * uReflIntensity;
    // rough lobes ~ cosine lobes: use the (denoised) diffuse GI instead of a fat, noisy cone
    vec3 Nw = dirToWorld(N);
    vec3 roughL = uGIOn > 0.5 ? gi.rgb : uAmbient + mix(uHemiGround, uHemiSky, Nw.y * 0.5 + 0.5);
    refl = mix(r.rgb, roughL, smoothstep(0.35, 0.68, nr.a));
  }
  vec3 outc = lit.rgb + refl * spec;
  if (uDebug == 1) outc = surf ? vec3((uAOOn > 0.5 ? gi.a : 1.0) * lit.a) : vec3(1.0); // ao (incl. occluders)
  else if (uDebug == 2) outc = surf ? gi.rgb : vec3(0.0);                      // indirect diffuse
  else if (uDebug == 3) outc = refl * spec;                                     // reflections
  else if (uDebug == 4) outc = vec3(texture(tMask, gl_FragCoord.xy * uInvRes).r); // shadow mask
  else if (uDebug == 7) outc = surf ? refl : vec3(0.0);                         // raw reflection radiance
  else if (uDebug == 8) outc = lit.rgb;                                         // local lights only (set up by the diffuse composite)
  else if (uDebug == 9) outc = surf ? upsampleHalf(tVis, tGB, uHalfRes, gl_FragCoord.xy, z, N).rgb : vec3(1.0); // local light visibility
  fragColor = vec4(outc, 1.0);
}`;

// Debug: march the clipmap from the camera. mode 0: DF (normals x steps), 1: radiance volume.
export function volumeDebugFrag(numCascades: number): string {
  return /* glsl */ `
#define SHADOW_STEPS 1
#define TRACE_STEPS 1
${VIEW_CHUNK}
${worldChunk(numCascades)}
uniform int uMode;
out vec4 fragColor;
void main() {
  vec3 dv = normalize(viewFromLinear(vUv, 1.0));
  vec3 rd = normalize(dirToWorld(dv));
  vec3 ro = uCamPos;
  float t = 0.05;
  int i;
  vec3 col = lSky(rd) * 0.25;
  for (i = 0; i < 256; i++) {
    vec3 p = ro + rd * t;
    int c = lCascade(p);
    if (c < 0) break;
    float v = uCasMin[c].w;
    float raw = lDFRaw(c, p);
    float dp = lProxyDF(p);
    float d = min(raw - 0.5 * v, dp);
    if (d < 0.1 * v) {
      if (uMode == 0) {
        float e = 0.5 * v;
        vec3 n = normalize(vec3(
          lSceneDist(c, p + vec3(e, 0, 0)) - lSceneDist(c, p - vec3(e, 0, 0)),
          lSceneDist(c, p + vec3(0, e, 0)) - lSceneDist(c, p - vec3(0, e, 0)),
          lSceneDist(c, p + vec3(0, 0, e)) - lSceneDist(c, p - vec3(0, 0, e))));
        vec3 cc = c == 0 ? vec3(1.0, 0.85, 0.7) : c == 1 ? vec3(0.7, 1.0, 0.8) : c == 2 ? vec3(0.7, 0.8, 1.0) : vec3(1.0, 0.7, 1.0);
        col = (n * 0.5 + 0.5) * cc * (1.0 - float(i) / 200.0);
      } else {
        vec4 r = lRadRaw(c, p - rd * 0.75 * v);
        col = r.a > 0.02 ? r.rgb / r.a : vec3(1.0, 0.0, 1.0) * 0.2;
      }
      break;
    }
    t += max(min(lStepDist(c, p, raw), dp), 0.3 * v);
  }
  fragColor = vec4(col, 1.0);
}`;
}

// Reflection temporal resolve: reproject the reflected *virtual image* (camera ray extended by the
// hit distance) for mirror-like surfaces, the surface itself for rough ones; clamp to the 3x3
// neighbourhood of the current frame so nothing ghosts.
export const REFL_TEMPORAL_FRAG = /* glsl */ `
${VIEW_CHUNK}
uniform sampler2D tCur;
uniform sampler2D tHist;
uniform sampler2D tNormal;
uniform vec2 uReflRes;
uniform float uHalf;
uniform float uReset;
uniform float uBlend;
uniform sampler2D tVel;
uniform float uVelOn;
uniform float uReject;
out vec4 fragColor;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 cur = texelFetch(tCur, p, 0);
  ivec2 fp = uHalf > 0.5 ? min(p * 2, ivec2(uRes) - 1) : p;
  float d = texelFetch(tDepth, fp, 0).r;
  if (d >= 1.0 || cur.a <= 0.0 || uReset > 0.5) { fragColor = cur; return; }
  float rough = texelFetch(tNormal, fp, 0).a;
  vec2 uv = (vec2(fp) + 0.5) * uInvRes;
  float z = linearizeDepth(d, uNear, uFar);
  vec3 Pw = toWorld(viewFromLinear(uv, z));
  vec3 Vw = normalize(Pw - uCamPos);
  vec3 X = mix(Pw + Vw * min(cur.a, 200.0), Pw, smoothstep(0.08, 0.3, rough));
  vec4 pc = uPrevVP * vec4(X, 1.0);
  vec2 puv = pc.xy / pc.w * 0.5 + 0.5;
  float blend = uBlend;
  if (uVelOn > 0.5) {
    // a moving reflector (car paint): its reflection slides with the surface, not the virtual image
    vec4 vel = texelFetch(tVel, fp, 0);
    if (vel.w > 0.5) { puv = uv - vel.xy; blend = max(blend, 0.5); }
  }
  if (pc.w <= 0.0 || any(lessThan(puv, vec2(0.0))) || any(greaterThan(puv, vec2(1.0)))) { fragColor = cur; return; }
  vec3 mn = cur.rgb, mx = cur.rgb;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    if (x == 0 && y == 0) continue;
    vec4 s = texelFetch(tCur, clamp(p + ivec2(x, y), ivec2(0), ivec2(uReflRes) - 1), 0);
    if (s.a <= 0.0) continue;
    mn = min(mn, s.rgb); mx = max(mx, s.rgb);
  }
  vec4 h = texture(tHist, puv);
  if (h.a <= 0.0) { fragColor = cur; return; }
  vec3 hc = clamp(h.rgb, mn, mx);
  // the reflected hit moved a lot (object passing through the reflection): trust the new frame
  float hd = abs(h.a - cur.a) / max(cur.a, 0.5);
  blend = mix(blend, 1.0, uReject * smoothstep(0.3, 1.0, hd) * (1.0 - smoothstep(0.3, 0.6, rough)));
  // and history far outside the neighbourhood box is stale, not just noisy
  vec3 ext = max(mx - mn, vec3(1e-3) + 0.05 * mx);
  float off = max(max(abs(h.r - hc.r) / ext.r, abs(h.g - hc.g) / ext.g), abs(h.b - hc.b) / ext.b);
  blend = mix(blend, 1.0, uReject * 0.6 * smoothstep(0.25, 1.0, off));
  fragColor = vec4(mix(hc, cur.rgb, blend), cur.a);
}`;

// ---------------------------------------------------------------------------------------------
// Local lights: stochastic visibility (half res). Evaluates every light of the pixel's tile
// unshadowed, then traces DF shadow rays for (a) the strongest shadow-casting light,
// deterministically, and (b) one more light picked by weighted reservoir sampling among the
// rest. Output = per-channel visibility ratio  sum(c_i V_i) / sum(c_i)  (Heitz et al. 2018 ratio
// estimator); the full-res composite multiplies its exact, noise-free unshadowed sum by the
// denoised ratio, so speculars stay sharp and only smooth visibility is filtered.
// ---------------------------------------------------------------------------------------------
export function lightSampleFrag(numCascades: number, steps: number, deterministicMax: boolean, contactSteps: number): string {
  return /* glsl */ `
#define SHADOW_STEPS 1
#define TRACE_STEPS 1
#define LOCAL_SHADOW_STEPS ${steps}
${VIEW_CHUNK}
${numCascades > 0 ? worldChunk(numCascades) : ''}
${LIGHT_UNIFORMS}
${LIGHT_EVAL_CHUNK}
${BITS_CHUNK}
${TILE_READ_CHUNK}
uniform sampler2D tGB;
uniform sampler2D tNormal;
uniform sampler2D tAlbedo;
uniform float uShadowOn;
uniform float uWorldOn;
uniform float uContactOn;
uniform float uContactLen;
uniform float uSSLen;
uniform float uSoftness;
out vec4 fragColor;

// screen-space shadow ray from the receiver towards the light: denser near the receiver (contact),
// it also catches thin visible geometry far from it that the voxels miss
float contactLocal(vec3 Pv, vec3 Nv, vec3 Ldv, float len, float jitter) {
  vec3 ro = Pv + Nv * (0.004 * -Pv.z);
  for (int i = 0; i < ${contactSteps}; i++) {
    float t = (float(i) + jitter) / float(${contactSteps});
    vec3 p = ro + Ldv * (t * t * len);
    vec4 c = uProj * vec4(p, 1.0);
    vec2 uv = c.xy / c.w * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
    float sceneZ = linDepthAt(uv);
    float rayZ = -p.z;
    float dz = rayZ - sceneZ;
    if (dz > 0.0015 * rayZ && dz < 0.03 + 0.015 * rayZ) return smoothstep(0.6, 1.0, t);
  }
  return 1.0;
}

float lightVis(int i, vec3 P, vec3 N, vec3 Pv, vec3 Nv, float jitter) {
  LLight Lt = lFetchLight(tLights, i);
  float size;
  vec3 T = lShadowTarget(Lt, P, size);
  vec3 Lv = T - P;
  float D = length(Lv);
  vec3 dir = Lv / max(D, 1e-4);
  float s = 1.0;
  bool dfLight = (Lt.flags & 1) != 0;
#if ${numCascades} > 0
  if (dfLight && uWorldOn > 0.5) {
    int ct = lCascade(T);
    float vt = ct >= 0 ? uCasMin[ct].w : 2.0 * uCasMin[NUM_CASCADES - 1].w;
    float tanA = clamp(size / max(D, 1e-3) * uSoftness, 0.01, 0.8);
    s = lSoftShadowTo(P, N, dir, D - size - 1.5 * vt, tanA);
  }
#endif
  if (uContactOn > 0.5 && s > 0.0) {
    vec3 Ldv = normalize(dirToView(dir));
    // stop short of the light (its own emitter / housing is in the depth buffer)
    float len = min(max(uContactLen, uSSLen), max(D - 1.5 * size - 0.05, 0.0));
    s = min(s, contactLocal(Pv, Nv, Ldv, len, jitter));
  }
  return s;
}

void main() {
  ivec2 hp = ivec2(gl_FragCoord.xy);
  vec4 g = texelFetch(tGB, hp, 0);
  if (g.x <= 0.0 || uShadowOn < 0.5) { fragColor = vec4(1.0); return; }
  ivec2 fp = min(hp * 2, ivec2(uRes) - 1);
  vec2 uv = (vec2(fp) + 0.5) * uInvRes;
  vec3 Pv = viewFromLinear(uv, g.x);
  vec3 Nv = g.yzw;
  vec3 P = toWorld(Pv);
  vec3 N = normalize(dirToWorld(Nv));
  vec3 V = normalize(uCamPos - P);
  vec3 R = reflect(-V, N);
  vec4 nr = texelFetch(tNormal, fp, 0);
  float rough = dot(nr.xyz, nr.xyz) > 0.01 ? nr.a : 1.0;
  vec4 am = texelFetch(tAlbedo, fp, 0);
  vec3 diffC = am.rgb * (1.0 - am.a) / PI;
  vec3 F0 = mix(vec3(0.04), am.rgb, am.a);
  ivec2 tile = fp / ${TILE_SIZE};
  uvec4 w0 = texelFetch(tTiles0, tile, 0);
  uvec4 w1 = texelFetch(tTiles1, tile, 0);
  uint seed = (uint(hp.x) * 1973u + uint(hp.y) * 9277u + uint(uFrame) * 26699u) | 1u;
  seed = seed * 747796405u + 2891336453u;

  vec3 sumC = vec3(0.0), exactC = vec3(0.0), maxC = vec3(0.0), resC = vec3(0.0);
  float maxF = 0.0, resW = 0.0, resF = 0.0;
  int maxI = -1, resI = -1;
  for (int k = 0; k < ${TILE_WORDS * 4}; k++) {
    uint bits = lTileWord(w0, w1, k);
    for (int j = 0; j < 32; j++) {
      if (bits == 0u) break;
      int b = lLowestBit(bits);
      bits &= bits - 1u;
      int i = k * 32 + b;
      LLight Lt = lFetchLight(tLights, i);
      vec3 dI, sI;
      lEval(Lt, P, N, V, R, rough, F0, true, tLTC1, tLTC2, dI, sI);
      float sw = (Lt.flags & 4) != 0 ? lEmitterSpecWeight(rough) : 1.0;
      vec3 c = diffC * dI * Lt.diffMul + sI * (Lt.specMul * sw);
      float f = dot(c, vec3(0.2126, 0.7152, 0.0722));
      if (f <= 0.0) continue;
      sumC += c;
      if ((Lt.flags & 9) == 0) { exactC += c; continue; }
      seed = seed * 747796405u + 2891336453u;
      float u = float(seed >> 8u) * (1.0 / 16777216.0);
${deterministicMax ? `      if (f > maxF) {
        if (maxI >= 0) { resW += maxF; if (u * resW < maxF) { resI = maxI; resC = maxC; resF = maxF; } }
        maxF = f; maxI = i; maxC = c;
      } else {
        resW += f; if (u * resW < f) { resI = i; resC = c; resF = f; }
      }` : `      resW += f; if (u * resW < f) { resI = i; resC = c; resF = f; }`}
    }
  }
  float total = dot(sumC, vec3(0.2126, 0.7152, 0.0722));
  if (total <= 1e-7) { fragColor = vec4(1.0); return; }
  float jitter = ign(gl_FragCoord.xy, uFrame);
  vec3 num = exactC;
  if (maxI >= 0) num += maxC * lightVis(maxI, P, N, Pv, Nv, jitter);
  // skip the stochastic ray when the remainder is negligible (it would only add noise)
  if (resI >= 0) {
    if (resW > 0.01 * total) num += resC * (resW / resF) * lightVis(resI, P, N, Pv, Nv, jitter);
    else num += resC * (resW / resF);
  }
  vec3 ratio = num / max(sumC, vec3(1e-7));
  // channels with (almost) no energy take the luminance ratio
  float lr = dot(num, vec3(0.2126, 0.7152, 0.0722)) / total;
  ratio = mix(vec3(lr), ratio, step(vec3(1e-4 * total), sumC));
  fragColor = vec4(clamp(ratio, 0.0, 1.0), 1.0);
}`;
}
