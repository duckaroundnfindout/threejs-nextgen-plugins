/**
 * GLSL for Lumina's many-lights path.
 *
 * Light table: an RGBA32F texture, LIGHT_TEXELS texels per light (one row per light), world space:
 *   T0  pos.xyz, range (m, 0 = unbounded)
 *   T1  color.rgb (colour x intensity: candela for sphere/spot/tube, nits for rect), decay
 *   T2  axis.xyz (spot direction / tube axis / rect emission normal), radius (rect: half height)
 *   T3  spot: (cosOuter, cosInner, 0, 0)   tube: (halfLength, 0, 0, 0)   rect: (tangent.xyz, halfWidth)
 *   T4  (type, flags, diffuse multiplier, specular multiplier)
 * type: 0 sphere/point, 1 spot, 2 tube, 3 rect.   flags: 1 = casts shadows, 2 = two-sided (rect),
 * 4 = emitter-derived (specular weight fades in with roughness).
 *
 * All evaluation functions are space-agnostic (world in the deferred passes, view space in the
 * forward material patch): they return irradiance-like `diff` (multiply by albedo / PI) and the
 * reflected specular radiance `spec`.
 */

export const MAX_LIGHTS = 256;
export const LIGHT_TEXELS = 5;
export const TILE_SIZE = 16;
/** Number of RGBA32UI attachments holding a tile's light bitmask (128 lights each). */
export const TILE_WORDS = MAX_LIGHTS / 128;

/** Light fetch + BRDF + area-light evaluation. `prefix` lets the material patch namespace it. */
export const LIGHT_EVAL_CHUNK = /* glsl */ `
#ifndef LUMINA_LIGHT_EVAL
#define LUMINA_LIGHT_EVAL
#define LL_SPHERE 0
#define LL_SPOT 1
#define LL_TUBE 2
#define LL_RECT 3
#ifndef PI
#define PI 3.141592653589793
#endif
struct LLight {
  vec3 pos; float range;
  vec3 color; float decay;
  vec3 axis; float radius;
  vec4 p;
  int type; int flags; float diffMul; float specMul;
};
LLight lFetchLight(highp sampler2D tab, int i) {
  LLight L;
  vec4 t0 = texelFetch(tab, ivec2(0, i), 0);
  vec4 t1 = texelFetch(tab, ivec2(1, i), 0);
  vec4 t2 = texelFetch(tab, ivec2(2, i), 0);
  vec4 t3 = texelFetch(tab, ivec2(3, i), 0);
  vec4 t4 = texelFetch(tab, ivec2(4, i), 0);
  L.pos = t0.xyz; L.range = t0.w;
  L.color = t1.rgb; L.decay = t1.w;
  L.axis = t2.xyz; L.radius = t2.w;
  L.p = t3;
  L.type = int(t4.x + 0.5); L.flags = int(t4.y + 0.5); L.diffMul = t4.z; L.specMul = t4.w;
  return L;
}
float llSat(float x) { return clamp(x, 0.0, 1.0); }
// three.js-compatible falloff (Frostbite window), with a physical-size floor instead of 1 cm
float lDistAtt(float d, float range, float decay, float rmin) {
  float f = 1.0 / max(pow(d, decay), max(rmin * rmin, 0.01));
  if (range > 0.0) { float x = d / range; x *= x; f *= llSat(1.0 - x * x) * llSat(1.0 - x * x); }
  return f;
}
float lWindow(float d, float range) {
  if (range <= 0.0) return 1.0;
  float x = d / range; x *= x;
  float w = llSat(1.0 - x * x);
  return w * w;
}
// GGX specular * NoL for light direction l, with an energy normalisation factor for area lights
vec3 lSpecGGX(vec3 N, vec3 V, vec3 l, float a, vec3 F0, float norm) {
  float NoL = dot(N, l);
  if (NoL <= 0.0) return vec3(0.0);
  vec3 H = normalize(V + l);
  float NoV = max(dot(N, V), 1e-4);
  float NoH = llSat(dot(N, H));
  float VoH = llSat(dot(V, H));
  float a2 = a * a;
  float dd = (NoH * a2 - NoH) * NoH + 1.0;
  float D = a2 / (PI * dd * dd);
  float gv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
  float gl = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
  float Vis = 0.5 / max(gv + gl, 1e-5);
  float fc = pow(1.0 - VoH, 5.0);
  vec3 F = F0 + (1.0 - F0) * fc;
  return F * (D * Vis * NoL * norm);
}
// horizon-aware cosine for a sphere of angular radius asin(s): smooth quadratic below +s
float lSphereNoL(float ndl, float s) {
  if (ndl >= s) return ndl;
  if (ndl <= -s) return 0.0;
  return (ndl + s) * (ndl + s) / (4.0 * s);
}
// ---- LTC (Heitz et al. 2016) for rect lights; LUTs from three's RectAreaLightTexturesLib ----
vec3 lLtcEdge(vec3 v1, vec3 v2) {
  float x = dot(v1, v2);
  float y = abs(x);
  float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
  float b = 3.4175940 + (4.1616724 + y) * y;
  float v = a / b;
  float ts = (x > 0.0) ? v : 0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v;
  return cross(v1, v2) * ts;
}
float lLtcEval(vec3 N, vec3 V, vec3 P, mat3 mInv, vec3 c0, vec3 c1, vec3 c2, vec3 c3) {
  vec3 T1 = V - N * dot(V, N);
  float tl = length(T1);
  T1 = tl > 1e-4 ? T1 / tl : normalize(abs(N.y) < 0.99 ? cross(N, vec3(0.0, 1.0, 0.0)) : cross(N, vec3(1.0, 0.0, 0.0)));
  vec3 T2 = -cross(N, T1);
  mat3 m = mInv * transpose(mat3(T1, T2, N));
  vec3 a = normalize(m * (c0 - P));
  vec3 b = normalize(m * (c1 - P));
  vec3 c = normalize(m * (c2 - P));
  vec3 d = normalize(m * (c3 - P));
  vec3 f = lLtcEdge(a, b) + lLtcEdge(b, c) + lLtcEdge(c, d) + lLtcEdge(d, a);
  float l = length(f);
  return max((l * l + f.z) / (l + 1.0), 0.0);
}
vec2 lLtcUv(float NoV, float rough) {
  return vec2(rough, sqrt(1.0 - llSat(NoV))) * (63.0 / 64.0) + 0.5 / 64.0;
}

// Evaluate one light. diff = irradiance (W/m^2-like, multiply by albedo/PI), spec = radiance.
// R = reflect(-V, N). rough = perceptual roughness. wantSpec = 0 skips the specular term.
void lEval(LLight Lt, vec3 P, vec3 N, vec3 V, vec3 R, float rough, vec3 F0, bool wantSpec,
           highp sampler2D ltc1, highp sampler2D ltc2, out vec3 diff, out vec3 spec) {
  diff = vec3(0.0);
  spec = vec3(0.0);
  float a = max(rough * rough, 0.0025);
  if (Lt.type == LL_RECT) {
    vec3 nrm = Lt.axis;
    vec3 tan = Lt.p.xyz;
    vec3 bit = cross(nrm, tan);
    vec3 hw = tan * Lt.p.w;
    vec3 hh = bit * Lt.radius;
    vec3 toP = P - Lt.pos;
    float side = dot(toP, nrm);
    if (side <= 0.0 && (Lt.flags & 2) == 0) return;
    float w = lWindow(length(toP), Lt.range);
    if (w <= 0.0) return;
    // counter-clockwise as seen from the lit side
    vec3 c0 = Lt.pos + hw - hh, c1 = Lt.pos - hw - hh, c2 = Lt.pos - hw + hh, c3 = Lt.pos + hw + hh;
    if (side < 0.0) { vec3 t = c1; c1 = c3; c3 = t; }
    vec3 Lc = Lt.color * w;
    diff = Lc * (PI * lLtcEval(N, V, P, mat3(1.0), c0, c1, c2, c3));
    if (wantSpec) {
      float NoV = llSat(dot(N, V));
      vec2 uv = lLtcUv(NoV, rough);
      vec4 t1 = texture(ltc1, uv);
      vec4 t2 = texture(ltc2, uv);
      mat3 mInv = mat3(vec3(t1.x, 0.0, t1.y), vec3(0.0, 1.0, 0.0), vec3(t1.z, 0.0, t1.w));
      vec3 fr = F0 * t2.x + (1.0 - F0) * t2.y;
      spec = Lc * fr * lLtcEval(N, V, P, mInv, c0, c1, c2, c3);
    }
    return;
  }
  if (Lt.type == LL_TUBE) {
    vec3 ax = Lt.axis * Lt.p.x;
    vec3 P0 = Lt.pos - ax - P, P1 = Lt.pos + ax - P;
    vec3 Ld = P1 - P0;
    // closest point on the segment to P (distance window + floor)
    float ts = llSat(dot(-P0, Ld) / max(dot(Ld, Ld), 1e-6));
    vec3 Lcl = P0 + Ld * ts;
    float dcl = length(Lcl);
    float w = lWindow(dcl, Lt.range);
    if (w <= 0.0) return;
    float r = max(Lt.radius, 1e-3);
    float d0 = length(P0), d1 = length(P1);
    // Karis 2013 line-light irradiance, normalised so that far away it equals a point light of
    // the same intensity; the r^2 floor keeps it finite at the tube surface
    float nl = 2.0 * llSat(dot(N, P0) / (2.0 * d0) + dot(N, P1) / (2.0 * d1));
    float den = d0 * d1 + dot(P0, P1) + 2.0 * r * r;
    vec3 E = Lt.color * w;
    diff = E * (nl / den);
    if (wantSpec) {
      float RoLd = dot(R, Ld);
      float t = (dot(R, P0) * RoLd - dot(P0, Ld)) / max(dot(Ld, Ld) - RoLd * RoLd, 1e-6);
      vec3 cl = P0 + Ld * llSat(t);
      vec3 c2r = dot(cl, R) * R - cl;
      vec3 cp = cl + c2r * llSat(r / max(length(c2r), 1e-5));
      float dl = length(cl);
      vec3 l = cp / max(length(cp), 1e-5);
      float as_ = llSat(a + r / (2.0 * dl));
      float al = llSat(as_ + Lt.p.x / (2.0 * dl));
      float norm = (a / as_) * (a / as_) * (as_ / al);
      spec = E * lSpecGGX(N, V, l, a, F0, norm) / max(dl * dl, r * r);
    }
    return;
  }
  // sphere / spot
  vec3 Lv = Lt.pos - P;
  float d2 = dot(Lv, Lv);
  float d = sqrt(d2);
  vec3 Ld = Lv / max(d, 1e-5);
  float att = lDistAtt(d, Lt.range, Lt.decay, Lt.radius);
  if (Lt.type == LL_SPOT) att *= smoothstep(Lt.p.x, Lt.p.y, dot(-Ld, Lt.axis));
  if (att <= 0.0) return;
  vec3 E = Lt.color * att;
  float s = min(Lt.radius / max(d, 1e-4), 0.999);
  diff = E * lSphereNoL(dot(N, Ld), max(s, 1e-3));
  if (wantSpec) {
    vec3 c2r = dot(Lv, R) * R - Lv;
    vec3 cp = Lv + c2r * llSat(Lt.radius / max(length(c2r), 1e-5));
    vec3 l = cp / max(length(cp), 1e-5);
    float ap = llSat(a + Lt.radius / (2.0 * max(d, 1e-4)));
    float norm = (a / ap) * (a / ap);
    spec = E * lSpecGGX(N, V, l, a, F0, norm);
  }
}
// Emitter-derived lights only supply the glossy lobe that traced reflections do not resolve.
float lEmitterSpecWeight(float rough) { return smoothstep(0.12, 0.35, rough); }
// A point on / representative of the light for shadow rays + the light's angular size.
vec3 lShadowTarget(LLight Lt, vec3 P, out float size) {
  if (Lt.type == LL_TUBE) {
    vec3 ax = Lt.axis * Lt.p.x;
    vec3 P0 = Lt.pos - ax;
    vec3 Ld = 2.0 * ax;
    float t = llSat(dot(P - P0, Ld) / max(dot(Ld, Ld), 1e-6));
    size = max(Lt.radius, 0.35 * Lt.p.x);
    return P0 + Ld * t;
  }
  if (Lt.type == LL_RECT) {
    vec3 tan = Lt.p.xyz;
    vec3 bit = cross(Lt.axis, tan);
    vec3 q = P - Lt.pos;
    vec3 c = Lt.pos + tan * clamp(dot(q, tan), -Lt.p.w, Lt.p.w) + bit * clamp(dot(q, bit), -Lt.radius, Lt.radius);
    size = 0.5 * (Lt.p.w + Lt.radius);
    return c;
  }
  size = Lt.radius;
  return Lt.pos;
}
#endif
`;

/** Bitmask iteration helpers (WebGL2 has no findLSB). */
export const BITS_CHUNK = /* glsl */ `
#ifndef LUMINA_BITS
#define LUMINA_BITS
int lPopcnt(uint v) {
  v = v - ((v >> 1u) & 0x55555555u);
  v = (v & 0x33333333u) + ((v >> 2u) & 0x33333333u);
  return int((((v + (v >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u);
}
int lLowestBit(uint v) { return lPopcnt((v & (~v + 1u)) - 1u); }
#endif
`;

/** Uniforms shared by every pass that reads the light table. */
export const LIGHT_UNIFORMS = /* glsl */ `
uniform highp sampler2D tLights;
uniform int uLightCount;
uniform highp sampler2D tLTC1;
uniform highp sampler2D tLTC2;
`;

/** Tile bitmask read: `uvec4 w0, w1` for the tile containing full-res pixel `fp`. */
export const TILE_READ_CHUNK = /* glsl */ `
uniform highp usampler2D tTiles0;
uniform highp usampler2D tTiles1;
uint lTileWord(uvec4 a, uvec4 b, int k) {
  if (k < 4) return k == 0 ? a.x : k == 1 ? a.y : k == 2 ? a.z : a.w;
  k -= 4;
  return k == 0 ? b.x : k == 1 ? b.y : k == 2 ? b.z : b.w;
}
`;

/**
 * Tile light culling: one fragment per 16x16 tile. Depth bounds come from the half-res linear
 * depth (8x8 texels per tile); each light's bounding sphere is tested against the tile's four
 * side planes and its [zmin, zmax] slab. Output: 256-bit mask in two RGBA32UI attachments.
 */
export const TILE_CULL_FRAG = /* glsl */ `
uniform highp sampler2D tGB;     // half-res: x = linear depth (0 = sky)
uniform highp sampler2D tLights;
uniform int uLightCount;
uniform mat4 uView;
uniform mat4 uInvProj;
uniform vec2 uRes;               // full res
uniform vec2 uHalfRes;
layout(location = 0) out highp uvec4 outW0;
layout(location = 1) out highp uvec4 outW1;
vec3 rayAt(vec2 px) {
  vec4 c = uInvProj * vec4(px / uRes * 2.0 - 1.0, -1.0, 1.0);
  return c.xyz / c.w;
}
void main() {
  ivec2 tile = ivec2(gl_FragCoord.xy);
  ivec2 h0 = tile * ${TILE_SIZE / 2};
  float zmin = 1e9, zmax = 0.0;
  for (int y = 0; y < ${TILE_SIZE / 2}; y++) for (int x = 0; x < ${TILE_SIZE / 2}; x++) {
    ivec2 q = min(h0 + ivec2(x, y), ivec2(uHalfRes) - 1);
    float z = texelFetch(tGB, q, 0).x;
    if (z > 0.0) { zmin = min(zmin, z); zmax = max(zmax, z); }
  }
  uvec4 w0 = uvec4(0u), w1 = uvec4(0u);
  if (zmax > 0.0) {
    // pad the depth slab a little: the half-res depth skips every other pixel
    zmin *= 0.97; zmax *= 1.03;
    vec2 p0 = vec2(tile * ${TILE_SIZE}), p1 = p0 + ${TILE_SIZE}.0;
    vec3 rBL = rayAt(vec2(p0.x, p0.y)), rBR = rayAt(vec2(p1.x, p0.y));
    vec3 rTL = rayAt(vec2(p0.x, p1.y)), rTR = rayAt(vec2(p1.x, p1.y));
    // inward-facing side planes through the eye
    vec3 nL = normalize(cross(rTL, rBL));
    vec3 nR = normalize(cross(rBR, rTR));
    vec3 nB = normalize(cross(rBL, rBR));
    vec3 nT = normalize(cross(rTR, rTL));
    for (int i = 0; i < ${MAX_LIGHTS}; i++) {
      if (i >= uLightCount) break;
      vec4 bs = texelFetch(tLights, ivec2(${LIGHT_TEXELS}, i), 0); // bounding sphere (world)
      vec3 c = (uView * vec4(bs.xyz, 1.0)).xyz;
      float r = bs.w;
      float z = -c.z;
      if (z + r < zmin || z - r > zmax) continue;
      if (dot(nL, c) < -r || dot(nR, c) < -r || dot(nB, c) < -r || dot(nT, c) < -r) continue;
      int wi = i >> 5;
      uint bit = 1u << uint(i & 31);
      if (wi < 4) w0[wi] |= bit; else w1[wi - 4] |= bit;
    }
  }
  outW0 = w0;
  outW1 = w1;
}`;
