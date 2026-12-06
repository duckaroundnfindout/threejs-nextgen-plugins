/**
 * GLSL for analytic dynamic occluders (capsules, spheres, oriented boxes): table fetch, cosine-
 * weighted occlusion (AO), cone-traced soft visibility towards a light, and the tile culling pass.
 *
 * Table (RGBA32F, OCC_TEXELS x MAX_OCCLUDERS), one row per occluder:
 *   t0 = bounding sphere (centre, radius)
 *   t1 = (p0, r)        capsule start + radius   | box centre, r = -1
 *   t2 = (p1, flags)    capsule end              | box half extents
 *   t3 = box rotation quaternion (local -> world) | unused
 * flags: 1 = AO, 2 = sun shadow, 4 = local-light shadows.
 */
export const MAX_OCCLUDERS = 512;
export const OCC_TEXELS = 4;
export const OCC_TILE = 16;
/** RGBA32UI attachments holding a tile's occluder bitmask (128 occluders each). */
export const OCC_TILE_TARGETS = MAX_OCCLUDERS / 128;

export const OCC_UNIFORMS = /* glsl */ `
#ifndef LUMINA_OCC_UNIFORMS
#define LUMINA_OCC_UNIFORMS
uniform highp sampler2D tOcc;
uniform int uOccCount;
uniform highp usampler2D tOccT0;
uniform highp usampler2D tOccT1;
uniform highp usampler2D tOccT2;
uniform highp usampler2D tOccT3;
uniform float uOccAODist;    // AO reach beyond the occluder surface (m)
uniform float uOccAOIntensity;
uniform float uOccSunLen;    // max sun shadow length (m)
uniform float uOccLightLen;  // max local-light shadow reach (m)
uniform float uOccSoftness;  // penumbra scale
#endif
`;

export const OCC_CHUNK = /* glsl */ `
#ifndef LUMINA_OCC
#define LUMINA_OCC
struct Occ { vec3 c; float R; vec3 a; float r; vec3 b; int flags; vec4 q; };
Occ occGet(int i) {
  Occ o;
  vec4 t0 = texelFetch(tOcc, ivec2(0, i), 0);
  vec4 t1 = texelFetch(tOcc, ivec2(1, i), 0);
  vec4 t2 = texelFetch(tOcc, ivec2(2, i), 0);
  o.c = t0.xyz; o.R = t0.w;
  o.a = t1.xyz; o.r = t1.w;
  o.b = t2.xyz; o.flags = int(t2.w + 0.5);
  o.q = o.r < 0.0 ? texelFetch(tOcc, ivec2(3, i), 0) : vec4(0.0, 0.0, 0.0, 1.0);
  return o;
}
uint occWord(uvec4 w0, uvec4 w1, uvec4 w2, uvec4 w3, int k) {
  uvec4 w = k < 4 ? w0 : k < 8 ? w1 : k < 12 ? w2 : w3;
  int j = k & 3;
  return j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w;
}
// rotate by the inverse of unit quaternion q (world -> box local)
vec3 occInvRot(vec4 q, vec3 v) {
  vec3 u = -q.xyz;
  return v + 2.0 * cross(u, cross(u, v) + q.w * v);
}
vec3 occSegClosest(vec3 a, vec3 b, vec3 p) {
  vec3 ab = b - a;
  float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
  return a + ab * t;
}
float occBoxSD(vec3 p, vec3 h) {
  vec3 q = abs(p) - h;
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}
// receiver weight: 0 inside the occluder (its own surface / interior), 1 clearly outside.
// Capsules are fat stand-ins for thin characters, so the fade starts well inside the radius.
float occOutside(Occ o, vec3 P) {
  // boxes: soft over a few cm so receivers grazing the box face do not get a hard AO seam
  if (o.r < 0.0) return smoothstep(-0.06, 0.04, occBoxSD(occInvRot(o.q, P - o.a), o.b));
  float d = length(P - occSegClosest(o.a, o.b, P));
  return smoothstep(0.6 * o.r, o.r, d);
}

// Cosine-weighted occlusion of a sphere seen from (P, N), smooth across the horizon
// (exact s^2 * cos above the horizon, C1 quadratic blend while the sphere straddles it).
float occSphereAO(vec3 P, vec3 N, vec3 C, float r) {
  vec3 d = C - P;
  float l = max(length(d), 1e-4);
  float s = min(r / l, 1.0);
  float nl = dot(N, d) / l;
  float f = nl >= s ? nl : (nl > -s ? (nl + s) * (nl + s) / (4.0 * s) : 0.0);
  return s * s * f;
}
// Lambert's polygon form factor: sum over edges of theta * (n . normalize(a x b)).
vec3 occEdge(vec3 a, vec3 b) {
  vec3 c = cross(a, b);
  float l = length(c);
  return l > 1e-6 ? c * (acos(clamp(dot(a, b), -1.0, 1.0)) / l) : vec3(0.0);
}
float occFace(vec3 n, vec3 a, vec3 b, vec3 c, vec3 d) {
  vec3 S = occEdge(a, b) + occEdge(b, c) + occEdge(c, d) + occEdge(d, a);
  if (dot(S, a + b + c + d) < 0.0) S = -S;
  return dot(n, S) * (1.0 / 6.283185307);
}
// Exact (unclipped) cosine-weighted solid angle of an oriented box: sum of its front faces.
float occBoxAO(vec3 P, vec3 N, vec3 C, vec3 h, vec4 q) {
  vec3 p = occInvRot(q, P - C);
  vec3 n = occInvRot(q, N);
  vec3 v0 = normalize(vec3(-h.x, -h.y, -h.z) - p), v1 = normalize(vec3(h.x, -h.y, -h.z) - p);
  vec3 v2 = normalize(vec3(-h.x, h.y, -h.z) - p), v3 = normalize(vec3(h.x, h.y, -h.z) - p);
  vec3 v4 = normalize(vec3(-h.x, -h.y, h.z) - p), v5 = normalize(vec3(h.x, -h.y, h.z) - p);
  vec3 v6 = normalize(vec3(-h.x, h.y, h.z) - p), v7 = normalize(vec3(h.x, h.y, h.z) - p);
  float o = 0.0;
  if (p.x > h.x) o += occFace(n, v1, v3, v7, v5);
  if (p.x < -h.x) o += occFace(n, v0, v4, v6, v2);
  if (p.y > h.y) o += occFace(n, v2, v6, v7, v3);
  if (p.y < -h.y) o += occFace(n, v0, v1, v5, v4);
  if (p.z > h.z) o += occFace(n, v4, v5, v7, v6);
  if (p.z < -h.z) o += occFace(n, v0, v2, v3, v1);
  return clamp(o, 0.0, 1.0);
}
// Occlusion (0 = none) of one occluder at (P, N), faded to 0 at uOccAODist from its surface.
float occOcclusion(Occ o, vec3 P, vec3 N) {
  float w = occOutside(o, P);
  if (w <= 0.0) return 0.0;
  float occ, gap;
  if (o.r < 0.0) {
    gap = occBoxSD(occInvRot(o.q, P - o.a), o.b);
    occ = occBoxAO(P, N, o.a, o.b, o.q);
  } else {
    // sphere at the segment point closest to the receiver's normal ray: long capsules lying next
    // to the receiver are treated as the sphere they present to its upper hemisphere
    vec3 X = occSegClosest(o.a, o.b, P + N * o.r);
    gap = length(P - X) - o.r;
    occ = occSphereAO(P, N, X, o.r);
  }
  return occ * w * (1.0 - smoothstep(0.5 * uOccAODist, uOccAODist, gap));
}

// Visibility (1 = lit) of a disc light of angular radius tanA in direction L (unit) from P,
// blocked by an occluder. Capsules: the closest segment point to the ray, treated as a sphere;
// the light and occluder discs overlap smoothly (contact-hardening penumbra for free). Boxes:
// a short sphere trace of the box SDF with the usual min(d / (t tanA)) penumbra estimator.
float occVis(Occ o, vec3 P, vec3 L, float maxT, float tanA) {
  float w = occOutside(o, P);
  if (w <= 0.0) return 1.0;
  if (o.r < 0.0) {
    vec3 p = occInvRot(o.q, P - o.a);
    vec3 l = occInvRot(o.q, L);
    // slab test against the box grown by the penumbra at maxT: most rays miss early
    vec3 inv = 1.0 / (abs(l) + 1e-6) * sign(l + 1e-9);
    vec3 hb = o.b + tanA * maxT;
    vec3 ta = (-hb - p) * inv, tb = (hb - p) * inv;
    vec3 tmn = min(ta, tb), tmx = max(ta, tb);
    float t0 = max(max(tmn.x, tmn.y), max(tmn.z, 0.0));
    float t1 = min(min(tmx.x, tmx.y), min(tmx.z, maxT));
    if (t0 > t1) return 1.0;
    float t = max(t0, 0.02);
    float res = 1.0;
    for (int i = 0; i < 10; i++) {
      float d = occBoxSD(p + l * t, o.b);
      res = min(res, d / (t * tanA));
      if (res < -1.0 || t > t1) break;
      t += clamp(abs(d), 0.02, 0.5);
    }
    res = clamp(res * 0.5 + 0.5, 0.0, 1.0);
    res = res * res * (3.0 - 2.0 * res);
    return mix(1.0, res, w);
  }
  // closest points between the ray P + L t and the segment [a, b]
  vec3 ab = o.b - o.a;
  vec3 w0 = P - o.a;
  float B = dot(L, ab), C = dot(ab, ab), D = dot(L, w0), E = dot(ab, w0);
  float den = C - B * B;
  float s = den > 1e-6 ? clamp((E - B * D) / den, 0.0, 1.0) : 0.0;
  vec3 Y = o.a + ab * s;
  float t = dot(Y - P, L);
  if (t <= 1e-3 || t > maxT + o.r) return 1.0;
  // re-project once onto the segment from the ray point (handles clamped ends)
  s = C > 1e-8 ? clamp(dot(P + L * t - o.a, ab) / C, 0.0, 1.0) : 0.0;
  Y = o.a + ab * s;
  t = max(dot(Y - P, L), 1e-3);
  float g = length(Y - P - L * t) / t;   // angular offset of the occluder centre
  float beta = o.r / t;                  // angular radius of the occluder
  float alpha = max(tanA, 1e-3);         // angular radius of the light
  float occMax = min(1.0, (beta * beta) / (alpha * alpha));
  float occ = occMax * (1.0 - smoothstep(abs(beta - alpha), beta + alpha, g));
  occ *= 1.0 - smoothstep(0.7 * maxT, maxT, t);
  return 1.0 - occ * w;
}
#endif
`;

/**
 * Tile culling: one fragment per OCC_TILE^2 full-res tile. Depth bounds from a stride-2 scan of the
 * (prepass) depth. Each occluder is tested through up to three bounding spheres: AO reach, the sun
 * shadow (sphere around the extruded shadow segment) and local-light shadow reach.
 */
export const OCC_CULL_FRAG = /* glsl */ `
uniform highp sampler2D tDepth;
uniform highp sampler2D tOcc;
uniform int uOccCount;
uniform mat4 uView;
uniform mat4 uInvProj;
uniform vec2 uRes;
uniform float uNear;
uniform float uFar;
uniform vec3 uSunDir;
uniform float uOccAODist;
uniform float uOccSunLen;
uniform float uOccLightLen;
uniform int uOccMask;      // globally enabled effects (flags)
layout(location = 0) out highp uvec4 outW0;
layout(location = 1) out highp uvec4 outW1;
layout(location = 2) out highp uvec4 outW2;
layout(location = 3) out highp uvec4 outW3;
vec3 rayAt(vec2 px) {
  vec4 c = uInvProj * vec4(px / uRes * 2.0 - 1.0, -1.0, 1.0);
  return c.xyz / c.w;
}
bool sphereInTile(vec3 cw, float r, vec3 nL, vec3 nR, vec3 nB, vec3 nT, float zmin, float zmax) {
  vec3 c = (uView * vec4(cw, 1.0)).xyz;
  float z = -c.z;
  if (z + r < zmin || z - r > zmax) return false;
  return !(dot(nL, c) < -r || dot(nR, c) < -r || dot(nB, c) < -r || dot(nT, c) < -r);
}
void main() {
  ivec2 tile = ivec2(gl_FragCoord.xy);
  ivec2 p0i = tile * ${OCC_TILE};
  ivec2 rmax = ivec2(uRes) - 1;
  float zmin = 1e9, zmax = 0.0;
  for (int y = 0; y < ${OCC_TILE}; y += 2) for (int x = 0; x < ${OCC_TILE}; x += 2) {
    float d = texelFetch(tDepth, min(p0i + ivec2(x, y), rmax), 0).r;
    if (d < 1.0) {
      float z = uNear * uFar / (uFar - d * (uFar - uNear));
      zmin = min(zmin, z); zmax = max(zmax, z);
    }
  }
  uvec4 w[4];
  w[0] = uvec4(0u); w[1] = uvec4(0u); w[2] = uvec4(0u); w[3] = uvec4(0u);
  if (zmax > 0.0) {
    zmin = zmin * 0.95 - 0.05; zmax = zmax * 1.05 + 0.05;
    vec2 p0 = vec2(p0i), p1 = p0 + ${OCC_TILE}.0;
    vec3 rBL = rayAt(vec2(p0.x, p0.y)), rBR = rayAt(vec2(p1.x, p0.y));
    vec3 rTL = rayAt(vec2(p0.x, p1.y)), rTR = rayAt(vec2(p1.x, p1.y));
    vec3 nL = normalize(cross(rTL, rBL));
    vec3 nR = normalize(cross(rBR, rTR));
    vec3 nB = normalize(cross(rBL, rBR));
    vec3 nT = normalize(cross(rTR, rTL));
    for (int i = 0; i < ${MAX_OCCLUDERS}; i++) {
      if (i >= uOccCount) break;
      vec4 bs = texelFetch(tOcc, ivec2(0, i), 0);
      int fl = int(texelFetch(tOcc, ivec2(2, i), 0).w + 0.5) & uOccMask;
      bool hit = false;
      if ((fl & 1) != 0) hit = sphereInTile(bs.xyz, bs.w + uOccAODist, nL, nR, nB, nT, zmin, zmax);
      if (!hit && (fl & 4) != 0) hit = sphereInTile(bs.xyz, bs.w + uOccLightLen, nL, nR, nB, nT, zmin, zmax);
      if (!hit && (fl & 2) != 0) hit = sphereInTile(bs.xyz - uSunDir * (0.5 * uOccSunLen), bs.w + 0.5 * uOccSunLen, nL, nR, nB, nT, zmin, zmax);
      if (hit) {
        int wi = i >> 5;
        uint bit = 1u << uint(i & 31);
        int t = wi >> 2, c = wi & 3;
        if (c == 0) w[t].x |= bit; else if (c == 1) w[t].y |= bit; else if (c == 2) w[t].z |= bit; else w[t].w |= bit;
      }
    }
  }
  outW0 = w[0]; outW1 = w[1]; outW2 = w[2]; outW3 = w[3];
}`;

/** Per-pixel loops over the tile's occluders; `fp` = full-res pixel. Needs BITS_CHUNK. */
export const OCC_TILE_LOOP_BEGIN = /* glsl */ `
  {
    ivec2 occTile = fp / ${OCC_TILE};
    uvec4 ow0 = texelFetch(tOccT0, occTile, 0), ow1 = texelFetch(tOccT1, occTile, 0);
    uvec4 ow2 = texelFetch(tOccT2, occTile, 0), ow3 = texelFetch(tOccT3, occTile, 0);
    for (int ok = 0; ok < ${MAX_OCCLUDERS / 32}; ok++) {
      uint obits = occWord(ow0, ow1, ow2, ow3, ok);
      for (int oj = 0; oj < 32; oj++) {
        if (obits == 0u) break;
        int occI = ok * 32 + lLowestBit(obits);
        obits &= obits - 1u;
`;
export const OCC_TILE_LOOP_END = /* glsl */ `
      }
    }
  }
`;
