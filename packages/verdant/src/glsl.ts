/**
 * GLSL shared by every Verdant material. All of it is injected into patched built-in three
 * materials (onBeforeCompile), so the core G-buffer write, Lumina and Atmos patches still apply.
 */

/** Uniform + function declarations usable from vertex and fragment shaders. */
export const VD_COMMON = /* glsl */ `
uniform highp sampler2D vdHeightTex;   // R32F mip atlas: level 0 at (0,0), level k>0 at (n, n - 2*(n>>k))
uniform sampler2D vdNormalTex;         // RGBA8 n.x, n.z, n.y
uniform sampler2D vdControlTex;        // RGBA8 flow, sediment, macro concavity, cavity
uniform sampler2D vdNoiseTex;          // RGBA8 periodic rule noise
uniform vec4 vdTerrain;                // size, texel (m), n, mip levels
uniform vec4 vdRulesA;                 // water, snowLine, snowBlend, rockSlope
uniform vec4 vdRulesB;                 // alpine start, alpine range, noise tile (m), 0
uniform vec4 vdWind;                   // dir.x, dir.z, strength, gustiness
uniform float vdTime;

float vdTexel(int lvl, ivec2 c) {
  int n = int(vdTerrain.z);
  int s = n >> lvl;
  // mirrored addressing outside the world: an endless (mirrored) mountain horizon
  ivec2 m = ivec2(mod(vec2(c), vec2(2 * s)));
  c = ivec2(m.x >= s ? 2 * s - 1 - m.x : m.x, m.y >= s ? 2 * s - 1 - m.y : m.y);
  ivec2 o = lvl == 0 ? ivec2(0) : ivec2(n, n - 2 * s);
  return texelFetch(vdHeightTex, o + c, 0).r;
}
float vdHeightLvl(vec2 xz, int lvl) {
  lvl = min(lvl, int(vdTerrain.w));
  float d = vdTerrain.y * exp2(float(lvl));
  vec2 u = (xz + vdTerrain.x * 0.5) / d;
  vec2 f = fract(u);
  ivec2 i = ivec2(floor(u));
  float a = vdTexel(lvl, i), b = vdTexel(lvl, i + ivec2(1, 0));
  float c = vdTexel(lvl, i + ivec2(0, 1)), e = vdTexel(lvl, i + ivec2(1, 1));
  return mix(mix(a, b, f.x), mix(c, e, f.x), f.y);
}
float vdHeight(vec2 xz) { return vdHeightLvl(xz, 0); }
vec2 vdTerrainUv(vec2 xz) { return (xz + vdTerrain.x * 0.5) / (vdTerrain.y * vdTerrain.z) + 0.5 / vdTerrain.z; }
vec3 vdDecodeNormal(vec4 t) { return normalize(vec3(t.x * 2.0 - 1.0, t.z, t.y * 2.0 - 1.0)); }
vec4 vdNoise(vec2 xz) { return texture(vdNoiseTex, xz / vdRulesB.z); }

// Layer weights (grass, dirt, rock, sand) + snow. Mirror of crate/src/rules.rs.
void vdRules(float y, float ny, vec4 ctrl, vec4 nz, out vec4 w, out float snow) {
  float slope = 1.0 - ny;
  float alt = clamp((y - vdRulesB.x) / vdRulesB.y, 0.0, 1.0);
  float convex = 0.5 - ctrl.w;
  float rockT = vdRulesA.w - 0.1 * alt + (nz.y - 0.5) * 0.12 - convex * 0.35 - (ctrl.z - 0.5) * 0.1;
  float rock = smoothstep(rockT - 0.03, rockT + 0.06, slope);
  float gully = smoothstep(0.02, 0.12, slope);
  float dirt = clamp(ctrl.x * 1.4 * gully + ctrl.y * 1.1 * (0.3 + 0.7 * gully) - 0.3 + (nz.x - 0.5) * 0.5 + alt * 0.25, 0.0, 1.0) * (1.0 - rock);
  float sand = (1.0 - smoothstep(vdRulesA.x + 0.4, vdRulesA.x + 2.0 + nz.w * 2.5, y)) * (1.0 - rock);
  float sl = vdRulesA.y + (nz.x - 0.5) * 140.0 - (ctrl.z - 0.5) * 160.0;
  snow = smoothstep(sl - vdRulesA.z, sl + vdRulesA.z, y) * (1.0 - smoothstep(0.5, 0.78, slope + (nz.y - 0.5) * 0.2 - (ctrl.z - 0.5) * 0.3));
  dirt *= 1.0 - sand;
  float grass = max(1.0 - rock - dirt - sand, 0.0);
  w = vec4(grass, dirt, rock, sand);
  w *= (1.0 - snow) / max(dot(w, vec4(1.0)), 1e-4);
}

// Wind shared by grass, trees and impostors: travelling gust field from the rule noise.
// Returns horizontal push (world xz) per unit lever; phase in 0..1 de-synchronises flutter.
vec2 vdWindAt(vec2 xz, float phase) {
  vec2 dir = vdWind.xy;
  float t = vdTime;
  vec2 q = xz - dir * t * (3.0 + 5.0 * vdWind.z);
  float g = textureLod(vdNoiseTex, q / (vdRulesB.z * 0.25), 0.0).g;
  float g2 = textureLod(vdNoiseTex, q / (vdRulesB.z * 0.06) + 0.37, 0.0).a;
  float gust = smoothstep(0.35, 0.75, g * 0.75 + g2 * 0.35);
  float base = mix(1.0, 0.35 + 1.5 * gust, vdWind.w);
  float flutter = sin(t * (3.0 + 2.0 * vdWind.z) + phase * 6.2832 + dot(xz, dir) * 0.35) * (0.12 + 0.2 * gust);
  return dir * vdWind.z * (base + flutter);
}
`;

/** Fragment-only: sun visibility from the terrain horizon map and the vegetation shadow map. */
export const VD_SHADOW_PARS = /* glsl */ `
uniform sampler2D vdHorizonTex;        // RG16F: (lit height - terrain height), occluder distance
uniform highp sampler2DShadow vdShadowMap;
uniform mat4 vdShadowMatrix;
uniform vec4 vdShadowInfo;             // horizon on, veg shadow on, 1/size, fade radius
uniform vec4 vdShadowInfo2;            // camera xz, fade start, softness
uniform vec3 vdSunDir;                 // world, towards the sun
uniform vec3 vdSunColor;               // key light irradiance
float vdSunVis = 1.0;
vec3 vdSunView = vec3(0.0, 1.0, 0.0);

float vdHorizon(vec3 wp, float above) {
  vec2 h = texture(vdHorizonTex, vdTerrainUv(wp.xz)).rg;
  float pen = 0.6 + h.g * 0.012 * vdShadowInfo2.w;
  return smoothstep(-pen, pen, above - h.r);
}
float vdVegShadow(vec3 wp, vec3 wn) {
  vec4 sc = vdShadowMatrix * vec4(wp + wn * 0.12 + vdSunDir * 0.08, 1.0);
  sc.xyz = sc.xyz * 0.5 + 0.5;
  if (any(lessThan(sc.xy, vec2(0.0))) || any(greaterThan(sc.xy, vec2(1.0))) || sc.z > 1.0) return 1.0;
  float s;
#if VD_PCF > 1
  float r = vdShadowInfo.z * 1.25;
  s = texture(vdShadowMap, sc.xyz) * 0.2;
  s += texture(vdShadowMap, sc.xyz + vec3(r, r * 0.5, 0.0)) * 0.1;
  s += texture(vdShadowMap, sc.xyz + vec3(-r, -r * 0.5, 0.0)) * 0.1;
  s += texture(vdShadowMap, sc.xyz + vec3(-r * 0.5, r, 0.0)) * 0.1;
  s += texture(vdShadowMap, sc.xyz + vec3(r * 0.5, -r, 0.0)) * 0.1;
  s += texture(vdShadowMap, sc.xyz + vec3(r * 1.6, -r * 0.3, 0.0)) * 0.1;
  s += texture(vdShadowMap, sc.xyz + vec3(-r * 1.6, r * 0.3, 0.0)) * 0.1;
  s += texture(vdShadowMap, sc.xyz + vec3(r * 0.3, r * 1.6, 0.0)) * 0.1;
  s += texture(vdShadowMap, sc.xyz + vec3(-r * 0.3, -r * 1.6, 0.0)) * 0.1;
#else
  s = texture(vdShadowMap, sc.xyz);
#endif
  float d = length(wp.xz - vdShadowInfo2.xy);
  return mix(s, 1.0, smoothstep(vdShadowInfo2.z, vdShadowInfo.w, d));
}
float vdSunShadow(vec3 wp, vec3 wn, float above) {
  float s = 1.0;
  if (vdShadowInfo.x > 0.5) s *= vdHorizon(wp, above);
  if (vdShadowInfo.y > 0.5 && s > 0.001) s *= vdVegShadow(wp, wn);
  return s;
}
`;

/** Wraps three's RE_Direct so the directional light matching the sun is scaled by vdSunVis. */
export const VD_RE_DIRECT = /* glsl */ `
void VD_RE_Direct( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  IncidentLight dl = directLight;
  if (dot(dl.direction, vdSunView) > 0.995) dl.color *= vdSunVis;
  RE_Direct_Physical( dl, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
}
#undef RE_Direct
#define RE_Direct VD_RE_Direct
`;
