/**
 * Hillaire-2020 sky: transmittance / multi-scattering / sky-view / aerial-perspective LUTs,
 * the background sky mesh (sun, moon with phase, stars, Milky Way, airglow, city glow) and the
 * amortised environment capture (cube -> PMREM for scene.environment + a 2-texel ambient probe).
 */
import {
  CubeCamera,
  type Object3D,
  type PerspectiveCamera,
  type Vector3,
  DoubleSide,
  FloatType,
  GLSL3,
  HalfFloatType,
  LessEqualDepth,
  Mesh,
  LinearFilter,
  LinearMipmapLinearFilter,
  RepeatWrapping,
  Scene,
  ShaderMaterial,
  WebGLCubeRenderTarget,
  type IUniform,
  type Texture,
  type WebGLRenderer,
  type WebGLRenderTarget,
} from 'three';
import { GBUFFER_FRAG_DECL } from '@threejs-nextgen/core';
import { ATMO_COMMON_GLSL, ATMO_LOOKUP_GLSL, ATMO_UNIFORMS_GLSL, NOISE_GLSL } from './glsl';
import { CLOUD_GLSL, CLOUD_UNIFORMS_GLSL } from './cloudsGlsl';
import { Pass, fsTriangle, makeRT } from './pass';

export const SKYVIEW_W = 256;
export const SKYVIEW_H = 128;

const HEAD = ATMO_UNIFORMS_GLSL + ATMO_COMMON_GLSL + NOISE_GLSL;

const TRANSMITTANCE_FRAG = HEAD + /* glsl */ `
out vec4 fragColor;
void main() {
  float r, mu;
  transmittanceParams(vUv, r, mu);
  vec3 ro = vec3(0.0, r, 0.0);
  vec3 rd = vec3(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  float tMax = raySphereFar(ro, rd, RT);
  const int N = 40;
  float dt = tMax / float(N);
  vec3 od = vec3(0.0);
  for (int i = 0; i < N; i++) {
    float t = (float(i) + 0.5) * dt;
    od += atmoMedium(length(ro + rd * t) - RG).ext * dt;
  }
  fragColor = vec4(exp(-od), 1.0);
}`;

const MS_FRAG = HEAD + /* glsl */ `
uniform sampler2D tTransmittance;
${ATMO_LOOKUP_GLSL}
out vec4 fragColor;
void main() {
  float muS = fromSubUvToUnit(vUv.x, MS_LUT) * 2.0 - 1.0;
  float r = RG + clamp(fromSubUvToUnit(vUv.y, MS_LUT), 0.0, 1.0) * (RT - RG);
  r = clamp(r, RG + 0.01, RT - 0.01);
  vec3 ro = vec3(0.0, r, 0.0);
  vec3 sunDir = vec3(sqrt(max(1.0 - muS * muS, 0.0)), muS, 0.0);
  vec3 L2 = vec3(0.0), fms = vec3(0.0);
  const int SQ = 8;
  const float ISO = 1.0 / (4.0 * PI);
  for (int i = 0; i < SQ; i++) for (int j = 0; j < SQ; j++) {
    float th = 2.0 * PI * (float(i) + 0.5) / float(SQ);
    float ph = acos(1.0 - 2.0 * (float(j) + 0.5) / float(SQ));
    vec3 rd = vec3(cos(th) * sin(ph), cos(ph), sin(th) * sin(ph));
    float tG = hitGround(ro, rd);
    float tMax = tG > 0.0 ? tG : raySphereFar(ro, rd, RT);
    const int N = 20;
    float dt = tMax / float(N);
    vec3 thr = vec3(1.0), L = vec3(0.0), f = vec3(0.0);
    for (int s = 0; s < N; s++) {
      float t = (float(s) + 0.5) * dt;
      vec3 P = ro + rd * t;
      float pr = length(P);
      Medium m = atmoMedium(pr - RG);
      vec3 sT = exp(-m.ext * dt);
      float muL = dot(P / pr, sunDir);
      vec3 Tsun = atmoTransmittance(tTransmittance, pr, muL);
      float shadow = hitGround(P, sunDir) > 0.0 ? 0.0 : 1.0;
      vec3 S = shadow * Tsun * m.scat * ISO;
      vec3 ext = max(m.ext, vec3(1e-7));
      f += thr * (m.scat - m.scat * sT) / ext;
      L += thr * (S - S * sT) / ext;
      thr *= sT;
    }
    if (tG > 0.0) {
      vec3 P = ro + rd * tG;
      vec3 up = normalize(P);
      vec3 Tsun = atmoTransmittance(tTransmittance, length(P), dot(up, sunDir));
      L += Tsun * thr * max(dot(up, sunDir), 0.0) * uGroundAlbedo / PI;
    }
    L2 += L;
    fms += f;
  }
  L2 /= float(SQ * SQ);
  fms /= float(SQ * SQ);
  fragColor = vec4(L2 / max(1.0 - fms, vec3(1e-3)), 1.0);
}`;

/** In-scattering for both lights (sun + moon) along a ray; returns radiance, T in `trans`. */
const INTEGRATE_GLSL = /* glsl */ `
vec3 integrateSky(vec3 ro, vec3 rd, float tMax, int N, out vec3 trans) {
  float cs = dot(rd, uSunDir), cm = dot(rd, uMoonDir);
  float prS = rayleighPhase(cs), pmS = csPhase(uMieG, cs);
  float prM = rayleighPhase(cm), pmM = csPhase(uMieG, cm);
  bool moonOn = dot(uMoonE, vec3(1.0)) > 0.0;
  vec3 thr = vec3(1.0), L = vec3(0.0);
  float prev = 0.0;
  for (int i = 0; i < N; i++) {
    float x = (float(i) + 1.0) / float(N);
    float tb = tMax * x * x;
    float dt = tb - prev;
    float t = (tb + prev) * 0.5;
    prev = tb;
    vec3 P = ro + rd * t;
    float pr = length(P);
    vec3 up = P / pr;
    Medium m = atmoMedium(pr - RG);
    vec3 sT = exp(-m.ext * dt);
    float muS = dot(up, uSunDir);
    vec3 S = uSunE * (
      (hitGround(P, uSunDir) > 0.0 ? vec3(0.0) : atmoTransmittance(tTransmittance, pr, muS)) * (m.rayS * prS + m.mieS * pmS)
      + atmoMS(tMS, pr, muS) * m.scat);
    if (moonOn) {
      float muM = dot(up, uMoonDir);
      S += uMoonE * (
        (hitGround(P, uMoonDir) > 0.0 ? vec3(0.0) : atmoTransmittance(tTransmittance, pr, muM)) * (m.rayS * prM + m.mieS * pmM)
        + atmoMS(tMS, pr, muM) * m.scat);
    }
    vec3 ext = max(m.ext, vec3(1e-7));
    L += thr * (S - S * sT) / ext;
    thr *= sT;
  }
  trans = thr;
  return L;
}`;

const SKYVIEW_FRAG = HEAD + /* glsl */ `
uniform sampler2D tTransmittance;
uniform sampler2D tMS;
${ATMO_LOOKUP_GLSL}
${INTEGRATE_GLSL}
out vec4 fragColor;
void main() {
  float r = RG + uCamAltKm;
  vec3 rd = skyViewDir(vUv, r, vec2(${SKYVIEW_W}.0, ${SKYVIEW_H}.0));
  vec3 ro = vec3(0.0, r, 0.0);
  float tG = hitGround(ro, rd);
  float tMax = tG > 0.0 ? tG : raySphereFar(ro, rd, RT);
  vec3 T;
  vec3 L = integrateSky(ro, rd, tMax, 40, T);
  fragColor = vec4(L, 1.0);
}`;

const AERIAL_FRAG = HEAD + /* glsl */ `
uniform sampler2D tTransmittance;
uniform sampler2D tMS;
${ATMO_LOOKUP_GLSL}
${INTEGRATE_GLSL}
out vec4 fragColor;
void main() {
  float px = vUv.x * AP_AZ * AP_SLICES;
  float slice = floor(px / AP_AZ);
  float az = (fract(px / AP_AZ) - 0.5) * 2.0 * PI;
  float el = apElevFromV(vUv.y);
  vec3 rd = vec3(cos(el) * cos(az), sin(el), cos(el) * sin(az));
  float r = RG + uCamAltKm;
  vec3 ro = vec3(0.0, r, 0.0);
  float d = apSliceDist(slice + 1.0);
  float tG = hitGround(ro, rd);
  float tTop = raySphereFar(ro, rd, RT);
  float tMax = min(d, tG > 0.0 ? tG : tTop);
  vec3 T;
  vec3 L = integrateSky(ro, rd, tMax, 16, T);
  fragColor = vec4(L, dot(T, vec3(1.0 / 3.0)));
}`;

/** Average radiance of the upper / lower hemisphere of the env cube (cos-weighted). */
const AMBIENT_FRAG = /* glsl */ `
uniform samplerCube tEnv;
out vec4 fragColor;
void main() {
  float lower = vUv.x > 0.5 ? -1.0 : 1.0;
  vec3 acc = vec3(0.0);
  const int N = 96;
  for (int i = 0; i < N; i++) {
    float u = (float(i) + 0.5) / float(N);
    float ct = sqrt(1.0 - u);                    // cosine-weighted
    float st = sqrt(max(0.0, 1.0 - ct * ct));
    float ph = float(i) * 2.39996323;
    vec3 d = vec3(st * cos(ph), ct * lower, st * sin(ph));
    acc += textureLod(tEnv, d, 0.0).rgb;
  }
  fragColor = vec4(acc / float(N), 1.0);
}`;

const SKY_VERT = /* glsl */ `
out vec3 vDir;
void main() {
  vec4 v = inverse(projectionMatrix) * vec4(position.xy, 1.0, 1.0);
  vDir = transpose(mat3(viewMatrix)) * (v.xyz / v.w);
  gl_Position = vec4(position.xy, 1.0, 1.0);
}`;

const SKY_FRAG = ATMO_UNIFORMS_GLSL + CLOUD_UNIFORMS_GLSL + ATMO_COMMON_GLSL + NOISE_GLSL + /* glsl */ `
uniform sampler2D tTransmittance;
uniform sampler2D tSkyView;
uniform sampler2D tAerial;
uniform sampler2D tAmbient;
uniform float uSunCos;
uniform float uSunRadiance;
uniform float uMoonRadius;
uniform float uMoonDisc;
uniform mat3 uWorldToCel;
uniform float uStars;
uniform float uMilkyWay;
uniform float uTime;
uniform float uPixelAngle;
uniform vec3 uCityGlow;
uniform vec3 uAirglow;
uniform float uStarFade;
uniform float uFlash;
uniform vec3 uFlashPos;
${ATMO_LOOKUP_GLSL}
${CLOUD_GLSL}
in vec3 vDir;
layout(location = 0) out highp vec4 pc_fragColor;
#define gl_FragColor pc_fragColor
#ifndef ENV_CAPTURE
${GBUFFER_FRAG_DECL}
#endif

vec3 starLayer(vec3 c, float n, float density, float bright, float seed) {
  vec3 a = abs(c);
  vec3 fx, fy, fz;
  vec2 uv;
  if (a.x >= a.y && a.x >= a.z) { fz = vec3(sign(c.x), 0.0, 0.0); fx = vec3(0.0, 0.0, 1.0); fy = vec3(0.0, 1.0, 0.0); uv = c.zy / a.x; }
  else if (a.y >= a.z) { fz = vec3(0.0, sign(c.y), 0.0); fx = vec3(1.0, 0.0, 0.0); fy = vec3(0.0, 0.0, 1.0); uv = c.xz / a.y; }
  else { fz = vec3(0.0, 0.0, sign(c.z)); fx = vec3(1.0, 0.0, 0.0); fy = vec3(0.0, 1.0, 0.0); uv = c.xy / a.z; }
  vec2 g = (uv * 0.5 + 0.5) * n;
  vec2 cell = floor(g);
  float sigma = max(uPixelAngle * 0.6, 2e-5);
  vec3 acc = vec3(0.0);
  float faceSeed = dot(fz, vec3(1.0, 2.0, 3.0)) + seed;
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    vec2 cc = cell + vec2(float(i), float(j));
    vec3 h = hash33(vec3(cc, faceSeed * 7.13));
    if (h.x > density) continue;
    vec2 sp = (cc + 0.15 + 0.7 * hash22(cc + faceSeed * 3.7)) / n * 2.0 - 1.0;
    vec3 sd = normalize(fz + fx * sp.x + fy * sp.y);
    vec3 dd = c - sd;
    float d2 = dot(dd, dd);
    float mag = pow(h.y, 9.0) * bright + 0.015 * bright * h.y;
    float tw = 1.0 + 0.55 * sin(uTime * (2.0 + h.z * 9.0) + h.y * 60.0) * sin(uTime * (1.3 + h.x * 5.0) + h.z * 21.0);
    vec3 col = mix(vec3(1.0, 0.72, 0.5), vec3(0.72, 0.84, 1.0), smoothstep(0.1, 0.9, h.z));
    acc += col * mag * tw * exp(-d2 / (2.0 * sigma * sigma)) / (6.2831853 * sigma * sigma);
  }
  return acc;
}

vec3 starField(vec3 dWorld) {
  vec3 c = normalize(uWorldToCel * dWorld);
  vec3 s = starLayer(c, 40.0, 0.5, 1.2, 1.0) + starLayer(c, 110.0, 0.22, 0.12, 5.0);
  // Milky Way: band around the galactic plane (pole RA 192.9, Dec 27.1), structured by the cloud noise
  vec3 gp = vec3(-0.8676, -0.1981, 0.4560);
  float b = dot(c, gp);
  float band = exp(-b * b * 22.0);
  float n1 = textureLod(tShape, c * 0.9 + 0.3, 0.0).r;
  float n2 = textureLod(tShape, c * 2.7, 0.0).g;
  float dust = smoothstep(0.35, 0.75, textureLod(tShape, c * 1.7 + 1.3, 0.0).b) * exp(-b * b * 120.0);
  float mw = band * (0.35 + 0.9 * n1 * n2) * (1.0 - 0.7 * dust);
  return (s * 2e-6 + vec3(0.62, 0.68, 0.85) * mw * uMilkyWay * 6e-4) * uSunE.x / 30.0;
}

// High cirrus: a thin 2D ice-cloud shell at uCirrusAlt, fibrous strands stretched along the wind
// and domain-warped, single scattering with a forward-peaked ice phase. Returns (radiance, alpha).
uniform float uCirrus;      // coverage 0..1 (0 = off)
uniform float uCirrusAlt;   // km
float cirrusDensity(vec2 w) {
  vec2 ax = uWindDir, ay = vec2(-ax.y, ax.x);
  vec2 q = vec2(dot(w, ax), dot(w, ay));
  vec4 lo = texture(tWeather, q / vec2(160.0, 90.0) + 0.43);
  vec2 warp = (texture(tWeather, q / vec2(55.0, 30.0) + 0.17, 1.0).rb - 0.5) * vec2(18.0, 7.0);
  // soft, brush-stroke strands (mip-biased so they never alias into contour lines)
  float fib = texture(tWeather, (q + warp) / vec2(70.0, 9.0) + 0.71, 1.5).r;
  float fine = texture(tWeather, (q + warp * 0.4) / vec2(22.0, 2.5) + 0.29, 1.0).b;
  float patches = smoothstep(0.72 - uCirrus * 0.6, 0.97, lo.r * 0.7 + lo.a * 0.3);
  float strands = smoothstep(0.3, 0.8, fib) * (0.55 + 0.45 * smoothstep(0.25, 0.75, fine));
  return patches * strands;
}
vec4 cirrusLayer(vec3 ro, vec3 d) {
  if (uCirrus <= 0.001 || d.y <= 0.0 || uCloudsReady < 0.5) return vec4(0.0);
  float rc = RG + uCirrusAlt;
  float t = raySphereFar(ro, d, rc);
  vec3 p = ro + d * t;
  float dens = cirrusDensity(p.xz + uCamXZ + uWind.xz * 2.5);
  if (dens <= 0.0) return vec4(0.0);
  // optical depth of a ~300 m ice layer along the slant path (thin: tau stays < ~0.6)
  float tau = dens * 0.8 / max(d.y, 0.12);
  float a = (1.0 - exp(-tau)) * smoothstep(0.0, 0.06, d.y);
  vec3 up = p / rc;
  vec3 Es = uSunE * atmoTransmittance(tTransmittance, rc, dot(up, uSunDir)) * (hitGround(p, uSunDir) > 0.0 ? 0.0 : 1.0);
  vec3 Em = uMoonE * atmoTransmittance(tTransmittance, rc, dot(up, uMoonDir)) * (hitGround(p, uMoonDir) > 0.0 ? 0.0 : 1.0);
  float cs = dot(d, uSunDir), cm = dot(d, uMoonDir);
  // ice crystals: strong forward peak + broad lobe
  float phS = mix(hgPhase(0.8, cs), hgPhase(0.15, cs), 0.6);
  float phM = mix(hgPhase(0.8, cm), hgPhase(0.15, cm), 0.6);
  vec3 amb = texture(tAmbient, vec2(0.25, 0.5)).rgb;
  vec3 Lc = Es * phS + Em * phM + amb * 0.6;
  return vec4(Lc, a);
}

vec3 moonDisc(vec3 d) {
  vec3 m = uMoonDir;
  float cr = uMoonRadius;
  if (dot(d, m) < cos(cr * 1.5)) return vec3(0.0);
  vec3 right = normalize(cross(m, abs(m.y) > 0.99 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
  vec3 up = cross(right, m);
  vec2 q = vec2(dot(d, right), dot(d, up)) / cr;
  float rr = dot(q, q);
  float rad = sqrt(rr);
  float aa = 1.0 - smoothstep(1.0 - 1.5 * uPixelAngle / cr, 1.0, rad);
  if (aa <= 0.0) return vec3(0.0);
  float z = sqrt(max(1.0 - rr, 0.0));
  vec3 n = q.x * right + q.y * up - z * m;
  float lit = max(dot(n, uSunDir), 0.0);
  float maria = textureLod(tWeather, q * 0.23 + vec2(0.31, 0.77), 0.0).b;
  float craters = textureLod(tWeather, q * 0.9 + 0.11, 0.0).a;
  float albedo = mix(1.15, 0.62, smoothstep(0.45, 0.62, maria)) * (0.9 + 0.2 * craters);
  // lunar regolith is retro-reflective: limb stays bright (Lommel-Seeliger-ish)
  float mu0 = lit, mu = z;
  float ls = mu0 / max(mu0 + mu, 1e-3) * 2.0;
  return vec3(1.0, 0.97, 0.92) * uMoonDisc * albedo * (ls + 0.006) * aa;
}

void main() {
  vec3 d = normalize(vDir);
  float r = RG + uCamAltKm;
  vec3 ro = vec3(0.0, r, 0.0);
  vec3 L = texture(tSkyView, skyViewUv(d, r, vec2(${SKYVIEW_W}.0, ${SKYVIEW_H}.0))).rgb;
  float tG = hitGround(ro, d);
  vec3 T = tG < 0.0 ? atmoTransmittance(tTransmittance, r, d.y) : vec3(0.0);
  float horiz = max(d.y, 0.0);
  // airglow (van Rhijn brightening towards the horizon) + city light pollution
  L += uAirglow * (1.0 + 1.5 * (1.0 - horiz)) * (tG < 0.0 ? 1.0 : 0.5);
  L += uCityGlow * (exp(-horiz * 9.0) * 0.8 + exp(-horiz * 2.5) * 0.2);
  // lightning sky flash
  L += uFlash * vec3(0.75, 0.8, 1.0) * (0.25 + 0.75 * max(dot(d, normalize(uFlashPos)), 0.0));

  // high cirrus (behind the volumetric clouds, which the composite lays over the sky)
  vec4 ci = tG < 0.0 ? cirrusLayer(ro, d) : vec4(0.0);
  L += ci.a * (ci.rgb * T - 0.1 * L);

  if (tG > 0.0) {
    // ground below the horizon: lit albedo, attenuated towards the camera
    vec3 P = ro + d * tG;
    vec3 up = normalize(P);
    float muG = dot(up, d);
    vec3 Tg = atmoTransmittance(tTransmittance, RG, -muG) / max(atmoTransmittance(tTransmittance, r, -d.y), vec3(1e-4));
    vec4 amb = texture(tAmbient, vec2(0.25, 0.5));
    vec3 Esun = uSunE * atmoTransmittance(tTransmittance, RG, dot(up, uSunDir)) * max(dot(up, uSunDir), 0.0);
    L += clamp(Tg, 0.0, 1.0) * uGroundAlbedo / PI * (Esun + amb.rgb * PI);
  }

#ifdef ENV_CAPTURE
  // cheap single-sample cloud layer so reflections / ambient see the weather
  if (d.y > 0.0 && uCloudsReady > 0.5) {
    float rMid = RG + uCloudBase + uCloudThick * 0.4;
    float t = raySphereFar(ro, d, rMid);
    vec3 p = ro + d * t;
    float cov = cloudCoverageAt(p.xz);
    float base = cloudBase(p, 0.4, cov, 2.0);
    float base2 = cloudBase(p + d * 0.6, 0.55, cov, 3.0);
    float path = min(uCloudThick / max(d.y, 0.06), 30.0);
    float od = (base + base2) * 0.5 * uCloudDensity * 18.0 * path * 0.25;
    float a = 1.0 - exp(-od);
    vec3 amb = texture(tAmbient, vec2(0.25, 0.5)).rgb;
    float muS = dot(normalize(p), uSunDir);
    vec3 Es = uSunE * atmoTransmittance(tTransmittance, length(p), muS) * (hitGround(p, uSunDir) > 0.0 ? 0.0 : 1.0);
    float muM = dot(normalize(p), uMoonDir);
    vec3 Em = uMoonE * atmoTransmittance(tTransmittance, length(p), muM) * (hitGround(p, uMoonDir) > 0.0 ? 0.0 : 1.0);
    float thickT = exp(-uCloudDensity * uCloudThick * 3.0 * cov);
    float csun = dot(d, uSunDir), cmoon = dot(d, uMoonDir);
    vec3 direct = Es * (0.05 + 0.5 * hgPhase(0.6, csun)) + Em * (0.05 + 0.5 * hgPhase(0.6, cmoon));
    vec3 Lc = direct * mix(1.0, 0.25, 1.0 - thickT) + amb * mix(0.9, 0.55, cov) + uCityGlow * 2.5 * cov + uFlash * 0.6;
    vec4 ap = atmoAerial(tAerial, d, t);
    Lc = Lc * ap.a + ap.rgb;
    L = mix(L, Lc, a);
  }
  gl_FragColor = vec4(L, 1.0);
#else
  float skyLum = dot(L, vec3(0.2126, 0.7152, 0.0722));
  // sun disc with limb darkening
  float cs = dot(d, uSunDir);
  if (cs > uSunCos - 0.0002 && tG < 0.0) {
    float x = clamp((1.0 - cs) / (1.0 - uSunCos), 0.0, 1.0);
    float limb = 1.0 - 0.55 * (1.0 - sqrt(1.0 - x));
    float edge = 1.0 - smoothstep(0.85, 1.0, x);
    L += min(uSunE * T * uSunRadiance * limb * edge, vec3(60000.0)) * (1.0 - ci.a);
  }
  float starVis = uStars * (1.0 - smoothstep(uStarFade * 0.15, uStarFade, skyLum));
  if (tG < 0.0) {
    if (starVis > 0.0) L += starField(d) * T * starVis * (1.0 - ci.a);
    L += moonDisc(d) * T * (1.0 - ci.a * 0.7);
  }
  gl_FragColor = vec4(L, 1.0);
  gNormalRoughness = vec4(0.0, 0.0, 0.0, 1.0);
  gAlbedoMetal = vec4(0.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
#endif
}`;


/**
 * Sky-specific PMREM: same layout three r187 expects (mip-chained cube, lod -> roughness via
 * PMREMGenerator.lodToRoughness), but built from a small mip-mapped source with ~32 GGX samples
 * per texel — the sun/moon discs are excluded from the capture so the source is smooth and a few
 * importance samples with source-mip bias (Krivanek & Colbert 2008 "filtered importance sampling")
 * are enough. ~0.05 ms instead of ~2.5 ms for PMREMGenerator at 256².
 */
const PREFILTER_FRAG = /* glsl */ `
uniform samplerCube tSrc;
uniform float uRough;
uniform float uSrcSize;
uniform int uMode;   // 0 copy, 1 ggx, 2 cosine (irradiance / pi)
in vec3 vDir;
layout(location = 0) out highp vec4 pc_fragColor;
float vdc(uint b) {
  b = (b << 16u) | (b >> 16u);
  b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
  b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
  b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
  b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
  return float(b) * 2.3283064365386963e-10;
}
void main() {
  vec3 N = normalize(vDir);
  if (uMode == 0) { pc_fragColor = vec4(textureLod(tSrc, N, 0.0).rgb, 1.0); return; }
  vec3 up = abs(N.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 T = normalize(cross(up, N));
  vec3 B = cross(N, T);
  vec3 acc = vec3(0.0);
  float wsum = 0.0;
  float saTexel = 4.0 * 3.14159265 / (6.0 * uSrcSize * uSrcSize);
  if (uMode == 1) {
    float a = uRough * uRough;
    const int NS = 32;
    for (int i = 0; i < NS; i++) {
      vec2 xi = vec2((float(i) + 0.5) / float(NS), vdc(uint(i)));
      float phi = 6.2831853 * xi.y;
      float ct = sqrt((1.0 - xi.x) / (1.0 + (a * a - 1.0) * xi.x));
      float st = sqrt(1.0 - ct * ct);
      vec3 H = T * (st * cos(phi)) + B * (st * sin(phi)) + N * ct;
      vec3 L = 2.0 * dot(N, H) * H - N;
      float nl = dot(N, L);
      if (nl <= 0.0) continue;
      float a2 = a * a;
      float d = (ct * ct * (a2 - 1.0) + 1.0);
      float D = a2 / (3.14159265 * d * d);
      float pdf = D * 0.25;
      float saSample = 1.0 / (float(NS) * pdf + 1e-4);
      float lod = max(0.5 * log2(saSample / saTexel) + 1.0, 0.0);
      acc += textureLod(tSrc, L, lod).rgb * nl;
      wsum += nl;
    }
  } else {
    const int NS = 64;
    for (int i = 0; i < NS; i++) {
      vec2 xi = vec2((float(i) + 0.5) / float(NS), vdc(uint(i)));
      float phi = 6.2831853 * xi.y;
      float ct = sqrt(1.0 - xi.x);
      float st = sqrt(xi.x);
      vec3 L = T * (st * cos(phi)) + B * (st * sin(phi)) + N * ct;
      acc += textureLod(tSrc, L, max(log2(uSrcSize) - 3.0, 0.0)).rgb;
      wsum += 1.0;
    }
  }
  pc_fragColor = vec4(acc / max(wsum, 1e-4), 1.0);
}`;

class SkyPMREM {
  target: WebGLCubeRenderTarget;
  private readonly scene = new Scene();
  private readonly material: ShaderMaterial;
  private cam: CubeCamera;
  constructor(size: number) {
    this.target = SkyPMREM.make(size);
    this.material = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader: SKY_VERT,
      fragmentShader: PREFILTER_FRAG,
      uniforms: { tSrc: { value: null }, uRough: { value: 0 }, uSrcSize: { value: 64 }, uMode: { value: 0 } },
      depthTest: false,
      depthWrite: false,
      side: DoubleSide,
      toneMapped: false,
    });
    const m = new Mesh(fsTriangle(), this.material);
    m.frustumCulled = false;
    this.scene.add(m);
    this.cam = new CubeCamera(0.1, 10, this.target);
  }
  static make(size: number): WebGLCubeRenderTarget {
    const t = new WebGLCubeRenderTarget(size, { type: HalfFloatType, minFilter: LinearMipmapLinearFilter, generateMipmaps: false, depthBuffer: false });
    const maxLod = Math.log2(size) - 3;
    for (let lod = 0; lod <= maxLod; lod++) t.texture.mipmaps.push({ width: size >> lod, height: size >> lod } as never);
    t.texture.name = 'PMREM';
    (t.texture as unknown as { isPMREMTexture: boolean }).isPMREMTexture = true;
    return t;
  }
  setSize(size: number): void {
    if (this.target.width === size) return;
    this.target.dispose();
    this.target = SkyPMREM.make(size);
    this.cam = new CubeCamera(0.1, 10, this.target);
  }
  update(renderer: WebGLRenderer, src: Texture, srcSize: number): void {
    const size = this.target.width;
    const maxLod = Math.log2(size) - 3;
    const u = this.material.uniforms;
    u.tSrc.value = src;
    u.uSrcSize.value = srcSize;
    for (let lod = 0; lod <= maxLod; lod++) {
      const r = maxLod > 0 ? 1 - Math.sqrt(1 - lod / maxLod) : 0;
      u.uRough.value = Math.max(r, 0.05);
      u.uMode.value = lod === 0 ? 0 : lod === maxLod ? 2 : 1;
      this.cam.activeMipmapLevel = lod;
      const s = size >> lod;
      this.target.viewport.set(0, 0, s, s);
      this.cam.update(renderer, this.scene);
    }
    this.target.viewport.set(0, 0, size, size);
  }
  dispose(): void {
    this.target.dispose();
    this.material.dispose();
  }
}

export class SkySystem {
  /** Far plane (m) of the scene probe; the sky itself is drawn at depth 1 regardless. */
  static PROBE_FAR = 5000;
  readonly transmittance = makeRT(256, 64);
  readonly ms = makeRT(32, 32);
  readonly skyView = makeRT(SKYVIEW_W, SKYVIEW_H, { wrap: RepeatWrapping });
  readonly aerial = makeRT(64 * 32, 32);
  readonly ambient = makeRT(2, 1, { type: FloatType, filter: 'nearest' });
  readonly mesh: Mesh;
  readonly envMaterial: ShaderMaterial;
  readonly skyMaterial: ShaderMaterial;
  envCube: WebGLCubeRenderTarget;

  private readonly tPass: Pass;
  private readonly msPass: Pass;
  private readonly svPass: Pass;
  private readonly apPass: Pass;
  private readonly ambPass: Pass;
  private readonly envScene = new Scene();
  private cubeCamera: CubeCamera;
  /**
   * Small sky-only cube (sky + approximate clouds, no scene geometry) feeding the ambient terms
   * (fog, cloud ambient, exposure). Kept separate from the scene probe so a neon sign next to the
   * camera does not tint the whole sky's fog.
   */
  private readonly skyCube = new WebGLCubeRenderTarget(32, { type: HalfFloatType, generateMipmaps: false, minFilter: LinearFilter });
  private readonly skyCubeCamera = new CubeCamera(0.1, 10, this.skyCube);
  private readonly pmrem: SkyPMREM;
  private pmremReady = false;
  private readonly readback = new Float32Array(8);
  private readbackBusy = false;
  /** last read-back ambient (upper, lower hemisphere average radiance) */
  readonly ambientUpper = [0.1, 0.12, 0.15];
  readonly ambientLower = [0.03, 0.03, 0.03];

  constructor(readonly U: Record<string, IUniform>, envSize: number) {
    const all = (extra: Record<string, IUniform> = {}) => ({ ...U, ...extra });
    this.tPass = new Pass(TRANSMITTANCE_FRAG, all());
    this.msPass = new Pass(MS_FRAG, all());
    this.svPass = new Pass(SKYVIEW_FRAG, all());
    this.apPass = new Pass(AERIAL_FRAG, all());
    U.tTransmittance = { value: this.transmittance.texture };
    U.tMS = { value: this.ms.texture };
    U.tSkyView = { value: this.skyView.texture };
    U.tAerial = { value: this.aerial.texture };
    U.tAmbient = { value: this.ambient.texture };
    for (const p of [this.msPass, this.svPass, this.apPass]) Object.assign(p.uniforms, { tTransmittance: U.tTransmittance, tMS: U.tMS });

    this.envCube = SkySystem.makeEnvCube(envSize);
    this.pmrem = new SkyPMREM(envSize);
    this.ambPass = new Pass(AMBIENT_FRAG, { tEnv: { value: this.skyCube.texture } });

    const mk = (env: boolean) =>
      new ShaderMaterial({
        glslVersion: GLSL3,
        vertexShader: SKY_VERT,
        fragmentShader: SKY_FRAG,
        uniforms: U,
        defines: env ? { ENV_CAPTURE: 1 } : {},
        depthWrite: false,
        depthTest: true,
        depthFunc: LessEqualDepth,
        toneMapped: !env,
        side: DoubleSide, // the triangle may be seen from either side by cube cameras
      });
    this.skyMaterial = mk(false);
    this.envMaterial = mk(true);
    this.mesh = new Mesh(fsTriangle(), this.skyMaterial);
    this.mesh.name = 'AtmosSky';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 1e6; // after opaques: only fills pixels nothing else covered
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = false;
    this.mesh.userData.nextgenNoPrepass = true;
    this.mesh.userData.atmosNoOcclude = true;
    const envMesh = new Mesh(fsTriangle(), this.envMaterial);
    envMesh.frustumCulled = false;
    this.envScene.add(envMesh);
    this.cubeCamera = new CubeCamera(0.2, SkySystem.PROBE_FAR, this.envCube);
  }

  get envTexture(): Texture | null {
    return this.pmremReady ? this.pmrem.target.texture : null;
  }

  private static makeEnvCube(size: number): WebGLCubeRenderTarget {
    return new WebGLCubeRenderTarget(size, { type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter });
  }

  setEnvSize(size: number): void {
    if (this.envCube.width === size) return;
    this.envCube.dispose();
    this.envCube = SkySystem.makeEnvCube(size);
    this.pmrem.setSize(size);
    this.pmremReady = false;
    this.cubeCamera = new CubeCamera(0.2, SkySystem.PROBE_FAR, this.envCube);
  }

  updateBaseLuts(renderer: WebGLRenderer): void {
    this.tPass.render(renderer, this.transmittance);
    this.msPass.render(renderer, this.ms);
  }

  updateViewLuts(renderer: WebGLRenderer): void {
    this.svPass.render(renderer, this.skyView);
    this.apPass.render(renderer, this.aerial);
  }

  /** Capture the sky-only env cube (6 tiny draws), then prefilter + ambient. */
  captureEnvironment(renderer: WebGLRenderer, pmrem: boolean, timer?: { begin(n: string): void; end(): void }): void {
    timer?.begin('envCube');
    this.cubeCamera.update(renderer, this.envScene);
    timer?.end();
    this.finalizeEnvironment(renderer, pmrem, timer);
  }

  /**
   * Render ONE face of a scene probe (the real scene + the env sky variant) at `probe`.
   * Spread the 6 faces over 6 frames, then call finalizeEnvironment().
   */
  captureSceneFace(renderer: WebGLRenderer, scene: Scene, face: number, probe: Vector3, hidden: Object3D[]): void {
    const cc = this.cubeCamera;
    if (face === 0 || cc.coordinateSystem !== renderer.coordinateSystem) {
      if (cc.coordinateSystem !== renderer.coordinateSystem) {
        cc.coordinateSystem = renderer.coordinateSystem;
        cc.updateCoordinateSystem();
      }
      cc.position.copy(probe);
      cc.updateMatrixWorld(true);
    }
    const cam = cc.children[face] as PerspectiveCamera;
    const prevTarget = renderer.getRenderTarget();
    const prevShadow = renderer.shadowMap.autoUpdate;
    const prevAuto = renderer.autoClear;
    const prevBg = scene.background;
    const sunRad = this.U.uSunRadiance.value;
    renderer.shadowMap.autoUpdate = false;
    renderer.autoClear = true;
    scene.background = null;
    this.mesh.material = this.envMaterial;
    for (const o of hidden) o.visible = false;
    const tex = this.envCube.texture;
    const auto = tex.mipmapsAutoUpdate;
    tex.mipmapsAutoUpdate = face === 5;
    renderer.setRenderTarget(this.envCube, face);
    renderer.render(scene, cam);
    tex.mipmapsAutoUpdate = auto;
    for (const o of hidden) o.visible = true;
    this.mesh.material = this.skyMaterial;
    this.U.uSunRadiance.value = sunRad;
    scene.background = prevBg;
    renderer.autoClear = prevAuto;
    renderer.shadowMap.autoUpdate = prevShadow;
    renderer.setRenderTarget(prevTarget);
  }

  /** Ambient probe + prefilter (PMREM) of whatever is in the env cube. */
  finalizeEnvironment(renderer: WebGLRenderer, pmrem: boolean, timer?: { begin(n: string): void; end(): void }): void {
    const prevTarget = renderer.getRenderTarget();
    if (this.skyCubeCamera.coordinateSystem !== renderer.coordinateSystem) {
      this.skyCubeCamera.coordinateSystem = renderer.coordinateSystem;
      this.skyCubeCamera.updateCoordinateSystem();
    }
    this.skyCubeCamera.update(renderer, this.envScene);
    this.ambPass.render(renderer, this.ambient);
    timer?.begin('pmrem');
    if (pmrem) {
      this.pmrem.update(renderer, this.envCube.texture, this.envCube.width);
      this.pmremReady = true;
    }
    timer?.end();
    renderer.setRenderTarget(prevTarget);
    this.requestReadback(renderer);
  }

  private requestReadback(renderer: WebGLRenderer): void {
    if (this.readbackBusy) return;
    this.readbackBusy = true;
    renderer
      .readRenderTargetPixelsAsync(this.ambient, 0, 0, 2, 1, this.readback)
      .then(() => {
        const b = this.readback;
        if (Number.isFinite(b[0])) {
          this.ambientUpper[0] = b[0]; this.ambientUpper[1] = b[1]; this.ambientUpper[2] = b[2];
          this.ambientLower[0] = b[4]; this.ambientLower[1] = b[5]; this.ambientLower[2] = b[6];
        }
      })
      .catch(() => {})
      .finally(() => { this.readbackBusy = false; });
  }

  dispose(): void {
    for (const rt of [this.transmittance, this.ms, this.skyView, this.aerial, this.ambient]) rt.dispose();
    for (const p of [this.tPass, this.msPass, this.svPass, this.apPass, this.ambPass]) p.dispose();
    this.skyCube.dispose();
    this.envCube.dispose();
    this.pmrem.dispose();
    this.skyMaterial.dispose();
    this.envMaterial.dispose();
  }
}
