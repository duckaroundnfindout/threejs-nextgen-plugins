/**
 * AtmosComposite effect: low-res temporally reprojected volumetric clouds, screen-space light
 * shafts, aerial perspective + height fog composite, night (scotopic) shift, then rain on top.
 * Also owns the cloud-shadow map (rendered in prepare()).
 */
import { HalfFloatType, Matrix4, Vector2, Vector3, type IUniform, type Texture, type WebGLRenderTarget } from 'three';
import type { Effect, FrameContext } from '@threejs-nextgen/core';
import { GLSL_COMMON } from '@threejs-nextgen/core';
import { ATMO_COMMON_GLSL, ATMO_LOOKUP_GLSL, ATMO_UNIFORMS_GLSL, NOISE_GLSL } from './glsl';
import { CLOUD_GLSL, CLOUD_UNIFORMS_GLSL } from './cloudsGlsl';
import { Pass, makeRT } from './pass';
import type { RainSystem } from './rain';

const HEAD = ATMO_UNIFORMS_GLSL + CLOUD_UNIFORMS_GLSL + GLSL_COMMON + ATMO_COMMON_GLSL + NOISE_GLSL;

const CLOUD_MARCH_FRAG = HEAD + /* glsl */ `
uniform sampler2D tTransmittance;
uniform sampler2D tAerial;
uniform sampler2D tAmbient;
uniform sampler2D tDepth;
uniform mat4 uInvViewProj;
uniform vec3 uCamPos;
uniform vec2 uFullRes;
uniform vec2 uJitter;
uniform float uDS;
uniform float uFrame;
uniform int uSteps;
uniform int uLightSteps;
uniform float uNear;
uniform float uFar;
uniform vec3 uKeyDir;
uniform vec3 uKeyE;
uniform vec3 uCityGlow;
uniform float uFlash;
uniform vec3 uFlashPos;   // km, camera-relative planet space
uniform float uMaxDist;
${ATMO_LOOKUP_GLSL}
${CLOUD_GLSL}
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oAux;

float viewDistAt(vec2 uv, vec3 dir) {
  float d = texture(tDepth, uv).r;
  if (d >= 1.0) return 1e9;
  vec3 wp = worldPosFromDepth(uv, d, uInvViewProj);
  return length(wp - uCamPos);
}

void main() {
  vec2 pix = floor(gl_FragCoord.xy) * uDS + uJitter + 0.5;
  vec2 uv = min(pix, uFullRes - 0.5) / uFullRes;
  vec3 farP = worldPosFromDepth(uv, 1.0, uInvViewProj);
  vec3 rd = normalize(farP - uCamPos);

  float r0 = RG + uCamAltKm;
  vec3 ro = vec3(0.0, r0, 0.0);
  float rB = RG + uCloudBase, rT = RG + uCloudBase + uCloudThick;
  float t0, t1;
  if (r0 < rB) {
    if (hitGround(ro, rd) > 0.0) { oColor = vec4(0.0, 0.0, 0.0, 1.0); oAux = vec4(uMaxDist, 0.0, 0.0, 1.0); return; }
    t0 = raySphereFar(ro, rd, rB);
    t1 = raySphereFar(ro, rd, rT);
  } else if (r0 < rT) {
    t0 = 0.0;
    float tb = raySphereNear(ro, rd, rB);
    t1 = tb > 0.0 ? tb : raySphereFar(ro, rd, rT);
  } else {
    t0 = raySphereNear(ro, rd, rT);
    if (t0 < 0.0) { oColor = vec4(0.0, 0.0, 0.0, 1.0); oAux = vec4(uMaxDist, 0.0, 0.0, 1.0); return; }
    float tb = raySphereNear(ro, rd, rB);
    t1 = tb > 0.0 ? tb : raySphereFar(ro, rd, rT);
  }
  if (t0 > uMaxDist || uCloudsReady < 0.5 || uCoverage <= 0.001) { oColor = vec4(0.0, 0.0, 0.0, 1.0); oAux = vec4(max(t0, 0.0), 0.0, 0.0, 1.0); return; }
  t1 = min(t1, t0 + 40.0);
  t1 = min(t1, uMaxDist);

  // geometry early-out: conservative (dilated) test against current depth
  vec2 tx = uDS * 1.5 / uFullRes;
  float g = viewDistAt(uv, rd);
  g = max(g, viewDistAt(uv + vec2(tx.x, tx.y), rd));
  g = max(g, viewDistAt(uv + vec2(-tx.x, tx.y), rd));
  g = max(g, viewDistAt(uv + vec2(tx.x, -tx.y), rd));
  g = max(g, viewDistAt(uv + vec2(-tx.x, -tx.y), rd));
  if (g * 0.001 < t0) { oColor = vec4(0.0, 0.0, 0.0, 1.0); oAux = vec4(t0, 0.0, 0.0, 0.0); return; }
  t1 = min(t1, g * 0.001);

  float len = t1 - t0;
  float horizon = clamp(len / (uCloudThick * 3.0), 0.0, 1.0);
  int steps = int(mix(float(uSteps) * 0.75, float(uSteps) * 1.25, horizon));
  float dt = len / float(steps);
  float jit = ign(gl_FragCoord.xy, uFrame);
  float t = t0 + dt * jit;

  float cosK = dot(rd, uKeyDir);
  // dual-lobe HG: forward silver lining + soft back scatter
  float sigmaE = uCloudDensity * 38.0;   // 1/km at density 1
  vec3 ambTop = texture(tAmbient, vec2(0.25, 0.5)).rgb;
  vec3 ambBot = texture(tAmbient, vec2(0.75, 0.5)).rgb * 0.6 + uCityGlow * 3.0;

  vec3 L = vec3(0.0);
  float T = 1.0;
  float dSum = 0.0, wSum = 0.0;
  float lodBase = 0.0;
  int empty = 0;
  for (int i = 0; i < 192; i++) {
    if (i >= steps || T < 0.01 || t > t1) break;
    vec3 p = ro + rd * t;
    float hf = cloudHeightFrac(p);
    float cov = cloudCoverageAt(p.xz);
    float lod = clamp(log2(max(t, 1.0) / 14.0), 0.0, 3.0);
    float base = cloudBase(p, hf, cov, lod);
    if (base > 0.0) {
#ifdef DETAIL
      float dens = t < 30.0 ? cloudErode(p, hf, base) : base;
#else
      float dens = base;
#endif
      if (dens > 0.003) {
        float sE = dens * sigmaE;
        // light march (cone of increasing steps, shape noise only)
        float od = 0.0;
        float ls = uCloudThick * 0.09;
        vec3 lp = p;
        for (int j = 0; j < 8; j++) {
          if (j >= uLightSteps) break;
          float st = ls * (1.0 + float(j) * 0.9);
          lp += uKeyDir * st;
          float lhf = cloudHeightFrac(lp);
          if (lhf > 1.0 || lhf < 0.0) break;
          od += cloudBase(lp, lhf, cov, lod + 1.0) * st;
        }
        od *= sigmaE;
        float pr = length(p);
        float muK = dot(p / pr, uKeyDir);
        vec3 Ek = uKeyE * atmoTransmittance(tTransmittance, pr, muK) * (hitGround(p, uKeyDir) > 0.0 ? 0.0 : 1.0);
        // multiple-scattering octaves (Wrenninge 2013 / Hillaire 2016)
        float ms = 0.0, a = 1.0, b = 1.0, c = 1.0;
        for (int k = 0; k < 3; k++) {
          float ph = mix(hgPhase(0.8 * c, cosK), hgPhase(-0.25 * c, cosK), 0.45);
          ms += b * ph * exp(-od * a);
          a *= 0.35; b *= 0.55; c *= 0.5;
        }
        // powder (Schneider): dark creases on the side facing the viewer away from the light
        float powder = 1.0 - exp(-od * 2.0 - sE * 0.08);
        ms *= mix(1.0, powder, 0.55 * (0.5 - 0.5 * cosK) + 0.15);
        vec3 amb = mix(ambBot, ambTop, clamp(hf * 1.3, 0.0, 1.0)) * (0.55 + 0.45 * hf) * exp(-dens * 0.6);
        vec3 S = Ek * ms + amb;
        if (uFlash > 0.0) S += vec3(0.8, 0.85, 1.0) * uFlash * 14.0 * exp(-length(p - uFlashPos) * 1.1);
        S *= sE * 0.98;
        float sT = exp(-sE * dt);
        L += T * (S - S * sT) / sE;
        dSum += t * T * (1.0 - sT);
        wSum += T * (1.0 - sT);
        T *= sT;
        empty = 0;
      }
      t += dt;
    } else {
      // empty space: stride faster until we hit cloud again
      empty++;
      t += dt * (empty > 2 ? 1.8 : 1.0);
    }
  }
  float cd = wSum > 1e-4 ? dSum / wSum : t0;
  vec4 ap = atmoAerial(tAerial, rd, cd);
  // horizon fade: distant clouds dissolve in haze instead of ending abruptly
  float fade = 1.0 - smoothstep(uMaxDist * 0.6, uMaxDist, cd);
  T = mix(1.0, T, fade);
  L *= fade;
  oColor = vec4(L * ap.a + ap.rgb * (1.0 - T), T);
  oAux = vec4(cd, 1.0, 0.0, 1.0);
}`;

const CLOUD_RESOLVE_FRAG = /* glsl */ `
uniform sampler2D tCur;
uniform sampler2D tCurAux;
uniform sampler2D tHist;
uniform sampler2D tHistAux;
uniform mat4 uInvViewProj;
uniform mat4 uPrevViewProj;
uniform vec3 uCamPos;
uniform vec3 uWindDeltaM;   // world wind displacement since last frame (m)
uniform vec2 uFullRes;
uniform vec2 uLowRes;
uniform vec2 uJitter;
uniform float uDS;
uniform float uReset;
uniform float uAlpha;
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oAux;

vec3 worldPos(vec2 uv, float d) {
  vec4 c = uInvViewProj * vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
  return c.xyz / c.w;
}

void main() {
  vec2 fp = vUv * uFullRes;
  vec2 lc = (fp - 0.5 - uJitter) / uDS;        // low-res texel space (centre of texel k at k)
  vec2 luv = (lc + 0.5) / uLowRes;
  vec4 cur = texture(tCur, luv);
  vec4 aux = texture(tCurAux, luv);
  ivec2 c0 = ivec2(floor(lc + 0.5));
  ivec2 mx = ivec2(uLowRes) - 1;
  vec4 mn = vec4(1e9), mxv = vec4(-1e9);
  float dmax = 0.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    ivec2 q = clamp(c0 + ivec2(x, y), ivec2(0), mx);
    vec4 s = texelFetch(tCur, q, 0);
    mn = min(mn, s); mxv = max(mxv, s);
    dmax = max(dmax, texelFetch(tCurAux, q, 0).x);
  }
  // distance used for reprojection: cloud distance, km -> m
  vec3 farP = worldPos(vUv, 1.0);
  vec3 rd = normalize(farP - uCamPos);
  vec3 wp = uCamPos + rd * aux.x * 1000.0 - uWindDeltaM;
  vec4 pc = uPrevViewProj * vec4(wp, 1.0);
  vec2 puv = pc.xy / pc.w * 0.5 + 0.5;
  float a = uAlpha;
  if (uReset > 0.5 || pc.w <= 0.0 || any(lessThan(puv, vec2(0.0))) || any(greaterThan(puv, vec2(1.0)))) a = 1.0;
  vec4 hist = texture(tHist, puv);
  // loosen the box slightly so converged sub-pixel detail survives
  vec4 ext = (mxv - mn) * 0.15;
  hist = clamp(hist, mn - ext, mxv + ext);
  // pixel whose own sample was marched this frame trusts it more
  vec2 sub = fract(lc + 0.5) - 0.5;
  float exact = 1.0 - smoothstep(0.0, 0.35, length(sub));
  a = max(a, mix(a, 0.35, exact));
  oColor = mix(hist, cur, a);
  oAux = vec4(mix(texture(tHistAux, puv).x, aux.x, max(a, 0.5)), aux.y, 0.0, 1.0);
}`;

const SHAFTS_FRAG = GLSL_COMMON + /* glsl */ `
uniform sampler2D tDepth;
uniform sampler2D tClouds;
uniform vec2 uLightUv;
uniform float uLightOn;
uniform int uSamples;
uniform float uFrame;
uniform float uNear;
uniform float uFar;
uniform float uFogSigma;     // fog extinction at the camera (1/m)
uniform float uFogSkyDist;
out vec4 fragColor;
float linZ(float d) { float z = d * 2.0 - 1.0; return (2.0 * uNear * uFar) / (uFar + uNear - z * (uFar - uNear)); }
// Screen-space epipolar shadowing of the fog's key-light in-scattering.
// The sun ray leaving the fog at view depth s, projected on screen, runs from this pixel (f = 0)
// to the light (f = 1); at fraction f it is at view depth s / (1 - f). An occluder seen at fraction
// f with depth zs therefore blocks every fog point with s <= zs (1 - f). So the shadowed part of the
// view ray is [0, S*], S* = max over the march of zs (1 - f): far geometry does not carve dark
// ghosts into the fog in front of nearer objects, and a building in front of the sun shadows the
// fog before it. The shadowed fraction is weighted by fog transmittance (dense fog: near shafts
// matter most). Clouds on the way to the light dim it by their transmittance.
void main() {
  if (uLightOn <= 0.0) { fragColor = vec4(1.0, 6e4, 0.0, 1.0); return; }
  float d0 = texture(tDepth, vUv).r;
  float zp = d0 >= 1.0 ? uFogSkyDist : min(linZ(d0), uFogSkyDist);
  vec2 delta = uLightUv - vUv;
  float dl = length(delta);
  float maxLen = 0.75;
  vec2 stepv = delta * min(1.0, maxLen / max(dl, 1e-4)) / float(uSamples);
  float jit = ign(gl_FragCoord.xy, uFrame);
  vec2 uv = vUv + stepv * jit;
  float fstep = length(stepv) / max(dl, 1e-4);
  float f = fstep * jit;
  float S = 0.0, cAcc = 0.0, cW = 0.0;
  for (int i = 0; i < 64; i++) {
    if (i >= uSamples) break;
    if (all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)))) {
      float d = texture(tDepth, uv).r;
      if (d >= 1.0) { cAcc += texture(tClouds, uv).a; cW += 1.0; }
      else S = max(S, linZ(d) * (1.0 - min(f, 1.0)));
    }
    uv += stepv;
    f += fstep;
  }
  // the part of the epipolar line the march did not reach (light far away on screen) holds the fog
  // nearest the camera: assume what is at the light's own pixel continues to there
  float fEnd = min(f - fstep * jit, 1.0);
  vec2 lu = clamp(uLightUv, vec2(0.0), vec2(1.0));
  if (fEnd < 1.0 && lu == uLightUv) {
    float d = texture(tDepth, lu).r;
    if (d < 1.0) S = max(S, linZ(d) * (1.0 - fEnd));
  }
  float sg = max(uFogSigma, 1e-6);
  float frac = (1.0 - exp(-sg * min(S, zp))) / max(1.0 - exp(-sg * zp), 1e-6);
  float vis = (1.0 - clamp(frac, 0.0, 1.0)) * (cW > 0.0 ? cAcc / cW : 1.0);
  // fades to 1 as the light leaves the screen so off-screen lights never darken the fog
  fragColor = vec4(mix(1.0, vis, uLightOn), zp, 0.0, 1.0);
}`;

const COMPOSITE_FRAG = HEAD + /* glsl */ `
uniform sampler2D tInput;
uniform sampler2D tDepth;
uniform sampler2D tClouds;
uniform sampler2D tCloudAux;
uniform sampler2D tShafts;
uniform sampler2D tAerial;
uniform sampler2D tAmbient;
uniform sampler2D tCloudShadow;
uniform mat4 uInvViewProj;
uniform vec3 uCamPos;
uniform float uCloudsOn;
uniform float uAerialOn;
uniform float uAerialScale;
uniform float uFogOn;
uniform float uFogDensity;
uniform float uFogHeight;
uniform float uFogFalloff;
uniform float uFogSkyDist;
uniform vec3 uKeyDir;
uniform vec3 uKeyGround;      // key light colour at ground (after atmosphere)
uniform float uShaftsOn;
uniform float uShaftStrength;
uniform float uNear;
uniform float uFar;
uniform vec3 uCityGlow;
uniform float uNightShift;
uniform float uExposure;
uniform float uFlash;
${ATMO_LOOKUP_GLSL}
out vec4 fragColor;

// optical depth of exponential height fog along a ray (analytic)
float fogOD(float y0, float dy, float dist) {
  float k = uFogFalloff;
  float h0 = max(y0 - uFogHeight, -50.0);
  float base = uFogDensity * exp(-k * h0);
  // clamped: a high camera looking far down would overflow exp(-x) to inf, and inf * 0 is NaN
  float x = max(k * dy * dist, -40.0);
  float f = abs(x) > 1e-4 ? (1.0 - exp(-x)) / x : 1.0 - 0.5 * x;
  return base * dist * f;
}

void main() {
  vec3 col = texture(tInput, vUv).rgb;
  float d = texture(tDepth, vUv).r;
  bool sky = d >= 1.0;
  vec3 wp = worldPosFromDepth(vUv, sky ? 1.0 : d, uInvViewProj);
  vec3 rel = wp - uCamPos;
  float dist = length(rel);
  vec3 dir = rel / max(dist, 1e-5);

  if (!sky && uAerialOn > 0.5) {
    vec4 ap = atmoAerial(tAerial, dir, dist * 0.001 * uAerialScale);
    col = col * ap.a + ap.rgb;
  }
  if (uCloudsOn > 0.5) {
    vec4 cl = texture(tClouds, vUv);
    float cd = texture(tCloudAux, vUv).x * 1000.0;
    if (sky || cd < dist) col = col * cl.a + cl.rgb;
  }
  float fogT = 1.0;
  if (uFogOn > 0.5) {
    float fd = sky ? uFogSkyDist : dist;
    float od = fogOD(uCamPos.y, dir.y, fd);
    fogT = exp(-od);
    vec3 ambU = texture(tAmbient, vec2(0.25, 0.5)).rgb;
    vec3 ambL = texture(tAmbient, vec2(0.75, 0.5)).rgb;
    float shadow = texture(tCloudShadow, vec2(0.5)).r;
    float c = dot(dir, uKeyDir);
    float ph = mix(hgPhase(0.65, c), hgPhase(0.1, c), 0.5) * 4.0 * PI;
    // light shafts = the fog's key-light in-scattering modulated by screen-space light visibility
    // (occluders carve dark shafts; nothing is added where the light is unoccluded)
    float vis = 1.0;
    if (uShaftsOn > 0.5) {
      // depth-aware (bilateral) 3x3 upsample of the quarter-res, jittered shaft buffer: hides the
      // IGN noise and keeps the lit fog behind a silhouette from bleeding onto the silhouette
      vec2 ts = 1.0 / vec2(textureSize(tShafts, 0));
      float zc = sky ? uFogSkyDist : min(linearizeDepth(d, uNear, uFar), uFogSkyDist);
      vec2 base = (floor(vUv / ts) + 0.5) * ts;
      float sv = 0.0, sw = 0.0;
      for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        vec2 tuv = base + vec2(float(i), float(j)) * ts;
        vec2 sh = texture(tShafts, tuv).rg;
        vec2 o = (tuv - vUv) / ts;
        float w = exp(-dot(o, o) * 0.6) * exp(-abs(sh.y - zc) / max(zc, 1e-3) * 12.0) + 1e-5;
        sv += sh.x * w; sw += w;
      }
      vis = mix(1.0, sv / sw, uShaftStrength);
    }
    vec3 fogL = (ambU * 0.8 + ambL * 0.35) + uKeyGround * shadow * ph * 0.25 * vis + uCityGlow * 0.35 + uFlash * 0.15;
    col = col * fogT + fogL * (1.0 - fogT);
  }
  // scotopic (rod) vision: dim regions lose saturation and shift blue (Purkinje)
  if (uNightShift > 0.0) {
    float l = dot(col, vec3(0.2126, 0.7152, 0.0722)) * uExposure;
    float w = uNightShift * (1.0 - smoothstep(0.004, 0.12, l));
    col = mix(col, vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))) * vec3(0.72, 0.88, 1.3), w);
  }
  fragColor = vec4(col, 1.0);
}`;

const CLOUD_SHADOW_FRAG = HEAD + CLOUD_GLSL + /* glsl */ `
uniform vec3 uKeyDir;
uniform float uExtentKm;
out vec4 fragColor;
void main() {
  if (uCloudsReady < 0.5 || uCoverage <= 0.001) { fragColor = vec4(1.0); return; }
  vec2 xz = (vUv - 0.5) * uExtentKm;
  vec3 L = uKeyDir;
  L.y = max(L.y, 0.08);
  L = normalize(L);
  float tb = uCloudBase / L.y, tt = (uCloudBase + uCloudThick) / L.y;
  const int N = 10;
  float dt = (tt - tb) / float(N);
  float od = 0.0;
  for (int i = 0; i < N; i++) {
    float t = tb + (float(i) + 0.5) * dt;
    vec3 p = vec3(xz.x, RG + uCamAltKm, xz.y) + L * t;
    p.y = RG + (p.y - RG);
    float hf = cloudHeightFrac(p);
    float cov = cloudCoverageAt(p.xz);
    // the shadow map skips the detail volume: approximate its average erosion so shadows are not
    // fatter than the visible (eroded) clouds
    od += clamp(remap(cloudBase(p, hf, cov, 1.0), 0.16, 1.0, 0.0, 1.0), 0.0, 1.0) * dt;
  }
  float T = exp(-od * uCloudDensity * 38.0 * 0.3);
  fragColor = vec4(mix(0.12, 1.0, T), 0.0, 0.0, 1.0);
}`;

export interface CompositeSettings {
  clouds: boolean;
  aerial: boolean;
  fog: boolean;
  shafts: boolean;
  rain: boolean;
  nightShift: number;
}

const BAYER4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

export class AtmosComposite implements Effect {
  readonly name = 'atmos.composite';
  enabled = true;
  readonly settings: CompositeSettings = { clouds: true, aerial: true, fog: true, shafts: true, rain: true, nightShift: 0.7 };

  downscale = 4;
  steps = 48;
  lightSteps = 4;
  shaftSamples = 32;
  /** 0..1: how strongly occluders carve shafts into the fog's sun/moon in-scattering. */
  shaftStrength = 0.85;
  cloudShadowExtentKm = 12;
  /** timings, for HUD */
  readonly stats = { lowRes: '0x0' };

  readonly cloudShadow = makeRT(128, 128);
  private march: WebGLRenderTarget;
  private hist: [WebGLRenderTarget, WebGLRenderTarget];
  private shaftsRT: WebGLRenderTarget;
  private histIdx = 0;
  private reset = true;
  private fullW = 1;
  private fullH = 1;
  private readonly marchPass: Pass;
  private readonly resolvePass: Pass;
  private readonly shaftsPass: Pass;
  private readonly compositePass: Pass;
  private readonly shadowPass: Pass;
  private readonly tmpV = new Vector3();
  private readonly prevWind = new Vector2();
  private detail = true;

  constructor(private readonly U: Record<string, IUniform>, private readonly rain: RainSystem | null) {
    this.march = makeRT(1, 1, { count: 2, filter: 'linear' });
    this.hist = [makeRT(1, 1, { count: 2 }), makeRT(1, 1, { count: 2 })];
    this.shaftsRT = makeRT(1, 1, { type: HalfFloatType, filter: 'nearest' });
    const all = (extra: Record<string, IUniform>) => ({ ...U, ...extra });
    this.marchPass = new Pass(
      CLOUD_MARCH_FRAG,
      all({
        tDepth: { value: null }, uInvViewProj: { value: new Matrix4() }, uCamPos: { value: new Vector3() },
        uFullRes: { value: new Vector2(1, 1) }, uJitter: { value: new Vector2() }, uDS: { value: 4 }, uFrame: { value: 0 },
        uSteps: { value: 48 }, uLightSteps: { value: 4 }, uNear: { value: 0.1 }, uFar: { value: 1000 }, uMaxDist: { value: 60 },
      }),
      { DETAIL: 1 },
    );
    this.resolvePass = new Pass(CLOUD_RESOLVE_FRAG, {
      tCur: { value: null }, tCurAux: { value: null }, tHist: { value: null }, tHistAux: { value: null },
      uInvViewProj: { value: new Matrix4() }, uPrevViewProj: { value: new Matrix4() }, uCamPos: { value: new Vector3() },
      uWindDeltaM: { value: new Vector3() }, uFullRes: { value: new Vector2() }, uLowRes: { value: new Vector2() },
      uJitter: { value: new Vector2() }, uDS: { value: 4 }, uReset: { value: 1 }, uAlpha: { value: 0.12 },
    });
    this.shaftsPass = new Pass(SHAFTS_FRAG, {
      tDepth: { value: null }, tClouds: { value: null }, uLightUv: { value: new Vector2() }, uLightOn: { value: 0 },
      uSamples: { value: 32 }, uFrame: { value: 0 }, uNear: { value: 0.1 }, uFar: { value: 1000 },
      uFogSigma: { value: 0.001 }, uFogSkyDist: U.uFogSkyDist,
    });
    this.compositePass = new Pass(
      COMPOSITE_FRAG,
      all({
        tInput: { value: null }, tDepth: { value: null }, tClouds: { value: null }, tCloudAux: { value: null }, tShafts: { value: null },
        tCloudShadow: { value: this.cloudShadow.texture },
        uInvViewProj: { value: new Matrix4() }, uCamPos: { value: new Vector3() },
        uCloudsOn: { value: 1 }, uAerialOn: { value: 1 }, uAerialScale: { value: 1 }, uFogOn: { value: 1 },
        uShaftsOn: { value: 1 }, uShaftStrength: { value: 0.85 }, uNightShift: { value: 0.7 }, uNear: { value: 0.1 }, uFar: { value: 1000 },
      }),
    );
    this.shadowPass = new Pass(CLOUD_SHADOW_FRAG, all({ uExtentKm: { value: 12 } }));
    U.tCloudShadow = { value: this.cloudShadow.texture };
  }

  setDetail(on: boolean): void {
    if (on === this.detail) return;
    this.detail = on;
    this.marchPass.material.defines = on ? { DETAIL: 1 } : {};
    this.marchPass.material.needsUpdate = true;
  }

  setSize(w: number, h: number): void {
    this.fullW = w;
    this.fullH = h;
    const ds = this.downscale;
    this.march.setSize(Math.ceil(w / ds), Math.ceil(h / ds));
    const hw = Math.ceil(w / 2), hh = Math.ceil(h / 2);
    this.hist[0].setSize(hw, hh);
    this.hist[1].setSize(hw, hh);
    this.shaftsRT.setSize(Math.ceil(w / 4), Math.ceil(h / 4));
    this.stats.lowRes = `${Math.ceil(w / ds)}x${Math.ceil(h / ds)}`;
    this.reset = true;
  }

  setDownscale(ds: number): void {
    if (ds === this.downscale) return;
    this.downscale = ds;
    this.setSize(this.fullW, this.fullH);
  }

  invalidateHistory(): void { this.reset = true; }

  /** Cloud shadow map for the key light (world-space, centred on the camera). */
  renderCloudShadow(ctx: FrameContext): void {
    this.shadowPass.uniforms.uExtentKm.value = this.cloudShadowExtentKm;
    this.shadowPass.render(ctx.renderer, this.cloudShadow);
  }

  get cloudsTexture(): Texture { return this.hist[this.histIdx].textures[0]; }

  render(ctx: FrameContext, input: Texture, output: WebGLRenderTarget): void {
    const { renderer } = ctx;
    const U = this.U;
    const s = this.settings;
    const cloudsOn = s.clouds && (U.uCoverage.value as number) > 0.001;
    const ds = this.downscale;

    if (cloudsOn) {
      // 1. march at 1/ds resolution with a rotating sub-pixel offset
      const jIdx = ds === 4 ? BAYER4[ctx.frame % 16] : ctx.frame % (ds * ds);
      const jx = ds === 4 ? jIdx % 4 : jIdx % ds;
      const jy = ds === 4 ? (jIdx / 4) | 0 : (jIdx / ds) | 0;
      const mu = this.marchPass.uniforms;
      mu.tDepth.value = ctx.depthTexture;
      (mu.uInvViewProj.value as Matrix4).copy(ctx.invViewProjection);
      (mu.uCamPos.value as Vector3).copy(ctx.cameraPosition);
      (mu.uFullRes.value as Vector2).set(ctx.width, ctx.height);
      (mu.uJitter.value as Vector2).set(jx, jy);
      mu.uDS.value = ds;
      mu.uFrame.value = ctx.frame;
      mu.uSteps.value = this.steps;
      mu.uLightSteps.value = this.lightSteps;
      mu.uNear.value = ctx.near;
      mu.uFar.value = ctx.far;
      this.marchPass.render(renderer, this.march);

      // 2. temporal resolve into half-res history
      const prev = this.hist[this.histIdx];
      const next = this.hist[1 - this.histIdx];
      const ru = this.resolvePass.uniforms;
      ru.tCur.value = this.march.textures[0];
      ru.tCurAux.value = this.march.textures[1];
      ru.tHist.value = prev.textures[0];
      ru.tHistAux.value = prev.textures[1];
      (ru.uInvViewProj.value as Matrix4).copy(ctx.invViewProjection);
      (ru.uPrevViewProj.value as Matrix4).copy(ctx.prevViewProjection);
      (ru.uCamPos.value as Vector3).copy(ctx.cameraPosition);
      const wind = U.uWind.value as Vector3;
      (ru.uWindDeltaM.value as Vector3).set((wind.x - this.prevWind.x) * 1000, 0, (wind.z - this.prevWind.y) * 1000);
      this.prevWind.set(wind.x, wind.z);
      (ru.uFullRes.value as Vector2).set(ctx.width, ctx.height);
      (ru.uLowRes.value as Vector2).set(this.march.width, this.march.height);
      (ru.uJitter.value as Vector2).set(jx, jy);
      ru.uDS.value = ds;
      ru.uReset.value = this.reset ? 1 : 0;
      ru.uAlpha.value = ds <= 2 ? 0.2 : 0.1;
      this.resolvePass.render(renderer, next);
      this.histIdx = 1 - this.histIdx;
      this.reset = false;
    } else {
      this.reset = true;
    }
    const clouds = this.hist[this.histIdx];

    // 3. light shafts (screen-space radial, quarter res)
    const keyDir = U.uKeyDir.value as Vector3;
    let shaftsOn = s.shafts && this.shaftSamples > 0;
    if (shaftsOn) {
      const p = this.tmpV.copy(keyDir).multiplyScalar(1e4).add(ctx.cameraPosition).applyMatrix4(ctx.viewProjection);
      const v = this.tmpV.copy(keyDir).transformDirection(ctx.view);
      const facing = -v.z; // >0 when light is in front of the camera
      const su = this.shaftsPass.uniforms;
      const lu = (p.x * 0.5 + 0.5), lv = (p.y * 0.5 + 0.5);
      // fade out as the light leaves the screen / goes behind
      const off = Math.max(0, Math.max(Math.abs(lu - 0.5), Math.abs(lv - 0.5)) - 0.5);
      const on = facing > 0 ? Math.max(0, Math.min(1, facing * 3)) * Math.max(0, 1 - off * 2.5) : 0;
      su.uLightOn.value = on;
      shaftsOn = on > 0.001;
      (su.uLightUv.value as Vector2).set(lu, lv);
      su.tDepth.value = ctx.depthTexture;
      su.tClouds.value = clouds.textures[0];
      su.uSamples.value = this.shaftSamples;
      su.uFrame.value = ctx.frame;
      su.uNear.value = ctx.near;
      su.uFar.value = ctx.far;
      const k = U.uFogFalloff.value as number;
      su.uFogSigma.value = (U.uFogDensity.value as number) * Math.exp(-k * Math.max(ctx.cameraPosition.y - (U.uFogHeight.value as number), -50));
      if (shaftsOn) this.shaftsPass.render(renderer, this.shaftsRT);
    }

    // 4. composite
    const cu = this.compositePass.uniforms;
    cu.tInput.value = input;
    cu.tDepth.value = ctx.depthTexture;
    cu.tClouds.value = clouds.textures[0];
    cu.tCloudAux.value = clouds.textures[1];
    cu.tShafts.value = this.shaftsRT.texture;
    (cu.uInvViewProj.value as Matrix4).copy(ctx.invViewProjection);
    (cu.uCamPos.value as Vector3).copy(ctx.cameraPosition);
    cu.uCloudsOn.value = cloudsOn ? 1 : 0;
    cu.uAerialOn.value = s.aerial ? 1 : 0;
    cu.uFogOn.value = s.fog ? 1 : 0;
    cu.uShaftsOn.value = shaftsOn ? 1 : 0;
    cu.uShaftStrength.value = this.shaftStrength;
    cu.uNear.value = ctx.near;
    cu.uFar.value = ctx.far;
    cu.uNightShift.value = s.nightShift;
    this.compositePass.render(renderer, output);

    // 5. rain streaks + splashes, drawn over the fogged image with a manual soft depth test
    if (s.rain && this.rain) this.rain.render(ctx, input, output);
  }

  dispose(): void {
    this.march.dispose();
    this.hist.forEach((t) => t.dispose());
    this.shaftsRT.dispose();
    this.cloudShadow.dispose();
    for (const p of [this.marchPass, this.resolvePass, this.shaftsPass, this.compositePass, this.shadowPass]) p.dispose();
  }
}

