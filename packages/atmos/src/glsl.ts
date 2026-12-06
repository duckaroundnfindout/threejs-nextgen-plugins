/**
 * Shared GLSL for Atmos. Units inside the atmosphere model are kilometres; planet centre at the
 * origin, camera at (0, groundRadius + altitude, 0), world +Y is "up" everywhere (we ignore the
 * horizontal offset of the camera on the planet: scenes are a few km at most).
 *
 * Atmosphere model + LUT parametrisations follow Hillaire 2020, "A Scalable and Production Ready
 * Sky and Atmosphere Rendering Technique" (EGSR) and its reference implementation
 * (github.com/sebh/UnrealEngineSkyAtmosphere), which in turn uses Bruneton 2017's
 * transmittance mapping.
 */

/** Uniform block used by every pass that evaluates the atmosphere. */
export const ATMO_UNIFORMS_GLSL = /* glsl */ `
uniform vec3 uRayleighS;      // Rayleigh scattering at sea level, 1/km
uniform float uMieS;          // Mie scattering at sea level, 1/km
uniform float uMieE;          // Mie extinction at sea level, 1/km
uniform float uMieH;          // Mie scale height, km
uniform float uMieG;          // Mie anisotropy
uniform vec3 uOzoneA;         // ozone absorption, 1/km
uniform vec3 uGroundAlbedo;
uniform float uCamAltKm;      // camera altitude above ground, km
uniform vec3 uSunDir;         // towards the sun
uniform vec3 uSunE;           // solar illuminance at top of atmosphere (scene units)
uniform vec3 uMoonDir;
uniform vec3 uMoonE;          // lunar illuminance at top of atmosphere (scene units)
`;

export const ATMO_COMMON_GLSL = /* glsl */ `
#ifndef ATMO_COMMON
#define ATMO_COMMON
#ifndef PI
#define PI 3.141592653589793
#endif
#define RG 6360.0
#define RT 6460.0

struct Medium { vec3 scat; vec3 ext; vec3 rayS; float mieS; };

Medium atmoMedium(float h) {
  h = max(h, 0.0);
  float dR = exp(-h / 8.0);
  float dM = exp(-h / uMieH);
  float dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  Medium m;
  m.rayS = uRayleighS * dR;
  m.mieS = uMieS * dM;
  m.scat = m.rayS + vec3(m.mieS);
  m.ext = m.rayS + vec3(uMieE * dM) + uOzoneA * dO;
  return m;
}

// distance to the far intersection with a sphere centred at origin (ray starts inside), -1 if none
float raySphereFar(vec3 ro, vec3 rd, float r) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - r * r;
  float d = b * b - c;
  if (d < 0.0) return -1.0;
  return -b + sqrt(d);
}
// nearest positive intersection, -1 if none
float raySphereNear(vec3 ro, vec3 rd, float r) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - r * r;
  float d = b * b - c;
  if (d < 0.0) return -1.0;
  float s = sqrt(d);
  float t0 = -b - s, t1 = -b + s;
  if (t0 > 0.0) return t0;
  if (t1 > 0.0) return t1;
  return -1.0;
}
float hitGround(vec3 ro, vec3 rd) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - RG * RG;
  float d = b * b - c;
  if (d < 0.0 || b > 0.0) return -1.0;
  float t = -b - sqrt(d);
  return t > 0.0 ? t : -1.0;
}

float rayleighPhase(float c) { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
float hgPhase(float g, float c) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
float csPhase(float g, float c) { // Cornette-Shanks
  float g2 = g * g;
  return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + c * c) / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

// --- transmittance LUT mapping (Bruneton / Hillaire) ---
#define T_LUT_W 256.0
#define T_LUT_H 64.0
float fromUnitToSubUv(float u, float res) { return (u + 0.5 / res) * (res / (res + 1.0)); }
float fromSubUvToUnit(float u, float res) { return (u - 0.5 / res) * (res / (res - 1.0)); }

vec2 transmittanceUv(float r, float mu) {
  float H = sqrt(RT * RT - RG * RG);
  float rho = sqrt(max(0.0, r * r - RG * RG));
  float disc = r * r * (mu * mu - 1.0) + RT * RT;
  float d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  float dmin = RT - r;
  float dmax = rho + H;
  float xmu = (d - dmin) / (dmax - dmin);
  float xr = rho / H;
  return vec2(fromUnitToSubUv(xmu, T_LUT_W), fromUnitToSubUv(xr, T_LUT_H));
}
void transmittanceParams(vec2 uv, out float r, out float mu) {
  float xmu = fromSubUvToUnit(uv.x, T_LUT_W);
  float xr = fromSubUvToUnit(uv.y, T_LUT_H);
  float H = sqrt(RT * RT - RG * RG);
  float rho = H * xr;
  r = sqrt(rho * rho + RG * RG);
  float dmin = RT - r;
  float dmax = rho + H;
  float d = dmin + xmu * (dmax - dmin);
  mu = d == 0.0 ? 1.0 : (H * H - rho * rho - d * d) / (2.0 * r * d);
  mu = clamp(mu, -1.0, 1.0);
}

// --- multiple scattering LUT (32x32): u = mu_s*0.5+0.5, v = altitude ---
#define MS_LUT 32.0
vec2 msUv(float r, float muS) {
  return vec2(fromUnitToSubUv(clamp(muS * 0.5 + 0.5, 0.0, 1.0), MS_LUT),
              fromUnitToSubUv(clamp((r - RG) / (RT - RG), 0.0, 1.0), MS_LUT));
}

// --- sky-view LUT: u = world azimuth, v = non-linear zenith angle around the horizon ---
vec2 skyViewUv(vec3 dir, float r, vec2 res) {
  float vh = sqrt(max(r * r - RG * RG, 0.0));
  float beta = acos(clamp(vh / r, -1.0, 1.0));
  float zha = PI - beta;
  float vza = acos(clamp(dir.y, -1.0, 1.0));
  float v;
  if (vza < zha) {
    float c = vza / zha;
    v = (1.0 - sqrt(max(1.0 - c, 0.0))) * 0.5;
  } else {
    float c = (vza - zha) / beta;
    v = sqrt(clamp(c, 0.0, 1.0)) * 0.5 + 0.5;
  }
  float u = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;
  return vec2(u, fromUnitToSubUv(v, res.y));
}
vec3 skyViewDir(vec2 uv, float r, vec2 res) {
  float v = fromSubUvToUnit(uv.y, res.y);
  float vh = sqrt(max(r * r - RG * RG, 0.0));
  float beta = acos(clamp(vh / r, -1.0, 1.0));
  float zha = PI - beta;
  float vza;
  if (v < 0.5) {
    float c = 1.0 - 2.0 * v;
    vza = zha * (1.0 - c * c);
  } else {
    float c = (v - 0.5) * 2.0;
    vza = zha + beta * c * c;
  }
  float az = (uv.x - 0.5) * 2.0 * PI;
  float s = sin(vza);
  return vec3(s * cos(az), cos(vza), s * sin(az));
}

// --- aerial perspective atlas: AP_AZ x AP_EL per slice, AP_SLICES slices side by side ---
#define AP_AZ 64.0
#define AP_EL 32.0
#define AP_SLICES 32.0
#define AP_MAX_KM 64.0
float apElevFromV(float v) { float x = v * 2.0 - 1.0; return sign(x) * x * x * (0.5 * PI); }
float apVFromElev(float e) { float x = e / (0.5 * PI); return 0.5 + 0.5 * sign(x) * sqrt(abs(x)); }
float apSliceDist(float s) { float x = s / AP_SLICES; return AP_MAX_KM * x * x; }  // slice k -> apSliceDist(k+1)
#endif
`;

/** Lookups that need the LUT samplers declared by the including shader. */
export const ATMO_LOOKUP_GLSL = /* glsl */ `
vec3 atmoTransmittance(sampler2D tLut, float r, float mu) {
  return texture(tLut, transmittanceUv(r, mu)).rgb;
}
vec3 atmoMS(sampler2D msLut, float r, float muS) {
  return texture(msLut, msUv(r, muS)).rgb;
}
// Aerial perspective: rgb = in-scattered radiance, a = transmittance (grey)
vec4 atmoAerial(sampler2D apLut, vec3 dir, float distKm) {
  float az = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;
  float el = asin(clamp(dir.y, -1.0, 1.0));
  float v = apVFromElev(el);
  // slice k holds distance apSliceDist(k + 1); x is the continuous slice coordinate
  float x = sqrt(clamp(distKm / AP_MAX_KM, 0.0, 1.0)) * AP_SLICES;
  float sf = x - 1.0;
  float u = clamp(az, 0.5 / AP_AZ, 1.0 - 0.5 / AP_AZ);
  if (sf < 0.0) {
    vec4 a = texture(apLut, vec2(u / AP_SLICES, v));
    return mix(vec4(0.0, 0.0, 0.0, 1.0), a, x);
  }
  float s0 = floor(sf);
  float s1 = min(s0 + 1.0, AP_SLICES - 1.0);
  vec4 a = texture(apLut, vec2((s0 + u) / AP_SLICES, v));
  vec4 b = texture(apLut, vec2((s1 + u) / AP_SLICES, v));
  return mix(a, b, sf - s0);
}
`;

/** Small hash / noise helpers used across shaders. */
export const NOISE_GLSL = /* glsl */ `
#ifndef ATMO_NOISE
#define ATMO_NOISE
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}
vec3 hash33(vec3 p3) {
  p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yxz + 33.33);
  return fract((p3.xxy + p3.yxx) * p3.zyx);
}
float hash13(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return fract((p3.x + p3.y) * p3.z);
}
float remap(float v, float lo, float hi, float nlo, float nhi) {
  return nlo + (v - lo) / max(hi - lo, 1e-5) * (nhi - nlo);
}
float remap01(float v, float lo, float hi) { return clamp((v - lo) / max(hi - lo, 1e-5), 0.0, 1.0); }
#endif
`;
