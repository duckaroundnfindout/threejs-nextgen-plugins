/**
 * Cloud density field (Schneider 2015/2017 "Nubis" style): weather-map coverage, height profile by
 * cloud type, Perlin-Worley base shape eroded by Worley detail. All positions are planet-space km
 * (camera at (0, RG + alt, 0)); `uCamXZ` anchors the field to world space and `uWind` scrolls it.
 */
export const CLOUD_UNIFORMS_GLSL = /* glsl */ `
uniform sampler3D tShape;
uniform sampler3D tDetail;
uniform sampler2D tWeather;
uniform float uCoverage;
uniform float uCloudDensity;   // extinction scale, 1/km at density 1
uniform float uCloudBase;      // km
uniform float uCloudThick;     // km
uniform float uCloudType;      // 0 stratus .. 1 cumulus
uniform vec2 uCamXZ;           // camera world xz in km
uniform vec3 uWind;            // xz = accumulated wind offset (km), y = detail scroll
uniform vec2 uWindDir;
uniform float uCloudsReady;    // 0 until the WASM noise is uploaded
`;

export const CLOUD_GLSL = /* glsl */ `
#define SHAPE_TILE 7.0
#define DETAIL_TILE 0.85

float cloudHeightFrac(vec3 p) { return (length(p) - (RG + uCloudBase)) / uCloudThick; }

// Coverage signal in [0,1] from the weather map + global coverage knob.
float cloudCoverageAt(vec2 xz) {
  vec2 w = xz + uCamXZ + uWind.xz;
  float a = texture(tWeather, w / 61.0).r;
  float b = texture(tWeather, w / 17.0 + 0.37).g;
  float sig = a * 0.6 + b * 0.55 - 0.08;
  return clamp(uCoverage + (sig - 0.5) * 0.9 - 0.04, 0.0, 1.0);
}

float cloudHeightProfile(float hf) {
  float t = uCloudType;
  float top = mix(0.45, 1.0, t);
  float bottom = smoothstep(0.0, mix(0.12, 0.06, t), hf);
  float upper = 1.0 - smoothstep(top * mix(0.35, 0.55, t), top, hf);
  return bottom * upper;
}

// Base shape only (cheap). Returns coverage-remapped density in [0,1].
float cloudBase(vec3 p, float hf, float cov, float lod) {
  vec2 w = p.xz + uCamXZ + uWind.xz + uWindDir * hf * 0.6;
  vec3 q = vec3(w.x, (length(p) - RG) * 1.3, w.y) / SHAPE_TILE;
  vec4 n = textureLod(tShape, q, lod);
  float low = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
  float base = remap(n.r, low - 1.0, 1.0, 0.0, 1.0);
  base *= cloudHeightProfile(hf);
  float c = remap(base, 1.0 - cov, 1.0, 0.0, 1.0) * cov;
  return clamp(c, 0.0, 1.0);
}

float cloudErode(vec3 p, float hf, float base) {
  vec2 w = p.xz + uCamXZ + uWind.xz * 1.6 + uWindDir * hf * 0.6;
  vec3 q = vec3(w.x, (length(p) - RG) * 1.3 - uWind.y, w.y) / DETAIL_TILE;
  vec3 d = textureLod(tDetail, q, 0.0).rgb;
  float hfb = d.r * 0.625 + d.g * 0.25 + d.b * 0.125;
  float m = mix(hfb, 1.0 - hfb, clamp(hf * 6.0, 0.0, 1.0));
  return clamp(remap(base, m * 0.32, 1.0, 0.0, 1.0), 0.0, 1.0);
}
`;
