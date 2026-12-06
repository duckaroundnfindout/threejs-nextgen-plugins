/**
 * Rain: a camera-following, world-anchored volume of instanced streak quads (screen-space width
 * with coverage-preserving alpha so sub-pixel drops never alias), lit by the blurred scene behind
 * them + ambient + the nearest point/spot lights; splash sprites on the top surface found in the
 * rain-occlusion map; the occlusion map itself (orthographic top-down depth, amortised).
 */
import {
  CustomBlending,
  DepthTexture,
  DoubleSide,
  FloatType,
  GLSL3,
  HalfFloatType,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  MeshDepthMaterial,
  NearestFilter,
  OneFactor,
  OneMinusSrcAlphaFactor,
  OrthographicCamera,
  RGBAFormat,
  Scene,
  ShaderMaterial,
  Vector2,
  Vector3,
  Vector4,
  WebGLRenderTarget,
  Float32BufferAttribute,
  type IUniform,
  type Object3D,
  type PointLight,
  type SpotLight,
  type Texture,
} from 'three';
import type { FrameContext } from '@threejs-nextgen/core';
import { Pass } from './pass';

const LINEARIZE = /* glsl */ `
float atmosLinearDepth(float d, float near, float far) {
  float z = d * 2.0 - 1.0;
  return (2.0 * near * far) / (far + near - z * (far - near));
}`;

/** GLSL: rain-occlusion lookups (shared with the wetness material patch). */
export const OCCLUSION_GLSL = /* glsl */ `
uniform sampler2D tOcc;
uniform vec4 uOccRect;     // minX, minZ, 1/extent, enabled
uniform vec3 uOccTop;      // camera Y, near, far-near
uniform vec2 uRainSlant;   // horizontal wind / fall speed (m per m of fall)
float atmosOccHeightAt(vec2 uv) {
  float d = texture(tOcc, uv).r;
  return d >= 0.9999 ? -1e6 : uOccTop.x - (uOccTop.y + d * uOccTop.z);
}
// 1 = open sky above p (gets rain), 0 = covered. Soft, bilinear-PCF over the depth map.
float atmosRainExposure(vec3 p) {
  if (uOccRect.w < 0.5) return 1.0;
  vec2 uv = vec2((p.x - uOccRect.x) * uOccRect.z, 1.0 - (p.z - uOccRect.y) * uOccRect.z);
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
  float h0 = atmosOccHeightAt(uv);
  float dh = clamp(h0 - p.y, 0.0, 25.0);
  vec2 xz = p.xz - uRainSlant * dh;
  uv = vec2((xz.x - uOccRect.x) * uOccRect.z, 1.0 - (xz.y - uOccRect.y) * uOccRect.z);
  vec2 res = vec2(textureSize(tOcc, 0));
  vec2 f = uv * res - 0.5;
  vec2 i = floor(f);
  vec2 w = f - i;
  float e[4];
  for (int k = 0; k < 4; k++) {
    vec2 o = vec2(float(k & 1), float(k >> 1));
    float h = atmosOccHeightAt((i + o + 0.5) / res);
    e[k] = clamp((p.y - h + 0.35) / 0.3, 0.0, 1.0);
  }
  return mix(mix(e[0], e[1], w.x), mix(e[2], e[3], w.x), w.y);
}
`;

export class OcclusionMap {
  extent = 90;
  res: number;
  rt: WebGLRenderTarget;
  readonly cam = new OrthographicCamera(-1, 1, 1, -1, 0.5, 700);
  readonly uniforms: Record<string, IUniform>;
  private readonly center = new Vector2(1e9, 1e9);
  private readonly depthMat = new MeshDepthMaterial();
  private framesSince = 1e9;
  private readonly hidden: Object3D[] = [];
  /** re-render at least every N frames (for moving occluders) */
  interval = 60;
  enabled = true;

  constructor(res: number) {
    this.res = res;
    this.rt = this.make(res);
    this.cam.rotation.set(-Math.PI / 2, 0, 0);
    this.uniforms = {
      tOcc: { value: this.rt.depthTexture },
      uOccRect: { value: new Vector4(0, 0, 1, 0) },
      uOccTop: { value: new Vector3(0, 0.5, 699.5) },
      uRainSlant: { value: new Vector2() },
    };
  }

  private make(res: number): WebGLRenderTarget {
    const depthTexture = new DepthTexture(res, res, FloatType);
    depthTexture.minFilter = depthTexture.magFilter = NearestFilter;
    return new WebGLRenderTarget(res, res, { depthBuffer: true, depthTexture, generateMipmaps: false, type: HalfFloatType });
  }

  setResolution(res: number): void {
    if (res === this.res) return;
    this.res = res;
    this.rt.dispose();
    this.rt = this.make(res);
    this.uniforms.tOcc.value = this.rt.depthTexture;
    this.framesSince = 1e9;
  }

  invalidate(): void { this.framesSince = 1e9; }

  update(ctx: FrameContext, extraHidden: Object3D[]): boolean {
    const p = ctx.cameraPosition;
    const texel = this.extent / this.res;
    const moved = Math.max(Math.abs(p.x - this.center.x), Math.abs(p.z - this.center.y)) > this.extent * 0.15;
    this.framesSince++;
    if (!moved && this.framesSince < this.interval) return false;
    this.framesSince = 0;
    const snap = texel * 4;
    this.center.set(Math.round(p.x / snap) * snap, Math.round(p.z / snap) * snap);
    const half = this.extent / 2;
    const top = Math.max(p.y, 0) + 300;
    const cam = this.cam;
    cam.left = -half; cam.right = half; cam.top = half; cam.bottom = -half;
    cam.near = 0.5; cam.far = 700;
    cam.position.set(this.center.x, top, this.center.y);
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld(true);

    const { renderer, scene } = ctx;
    const hidden = this.hidden;
    hidden.length = 0;
    scene.traverseVisible(this.collectHidden);
    for (const o of extraHidden) hidden.push(o);
    for (const o of hidden) o.visible = false;
    const prevOverride = scene.overrideMaterial;
    const prevBg = scene.background;
    const prevShadowAuto = renderer.shadowMap.autoUpdate;
    const prevTarget = renderer.getRenderTarget();
    scene.overrideMaterial = this.depthMat;
    scene.background = null;
    renderer.shadowMap.autoUpdate = false;
    renderer.setRenderTarget(this.rt);
    renderer.clear(true, true, false);
    renderer.render(scene, cam);
    renderer.setRenderTarget(prevTarget);
    renderer.shadowMap.autoUpdate = prevShadowAuto;
    scene.overrideMaterial = prevOverride;
    scene.background = prevBg;
    for (const o of hidden) o.visible = true;
    hidden.length = 0;

    (this.uniforms.uOccRect.value as Vector4).set(this.center.x - half, this.center.y - half, 1 / this.extent, this.enabled ? 1 : 0);
    (this.uniforms.uOccTop.value as Vector3).set(top, cam.near, cam.far - cam.near);
    return true;
  }

  private readonly collectHidden = (o: Object3D): void => {
    const x = o as Object3D & { isPoints?: boolean; isLine?: boolean; isSprite?: boolean };
    if (o.userData.atmosNoOcclude || x.isPoints || x.isLine || x.isSprite) this.hidden.push(o);
  };

  dispose(): void {
    this.rt.dispose();
    this.depthMat.dispose();
  }
}

const MAX_LIGHTS = 8;

/**
 * A local light Atmos can light rain with, in addition to three's Point/SpotLights. Publish an
 * array of these as `ctx.shared.set('localLights', [...])` (e.g. from a lighting plugin whose
 * lights are not three.js lights), or push them into `rainSystem.extraLights`.
 */
export interface AtmosLocalLight {
  position: Vector3;
  /** linear colour; multiplied by `intensity` (candela-like, as for three's PointLight) */
  color: { r: number; g: number; b: number };
  intensity: number;
  /** range in m, 0 / undefined = infinite (inverse square only) */
  range?: number;
  /** spot: unit direction the light points to + cone half-angle (rad) */
  direction?: Vector3;
  angle?: number;
}

/** Local-light scattering of a falling drop, shared by streaks and splashes (per vertex). */
const DROP_LIGHTS_GLSL = /* glsl */ `
uniform vec4 uLightPos[${MAX_LIGHTS}];   // xyz, w = range (0 = off)
uniform vec4 uLightCol[${MAX_LIGHTS}];   // rgb * intensity, w = spot cos cutoff (-2 = point)
uniform vec3 uLightDir[${MAX_LIGHTS}];
uniform int uNumLights;
uniform float uLightScale;
// Radiance a drop at p scatters towards the camera from the nearby lamps. A drop is a tiny lens:
// most light goes forward (it glints when the lamp is behind it), a little is retro-reflected.
// Normalised to irradiance x phase / 4pi, then softened (hue kept, saturation reduced) so a sodium
// lamp gives warm-tinted rain, not orange dashes.
vec3 dropLocalLight(vec3 p, vec3 vd) {
  vec3 local = vec3(0.0);
  for (int i = 0; i < ${MAX_LIGHTS}; i++) {
    if (i >= uNumLights) break;
    vec3 dl = uLightPos[i].xyz - p;
    float d2 = dot(dl, dl);
    float range = uLightPos[i].w;
    float att = 1.0 / (d2 + 0.6);
    if (range > 0.0) { float x = clamp(1.0 - d2 / (range * range), 0.0, 1.0); att *= x * x; }
    vec3 ld = dl * inversesqrt(max(d2, 1e-4));
    if (uLightCol[i].w > -1.5) att *= smoothstep(uLightCol[i].w, uLightCol[i].w + 0.08, dot(-ld, uLightDir[i]));
    float c = dot(vd, ld);   // 1 = lamp straight behind the drop (backlit)
    float ph = 0.3 + 2.2 * pow(max(c, 0.0), 5.0) + 0.6 * pow(max(-c, 0.0), 12.0);
    local += uLightCol[i].rgb * att * ph;
  }
  local *= 0.45 * uLightScale;
  float l = dot(local, vec3(0.2126, 0.7152, 0.0722));
  return mix(local, vec3(l), 0.45);
}
`;

const RAIN_VERT = /* glsl */ `
${OCCLUSION_GLSL}
${DROP_LIGHTS_GLSL}
in vec4 aSeed;
uniform vec3 uCamPos;
uniform vec3 uBox;
uniform float uTime;
uniform vec3 uVel;
uniform float uStreak;
uniform vec2 uRes;
uniform float uAmount;
uniform float uDropWidth;
uniform float uDefocus;
out vec2 vQuad;
out float vAlpha;
out float vViewZ;
out vec3 vLocal;
void main() {
  vQuad = position.xy;
  if (aSeed.w > uAmount) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); vAlpha = 0.0; return; }
  // drop sizes vary ~2x (and big drops fall faster)
  float sz = 0.6 + 0.8 * fract(aSeed.w * 13.17 + aSeed.x * 3.1);
  vec3 vel = uVel * (0.8 + 0.25 * sz);
  vec3 p = aSeed.xyz * uBox + vel * uTime;
  vec3 rel = mod(p - uCamPos + uBox * 0.5, uBox) - uBox * 0.5;
  vec3 head = uCamPos + rel;
  // motion blur: the streak is where the drop travelled while the shutter was open
  vec3 tail = head - vel * uStreak;
  float dist = length(rel);
  float fade = smoothstep(0.25, 0.9, dist) * (1.0 - smoothstep(uBox.x * 0.36, uBox.x * 0.5, length(rel.xz)));
  fade *= 1.0 - smoothstep(uBox.y * 0.35, uBox.y * 0.5, abs(rel.y));
  fade *= atmosRainExposure(head);
  vec3 vd = normalize(head - uCamPos);
  vLocal = dropLocalLight(head, vd);

  vec4 ch = projectionMatrix * viewMatrix * vec4(head, 1.0);
  vec4 ct = projectionMatrix * viewMatrix * vec4(tail, 1.0);
  if (ch.w < 0.15 || ct.w < 0.15 || fade <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); vAlpha = 0.0; return; }
  vec2 sh = ch.xy / ch.w * 0.5 * uRes;
  vec2 st = ct.xy / ct.w * 0.5 * uRes;
  vec2 dir = st - sh;
  float l = length(dir);
  dir = l > 1e-3 ? dir / l : vec2(0.0, 1.0);
  vec2 perp = vec2(-dir.y, dir.x);
  // physical width in pixels, plus a circle of confusion for drops right in front of the lens
  float wphys = uDropWidth * sz * projectionMatrix[1][1] * 0.5 * uRes.y / ch.w;
  float coc = uDefocus * uRes.y / 900.0 / max(ch.w, 0.15);
  float wpx = max(wphys, 1.0) + coc;
  // coverage: sub-pixel and defocused drops spread the same energy over more pixels -> fainter
  float cover = min(1.0, wphys / wpx);
  // exposure time per pixel: a drop moving L px with diameter d covers a pixel for d / (L + d) of
  // the shutter, so long streaks are fainter (rain is a faint veil, not white scratches)
  float expo = clamp(2.5 * max(wphys, 0.6) / (l + max(wphys, 0.6)), 0.0, 1.0);
  float alpha = fade * pow(cover, 0.45) * mix(0.5, 1.0, expo);
  bool isTail = position.y > 0.5;
  vec2 sp = (isTail ? st + dir * wpx * 0.5 : sh - dir * wpx * 0.5) + perp * position.x * wpx * 0.5;
  vec4 c = isTail ? ct : ch;
  gl_Position = vec4(sp / (0.5 * uRes) * c.w, c.z, c.w);
  vAlpha = alpha;
  vViewZ = c.w;
}`;

const RAIN_FRAG = /* glsl */ `
${LINEARIZE}
uniform sampler2D tDepth;
uniform sampler2D tBlur;
uniform sampler2D tAmbient;
uniform vec2 uRes;
uniform float uNear;
uniform float uFar;
uniform float uOpacity;
uniform vec3 uKeyGround;
uniform vec3 uKeyDir;
uniform vec3 uCamPos;
in vec2 vQuad;
in float vAlpha;
in float vViewZ;
in vec3 vLocal;
out vec4 fragColor;
void main() {
  vec2 suv = gl_FragCoord.xy / uRes;
  float sd = atmosLinearDepth(texture(tDepth, suv).r, uNear, uFar);
  // soft depth test, wider with distance (depth precision and streak thickness grow with z)
  float soft = clamp((sd - vViewZ) / (0.12 + 0.03 * vViewZ), 0.0, 1.0);
  float across = 1.0 - vQuad.x * vQuad.x;
  // brighter head (the drop at shutter close), tapering tail
  float along = smoothstep(0.0, 0.12, vQuad.y) * mix(1.0, 0.45, smoothstep(0.2, 1.0, vQuad.y));
  float a = vAlpha * across * along * soft * uOpacity;
  if (a < 0.002) discard;
  // a drop is a ~160 degree fisheye: it shows mostly the sky / surroundings (ambient), plus a dim,
  // desaturated version of what is behind it, plus lamp glints
  vec3 behind = textureLod(tBlur, suv, 4.0).rgb;
  float lb = dot(behind, vec3(0.2126, 0.7152, 0.0722));
  behind = mix(behind, vec3(lb), 0.6);
  vec3 amb = texture(tAmbient, vec2(0.25, 0.5)).rgb;
  vec3 L = amb * 3.0 + behind * 0.8 + vLocal + uKeyGround * 0.04;
  // mostly additive with a little occlusion of what is behind: thin drops transmit most light
  fragColor = vec4(L * a, a * 0.35);
}`;

const SPLASH_VERT = /* glsl */ `
${OCCLUSION_GLSL}
${DROP_LIGHTS_GLSL}
in vec4 aSeed;
uniform vec3 uCamPos;
uniform float uTime;
uniform float uAmount;
uniform float uRadius;
uniform float uLife;
uniform vec2 uRes;
out vec2 vQuad;
out float vT;
out float vAlpha;
out float vViewZ;
out float vSeed;
out vec3 vLocal;
float h1(float n) { return fract(sin(n) * 43758.5453); }
void main() {
  vQuad = position.xy;
  float cyc = uTime / uLife + aSeed.w * 17.0;
  float k = floor(cyc);
  float t = fract(cyc);
  vT = t;
  vSeed = h1(k * 1.37 + aSeed.x * 91.0);
  vLocal = vec3(0.0);
  if (aSeed.z > uAmount || uOccRect.w < 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); vAlpha = 0.0; return; }
  // random position in a disc around the camera (biased towards the camera)
  float r = uRadius * pow(h1(k * 3.11 + aSeed.x * 47.0), 0.75);
  float a = 6.2831853 * h1(k * 5.77 + aSeed.y * 13.0);
  vec2 xz = uCamPos.xz + vec2(cos(a), sin(a)) * r;
  vec2 uv = vec2((xz.x - uOccRect.x) * uOccRect.z, 1.0 - (xz.y - uOccRect.y) * uOccRect.z);
  float hgt = atmosOccHeightAt(uv);
  if (hgt < -1e5 || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); vAlpha = 0.0; return; }
  // the occlusion map is a point-sampled heightfield: skip texels on a step (kerbs, roof edges),
  // where the splash would float in the air or sink into a wall
  vec2 tx = 1.0 / vec2(textureSize(tOcc, 0));
  float h2 = max(abs(atmosOccHeightAt(uv + vec2(tx.x, 0.0)) - hgt), abs(atmosOccHeightAt(uv + vec2(0.0, tx.y)) - hgt));
  if (h2 > 0.12) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); vAlpha = 0.0; return; }
  vec3 base = vec3(xz.x, hgt + 0.01, xz.y);
  float size = 0.035 + 0.045 * vSeed;
  vec3 toCam = uCamPos - base;
  float dist = length(toCam);
  vec3 vdir = toCam / max(dist, 1e-4);
  // Billboard that stands on the surface when seen from the side and leans back towards the camera
  // when seen from above, so the crown never collapses to a sliver (steep views) or a flat smear
  // (grazing views): up = world up tilted away from the camera by the view elevation.
  vec3 right = normalize(cross(vec3(0.0, 1.0, 0.0), toCam) + vec3(1e-5, 0.0, 0.0));
  vec3 up = normalize(cross(vdir, right));
  up = normalize(mix(vec3(0.0, 1.0, 0.0), up, smoothstep(0.35, 0.95, vdir.y)));
  vec3 wpos = base + right * position.x * size + up * position.y * size * 1.2;
  vec4 c = projectionMatrix * viewMatrix * vec4(wpos, 1.0);
  gl_Position = c;
  vViewZ = c.w;
  // fade with distance, more at grazing angles where far splashes pile up along the horizon
  float elev = abs(vdir.y);
  float far = mix(0.45, 1.0, smoothstep(0.03, 0.25, elev)) * uRadius;
  vAlpha = (1.0 - smoothstep(far * 0.55, far, dist)) * smoothstep(0.5, 1.5, dist);
  vLocal = dropLocalLight(base + vec3(0.0, 0.05, 0.0), -vdir);
}`;

const SPLASH_FRAG = /* glsl */ `
${LINEARIZE}
uniform sampler2D tDepth;
uniform sampler2D tBlur;
uniform sampler2D tAmbient;
uniform vec2 uRes;
uniform float uNear;
uniform float uFar;
uniform float uOpacity;
in vec2 vQuad;
in float vT;
in float vAlpha;
in float vViewZ;
in float vSeed;
in vec3 vLocal;
out vec4 fragColor;
void main() {
  vec2 suv = gl_FragCoord.xy / uRes;
  float sd = atmosLinearDepth(texture(tDepth, suv).r, uNear, uFar);
  float soft = clamp((sd - vViewZ + 0.06) / (0.12 + 0.01 * vViewZ), 0.0, 1.0);
  // crown: droplets thrown out on parabolic arcs + a thin rim at the base
  vec2 q = vec2(vQuad.x, vQuad.y);
  float t = vT;
  float acc = 0.0;
  for (int i = 0; i < 7; i++) {
    float fi = float(i);
    float ang = (fi / 7.0 - 0.5) * 2.4 + (vSeed - 0.5) * 0.4;
    float sp = 0.55 + 0.45 * fract(vSeed * 13.0 + fi * 0.37);
    vec2 pos = vec2(sin(ang) * t * sp, (cos(ang) * 1.9 * t - 2.4 * t * t) * sp);
    float r = 0.07 * (1.0 - t * 0.6);
    acc += smoothstep(r, r * 0.3, length(q - pos));
  }
  float rim = smoothstep(0.08, 0.0, abs(q.y - 0.02)) * smoothstep(t * 0.9 + 0.1, t * 0.5, abs(q.x)) * (1.0 - t);
  float a = clamp(acc + rim * 0.6, 0.0, 1.0) * (1.0 - t * t) * vAlpha * soft * uOpacity * 0.45;
  if (a < 0.003) discard;
  vec3 behind = textureLod(tBlur, suv, 3.0).rgb;
  behind = mix(behind, vec3(dot(behind, vec3(0.2126, 0.7152, 0.0722))), 0.5);
  vec3 amb = texture(tAmbient, vec2(0.25, 0.5)).rgb;
  vec3 L = behind * 0.9 + amb * 2.5 + vLocal * 1.5;
  fragColor = vec4(L * a, a * 0.3);
}`;

const COPY_FRAG = /* glsl */ `
uniform sampler2D tInput;
out vec4 fragColor;
void main() { fragColor = vec4(min(texture(tInput, vUv).rgb, vec3(200.0)), 1.0); }`;

function quadGeometry(count: number, seeds: Float32Array, yRange: [number, number]): InstancedBufferGeometry {
  const g = new InstancedBufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute([-1, yRange[0], 0, 1, yRange[0], 0, 1, yRange[1], 0, -1, yRange[1], 0], 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  g.setAttribute('aSeed', new InstancedBufferAttribute(seeds, 4));
  g.instanceCount = count;
  return g;
}

export class RainSystem {
  readonly occlusion: OcclusionMap;
  readonly scene = new Scene();
  readonly drops: Mesh;
  readonly splashes: Mesh;
  /** fall speed m/s */
  fallSpeed = 8.5;
  /**
   * Camera shutter (exposure time, s): each streak is the path a drop falls while the shutter is
   * open, so streak length = fall speed (+ wind) x shutter, projected. 1/60 s gives ~14 cm streaks;
   * longer shutters give longer, fainter streaks (the same light spread over more pixels).
   */
  shutter = 1 / 60;
  /** @deprecated alias of `shutter` (the minimum exposure time). */
  get streak(): number { return this.shutter; }
  set streak(v: number) { this.shutter = v; }
  /**
   * Streaks also span this fraction of the frame interval (smoothed), so at low or uneven frame
   * rates a drop's streak in one frame joins its streak in the next and rain stays continuous
   * lines instead of strobing dashes; at high frame rates the shutter above dominates. 0 = fixed
   * shutter (old behaviour). Streak length is a time, never a frame count.
   */
  frameBlur = 1;
  private lastTime = -1;
  private frameDt = 1 / 60;
  dropWidth = 0.003;
  opacity = 0.5;
  /** Circle of confusion (px at 1 m, 900 px tall frame) for drops right in front of the lens. */
  defocus = 2.5;
  /** Scale of the lamp glints in rain and splashes (1 = physical-ish). */
  lightScale = 1;
  /** Extra local lights (non-three lights); also read from `ctx.shared.get('localLights')`. */
  readonly extraLights: AtmosLocalLight[] = [];
  splashesEnabled = true;
  readonly box = new Vector3(26, 16, 26);
  private readonly blurRT: WebGLRenderTarget;
  private readonly copy: Pass;
  private readonly dropU: Record<string, IUniform>;
  private readonly splashU: Record<string, IUniform>;
  private readonly lights: Array<PointLight | SpotLight> = [];
  private lightDist = new Float32Array(16);
  private lightOrder = new Int32Array(16);
  private lightScanFrame = -1e9;
  private readonly tmp = new Vector3();
  private readonly tmp2 = new Vector3();

  constructor(private readonly U: Record<string, IUniform>, maxDrops: number, maxSplashes: number, occRes: number) {
    this.occlusion = new OcclusionMap(occRes);
    Object.assign(U, this.occlusion.uniforms);
    this.blurRT = new WebGLRenderTarget(1, 1, { type: HalfFloatType, format: RGBAFormat, generateMipmaps: true, minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter, depthBuffer: false });
    this.copy = new Pass(COPY_FRAG, { tInput: { value: null } });
    const common = {
      tDepth: { value: null }, tBlur: { value: this.blurRT.texture }, tAmbient: U.tAmbient,
      uRes: { value: new Vector2(1, 1) }, uNear: { value: 0.1 }, uFar: { value: 1000 }, uCamPos: { value: new Vector3() },
      uTime: { value: 0 }, uAmount: { value: 0 }, uOpacity: { value: this.opacity },
    };
    const lightU = {
      uLightPos: { value: Array.from({ length: MAX_LIGHTS }, () => new Vector4()) },
      uLightCol: { value: Array.from({ length: MAX_LIGHTS }, () => new Vector4()) },
      uLightDir: { value: Array.from({ length: MAX_LIGHTS }, () => new Vector3()) },
      uNumLights: { value: 0 },
      uLightScale: { value: 1 },
    };
    this.dropU = {
      ...this.occlusion.uniforms, ...common, ...lightU,
      uBox: { value: this.box }, uVel: { value: new Vector3(0, -this.fallSpeed, 0) }, uStreak: { value: this.shutter },
      uDropWidth: { value: this.dropWidth }, uKeyGround: U.uKeyGround, uKeyDir: U.uKeyDir, uDefocus: { value: this.defocus },
    };
    this.splashU = {
      ...this.occlusion.uniforms, ...common, ...lightU, uTime: { value: 0 }, uAmount: { value: 0 },
      uRadius: { value: 16 }, uLife: { value: 0.32 },
    };
    const seeds = new Float32Array(maxDrops * 4);
    for (let i = 0; i < seeds.length; i++) seeds[i] = Math.random();
    // aSeed.w drives "how many drops are active" -> make it a stratified sequence so 30% rain = 30% of drops
    for (let i = 0; i < maxDrops; i++) seeds[i * 4 + 3] = (i + Math.random()) / maxDrops;
    const premul = { blending: CustomBlending, blendSrc: OneFactor, blendDst: OneMinusSrcAlphaFactor, transparent: true, depthTest: false, depthWrite: false, side: DoubleSide };
    this.drops = new Mesh(
      quadGeometry(maxDrops, seeds, [0, 1]),
      new ShaderMaterial({ glslVersion: GLSL3, vertexShader: RAIN_VERT, fragmentShader: RAIN_FRAG, uniforms: this.dropU, ...premul }),
    );
    this.drops.frustumCulled = false;
    const sseeds = new Float32Array(maxSplashes * 4);
    for (let i = 0; i < sseeds.length; i++) sseeds[i] = Math.random();
    for (let i = 0; i < maxSplashes; i++) sseeds[i * 4 + 2] = (i + Math.random()) / maxSplashes;
    this.splashes = new Mesh(
      quadGeometry(maxSplashes, sseeds, [0, 1]),
      new ShaderMaterial({ glslVersion: GLSL3, vertexShader: SPLASH_VERT, fragmentShader: SPLASH_FRAG, uniforms: this.splashU, ...premul }),
    );
    this.splashes.frustumCulled = false;
    this.scene.add(this.drops, this.splashes);
  }

  setCounts(drops: number, splashes: number): void {
    (this.drops.geometry as InstancedBufferGeometry).instanceCount = Math.min(drops, (this.drops.geometry.getAttribute('aSeed') as InstancedBufferAttribute).count);
    (this.splashes.geometry as InstancedBufferGeometry).instanceCount = Math.min(splashes, (this.splashes.geometry.getAttribute('aSeed') as InstancedBufferAttribute).count);
  }

  /** wind in m/s (xz) */
  setWeather(amount: number, windX: number, windZ: number, time: number): void {
    const vel = this.dropU.uVel.value as Vector3;
    vel.set(windX * 0.6, -this.fallSpeed, windZ * 0.6);
    (this.occlusion.uniforms.uRainSlant.value as Vector2).set(vel.x / this.fallSpeed, vel.z / this.fallSpeed);
    this.dropU.uAmount.value = amount;
    const dt = this.lastTime >= 0 ? time - this.lastTime : 0;
    this.lastTime = time;
    if (dt > 0 && dt < 0.25) this.frameDt += (dt - this.frameDt) * 0.15;
    this.dropU.uStreak.value = Math.max(this.shutter, Math.min(this.frameDt * this.frameBlur, 1 / 12));
    this.dropU.uDropWidth.value = this.dropWidth;
    this.dropU.uDefocus.value = this.defocus;
    this.dropU.uLightScale.value = this.lightScale;
    this.dropU.uTime.value = time;
    this.splashU.uAmount.value = this.splashesEnabled ? Math.min(1, amount * 1.3) : 0;
    this.splashU.uTime.value = time;
    this.dropU.uOpacity.value = this.splashU.uOpacity.value = this.opacity;
  }

  private gatherLights(ctx: FrameContext): void {
    if (ctx.frame - this.lightScanFrame > 60) {
      this.lightScanFrame = ctx.frame;
      const found = this.lights;
      found.length = 0;
      ctx.scene.traverseVisible(this.scanLight);
      if (this.lightDist.length < found.length) {
        this.lightDist = new Float32Array(found.length * 2);
        this.lightOrder = new Int32Array(found.length * 2);
      }
    }
    // partial selection of the MAX_LIGHTS nearest (no allocations); indices >= L.length refer to
    // the extra / shared (non-three) lights
    const cam = ctx.cameraPosition;
    const L = this.lights;
    const shared = ctx.shared.get('localLights') as readonly AtmosLocalLight[] | undefined;
    const X = this.extraLights;
    const nx = X.length, ns = Array.isArray(shared) ? shared.length : 0;
    const total = L.length + nx + ns;
    if (this.lightDist.length < total) { this.lightDist = new Float32Array(total * 2); this.lightOrder = new Int32Array(total * 2); }
    const D = this.lightDist, O = this.lightOrder;
    const ext = (i: number): AtmosLocalLight => (i < nx ? X[i] : shared![i - nx]);
    let n = 0;
    for (let i = 0; i < total; i++) {
      const d = i < L.length ? L[i].getWorldPosition(this.tmp).distanceToSquared(cam) : ext(i - L.length).position.distanceToSquared(cam);
      if (n === MAX_LIGHTS && d >= D[n - 1]) continue;
      let j = n < MAX_LIGHTS ? n++ : n - 1;
      while (j > 0 && D[j - 1] > d) { D[j] = D[j - 1]; O[j] = O[j - 1]; j--; }
      D[j] = d; O[j] = i;
    }
    const pos = this.dropU.uLightPos.value as Vector4[];
    const col = this.dropU.uLightCol.value as Vector4[];
    const dir = this.dropU.uLightDir.value as Vector3[];
    for (let i = 0; i < n; i++) {
      if (O[i] >= L.length) {
        const e = ext(O[i] - L.length);
        const I = e.intensity;
        pos[i].set(e.position.x, e.position.y, e.position.z, e.range ?? 0);
        col[i].set(e.color.r * I, e.color.g * I, e.color.b * I, e.direction && e.angle !== undefined ? Math.cos(e.angle) : -2);
        if (e.direction) dir[i].copy(e.direction).normalize();
        continue;
      }
      const l = L[O[i]] as PointLight & SpotLight & { isSpotLight?: boolean };
      l.getWorldPosition(this.tmp);
      pos[i].set(this.tmp.x, this.tmp.y, this.tmp.z, l.distance);
      col[i].set(l.color.r * l.intensity, l.color.g * l.intensity, l.color.b * l.intensity, l.isSpotLight ? Math.cos(l.angle) : -2);
      if (l.isSpotLight) {
        l.target.getWorldPosition(this.tmp2);
        dir[i].copy(this.tmp2).sub(this.tmp).normalize();
      }
    }
    this.dropU.uNumLights.value = n;
  }

  private readonly scanLight = (o: Object3D): void => {
    const l = o as PointLight & { isPointLight?: boolean; isSpotLight?: boolean };
    if ((l.isPointLight || l.isSpotLight) && l.intensity > 0) this.lights.push(l);
  };

  render(ctx: FrameContext, input: Texture, output: WebGLRenderTarget): void {
    if ((this.dropU.uAmount.value as number) <= 0.001) return;
    const { renderer } = ctx;
    const w = Math.max(1, ctx.width >> 1), h = Math.max(1, ctx.height >> 1);
    if (this.blurRT.width !== w || this.blurRT.height !== h) this.blurRT.setSize(w, h);
    this.copy.uniforms.tInput.value = input;
    this.copy.render(renderer, this.blurRT); // mip chain generated by three after rendering
    this.gatherLights(ctx);
    for (const u of [this.dropU, this.splashU]) {
      u.tDepth.value = ctx.depthTexture;
      (u.uRes.value as Vector2).set(ctx.width, ctx.height);
      u.uNear.value = ctx.near;
      u.uFar.value = ctx.far;
      (u.uCamPos.value as Vector3).copy(ctx.cameraPosition);
    }
    this.splashes.visible = this.splashesEnabled;
    const prevAuto = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(output);
    renderer.render(this.scene, ctx.camera);
    renderer.autoClear = prevAuto;
  }

  dispose(): void {
    this.occlusion.dispose();
    this.blurRT.dispose();
    this.copy.dispose();
    this.drops.geometry.dispose();
    (this.drops.material as ShaderMaterial).dispose();
    this.splashes.geometry.dispose();
    (this.splashes.material as ShaderMaterial).dispose();
  }
}

