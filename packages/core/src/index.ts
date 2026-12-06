/**
 * @threejs-nextgen/core
 *
 * A deliberately small HDR render pipeline that every plugin composes through:
 *
 *   [depth prepass]* -> effect.prepare() -> scene (HDR, depth) -> effect.render() chain -> tonemap -> canvas
 *
 *   * only when an enabled effect asks for it (`needsDepthPrepass`).
 *
 * Optional temporal hooks (all off unless an effect opts in, e.g. @threejs-nextgen/lens):
 *   - `Effect.getJitter()` offsets the camera projection by a sub-pixel amount for the whole frame
 *     (prepass, main pass, every effect); unjittered matrices are in `ctx.*NoJitter`.
 *   - `Effect.upscaler` makes the post chain switch from internal to output resolution after it.
 *   - `pipeline.outputLut` applies a display-referred 3D LUT after tone mapping.
 *
 * Effects never own the frame; they receive a {@link FrameContext} and read/write targets
 * handed to them. That is what lets Strata, Lumina, Atmos and Horde be toggled independently.
 */
import {
  BufferGeometry,
  Camera,
  Color,
  Data3DTexture,
  DepthTexture,
  DoubleSide,
  Float32BufferAttribute,
  FloatType,
  FrontSide,
  GLSL3,
  HalfFloatType,
  LinearFilter,
  Matrix4,
  Mesh,
  MeshDepthMaterial,
  NearestFilter,
  NoBlending,
  NoToneMapping,
  RGBFormat,
  UnsignedInt101111Type,
  OrthographicCamera,
  PerspectiveCamera,
  RGBAFormat,
  RawShaderMaterial,
  Scene,
  Texture,
  UnsignedByteType,
  Vector2,
  Vector3,
  WebGLRenderTarget,
  WebGLRenderer,
} from 'three';
import type { Material, Object3D } from 'three';
import { FullscreenPass } from './fullscreen';
import { VelocityBuffer } from './velocity';
import { QualityGovernor, type AutoQualityOptions, type QualityScalable, type QualityTier } from './quality';

// ---------------------------------------------------------------------------------------------
// Frame context + effect interface
// ---------------------------------------------------------------------------------------------

export interface FrameContext {
  renderer: WebGLRenderer;
  scene: Scene;
  camera: PerspectiveCamera;
  /** Internal render resolution in pixels (drawing buffer size x renderScale). */
  width: number;
  height: number;
  /** Seconds since pipeline creation / since previous frame. */
  time: number;
  delta: number;
  /** Monotonic frame counter (use for temporal jitter / amortisation schedules). */
  frame: number;

  /**
   * Scene depth. During `prepare()` this is the *prepass* depth (if a prepass ran, else last
   * frame's depth). During `render()` it is the depth of the main scene pass of this frame.
   * Standard perspective depth in [0,1], NOT reversed, NOT logarithmic.
   */
  depthTexture: DepthTexture;
  /** True when `depthTexture` was rendered this frame (prepass or main pass). */
  depthIsCurrent: boolean;

  /**
   * Thin G-buffer written by the main forward pass itself (no extra geometry pass), present
   * when the pipeline was created with `gbuffer: true` (default). In `prepare()` these hold the
   * PREVIOUS frame; in `render()` the current frame.
   *   normalTexture  RGBA16F  xyz = view-space normal (0,0,0 = "no normal": unlit / custom shader,
   *                           fall back to viewNormalFromDepth), a = perceptual roughness
   *   albedoTexture  RGBA8    rgb = base colour (linear), a = metalness
   * Sky / background pixels contain the clear colour: always test depth >= 1.0 first.
   */
  normalTexture: Texture | null;
  albedoTexture: Texture | null;

  near: number;
  far: number;
  view: Matrix4;
  /**
   * The projection the frame was actually rasterised with. When an effect requests sub-pixel
   * jitter (see {@link Effect.getJitter}, e.g. Lens TAA) this INCLUDES the jitter, so
   * `invProjection` / `invViewProjection` reconstruct positions from the depth buffer exactly and
   * `prevViewProjection` (previous frame's jittered VP) reprojects screen-space histories exactly.
   * Without a jittering effect these are identical to the `...NoJitter` variants.
   */
  projection: Matrix4;
  invProjection: Matrix4;
  /** camera.matrixWorld */
  invView: Matrix4;
  viewProjection: Matrix4;
  invViewProjection: Matrix4;
  /** Previous frame's view-projection (jittered like `viewProjection`), for temporal reprojection. */
  prevViewProjection: Matrix4;
  cameraPosition: Vector3;

  /** Sub-pixel projection jitter applied this frame, in internal-resolution pixels ((0,0) = none). */
  jitter: Vector2;
  /** Camera projection / view-projection without jitter (current and previous frame). */
  projectionNoJitter: Matrix4;
  viewProjectionNoJitter: Matrix4;
  prevViewProjectionNoJitter: Matrix4;
  /** Output (canvas drawing buffer) resolution. Equals width/height when renderScale is 1. */
  outputWidth: number;
  outputHeight: number;
  /** Main scene pass HDR colour of this frame (before any post effect). Valid during render(). */
  sceneColor: Texture;

  /**
   * Shared per-pixel motion vectors (see `VelocityBuffer` in velocity.ts for the full contract),
   * internal resolution, RGBA16F, nearest:
   *   xy = currentUv - previousUv (both unjittered, uv units), z = previous-frame linear view depth,
   *   w  = 1 where object motion was rasterised (0 = camera motion only).
   * Present when any enabled effect sets `needsVelocity` (else null). During `render()` it is this
   * frame's; during `prepare()` it is the PREVIOUS frame's (`velocityIsCurrent` false).
   */
  velocityTexture: Texture | null;
  velocityIsCurrent: boolean;

  /**
   * Blackboard for cross-plugin data. Plugins publish well-known keys so others can consume
   * them without importing each other. Reserved keys:
   *   'sunDirection'  Vector3  unit vector pointing TOWARDS the sun/moon (world space)
   *   'sunColor'      Color    linear radiance scale of the key light
   *   'skyColor'      Color    average sky radiance (cheap ambient fallback)
   *   'wetness'       number   0..1 global surface wetness
   */
  shared: Map<string, unknown>;
}

export interface Effect {
  readonly name: string;
  enabled: boolean;
  /** Ask the pipeline for a depth-only prepass so `prepare()` can use current-frame depth. */
  needsDepthPrepass?: boolean;
  /**
   * Ask the pipeline for the shared velocity buffer (`ctx.velocityTexture`), built after the main
   * pass. Any effect may request it; it is built once per frame however many ask.
   */
  needsVelocity?: boolean;
  /** Called when the internal resolution changes. */
  setSize?(width: number, height: number): void;
  /** Runs before the main scene render (update volumes, shadow masks, uniforms on materials...). */
  prepare?(ctx: FrameContext): void;
  /**
   * Post stage. Read `input` (linear HDR scene colour), write the full result into `output`.
   * If omitted the effect is prepare-only and does not take part in the post chain.
   */
  render?(ctx: FrameContext, input: Texture, output: WebGLRenderTarget): void;
  /**
   * Optional: request a sub-pixel projection jitter for this frame. Called once per frame, before
   * the depth prepass and `prepare()`, with unjittered matrices in `ctx`. Write the offset in
   * internal-resolution pixels into `out` and return true. The first enabled effect that returns
   * true wins. The camera's projection is restored at the end of `pipeline.render()`.
   */
  getJitter?(ctx: FrameContext, out: Vector2): boolean;
  /**
   * Optional (QualityScalable): called with the pipeline's quality tier whenever it is set
   * (`pipeline.setQualityTier`, `pipeline.autoQuality`). See quality.ts.
   */
  setQualityTier?(tier: QualityTier): void;
  /**
   * Optional: this effect is an upscaler. Its `render()` receives an `output` target at OUTPUT
   * (canvas) resolution, and every later post effect runs at output resolution: for those,
   * `ctx.width/height` (and `setSize`) describe the colour chain, while depth / G-buffer textures
   * stay at internal resolution (sample them by uv).
   */
  readonly upscaler?: boolean;
  dispose(): void;
}

export { FullscreenPass, type FullscreenPassOptions } from './fullscreen';
export { VelocityBuffer, type VelocityProvider, type VelocityStats } from './velocity';
export {
  QUALITY_TIERS,
  QualityGovernor,
  detectGpuTier,
  tierRenderScale,
  type QualityTier,
  type QualityScalable,
  type GpuTierInfo,
  type AutoQualityOptions,
  type QualityGovernorStats,
} from './quality';
export { GpuFrameTimer } from './gputimer';
export { SlowGpuEffect, type SlowGpuOptions } from './debug';

// ---------------------------------------------------------------------------------------------
// Shared GLSL
// ---------------------------------------------------------------------------------------------

/**
 * Common GLSL helpers. Paste into a fragment shader with `${GLSL_COMMON}`.
 * All functions are pure (take what they need as parameters).
 */
export const GLSL_COMMON = /* glsl */ `
#ifndef NEXTGEN_COMMON
#define NEXTGEN_COMMON
#define PI 3.141592653589793
#define TAU 6.283185307179586

// Perspective depth-buffer value [0,1] -> positive linear view-space distance along -Z.
float linearizeDepth(float d, float near, float far) {
  float z = d * 2.0 - 1.0;
  return (2.0 * near * far) / (far + near - z * (far - near));
}
// View-space position (camera looks down -Z) from uv + depth-buffer value.
vec3 viewPosFromDepth(vec2 uv, float d, mat4 invProjection) {
  vec4 clip = vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
  vec4 v = invProjection * clip;
  return v.xyz / v.w;
}
vec3 worldPosFromDepth(vec2 uv, float d, mat4 invViewProjection) {
  vec4 clip = vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
  vec4 w = invViewProjection * clip;
  return w.xyz / w.w;
}
// View-space normal reconstructed from depth, picking the smaller derivative on each axis
// so silhouettes do not smear. texel = 1.0 / resolution.
vec3 viewNormalFromDepth(sampler2D depthTex, vec2 uv, vec2 texel, mat4 invProjection) {
  float dc = texture(depthTex, uv).x;
  vec3 pc = viewPosFromDepth(uv, dc, invProjection);
  vec2 uvl = uv - vec2(texel.x, 0.0), uvr = uv + vec2(texel.x, 0.0);
  vec2 uvd = uv - vec2(0.0, texel.y), uvu = uv + vec2(0.0, texel.y);
  vec3 pl = viewPosFromDepth(uvl, texture(depthTex, uvl).x, invProjection);
  vec3 pr = viewPosFromDepth(uvr, texture(depthTex, uvr).x, invProjection);
  vec3 pd = viewPosFromDepth(uvd, texture(depthTex, uvd).x, invProjection);
  vec3 pu = viewPosFromDepth(uvu, texture(depthTex, uvu).x, invProjection);
  vec3 dx = abs(pr.z - pc.z) < abs(pc.z - pl.z) ? pr - pc : pc - pl;
  vec3 dy = abs(pu.z - pc.z) < abs(pc.z - pd.z) ? pu - pc : pc - pd;
  return normalize(cross(dx, dy));
}
// Interleaved gradient noise (Jimenez). Great with temporal accumulation: offset by frame.
float ign(vec2 pixel, float frame) {
  pixel += 5.588238 * mod(frame, 64.0);
  return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}
float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec2 octEncode(vec3 n) {
  n /= (abs(n.x) + abs(n.y) + abs(n.z));
  vec2 o = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return o * 0.5 + 0.5;
}
vec3 octDecode(vec2 e) {
  e = e * 2.0 - 1.0;
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  float t = max(-n.z, 0.0);
  n.xy += vec2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
  return normalize(n);
}
#endif
`;

// ---------------------------------------------------------------------------------------------
// Output (tone map + sRGB) pass
// ---------------------------------------------------------------------------------------------

export type ToneMapping = 'aces' | 'agx' | 'neutral' | 'none';
const TONEMAP_ID: Record<ToneMapping, number> = { none: 0, aces: 1, agx: 2, neutral: 3 };

const OUTPUT_FRAG = /* glsl */ `
uniform sampler2D tInput;
uniform float uExposure;
uniform int uToneMapping;
uniform float uDither;
uniform float uVignette;
#ifdef USE_LUT
uniform highp sampler3D tLut;
uniform float uLutIntensity;
uniform float uLutSize;
#endif
out vec4 fragColor;

vec3 aces(vec3 x) {
  // Stephen Hill's fitted ACES (RRT+ODT)
  const mat3 inM = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
  const mat3 outM = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
  x = inM * x;
  vec3 a = x * (x + 0.0245786) - 0.000090537;
  vec3 b = x * (0.983729 * x + 0.4329510) + 0.238081;
  return clamp(outM * (a / b), 0.0, 1.0);
}
vec3 agx(vec3 c) {
  const mat3 inM = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                        0.0784335999999992, 0.878468636469772, 0.0784336,
                        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  const mat3 outM = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                         -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                         -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  c = inM * c;
  c = clamp((log2(max(c, 1e-10)) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 c2 = c * c, c4 = c2 * c2;
  c = 15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - 0.00232;
  c = outM * c;
  return pow(clamp(c, 0.0, 1.0), vec3(2.2)); // back to linear; sRGB OETF applied below
}
vec3 neutral(vec3 c) {
  // Khronos PBR Neutral
  float x = min(c.r, min(c.g, c.b));
  float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  c -= offset;
  float peak = max(c.r, max(c.g, c.b));
  const float startCompression = 0.8 - 0.04;
  if (peak < startCompression) return c;
  float d = 1.0 - startCompression;
  float newPeak = 1.0 - d * d / (peak + d - startCompression);
  c *= newPeak / peak;
  float g = 1.0 - 1.0 / (0.15 * (peak - newPeak) + 1.0);
  return mix(c, vec3(newPeak), g);
}
vec3 srgbOETF(vec3 c) {
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
void main() {
  vec3 c = max(texture(tInput, vUv).rgb, 0.0) * uExposure;
  vec2 q = vUv - 0.5;
  c *= mix(1.0, smoothstep(0.85, 0.2, dot(q, q) * 1.6), uVignette);
  if (uToneMapping == 1) c = aces(c);
  else if (uToneMapping == 2) c = agx(c);
  else if (uToneMapping == 3) c = neutral(c);
  c = srgbOETF(clamp(c, 0.0, 1.0));
#ifdef USE_LUT
  // display-referred grading LUT (sRGB in, sRGB out), applied after tone mapping
  vec3 lc = c * ((uLutSize - 1.0) / uLutSize) + 0.5 / uLutSize;
  c = mix(c, texture(tLut, lc).rgb, uLutIntensity);
#endif
  // triangular-ish dither kills banding in dark gradients (night scenes!)
  float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  c += (n - 0.5) * uDither / 255.0;
  fragColor = vec4(c, 1.0);
}`;

// ---------------------------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------------------------

/**
 * G-buffer outputs for custom ShaderMaterials (GLSL3). Built-in three materials are patched
 * automatically by the pipeline; a custom opaque shader that wants to receive GI / reflections
 * should paste this into its fragment shader and write both outputs:
 *   gNormalRoughness = vec4(viewNormal, roughness);  gAlbedoMetal = vec4(albedo, metalness);
 * Unlit / emissive shaders should write vec4(0,0,0,1) and vec4(0).
 * Blended (transparent) shaders should write vec4(0) to both so they leave the G-buffer intact.
 */
export const GBUFFER_FRAG_DECL = /* glsl */ `
layout(location = 1) out highp vec4 gNormalRoughness;
layout(location = 2) out highp vec4 gAlbedoMetal;
`;

const GBUFFER_WRITE_OPAQUE = /* glsl */ `
#if defined( STANDARD )
  gNormalRoughness = vec4( normalize( normal ), roughnessFactor );
  gAlbedoMetal = vec4( diffuseColor.rgb, metalnessFactor );
#elif defined( LAMBERT ) || defined( PHONG ) || defined( TOON )
  gNormalRoughness = vec4( normalize( normal ), 1.0 );
  gAlbedoMetal = vec4( diffuseColor.rgb, 0.0 );
#else
  gNormalRoughness = vec4( 0.0, 0.0, 0.0, 1.0 );
  gAlbedoMetal = vec4( 0.0 );
#endif
`;
const GBUFFER_WRITE_BLENDED = /* glsl */ `
  gNormalRoughness = vec4( 0.0 );
  gAlbedoMetal = vec4( 0.0 );
`;

const patchedMaterials = new WeakSet<Material>();

/**
 * Make a built-in three material (Standard/Physical/Lambert/Phong/Toon/Basic) write the thin
 * G-buffer. Idempotent. Chains with any existing `onBeforeCompile`. The pipeline calls this
 * for every mesh material it sees; call it yourself only if you assign `onBeforeCompile`
 * AFTER the material was first rendered through the pipeline.
 */
export function patchMaterialForGBuffer(material: Material): void {
  if (patchedMaterials.has(material)) return;
  patchedMaterials.add(material);
  const m = material as Material & { isShaderMaterial?: boolean; isRawShaderMaterial?: boolean };
  if (m.isShaderMaterial || m.isRawShaderMaterial) return; // custom shaders opt in via GBUFFER_FRAG_DECL
  const prevCompile = material.onBeforeCompile;
  const prevKey = material.customProgramCacheKey;
  material.onBeforeCompile = function (shader, renderer) {
    prevCompile.call(this, shader, renderer);
    const fs = shader.fragmentShader;
    if (fs.includes('gNormalRoughness')) return;
    const write = this.transparent ? GBUFFER_WRITE_BLENDED : GBUFFER_WRITE_OPAQUE;
    // Every shader drawn into the MRT scene target must write all outputs (lines, points and
    // sprites included), so append to the very end of main() rather than relying on a chunk.
    const end = fs.lastIndexOf('}');
    const mainAt = fs.indexOf('void main()');
    if (end < 0 || mainAt < 0) return;
    shader.fragmentShader = fs.slice(0, mainAt) + GBUFFER_FRAG_DECL + fs.slice(mainAt, end) + write + fs.slice(end);
  };
  material.customProgramCacheKey = function () {
    return prevKey.call(this) + '|ngG' + (this.transparent ? 't' : 'o');
  };
  material.needsUpdate = true;
}

export interface PipelineOptions {
  /** Write the thin G-buffer (view normal + roughness, albedo + metalness) from the main pass. Default true. */
  gbuffer?: boolean;
  /** Internal resolution multiplier (0.25..2). Lower = faster. Default 1. */
  renderScale?: number;
  /** MSAA samples for the main scene pass. Default 0 (effects usually prefer temporal AA). */
  samples?: number;
  toneMapping?: ToneMapping;
  exposure?: number;
  /**
   * If set, the pipeline adapts `renderScale` every frame to hold this frame rate
   * (dynamic resolution). E.g. 120. Leave undefined to disable.
   */
  targetFps?: number;
  minRenderScale?: number;
  maxRenderScale?: number;
}

/**
 * Per-object override for the depth prepass. Objects that deform vertices in a custom shader
 * (GPU skinning via textures, wind, ...) should set `object.userData.nextgenDepthMaterial`
 * (or three's `object.customDepthMaterial`) so their prepass depth matches their shaded depth.
 * Set `object.userData.nextgenNoPrepass = true` to skip an object entirely.
 */
export class NextGenPipeline {
  readonly renderer: WebGLRenderer;
  readonly effects: Effect[] = [];
  readonly shared = new Map<string, unknown>();

  renderScale: number;
  toneMapping: ToneMapping;
  exposure: number;
  dither = 1;
  vignette = 0;
  /**
   * Optional display-referred 3D LUT (sRGB-encoded input -> sRGB output, e.g. a Data3DTexture
   * loaded from a .cube), applied after tone mapping. null = off.
   */
  outputLut: Data3DTexture | null = null;
  outputLutIntensity = 1;
  targetFps: number | undefined;
  minRenderScale: number;
  maxRenderScale: number;
  /** When false the pipeline is bypassed entirely: plain `renderer.render(scene, camera)`. */
  enabled = true;
  /**
   * Shared motion vectors, built after the main pass when an enabled effect sets `needsVelocity`.
   * Settings: `velocity.objectMotion` (draw moving objects; false = camera motion only).
   */
  readonly velocity = new VelocityBuffer();

  /** Milliseconds, exponentially smoothed CPU frame time as seen by the pipeline. */
  frameTimeMs = 16.7;
  /** The automatic quality governor, when `autoQuality()` was called. */
  qualityGovernor: QualityGovernor | null = null;

  private readonly samples: number;
  private readonly gbuffer: boolean;
  private sceneTarget: WebGLRenderTarget;
  private prepassTarget: WebGLRenderTarget | null = null;
  private pingPong: [WebGLRenderTarget, WebGLRenderTarget] | null = null;
  /** Output-resolution ping-pong, only allocated once an upscaler effect runs at renderScale != 1. */
  private pingPongOut: [WebGLRenderTarget, WebGLRenderTarget] | null = null;
  private outWidth = 0;
  private outHeight = 0;
  private readonly effectSizes = new WeakMap<Effect, number>();
  private readonly savedProjection = new Matrix4();
  private readonly savedProjectionInverse = new Matrix4();
  private lutOn = false;
  private readonly outputPass: FullscreenPass;
  private readonly depthMaterials: [MeshDepthMaterial, MeshDepthMaterial];
  private readonly ctx: FrameContext;
  private readonly size = new Vector2();
  private width = 0;
  private height = 0;
  private startTime = performance.now();
  private lastTime = performance.now();
  private frame = 0;
  private hasPrevViewProjection = false;
  private readonly swapped: Array<[Mesh, Material | Material[]]> = [];
  private readonly hidden: Object3D[] = [];
  private readonly active: Effect[] = [];
  private readonly post: Effect[] = [];
  private readonly scalables = new Set<QualityScalable>();
  private tier: QualityTier = 'high';
  private tierSet = false;
  private hdr: 'rgba16f' | 'rg11b10f' = 'rgba16f';

  constructor(renderer: WebGLRenderer, options: PipelineOptions = {}) {
    if (!renderer.capabilities.isWebGL2) throw new Error('@threejs-nextgen requires WebGL2');
    this.renderer = renderer;
    this.renderScale = options.renderScale ?? 1;
    this.samples = options.samples ?? 0;
    this.gbuffer = options.gbuffer ?? true;
    this.toneMapping = options.toneMapping ?? 'agx';
    this.exposure = options.exposure ?? 1;
    this.targetFps = options.targetFps;
    this.minRenderScale = options.minRenderScale ?? 0.5;
    this.maxRenderScale = options.maxRenderScale ?? 1;

    this.sceneTarget = this.makeSceneTarget(1, 1, this.samples);
    this.outputPass = new FullscreenPass({
      fragmentShader: OUTPUT_FRAG,
      uniforms: {
        tInput: { value: null },
        uExposure: { value: 1 },
        uToneMapping: { value: 0 },
        uDither: { value: 1 },
        uVignette: { value: 0 },
        tLut: { value: null },
        uLutIntensity: { value: 1 },
        uLutSize: { value: 32 },
      },
    });
    const front = new MeshDepthMaterial({ side: FrontSide });
    const both = new MeshDepthMaterial({ side: DoubleSide });
    front.colorWrite = both.colorWrite = false;
    this.depthMaterials = [front, both];

    this.ctx = {
      renderer,
      scene: null as unknown as Scene,
      camera: null as unknown as PerspectiveCamera,
      width: 1,
      height: 1,
      time: 0,
      delta: 0,
      frame: 0,
      depthTexture: this.sceneTarget.depthTexture as DepthTexture,
      depthIsCurrent: false,
      normalTexture: this.gbuffer ? this.sceneTarget.textures[1] : null,
      albedoTexture: this.gbuffer ? this.sceneTarget.textures[2] : null,
      near: 0.1,
      far: 1000,
      view: new Matrix4(),
      projection: new Matrix4(),
      invProjection: new Matrix4(),
      invView: new Matrix4(),
      viewProjection: new Matrix4(),
      invViewProjection: new Matrix4(),
      prevViewProjection: new Matrix4(),
      cameraPosition: new Vector3(),
      jitter: new Vector2(),
      projectionNoJitter: new Matrix4(),
      viewProjectionNoJitter: new Matrix4(),
      prevViewProjectionNoJitter: new Matrix4(),
      outputWidth: 1,
      outputHeight: 1,
      sceneColor: this.sceneTarget.texture,
      velocityTexture: null,
      velocityIsCurrent: false,
      shared: this.shared,
    };
  }

  addEffect<T extends Effect>(effect: T): T {
    this.effects.push(effect);
    if (this.tierSet) effect.setQualityTier?.(this.tier);
    if (this.width > 0) {
      effect.setSize?.(this.width, this.height);
      this.effectSizes.set(effect, this.width * 65536 + this.height);
    }
    return effect;
  }

  removeEffect(effect: Effect): void {
    const i = this.effects.indexOf(effect);
    if (i >= 0) this.effects.splice(i, 1);
    this.effectSizes.delete(effect);
  }

  // -- quality tiers ---------------------------------------------------------------------------

  /**
   * Hold `targetFps` automatically (see quality.ts): detects the GPU tier at startup, then drives
   * `renderScale` and steps the quality tier of every QualityScalable (effects implementing
   * `setQualityTier`, plus objects passed to `registerScalable`). Replaces `targetFps`.
   * Call again to change options; `qualityGovernor.dispose()` (or `autoQuality(false)`) stops it.
   */
  autoQuality(options: AutoQualityOptions | false = {}): QualityGovernor | null {
    this.qualityGovernor?.dispose();
    this.qualityGovernor = options === false ? null : new QualityGovernor(this, options);
    return this.qualityGovernor;
  }

  /** Add a non-effect QualityScalable (e.g. a Horde instance). Applies the current tier if set. */
  registerScalable(s: QualityScalable): void {
    this.scalables.add(s);
    if (this.tierSet) s.setQualityTier(this.tier);
  }

  unregisterScalable(s: QualityScalable): void {
    this.scalables.delete(s);
  }

  get qualityTier(): QualityTier { return this.tier; }

  /**
   * Apply a tier to the pipeline itself and every scalable. Core's own tier behaviour:
   * 'potato' stores HDR colour (scene + post chain) as R11G11B10F (half the bandwidth of RGBA16F,
   * no alpha); other tiers RGBA16F.
   */
  setQualityTier(tier: QualityTier): void {
    this.tier = tier;
    this.tierSet = true;
    this.hdrFormat = tier === 'potato' && this.renderer.extensions.has('EXT_color_buffer_float') ? 'rg11b10f' : 'rgba16f';
    for (const e of this.effects) e.setQualityTier?.(tier);
    for (const s of this.scalables) s.setQualityTier(tier);
  }

  /** True when an enabled upscaler effect (e.g. Lens) is installed. */
  hasUpscaler(): boolean {
    for (const e of this.effects) if (e.enabled && e.upscaler) return true;
    return false;
  }

  /**
   * HDR colour storage of the scene target and the post-chain ping-pong targets. 'rg11b10f'
   * (R11G11B10F, 32 bpp, no alpha) halves their bandwidth; 'rgba16f' (default) keeps alpha.
   */
  get hdrFormat(): 'rgba16f' | 'rg11b10f' { return this.hdr; }
  set hdrFormat(f: 'rgba16f' | 'rg11b10f') {
    if (f === this.hdr) return;
    this.hdr = f;
    const apply = (t: Texture) => {
      t.type = f === 'rg11b10f' ? UnsignedInt101111Type : HalfFloatType;
      t.format = f === 'rg11b10f' ? RGBFormat : RGBAFormat;
    };
    // reallocate: dispose releases the GL objects, three recreates them with the new format
    apply(this.sceneTarget.texture);
    this.sceneTarget.dispose();
    for (const t of [...(this.pingPong ?? []), ...(this.pingPongOut ?? [])]) {
      apply(t.texture);
      t.dispose();
    }
  }

  getEffect<T extends Effect>(name: string): T | undefined {
    return this.effects.find((e) => e.name === name) as T | undefined;
  }

  /** Current internal resolution. */
  getSize(target = new Vector2()): Vector2 {
    return target.set(this.width, this.height);
  }

  render(scene: Scene, camera: PerspectiveCamera): void {
    const renderer = this.renderer;
    const gov = this.qualityGovernor;
    gov?.beginFrame();
    const now = performance.now();
    const deltaMs = Math.min(now - this.lastTime, 250);
    this.lastTime = now;
    this.frameTimeMs += (deltaMs - this.frameTimeMs) * 0.1;
    this.adaptResolution();

    if (!this.enabled) {
      renderer.setRenderTarget(null);
      renderer.render(scene, camera);
      gov?.endFrame();
      return;
    }

    this.syncSize();

    scene.updateMatrixWorld();
    if (camera.parent === null) camera.updateMatrixWorld();

    const ctx = this.ctx;
    ctx.scene = scene;
    ctx.camera = camera;
    ctx.width = this.width;
    ctx.height = this.height;
    ctx.time = (now - this.startTime) / 1000;
    ctx.delta = deltaMs / 1000;
    ctx.frame = this.frame;
    ctx.outputWidth = this.outWidth;
    ctx.outputHeight = this.outHeight;
    ctx.sceneColor = this.sceneTarget.texture;
    ctx.near = camera.near;
    ctx.far = camera.far;
    ctx.view.copy(camera.matrixWorldInverse);
    ctx.invView.copy(camera.matrixWorld);
    ctx.cameraPosition.setFromMatrixPosition(camera.matrixWorld);
    if (this.hasPrevViewProjection) {
      ctx.prevViewProjection.copy(ctx.viewProjection);
      ctx.prevViewProjectionNoJitter.copy(ctx.viewProjectionNoJitter);
    }
    ctx.projectionNoJitter.copy(camera.projectionMatrix);
    ctx.viewProjectionNoJitter.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    // unjittered values first, so getJitter() sees a consistent context
    ctx.projection.copy(camera.projectionMatrix);
    ctx.invProjection.copy(camera.projectionMatrixInverse);
    ctx.viewProjection.copy(ctx.viewProjectionNoJitter);

    // sub-pixel jitter (TAA / temporal upscaling): offset the projection for this frame only
    ctx.jitter.set(0, 0);
    let jittered = false;
    for (const e of this.effects) {
      if (e.enabled && e.getJitter && e.getJitter(ctx, ctx.jitter)) {
        jittered = ctx.jitter.x !== 0 || ctx.jitter.y !== 0;
        break;
      }
    }
    if (jittered) {
      this.savedProjection.copy(camera.projectionMatrix);
      this.savedProjectionInverse.copy(camera.projectionMatrixInverse);
      const m = camera.projectionMatrix.elements;
      const ox = (2 * ctx.jitter.x) / this.width, oy = (2 * ctx.jitter.y) / this.height;
      if ((camera as unknown as { isOrthographicCamera?: boolean }).isOrthographicCamera) {
        m[12] += ox;
        m[13] += oy;
      } else {
        // clip.w = -z_view, so subtracting from the z column shifts NDC by +o
        m[8] -= ox;
        m[9] -= oy;
      }
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
      ctx.projection.copy(camera.projectionMatrix);
      ctx.invProjection.copy(camera.projectionMatrixInverse);
      ctx.viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    }
    if (!this.hasPrevViewProjection) {
      ctx.prevViewProjection.copy(ctx.viewProjection);
      ctx.prevViewProjectionNoJitter.copy(ctx.viewProjectionNoJitter);
    }
    this.hasPrevViewProjection = true;
    ctx.invViewProjection.copy(ctx.viewProjection).invert();

    const active = this.active;
    active.length = 0;
    let needsPrepass = false, needsVelocity = false;
    for (const e of this.effects) {
      if (!e.enabled) continue;
      active.push(e);
      if (e.needsDepthPrepass) needsPrepass = true;
      if (e.needsVelocity) needsVelocity = true;
    }
    this.resizeEffects();
    ctx.velocityTexture = needsVelocity && this.velocity.valid ? this.velocity.texture : null;
    ctx.velocityIsCurrent = false;

    const prevToneMapping = renderer.toneMapping;
    const prevAutoClear = renderer.autoClear;
    renderer.toneMapping = NoToneMapping;
    renderer.autoClear = true;

    if (this.gbuffer) scene.traverseVisible(patchVisit);

    // 1. optional depth prepass
    if (needsPrepass) {
      this.renderDepthPrepass(scene, camera);
      ctx.depthTexture = this.prepassTarget!.depthTexture as DepthTexture;
      ctx.depthIsCurrent = true;
    } else {
      ctx.depthTexture = this.sceneTarget.depthTexture as DepthTexture;
      ctx.depthIsCurrent = false;
    }

    // 2. prepare hooks
    for (const e of active) e.prepare?.(ctx);

    // 3. main scene pass (linear HDR)
    renderer.setRenderTarget(this.sceneTarget);
    renderer.render(scene, camera);
    ctx.depthTexture = this.sceneTarget.depthTexture as DepthTexture;
    ctx.depthIsCurrent = true;

    // 3b. shared motion vectors (camera still jittered, depth = main pass)
    if (needsVelocity) {
      ctx.velocityTexture = this.velocity.render(ctx);
      ctx.velocityIsCurrent = true;
    } else {
      this.velocity.valid = false;
    }

    // 4. post chain
    let input: Texture = this.sceneTarget.texture;
    const post = this.post;
    post.length = 0;
    for (const e of active) if (e.render) post.push(e);
    if (post.length > 0) {
      let pp = this.ensurePingPong();
      let i = 0;
      let upscaled = false;
      for (const e of post) {
        if (e.upscaler && !upscaled) {
          upscaled = true;
          // the upscaler and everything after it write output-resolution targets
          if (this.outWidth !== this.width || this.outHeight !== this.height) {
            pp = this.ensurePingPongOut();
            i = 0;
          }
          e.render!(ctx, input, pp[i]);
          input = pp[i].texture;
          i = 1 - i;
          ctx.width = this.outWidth;
          ctx.height = this.outHeight;
          continue;
        }
        const out = pp[i];
        e.render!(ctx, input, out);
        input = out.texture;
        i = 1 - i;
      }
      ctx.width = this.width;
      ctx.height = this.height;
    }

    // 5. output
    const u = this.outputPass.uniforms;
    u.tInput.value = input;
    u.uExposure.value = this.exposure;
    u.uToneMapping.value = TONEMAP_ID[this.toneMapping];
    u.uDither.value = this.dither;
    u.uVignette.value = this.vignette;
    const lutOn = this.outputLut !== null;
    if (lutOn !== this.lutOn) {
      this.lutOn = lutOn;
      if (lutOn) this.outputPass.material.defines.USE_LUT = '';
      else delete this.outputPass.material.defines.USE_LUT;
      this.outputPass.material.needsUpdate = true;
    }
    if (this.outputLut) {
      u.tLut.value = this.outputLut;
      u.uLutIntensity.value = this.outputLutIntensity;
      u.uLutSize.value = this.outputLut.image.width;
    }
    this.outputPass.render(renderer, null);

    if (jittered) {
      camera.projectionMatrix.copy(this.savedProjection);
      camera.projectionMatrixInverse.copy(this.savedProjectionInverse);
    }
    renderer.toneMapping = prevToneMapping;
    renderer.autoClear = prevAutoClear;
    renderer.setRenderTarget(null);
    this.frame++;
    gov?.endFrame();
  }

  dispose(): void {
    this.qualityGovernor?.dispose();
    for (const e of this.effects) e.dispose();
    this.sceneTarget.dispose();
    this.prepassTarget?.dispose();
    this.pingPong?.forEach((t) => t.dispose());
    this.pingPongOut?.forEach((t) => t.dispose());
    this.outputPass.dispose();
    this.velocity.dispose();
    this.depthMaterials.forEach((m) => m.dispose());
  }

  // -- internals ------------------------------------------------------------------------------

  private makeSceneTarget(w: number, h: number, samples: number): WebGLRenderTarget {
    const depthTexture = new DepthTexture(w, h, FloatType);
    depthTexture.minFilter = depthTexture.magFilter = NearestFilter;
    const target = new WebGLRenderTarget(w, h, {
      type: HalfFloatType,
      format: RGBAFormat,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
      depthBuffer: true,
      depthTexture,
      samples,
      generateMipmaps: false,
      count: this.gbuffer ? 3 : 1,
    });
    if (this.gbuffer) {
      const [, normal, albedo] = target.textures;
      normal.name = 'nextgen.normalRoughness';
      normal.minFilter = normal.magFilter = NearestFilter;
      albedo.name = 'nextgen.albedoMetal';
      albedo.type = UnsignedByteType;
      albedo.minFilter = albedo.magFilter = NearestFilter;
    }
    return target;
  }

  private makeColorTarget(w: number, h: number): WebGLRenderTarget {
    const small = this.hdr === 'rg11b10f';
    return new WebGLRenderTarget(w, h, {
      type: small ? UnsignedInt101111Type : HalfFloatType,
      format: small ? RGBFormat : RGBAFormat,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
      depthBuffer: false,
      generateMipmaps: false,
    });
  }

  private ensurePingPong(): [WebGLRenderTarget, WebGLRenderTarget] {
    if (!this.pingPong) this.pingPong = [this.makeColorTarget(this.width, this.height), this.makeColorTarget(this.width, this.height)];
    return this.pingPong;
  }

  private ensurePingPongOut(): [WebGLRenderTarget, WebGLRenderTarget] {
    if (!this.pingPongOut) {
      this.pingPongOut = [this.makeColorTarget(this.outWidth, this.outHeight), this.makeColorTarget(this.outWidth, this.outHeight)];
    }
    return this.pingPongOut;
  }

  private syncSize(): void {
    this.renderer.getDrawingBufferSize(this.size);
    const ow = Math.max(1, this.size.x), oh = Math.max(1, this.size.y);
    if (ow !== this.outWidth || oh !== this.outHeight) {
      this.outWidth = ow;
      this.outHeight = oh;
      this.pingPongOut?.forEach((t) => t.setSize(ow, oh));
    }
    const w = Math.max(1, Math.round(this.size.x * this.renderScale));
    const h = Math.max(1, Math.round(this.size.y * this.renderScale));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.sceneTarget.setSize(w, h);
    this.prepassTarget?.setSize(w, h);
    this.pingPong?.forEach((t) => t.setSize(w, h));
  }

  /**
   * Effects get `setSize` with the resolution of the colour chain they see: internal resolution,
   * or output resolution for post effects that come after an enabled upscaler. Only called when
   * that size actually changes for the effect.
   */
  private resizeEffects(): void {
    let after = false;
    for (const e of this.effects) {
      const post = !!e.render;
      const w = after && post ? this.outWidth : this.width;
      const h = after && post ? this.outHeight : this.height;
      const key = w * 65536 + h;
      if (this.effectSizes.get(e) !== key) {
        this.effectSizes.set(e, key);
        e.setSize?.(w, h);
      }
      if (e.enabled && post && e.upscaler) after = true;
    }
  }

  private adaptResolution(): void {
    if (!this.targetFps) return;
    const budget = 1000 / this.targetFps;
    // Proportional controller on pixel count; quantised so targets are not reallocated every frame.
    const ratio = budget / this.frameTimeMs;
    if (ratio < 0.93 || ratio > 1.12) {
      const next = this.renderScale * Math.sqrt(Math.min(Math.max(ratio, 0.8), 1.1));
      const q = Math.round(Math.min(Math.max(next, this.minRenderScale), this.maxRenderScale) * 20) / 20;
      if (q !== this.renderScale) {
        this.renderScale = q;
        this.frameTimeMs = budget; // let the change settle before reacting again
      }
    }
  }

  private renderDepthPrepass(scene: Scene, camera: Camera): void {
    const renderer = this.renderer;
    if (!this.prepassTarget) {
      const depthTexture = new DepthTexture(this.width, this.height, FloatType);
      depthTexture.minFilter = depthTexture.magFilter = NearestFilter;
      this.prepassTarget = new WebGLRenderTarget(this.width, this.height, {
        type: UnsignedByteType,
        depthBuffer: true,
        depthTexture,
        generateMipmaps: false,
      });
    }
    const swapped = this.swapped;
    const hidden = this.hidden;
    swapped.length = 0;
    hidden.length = 0;
    const [front, both] = this.depthMaterials;

    scene.traverseVisible((obj) => {
      const o = obj as Mesh;
      if ((o as unknown as { isMesh?: boolean }).isMesh) {
        const mat = (Array.isArray(o.material) ? o.material[0] : o.material) as Material | undefined;
        if (!mat || o.userData.nextgenNoPrepass || mat.transparent || !mat.depthWrite || !mat.visible) {
          hidden.push(o);
          return;
        }
        const override: Material =
          (o.userData.nextgenDepthMaterial as Material | undefined) ??
          o.customDepthMaterial ??
          (mat.side === FrontSide ? front : both);
        swapped.push([o, o.material]);
        o.material = override;
      } else if (
        (obj as unknown as { isPoints?: boolean }).isPoints ||
        (obj as unknown as { isLine?: boolean }).isLine ||
        (obj as unknown as { isSprite?: boolean }).isSprite
      ) {
        hidden.push(obj);
      }
    });
    for (const o of hidden) o.visible = false;

    const prevBackground = scene.background;
    scene.background = null;
    renderer.setRenderTarget(this.prepassTarget);
    renderer.render(scene, camera);
    scene.background = prevBackground;

    for (const [o, m] of swapped) o.material = m;
    for (const o of hidden) o.visible = true;
    swapped.length = 0;
    hidden.length = 0;
  }
}

function patchVisit(obj: Object3D): void {
  const material = (obj as Mesh).material as Material | Material[] | undefined;
  if (!material) return;
  if (Array.isArray(material)) for (const m of material) patchMaterialForGBuffer(m);
  else patchMaterialForGBuffer(material);
}

// ---------------------------------------------------------------------------------------------
// WASM helpers (raw wasm32-unknown-unknown modules, no bindgen)
// ---------------------------------------------------------------------------------------------

export interface WasmBaseExports {
  memory: WebAssembly.Memory;
  alloc(size: number): number;
  dealloc(ptr: number, size: number): void;
}

export interface WasmModule<T extends WasmBaseExports> {
  exports: T;
  memory: WebAssembly.Memory;
  /** Typed views into linear memory. Always re-request after any call that may allocate. */
  u8(ptr: number, len: number): Uint8Array;
  u16(ptr: number, len: number): Uint16Array;
  u32(ptr: number, len: number): Uint32Array;
  i32(ptr: number, len: number): Int32Array;
  f32(ptr: number, len: number): Float32Array;
  /** Copy a typed array into wasm memory; returns the pointer (caller frees with `free`). */
  copyIn(data: ArrayBufferView): number;
  free(ptr: number, byteLength: number): void;
}

const moduleCache = new Map<string, Promise<WebAssembly.Module>>();

/**
 * Instantiate a raw wasm module. Works on the main thread and inside workers.
 * Compiled modules are cached per URL, so many instances (e.g. one per worker) are cheap.
 */
export async function loadWasm<T extends WasmBaseExports>(
  url: string | URL,
  imports: WebAssembly.Imports = {},
): Promise<WasmModule<T>> {
  const key = url.toString();
  let compiled = moduleCache.get(key);
  if (!compiled) {
    compiled = (async () => {
      const res = await fetch(key);
      if (!res.ok) throw new Error(`Failed to fetch wasm: ${key} (${res.status})`);
      try {
        return await WebAssembly.compileStreaming(res.clone());
      } catch {
        return await WebAssembly.compile(await res.arrayBuffer());
      }
    })();
    moduleCache.set(key, compiled);
  }
  const instance = await WebAssembly.instantiate(await compiled, imports);
  return wrapWasm<T>(instance);
}

export function wrapWasm<T extends WasmBaseExports>(instance: WebAssembly.Instance): WasmModule<T> {
  const exports = instance.exports as unknown as T;
  const memory = exports.memory;
  return {
    exports,
    memory,
    u8: (p, n) => new Uint8Array(memory.buffer, p, n),
    u16: (p, n) => new Uint16Array(memory.buffer, p, n),
    u32: (p, n) => new Uint32Array(memory.buffer, p, n),
    i32: (p, n) => new Int32Array(memory.buffer, p, n),
    f32: (p, n) => new Float32Array(memory.buffer, p, n),
    copyIn(data) {
      const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      const ptr = exports.alloc(bytes.byteLength);
      new Uint8Array(memory.buffer, ptr, bytes.byteLength).set(bytes);
      return ptr;
    },
    free: (p, n) => exports.dealloc(p, n),
  };
}

export { Color };
