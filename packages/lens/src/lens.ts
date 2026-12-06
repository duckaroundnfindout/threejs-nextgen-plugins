/**
 * Lens: temporal anti-aliasing + temporal upscaling + camera effects for NextGenPipeline.
 *
 * Two effects are inserted into the pipeline:
 *   'lens'         upscaler. motion vectors -> temporal resolve/upscale -> DoF -> motion blur
 *                  -> RCAS sharpen. Runs after scene-referred effects (Lumina, atmos.composite)
 *                  and before output-res effects (atmos.bloom). Internal -> output resolution.
 *   'lens.finish'  last. auto exposure, white balance, contrast/saturation, lift/gamma/gain,
 *                  anamorphic streak, chromatic aberration, vignette, film grain.
 * Core then applies pipeline.exposure, tone mapping and (optionally) `pipeline.outputLut`.
 */
import {
  HalfFloatType,
  LinearFilter,
  Matrix3,
  Matrix4,
  NearestFilter,
  RGBAFormat,
  Vector2,
  Vector3,
  WebGLRenderTarget,
} from 'three';
import type { Data3DTexture, Texture, WebGLRenderer } from 'three';
import { FullscreenPass } from '@threejs-nextgen/core';
import type { Effect, FrameContext, NextGenPipeline, QualityScalable, QualityTier } from '@threejs-nextgen/core';
import {
  AE_ADAPT_FRAG,
  AE_LUM_FRAG,
  AE_REDUCE_FRAG,
  DOF_COMPOSITE_FRAG,
  DOF_GATHER_FRAG,
  DOF_PREFILTER_FRAG,
  DEBUG_FRAG,
  FINAL_FRAG,
  FINISH_FRAG,
  FOCUS_FRAG,
  MOTION_FRAG,
  NEIGHBORMAX_FRAG,
  STREAK_BLUR_FRAG,
  STREAK_PREFILTER_FRAG,
  TAA_FRAG,
  TILEMAX_FRAG,
} from './shaders';
import { MIP_BIAS, patchMipBias } from './mipbias';
import { GpuTimer } from './gputimer';

// ---------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------

/** Render-scale presets (per axis). Same ladder as FSR2/DLSS: 1.3x, 1.5x, 1.7x, 2x. */
export type LensQuality = 'native' | 'ultraQuality' | 'quality' | 'balanced' | 'performance';
export const LENS_QUALITY_SCALE: Record<LensQuality, number> = {
  native: 1,
  ultraQuality: 0.77,
  quality: 0.667,
  balanced: 0.58,
  performance: 0.5,
};

export interface LensTaaSettings {
  enabled: boolean;
  /** RCAS sharpening strength 0..1 applied to the output (never fed back into history). */
  sharpness: number;
  /**
   * Extra RCAS strength per unit of upscale ratio above 1 (an upscaled image lacks more
   * pixel-level energy): effective = min(1, sharpness + upscaleSharpening x (output/internal - 1)).
   */
  upscaleSharpening: number;
  /** Max accumulated history weight (~frames of accumulation at native res). */
  maxWeight: number;
  /** Variance clip box size (in sigmas) when static; 1.0 while moving. */
  clipGamma: number;
  /** Anti-flicker: widen the clip box by the measured luma oscillation while still. 0 = off. */
  antiFlicker: number;
  /** Tighter clipping on glossy surfaces while moving (uses G-buffer roughness). 0..1 */
  specularClip: number;
  /** Lower history weight under thin additive overlays composited after the main pass (rain). */
  reactive: number;
  /** Depth-based disocclusion rejection strength 0..1. */
  disocclusion: number;
  /**
   * Per-object motion vectors (moving meshes, instances, skinned meshes, Horde crowds). Forwards
   * to the pipeline's shared `pipeline.velocity.objectMotion`.
   */
  objectMotion: boolean;
  /**
   * Reconstruction kernel sharpness (>= 1). 1 = the classic Blackman-Harris-like Gaussian
   * (sigma ~0.47 px, soft); higher converges towards a box filter (native-sharp). Default 2.
   */
  kernelSharpness: number;
  /**
   * Cheaper resolve for low-end GPUs: bilinear history fetch (1 tap instead of 5). Thin-feature
   * locks and anti-flicker stay on (ALU only, on samples already fetched): without them wires
   * break up and shimmer at the potato tier's 50 % scale. Set by the 'potato' / 'low' tiers.
   */
  lowQuality: boolean;
  /** Jitter sequence length; 0 = auto (8 at native, 8 x upscale^2 up to 32). */
  phases: number;
  /** Thin-feature lock: ridge contrast threshold (lower = more locks). 0 disables locks. */
  lockThreshold: number;
  /** Frames a lock survives without being refreshed. */
  lockFrames: number;
  /**
   * Extra texture LOD bias on top of log2(renderScale) (upscalers must sample textures at the
   * OUTPUT resolution's mip). Applied to built-in materials via a fragment patch.
   */
  mipBias: number;
}

export interface LensDofSettings {
  enabled: boolean;
  /** Focus on the depth under `focusPoint` (screen uv), smoothed over time. */
  autofocus: boolean;
  focusPoint: Vector2;
  /** Manual focus distance in metres (used when autofocus is off). */
  focusDistance: number;
  /** Seconds-ish time constant of the autofocus. */
  focusSpeed: number;
  fStop: number;
  /** Focal length in mm. 0 = derived from the camera FOV and `sensorHeight`. */
  focalLength: number;
  /** Sensor height in mm (24 = full frame). */
  sensorHeight: number;
  /** Maximum blur radius in output pixels. */
  maxRadius: number;
  /** Gather sample budget (quality). */
  samples: number;
}

export interface LensMotionBlurSettings {
  enabled: boolean;
  /** Fraction of the frame time the shutter is open (0.5 = 180 degrees). */
  shutter: number;
  /**
   * Blur as if the game ran at this frame rate (artistic: keeps the look constant at 144 fps).
   * 0 = physically based on the real frame time (almost invisible at 120+ fps).
   */
  referenceFps: number;
  samples: number;
  /** Max blur length in output pixels (also limited by the 16-texel tile size). */
  maxRadius: number;
}

export interface LensExposureSettings {
  /** GPU-only eye adaptation (log-average luminance, centre weighted). */
  auto: boolean;
  /** 0..1: how much of the measured error is corrected (use < 1 on top of Atmos auto exposure). */
  strength: number;
  /** EV offset. */
  compensation: number;
  minEv: number;
  maxEv: number;
  /** Adaptation speeds (1/s) when the scene gets brighter / darker. */
  speedUp: number;
  speedDown: number;
  centerWeight: number;
  /** Target mid-grey after pipeline.exposure. */
  key: number;
}

export interface LensGradingSettings {
  /** White balance in [-100, 100] (Unity/UE convention; positive = warmer). */
  temperature: number;
  tint: number;
  contrast: number;
  saturation: number;
  lift: Vector3;
  gamma: Vector3;
  gain: Vector3;
  /** Display-referred LUT, forwarded to `pipeline.outputLut` (applied after tone mapping). */
  lut: Data3DTexture | null;
  lutIntensity: number;
}

export interface LensFilmSettings {
  /** Lateral chromatic aberration strength (0..1, 0.2 is subtle). */
  chromaticAberration: number;
  vignette: number;
  /** 0 = oval (follows aspect), 1 = round. */
  vignetteRoundness: number;
  grain: number;
  grainSize: number;
  /** Anamorphic horizontal streak intensity (0 = off). */
  streak: number;
  streakThreshold: number;
  streakTint: Vector3;
}

export interface LensOptions {
  quality?: LensQuality;
  /** Use core dynamic resolution to hold this frame rate (range derived from the quality tier). */
  targetFps?: number;
  taa?: boolean;
  dof?: boolean;
  motionBlur?: boolean;
  autoExposure?: boolean;
  /** Names of post effects that must run AFTER Lens at output resolution. Default ['atmos.bloom']. */
  before?: string[];
  /** GPU timer queries per pass (default true). */
  timers?: boolean;
}

export interface LensStats {
  renderScale: number;
  internal: string;
  output: string;
  phases: number;
  movingObjects: number;
  /** Smoothed GPU ms per pass (if timer queries are available). */
  gpu: Record<string, number>;
  /** motion + taa + sharpen/resolve output, ms */
  taaMs: number;
  /** dof + motion blur + finish, ms */
  cameraMs: number;
}

const halton = (i: number, b: number): number => {
  let f = 1, r = 0;
  while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); }
  return r;
};

function rt(w: number, h: number, linear = true, count = 1): WebGLRenderTarget {
  return new WebGLRenderTarget(w, h, {
    type: HalfFloatType,
    format: RGBAFormat,
    minFilter: linear ? LinearFilter : NearestFilter,
    magFilter: linear ? LinearFilter : NearestFilter,
    depthBuffer: false,
    generateMipmaps: false,
    count,
  });
}

function resize(t: WebGLRenderTarget, w: number, h: number): boolean {
  if (t.width === w && t.height === h) return false;
  t.setSize(w, h);
  return true;
}

// Unity's white balance (ColorUtils.ColorBalanceToLMSCoeffs), folded into one linear matrix.
const LIN_2_LMS = new Matrix3().set(3.90405e-1, 5.49941e-1, 8.92632e-3, 7.08416e-2, 9.63172e-1, 1.35775e-3, 2.31082e-2, 1.28021e-1, 9.36245e-1);
const LMS_2_LIN = new Matrix3().set(2.85847, -1.62879, -2.4891e-2, -2.10182e-1, 1.1582, 3.24281e-4, -4.1812e-2, -1.18169e-1, 1.06867);
function whiteBalance(temperature: number, tint: number, out: Matrix3, tmp: Matrix3): Matrix3 {
  const t1 = temperature / 65, t2 = tint / 65;
  const x = 0.31271 - t1 * (t1 < 0 ? 0.1 : 0.05);
  const y = 2.87 * x - 3 * x * x - 0.27509507 + t2 * 0.05;
  const X = x / y, Y = 1, Z = (1 - x - y) / y;
  const L = 0.7328 * X + 0.4296 * Y - 0.1624 * Z;
  const M = -0.7036 * X + 1.6975 * Y + 0.0061 * Z;
  const S = 0.003 * X + 0.0136 * Y + 0.9834 * Z;
  tmp.set(0.949237 / L, 0, 0, 0, 1.03542 / M, 0, 0, 0, 1.08728 / S);
  return out.multiplyMatrices(LMS_2_LIN, tmp).multiply(LIN_2_LMS);
}

// ---------------------------------------------------------------------------------------------
// Lens
// ---------------------------------------------------------------------------------------------

/**
 * What each quality tier sets (`lens.setQualityTier`, driven by `pipeline.autoQuality()`).
 * Render scale is NOT part of a Lens tier: the governor drives `pipeline.renderScale` itself.
 */
export const LENS_TIERS: Record<QualityTier, { lowQualityTaa: boolean; dofSamples: number; mbSamples: number; streak: boolean }> = {
  potato: { lowQualityTaa: true, dofSamples: 16, mbSamples: 4, streak: false },
  low: { lowQualityTaa: true, dofSamples: 28, mbSamples: 6, streak: false },
  medium: { lowQualityTaa: false, dofSamples: 40, mbSamples: 8, streak: true },
  high: { lowQualityTaa: false, dofSamples: 56, mbSamples: 10, streak: true },
  ultra: { lowQualityTaa: false, dofSamples: 72, mbSamples: 12, streak: true },
};

export class Lens implements QualityScalable {
  readonly pipeline: NextGenPipeline;
  readonly main: LensMainEffect;
  readonly finish: LensFinishEffect;
  readonly timer: GpuTimer;
  /** Master switch (both effects). */
  enabled = true;
  /** Debug visualisation written to the output instead of the image. */
  debugView: 'none' | 'velocity' | 'reactive' | 'trust' = 'none';
  /** Post effects that must run after Lens (output resolution). */
  before: string[];

  readonly taa: LensTaaSettings = {
    enabled: true, sharpness: 0.6, upscaleSharpening: 0.8, maxWeight: 12, clipGamma: 1.25, antiFlicker: 1.5,
    specularClip: 1, reactive: 1, disocclusion: 1, objectMotion: true, lowQuality: false, phases: 0,
    lockThreshold: 0.12, lockFrames: 16, mipBias: -0.5, kernelSharpness: 2,
  };
  readonly dof: LensDofSettings = {
    enabled: false, autofocus: true, focusPoint: new Vector2(0.5, 0.5), focusDistance: 10, focusSpeed: 6,
    fStop: 2.0, focalLength: 0, sensorHeight: 24, maxRadius: 24, samples: 56,
  };
  readonly motionBlur: LensMotionBlurSettings = { enabled: false, shutter: 0.5, referenceFps: 60, samples: 10, maxRadius: 40 };
  readonly exposure: LensExposureSettings = {
    auto: false, strength: 1, compensation: 0, minEv: -4, maxEv: 4, speedUp: 3, speedDown: 1.2, centerWeight: 0.5, key: 0.18,
  };
  readonly grading: LensGradingSettings = {
    temperature: 0, tint: 0, contrast: 1, saturation: 1,
    lift: new Vector3(0, 0, 0), gamma: new Vector3(1, 1, 1), gain: new Vector3(1, 1, 1), lut: null, lutIntensity: 1,
  };
  readonly film: LensFilmSettings = {
    chromaticAberration: 0, vignette: 0, vignetteRoundness: 0.5, grain: 0, grainSize: 1.5,
    streak: 0, streakThreshold: 2, streakTint: new Vector3(0.55, 0.7, 1.0),
  };
  readonly stats: LensStats = { renderScale: 1, internal: '', output: '', phases: 0, movingObjects: 0, gpu: {}, taaMs: 0, cameraMs: 0 };

  private _quality: LensQuality = 'native';
  private _tier: QualityTier | null = null;
  private streakAllowed = true;
  private readonly copyStat = (v: number, k: string): void => { this.stats.gpu[k] = Math.round(v * 1000) / 1000; };
  private lastLen = -1;

  private constructor(pipeline: NextGenPipeline, options: LensOptions) {
    this.pipeline = pipeline;
    this.before = options.before ?? ['atmos.bloom'];
    this.timer = new GpuTimer(pipeline.renderer);
    this.timer.enabled = options.timers ?? true;
    Object.defineProperty(this.taa, 'objectMotion', {
      enumerable: true,
      get: () => pipeline.velocity.objectMotion,
      set: (v: boolean) => { pipeline.velocity.objectMotion = v; },
    });
    this.taa.enabled = options.taa ?? true;
    this.dof.enabled = options.dof ?? false;
    this.motionBlur.enabled = options.motionBlur ?? false;
    this.exposure.auto = options.autoExposure ?? false;
    this.main = new LensMainEffect(this);
    this.finish = new LensFinishEffect(this);
    if (options.targetFps) pipeline.targetFps = options.targetFps;
    this.quality = options.quality ?? 'native';
  }

  /** Create Lens and insert its two effects at the right place in the pipeline. */
  static install(pipeline: NextGenPipeline, options: LensOptions = {}): Lens {
    const lens = new Lens(pipeline, options);
    pipeline.addEffect(lens.main);
    pipeline.addEffect(lens.finish);
    lens.ensureOrder();
    return lens;
  }

  /** Quality tier = internal render scale. With `pipeline.targetFps` it bounds dynamic resolution. */
  get quality(): LensQuality { return this._quality; }
  set quality(q: LensQuality) {
    this._quality = q;
    const s = LENS_QUALITY_SCALE[q];
    const p = this.pipeline;
    if (p.targetFps) {
      p.maxRenderScale = s;
      p.minRenderScale = Math.max(0.34, Math.round(s * 0.6 * 20) / 20);
      p.renderScale = Math.min(Math.max(p.renderScale, p.minRenderScale), p.maxRenderScale);
    } else {
      p.renderScale = s;
    }
  }

  /** Enable/disable dynamic resolution (core `targetFps`) within the current tier's range. */
  setTargetFps(fps: number | undefined): void {
    this.pipeline.targetFps = fps;
    this.quality = this._quality;
  }

  /** Current quality tier (null until one was applied). */
  get qualityTier(): QualityTier | null { return this._tier; }

  /**
   * QualityScalable (see LENS_TIERS): cheaper TAA resolve and fewer DoF / motion-blur samples on
   * low tiers, anamorphic streak suppressed on 'potato' / 'low' (the user value is kept).
   */
  setQualityTier(tier: QualityTier): void {
    this._tier = tier;
    const t = LENS_TIERS[tier];
    this.taa.lowQuality = t.lowQualityTaa;
    this.dof.samples = t.dofSamples;
    this.motionBlur.samples = t.mbSamples;
    this.streakAllowed = t.streak;
  }

  /** `film.streak` after quality-tier gating. */
  get effectiveStreak(): number { return this.streakAllowed ? this.film.streak : 0; }

  /** Drop all temporal history (camera cuts, teleports). */
  reset(): void {
    this.main.needsReset = true;
    this.finish.needsReset = true;
  }

  /**
   * Keep 'lens' right before the first effect named in `before` (or before 'lens.finish') and
   * 'lens.finish' last. Re-checked whenever the effect list changes length, so plugins installed
   * after Lens (e.g. Atmos) still end up in the right order.
   */
  ensureOrder(): void {
    const fx = this.pipeline.effects;
    if (fx.length === this.lastLen) return;
    this.lastLen = fx.length;
    const iMain = fx.indexOf(this.main), iFin = fx.indexOf(this.finish);
    if (iMain >= 0) fx.splice(iMain, 1);
    const j = fx.indexOf(this.finish);
    if (j >= 0) fx.splice(j, 1);
    if (iMain >= 0) {
      let at = fx.findIndex((e) => this.before.includes(e.name));
      if (at < 0) at = fx.length;
      fx.splice(at, 0, this.main);
    }
    if (iFin >= 0) fx.push(this.finish);
  }

  /** Called once per frame by the main effect (or finish if main is off). */
  updateStats(ctx: FrameContext): void {
    const t = this.timer;
    t.poll();
    const s = this.stats;
    s.renderScale = this.pipeline.renderScale;
    t.ms.forEach(this.copyStat);
    const g = (k: string) => t.get(k);
    s.taaMs = g('lens.velocity') + g('lens.motion') + g('lens.taa') + g('lens.final');
    s.cameraMs = g('lens.dof') + g('lens.mb') + g('lens.finish');
    void ctx;
  }

  dispose(): void {
    this.pipeline.removeEffect(this.main);
    this.pipeline.removeEffect(this.finish);
    this.main.dispose();
    this.finish.dispose();
  }
}

// ---------------------------------------------------------------------------------------------
// Main effect: motion -> TAA/upscale -> DoF -> motion blur -> sharpen
// ---------------------------------------------------------------------------------------------

const TILE = 16;
const STREAK_STEPS = [1, 4, 16, 48] as const;

export class LensMainEffect implements Effect {
  readonly name = 'lens';
  readonly upscaler = true;
  needsReset = true;
  /** Coverage kernel width factor when upscaling (internal tuning). */
  coverageScale = 1;

  private readonly lens: Lens;
  private readonly motion: [WebGLRenderTarget, WebGLRenderTarget] = [rt(1, 1, false), rt(1, 1, false)];
  private readonly hist: [WebGLRenderTarget, WebGLRenderTarget] = [rt(1, 1, true, 2), rt(1, 1, true, 2)];
  private readonly dofPre = rt(1, 1);
  private readonly dofOut = rt(1, 1);
  private readonly dofComp = rt(1, 1);
  private readonly focus: [WebGLRenderTarget, WebGLRenderTarget] = [rt(1, 1, false), rt(1, 1, false)];
  private readonly tiles = rt(1, 1, false);
  private readonly neighbor = rt(1, 1, false);
  private cur = 0;
  private lastFrame = -10;
  private prevValid = false;
  private readonly jitter = new Vector2();
  private readonly prevJitter = new Vector2();
  private phases = 8;
  private focusValid = false;
  private finalKey = '';
  private taaLow = false;

  private readonly motionPass: FullscreenPass;
  private readonly taaPass: FullscreenPass;
  private readonly focusPass: FullscreenPass;
  private readonly prePass: FullscreenPass;
  private readonly gatherPass: FullscreenPass;
  private readonly dofCompPass: FullscreenPass;
  private readonly tilePass: FullscreenPass;
  private readonly neighborPass: FullscreenPass;
  private readonly finalPass: FullscreenPass;
  private readonly debugPass = new FullscreenPass({
    fragmentShader: DEBUG_FRAG,
    uniforms: { tMotion: { value: null }, tVel: { value: null }, uMode: { value: 0 }, uInRes: { value: new Vector2() } },
  });
  private readonly cocUniforms = {
    tFocus: { value: null as Texture | null },
    uNear: { value: 0.1 },
    uFar: { value: 1000 },
    uLensK: { value: 0 },
    uFocalM: { value: 0.035 },
    uPxPerM: { value: 1 },
    uMaxCoc: { value: 8 },
  };

  constructor(lens: Lens) {
    this.lens = lens;
    this.motionPass = new FullscreenPass({
      fragmentShader: MOTION_FRAG,
      uniforms: {
        tDepth: { value: null }, tVel: { value: null }, tPrevMotion: { value: null }, tColor: { value: null }, tScene: { value: null },
        tMask: { value: null }, uHasMask: { value: 0 },
        uJitterUv: { value: new Vector2() }, uPrevJitterUv: { value: new Vector2() }, uRes: { value: new Vector2() },
        uNear: { value: 0.1 }, uFar: { value: 1000 }, uPrevValid: { value: 0 }, uReactive: { value: 0 }, uDisocclusion: { value: 1 },
      },
    });
    this.taaPass = new FullscreenPass({
      fragmentShader: TAA_FRAG,
      uniforms: {
        tColor: { value: null }, tMotion: { value: null }, tHist: { value: null }, tAux: { value: null }, tNormal: { value: null },
        uInRes: { value: new Vector2() }, uOutRes: { value: new Vector2() }, uJitter: { value: new Vector2() },
        uReset: { value: 1 }, uMaxWeight: { value: 12 }, uGamma: { value: 1.25 }, uAntiFlicker: { value: 1 }, uSpecular: { value: 1 }, uHasNormal: { value: 0 },
        uLockThreshold: { value: 0.12 }, uLockDecay: { value: 1 / 16 }, uLockMisses: { value: 3 },
        uReconScale: { value: new Vector2(1, 1) }, uCovScale: { value: new Vector2(1, 1) },
      },
    });
    this.focusPass = new FullscreenPass({
      fragmentShader: FOCUS_FRAG,
      uniforms: {
        tDepth: { value: null }, tPrev: { value: null }, uPoint: { value: new Vector2(0.5, 0.5) },
        uNear: { value: 0.1 }, uFar: { value: 1000 }, uAuto: { value: 1 }, uManual: { value: 10 }, uBlend: { value: 1 },
      },
    });
    this.prePass = new FullscreenPass({
      fragmentShader: DOF_PREFILTER_FRAG,
      uniforms: { ...this.cocUniforms, tInput: { value: null }, tDepth: { value: null }, uTexel: { value: new Vector2() } },
    });
    this.gatherPass = new FullscreenPass({
      fragmentShader: DOF_GATHER_FRAG,
      uniforms: { tPre: { value: null }, uTexel: { value: new Vector2() }, uMaxCoc: { value: 8 }, uRadScale: { value: 1 }, uFrame: { value: 0 } },
    });
    this.dofCompPass = new FullscreenPass({
      fragmentShader: DOF_COMPOSITE_FRAG,
      uniforms: { ...this.cocUniforms, tInput: { value: null }, tDof: { value: null }, tDepth: { value: null } },
    });
    this.tilePass = new FullscreenPass({
      fragmentShader: TILEMAX_FRAG,
      uniforms: { tMotion: { value: null }, uInRes: { value: new Vector2() }, uScale: { value: new Vector2() }, uMaxPx: { value: 32 }, uTile: { value: TILE } },
    });
    this.neighborPass = new FullscreenPass({ fragmentShader: NEIGHBORMAX_FRAG, uniforms: { tTiles: { value: null } } });
    this.finalPass = new FullscreenPass({
      fragmentShader: FINAL_FRAG,
      uniforms: {
        tHist: { value: null }, uOutRes: { value: new Vector2() }, uSharpness: { value: 0.25 }, uLinearInput: { value: 0 },
        tMotion: { value: null }, tNeighborMax: { value: null }, uInRes: { value: new Vector2() },
        uMbScale: { value: new Vector2() }, uMbMaxPx: { value: 32 }, uMbSamples: { value: 10 },
      },
    });
    // the fixed-size targets
    this.focus[0].setSize(1, 1);
    this.focus[1].setSize(1, 1);
  }

  get enabled(): boolean { return this.lens.enabled; }
  set enabled(v: boolean) { this.lens.enabled = v; }
  /** QualityScalable hook for the pipeline (forwards to `Lens.setQualityTier`). */
  setQualityTier(tier: QualityTier): void { this.lens.setQualityTier(tier); }
  /** Lens consumes the pipeline's shared velocity buffer for TAA / upscaling / motion blur. */
  get needsVelocity(): boolean { return this.lens.taa.enabled || this.lens.motionBlur.enabled; }

  getJitter(ctx: FrameContext, out: Vector2): boolean {
    this.lens.ensureOrder();
    const taa = this.lens.taa;
    if (!taa.enabled) return false;
    const ratio = ctx.outputWidth / ctx.width;
    this.phases = taa.phases > 0 ? taa.phases : Math.min(32, Math.max(8, Math.round(8 * ratio * ratio)));
    const i = (ctx.frame % this.phases) + 1;
    out.set(halton(i, 2) - 0.5, halton(i, 3) - 0.5);
    // sample textures at the output resolution's mip level (+ a small sharpening bias)
    ctx.scene.traverseVisible(patchMipBias);
    MIP_BIAS.value = Math.log2(ctx.width / ctx.outputWidth) + taa.mipBias;
    return true;
  }

  render(ctx: FrameContext, input: Texture, output: WebGLRenderTarget): void {
    const lens = this.lens;
    const r = ctx.renderer;
    const timer = lens.timer;
    const taa = lens.taa, dof = lens.dof, mb = lens.motionBlur;
    lens.updateStats(ctx);
    MIP_BIAS.value = 0; // main pass is done: other pipelines / passes see an unbiased value

    const inW = ctx.width, inH = ctx.height;
    const outW = output.width, outH = output.height;
    const st = lens.stats;
    st.phases = taa.enabled ? this.phases : 0;
    if (st.internal.length === 0 || this.lastW !== inW || this.lastH !== inH || this.lastOW !== outW || this.lastOH !== outH) {
      st.internal = `${inW}x${inH}`;
      st.output = `${outW}x${outH}`;
    }

    // --- targets (resize only on change) ---
    if (resize(this.motion[0], inW, inH)) {
      resize(this.motion[1], inW, inH);
      this.prevValid = false; // previous depth is gone; skip the disocclusion test for one frame
    }
    if (resize(this.hist[0], outW, outH)) {
      resize(this.hist[1], outW, outH);
      this.needsReset = true;
    }
    this.lastW = inW; this.lastH = inH; this.lastOW = outW; this.lastOH = outH;
    if (ctx.frame !== this.lastFrame + 1) this.needsReset = true;
    const reset = this.needsReset;
    if (reset) this.prevValid = false;

    this.jitter.copy(ctx.jitter);
    const needMotion = taa.enabled || mb.enabled;
    const prev = 1 - this.cur;

    // --- 1. per-object velocities: the pipeline's shared velocity buffer (needsVelocity) ---
    st.movingObjects = ctx.velocityTexture ? lens.pipeline.velocity.stats.objects : 0;

    // --- 2. motion: dilated velocity, depth, trust ---
    if (needMotion && ctx.velocityTexture) {
      const u = this.motionPass.uniforms;
      u.tDepth.value = ctx.depthTexture;
      u.tVel.value = ctx.velocityTexture;
      u.tPrevMotion.value = this.motion[prev].texture;
      u.tColor.value = input;
      u.tScene.value = ctx.sceneColor;
      const mask = ctx.shared.get('reactiveMask') as Texture | undefined;
      u.tMask.value = mask ?? null;
      u.uHasMask.value = mask ? 1 : 0;
      (u.uJitterUv.value as Vector2).set(this.jitter.x / inW, this.jitter.y / inH);
      (u.uPrevJitterUv.value as Vector2).set(this.prevJitter.x / inW, this.prevJitter.y / inH);
      (u.uRes.value as Vector2).set(inW, inH);
      u.uNear.value = ctx.near;
      u.uFar.value = ctx.far;
      u.uPrevValid.value = this.prevValid ? 1 : 0;
      u.uReactive.value = input !== ctx.sceneColor ? taa.reactive : 0;
      u.uDisocclusion.value = taa.disocclusion;
      const began = timer.begin('lens.motion');
      this.motionPass.render(r, this.motion[this.cur]);
      if (began) timer.end();
    }

    // --- 3. depth of field at internal resolution, BEFORE the temporal resolve (TAA denoises the
    //        per-frame rotated bokeh sampling and anti-aliases the CoC edges) ---
    let color: Texture = input;
    if (dof.enabled) {
      const began = timer.begin('lens.dof');
      color = this.renderDof(ctx, input, inW, inH, outH, reset);
      if (began) timer.end();
    }

    // --- 4. temporal resolve / upscale ---
    let src: Texture = color;
    let linear = true;
    if (taa.enabled) {
      if (taa.lowQuality !== this.taaLow) {
        this.taaLow = taa.lowQuality;
        const m = this.taaPass.material;
        if (this.taaLow) m.defines.LOW_QUALITY = ''; else delete m.defines.LOW_QUALITY;
        m.needsUpdate = true;
      }
      const u = this.taaPass.uniforms;
      u.tColor.value = color;
      u.tMotion.value = this.motion[this.cur].texture;
      u.tHist.value = this.hist[prev].textures[0];
      u.tAux.value = this.hist[prev].textures[1];
      u.tNormal.value = ctx.normalTexture;
      u.uHasNormal.value = ctx.normalTexture ? 1 : 0;
      (u.uInRes.value as Vector2).set(inW, inH);
      (u.uOutRes.value as Vector2).set(outW, outH);
      (u.uJitter.value as Vector2).copy(this.jitter);
      u.uReset.value = reset ? 1 : 0;
      u.uMaxWeight.value = taa.maxWeight;
      u.uGamma.value = taa.clipGamma;
      u.uAntiFlicker.value = taa.antiFlicker;
      u.uSpecular.value = taa.specularClip;
      const sx0 = outW / inW, sy0 = outH / inH;
      u.uLockThreshold.value = taa.lockThreshold > 0 ? taa.lockThreshold : 1e9;
      u.uLockDecay.value = 1 / Math.max(1, taa.lockFrames);
      u.uLockMisses.value = Math.max(2, Math.round(2 * Math.max(sx0, sy0)));
      const sx = outW / inW, sy = outH / inH;
      // Reconstruction kernel in OUTPUT pixels, narrowed by kernelSharpness so the converged
      // result tends to a box filter instead of box (x) Gaussian. Coverage (how much this frame
      // refreshes the pixel) uses an output-pixel Gaussian (coverageScale 1; 0.7 was softer: it
      // let samples ~1 output px away refresh the pixel). Measured against a 2x2 supersampled
      // reference on the showcase: 1-2 px band energy 0.98-1.00x native, 0.99x quality.
      const ks = Math.max(1, taa.kernelSharpness);
      (u.uReconScale.value as Vector2).set(sx * ks, sy * ks);
      (u.uCovScale.value as Vector2).set(Math.max(1, sx * this.coverageScale), Math.max(1, sy * this.coverageScale));
      const began = timer.begin('lens.taa');
      this.taaPass.render(r, this.hist[this.cur]);
      if (began) timer.end();
      src = this.hist[this.cur].textures[0];
      linear = false;
    }


    // --- motion blur tiles ---
    const mbScale = this.mbScale(ctx, outW, outH);
    const tileOutPx = (TILE * outW) / inW;
    const mbMax = Math.min(mb.maxRadius, tileOutPx);
    if (mb.enabled) {
      const tw = Math.ceil(inW / TILE), th = Math.ceil(inH / TILE);
      resize(this.tiles, tw, th);
      resize(this.neighbor, tw, th);
      const began = timer.begin('lens.mb');
      const tu = this.tilePass.uniforms;
      tu.tMotion.value = this.motion[this.cur].texture;
      (tu.uInRes.value as Vector2).set(inW, inH);
      (tu.uScale.value as Vector2).copy(mbScale);
      tu.uMaxPx.value = mbMax;
      this.tilePass.render(r, this.tiles);
      this.neighborPass.uniforms.tTiles.value = this.tiles.texture;
      this.neighborPass.render(r, this.neighbor);
      if (began) timer.end();
    }

    // --- 5. final: sharpen + motion blur -> chain output ---
    const key = mb.enabled ? 'M' : '';
    const fm = this.finalPass.material;
    if (key !== this.finalKey) {
      this.finalKey = key;
      if (mb.enabled) fm.defines.USE_MB = ''; else delete fm.defines.USE_MB;
      fm.needsUpdate = true;
    }
    const fu = this.finalPass.uniforms;
    fu.tHist.value = src;
    fu.uLinearInput.value = linear ? 1 : 0;
    (fu.uOutRes.value as Vector2).set(outW, outH);
    fu.uSharpness.value = taa.enabled ? Math.min(1, taa.sharpness + Math.max(0, taa.upscaleSharpening) * Math.max(0, outW / inW - 1)) : 0;
    fu.tMotion.value = this.motion[this.cur].texture;
    fu.tNeighborMax.value = this.neighbor.texture;
    (fu.uInRes.value as Vector2).set(inW, inH);
    (fu.uMbScale.value as Vector2).copy(mbScale);
    fu.uMbMaxPx.value = mbMax;
    fu.uMbSamples.value = mb.samples;
    const began = timer.begin('lens.final');
    this.finalPass.render(r, output);
    if (began) timer.end();
    if (lens.debugView !== 'none' && needMotion) {
      const du = this.debugPass.uniforms;
      du.tMotion.value = this.motion[this.cur].texture;
      du.tVel.value = ctx.velocityTexture;
      du.uMode.value = lens.debugView === 'velocity' ? 1 : lens.debugView === 'reactive' ? 2 : 3;
      (du.uInRes.value as Vector2).set(inW, inH);
      this.debugPass.render(r, output);
    }

    // --- bookkeeping ---
    this.prevJitter.copy(this.jitter);
    this.prevValid = needMotion;
    this.needsReset = false;
    this.lastFrame = ctx.frame;
    this.cur = prev;
  }

  private lastW = 0;
  private lastH = 0;
  private lastOW = 0;
  private lastOH = 0;
  private readonly mbScaleV = new Vector2();

  private mbScale(ctx: FrameContext, outW: number, outH: number): Vector2 {
    const mb = this.lens.motionBlur;
    const dt = Math.max(ctx.delta, 1e-3);
    const k = mb.shutter * (mb.referenceFps > 0 ? 1 / mb.referenceFps / dt : 1);
    return this.mbScaleV.set(outW * k, outH * k);
  }

  private renderDof(ctx: FrameContext, input: Texture, inW: number, inH: number, outH: number, reset: boolean): Texture {
    const r = ctx.renderer;
    const dof = this.lens.dof;
    const halfW = Math.max(1, Math.ceil(inW / 2)), halfH = Math.max(1, Math.ceil(inH / 2));
    resize(this.dofPre, halfW, halfH);
    resize(this.dofOut, halfW, halfH);
    resize(this.dofComp, inW, inH);

    // autofocus (GPU only, 1x1 ping-pong; no readback)
    const fu = this.focusPass.uniforms;
    fu.tDepth.value = ctx.depthTexture;
    fu.tPrev.value = this.focus[1].texture;
    (fu.uPoint.value as Vector2).copy(dof.focusPoint);
    fu.uNear.value = ctx.near;
    fu.uFar.value = ctx.far;
    fu.uAuto.value = dof.autofocus ? 1 : 0;
    fu.uManual.value = dof.focusDistance;
    fu.uBlend.value = reset || !this.focusValid ? 1 : 1 - Math.exp(-Math.max(ctx.delta, 0) * dof.focusSpeed);
    this.focusPass.render(r, this.focus[0]);
    const f = this.focus[0];
    this.focus[0] = this.focus[1];
    this.focus[1] = f;
    this.focusValid = true;

    // thin lens CoC: c = f^2/N / (S - f) * (1 - S/z), metres on the sensor -> half-res pixels
    const fovY = 2 * Math.atan(1 / ctx.projectionNoJitter.elements[5]);
    const sensor = dof.sensorHeight / 1000;
    const focal = dof.focalLength > 0 ? dof.focalLength / 1000 : (0.5 * sensor) / Math.tan(fovY / 2);
    const cu = this.cocUniforms;
    cu.tFocus.value = this.focus[1].texture;
    cu.uNear.value = ctx.near;
    cu.uFar.value = ctx.far;
    cu.uLensK.value = (focal * focal) / Math.max(dof.fStop, 0.5);
    cu.uFocalM.value = focal;
    cu.uPxPerM.value = halfH / sensor;
    // maxRadius is given in OUTPUT pixels; the gather runs at half internal resolution
    const maxCoc = Math.max(1, (dof.maxRadius * inH) / outH / 2);
    cu.uMaxCoc.value = maxCoc;

    const pu = this.prePass.uniforms;
    pu.tInput.value = input;
    pu.tDepth.value = ctx.depthTexture;
    (pu.uTexel.value as Vector2).set(1 / inW, 1 / inH);
    this.prePass.render(r, this.dofPre);

    const gu = this.gatherPass.uniforms;
    gu.tPre.value = this.dofPre.texture;
    (gu.uTexel.value as Vector2).set(1 / halfW, 1 / halfH);
    gu.uMaxCoc.value = maxCoc;
    gu.uRadScale.value = Math.max(0.5, (maxCoc * maxCoc) / (2 * Math.max(8, dof.samples)));
    gu.uFrame.value = this.lens.taa.enabled ? ctx.frame % 64 : 0;
    this.gatherPass.render(r, this.dofOut);

    const ku = this.dofCompPass.uniforms;
    ku.tInput.value = input;
    ku.tDof.value = this.dofOut.texture;
    ku.tDepth.value = ctx.depthTexture;
    this.dofCompPass.render(r, this.dofComp);
    return this.dofComp.texture;
  }

  dispose(): void {
    for (const t of [...this.motion, ...this.hist, ...this.focus, this.dofPre, this.dofOut, this.dofComp, this.tiles, this.neighbor]) t.dispose();
    for (const p of [this.motionPass, this.taaPass, this.focusPass, this.prePass, this.gatherPass, this.dofCompPass, this.tilePass, this.neighborPass, this.finalPass, this.debugPass]) p.dispose();
  }
}

// ---------------------------------------------------------------------------------------------
// Finish effect (after bloom): exposure, grading, film
// ---------------------------------------------------------------------------------------------

export class LensFinishEffect implements Effect {
  readonly name = 'lens.finish';
  needsReset = true;
  private readonly lens: Lens;
  private readonly lum = rt(64, 64, false);
  private readonly red8 = rt(8, 8, false);
  private readonly red1 = rt(1, 1, false);
  private readonly ae: [WebGLRenderTarget, WebGLRenderTarget] = [rt(1, 1, false), rt(1, 1, false)];
  private readonly streakA = rt(1, 1);
  private readonly streakB = rt(1, 1);
  private readonly lumPass: FullscreenPass;
  private readonly reducePass: FullscreenPass;
  private readonly adaptPass: FullscreenPass;
  private readonly streakPre: FullscreenPass;
  private readonly streakBlur: FullscreenPass;
  private readonly pass: FullscreenPass;
  private readonly wb = new Matrix3();
  private readonly tmp3 = new Matrix3();
  private wbKey = NaN;
  private lastFrame = -10;
  private readonly gammaInv = new Vector3();

  constructor(lens: Lens) {
    this.lens = lens;
    this.lumPass = new FullscreenPass({ fragmentShader: AE_LUM_FRAG, uniforms: { tInput: { value: null }, uCenter: { value: 0.5 }, uRange: { value: new Vector2(-16, 16) } } });
    this.reducePass = new FullscreenPass({ fragmentShader: AE_REDUCE_FRAG, uniforms: { tInput: { value: null } } });
    this.adaptPass = new FullscreenPass({
      fragmentShader: AE_ADAPT_FRAG,
      uniforms: {
        tSum: { value: null }, tPrev: { value: null }, uUp: { value: 0.1 }, uDown: { value: 0.05 }, uReset: { value: 1 },
        uKeyLog: { value: Math.log2(0.18) }, uPipeLog: { value: 0 }, uStrength: { value: 1 }, uComp: { value: 0 }, uEv: { value: new Vector2(-4, 4) },
      },
    });
    this.streakPre = new FullscreenPass({ fragmentShader: STREAK_PREFILTER_FRAG, uniforms: { tInput: { value: null }, uTexel: { value: new Vector2() }, uThreshold: { value: 2 } } });
    this.streakBlur = new FullscreenPass({ fragmentShader: STREAK_BLUR_FRAG, uniforms: { tInput: { value: null }, uStep: { value: 1 } } });
    this.pass = new FullscreenPass({
      fragmentShader: FINISH_FRAG,
      uniforms: {
        tInput: { value: null }, tExposure: { value: null }, tStreak: { value: null },
        uAutoExposure: { value: 0 }, uStreak: { value: 0 }, uStreakTint: { value: new Vector3() },
        uWhiteBalance: { value: new Matrix3() }, uLift: { value: new Vector3() }, uGammaInv: { value: new Vector3(1, 1, 1) }, uGain: { value: new Vector3(1, 1, 1) },
        uContrast: { value: 1 }, uSaturation: { value: 1 }, uCA: { value: 0 }, uVignette: { value: 0 }, uVignetteRound: { value: 0.5 },
        uAspect: { value: new Vector2(1, 1) }, uGrain: { value: 0 }, uGrainSize: { value: 1.5 }, uFrame: { value: 0 },
      },
    });
  }

  get enabled(): boolean {
    const l = this.lens;
    if (!l.enabled) return false;
    const g = l.grading, f = l.film;
    return l.exposure.auto || g.temperature !== 0 || g.tint !== 0 || g.contrast !== 1 || g.saturation !== 1 ||
      g.lift.x !== 0 || g.lift.y !== 0 || g.lift.z !== 0 || g.gamma.x !== 1 || g.gamma.y !== 1 || g.gamma.z !== 1 ||
      g.gain.x !== 1 || g.gain.y !== 1 || g.gain.z !== 1 ||
      f.chromaticAberration > 0 || f.vignette > 0 || f.grain > 0 || l.effectiveStreak > 0;
  }
  set enabled(v: boolean) { this.lens.enabled = v; }

  prepare(): void {
    this.lens.ensureOrder();
    // the LUT lives in core's output pass (after tone mapping)
    const g = this.lens.grading, p = this.lens.pipeline;
    if (p.outputLut !== g.lut) p.outputLut = g.lut;
    p.outputLutIntensity = g.lutIntensity;
  }

  render(ctx: FrameContext, input: Texture, output: WebGLRenderTarget): void {
    const lens = this.lens;
    const r: WebGLRenderer = ctx.renderer;
    const ex = lens.exposure, g = lens.grading, f = lens.film;
    if (!lens.main.enabled) lens.updateStats(ctx);
    const reset = this.needsReset || ctx.frame !== this.lastFrame + 1;
    const began = lens.timer.begin('lens.finish');

    if (ex.auto) {
      const lu = this.lumPass.uniforms;
      lu.tInput.value = input;
      lu.uCenter.value = ex.centerWeight;
      this.lumPass.render(r, this.lum);
      this.reducePass.uniforms.tInput.value = this.lum.texture;
      this.reducePass.render(r, this.red8);
      this.reducePass.uniforms.tInput.value = this.red8.texture;
      this.reducePass.render(r, this.red1);
      const au = this.adaptPass.uniforms;
      const dt = Math.max(ctx.delta, 0);
      au.tSum.value = this.red1.texture;
      au.tPrev.value = this.ae[1].texture;
      au.uUp.value = 1 - Math.exp(-dt * ex.speedUp);
      au.uDown.value = 1 - Math.exp(-dt * ex.speedDown);
      au.uReset.value = reset ? 1 : 0;
      au.uKeyLog.value = Math.log2(Math.max(ex.key, 1e-4));
      au.uPipeLog.value = Math.log2(Math.max(lens.pipeline.exposure, 1e-6));
      au.uStrength.value = ex.strength;
      au.uComp.value = ex.compensation;
      (au.uEv.value as Vector2).set(ex.minEv, ex.maxEv);
      this.adaptPass.render(r, this.ae[0]);
      const t = this.ae[0];
      this.ae[0] = this.ae[1];
      this.ae[1] = t;
    }

    if (this.lens.effectiveStreak > 0) {
      const w = Math.max(1, Math.ceil(ctx.width / 2)), h = Math.max(1, Math.ceil(ctx.height / 4));
      resize(this.streakA, w, h);
      resize(this.streakB, w, h);
      const su = this.streakPre.uniforms;
      su.tInput.value = input;
      (su.uTexel.value as Vector2).set(1 / ctx.width, 1 / ctx.height);
      su.uThreshold.value = f.streakThreshold;
      this.streakPre.render(r, this.streakA);
      const bu = this.streakBlur.uniforms;
      let a = this.streakA, b = this.streakB;
      for (const step of STREAK_STEPS) {
        bu.tInput.value = a.texture;
        bu.uStep.value = step;
        this.streakBlur.render(r, b);
        const t = a; a = b; b = t;
      }
      this.pass.uniforms.tStreak.value = a.texture;
    }

    const u = this.pass.uniforms;
    const key = g.temperature * 1000 + g.tint;
    if (key !== this.wbKey) {
      this.wbKey = key;
      whiteBalance(g.temperature, g.tint, this.wb, this.tmp3);
      (u.uWhiteBalance.value as Matrix3).copy(this.wb);
    }
    u.tInput.value = input;
    u.tExposure.value = this.ae[1].texture;
    u.uAutoExposure.value = ex.auto ? 1 : 0;
    u.uStreak.value = this.lens.effectiveStreak;
    (u.uStreakTint.value as Vector3).copy(f.streakTint);
    (u.uLift.value as Vector3).copy(g.lift);
    (u.uGammaInv.value as Vector3).set(1 / Math.max(g.gamma.x, 1e-3), 1 / Math.max(g.gamma.y, 1e-3), 1 / Math.max(g.gamma.z, 1e-3));
    (u.uGain.value as Vector3).copy(g.gain);
    u.uContrast.value = g.contrast;
    u.uSaturation.value = g.saturation;
    u.uCA.value = f.chromaticAberration * 0.03;
    u.uVignette.value = f.vignette;
    u.uVignetteRound.value = f.vignetteRoundness;
    (u.uAspect.value as Vector2).set(ctx.width / ctx.height, 1);
    u.uGrain.value = f.grain;
    u.uGrainSize.value = Math.max(1, f.grainSize);
    u.uFrame.value = ctx.frame % 4096;
    this.pass.render(r, output);
    if (began) lens.timer.end();
    this.needsReset = false;
    this.lastFrame = ctx.frame;
    void this.gammaInv;
  }

  dispose(): void {
    for (const t of [this.lum, this.red8, this.red1, ...this.ae, this.streakA, this.streakB]) t.dispose();
    for (const p of [this.lumPass, this.reducePass, this.adaptPass, this.streakPre, this.streakBlur, this.pass]) p.dispose();
  }
}
