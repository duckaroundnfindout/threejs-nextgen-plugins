/**
 * Quality tiers, GPU tier detection and the automatic quality governor.
 *
 *   const gov = pipeline.autoQuality({ targetFps: 60 });   // one call
 *
 * 1. Startup: {@link detectGpuTier} classifies the GPU (renderer string heuristics + a ~10-30 ms
 *    fragment micro-benchmark) into a {@link QualityTier} and every registered
 *    {@link QualityScalable} is set to it.
 * 2. Every frame the governor measures GPU frame time (EXT_disjoint_timer_query_webgl2, see
 *    `GpuFrameTimer`) or, without timer queries, the frame interval. It drives
 *    `pipeline.renderScale` first (fine, cheap to change) and steps tiers only when the render
 *    scale is pinned at its bound. Hysteresis: separate down/up thresholds, sustained-condition
 *    timers, a settle period after every change, and exponential back-off for up-steps that
 *    had to be undone (no oscillation).
 *
 * Plugins adopt tiers by implementing {@link QualityScalable}: an `Effect` added to the pipeline
 * that has `setQualityTier` is picked up automatically; other objects (e.g. a Horde instance)
 * call `pipeline.registerScalable(obj)`. `setQualityTier` must be idempotent and cheap to call
 * repeatedly; it may trigger shader recompiles (the governor ignores the frames that follow).
 */
import { HalfFloatType, Mesh, OrthographicCamera, PlaneGeometry, RGBAFormat, RawShaderMaterial, GLSL3, WebGLRenderTarget } from 'three';
import type { WebGLRenderer } from 'three';
import { GpuFrameTimer } from './gputimer';

export type QualityTier = 'potato' | 'low' | 'medium' | 'high' | 'ultra';
/** Tiers from cheapest to most expensive. */
export const QUALITY_TIERS: readonly QualityTier[] = ['potato', 'low', 'medium', 'high', 'ultra'];

/** Implemented by anything whose cost can be traded for quality (effects, crowds, ...). */
export interface QualityScalable {
  /** Apply a tier. Idempotent; called at startup and whenever the governor changes tier. */
  setQualityTier(tier: QualityTier): void;
}

export interface GpuTierInfo {
  tier: QualityTier;
  /** UNMASKED_RENDERER_WEBGL (or the masked renderer string). */
  renderer: string;
  mobile: boolean;
  software: boolean;
  /** Benchmark: fragment throughput in Mpixel-iterations per ms (higher = faster), 0 if skipped. */
  score: number;
  /** Benchmark wall time in ms (blocking). */
  benchmarkMs: number;
  /** Tier implied by the renderer string alone (cap / hint), or null. */
  rendererTier: QualityTier | null;
  /** Tier implied by the benchmark alone, or null. */
  benchmarkTier: QualityTier | null;
}

const tierIndex = (t: QualityTier): number => QUALITY_TIERS.indexOf(t);
const minTier = (a: QualityTier, b: QualityTier): QualityTier => (tierIndex(a) < tierIndex(b) ? a : b);

/** Renderer-string heuristics: returns a cap for known weak GPUs, a hint for known strong ones. */
function classifyRenderer(r: string, mobile: boolean): { cap: QualityTier; hint: QualityTier | null; software: boolean } {
  const s = r.toLowerCase();
  if (/swiftshader|llvmpipe|softpipe|software|basic render|microsoft basic/.test(s)) return { cap: 'potato', hint: 'potato', software: true };
  let cap: QualityTier = 'ultra';
  let hint: QualityTier | null = null;
  if (/mali-[2-4]\d\d|mali-t|adreno \(tm\) [2-4]\d\d|powervr|sgx|videocore/.test(s)) { cap = 'potato'; hint = 'potato'; }
  else if (/adreno \(tm\) 5\d\d|mali-g(3|5)\d/.test(s)) { cap = 'low'; hint = 'low'; }
  else if (/adreno \(tm\) [6-7]\d\d|mali-g[6-9]\d|mali-g7\d\d|xclipse|apple gpu/.test(s)) { cap = 'medium'; hint = 'low'; }
  else if (/intel.*(hd graphics|uhd graphics)/.test(s) && !/arc/.test(s)) { cap = 'low'; hint = 'low'; }
  else if (/intel.*(iris|xe)/.test(s) && !/arc/.test(s)) { cap = 'medium'; hint = 'low'; }
  else if (/apple m\d/.test(s)) { hint = /max|ultra/.test(s) ? 'high' : 'medium'; }
  else if (/rtx (40|50)\d\d|rx (79|9\d)\d\d/.test(s)) hint = 'ultra';
  else if (/rtx|rx (6|7)\d\d\d|radeon pro w7/.test(s)) hint = 'high';
  else if (/gtx (9|10|16)\d\d|rx (4|5)\d\d|rx 5\d\d\d|vega/.test(s)) hint = 'medium';
  if (mobile) cap = minTier(cap, 'medium');
  return { cap, hint, software: false };
}

/** @internal Shared with the SlowGpuEffect debug effect (same loop = same calibration). */
export const BENCH_FRAG = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 o;
uniform int uIter;
void main() {
  vec2 p = vUv * 7.31;
  vec3 a = vec3(0.0);
  for (int i = 0; i < uIter; i++) {
    p = fract(p * 1.37 + vec2(0.11, 0.07)) * 2.0 - 1.0;
    a += vec3(sin(p.x * 3.1 + a.y), cos(p.y * 2.7 + a.z), sin(dot(p, p) + a.x)) * 0.25;
  }
  o = vec4(a, 1.0);
}`;
/** @internal */
export const BENCH_VERT = /* glsl */ `
in vec3 position;
out vec2 vUv;
void main() { vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
// Score = Mpixel-iterations per ms of the loop above, timed on single draws long enough (>= 2 ms)
// that CPU / driver overhead does not matter. Reference: RTX 4090 (headless Chrome, ANGLE/GL)
// measured 350-960 while other GPU jobs were running; BENCH_REF is the uncontended estimate.
// Thresholds are fractions of it, set from published FP32 throughput ratios (RTX 3060 ~0.16x,
// GTX 1060 ~0.05x, Iris Xe ~0.025x, UHD 620 ~0.005x of a 4090). Only the 4090 point is
// measured; the other bands are estimates. Second measured point: Radeon 610M iGPU (2 CUs,
// ~0.007x the 4090's FP32) scores 11 -> 'low'; the governor then held 60 fps at low@0.75 (Horde)
// and potato@0.60 (Horde + Lens), so the band edges look right to within one tier. Because a busy GPU under-scores, a renderer string
// that identifies a strong GPU limits the drop to one tier below its hint.
const BENCH_REF = 1000;
const BENCH_THRESH: Array<[number, QualityTier]> = [[0.3, 'ultra'], [0.1, 'high'], [0.035, 'medium'], [0.01, 'low']];

/**
 * Classify the GPU. Blocking (~10-30 ms with the benchmark: it syncs with readPixels).
 * The final tier is the benchmark tier, capped by renderer-string knowledge of weak / mobile
 * GPUs; without a usable benchmark the renderer hint (or 'medium') is used.
 */
export function detectGpuTier(renderer: WebGLRenderer, options: { benchmark?: boolean } = {}): GpuTierInfo {
  const gl = renderer.getContext() as WebGL2RenderingContext;
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const str = String((dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)) ?? '');
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const mobile = /android|iphone|ipad|ipod|mobile/i.test(ua);
  const cls = classifyRenderer(str, mobile);
  const info: GpuTierInfo = {
    tier: 'medium', renderer: str, mobile, software: cls.software, score: 0, benchmarkMs: 0,
    rendererTier: cls.hint, benchmarkTier: null,
  };
  if (options.benchmark !== false && !cls.software) {
    const t0 = performance.now();
    try {
      info.score = benchmark(renderer);
    } catch {
      info.score = 0;
    }
    info.benchmarkMs = performance.now() - t0;
    if (info.score > 0) {
      const rel = info.score / BENCH_REF;
      info.benchmarkTier = 'potato';
      for (const [k, t] of BENCH_THRESH) if (rel >= k) { info.benchmarkTier = t; break; }
    }
  }
  let base = info.benchmarkTier ?? cls.hint ?? 'medium';
  if (cls.hint && info.benchmarkTier) {
    const floor = Math.max(0, tierIndex(cls.hint) - 1);
    if (tierIndex(base) < floor) base = QUALITY_TIERS[floor];
  }
  info.tier = minTier(base, cls.cap);
  return info;
}

/**
 * @internal Fragment throughput of BENCH_FRAG in Mpixel-iterations per ms (blocking, ~10-30 ms).
 * Used by detectGpuTier and to calibrate SlowGpuEffect.
 */
export function benchmark(renderer: WebGLRenderer): number {
  const size = 512;
  const target = new WebGLRenderTarget(size, size, { type: HalfFloatType, format: RGBAFormat, depthBuffer: false });
  const mat = new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: BENCH_VERT, fragmentShader: BENCH_FRAG, uniforms: { uIter: { value: 4 } }, depthTest: false, depthWrite: false });
  const mesh = new Mesh(new PlaneGeometry(2, 2), mat);
  mesh.frustumCulled = false;
  const cam = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const px = new Uint16Array(4);
  const prevTarget = renderer.getRenderTarget();
  const prevAuto = renderer.autoClear;
  renderer.autoClear = false;
  renderer.setRenderTarget(target);
  // one draw, synchronised with a 1-pixel readback
  const run = (iter: number): number => {
    mat.uniforms.uIter.value = iter;
    const t0 = performance.now();
    renderer.render(mesh, cam);
    renderer.readRenderTargetPixels(target, 0, 0, 1, 1, px);
    return performance.now() - t0;
  };
  let score = 0;
  try {
    run(4); // compile + warm up
    let iter = 256;
    let ms = run(iter);
    // grow the per-draw work until a draw takes >= 3 ms (bounded)
    while (ms < 3 && iter < 262144) {
      iter *= ms < 0.75 ? 8 : 4;
      ms = run(iter);
    }
    // time = sync overhead + k * iter: the slope between two work sizes cancels the overhead
    // (the 1-pixel readback alone costs ~1-1.5 ms on desktop drivers)
    const lo = iter >> 2;
    const a = Math.min(run(lo), run(lo));
    const b = ms > 12 ? ms : Math.min(ms, run(iter));
    let k = (b - a) / (iter - lo);
    if (!(k > 0)) k = b / iter;
    score = (size * size) / 1e6 / k;
  } finally {
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAuto;
    target.dispose();
    mat.dispose();
    mesh.geometry.dispose();
  }
  return score;
}

// ---------------------------------------------------------------------------------------------
// Governor
// ---------------------------------------------------------------------------------------------

export interface AutoQualityOptions {
  /** Frame rate to hold. Default 60. */
  targetFps?: number;
  /** Starting tier, or 'auto' (detectGpuTier). Default 'auto'. */
  tier?: QualityTier | 'auto';
  /** Lowest / highest tier the governor may use. Default potato / ultra. */
  minTier?: QualityTier;
  maxTier?: QualityTier;
  /** Render-scale range. Default: [0.5, 1] with an upscaler effect (Lens), [0.7, 1] without. */
  minRenderScale?: number;
  maxRenderScale?: number;
  /** Let the governor change tiers (not just render scale). Default true. */
  adaptTiers?: boolean;
  /** Use GPU timer queries when available. Default true. */
  gpuTimer?: boolean;
  /** Run the GPU micro-benchmark for the starting tier. Default true. */
  benchmark?: boolean;
  /** Called after every change the governor makes. */
  onChange?(governor: QualityGovernor, action: string): void;
}

export interface QualityGovernorStats {
  /** Smoothed GPU frame time (ms), -1 when unavailable. */
  gpuMs: number;
  /** Smoothed frame interval (ms). */
  frameMs: number;
  /** Cost / budget (1 = exactly on budget). */
  load: number;
  /** 'gpu' = timer queries, 'cpu' = frame interval only. */
  source: 'gpu' | 'cpu';
  changes: number;
  lastAction: string;
  /**
   * What limits the frame rate: 'gpu' (over budget: the governor cuts), 'cpu' (frames missed with
   * the GPU mostly idle: the governor holds), 'none'.
   */
  bound: 'gpu' | 'cpu' | 'none';
}

/** Minimal view of the pipeline the governor needs (avoids a circular type import). */
export interface GovernedPipeline {
  renderScale: number;
  targetFps: number | undefined;
  readonly renderer: WebGLRenderer;
  setQualityTier(tier: QualityTier): void;
  readonly qualityTier: QualityTier;
  hasUpscaler(): boolean;
}

const SCALE_STEP = 0.05;
const quant = (s: number): number => Math.round(s / SCALE_STEP) * SCALE_STEP;

/** Per-tier starting render scale (with / without an upscaler). */
const START_SCALE: Record<QualityTier, [number, number]> = {
  potato: [0.5, 0.7], low: [0.6, 0.8], medium: [0.75, 0.9], high: [0.9, 1], ultra: [1, 1],
};

/** The render scale a tier starts at (what `autoQuality` uses; handy for fixed tiers). */
export function tierRenderScale(tier: QualityTier, upscaler: boolean): number {
  return START_SCALE[tier][upscaler ? 0 : 1];
}

export class QualityGovernor {
  enabled = true;
  targetFps: number;
  readonly gpu: GpuTierInfo | null;
  readonly stats: QualityGovernorStats = { gpuMs: -1, frameMs: 0, load: 0, source: 'cpu', changes: 0, lastAction: 'start', bound: 'none' };
  minTier: QualityTier;
  maxTier: QualityTier;
  adaptTiers: boolean;

  private readonly pipeline: GovernedPipeline;
  private readonly timer: GpuFrameTimer | null;
  private readonly opts: AutoQualityOptions;
  private lastNow = -1;
  private settle = 0;            // seconds to ignore after a change
  private overT = 0;
  private underT = 0;
  private sinceUp = 1e9;         // seconds since the last up-step
  private upBlock = 0;           // seconds up-steps stay blocked
  private upFails = 0;
  private frameCount = 0;

  constructor(pipeline: GovernedPipeline, options: AutoQualityOptions = {}) {
    this.pipeline = pipeline;
    this.opts = options;
    this.targetFps = options.targetFps ?? 60;
    this.minTier = options.minTier ?? 'potato';
    this.maxTier = options.maxTier ?? 'ultra';
    this.adaptTiers = options.adaptTiers ?? true;
    pipeline.targetFps = undefined; // the legacy proportional controller would fight us
    let tier: QualityTier;
    if (!options.tier || options.tier === 'auto') {
      this.gpu = detectGpuTier(pipeline.renderer, { benchmark: options.benchmark });
      tier = this.gpu.tier;
    } else {
      this.gpu = null;
      tier = options.tier;
    }
    tier = this.clampTier(tier);
    pipeline.setQualityTier(tier);
    pipeline.renderScale = this.clampScale(START_SCALE[tier][pipeline.hasUpscaler() ? 0 : 1]);
    const timer = options.gpuTimer === false ? null : new GpuFrameTimer(pipeline.renderer);
    this.timer = timer && timer.available ? timer : null;
    this.settle = 1.0; // shader compiles / warm-up
    this.stats.lastAction = `start ${tier} @ ${pipeline.renderScale.toFixed(2)}`;
  }

  get tier(): QualityTier { return this.pipeline.qualityTier; }
  get renderScale(): number { return this.pipeline.renderScale; }

  /** Render-scale bounds in effect now. */
  get minRenderScale(): number { return this.opts.minRenderScale ?? (this.pipeline.hasUpscaler() ? 0.5 : 0.7); }
  get maxRenderScale(): number { return this.opts.maxRenderScale ?? 1; }

  private clampTier(t: QualityTier): QualityTier {
    const i = Math.min(Math.max(tierIndex(t), tierIndex(this.minTier)), tierIndex(this.maxTier));
    return QUALITY_TIERS[i];
  }
  private clampScale(s: number): number {
    return Math.min(Math.max(quant(s), this.minRenderScale), this.maxRenderScale);
  }

  /** Force a tier (keeps governing from there). */
  setTier(t: QualityTier): void {
    this.pipeline.setQualityTier(this.clampTier(t));
    this.changed(`tier ${this.pipeline.qualityTier} (manual)`);
  }

  /** Called by the pipeline at the start of `render()`. */
  beginFrame(): void {
    if (!this.enabled) return;
    // measure every other frame: plenty for a controller that acts on ~0.5 s windows
    if (this.timer && (this.frameCount & 1) === 0) this.timer.begin();
  }

  /** Called by the pipeline at the end of `render()`. */
  endFrame(): void {
    this.frameCount++;
    const now = performance.now();
    const t = this.timer;
    t?.end();
    if (!this.enabled) { this.lastNow = now; return; }
    const dtMs = this.lastNow < 0 ? 1000 / this.targetFps : Math.min(now - this.lastNow, 250);
    this.lastNow = now;
    const dt = dtMs / 1000;
    const st = this.stats;
    st.frameMs = st.frameMs === 0 ? dtMs : st.frameMs + (dtMs - st.frameMs) * 0.1;
    if (t) {
      const g = t.poll();
      if (g >= 0) {
        // GPU time cannot really exceed the frame interval; when it does, TIME_ELAPSED counted
        // other contexts sharing the GPU (time-slicing): bound it by the measured interval
        const gb = Math.min(g, Math.max(st.frameMs, dtMs));
        st.gpuMs = st.gpuMs < 0 ? gb : st.gpuMs + (gb - st.gpuMs) * 0.15;
        st.source = 'gpu';
      }
    }
    this.sinceUp += dt;
    if (this.upBlock > 0) this.upBlock -= dt;
    if (this.settle > 0) {
      this.settle -= dt;
      this.overT = this.underT = 0;
      return;
    }
    const budget = 1000 / this.targetFps;
    const gpu = st.source === 'gpu' && st.gpuMs >= 0;
    // missing the frame rate is the ground truth; GPU time tells how much headroom there is
    const missed = st.frameMs > budget * 1.12;
    const gpuLoad = gpu ? st.gpuMs / budget : 0;
    st.load = gpu ? Math.max(gpuLoad, missed ? st.frameMs / budget : 0) : st.frameMs / budget;
    // missed frames while the GPU is mostly idle: the bottleneck is the CPU (or another GPU
    // client); cutting GPU quality would not help, so hold (neither step down nor up)
    const cpuBound = gpu && missed && gpuLoad < 0.75;
    st.bound = cpuBound ? 'cpu' : missed || gpuLoad > 0.92 ? 'gpu' : 'none';
    const over = (missed && !cpuBound) || (gpu && gpuLoad > 0.92);
    const under = gpu ? gpuLoad < 0.7 && !missed : st.frameMs < budget * 1.04;
    this.overT = over ? this.overT + dt : Math.max(0, this.overT - dt * 0.5);
    this.underT = under ? this.underT + dt : 0;

    if (this.overT > 0.5) this.stepDown(gpu ? st.gpuMs : st.frameMs, budget);
    // without GPU timing "on budget" carries no headroom information: probe upwards slowly
    else if (this.underT > (gpu ? 2 : 4) && this.upBlock <= 0) this.stepUp(gpu ? st.gpuMs : -1, budget);
  }

  private stepDown(costMs: number, budget: number): void {
    // an up-step that had to be undone soon after: back off further up-steps exponentially
    if (this.sinceUp < 4) {
      this.upFails = Math.min(this.upFails + 1, 6);
      this.upBlock = 4 * 2 ** this.upFails;
    }
    const p = this.pipeline;
    const s = p.renderScale;
    if (s > this.minRenderScale + 1e-3) {
      // pixel cost ~ scale^2: aim at 85 % of budget, at least one step, at most ~30 % of pixels
      const ratio = Math.min(Math.max((budget * 0.85) / Math.max(costMs, 1e-3), 0.7), 0.95);
      const next = Math.min(this.clampScale(s * Math.sqrt(ratio)), quant(s - SCALE_STEP));
      p.renderScale = Math.max(next, this.minRenderScale);
      this.changed(`scale ${s.toFixed(2)} -> ${p.renderScale.toFixed(2)}`);
      return;
    }
    if (this.adaptTiers && tierIndex(p.qualityTier) > tierIndex(this.minTier)) {
      const from = p.qualityTier;
      p.setQualityTier(QUALITY_TIERS[tierIndex(from) - 1]);
      // the cheaper tier frees time: give some resolution back
      p.renderScale = this.clampScale(s + 0.1);
      this.changed(`tier ${from} -> ${p.qualityTier}`);
      return;
    }
    this.overT = 0; // nothing left to cut
  }

  private stepUp(gpuMs: number, budget: number): void {
    const p = this.pipeline;
    const s = p.renderScale;
    if (s < this.maxRenderScale - 1e-3) {
      let next = quant(s + SCALE_STEP);
      if (gpuMs > 0) next = Math.max(next, Math.min(this.clampScale(s * Math.sqrt((budget * 0.8) / gpuMs)), quant(s + 0.15)));
      p.renderScale = Math.min(next, this.maxRenderScale);
      this.sinceUp = 0;
      this.changed(`scale ${s.toFixed(2)} -> ${p.renderScale.toFixed(2)}`);
      return;
    }
    // at full resolution with lots of headroom: try the next tier (GPU timing only; a cpu-only
    // probe would be blind)
    if (this.adaptTiers && gpuMs > 0 && gpuMs < budget * 0.55 && tierIndex(p.qualityTier) < tierIndex(this.maxTier)) {
      const from = p.qualityTier;
      p.setQualityTier(QUALITY_TIERS[tierIndex(from) + 1]);
      this.sinceUp = 0;
      this.changed(`tier ${from} -> ${p.qualityTier}`);
      return;
    }
    this.underT = 0;
  }

  private changed(action: string): void {
    this.stats.changes++;
    this.stats.lastAction = action;
    // tier changes may recompile shaders / reallocate targets: wait longer before judging
    this.settle = action.startsWith('tier') ? 1.2 : 0.6;
    this.overT = this.underT = 0;
    this.opts.onChange?.(this, action);
  }

  dispose(): void {
    this.enabled = false;
    this.timer?.dispose();
  }
}
