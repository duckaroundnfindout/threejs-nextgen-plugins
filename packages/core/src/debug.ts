/**
 * Debug effects. Not needed in production.
 *
 * {@link SlowGpuEffect} emulates a slower GPU on a fast one, so the quality governor
 * (`pipeline.autoQuality()`) can be exercised without the hardware: it burns a calibrated amount
 * of fragment work every frame, proportional to the internal pixel count (so lowering
 * `renderScale` helps, as on a real GPU) and to a per-tier factor (so cheaper tiers help).
 *
 *   pipeline.addEffect(new SlowGpuEffect(pipeline.renderer, { ms: 20 }));   // +20 ms at scale 1, 'high'
 */
import { GLSL3, Mesh, OrthographicCamera, PlaneGeometry, RawShaderMaterial, RGBAFormat, UnsignedByteType, WebGLRenderTarget } from 'three';
import type { WebGLRenderer } from 'three';
import type { Effect, FrameContext } from './index';
import { BENCH_FRAG, BENCH_VERT, benchmark, type QualityTier } from './quality';

export interface SlowGpuOptions {
  /** Extra GPU time per frame (ms) at renderScale 1 on the 'high' tier. Default 10. */
  ms?: number;
  /** Cost factor per tier (emulates cheaper tiers). Default potato 0.45 ... ultra 1.2. */
  tierCost?: Partial<Record<QualityTier, number>>;
  /**
   * Pace the CPU to the GPU (a 1-pixel readback of the previous frame's burn each frame), as a
   * presenting browser does through its swap chain. Headless Chrome does not: its rAF runs ahead
   * of a busy GPU and then stalls for seconds, which makes frame intervals meaningless. Default true.
   */
  sync?: boolean;
}

interface TimerExt { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number }

export class SlowGpuEffect implements Effect {
  readonly name = 'core.slowGpu';
  enabled = true;
  /** Extra GPU ms per frame at renderScale 1 on the 'high' tier. */
  ms: number;
  readonly tierCost: Record<QualityTier, number> = { potato: 0.45, low: 0.6, medium: 0.8, high: 1, ultra: 1.2 };
  /** Fragment throughput (Mpixel-iterations / ms): benchmarked, then corrected from timer queries. */
  score = 0;
  /** Burn time requested on the last frame (ms). */
  lastMs = 0;
  /** Burn time last measured with a timer query (ms), -1 if unavailable. */
  measuredMs = -1;
  sync: boolean;

  private readonly renderer: WebGLRenderer;
  private readonly target = new WebGLRenderTarget(1, 1, { format: RGBAFormat, type: UnsignedByteType, depthBuffer: false });
  private readonly mat = new RawShaderMaterial({ glslVersion: GLSL3, vertexShader: BENCH_VERT, fragmentShader: BENCH_FRAG, uniforms: { uIter: { value: 1 } }, depthTest: false, depthWrite: false });
  private readonly mesh = new Mesh(new PlaneGeometry(2, 2), this.mat);
  private readonly cam = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private tier: QualityTier = 'high';
  private ext: TimerExt | null | undefined;
  private readonly pending: Array<{ q: WebGLQuery; work: number }> = [];
  private readonly px = new Uint8Array(4);
  private drawn = false;

  constructor(renderer: WebGLRenderer, options: SlowGpuOptions = {}) {
    this.renderer = renderer;
    this.ms = options.ms ?? 10;
    this.sync = options.sync ?? true;
    Object.assign(this.tierCost, options.tierCost);
    this.mesh.frustumCulled = false;
  }

  /** Benchmark GPU throughput (blocking, ~10-30 ms). Runs automatically on first use. */
  calibrate(): void {
    this.score = benchmark(this.renderer);
  }

  setQualityTier(tier: QualityTier): void { this.tier = tier; }

  setSize(width: number, height: number): void { this.target.setSize(width, height); }

  prepare(ctx: FrameContext): void {
    if (this.ms <= 0) return;
    if (this.score <= 0) this.calibrate();
    if (!(this.score > 0)) return;
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (this.ext === undefined) this.ext = gl.getExtension('EXT_disjoint_timer_query_webgl2') as TimerExt | null;
    this.poll(gl);
    const mpx = (ctx.width * ctx.height) / 1e6;
    const frac = (ctx.width * ctx.height) / Math.max(1, ctx.outputWidth * ctx.outputHeight);
    this.lastMs = this.ms * frac * this.tierCost[this.tier];
    // ms * (Mpix-iter / ms) / Mpix = iterations; split into draws of <= ~4 ms (GPU watchdogs)
    const iter = Math.max(1, Math.round((this.lastMs * this.score) / mpx));
    const draws = Math.max(1, Math.ceil(this.lastMs / 4));
    const per = Math.max(1, Math.round(iter / draws));
    const ext = this.ext;
    let q: WebGLQuery | null = null;
    if (ext && this.pending.length < 4 && !gl.getQuery(ext.TIME_ELAPSED_EXT, gl.CURRENT_QUERY)) {
      q = gl.createQuery();
      if (q) gl.beginQuery(ext.TIME_ELAPSED_EXT, q);
    }
    const r = this.renderer;
    const prev = r.getRenderTarget();
    // waits for everything submitted so far, i.e. the previous frame (one frame in flight)
    if (this.sync && this.drawn) r.readRenderTargetPixels(this.target, 0, 0, 1, 1, this.px);
    this.drawn = true;
    r.setRenderTarget(this.target);
    this.mat.uniforms.uIter.value = per;
    for (let i = 0; i < draws; i++) r.render(this.mesh, this.cam);
    r.setRenderTarget(prev);
    if (q && ext) {
      gl.endQuery(ext.TIME_ELAPSED_EXT);
      this.pending.push({ q, work: per * draws * mpx });
    }
  }

  /** Closed loop: correct the throughput estimate from measured burn time. */
  private poll(gl: WebGL2RenderingContext): void {
    const ext = this.ext;
    if (!ext) return;
    while (this.pending.length > 0) {
      const p = this.pending[0];
      if (!gl.getQueryParameter(p.q, gl.QUERY_RESULT_AVAILABLE)) break;
      const ns = gl.getQueryParameter(p.q, gl.QUERY_RESULT) as number;
      const disjoint = gl.getParameter(ext.GPU_DISJOINT_EXT) as boolean;
      this.pending.shift();
      gl.deleteQuery(p.q);
      if (disjoint || !(ns > 0)) continue;
      this.measuredMs = ns / 1e6;
      const s = p.work / this.measuredMs;
      this.score += (s - this.score) * 0.25;
    }
  }

  dispose(): void {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    for (const p of this.pending) gl.deleteQuery(p.q);
    this.pending.length = 0;
    this.target.dispose();
    this.mat.dispose();
    this.mesh.geometry.dispose();
  }
}
