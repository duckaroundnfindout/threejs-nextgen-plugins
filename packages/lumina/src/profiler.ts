/**
 * Per-pass GPU timing via EXT_disjoint_timer_query_webgl2. Queries are pooled and read back a
 * few frames later (never stalls). Results are exponentially smoothed, in milliseconds.
 */
interface Pending {
  label: string;
  query: WebGLQuery;
  frame: number;
}

export class GpuProfiler {
  readonly results: Record<string, number> = {};
  enabled = true;
  private readonly gl: WebGL2RenderingContext;
  private readonly ext: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null;
  private readonly free: WebGLQuery[] = [];
  private readonly pending: Pending[] = [];
  private active: Pending | null = null;
  private frame = 0;
  private readonly lastSeen: Record<string, number> = {};

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.ext = gl.getExtension('EXT_disjoint_timer_query_webgl2') as { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null;
  }

  get supported(): boolean {
    return this.ext !== null;
  }

  begin(label: string): void {
    if (!this.ext || !this.enabled || this.active || this.pending.length > 64) return;
    const q = this.free.pop() ?? this.gl.createQuery();
    if (!q) return;
    this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, q);
    this.active = { label, query: q, frame: this.frame };
  }

  end(): void {
    if (!this.ext || !this.active) return;
    this.gl.endQuery(this.ext.TIME_ELAPSED_EXT);
    this.pending.push(this.active);
    this.active = null;
  }

  /** Collect finished queries. Call once per frame. */
  poll(): void {
    if (!this.ext) return;
    const gl = this.gl;
    const disjoint = gl.getParameter(this.ext.GPU_DISJOINT_EXT);
    const frameSums = new Map<string, number>();
    let n = 0;
    while (n < this.pending.length) {
      const p = this.pending[n];
      if (!gl.getQueryParameter(p.query, gl.QUERY_RESULT_AVAILABLE)) break;
      if (!disjoint) {
        const ns = gl.getQueryParameter(p.query, gl.QUERY_RESULT) as number;
        const key = p.frame + '|' + p.label;
        frameSums.set(key, (frameSums.get(key) ?? 0) + ns / 1e6);
      }
      this.free.push(p.query);
      n++;
    }
    if (n > 0) this.pending.splice(0, n);
    for (const [key, ms] of frameSums) {
      const k = key.slice(key.indexOf('|') + 1);
      const prev = this.results[k];
      this.results[k] = prev === undefined ? ms : prev * 0.9 + ms * 0.1;
      this.lastSeen[k] = this.frame;
    }
    // passes that stopped running (feature or tier switched off) drop out of the results
    for (const k in this.results) if (this.frame - (this.lastSeen[k] ?? this.frame) > 60) delete this.results[k];
    this.frame++;
  }

  /** Forget all smoothed values (e.g. after a quality-tier switch). */
  reset(): void {
    for (const k in this.results) delete this.results[k];
  }

  dispose(): void {
    for (const q of this.free) this.gl.deleteQuery(q);
    for (const p of this.pending) this.gl.deleteQuery(p.query);
    this.free.length = 0;
    this.pending.length = 0;
  }
}
