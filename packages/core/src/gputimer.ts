/**
 * Whole-frame GPU time for NextGenPipeline, via EXT_disjoint_timer_query_webgl2.
 *
 * WebGL cannot nest TIME_ELAPSED queries, and plugins (Lens, Lumina, Atmos) run their own
 * per-pass timers inside the frame. To measure the frame without breaking them, the timer
 * multiplexes: it wraps `beginQuery` / `endQuery` / `getQueryParameter` on the context (instance
 * properties, installed once, only while a governor uses the timer). While a frame is measured,
 * a foreign TIME_ELAPSED query pauses the frame's own segment and resumes it when it ends; the
 * frame total is the sum of its own segments plus those foreign queries (their results are
 * captured when either side reads them). Plugins see no difference. Results arrive a few frames
 * late; disjoint frames are dropped.
 */
import type { WebGLRenderer } from 'three';

interface TimerExt { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number }

interface FrameRec {
  own: WebGLQuery[];
  foreign: WebGLQuery[];
}

type GL = WebGL2RenderingContext & { __ngTimer?: GpuFrameTimer };

export class GpuFrameTimer {
  readonly available: boolean;
  /** Last measured GPU frame time (ms), or -1 before the first result. */
  lastMs = -1;
  /** Count of results received. */
  samples = 0;

  private readonly gl: GL;
  private readonly ext: TimerExt | null;
  private readonly pool: WebGLQuery[] = [];
  private readonly pending: FrameRec[] = [];
  private readonly captured = new Map<WebGLQuery, number>();
  private readonly watched = new Set<WebGLQuery>();
  private cur: FrameRec | null = null;
  private seg: WebGLQuery | null = null;
  private foreignActive: WebGLQuery | null = null;
  private origBegin!: (target: number, q: WebGLQuery) => void;
  private origEnd!: (target: number) => void;
  private origGetParam!: (q: WebGLQuery, pname: number) => unknown;
  private origGetQuery!: (target: number, pname: number) => WebGLQuery | null;
  private installed = false;

  constructor(renderer: WebGLRenderer) {
    this.gl = renderer.getContext() as GL;
    this.ext = this.gl.getExtension('EXT_disjoint_timer_query_webgl2') as TimerExt | null;
    this.available = this.ext !== null;
  }

  private install(): void {
    if (this.installed || !this.ext) return;
    const gl = this.gl;
    if (gl.__ngTimer && gl.__ngTimer !== this) { (this as { available: boolean }).available = false; return; }
    gl.__ngTimer = this;
    this.installed = true;
    this.origBegin = gl.beginQuery.bind(gl);
    this.origEnd = gl.endQuery.bind(gl);
    this.origGetParam = gl.getQueryParameter.bind(gl);
    this.origGetQuery = gl.getQuery.bind(gl);
    const T = this.ext.TIME_ELAPSED_EXT;
    gl.beginQuery = (target: number, q: WebGLQuery) => {
      if (target === T && this.cur && this.seg && !this.foreignActive) {
        this.origEnd(T);
        this.cur.own.push(this.seg);
        this.seg = null;
        this.origBegin(target, q);
        this.foreignActive = q;
        this.cur.foreign.push(q);
        this.watched.add(q);
        this.captured.delete(q);
        return;
      }
      if (this.watched.has(q) && !this.captured.has(q)) this.captured.set(q, -1); // reused before we saw the result
      this.origBegin(target, q);
    };
    gl.endQuery = (target: number) => {
      this.origEnd(target);
      if (target === T && this.foreignActive) {
        this.foreignActive = null;
        if (this.cur) this.beginSeg();
      }
    };
    // our own open segment is invisible to others (Lens checks CURRENT_QUERY before timing)
    gl.getQuery = (target: number, pname: number) => {
      const q = this.origGetQuery(target, pname);
      return q !== null && q === this.seg ? null : q;
    };
    gl.getQueryParameter = ((q: WebGLQuery, pname: number) => {
      const v = this.origGetParam(q, pname);
      if (pname === gl.QUERY_RESULT && this.watched.has(q) && !this.captured.has(q)) this.captured.set(q, v as number);
      return v;
    }) as typeof gl.getQueryParameter;
  }

  private beginSeg(): void {
    const q = this.pool.pop() ?? this.gl.createQuery();
    if (!q) return;
    this.origBegin(this.ext!.TIME_ELAPSED_EXT, q);
    this.seg = q;
  }

  /** Start measuring a frame (no-op if another TIME_ELAPSED query is open or one is pending). */
  begin(): void {
    if (!this.available || this.cur) return;
    this.install();
    if (!this.installed) return;
    if (this.pending.length > 12) return; // results lag: don't pile up
    const gl = this.gl;
    if (this.origGetQuery(this.ext!.TIME_ELAPSED_EXT, gl.CURRENT_QUERY)) return;
    this.cur = { own: [], foreign: [] };
    this.beginSeg();
  }

  end(): void {
    const rec = this.cur;
    if (!rec) return;
    if (this.seg) {
      this.origEnd(this.ext!.TIME_ELAPSED_EXT);
      rec.own.push(this.seg);
      this.seg = null;
    }
    this.cur = null;
    if (this.foreignActive) {
      // a plugin left its query open across the frame end: cannot attribute; drop this frame
      this.recycle(rec);
      return;
    }
    this.pending.push(rec);
  }

  /** Collect finished results. Returns the newest frame time (ms) or -1 if nothing new. */
  poll(): number {
    if (!this.installed || this.pending.length === 0) return -1;
    const gl = this.gl;
    const disjoint = gl.getParameter(this.ext!.GPU_DISJOINT_EXT) as boolean;
    let newest = -1;
    while (this.pending.length > 0) {
      const rec = this.pending[0];
      let ready = true;
      for (const q of rec.own) if (!this.origGetParam(q, gl.QUERY_RESULT_AVAILABLE)) { ready = false; break; }
      if (!ready) break;
      let ns = 0;
      let valid = !disjoint;
      for (const q of rec.own) ns += this.origGetParam(q, gl.QUERY_RESULT) as number;
      for (const q of rec.foreign) {
        let v = this.captured.get(q);
        if (v === undefined) {
          if (!this.origGetParam(q, gl.QUERY_RESULT_AVAILABLE)) { ready = false; break; }
          v = this.origGetParam(q, gl.QUERY_RESULT) as number;
        }
        if (v < 0) valid = false; else ns += v;
      }
      if (!ready) break;
      this.pending.shift();
      this.recycle(rec);
      if (valid) {
        newest = ns / 1e6;
        this.lastMs = newest;
        this.samples++;
      }
    }
    return newest;
  }

  private recycle(rec: FrameRec): void {
    for (const q of rec.own) this.pool.push(q);
    for (const q of rec.foreign) { this.watched.delete(q); this.captured.delete(q); }
  }

  /** Restore the context's original query functions. */
  dispose(): void {
    if (!this.installed) return;
    const gl = this.gl as unknown as Record<string, unknown>;
    // the wrappers are instance properties: deleting them re-exposes the prototype methods
    delete gl.beginQuery;
    delete gl.endQuery;
    delete gl.getQueryParameter;
    delete gl.getQuery;
    delete gl.__ngTimer;
    this.installed = false;
    for (const q of this.pool) this.gl.deleteQuery(q);
    this.pool.length = 0;
  }
}
