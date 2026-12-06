/**
 * Non-blocking GPU timings via EXT_disjoint_timer_query_webgl2. Results are polled frames later,
 * smoothed with an EMA. Queries cannot nest: a `begin` while another query is open is ignored
 * (so an outer frame-level timer and Lens's per-pass timers must not run at the same time).
 * Allocation-free after warm-up. TIME_ELAPSED is GPU wall time: concurrent GPU work from other
 * processes inflates it.
 */
import type { WebGLRenderer } from 'three';

interface TimerExt { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number }
interface Slot { name: string; q: WebGLQuery | null; frame: number }

const RING = 128;
const WARMUP = 4;

export class GpuTimer {
  private readonly gl: WebGL2RenderingContext;
  private readonly ext: TimerExt | null;
  private readonly ring: Slot[] = Array.from({ length: RING }, () => ({ name: '', q: null, frame: 0 }));
  private head = 0;
  private count = 0;
  private readonly pool: WebGLQuery[] = [];
  private active: WebGLQuery | null = null;
  private activeName = '';
  private readonly seen = new Map<string, number>();
  /** Smoothed milliseconds per section name. */
  readonly ms = new Map<string, number>();
  enabled = true;
  /** EMA factor for new samples. */
  smoothing = 0.05;

  constructor(renderer: WebGLRenderer) {
    this.gl = renderer.getContext() as WebGL2RenderingContext;
    this.ext = this.gl.getExtension('EXT_disjoint_timer_query_webgl2') as TimerExt | null;
  }

  get available(): boolean { return this.ext !== null; }
  get busy(): boolean { return this.active !== null; }

  begin(name: string): boolean {
    if (!this.ext || !this.enabled || this.active || this.count >= RING) return false;
    // another library may have a TIME_ELAPSED query open; never start a nested one
    if (this.gl.getQuery(this.ext.TIME_ELAPSED_EXT, this.gl.CURRENT_QUERY)) return false;
    const q = this.pool.pop() ?? this.gl.createQuery();
    if (!q) return false;
    this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, q);
    this.active = q;
    this.activeName = name;
    return true;
  }

  end(): void {
    if (!this.ext || !this.active) return;
    this.gl.endQuery(this.ext.TIME_ELAPSED_EXT);
    const slot = this.ring[(this.head + this.count) % RING];
    slot.name = this.activeName;
    slot.q = this.active;
    this.count++;
    this.active = null;
  }

  poll(): void {
    if (!this.ext) return;
    const gl = this.gl;
    const disjoint = gl.getParameter(this.ext.GPU_DISJOINT_EXT);
    while (this.count > 0) {
      const slot = this.ring[this.head];
      const q = slot.q!;
      if (!gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) break;
      const ns = gl.getQueryParameter(q, gl.QUERY_RESULT) as number;
      this.pool.push(q);
      slot.q = null;
      this.head = (this.head + 1) % RING;
      this.count--;
      if (disjoint) continue;
      const n = (this.seen.get(slot.name) ?? 0) + 1;
      this.seen.set(slot.name, n);
      if (n <= WARMUP) continue;
      const v = ns / 1e6;
      const prev = this.ms.get(slot.name);
      this.ms.set(slot.name, prev === undefined ? v : prev + (v - prev) * this.smoothing);
    }
  }

  get(name: string): number { return this.ms.get(name) ?? 0; }
}
