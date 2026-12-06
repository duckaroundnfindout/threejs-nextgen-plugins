/**
 * Optional GPU timings via EXT_disjoint_timer_query_webgl2 (no stalls: results are polled later).
 * Allocation-free after warm-up. The first few samples of every name are dropped (they include
 * driver shader compilation), then an EMA is kept. Note: TIME_ELAPSED measures GPU wall time, so
 * other GPU work running concurrently (another tab / app) inflates the numbers.
 */
import type { WebGLRenderer } from 'three';

interface TimerExt { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number }
interface Slot { name: string; q: WebGLQuery | null }

const RING = 64;
const WARMUP = 3;

export class GpuTimer {
  private gl: WebGL2RenderingContext;
  private ext: TimerExt | null;
  private readonly ring: Slot[] = Array.from({ length: RING }, () => ({ name: '', q: null }));
  private head = 0; // oldest pending
  private count = 0;
  private readonly pool: WebGLQuery[] = [];
  private active: WebGLQuery | null = null;
  private activeName = '';
  private readonly seen = new Map<string, number>();
  readonly ms = new Map<string, number>();
  enabled = true;

  constructor(renderer: WebGLRenderer) {
    this.gl = renderer.getContext() as WebGL2RenderingContext;
    this.ext = this.gl.getExtension('EXT_disjoint_timer_query_webgl2') as TimerExt | null;
  }

  get available(): boolean { return this.ext !== null; }

  begin(name: string): void {
    if (!this.ext || !this.enabled || this.active || this.count >= RING) return;
    const q = this.pool.pop() ?? this.gl.createQuery();
    if (!q) return;
    this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, q);
    this.active = q;
    this.activeName = name;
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
      this.ms.set(slot.name, prev === undefined ? v : prev + (v - prev) * 0.1);
    }
  }
}
