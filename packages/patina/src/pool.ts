/**
 * Small worker pool for the WASM generators. Jobs are queued FIFO and dispatched to idle
 * workers; workers are created lazily and terminated after a quiet period so an idle app holds
 * no threads.
 */
import type { Job, JobResult } from './worker';

export const WASM_URL = new URL('../wasm/patina.wasm', import.meta.url).href;

type DistJob = Job extends infer J ? (J extends Job ? Omit<J, 'id' | 'wasmUrl'> : never) : never;

interface Pending { job: Job; resolve: (r: JobResult) => void; reject: (e: unknown) => void; transfer: Transferable[] }

export class WorkerPool {
  readonly size: number;
  private workers: Worker[] = [];
  private idle: Worker[] = [];
  private queue: Pending[] = [];
  private running = new Map<Worker, Pending>();
  private nextId = 1;
  private idleTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(size = Math.max(2, Math.min(8, (navigator.hardwareConcurrency || 4) - 1))) {
    this.size = size;
  }

  run(job: DistJob, transfer: Transferable[] = []): Promise<JobResult> {
    return new Promise((resolve, reject) => {
      const full = { ...job, id: this.nextId++, wasmUrl: WASM_URL } as Job;
      this.queue.push({ job: full, resolve, reject, transfer });
      this.pump();
    });
  }

  private spawn(): Worker {
    const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (ev: MessageEvent<JobResult>) => {
      const p = this.running.get(w);
      this.running.delete(w);
      this.idle.push(w);
      p?.resolve(ev.data);
      this.pump();
    };
    w.onerror = (ev) => {
      const p = this.running.get(w);
      this.running.delete(w);
      this.idle.push(w);
      p?.reject(ev);
      this.pump();
    };
    this.workers.push(w);
    return w;
  }

  private pump(): void {
    if (this.idleTimer) { clearTimeout(this.idleTimer); this.idleTimer = null; }
    while (this.queue.length > 0) {
      let w = this.idle.pop();
      if (!w) {
        if (this.workers.length >= this.size) break;
        w = this.spawn();
      }
      const p = this.queue.shift()!;
      this.running.set(w, p);
      w.postMessage(p.job, p.transfer);
    }
    if (this.queue.length === 0 && this.running.size === 0) {
      this.idleTimer = setTimeout(() => this.terminate(), 4000);
    }
  }

  terminate(): void {
    for (const w of this.workers) w.terminate();
    this.workers = [];
    this.idle = [];
  }
}
