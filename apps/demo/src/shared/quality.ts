/**
 * One-line quality setup for demo pages:
 *
 *   setupQuality(demo, pipeline);   // after the plugins are installed
 *
 * URL params:
 *   quality=auto|potato|low|medium|high|ultra|off   default `auto` (pipeline.autoQuality)
 *   fps=60          governor target frame rate (default 60)
 *   scale=0.5       fixed render scale (fixed tiers only; default: the tier's starting scale)
 *   slowgpu=N       debug: emulate a slower GPU, +N ms of fragment work per frame at render
 *                   scale 1 / 'high' tier (core SlowGpuEffect); implies qtrace=1
 *   qtrace=1|2      debug: governor trace in window.__qtrace (shot.mjs --trace prints it):
 *                   every change, a sample every 2 s, worst frame interval after tier changes;
 *                   2 also samples screen luminance around tier changes (flash check; stalls)
 *
 * Shows `tier` and `scale` (plus `gpuMs` / `gov` while governing) in the stats HUD and adds a
 * "Quality" GUI folder.
 */
import { QUALITY_TIERS, SlowGpuEffect, tierRenderScale } from '@threejs-nextgen/core';
import type { NextGenPipeline, QualityGovernor, QualityTier } from '@threejs-nextgen/core';
import type { Demo } from './demo';

export type QualityMode = 'auto' | 'off' | QualityTier;

export interface SetupQualityOptions {
  /** Mode when the URL has no `quality=`. Default 'auto'. */
  default?: QualityMode;
  /** Governor target when the URL has no `fps=`. Default 60. */
  targetFps?: number;
  /** Called after every tier change (governor or GUI), e.g. to sync page knobs. */
  onTier?(tier: QualityTier): void;
}

export interface QualityControl {
  readonly mode: QualityMode;
  readonly governor: QualityGovernor | null;
  set(mode: QualityMode): void;
}

export function setupQuality(demo: Demo, pipeline: NextGenPipeline, options: SetupQualityOptions = {}): QualityControl {
  const q = new URLSearchParams(location.search);
  const modes: QualityMode[] = ['auto', 'off', ...QUALITY_TIERS];
  const asked = q.get('quality') as QualityMode | null;
  const state = {
    mode: (asked && modes.includes(asked) ? asked : options.default ?? 'auto') as QualityMode,
    targetFps: q.has('fps') ? Number(q.get('fps')) : options.targetFps ?? 60,
  };
  const slowMs = Number(q.get('slowgpu') ?? 0);
  const traceLevel = q.has('qtrace') ? Number(q.get('qtrace')) || 1 : slowMs > 0 ? 1 : 0;
  const slow = slowMs > 0 ? pipeline.addEffect(new SlowGpuEffect(pipeline.renderer, { ms: slowMs })) : null;

  // ---- trace -------------------------------------------------------------------------------
  const trace: string[] = [];
  const t0 = performance.now();
  const now = () => ((performance.now() - t0) / 1000).toFixed(1).padStart(5);
  let lastTier = pipeline.qualityTier;
  let hitchUntil = 0, hitchMax = 0, hitchFrom = '';
  let lumaFrames = 0;
  const lumas: number[] = [];
  let lumaCtx: CanvasRenderingContext2D | null = null;
  const describe = (g: QualityGovernor) =>
    `${g.tier}@${g.renderScale.toFixed(2)} gpu ${g.stats.gpuMs.toFixed(1)} frame ${g.stats.frameMs.toFixed(1)} ${g.stats.bound}${slow ? ` burn ${slow.lastMs.toFixed(1)}/${slow.measuredMs.toFixed(1)}` : ''}`;
  const tierChanged = (tier: QualityTier) => {
    if (tier === lastTier) return;
    hitchFrom = `${lastTier}->${tier}`;
    lastTier = tier;
    hitchUntil = performance.now() + 1500;
    hitchMax = 0;
    lumaFrames = traceLevel >= 2 ? 20 : 0;
    options.onTier?.(tier);
  };
  if (traceLevel > 0) {
    (window as unknown as { __qtrace: string[] }).__qtrace = trace;
    const render = pipeline.render.bind(pipeline);
    let last = -1;
    const lumaKeep: number[] = [];
    pipeline.render = (scene, camera) => {
      const t = performance.now();
      if (last >= 0 && t < hitchUntil) hitchMax = Math.max(hitchMax, t - last);
      else if (hitchFrom && t >= hitchUntil) {
        trace.push(`t=${now()}  worst frame within 1.5 s of ${hitchFrom}: ${hitchMax.toFixed(1)} ms (smoothed ${pipeline.qualityGovernor?.stats.frameMs.toFixed(1) ?? '-'})`);
        hitchFrom = '';
      }
      last = t;
      render(scene, camera);
      if (traceLevel >= 2) {
        // keep a rolling window of 5 frames before a change, then 20 after it
        lumaCtx ??= Object.assign(document.createElement('canvas'), { width: 16, height: 9 }).getContext('2d', { willReadFrequently: true });
        lumaCtx!.drawImage(pipeline.renderer.domElement, 0, 0, 16, 9);
        const d = lumaCtx!.getImageData(0, 0, 16, 9).data;
        let sum = 0;
        for (let i = 0; i < d.length; i += 4) sum += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
        const l = sum / (d.length / 4);
        if (lumaFrames > 0) {
          lumas.push(l);
          if (--lumaFrames === 0) {
            const seq = [...lumaKeep, ...lumas];
            let jump = 0;
            for (let i = 1; i < seq.length; i++) jump = Math.max(jump, Math.abs(seq[i] - seq[i - 1]));
            trace.push(`t=${now()}  luma around tier change: ${seq.map((v) => v.toFixed(0)).join(' ')}  max step ${jump.toFixed(1)}/255`);
            lumas.length = 0;
          }
        } else {
          lumaKeep.push(l);
          if (lumaKeep.length > 5) lumaKeep.shift();
        }
      }
    };
    setInterval(() => {
      const g = pipeline.qualityGovernor;
      if (g) trace.push(`t=${now()}  ~ ${describe(g)}`);
    }, 2000);
  }

  // ---- modes -------------------------------------------------------------------------------
  const onChange = (g: QualityGovernor, action: string) => {
    if (traceLevel > 0) trace.push(`t=${now()}  ${action.padEnd(22)} -> ${describe(g)}`);
    tierChanged(g.tier);
  };
  const set = (mode: QualityMode) => {
    state.mode = mode;
    if (mode === 'auto') {
      const g = pipeline.autoQuality({ targetFps: state.targetFps, onChange });
      if (traceLevel > 0 && g) {
        const gpu = g.gpu;
        trace.push(`t=${now()}  ${g.stats.lastAction}${gpu ? `  (detected ${gpu.tier}: "${gpu.renderer}" score ${gpu.score.toFixed(0)} bench ${gpu.benchmarkTier} renderer ${gpu.rendererTier})` : ''}${slow ? `  slowgpu ${slowMs} ms` : ''}`);
      }
      tierChanged(pipeline.qualityTier);
      return;
    }
    pipeline.autoQuality(false);
    if (mode === 'off') return;
    pipeline.setQualityTier(mode);
    pipeline.renderScale = q.has('scale') ? Number(q.get('scale')) : tierRenderScale(mode, pipeline.hasUpscaler());
    tierChanged(mode);
  };
  set(state.mode);

  // ---- GUI + HUD ---------------------------------------------------------------------------
  const f = demo.gui.addFolder('Quality');
  f.add(state, 'mode', modes).name('quality').onChange((m: QualityMode) => set(m));
  f.add(state, 'targetFps', 24, 240, 1).name('target fps').onChange((v: number) => {
    if (pipeline.qualityGovernor) pipeline.qualityGovernor.targetFps = v;
  });
  if (slow) f.add(slow, 'ms', 0, 100, 0.5).name('slow GPU +ms');
  f.close();

  setInterval(() => {
    const g = pipeline.qualityGovernor;
    if (state.mode !== 'off') {
      demo.stat('tier', pipeline.qualityTier);
      demo.stat('scale', Number(pipeline.renderScale.toFixed(2)));
    }
    if (g) {
      demo.stat('gpuMs', Number(g.stats.gpuMs.toFixed(2)));
      demo.stat('gov', g.stats.lastAction);
    }
  }, 250);

  const control: QualityControl = {
    get mode() { return state.mode; },
    get governor() { return pipeline.qualityGovernor; },
    set,
  };
  (window as unknown as { __quality: QualityControl }).__quality = control;
  return control;
}
