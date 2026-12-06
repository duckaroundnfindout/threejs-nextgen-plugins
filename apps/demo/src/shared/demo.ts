/**
 * Shared demo harness: renderer + camera + orbit controls + lil-gui + HUD, so every demo page
 * looks and behaves the same. Each demo calls `createDemo()` and then drives its own loop
 * through `demo.start(frame => ...)`.
 */
import { ACESFilmicToneMapping, Timer, PerspectiveCamera, Scene, SRGBColorSpace, WebGLRenderer } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import GUI from 'lil-gui';
import './demo.css';

export interface DemoOptions {
  title: string;
  subtitle?: string;
  fov?: number;
  near?: number;
  far?: number;
  antialias?: boolean;
}

export interface Demo {
  renderer: WebGLRenderer;
  scene: Scene;
  camera: PerspectiveCamera;
  controls: OrbitControls;
  gui: GUI;
  /** Set arbitrary key/values shown in the HUD (and exposed on window.__stats for headless tests). */
  stat(key: string, value: string | number): void;
  /** Update the message under the loading spinner (it disappears once rendering starts). */
  loading(message: string): void;
  /** Start the render loop. `dt` in seconds. Uncapped via rAF (follows display refresh, 120Hz+). */
  start(frame: (dt: number, time: number) => void): void;
  onResize(cb: (w: number, h: number) => void): void;
}

export function createDemo(options: DemoOptions): Demo {
  const canvas = document.createElement('canvas');
  document.body.appendChild(canvas);
  const renderer = new WebGLRenderer({ canvas, antialias: options.antialias ?? false, powerPreference: 'high-performance', stencil: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.info.autoReset = false; // count draw calls across all passes of a frame

  const scene = new Scene();
  const camera = new PerspectiveCamera(options.fov ?? 55, window.innerWidth / window.innerHeight, options.near ?? 0.1, options.far ?? 2000);
  camera.position.set(4, 3, 8);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  const header = document.createElement('div');
  header.className = 'ng-header';
  header.innerHTML = `<a href="./">← nextgen</a><h1>${options.title}</h1>${options.subtitle ? `<p>${options.subtitle}</p>` : ''}`;
  document.body.appendChild(header);

  // Loading overlay: shown until the first frames have rendered.
  const loading = document.createElement('div');
  loading.className = 'ng-loading';
  loading.innerHTML = `<div class="ng-spinner"></div><h2>${options.title}</h2><p>Loading…</p>`;
  document.body.appendChild(loading);
  const loadingText = loading.querySelector('p') as HTMLElement;
  let rendered = 0;

  const hud = document.createElement('div');
  hud.className = 'ng-hud';
  document.body.appendChild(hud);

  const gui = new GUI({ title: 'Controls' });
  const stats: Record<string, string | number> = {};
  (window as unknown as { __stats: unknown }).__stats = stats;

  const resizeCbs: Array<(w: number, h: number) => void> = [];
  window.addEventListener('resize', () => {
    const w = window.innerWidth, h = window.innerHeight;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    for (const cb of resizeCbs) cb(w, h);
  });

  let frames = 0, acc = 0, fps = 0, ms = 0, hudTimer = 0;
  const clock = new Timer();

  return {
    renderer, scene, camera, controls, gui,
    stat(key, value) { stats[key] = value; },
    loading(message) { loadingText.textContent = message; },
    onResize(cb) { resizeCbs.push(cb); },
    start(frame) {
      const loop = () => {
        requestAnimationFrame(loop);
        clock.update();
        const dt = Math.min(clock.getDelta(), 0.1);
        const t0 = performance.now();
        controls.update();
        renderer.info.reset();
        frame(dt, clock.getElapsed());
        if (rendered < 4 && ++rendered === 4) { loading.classList.add('done'); setTimeout(() => loading.remove(), 600); }
        ms += (performance.now() - t0 - ms) * 0.1;
        frames++; acc += dt; hudTimer += dt;
        if (acc >= 0.5) { fps = frames / acc; frames = 0; acc = 0; }
        if (hudTimer > 0.2) {
          hudTimer = 0;
          stats.fps = Math.round(fps);
          stats.cpuMs = Number(ms.toFixed(2));
          const info = renderer.info.render;
          stats.calls = info.calls;
          stats.triangles = info.triangles;
          hud.innerHTML = Object.entries(stats).map(([k, v]) => `<span><b>${k}</b> ${typeof v === 'number' ? v.toLocaleString() : v}</span>`).join('');
        }
      };
      loop();
    },
  };
}
