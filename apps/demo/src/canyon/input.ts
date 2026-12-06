/**
 * Player input: keyboard, gamepad (standard mapping) and on-screen touch zones, merged into one
 * `Controls`. Also keeps the showcase dock's keys from clashing with driving: Space is the
 * handbrake here, so hold-to-compare moves to B (re-dispatched to the dock as a Space event).
 */
import type { Controls } from './vehicle';

export type Action = 'reset' | 'camera' | 'autopilot' | 'mute';
const DRIVE = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'ShiftLeft', 'ShiftRight']);

export class Input {
  readonly keys = new Set<string>();
  lastInput = -1e9;
  /** True once the player has touched any control (starts audio, ends attract mode). */
  engaged = false;
  private steerK = 0;
  private touch = { steer: 0, throttle: 0, brake: 0, handbrake: false, active: false };
  private padPrev: boolean[] = [];
  private forwarding = false;

  constructor(private onAction: (a: Action) => void, private onGesture: () => void) {
    const mark = () => { this.lastInput = performance.now(); this.engaged = true; this.onGesture(); };
    // capture phase on window: runs before the showcase dock's own (bubbling) key handler
    addEventListener('keydown', (e: KeyboardEvent) => {
      if (this.forwarding) return;
      const t = e.target as HTMLElement;
      if (t && t.tagName === 'INPUT') return;
      if (e.code === 'KeyB') { if (!e.repeat) this.forward('keydown'); e.preventDefault(); return; }
      if (DRIVE.has(e.code) || e.code === 'Tab') { e.preventDefault(); if (e.code === 'Space') e.stopImmediatePropagation(); }
      if (!e.repeat) {
        if (e.code === 'KeyR') this.onAction('reset');
        else if (e.code === 'KeyC') this.onAction('camera');
        else if (e.code === 'Tab') this.onAction('autopilot');
        else if (e.code === 'KeyM') this.onAction('mute');
      }
      this.keys.add(e.code);
      if (DRIVE.has(e.code) || e.code === 'KeyR') mark(); else this.onGesture();
    }, true);
    addEventListener('keyup', (e: KeyboardEvent) => {
      if (this.forwarding) return;
      if (e.code === 'KeyB') { this.forward('keyup'); return; }
      if (e.code === 'Space') e.stopImmediatePropagation();
      this.keys.delete(e.code);
    }, true);
    addEventListener('blur', () => this.keys.clear());
    addEventListener('pointerdown', () => this.onGesture());
  }

  /** Re-dispatch B as Space so the shared showcase UI performs hold-to-compare. */
  private forward(type: 'keydown' | 'keyup') {
    this.forwarding = true;
    dispatchEvent(new KeyboardEvent(type, { code: 'Space', key: ' ', bubbles: true }));
    this.forwarding = false;
  }

  /** On-screen controls for touch devices. */
  mountTouch(parent: HTMLElement) {
    const css = document.createElement('style');
    css.textContent = `
      .cr-touch { position: fixed; inset: auto 0 118px 0; height: 38vh; z-index: 7; pointer-events: none; touch-action: none; }
      .cr-touch .steer { position: absolute; left: 0; bottom: 0; width: 46%; height: 100%; pointer-events: auto; }
      .cr-touch .knob { position: absolute; width: 74px; height: 74px; margin: -37px; border-radius: 50%; border: 2px solid #fff6; background: #ffffff18; display: none; }
      .cr-touch .btn { position: absolute; pointer-events: auto; border-radius: 50%; border: 2px solid #ffffff55; background: #0008; color: #fff; font: 600 13px system-ui; display: flex; align-items: center; justify-content: center; user-select: none; }
      .cr-touch .gas { right: 22px; bottom: 26px; width: 96px; height: 96px; background: #2a8a4a99; }
      .cr-touch .brk { right: 134px; bottom: 20px; width: 72px; height: 72px; background: #8a2a2a99; }
      .cr-touch .hb { right: 40px; bottom: 136px; width: 60px; height: 60px; }
      .cr-touch .on { filter: brightness(1.8); }`;
    document.head.appendChild(css);
    const root = document.createElement('div'); root.className = 'cr-touch';
    root.innerHTML = '<div class="steer"><div class="knob"></div></div><div class="btn gas">GAS</div><div class="btn brk">BRAKE</div><div class="btn hb">HB</div>';
    parent.appendChild(root);
    const steer = root.querySelector('.steer') as HTMLElement, knob = root.querySelector('.knob') as HTMLElement;
    let sx = 0, sid = -1;
    steer.addEventListener('pointerdown', (e) => { sid = e.pointerId; sx = e.clientX; knob.style.display = 'block'; knob.style.left = e.clientX + 'px'; knob.style.top = (e.clientY - steer.getBoundingClientRect().top) + 'px'; steer.setPointerCapture(e.pointerId); this.touch.active = true; this.lastInput = performance.now(); this.engaged = true; });
    steer.addEventListener('pointermove', (e) => { if (e.pointerId === sid) { this.touch.steer = Math.max(-1, Math.min(1, (e.clientX - sx) / 70)); this.lastInput = performance.now(); } });
    const end = (e: PointerEvent) => { if (e.pointerId === sid) { sid = -1; this.touch.steer = 0; knob.style.display = 'none'; } };
    steer.addEventListener('pointerup', end); steer.addEventListener('pointercancel', end);
    const hold = (sel: string, set: (on: boolean) => void) => {
      const b = root.querySelector(sel) as HTMLElement;
      b.addEventListener('pointerdown', (e) => { b.setPointerCapture(e.pointerId); set(true); b.classList.add('on'); this.touch.active = true; this.lastInput = performance.now(); this.engaged = true; this.onGesture(); });
      const up = () => { set(false); b.classList.remove('on'); };
      b.addEventListener('pointerup', up); b.addEventListener('pointercancel', up);
    };
    hold('.gas', (on) => (this.touch.throttle = on ? 1 : 0));
    hold('.brk', (on) => (this.touch.brake = on ? 1 : 0));
    hold('.hb', (on) => (this.touch.handbrake = on));
  }

  read(dt: number): Controls {
    const k = this.keys;
    const left = k.has('KeyA') || k.has('ArrowLeft'), right = k.has('KeyD') || k.has('ArrowRight');
    const want = (right ? 1 : 0) - (left ? 1 : 0);
    // keyboard steering ramps in and recentres quickly
    const rate = want === 0 ? 6 : Math.sign(want) !== Math.sign(this.steerK) ? 7 : 3.2;
    this.steerK += Math.max(-rate * dt, Math.min(rate * dt, want - this.steerK));
    const c: Controls = {
      throttle: k.has('KeyW') || k.has('ArrowUp') ? 1 : 0,
      brake: k.has('KeyS') || k.has('ArrowDown') ? 1 : 0,
      steer: this.steerK,
      handbrake: k.has('Space'),
      boost: k.has('ShiftLeft') || k.has('ShiftRight'),
    };
    // gamepad (standard mapping)
    const pads = navigator.getGamepads?.() ?? [];
    for (const p of pads) {
      if (!p) continue;
      const ax = p.axes[0] ?? 0, s = Math.abs(ax) > 0.12 ? Math.sign(ax) * ((Math.abs(ax) - 0.12) / 0.88) ** 1.4 : 0;
      const b = (i: number) => p.buttons[i]?.value ?? 0;
      const pressed = (i: number) => !!p.buttons[i]?.pressed;
      const edge = (i: number) => { const now = pressed(i), was = this.padPrev[i] ?? false; this.padPrev[i] = now; return now && !was; };
      if (Math.abs(s) > 0 || b(7) > 0.05 || b(6) > 0.05 || pressed(0)) { this.lastInput = performance.now(); if (!this.engaged) { this.engaged = true; this.onGesture(); } }
      if (Math.abs(s) > Math.abs(c.steer)) c.steer = s;
      c.throttle = Math.max(c.throttle, b(7)); c.brake = Math.max(c.brake, b(6));
      c.handbrake ||= pressed(0) || pressed(5);
      c.boost ||= pressed(2) || pressed(1);
      if (edge(3)) this.onAction('reset');
      if (edge(4)) this.onAction('camera');
      if (edge(9)) this.onAction('autopilot');
      break;
    }
    if (this.touch.active) {
      if (Math.abs(this.touch.steer) > Math.abs(c.steer)) c.steer = this.touch.steer;
      c.throttle = Math.max(c.throttle, this.touch.throttle); c.brake = Math.max(c.brake, this.touch.brake);
      c.handbrake ||= this.touch.handbrake;
    }
    return c;
  }
}
