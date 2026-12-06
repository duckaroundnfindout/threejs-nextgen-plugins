/**
 * Driving HUD and the scene-specific panels that sit alongside the shared showcase dock:
 * speedometer, lap timer, attract-mode prompt, controls card, Strata triangle readout, time of day
 * and weather, car and paint pickers, autopilot and sound toggles, touch controls.
 */
import type { Input } from './input';

export interface HudOptions {
  cars: string[]; car: string; paints: string[]; paint: number; time: number; muted: boolean; autopilot: boolean; touch: boolean;
  input: Input;
  onCar(name: string): void; onPaint(i: number): void; onTime(h: number): void;
  /** Returns whether the storm is now active. */
  onPreset(p: string): boolean;
  onAutopilot(): void; onMute(): void;
}
export interface HudFrame { speed: number; gear: number; boost: boolean; rpm: number; lapTime: number; last: number; best: number; sector: number; flash: string; attract: boolean; time: number }

const CSS = `
.cr-speed { position: absolute; right: 22px; bottom: 150px; text-align: right; font-variant-numeric: tabular-nums; text-shadow: 0 2px 12px #000a; }
.cr-speed b { font-size: 64px; font-weight: 750; letter-spacing: -.03em; line-height: 1; }
.cr-speed span { display: block; font-size: 11px; letter-spacing: .16em; opacity: .7; }
.cr-speed .gear { display: inline-block; margin-left: 10px; font-size: 26px; font-weight: 700; color: #ffd36b; vertical-align: top; }
.cr-rpm { width: 190px; height: 5px; border-radius: 3px; background: #ffffff22; margin: 6px 0 0 auto; overflow: hidden; }
.cr-rpm i { display: block; height: 100%; background: linear-gradient(90deg, #7dffb0, #ffd36b 70%, #ff6b6b); }
.cr-boost { color: #8fe9ff; font-weight: 700; font-size: 11px; letter-spacing: .2em; opacity: 0; transition: opacity .15s; }
.cr-boost.on { opacity: 1; }
.cr-lap { position: absolute; left: 50%; top: 16px; transform: translateX(-50%); display: flex; gap: 18px; padding: 8px 16px; font-variant-numeric: tabular-nums; align-items: baseline; }
.cr-lap div { display: flex; flex-direction: column; align-items: center; }
.cr-lap b { font-size: 20px; font-weight: 650; } .cr-lap span { font-size: 10px; letter-spacing: .1em; opacity: .6; text-transform: uppercase; }
.cr-lap .flash { color: #7dffb0; }
.cr-attract { position: absolute; left: 50%; bottom: 150px; transform: translateX(-50%); padding: 9px 18px; font-weight: 650; letter-spacing: .08em; animation: crpulse 2s ease-in-out infinite; display: none; }
.cr-attract.on { display: block; }
@keyframes crpulse { 50% { opacity: .55; } }
.cr-help { position: absolute; left: 18px; bottom: 150px; padding: 10px 12px; font-size: 11.5px; line-height: 1.6; opacity: .9; transition: opacity 1s; }
.cr-help kbd { display: inline-block; min-width: 18px; text-align: center; padding: 0 4px; margin-right: 3px; border-radius: 4px; border: 1px solid #ffffff40; background: #ffffff10; font: 600 10.5px system-ui; }
.cr-help.dim { opacity: .0; } .cr-help.dim:hover { opacity: .9; }
.cr-strata { display: inline-flex; gap: 14px; padding: 8px 14px; align-self: flex-start; font-variant-numeric: tabular-nums; align-items: center; }
.cr-strata div { display: flex; flex-direction: column; } .cr-strata b { font-size: 16px; font-weight: 650; color: #ff9d6b; } .cr-strata span { font-size: 10px; letter-spacing: .08em; text-transform: uppercase; opacity: .6; }
.cr-strata .arrow { opacity: .5; font-size: 16px; }
.cr-time { width: 120px; accent-color: #ffd36b; pointer-events: auto; }
.cr-sw { width: 18px; height: 18px; border-radius: 50%; border: 2px solid #ffffff40; padding: 0; }
.cr-sw.on { border-color: #fff; }
.mm-pill.storm.on { background: #3a6dff55; border-color: #8fb0ff; }
.cr-menu { display: none; position: absolute; right: 10px; top: 10px; padding: 9px 14px; font-weight: 650; letter-spacing: .04em; border-radius: 10px; pointer-events: auto; z-index: 9; }
/* small screens: the dock, option rows and readouts fold behind one Menu button; the driving
   controls get the bottom of the screen to themselves */
@media (max-width: 900px) {
  .cr-menu { display: block; }
  .mm-ui:not(.cr-open) .mm-right, .mm-ui:not(.cr-open) .mm-dock, .cr-strata, .mm-perf { display: none; }
  .mm-top { left: 10px; top: 10px; gap: 6px; max-width: calc(100vw - 120px); }
  .mm-title p { display: none; } .mm-title h1 { font-size: 18px; }
  .cr-open::before { content: ''; position: absolute; inset: 0; background: #05070cb0; pointer-events: auto; }
  .cr-open .mm-top { z-index: 8; }
  .cr-open .mm-right { z-index: 8; top: 56px; left: 8px; right: 8px; bottom: 8px; overflow-y: auto; align-items: stretch; pointer-events: auto; }
  .cr-open .mm-right .mm-group { flex-wrap: wrap; }
  .cr-open .mm-dock { z-index: 8; position: static; transform: none; order: 9; flex-wrap: wrap; max-width: none; }
  .cr-open .mm-card { width: calc(50% - 4px); } .cr-open .mm-compare { width: 100%; }
  .cr-open .cr-touch, .cr-open .cr-speed, .cr-open .cr-lap, .cr-open .cr-attract { display: none; }
  .cr-help { display: none; }
  .cr-lap { top: auto; bottom: calc(10px + 34vh); left: 10px; transform: none; gap: 10px; padding: 5px 10px; }
  .cr-lap b { font-size: 14px; } .cr-lap span { font-size: 9px; }
  .cr-speed { right: 12px; bottom: calc(14px + max(34vh, 214px)) !important; } .cr-speed b { font-size: 42px; } .cr-rpm { width: 120px; }
  .cr-touch { bottom: 8px !important; height: 34vh !important; }
  .cr-attract { bottom: auto; top: 54px; font-size: 11px; max-width: calc(100vw - 20px); white-space: normal; text-align: center; }
}
`;

export function createHud(o: HudOptions) {
  const style = document.createElement('style'); style.textContent = CSS; document.head.appendChild(style);
  const root = document.querySelector('.mm-ui') as HTMLElement;
  const right = root.querySelector('.mm-right') as HTMLElement, top = root.querySelector('.mm-top') as HTMLElement;
  const el = (cls: string, html = '', tag = 'div') => { const e = document.createElement(tag); e.className = cls; e.innerHTML = html; return e; };

  // the dock's compare card moves to B (Space is the handbrake)
  const cmp = root.querySelector('.mm-compare span'); if (cmp) cmp.textContent = 'B · everything off';

  const strata = el('cr-strata mm-glass', '<div><b data-k="src">–</b><span>source tris</span></div><div class="arrow">→</div><div><b data-k="drawn">–</b><span>drawn by Strata</span></div><div><b data-k="x">–</b><span>reduction</span></div>');
  top.appendChild(strata);
  const sk = (k: string) => strata.querySelector(`[data-k="${k}"]`) as HTMLElement;

  // time of day + weather
  const tod = el('mm-group mm-glass', '<label>Time</label>');
  const slider = document.createElement('input'); slider.type = 'range'; slider.min = '4'; slider.max = '23.9'; slider.step = '0.05'; slider.value = String(o.time); slider.className = 'cr-time';
  slider.oninput = () => o.onTime(Number(slider.value));
  tod.appendChild(slider);
  const presetBtns: HTMLButtonElement[] = [];
  for (const [label, p] of [['Golden', 'goldenHour'], ['Noon', 'clearNoon'], ['Dusk', 'dusk'], ['Night', 'clearNight']] as const) {
    const b = el('mm-pill', label, 'button') as HTMLButtonElement;
    b.onclick = () => { o.onPreset(p); stormBtn.classList.remove('on'); presetBtns.forEach((x) => x.classList.toggle('on', x === b)); };
    presetBtns.push(b); tod.appendChild(b);
  }
  const stormBtn = el('mm-pill storm', 'Storm rolls in', 'button') as HTMLButtonElement;
  stormBtn.onclick = () => stormBtn.classList.toggle('on', o.onPreset('storm'));
  tod.appendChild(stormBtn);
  right.appendChild(tod);

  // car + paint
  const carG = el('mm-group mm-glass', '<label>Car</label>');
  const carBtns = o.cars.map((n) => {
    const b = el('mm-pill' + (n === o.car ? ' on' : ''), n.toUpperCase(), 'button') as HTMLButtonElement;
    b.onclick = () => { carBtns.forEach((x) => x.classList.toggle('on', x === b)); o.onCar(n); };
    carG.appendChild(b); return b;
  });
  const sw = o.paints.map((c, i) => {
    const b = el('cr-sw' + (i === o.paint ? ' on' : ''), '', 'button') as HTMLButtonElement;
    b.style.background = c; b.title = 'Paint';
    b.onclick = () => { sw.forEach((x) => x.classList.toggle('on', x === b)); o.onPaint(i); };
    carG.appendChild(b); return b;
  });
  right.appendChild(carG);

  const misc = el('mm-group mm-glass');
  const ap = el('mm-pill' + (o.autopilot ? ' on' : ''), 'Autopilot · Tab', 'button') as HTMLButtonElement; ap.onclick = () => o.onAutopilot();
  const mute = el('mm-pill', o.muted ? 'Sound off · M' : 'Sound on · M', 'button') as HTMLButtonElement; mute.onclick = () => o.onMute();
  misc.append(ap, mute); right.appendChild(misc);

  // driving HUD (stays when the panels are hidden with H; hidden entirely with ui=0)
  const spd = el('cr-speed', '<b data-k="v">0</b><i class="gear" data-k="g">1</i><span>KM/H</span><div class="cr-rpm"><i data-k="rpm"></i></div><div class="cr-boost" data-k="boost">BOOST</div>');
  const lapEl = el('cr-lap mm-glass', '<div><b data-k="t">–:–</b><span>lap</span></div><div><b data-k="l">–:–</b><span>last</span></div><div><b data-k="b">–:–</b><span>best</span></div><div><b data-k="s">–</b><span>sector</span></div>');
  const attractEl = el('cr-attract mm-glass', 'ATTRACT MODE · press W / tap GAS / pull RT to drive');
  const help = el('cr-help mm-glass', [
    '<kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> / arrows drive · <kbd>Space</kbd> handbrake · <kbd>Shift</kbd> boost',
    '<kbd>R</kbd> reset · <kbd>C</kbd> camera · <kbd>Tab</kbd> autopilot · <kbd>M</kbd> sound · <kbd>H</kbd> hide UI',
    '<kbd>1</kbd>–<kbd>5</kbd> toggle plugins · hold <kbd>B</kbd> compare · gamepad: RT/LT, stick, A handbrake, X boost',
  ].join('<br>'));
  root.append(spd, lapEl, attractEl, help);
  // small screens: one button opens a sheet with everything else (the dock moves inside it)
  const menu = el('cr-menu mm-glass', 'Menu', 'button') as HTMLButtonElement;
  const dock = root.querySelector('.mm-dock') as HTMLElement | null;
  const small = matchMedia('(max-width: 900px)');
  const syncDock = () => { if (dock) (small.matches && root.classList.contains('cr-open') ? right : root).appendChild(dock); };
  menu.onclick = () => { const open = root.classList.toggle('cr-open'); menu.textContent = open ? 'Close' : 'Menu'; syncDock(); };
  small.addEventListener('change', () => { if (!small.matches) { root.classList.remove('cr-open'); menu.textContent = 'Menu'; } syncDock(); });
  root.appendChild(menu);
  setTimeout(() => help.classList.add('dim'), 14000);
  if (o.touch) { o.input.mountTouch(root); help.style.display = 'none'; spd.style.bottom = 'calc(118px + 38vh)'; }
  const q = (e: HTMLElement, k: string) => e.querySelector(`[data-k="${k}"]`) as HTMLElement;
  const clock = (s: number) => (s < 0 || !s ? '–:–' : `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, '0')}`);
  let flashT = 0, acc = 0;

  return {
    update(dt: number, f: HudFrame) {
      if (f.flash) { flashT = 2.5; q(lapEl, 's').textContent = f.flash; }
      flashT -= dt;
      acc += dt; if (acc < 0.05) return; acc = 0;
      q(spd, 'v').textContent = String(Math.round(f.speed * 3.6));
      q(spd, 'g').textContent = f.gear < 0 ? 'R' : f.speed < 0.3 ? 'N' : String(f.gear);
      q(spd, 'rpm').style.width = `${Math.min(100, (f.rpm / 7200) * 100)}%`;
      q(spd, 'boost').classList.toggle('on', f.boost);
      q(lapEl, 't').textContent = clock(f.lapTime); q(lapEl, 'l').textContent = clock(f.last); q(lapEl, 'b').textContent = clock(f.best);
      if (flashT <= 0) q(lapEl, 's').textContent = f.lapTime >= 0 ? `${f.sector + 1}/3` : '–';
      q(lapEl, 's').classList.toggle('flash', flashT > 0);
      attractEl.classList.toggle('on', f.attract);
      if (document.activeElement !== slider) slider.value = String(f.time);
    },
    setStrata(src: number, drawn: number, assets: number) {
      const fmt = (n: number) => (n >= 1e9 ? (n / 1e9).toFixed(2) + ' B' : (n / 1e6).toFixed(1) + ' M');
      sk('src').textContent = fmt(src); sk('drawn').textContent = fmt(drawn); sk('x').textContent = drawn > 0 ? `${Math.round(src / drawn)}×` : '–';
      strata.title = `${assets} virtualized assets`;
    },
    setAutopilot(on: boolean) { ap.classList.toggle('on', on); },
    setMuted(m: boolean) { mute.textContent = m ? 'Sound off · M' : 'Sound on · M'; },
    syncShot(mode: string) {
      const name = mode[0].toUpperCase() + mode.slice(1);
      root.querySelectorAll('.mm-right .mm-group')[0]?.querySelectorAll('.mm-pill').forEach((b) => b.classList.toggle('on', b.textContent === name));
    },
  };
}
