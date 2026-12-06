/** Showcase overlay: a plugin dock with live toggles, hold-to-compare, camera shots and debug views. */

export interface PluginEntry {
  id: string;
  name: string;
  tagline: string;
  /** Accent colour for the card. */
  color: string;
  get(): boolean;
  set(on: boolean): void;
  /** Optional live readout, e.g. "2.4 ms". */
  readout?(): string;
}

export interface ShowcaseUIOptions {
  /** Scene title and one-line subtitle shown top-left. */
  title?: string;
  subtitle?: string;
  plugins: PluginEntry[];
  shots: string[];
  onShot(name: string): void;
  onTour(on: boolean): void;
  views: string[];
  onView(name: string): void;
  onAdvanced(show: boolean): void;
  perf(): { fps: number; ms: number; res: string; tris: number };
}

const CSS = `
.mm-ui { position: fixed; inset: 0; pointer-events: none; z-index: 6; font: 13px/1.35 Inter, system-ui, sans-serif; color: #e9edf7; }
.mm-ui * { box-sizing: border-box; }
.mm-ui button { font: inherit; color: inherit; cursor: pointer; pointer-events: auto; }
.mm-glass { background: #0a0d16b8; border: 1px solid #ffffff1a; backdrop-filter: blur(14px) saturate(1.3); -webkit-backdrop-filter: blur(14px) saturate(1.3); border-radius: 14px; }
.mm-top { position: absolute; left: 18px; top: 16px; display: flex; flex-direction: column; gap: 10px; }
.mm-title a { pointer-events: auto; color: #8fe9ff; text-decoration: none; font-size: 12px; letter-spacing: .06em; }
.mm-title h1 { margin: 2px 0 0; font-size: 26px; font-weight: 700; letter-spacing: -.02em; text-shadow: 0 2px 14px #000c; }
.mm-title p { margin: 2px 0 0; opacity: .72; text-shadow: 0 1px 8px #000c; }
.mm-perf { display: inline-flex; gap: 16px; padding: 8px 14px; align-self: flex-start; font-variant-numeric: tabular-nums; }
.mm-perf div { display: flex; flex-direction: column; }
.mm-perf b { font-size: 18px; font-weight: 650; }
.mm-perf b.good { color: #7dffb0; } .mm-perf b.ok { color: #ffd66b; } .mm-perf b.bad { color: #ff7a7a; }
.mm-perf span { font-size: 10px; letter-spacing: .08em; text-transform: uppercase; opacity: .6; }
.mm-right { position: absolute; right: 18px; top: 16px; display: flex; flex-direction: column; gap: 10px; align-items: flex-end; }
.mm-group { padding: 8px; display: flex; gap: 4px; align-items: center; }
.mm-group label { font-size: 10px; letter-spacing: .08em; text-transform: uppercase; opacity: .55; margin: 0 6px; }
.mm-pill { background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 5px 10px; opacity: .75; transition: all .15s; }
.mm-pill:hover { opacity: 1; background: #ffffff12; }
.mm-pill.on { opacity: 1; background: #ffffff1f; border-color: #ffffff30; }
.mm-dock { position: absolute; left: 50%; bottom: 18px; transform: translateX(-50%); display: flex; gap: 8px; padding: 8px; align-items: stretch; max-width: calc(100vw - 24px); }
.mm-card { --c: #8fe9ff; position: relative; width: 168px; text-align: left; padding: 10px 12px 10px; border-radius: 10px; background: #ffffff0a; border: 1px solid #ffffff14; transition: all .18s; overflow: hidden; }
.mm-card:hover { background: #ffffff14; transform: translateY(-2px); }
.mm-card::before { content: ''; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--c); opacity: .9; transition: opacity .18s; }
.mm-card .k { position: absolute; right: 9px; top: 8px; font-size: 10px; opacity: .45; border: 1px solid #ffffff33; border-radius: 4px; padding: 0 5px; }
.mm-card h3 { margin: 0; font-size: 15px; font-weight: 650; color: var(--c); }
.mm-card p { margin: 3px 0 7px; font-size: 11.5px; opacity: .78; min-height: 31px; }
.mm-card .s { display: flex; justify-content: space-between; align-items: center; font-size: 11px; font-variant-numeric: tabular-nums; }
.mm-sw { width: 30px; height: 16px; border-radius: 9px; background: var(--c); position: relative; transition: background .18s; }
.mm-sw::after { content: ''; position: absolute; top: 2px; left: 16px; width: 12px; height: 12px; border-radius: 50%; background: #fff; transition: left .18s; }
.mm-card.off { opacity: .55; } .mm-card.off::before { opacity: .2; } .mm-card.off h3 { color: #c5cad6; }
.mm-card.off .mm-sw { background: #ffffff2a; } .mm-card.off .mm-sw::after { left: 2px; }
.mm-compare { width: 132px; border-radius: 10px; background: linear-gradient(160deg, #ffffff1c, #ffffff08); border: 1px solid #ffffff2a; padding: 10px; text-align: center; display: flex; flex-direction: column; justify-content: center; gap: 4px; user-select: none; }
.mm-compare b { font-size: 13px; } .mm-compare span { font-size: 11px; opacity: .65; }
.mm-compare.held { background: #ff5a5a40; border-color: #ff8a8a; }
.mm-banner { position: absolute; left: 50%; top: 18px; transform: translateX(-50%); padding: 7px 16px; font-weight: 650; letter-spacing: .04em; opacity: 0; transition: opacity .15s; }
.mm-banner.show { opacity: 1; }
.mm-hidden .mm-top, .mm-hidden .mm-right, .mm-hidden .mm-dock { display: none; }
.ng-noui .mm-ui { display: none; }
.ng-showcase .ng-header, .ng-showcase .ng-hud { display: none !important; }
@media (max-width: 1100px) { .mm-card { width: 128px; } .mm-card p { display: none; } }
`;

export function createShowcaseUI(o: ShowcaseUIOptions) {
  document.body.classList.add('ng-showcase');
  const style = document.createElement('style'); style.textContent = CSS; document.head.appendChild(style);
  const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', html = ''): HTMLElementTagNameMap[K] => {
    const e = document.createElement(tag); if (cls) e.className = cls; if (html) e.innerHTML = html; return e;
  };
  const root = el('div', 'mm-ui'); document.body.appendChild(root);

  // title + performance
  const top = el('div', 'mm-top'); root.appendChild(top);
  top.appendChild(el('div', 'mm-title', `<a href="./">← threejs-nextgen</a><h1>${o.title ?? 'Midnight Meet'}</h1><p>${o.subtitle ?? 'Six plugins, one scene. Switch them off to see what each one does.'}</p>`));
  const perf = el('div', 'mm-perf mm-glass', '<div><b data-k="fps">–</b><span>fps</span></div><div><b data-k="ms">–</b><span>frame ms</span></div><div><b data-k="res">–</b><span>internal res</span></div><div><b data-k="tris">–</b><span>triangles</span></div>');
  top.appendChild(perf);
  const pf = (k: string) => perf.querySelector(`[data-k="${k}"]`) as HTMLElement;

  // shots + views
  const right = el('div', 'mm-right'); root.appendChild(right);
  const group = (label: string, names: string[], pick: (n: string) => void, initial?: string) => {
    const g = el('div', 'mm-group mm-glass'); g.appendChild(el('label', '', label));
    const btns = names.map((n) => {
      const b = el('button', 'mm-pill' + (n === initial ? ' on' : ''), n);
      b.onclick = () => { btns.forEach((x) => x.classList.toggle('on', x === b)); pick(n); };
      g.appendChild(b); return b;
    });
    right.appendChild(g); return { g, btns };
  };
  const shots = group('Camera', o.shots, (n) => { tour.classList.remove('on'); o.onTour(false); o.onShot(n); }, o.shots[0]);
  const tour = el('button', 'mm-pill', 'Tour'); shots.g.appendChild(tour);
  tour.onclick = () => { const on = tour.classList.toggle('on'); shots.btns.forEach((b) => b.classList.remove('on')); o.onTour(on); };
  group('View', o.views, o.onView, o.views[0]);
  const misc = el('div', 'mm-group mm-glass'); right.appendChild(misc);
  const adv = el('button', 'mm-pill', 'Advanced'); misc.appendChild(adv);
  adv.onclick = () => o.onAdvanced(adv.classList.toggle('on'));
  const hide = el('button', 'mm-pill', 'Hide UI · H'); misc.appendChild(hide);
  const toggleUI = () => root.classList.toggle('mm-hidden');
  hide.onclick = toggleUI;

  // plugin dock
  const dock = el('div', 'mm-dock mm-glass'); root.appendChild(dock);
  const cards = o.plugins.map((p, i) => {
    const c = el('button', 'mm-card', `<span class="k">${i + 1}</span><h3>${p.name}</h3><p>${p.tagline}</p><div class="s"><span class="r"></span><i class="mm-sw"></i></div>`);
    c.style.setProperty('--c', p.color);
    c.onclick = () => { p.set(!p.get()); sync(); };
    dock.appendChild(c);
    return { c, r: c.querySelector('.r') as HTMLElement };
  });
  const cmp = el('button', 'mm-compare', '<b>Hold to compare</b><span>Space · everything off</span>'); dock.appendChild(cmp);
  const banner = el('div', 'mm-banner mm-glass', 'PLAIN THREE.JS — all plugins off'); root.appendChild(banner);

  const sync = () => o.plugins.forEach((p, i) => cards[i].c.classList.toggle('off', !p.get()));
  let saved: boolean[] | null = null;
  const hold = (on: boolean) => {
    if (on === (saved !== null)) return;
    if (on) { saved = o.plugins.map((p) => p.get()); o.plugins.forEach((p) => p.set(false)); }
    else { o.plugins.forEach((p, i) => p.set(saved![i])); saved = null; }
    cmp.classList.toggle('held', on); banner.classList.toggle('show', on); sync();
  };
  cmp.onpointerdown = () => hold(true);
  addEventListener('pointerup', () => hold(false));
  addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.repeat || (e.target as HTMLElement).tagName === 'INPUT') return;
    if (e.code === 'Space') { e.preventDefault(); hold(true); }
    else if (e.key === 'h' || e.key === 'H') toggleUI();
    else { const i = Number(e.key) - 1; if (i >= 0 && i < o.plugins.length && !saved) { o.plugins[i].set(!o.plugins[i].get()); sync(); } }
  });
  addEventListener('keyup', (e: KeyboardEvent) => { if (e.code === 'Space') hold(false); });
  sync();

  let acc = 0;
  return {
    /** Call every frame; refreshes readouts a few times a second. */
    update(dt: number) {
      acc += dt; if (acc < 0.25) return; acc = 0;
      const s = o.perf();
      const f = pf('fps'); f.textContent = String(Math.round(s.fps)); f.className = s.fps >= 110 ? 'good' : s.fps >= 55 ? 'ok' : 'bad';
      pf('ms').textContent = s.ms.toFixed(1); pf('res').textContent = s.res; pf('tris').textContent = s.tris >= 1e6 ? (s.tris / 1e6).toFixed(1) + ' M' : Math.round(s.tris / 1e3) + ' k';
      o.plugins.forEach((p, i) => { cards[i].r.textContent = p.get() ? (p.readout?.() ?? 'on') : 'off'; });
    },
    sync,
  };
}
