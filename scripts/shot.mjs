#!/usr/bin/env node
// Headless screenshot + console capture for a demo page. Spins up its own Vite server on a free port.
// Usage: node scripts/shot.mjs <page> [--out shots/x.png] [--wait 4000] [--size 1280x720]
//                              [--eval "js run in page before the shot"] [--query "a=1&b=2"]
// <page> is e.g. "strata" (-> /strata.html) or "index".
// Prints console errors / page errors, and whatever window.__stats holds (if the page sets it).
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const page_ = args.find((a) => !a.startsWith('--')) ?? 'index';
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
const out = opt('out', join(root, 'shots', `${page_}.png`));
const wait = Number(opt('wait', 4000));
const [w, h] = opt('size', '1280x720').split('x').map(Number);
const evalJs = opt('eval', '');
const query = opt('query', '');

const server = await createServer({
  root: join(root, 'apps/demo'),
  configFile: join(root, 'apps/demo/vite.config.ts'),
  server: { port: 0, strictPort: false, hmr: false },
  logLevel: 'error',
});
await server.listen();
const port = server.httpServer.address().port;

const browser = await chromium.launch({
  args: ['--use-angle=gl', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-webgl', '--disable-gpu-vsync', '--disable-frame-rate-limit'],
});
const page = await browser.newPage({ viewport: { width: w, height: h } });
let errors = 0;
page.on('console', (m) => {
  const t = m.type();
  if (t === 'error' || t === 'warning') { if (t === 'error') errors++; console.log(`[console.${t}] ${m.text()}`); }
  else if (args.includes('--verbose')) console.log(`[console.${t}] ${m.text()}`);
});
page.on('pageerror', (e) => { errors++; console.log(`[pageerror] ${e.stack || e.message}`); });
page.on('requestfailed', (r) => console.log(`[requestfailed] ${r.url()} ${r.failure()?.errorText}`));

await page.goto(`http://localhost:${port}/${page_ === 'index' ? '' : page_ + '.html'}${query ? '?' + query : ''}`);
await page.waitForTimeout(wait);
if (evalJs) { console.log('[eval]', JSON.stringify(await page.evaluate(evalJs))); await page.waitForTimeout(1000); }
mkdirSync(dirname(out), { recursive: true });
await page.screenshot({ path: out });
const stats = await page.evaluate(() => (window).__stats ?? null);
const gl = await page.evaluate(() => {
  const c = document.createElement('canvas').getContext('webgl2');
  if (!c) return 'NO WEBGL2';
  const e = c.getExtension('WEBGL_debug_renderer_info');
  return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'webgl2 ok';
});
console.log(`[gl] ${gl}`);
if (stats) console.log('[stats]', JSON.stringify(stats));
console.log(`[shot] ${out}  errors=${errors}`);
await browser.close();
await server.close();
process.exit(0);
