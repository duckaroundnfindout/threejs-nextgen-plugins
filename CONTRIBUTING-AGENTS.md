# Working conventions (read me first)

Monorepo: pnpm workspaces + a Cargo workspace. Target: three.js r187 `WebGLRenderer` (WebGL2), TypeScript (strict), Rust -> raw WASM.

## Layout
- `packages/core` — shared pipeline (`NextGenPipeline`, `Effect`, `FrameContext`, `FullscreenPass`, `GLSL_COMMON`, `loadWasm`). READ `packages/core/src/index.ts` fully before writing code. Do not edit core without a very good reason (others depend on it); if you must, make additive changes only.
- `packages/<name>/src` — TypeScript API of a plugin. Entry `src/index.ts`.
- `packages/<name>/crate` — Rust crate `nextgen-<name>` (cdylib, no wasm-bindgen; `extern "C"` exports + linear memory; `alloc`/`dealloc` already exported). Std is available. Avoid external crates unless they clearly pay for themselves.
- `packages/<name>/wasm/<name>.wasm` — built artifact (committed). Build with `node scripts/build-wasm.mjs <name>`. SIMD (simd128) is enabled; use `core::arch::wasm32` where it matters.
- `apps/demo/<name>.html` + `apps/demo/src/<name>/main.ts` — your demo page. Use `createDemo()` from `apps/demo/src/shared/demo.ts` (renderer, camera, OrbitControls, lil-gui, HUD via `demo.stat(k, v)`).

Load wasm from a package with `loadWasm(new URL('../wasm/<name>.wasm', import.meta.url))`. Workers: `new Worker(new URL('./x.worker.ts', import.meta.url), { type: 'module' })`.

## Rules
- Stay inside your own package + your own demo folder. Never touch other plugins' folders.
- Plugins must compose: anything that draws geometry must be a regular three `Object3D` whose depth is correct in the main pass AND in the core depth prepass AND in three shadow-map passes (see `nextgenDepthMaterial` / `customDepthMaterial` in core). Screen-space work must be an `Effect` on `NextGenPipeline`. Publish/consume cross-plugin values through `ctx.shared` (keys documented in core).
- Every feature must have a runtime on/off switch and quality knobs, exposed in the demo GUI, so users can A/B it live.
- Performance is the product. Target 120+ fps at 1080p on a desktop GPU, and degrade gracefully (quality tiers). No per-frame allocations in hot paths; amortise expensive work across frames; never block the main thread > ~4 ms (use workers for builds).
- No copyrighted assets. Procedural content, or CC0/CC-BY assets with attribution recorded in `apps/demo/public/ASSETS.md`.
- Be honest in docs: describe what is actually implemented, the cheats, and the known limitations.

## Verify your work (required)
- `pnpm typecheck` must pass for your files.
- `node scripts/shot.mjs <page> --out shots/<page>-<label>.png [--wait ms] [--query "a=1"] [--eval "js"]` runs headless Chrome on a real GPU (RTX 4090), prints console errors, `window.__stats` (HUD values) and saves a screenshot. LOOK at the screenshots (Read tool) — don't assume it renders. Make your demo read URL query params for key toggles (e.g. `?gi=0`) so on/off comparisons can be captured headlessly. Iterate until it looks genuinely good, not merely "works".
- Headless fps is uncapped (vsync off), so `fps` in `__stats` is a real throughput number. Report real measured numbers only.
- Write `packages/<name>/README.md`: what it is, how it works (the actual algorithm), API usage example, knobs, limitations.
- Do not run git commands that modify the repo (no commit/add/stash/checkout); the lead handles git.
