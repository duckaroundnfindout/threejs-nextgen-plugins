#!/usr/bin/env node
// Build Rust crates to raw WebAssembly (no wasm-bindgen) and copy into packages/<name>/wasm/.
// Usage: node scripts/build-wasm.mjs [name ...]   (default: all)
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const all = ['strata', 'lumina', 'atmos', 'horde', 'patina', 'verdant'];
const names = process.argv.slice(2).length ? process.argv.slice(2) : all;

for (const name of names) {
  const crate = `nextgen-${name}`;
  execFileSync('cargo', ['build', '--release', '--target', 'wasm32-unknown-unknown', '-p', crate], {
    cwd: root,
    stdio: 'inherit',
  });
  const built = join(root, 'target/wasm32-unknown-unknown/release', `nextgen_${name}.wasm`);
  const outDir = join(root, 'packages', name, 'wasm');
  mkdirSync(outDir, { recursive: true });
  const out = join(outDir, `${name}.wasm`);
  copyFileSync(built, out);
  try {
    execFileSync('wasm-opt', ['-O3', '--enable-simd', '--enable-bulk-memory', '--enable-nontrapping-float-to-int', '--enable-sign-ext', out, '-o', out], { stdio: 'ignore' });
  } catch { /* wasm-opt is optional */ }
  console.log(`✓ ${name}.wasm  ${(statSync(out).size / 1024).toFixed(1)} KiB`);
}
