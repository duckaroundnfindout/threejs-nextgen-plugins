import { defineConfig } from 'vite';
import { resolve } from 'node:path';
import { existsSync } from 'node:fs';

const pages = ['index', 'strata', 'lumina', 'atmos', 'horde', 'showcase', 'lens', 'patina', 'canyon', 'verdant']
  .filter((p) => existsSync(resolve(__dirname, `${p}.html`)));

export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    rollupOptions: {
      input: Object.fromEntries(pages.map((p) => [p, resolve(__dirname, `${p}.html`)])),
    },
  },
  worker: { format: 'es' },
  server: { fs: { allow: ['../..'] } },
});
