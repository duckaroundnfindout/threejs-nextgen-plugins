import { defineConfig } from 'vite';
import { resolve } from 'node:path';

const pages = ['index', 'strata', 'lumina', 'atmos', 'horde', 'showcase', 'lens', 'patina'];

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
