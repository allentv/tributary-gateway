import { defineConfig } from 'vite';
import preact from '@preact/preset-vite';

export default defineConfig({
  plugins: [preact()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    assetsInlineLimit: 0,
  },
  // Assets are served from /ui/* by the gateway; absolute base so index.html
  // works at both /ui and /ui/ (a relative './' base resolves to /assets/*,
  // which is auth-protected and 401s → blank page).
  base: '/ui/',
});
