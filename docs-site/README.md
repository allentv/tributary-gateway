# Documentation site

Source for the published Tributary Gateway documentation site:

**https://allentv.github.io/tributary-gateway/**

Built with [Astro Starlight](https://starlight.astro.build/). Content lives in
`src/content/docs/` (getting started, configuration, API reference, architecture,
deployment, benchmarks).

## Develop

```bash
pnpm install
pnpm dev        # http://localhost:4321
```

## Build

```bash
pnpm build      # outputs to dist/
pnpm preview
```

Deployed automatically by `.github/workflows/docs.yml` on every push to `main`.
