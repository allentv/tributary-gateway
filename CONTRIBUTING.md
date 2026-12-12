# Contributing to Tributary Gateway

Thanks for contributing! This guide covers how to set up, develop, test, and submit changes to the Tributary Gateway.

## Code of Conduct

Be respectful and constructive. This project is built collaboratively — review each other's work generously and keep discussions focused on the code.

## Getting Started

### Prerequisites

- **Rust 1.96+** (edition 2024) — install via [rustup](https://rustup.rs/). CI pins `1.96.0`; the dev toolchain in `.mise.toml` is `1.98`, so any 1.96+ toolchain works.
- **Node.js 24+ and pnpm** — required to build the embedded web UI (`cd crates/gateway-api/src/ui && pnpm install --frozen-lockfile && pnpm build`); `src/ui/dist/` is gitignored, so a fresh clone must build it before `cargo build`.
- [mise](https://mise.jdx.dev/) (optional but recommended) — the repo pins the toolchain and defines convenient tasks in `.mise.toml`

### Project layout

```
tributary-gateway/
├── crates/
│   ├── gateway-core/     # Providers, domain types, errors, routing, middleware
│   ├── gateway-api/      # Axum HTTP server (binary crate)
│   ├── gateway-cli/      # CLI tool (binary crate)
│   └── gateway-config/   # Config schemas + validation (library crate)
├── config/               # default.yaml, example.yaml
├── docs/                 # Design docs + API/configuration/providers reference
└── .agents/              # AI agent commands and skills
```

## Development Workflow

### 1. Fork and branch

1. Fork the repository and clone it locally.
2. Create a feature branch:

   ```bash
   git checkout -b feature/my-feature
   ```

   Base branch is `main`. Keep branches short-lived and focused on a single concern.

### 2. Make changes

Follow the code style and conventions in [AGENTS.md](AGENTS.md):

- **Error handling**: `thiserror` for library error types, `anyhow` for application-level errors. Every `GatewayError` variant must map to an HTTP status code.
- **Async**: `tokio` runtime, `async-trait` for async trait methods.
- **Serialization**: `serde` derive macros for all serializable types.
- **Logging**: `tracing`, not `log`.
- **Naming**: Rust API Guidelines — `snake_case` for functions/variables, `CamelCase` for types, `SCREAMING_SNAKE_CASE` for constants.
- **Dependencies**: prefer workspace-level definitions in the root `Cargo.toml` (`workspace = true`); justify each new dependency.

### 3. Test

Tests live in inline `#[cfg(test)] mod tests { ... }` blocks at the bottom of the source file they exercise (see [AGENTS.md](AGENTS.md) — this is the repo convention):

- Import the code under test with `use super::*;`.
- Shared test helpers go inside the same `#[cfg(test)] mod tests` block.
- If a test module exceeds ~400 lines, split it into sub-modules within the same inline block.
- Exception: a few shared modules already use `foo/mod.rs` + `foo/tests.rs`; follow whichever pattern the module you're editing already uses.

```bash
# All workspace tests
cargo test --workspace

# A single crate
cargo test -p gateway-config

# A single crate with output
cargo test -p gateway-core -- --nocapture
```

Add tests for new functionality where practical, especially for core logic (routing, error mapping, config validation, providers).

### 4. Lint and format

```bash
# Lints (clippy, warnings as errors)
cargo clippy --workspace -- -D warnings

# Check formatting without modifying files
cargo fmt --check

# Format in place
cargo fmt
```

All code must be formatted and clippy-clean before committing.

### 5. Commit

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>[optional scope]: <description>
```

Common types:

| Type       | Purpose                                      |
|------------|----------------------------------------------|
| `feat`     | A new feature                               |
| `fix`      | A bug fix                                   |
| `docs`     | Documentation only                          |
| `chore`    | Tooling, dependencies, build, misc          |
| `test`     | Adding or updating tests                    |
| `refactor` | Code change that neither fixes a bug nor adds a feature |

Example:

```
feat(openai): add gpt-4o model support
fix(config): reject zero TTL when caching is enabled
docs(api): document /v1/models response shape
```

### 6. Push and open a pull request

```bash
git push origin feature/my-feature
```

Open a Pull Request against `main`. Describe what changed and why, reference any related issues, and note any updates to API, configuration, or providers that downstream consumers should know about.

## Adding a New Provider

1. Create a new file in `crates/gateway-core/src/providers/` implementing the `Provider` trait from `traits.rs`.
2. Add the provider to the `mod.rs` re-exports.
3. Add its configuration schema in `gateway-config/src/schema.rs`.
4. Update validation logic in `gateway-config/src/validation/mod.rs` if the new provider adds validation rules.
5. Add tests in the provider's `tests.rs`.

See [docs/providers.md](docs/providers.md) for the provider interface and existing implementations.

## Documentation

The repo tracks the following docs (see the [production-readiness spec](openspec/specs/production-readiness/spec.md)):

- [README.md](README.md) — overview, install, usage, config, API, contributing
- [CONTRIBUTING.md](CONTRIBUTING.md) — this file
- [docs/api-reference.md](docs/api-reference.md) — HTTP endpoints, error mapping, auth, SSE
- [docs/configuration.md](docs/configuration.md) — configuration reference and validation rules
- [docs/providers.md](docs/providers.md) — provider trait and implementations

Update the relevant doc when you change an endpoint, a config field, or a provider.

## CI

GitHub Actions runs on push to `main`/`develop` and on pull requests: build, test, clippy with `-D warnings`, and `fmt --check`. Ensure your branch passes all of these before submitting.

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.