# Tributary Gateway

[![CI](https://github.com/allentv/tributary-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/allentv/tributary-gateway/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/allentv/tributary-gateway)](https://github.com/allentv/tributary-gateway/releases)
[![License](https://img.shields.io/github/license/allentv/tributary-gateway)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-latest-blue)](https://allentv.github.io/tributary-gateway/)

A high-throughput, low-latency proxy for AI provider APIs. Your application talks to one unified endpoint; the gateway handles routing, rate limiting, cost metering, response caching, and event-driven plugin pipelines across OpenAI, Anthropic, and other providers.

![Tributary Playground — chat, key management, and admin views](docs/screenshots/playground-chat.png)

**Key capabilities:**

- **Provider abstraction** — unified interface for OpenAI, Anthropic, Google, and custom providers
- **Streaming** — streams responses chunk-by-chunk as SSE without buffering the full response
- **Rate limiting** — per-key and per-provider token bucket limiting via `governor`
- **Cost metering** — track token usage and estimated cost per request, key, and provider (per-key usage recording currently covers non-streaming responses)
- **Response caching** — deduplicate identical requests with configurable TTL (memory or Redis)
- **Event system** — async event bus with filtered subscriptions, webhook delivery, and priority-based plugin dispatch
- **Plugin system** — event-bus plugins for alerting, audit logging, and provider health monitoring; `cache-warmer` (no-op), `header-injection` (debug logging only), and `metrics-exporter` (logs at shutdown) are registered placeholder plugins that demonstrate the plugin lifecycle
- **User & API key management** — JWT authentication, user store, API key lifecycle, SSO merge, invitation flows
- **Config** — declarative YAML/TOML configuration with `${ENV_VAR}` substitution and schema validation
- **Observability** — tracing, OpenTelemetry metrics, and OTLP export
- **Embedded UI** — Vite+TypeScript web playground for chat, key management, and user administration

## Architecture

A Cargo workspace with six crates, each with a clear responsibility:

| Crate | Responsibility |
|-------|----------------|
| `gateway-core` | Domain types, provider trait + implementations (OpenAI, Anthropic, Google, Azure, Bedrock, Vertex, custom), routing, middleware, storage, telemetry, user/key stores |
| `gateway-api` | Axum HTTP server: chat completions, health/readiness probes, user/key/event/usage handlers, embedded web UI |
| `gateway-cli` | CLI for configuration validation, status, cache management, and bootstrapping |
| `gateway-config` | Configuration schema definitions and validation (YAML/TOML/JSON) with modular schema types |
| `gateway-events` | Event bus, filtered subscriptions, plugin system, webhook delivery, plugin registry |
| `mock-provider` | Mock OpenAI-compatible provider used for benchmarking and tests |

## Quick Start

Get a gateway running with Docker Compose (first build compiles the image from
source and can take 10–20 minutes on a cold cache):

```bash
git clone https://github.com/allentv/tributary-gateway.git
cd tributary-gateway
cp .env.example .env
# edit .env: add provider API keys and generate a JWT secret
#   GATEWAY_JWT_SECRET=$(openssl rand -hex 32)
docker compose up -d
curl http://localhost:8080/health
```

On the first run the gateway prints a one-time admin password:

```bash
docker compose logs gateway | grep -A3 '\[bootstrap\]'
```

Log in at **http://localhost:8080/ui**, create an API key, and start sending
requests. Full walkthrough: [Getting Started](https://allentv.github.io/tributary-gateway/getting-started).

Prefer binaries or Kubernetes? See [Install prebuilt artifacts](#install-prebuilt-artifacts) and the [deployment docs](https://allentv.github.io/tributary-gateway/deployment).

## Getting Started (from source)

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) **1.96+** (edition 2024), including Cargo — CI pins `1.96.0`; local dev via [mise](https://mise.jdx.dev/) uses `1.98` (see `.mise.toml`)
- [Node.js](https://nodejs.org/) **24+** and [pnpm](https://pnpm.io/) — required to build the embedded web UI
- At least one provider API key (OpenAI, Anthropic, …) and a value for `GATEWAY_JWT_SECRET` (see below)

### Build the web UI (required on a fresh clone)

`gateway-api` embeds its UI at compile time with `rust-embed` (`#[folder = "src/ui/dist/"]`), and `src/ui/dist/` is gitignored. On a fresh clone `cargo build` **fails** until the dist bundle exists, so build it first:

```bash
cd crates/gateway-api/src/ui
pnpm install --frozen-lockfile
pnpm build
cd ../../..
```

### Build & Test

```bash
cargo build              # build the workspace
cargo test --workspace   # run all tests
cargo clippy --workspace
cargo fmt
```

### Environment variables

The gateway **refuses to start** without these: the shipped `config/default.yaml` substitutes `${VAR}` values, and startup aborts if `GATEWAY_JWT_SECRET` is unset or still the known placeholder.

```bash
export OPENAI_API_KEY=sk-...       # your provider key(s)
export ANTHROPIC_API_KEY=sk-ant-...
export GATEWAY_JWT_SECRET=$(openssl rand -hex 32)
```

Validation requires **every provider block in the loaded config to have a non-empty key** — if you don't use a provider, remove its block from the config.

### Run

```bash
cargo run --bin gateway-api   # start the API server
cargo run --bin gateway-cli    # CLI config/status tools
```

### Authentication (fails closed)

With the shipped default config (`auth.required: true`), any request without a valid credential — an API key or a session JWT — gets **`401 Unauthorized`**. Only `/health`, `/ready`, `/v1/auth/login`, SSO/invitation endpoints, and the static `/ui` files are public.

To get a credential:

1. **First run only:** if the user store is empty, the gateway mints an admin account and prints it **once** on stdout:
   ```
   [bootstrap] first run — admin credentials (shown once):
   [bootstrap]   user:     admin@example.com
   [bootstrap]   password: <24-char random password>
   ```
   (With Docker, read it from `docker compose logs gateway` before it scrolls away.)
2. Log in at **http://localhost:8080/ui** (or `POST /v1/auth/login`) with those credentials.
3. Create an API key in the UI (Key Management) or via `POST /v1/keys`, then send it as `Authorization: Bearer <key>`.

### Install prebuilt artifacts

You don't have to build from source:

- **Container image:** `docker pull ghcr.io/allentv/tributary-gateway` — multi-arch (amd64/arm64) image published to GHCR on every `v*` tag (`latest`, `v<version>`, and `sha-<short>` tags; see `.github/workflows/release.yml`).
- **Release binaries:** each GitHub Release ships standalone `gateway-api` binaries — `gateway-api-linux-amd64`, `gateway-api-linux-arm64`, `gateway-api-macos-amd64`, `gateway-api-macos-arm64`.

## Configuration

Configure via YAML or TOML. Environment variables are referenced as `${VAR_NAME}`.

```yaml
server:
  host: "0.0.0.0"
  port: 8080
  workers: 4

providers:
  openai:
    api_key: "${OPENAI_API_KEY}"
    base_url: "https://api.openai.com/v1"
    models:
      - gpt-4
      - gpt-3.5-turbo
    rate_limit:
      requests_per_minute: 60
      tokens_per_minute: 100000
  anthropic:
    api_key: "${ANTHROPIC_API_KEY}"
    base_url: "https://api.anthropic.com/v1"
    models:
      - claude-3-opus
      - claude-3-sonnet
    rate_limit:
      requests_per_minute: 30

routing:
  default_provider: "openai"
  fallback_providers:
    - anthropic

cache:
  enabled: true
  ttl_seconds: 3600
  max_size: 10000

telemetry:
  enabled: true
  endpoint: "http://localhost:4317"
  service_name: "tributary-gateway"
```

## API

### Chat Completions

`POST /v1/chat/completions` — an OpenAI-compatible endpoint:

```json
{
  "model": "gpt-4",
  "messages": [
    { "role": "system", "content": "You are a helpful assistant." },
    { "role": "user", "content": "Hello, world!" }
  ],
  "max_tokens": 1024,
  "temperature": 0.7,
  "stream": false
}
```

Response includes the generated content plus token usage. Set `"stream": true` to receive Server-Sent Events.

First request (auth is required by default — see [Authentication](#authentication-fails-closed)):

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "Hello, world!"}],
    "max_tokens": 128
  }'
```

### Health & Readiness

```
GET /health   # liveness probe
GET /ready    # readiness probe (checks configured providers)
```

### Management Endpoints

```
POST   /v1/auth/login          # JWT login
GET    /v1/users               # List users (admin)
POST   /v1/users               # Create user (admin)
GET    /v1/users/:id           # Get user
POST   /v1/invitations         # Create invitation
POST   /v1/invitations/:token/accept # Accept invitation (self-registration)
GET    /v1/keys                # List API keys
POST   /v1/keys                # Create API key
DELETE /v1/keys/:id            # Revoke API key
GET    /v1/usage/stats         # Usage statistics
GET    /events                 # List event types
GET    /events/subscriptions   # List event subscriptions
POST   /events/subscribe       # Create event subscription
DELETE /events/subscribe/:id   # Remove event subscription
```

These are a subset of the ~40 routes the axum router registers — see `crates/gateway-api/src/router.rs` for the full list (providers CRUD, audit log, SSO/SAML, MCP gateway, error stats, cache stats, and more).

### Web UI

The server serves an embedded web playground at **http://localhost:8080/ui** (routes `/ui` and `/ui/*path`): chat against providers, manage API keys, and administer users. Log in with the bootstrap admin credentials from the first run.

### Errors

Errors return structured responses with appropriate HTTP status codes:

| Error | HTTP Status | Description |
|-------|-------------|-------------|
| `ModelNotSupported` | 400 | Model not supported by the provider |
| `Authentication` | 401 | Invalid or missing API key |
| `ProviderNotFound` | 404 | Requested provider is not configured |
| `Provider` | 502 | Error from upstream provider |
| `Timeout` | 504 | Request to upstream provider timed out |
| `RateLimitExceeded` | 429 | Rate limit exceeded |
| `Configuration` | 500 | Gateway configuration error |

## Documentation

- **[Documentation site](https://allentv.github.io/tributary-gateway/)** — getting started, quick start, configuration, API reference, architecture, deployment, and benchmarks
- [`docs/api-reference.md`](docs/api-reference.md) — endpoints, auth, SSE streaming, error mapping
- [`docs/configuration.md`](docs/configuration.md) — schema, env substitution, validation rules
- [`docs/providers.md`](docs/providers.md) — the provider trait and built-in providers
- [CONTRIBUTING.md](CONTRIBUTING.md) — how to contribute and commit
- [`docs/implementation-plan.md`](docs/implementation-plan.md) — original implementation plan
- [`openspec/`](openspec/) — requirements (`specs/`) and active work (`changes/`)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
