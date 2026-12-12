## Why

Prospective-user review: clients can send `tools` / `tool_choice` (JSON mode
and other unsupported parameters were silently dropped, too). No provider
request struct carried `tools`, so function calling never reached the model;
returned tool calls were discarded and `finish_reason` was fabricated as
`"stop"`. Separately, unknown/unsupported request fields (e.g.
`response_format`, `top_p`) were silently dropped or surfaced as axum's raw
422 instead of an OpenAI-shaped error.

## What Changes

- **Request**: `ChatRequest` gains first-class `tool_choice` (with `tools`
  becoming typed); each provider translates `tools`/`tool_choice` into its
  native wire format (OpenAI/Azure passthrough, Anthropic
  `name/description/input_schema`, Bedrock camelCase `toolConfig/toolSpec`,
  Vertex `functionDeclarations` + `toolConfig.functionCallingConfig`).
- **Response**: provider responses translate tool calls back to OpenAI shape
  (`choices[].message.tool_calls`, `finish_reason: "tool_calls"`); streaming
  deltas carry incremental `tool_calls`; `finish_reason` comes from the
  provider's stop reason instead of a hardcoded `"stop"`.
- **Multi-turn**: `role:"tool"` messages (`tool_call_id`) and assistant
  messages containing `tool_calls` are translated per provider (Anthropic
  `tool_result`/`tool_use`, Bedrock `toolResult`/`toolUse`,
  Vertex `functionResponse`/`functionCall`, OpenAI/Azure passthrough).
- **Strictness**: `ChatRequest` denies unknown fields; `/v1/chat/completions`
  maps deserialization failures to OpenAI-shaped 400 `invalid_request_error`
  responses naming the offending field (never axum's raw 422).
- The MCP tool-injection block in `handlers/chat.rs` stays and now reaches
  the model through the same translation path.

## Capabilities

### New Capabilities
_None._

### Modified Capabilities
- `provider-abstraction` — tool definitions/choices are translated to each provider's wire format on request and back to OpenAI shape on response, including streaming and multi-turn tool messages.
- `http-api` — chat completions reject unknown request fields with OpenAI-shaped 400 errors and expose `tool_calls` / real `finish_reason` in responses.

## Impact

- Affected source: `gateway-core/src/types/mod.rs`, `providers/{openai,azure,anthropic,bedrock,vertex}`, `gateway-api/src/handlers/chat.rs` (plus inline tests; `mock-provider` is self-contained).
- Bedrock streaming parsing moves from non-existent SSE lines to the real
  `application/vnd.amazon.eventstream` framing with camelCase event names.
- `tools: []` (empty) remains a no-op; requests without `tools` behave exactly
  as before.