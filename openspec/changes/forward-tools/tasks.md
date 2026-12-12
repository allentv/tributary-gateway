## 1. Types (gateway-core/src/types/mod.rs)

- [x] 1.1 Add `ToolDefinition`, `ToolChoice`, `ToolCall`, `ToolCallDelta`; `Message` gains `tool_call_id` + `tool_calls`; `ChatResponse` gains `tool_calls` + `finish_reason`; `Delta` gains `tool_calls`
- [x] 1.2 `ChatRequest`: typed `tools`, new `tool_choice`, `deny_unknown_fields`; `Message.content` rejects multimodal arrays with an error naming the field
- [x] 1.3 Update all struct literal call sites (providers, router/middleware tests, handler tests)

## 2. Strict request rejection (gateway-api/src/handlers/chat.rs)

- [x] 2.1 Map `Json` extractor rejections to OpenAI-shaped 400 `invalid_request_error` (param/code naming the field); keep MCP injection
- [x] 2.2 Non-streaming response carries `tool_calls` + provider `finish_reason`; streaming forwards `delta.tool_calls`
- [x] 2.3 Tests: unknown field → 400 shaped naming field; multimodal content → 400; normal request unchanged; handler round trip via local mock upstream (tools forwarded, tool_calls returned in OpenAI shape)

## 3. Providers — request translation

- [x] 3.1 OpenAI + Azure: passthrough `tools`, `tool_choice`, `tool_call_id`/`tool_calls` message fields
- [x] 3.2 Anthropic: flatten to `name/description/input_schema`, `tool_choice {auto|any|tool|none}`; `tool_result`/`tool_use` message blocks
- [x] 3.3 Bedrock: camelCase `toolConfig/toolSpec/inputSchema`, `toolChoice {auto|any|tool{name}}` (none → omit tools); `toolResult`/`toolUse` content blocks; fix existing snake_case request fields
- [x] 3.4 Vertex: `functionDeclarations`, `toolConfig.functionCallingConfig {mode, allowedFunctionNames}`; `functionResponse`/`functionCall` parts

## 4. Providers — response translation

- [x] 4.1 OpenAI + Azure: parse `message.tool_calls`, forward real `finish_reason` (incl. streaming `delta.tool_calls`)
- [x] 4.2 Anthropic: `tool_use` blocks → `tool_calls`, `stop_reason` → `finish_reason` (`tool_use` → `tool_calls`); streaming `content_block_start`/`input_json_delta` deltas
- [x] 4.3 Bedrock: `toolUse` blocks → `tool_calls`, `stopReason` → `finish_reason`; eventstream frame decoding + camelCase streaming events (`contentBlockStart`, `contentBlockDelta.toolUse.input`, `messageStop`, `metadata` usage)
- [x] 4.4 Vertex: `functionCall` parts → `tool_calls`, `finishReason` mapping; streaming function-call deltas with stable ids/indexes

## 5. Tests & verification

- [x] 5.1 Per-provider request translation tests (tools + each `tool_choice` value), Bedrock tests pin camelCase names
- [x] 5.2 Per-provider response translation tests incl. `finish_reason`; streaming delta assembly tests
- [x] 5.3 Multi-turn tool message translation tests per provider
- [x] 5.4 `cargo fmt` + `cargo check -p gateway-core -p gateway-api` + `cargo clippy -p gateway-api -p gateway-core --tests -- -D warnings` + `cargo test -p gateway-core -p gateway-api` green