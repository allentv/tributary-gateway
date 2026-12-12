## ADDED Requirements

### Requirement: Chat requests reject unknown or unsupported fields honestly
- `POST /v1/chat/completions` MUST reject request bodies containing fields the gateway does not support (e.g. `response_format`, `top_p`, `stop`, `seed`, `n`, `logprobs`, `reasoning_effort`) with HTTP 400 — never axum's raw 422 — and an OpenAI-shaped body: `{"error": {"message": …, "type": "invalid_request_error", "param": <field>, "code": <code>}}`.
- The `message` MUST name the offending field, and `param` MUST carry that field's name when it can be determined from the deserialization error.
- Multimodal (array-valued) `messages[].content` MUST be rejected the same way, naming `content`.
- Malformed JSON MUST map to 400 `invalid_request_error` with code `invalid_json`.
- Requests without `Content-Type: application/json` MUST keep returning 415.

#### Scenario: Unknown field
- **WHEN** a client posts a chat request containing `"response_format": {"type":"json_object"}`
- **THEN** the response is 400 with `error.type == "invalid_request_error"`, `error.param == "response_format"`, and `error.message` contains `response_format`

#### Scenario: Multimodal content array
- **WHEN** a client posts a message whose `content` is an array of parts
- **THEN** the response is 400 `invalid_request_error` naming the `content` field

#### Scenario: Normal request unaffected
- **WHEN** a client posts a request with only supported fields (`model`, `messages`, `max_tokens`, `temperature`, `stream`, `provider`, `tools`, `tool_choice`)
- **THEN** the request is processed as before (validation/router errors keep their existing shapes)

### Requirement: Chat responses expose tool calls and real finish reasons
- Non-streaming chat responses MUST include `choices[].finish_reason` taken from the provider (client-visible values include `"stop"`, `"length"`, `"tool_calls"`), and `choices[].message.tool_calls` when present.
- Streaming SSE `data` events MUST forward `delta.tool_calls` unchanged when the provider stream carries them.
- MCP tool injection in the chat handler MUST remain enabled where configured; injected tools reach the model through provider translation.

#### Scenario: Tool call round trip
- **WHEN** a client posts a request with `tools` and the upstream provider returns a tool call
- **THEN** the client receives `finish_reason: "tool_calls"` and the OpenAI `tool_calls` array with `id`, `type: "function"`, `function.name` and JSON-string `function.arguments`

#### Scenario: Text response unchanged
- **WHEN** a provider returns a plain text completion
- **THEN** the response body is unchanged apart from the (provider-derived) `finish_reason`, and no `tool_calls` key is emitted