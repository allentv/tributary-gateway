## ADDED Requirements

### Requirement: Tool definitions and choices are translated to each provider's wire format
- The gateway MUST accept OpenAI-shaped `tools` (`[{type:"function", function:{name, description, parameters}}]`) and `tool_choice` (`"auto"|"none"|"required"|{"type":"function","function":{"name":…}}`) on chat requests and MUST forward them to the provider in that provider's native format.
- OpenAI and Azure MUST receive `tools` and `tool_choice` verbatim (passthrough).
- Anthropic MUST receive flattened tools (`[{name, description, input_schema}]`) and `tool_choice` mapped as `auto`→`{"type":"auto"}`, `required`→`{"type":"any"}`, specific function→`{"type":"tool","name":…}`, `none`→`{"type":"none"}`.
- Bedrock MUST receive camelCase `toolConfig: [{toolSpec:{name, description, inputSchema:{json: schema}}}]` and `toolChoice` mapped as `auto`→`{"auto":{}}`, `required`→`{"any":{}}`, specific function→`{"tool":{"name":…}}`; `none` MUST omit the tool configuration. Bedrock request fields MUST use the Converse API's camelCase names.
- Vertex MUST receive `tools: [{functionDeclarations:[{name, description, parameters}]}]` and `toolConfig: {functionCallingConfig: {mode: "AUTO"|"ANY"|"NONE", allowedFunctionNames: […]}}` (`required`→`ANY`, specific function→`ANY` + `allowedFunctionNames`).
- A request without `tools` MUST produce the same provider request as before this change; `tools: []` MUST NOT alter behavior.
- The MCP tool-injection block in the chat handler MUST continue to run and its injected tools MUST flow through the same provider translation.

#### Scenario: OpenAI request passthrough
- **WHEN** a request with two tools and `tool_choice: "required"` is routed to the OpenAI provider
- **THEN** the upstream request body contains `tools` and `tool_choice` exactly as the client sent them

#### Scenario: Anthropic flattening
- **WHEN** a request with a `get_weather` function tool and `tool_choice: {"type":"function","function":{"name":"get_weather"}}` is routed to the Anthropic provider
- **THEN** the upstream request contains `tools: [{name:"get_weather", …, input_schema: <parameters>}]` and `tool_choice: {"type":"tool","name":"get_weather"}`

#### Scenario: Bedrock camelCase
- **WHEN** a request with tools is routed to the Bedrock provider
- **THEN** the upstream body contains `toolConfig` (never `tool_config`) with `toolSpec`/`inputSchema` keys spelled in camelCase

#### Scenario: Vertex modes
- **WHEN** a request with `tool_choice: "none"` is routed to the Vertex provider
- **THEN** the upstream request contains `toolConfig.functionCallingConfig.mode: "NONE"`

### Requirement: Provider tool calls are returned in OpenAI response shape
- Non-streaming responses MUST carry `choices[].message.tool_calls: [{id, type:"function", function:{name, arguments}}]` (arguments JSON-encoded as a string) when the model invoked tools.
- `finish_reason` MUST come from the provider's stop reason: `"tool_calls"` when the model invoked tools, `"stop"` only for a real text stop; it MUST NOT be fabricated as `"stop"` on the tool path.
- Anthropic `tool_use` content blocks MUST map to `tool_calls` and `stop_reason: "tool_use"` MUST map to `finish_reason: "tool_calls"`.
- Bedrock `toolUse` content blocks MUST map to `tool_calls` and `stopReason: "toolUse"` MUST map to `finish_reason: "tool_calls"`; the Bedrock stream MUST be decoded from `application/vnd.amazon.eventstream` frames using camelCase event names (`contentBlockStart`, `contentBlockDelta`, `messageStop`, `metadata`).
- Vertex `functionCall` parts MUST map to `tool_calls` with synthesized ids and `finishReason` MUST map to OpenAI `finish_reason`.

#### Scenario: Anthropic tool response
- **WHEN** an Anthropic response contains a `tool_use` block and `stop_reason: "tool_use"`
- **THEN** the client receives `finish_reason: "tool_calls"` and one `tool_calls` entry whose `function.arguments` is the block input serialized as a JSON string

#### Scenario: Bedrock text response unchanged
- **WHEN** a Bedrock response ends with `stopReason: "end_turn"` and no `toolUse` blocks
- **THEN** the client receives `finish_reason: "stop"` and no `tool_calls`

### Requirement: Streaming responses carry incremental tool call deltas
- Streaming chunks MUST forward tool calls as OpenAI `delta.tool_calls: [{index, id?, type?, function:{name?, arguments?}}]`; the chunk that opens a tool call MUST carry its `id` and `name`, subsequent chunks MUST append argument fragments, and the final chunk MUST carry `finish_reason: "tool_calls"`.
- Anthropic `content_block_start` (`tool_use`) and `input_json_delta` (`partial_json`) events MUST be translated to those deltas.
- Bedrock `contentBlockStart`/`contentBlockDelta` (`toolUse.input` fragments) events MUST be translated to those deltas.
- Vertex `functionCall` parts MUST be translated to those deltas with stable `index` and synthesized `id`.

#### Scenario: Tool call across stream chunks
- **WHEN** a provider streams a tool call split into a start event and argument fragments
- **THEN** the first outgoing chunk's `delta.tool_calls[0]` contains `id`, `type` and `function.name`, later chunks contain only `function.arguments` fragments with the same `index`, and the last chunk has `finish_reason: "tool_calls"`

### Requirement: Multi-turn tool messages are translated per provider
- Requests MUST accept assistant messages containing `tool_calls` and `role:"tool"` messages carrying `tool_call_id` + result content.
- OpenAI/Azure MUST receive those messages verbatim.
- Anthropic MUST translate `role:"tool"` to a user message containing a `tool_result` block keyed by `tool_use_id`, and assistant `tool_calls` to `tool_use` content blocks, without disturbing system-message extraction.
- Bedrock MUST translate `role:"tool"` to a user message containing a `toolResult {toolUseId, content}` member and assistant `tool_calls` to `toolUse {toolUseId, name, input}` members.
- Vertex MUST translate `role:"tool"` to `functionResponse {name, response}` parts (name resolved from the assistant message that issued the call, falling back to `tool_call_id`) and assistant `tool_calls` to `functionCall` parts.

#### Scenario: Anthropic round trip
- **WHEN** a conversation containing an assistant `tool_calls` message followed by a `role:"tool"` result message is routed to Anthropic
- **THEN** the upstream messages contain a `tool_use` block in the assistant message and a `tool_result` block referencing the same id in the following user message