use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use sha2::Digest;
use tracing::instrument;

use crate::error::GatewayError;
use crate::providers::traits::Provider;
use crate::types::{
    ChatChunk, ChatRequest, ChatResponse, Delta, Message, Role, TokenUsage, ToolCall, ToolCallDelta, ToolCallFunction,
    ToolCallFunctionDelta, ToolChoice, ToolChoiceMode, parse_tool_arguments,
};
use serde_json::Value;

const BEDROCK_MODELS: &[&str] = &[
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "anthropic.claude-3-5-haiku-20241022-v2:0",
    "anthropic.claude-3-opus-20240229-v1:0",
    "anthropic.claude-3-sonnet-20240229-v1:0",
    "anthropic.claude-3-haiku-20240307-v1:0",
    "amazon.titan-text-express-v1",
    "amazon.titan-text-lite-v1",
    "meta.llama3-70b-instruct-v1:0",
    "meta.llama3-8b-instruct-v1:0",
    "meta.llama3.1-70b-instruct-v1:0",
    "meta.llama3.1-8b-instruct-v1:0",
    "mistral.mistral-7b-instruct-v0:2",
    "mistral.mistral-large-2402-v1:0",
    "mistral.mixtral-8x7b-instruct-v0:1",
];

/// AWS Bedrock Converse API request format (wire keys are camelCase).
#[derive(Debug, Serialize)]
struct BedrockConverseRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<Vec<BedrockSystemContent>>,
    messages: Vec<BedrockMessage>,
    #[serde(rename = "inferenceConfig", skip_serializing_if = "Option::is_none")]
    inference_config: Option<BedrockInferenceConfig>,
    #[serde(rename = "toolConfig", skip_serializing_if = "Option::is_none")]
    tool_config: Option<BedrockToolConfig>,
}

#[derive(Debug, Serialize)]
struct BedrockSystemContent {
    text: String,
}

#[derive(Debug, Serialize)]
struct BedrockMessage {
    role: String,
    content: Vec<BedrockContent>,
}

/// One Converse content block: plain text, a tool result, or a tool call.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum BedrockContent {
    Text {
        text: String,
    },
    ToolResult {
        #[serde(rename = "toolResult")]
        tool_result: BedrockToolResult,
    },
    ToolUse {
        #[serde(rename = "toolUse")]
        tool_use: BedrockToolUse,
    },
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BedrockToolResult {
    tool_use_id: String,
    content: Vec<BedrockToolResultContent>,
}

#[derive(Debug, Serialize)]
struct BedrockToolResultContent {
    text: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BedrockToolUse {
    tool_use_id: String,
    name: String,
    input: Value,
}

#[derive(Debug, Serialize)]
struct BedrockInferenceConfig {
    #[serde(rename = "maxTokens", skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

/// `toolConfig` of the Converse request (camelCase keys).
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BedrockToolConfig {
    tools: Vec<BedrockTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<BedrockToolChoice>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BedrockTool {
    tool_spec: BedrockToolSpec,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BedrockToolSpec {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    input_schema: Value,
}

/// Externally tagged: `{"auto":{}} | {"any":{}} | {"tool":{"name":…}}`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
enum BedrockToolChoice {
    Auto {},
    Any {},
    Tool { name: String },
}

/// AWS Bedrock Converse API response format (camelCase wire keys).
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockConverseResponse {
    output: BedrockOutput,
    usage: BedrockUsage,
    #[serde(default)]
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BedrockOutput {
    message: BedrockResponseMessage,
}

#[derive(Debug, Deserialize)]
struct BedrockResponseMessage {
    #[allow(dead_code)]
    role: String,
    content: Vec<BedrockResponseContent>,
}

/// Response blocks: `{"text":…}` or `{"toolUse":{toolUseId,name,input}}`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum BedrockResponseContent {
    Text {
        text: String,
    },
    ToolUse {
        #[serde(rename = "toolUse")]
        tool_use: BedrockResponseToolUse,
    },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockResponseToolUse {
    tool_use_id: String,
    name: String,
    input: Value,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockUsage {
    input_tokens: u32,
    output_tokens: u32,
}

/// Map a Bedrock `stopReason` onto an OpenAI `finish_reason`.
fn map_finish_reason(stop_reason: &str) -> String {
    match stop_reason {
        "toolUse" => "tool_calls".to_string(),
        "max_tokens" => "length".to_string(),
        "end_turn" | "stop_sequence" => "stop".to_string(),
        other => other.to_string(),
    }
}

/// Streaming event payloads, keyed by the frame's `:event-type` header.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockContentBlockStart {
    #[serde(default)]
    start: Option<BedrockStreamBlockStart>,
    content_block_index: u32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockStreamBlockStart {
    #[serde(default)]
    tool_use: Option<BedrockStreamToolUseStart>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockStreamToolUseStart {
    tool_use_id: String,
    name: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockContentBlockDelta {
    #[serde(default)]
    delta: Option<BedrockStreamDelta>,
    content_block_index: u32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockStreamDelta {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    tool_use: Option<BedrockStreamToolUseDelta>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockStreamToolUseDelta {
    #[serde(default)]
    input: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockMessageStop {
    stop_reason: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockMetadata {
    #[serde(default)]
    usage: Option<BedrockStreamUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BedrockStreamUsage {
    #[serde(default)]
    input_tokens: Option<u32>,
    #[serde(default)]
    output_tokens: Option<u32>,
}

/// Default request timeout for AWS Bedrock API calls (30 seconds)
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// AWS Bedrock provider implementation
///
/// Bedrock uses the Converse API with AWS SigV4 authentication.
/// The endpoint is: `https://bedrock-runtime.{region}.amazonaws.com/model/{model}/converse`
///
/// Authentication requires AWS credentials (access key, secret key, and region).
/// The provider supports multiple model families through Bedrock's unified API.
pub struct BedrockProvider {
    client: reqwest::Client,
    access_key: String,
    secret_key: String,
    region: String,
    base_url: String,
}

impl BedrockProvider {
    /// Create a new AWS Bedrock provider with default timeout
    pub fn new(access_key: String, secret_key: String, region: String, base_url: String) -> Self {
        Self::with_timeout(access_key, secret_key, region, base_url, DEFAULT_TIMEOUT)
    }

    /// Create a new AWS Bedrock provider with a custom request timeout
    pub fn with_timeout(
        access_key: String,
        secret_key: String,
        region: String,
        base_url: String,
        timeout: Duration,
    ) -> Self {
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .expect("Failed to build reqwest client");
        Self {
            client,
            access_key,
            secret_key,
            region,
            base_url,
        }
    }

    /// Convert internal messages to Bedrock Converse API format
    fn convert_messages(messages: &[Message]) -> (Option<Vec<BedrockSystemContent>>, Vec<BedrockMessage>) {
        let mut system = None;
        let mut bedrock_messages = Vec::new();

        for msg in messages {
            match msg.role {
                Role::System => {
                    system = Some(vec![BedrockSystemContent {
                        text: msg.content.clone(),
                    }]);
                }
                Role::User => {
                    bedrock_messages.push(BedrockMessage {
                        role: "user".to_string(),
                        content: vec![BedrockContent::Text {
                            text: msg.content.clone(),
                        }],
                    });
                }
                Role::Assistant => {
                    let content = match &msg.tool_calls {
                        Some(calls) if !calls.is_empty() => {
                            let mut blocks = Vec::new();
                            if !msg.content.is_empty() {
                                blocks.push(BedrockContent::Text {
                                    text: msg.content.clone(),
                                });
                            }
                            for call in calls {
                                blocks.push(BedrockContent::ToolUse {
                                    tool_use: BedrockToolUse {
                                        tool_use_id: call.id.clone(),
                                        name: call.function.name.clone(),
                                        input: parse_tool_arguments(&call.function.arguments),
                                    },
                                });
                            }
                            blocks
                        }
                        _ => vec![BedrockContent::Text {
                            text: msg.content.clone(),
                        }],
                    };
                    bedrock_messages.push(BedrockMessage {
                        role: "assistant".to_string(),
                        content,
                    });
                }
                Role::Tool => {
                    // Tool results ride in a user message as a toolResult member.
                    bedrock_messages.push(BedrockMessage {
                        role: "user".to_string(),
                        content: vec![BedrockContent::ToolResult {
                            tool_result: BedrockToolResult {
                                tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                                content: vec![BedrockToolResultContent {
                                    text: msg.content.clone(),
                                }],
                            },
                        }],
                    });
                }
            }
        }

        (system, bedrock_messages)
    }

    /// Build the Converse request (shared by streaming and non-streaming).
    fn build_request(request: &ChatRequest) -> BedrockConverseRequest {
        let (system, messages) = Self::convert_messages(&request.messages);
        BedrockConverseRequest {
            system,
            messages,
            inference_config: Some(BedrockInferenceConfig {
                max_tokens: request.max_tokens,
                temperature: request.temperature,
            }),
            tool_config: Self::convert_tool_config(request),
        }
    }

    /// Translate OpenAI-shaped tools into Converse `toolConfig` (all-camelCase).
    /// `tool_choice: "none"` has no Bedrock equivalent, so the whole tool
    /// configuration is omitted — the model then cannot call anything.
    fn convert_tool_config(request: &ChatRequest) -> Option<BedrockToolConfig> {
        if matches!(
            request.tool_choice,
            Some(ToolChoice::Mode(ToolChoiceMode::None))
        ) {
            return None;
        }
        let tools = request.tools.as_ref().filter(|t| !t.is_empty())?;

        let tool_choice = match request.tool_choice.as_ref() {
            None => None,
            Some(ToolChoice::Mode(ToolChoiceMode::Auto)) => Some(BedrockToolChoice::Auto {}),
            Some(ToolChoice::Mode(ToolChoiceMode::Required)) => Some(BedrockToolChoice::Any {}),
            // Handled by the early return above; kept for exhaustiveness.
            Some(ToolChoice::Mode(ToolChoiceMode::None)) => return None,
            Some(ToolChoice::Function { function, .. }) => Some(BedrockToolChoice::Tool {
                name: function.name.clone(),
            }),
        };

        Some(BedrockToolConfig {
            tools: tools
                .iter()
                .map(|t| BedrockTool {
                    tool_spec: BedrockToolSpec {
                        name: t.function.name.clone(),
                        description: t.function.description.clone(),
                        input_schema: t.function.parameters.clone(),
                    },
                })
                .collect(),
            tool_choice,
        })
    }

    /// Translate a parsed Converse response: text blocks are joined, `toolUse`
    /// blocks become OpenAI `tool_calls`, `stopReason` drives `finish_reason`.
    fn to_chat_response(&self, bedrock_response: BedrockConverseResponse, model: String) -> ChatResponse {
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        for block in &bedrock_response.output.message.content {
            match block {
                BedrockResponseContent::Text { text } => content.push_str(text),
                BedrockResponseContent::ToolUse { tool_use } => tool_calls.push(ToolCall {
                    id: tool_use.tool_use_id.clone(),
                    r#type: "function".to_string(),
                    function: ToolCallFunction {
                        name: tool_use.name.clone(),
                        arguments: tool_use.input.to_string(),
                    },
                }),
            }
        }

        ChatResponse {
            id: format!("bedrock-{}", chrono::Utc::now().timestamp_millis()),
            content,
            usage: TokenUsage::new(
                bedrock_response.usage.input_tokens,
                bedrock_response.usage.output_tokens,
            ),
            model,
            provider: self.name().to_string(),
            created_at: chrono::Utc::now(),
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            finish_reason: bedrock_response
                .stop_reason
                .as_deref()
                .map(map_finish_reason),
        }
    }

    /// Build the Bedrock Converse endpoint URL
    fn endpoint_url(&self, model: &str) -> String {
        format!(
            "https://bedrock-runtime.{}.amazonaws.com/model/{}/converse",
            self.region, model
        )
    }

    /// Build the Bedrock Converse streaming endpoint URL
    fn endpoint_url_stream(&self, model: &str) -> String {
        format!(
            "https://bedrock-runtime.{}.amazonaws.com/model/{}/converse-stream",
            self.region, model
        )
    }

    /// Generate AWS SigV4 signature for Bedrock API calls
    fn generate_signature(&self, method: &str, url: &str, payload: &[u8], timestamp: &str) -> String {
        // AWS SigV4 signature generation
        // This is a simplified version for demonstration
        let date = &timestamp[..8];
        let credential_scope = format!("{}/{}/aws4_request", date, self.region);
        let canonical_request = format!(
            "{}\n{}\n\nhost:{}\n\n{}\n{}\n{}",
            method,
            url.split('?').next().unwrap_or(""),
            url.split("://")
                .nth(1)
                .unwrap_or("")
                .split('/')
                .next()
                .unwrap_or(""),
            "host",
            credential_scope,
            hex::encode(sha2::Sha256::digest(payload))
        );

        let string_to_sign = format!(
            "AWS4-HMAC-SHA256\n{}\n{}\n{}",
            timestamp,
            credential_scope,
            hex::encode(sha2::Sha256::digest(canonical_request.as_bytes()))
        );

        let k_date = hmac_sha256(format!("AWS4{}", self.secret_key).as_bytes(), date);
        let k_region = hmac_sha256(&k_date, &self.region);
        let k_service = hmac_sha256(&k_region, "bedrock");
        let k_signing = hmac_sha256(&k_service, "aws4_request");
        let signature = hex::encode(hmac_sha256(&k_signing, &string_to_sign));

        format!(
            "AWS4-HMAC-SHA256 Credential={}/{}, SignedHeaders=host, Signature={}",
            self.access_key, credential_scope, signature
        )
    }
}

/// Simple HMAC-SHA256 helper
fn hmac_sha256(key: &[u8], data: &str) -> Vec<u8> {
    use hmac::{Hmac, Mac};
    use sha2::Sha256;
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("HMAC can take key of any size");
    mac.update(data.as_bytes());
    mac.finalize().into_bytes().to_vec()
}

/// Decode one `application/vnd.amazon.eventstream` frame from the front of
/// `buf`, removing the consumed bytes. Returns `None` while the buffer holds
/// an incomplete frame; structurally invalid data clears the buffer (the
/// framing cannot be resynced reliably).
///
/// Frame layout: `[total_len u32][headers_len u32][prelude_crc u32]`
/// `[headers][payload][message_crc u32]`, all big-endian.
fn take_eventstream_frame(buf: &mut Vec<u8>) -> Option<(String, Vec<u8>)> {
    const PRELUDE: usize = 12;
    const CRC: usize = 4;
    if buf.len() < PRELUDE + CRC {
        return None;
    }
    let total = u32::from_be_bytes(buf[0..4].try_into().expect("4 bytes")) as usize;
    let headers_len = u32::from_be_bytes(buf[4..8].try_into().expect("4 bytes")) as usize;
    if total < PRELUDE + CRC || headers_len > total - PRELUDE - CRC {
        buf.clear();
        return None;
    }
    if buf.len() < total {
        return None;
    }

    let headers = &buf[PRELUDE..PRELUDE + headers_len];
    let payload = buf[PRELUDE + headers_len..total - CRC].to_vec();

    // Header: `[name_len u8][name][value_type u8][value]`.
    let mut event_type = String::new();
    let mut message_type = String::new();
    let mut pos = 0usize;
    while pos < headers.len() {
        let name_len = headers[pos] as usize;
        pos += 1;
        if pos + name_len > headers.len() {
            break;
        }
        let name = std::str::from_utf8(&headers[pos..pos + name_len]).unwrap_or("");
        pos += name_len;
        if pos >= headers.len() {
            break;
        }
        let value_type = headers[pos];
        pos += 1;
        // Value widths per the eventstream spec; 6/7 (bytes/string) carry a
        // u16 length prefix.
        let width = match value_type {
            0 | 1 => 0, // bool true/false
            2 => 1,     // int8
            3 => 2,     // int16
            4 => 4,     // int32
            5 => 8,     // int64
            6 | 7 => {
                if pos + 2 > headers.len() {
                    break;
                }
                2 + u16::from_be_bytes([headers[pos], headers[pos + 1]]) as usize
            }
            8 => 8,  // timestamp
            9 => 16, // uuid
            _ => break,
        };
        if pos + width > headers.len() {
            break;
        }
        if value_type == 7 {
            let value = &headers[pos + 2..pos + width];
            let text = String::from_utf8_lossy(value);
            match name {
                ":event-type" => event_type = text.into_owned(),
                ":message-type" => message_type = text.into_owned(),
                _ => {}
            }
        }
        pos += width;
    }

    buf.drain(..total);
    if event_type.is_empty() && message_type != "event" && !message_type.is_empty() {
        event_type = message_type;
    }
    (!event_type.is_empty()).then_some((event_type, payload))
}

/// Stateful Converse-stream translation: eventstream frames in, OpenAI
/// [`ChatChunk`]s out. `toolUse` blocks become `delta.tool_calls` (index per
/// call, `id`+`name` on the opening chunk, input fragments afterwards) and
/// `stopReason` drives the terminal `finish_reason`.
struct BedrockStreamTranslator {
    id: String,
    model: String,
    next_tool_index: usize,
    tool_index_by_block: std::collections::HashMap<u32, usize>,
    stop_reason: Option<String>,
    usage: Option<TokenUsage>,
    emitted_terminal: bool,
}

impl BedrockStreamTranslator {
    fn new(model: String) -> Self {
        Self {
            id: format!("bedrock-{}", chrono::Utc::now().timestamp_millis()),
            model,
            next_tool_index: 0,
            tool_index_by_block: std::collections::HashMap::new(),
            stop_reason: None,
            usage: None,
            emitted_terminal: false,
        }
    }

    fn handle(&mut self, event_type: &str, payload: &[u8]) -> Vec<ChatChunk> {
        match event_type {
            "contentBlockStart" => {
                let Ok(event) = serde_json::from_slice::<BedrockContentBlockStart>(payload) else {
                    return Vec::new();
                };
                let Some(tool_use) = event.start.and_then(|s| s.tool_use) else {
                    return Vec::new();
                };
                let tool_index = self.next_tool_index;
                self.next_tool_index += 1;
                self.tool_index_by_block
                    .insert(event.content_block_index, tool_index);
                vec![self.chunk(
                    Delta {
                        role: None,
                        content: None,
                        tool_calls: Some(vec![ToolCallDelta {
                            index: tool_index,
                            id: Some(tool_use.tool_use_id),
                            r#type: Some("function".to_string()),
                            function: Some(ToolCallFunctionDelta {
                                name: Some(tool_use.name),
                                arguments: Some(String::new()),
                            }),
                        }]),
                    },
                    None,
                    None,
                )]
            }
            "contentBlockDelta" => {
                let Ok(event) = serde_json::from_slice::<BedrockContentBlockDelta>(payload) else {
                    return Vec::new();
                };
                let Some(delta) = event.delta else {
                    return Vec::new();
                };
                if let Some(text) = delta.text.filter(|t| !t.is_empty()) {
                    return vec![self.chunk(
                        Delta {
                            role: None,
                            content: Some(text),
                            tool_calls: None,
                        },
                        None,
                        None,
                    )];
                }
                let Some(tool_use) = delta.tool_use else {
                    return Vec::new();
                };
                let arguments = match tool_use.input {
                    Some(Value::String(fragment)) => fragment,
                    Some(other) => other.to_string(),
                    None => return Vec::new(),
                };
                let tool_index = self
                    .tool_index_by_block
                    .get(&event.content_block_index)
                    .copied()
                    .unwrap_or(self.next_tool_index.saturating_sub(1));
                vec![self.chunk(
                    Delta {
                        role: None,
                        content: None,
                        tool_calls: Some(vec![ToolCallDelta {
                            index: tool_index,
                            id: None,
                            r#type: None,
                            function: Some(ToolCallFunctionDelta {
                                name: None,
                                arguments: Some(arguments),
                            }),
                        }]),
                    },
                    None,
                    None,
                )]
            }
            "messageStop" => {
                if let Ok(event) = serde_json::from_slice::<BedrockMessageStop>(payload) {
                    self.stop_reason = Some(event.stop_reason);
                }
                self.emitted_terminal = true;
                let finish_reason = self.stop_reason.as_deref().map(map_finish_reason);
                let usage = self.usage.clone();
                vec![self.chunk(
                    Delta {
                        role: None,
                        content: None,
                        tool_calls: None,
                    },
                    finish_reason,
                    usage,
                )]
            }
            "metadata" => {
                let Ok(event) = serde_json::from_slice::<BedrockMetadata>(payload) else {
                    return Vec::new();
                };
                if let Some(usage) = event.usage {
                    self.usage = Some(TokenUsage::new(
                        usage.input_tokens.unwrap_or(0),
                        usage.output_tokens.unwrap_or(0),
                    ));
                }
                // When metadata arrives before messageStop the terminal chunk
                // already carries the usage; afterwards emit it on its own.
                if self.emitted_terminal && self.usage.is_some() {
                    vec![self.chunk(
                        Delta {
                            role: None,
                            content: None,
                            tool_calls: None,
                        },
                        None,
                        self.usage.clone(),
                    )]
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        }
    }

    fn chunk(&self, delta: Delta, finish_reason: Option<String>, usage: Option<TokenUsage>) -> ChatChunk {
        ChatChunk {
            id: self.id.clone(),
            model: self.model.clone(),
            delta,
            finish_reason,
            usage,
        }
    }
}

#[async_trait]
impl Provider for BedrockProvider {
    #[instrument(skip(self, request), fields(provider = "bedrock"))]
    async fn complete_chat(&self, request: ChatRequest) -> Result<ChatResponse, GatewayError> {
        if !self.supports_model(&request.model) {
            return Err(GatewayError::ModelNotSupported {
                model: request.model.clone(),
                provider: self.name().to_string(),
            });
        }

        let bedrock_request = Self::build_request(&request);

        let url = self.endpoint_url(&request.model);

        let payload =
            serde_json::to_vec(&bedrock_request).map_err(|e| GatewayError::provider("bedrock", e.to_string()))?;

        let timestamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
        let authorization = self.generate_signature("POST", &url, &payload, &timestamp);

        let response = self
            .client
            .post(&url)
            .header("Authorization", &authorization)
            .header("X-Amz-Date", &timestamp)
            .header("Content-Type", "application/json")
            .header(
                "X-Amz-Content-Sha256",
                &hex::encode(sha2::Sha256::digest(&payload)),
            )
            .body(payload)
            .send()
            .await
            .map_err(|e| GatewayError::provider("bedrock", e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".to_string());
            return Err(GatewayError::provider(
                "bedrock",
                format!("HTTP {status}: {body}"),
            ));
        }

        let bedrock_response: BedrockConverseResponse = response
            .json()
            .await
            .map_err(|e| GatewayError::provider("bedrock", e.to_string()))?;

        Ok(self.to_chat_response(bedrock_response, request.model))
    }

    #[instrument(skip(self, request), fields(provider = "bedrock"))]
    async fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> Result<BoxStream<'static, Result<ChatChunk, GatewayError>>, GatewayError> {
        if !self.supports_model(&request.model) {
            return Err(GatewayError::ModelNotSupported {
                model: request.model.clone(),
                provider: self.name().to_string(),
            });
        }

        let bedrock_request = Self::build_request(&request);

        let url = self.endpoint_url_stream(&request.model);

        let payload =
            serde_json::to_vec(&bedrock_request).map_err(|e| GatewayError::provider("bedrock", e.to_string()))?;

        let timestamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
        let authorization = self.generate_signature("POST", &url, &payload, &timestamp);

        let response = self
            .client
            .post(&url)
            .header("Authorization", &authorization)
            .header("X-Amz-Date", &timestamp)
            .header("Content-Type", "application/json")
            .header(
                "X-Amz-Content-Sha256",
                &hex::encode(sha2::Sha256::digest(&payload)),
            )
            .body(payload)
            .send()
            .await
            .map_err(|e| GatewayError::provider("bedrock", e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".to_string());
            return Err(GatewayError::provider(
                "bedrock",
                format!("HTTP {status}: {body}"),
            ));
        }

        let mut translator = BedrockStreamTranslator::new(request.model.clone());
        let mut buffer: Vec<u8> = Vec::new();

        let stream = response
            .bytes_stream()
            .flat_map(move |result| match result {
                Ok(bytes) => {
                    buffer.extend_from_slice(&bytes);
                    let mut chunks = Vec::new();
                    while let Some((event_type, payload)) = take_eventstream_frame(&mut buffer) {
                        for chunk in translator.handle(&event_type, &payload) {
                            chunks.push(Ok(chunk));
                        }
                    }
                    futures::stream::iter(chunks).boxed()
                }
                Err(e) => {
                    futures::stream::once(async move { Err(GatewayError::provider("bedrock", e.to_string())) }).boxed()
                }
            })
            .boxed();

        Ok(stream)
    }

    fn name(&self) -> &str {
        "bedrock"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    fn supported_models(&self) -> Vec<&str> {
        BEDROCK_MODELS.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::types::{ChatRequest, Message, Role};

    fn create_provider() -> BedrockProvider {
        BedrockProvider::new(
            "test-access-key".to_string(),
            "test-secret-key".to_string(),
            "us-east-1".to_string(),
            "https://bedrock-runtime.us-east-1.amazonaws.com".to_string(),
        )
    }

    fn create_request(model: &str) -> ChatRequest {
        ChatRequest {
            messages: vec![Message {
                role: Role::User,
                content: "Hello".to_string(),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            }],
            model: model.to_string(),
            max_tokens: None,
            temperature: None,
            stream: false,
            provider: None,
            tools: None,
            tool_calls: None,
            tool_choice: None,
        }
    }

    #[test]
    fn test_provider_name() {
        let provider = create_provider();
        assert_eq!(provider.name(), "bedrock");
    }

    #[test]
    fn test_supports_streaming() {
        let provider = create_provider();
        assert!(provider.supports_streaming());
    }

    #[test]
    fn test_supported_models() {
        let provider = create_provider();
        let models = provider.supported_models();
        assert!(models.contains(&"anthropic.claude-3-5-sonnet-20241022-v2:0"));
        assert!(models.contains(&"anthropic.claude-3-opus-20240229-v1:0"));
        assert!(models.contains(&"amazon.titan-text-express-v1"));
        assert!(models.contains(&"meta.llama3-70b-instruct-v1:0"));
        assert!(models.contains(&"mistral.mistral-7b-instruct-v0:2"));
        assert_eq!(models.len(), 14);
    }

    #[test]
    fn test_supports_model_known() {
        let provider = create_provider();
        assert!(provider.supports_model("anthropic.claude-3-5-sonnet-20241022-v2:0"));
        assert!(provider.supports_model("amazon.titan-text-express-v1"));
        assert!(provider.supports_model("meta.llama3-70b-instruct-v1:0"));
    }

    #[test]
    fn test_supports_model_unknown() {
        let provider = create_provider();
        assert!(!provider.supports_model("gpt-4o"));
        assert!(!provider.supports_model("nonexistent-model"));
    }

    #[test]
    fn test_complete_chat_unsupported_model() {
        let provider = create_provider();
        let request = create_request("unsupported-model");

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(provider.complete_chat(request));

        assert!(result.is_err());
        match result.unwrap_err() {
            GatewayError::ModelNotSupported { model, provider: p } => {
                assert_eq!(model, "unsupported-model");
                assert_eq!(p, "bedrock");
            }
            other => panic!("Expected ModelNotSupported, got: {:?}", other),
        }
    }

    #[test]
    fn test_stream_chat_unsupported_model() {
        let provider = create_provider();
        let request = create_request("unsupported-model");

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(provider.stream_chat(request));

        match result {
            Err(GatewayError::ModelNotSupported { model, provider: p }) => {
                assert_eq!(model, "unsupported-model");
                assert_eq!(p, "bedrock");
            }
            _other => panic!("Expected ModelNotSupported, got stream result"),
        }
    }

    #[test]
    fn test_convert_messages() {
        let messages = vec![
            Message {
                role: Role::System,
                content: "You are a helper".to_string(),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            Message {
                role: Role::User,
                content: "Hi".to_string(),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            Message {
                role: Role::Assistant,
                content: "Hello!".to_string(),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            Message {
                role: Role::Tool,
                content: "tool result".to_string(),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];

        let (system, bedrock_messages) = BedrockProvider::convert_messages(&messages);
        assert!(system.is_some());
        assert_eq!(system.unwrap()[0].text, "You are a helper");
        assert_eq!(bedrock_messages.len(), 3);
        assert_eq!(bedrock_messages[0].role, "user");
        assert_eq!(bedrock_messages[1].role, "assistant");
        assert_eq!(bedrock_messages[2].role, "user");
    }

    #[test]
    fn test_new_provider_stores_config() {
        let provider = BedrockProvider::new(
            "my-access".to_string(),
            "my-secret".to_string(),
            "us-west-2".to_string(),
            "https://bedrock-runtime.us-west-2.amazonaws.com".to_string(),
        );
        assert_eq!(provider.name(), "bedrock");
        assert_eq!(provider.access_key, "my-access");
        assert_eq!(provider.secret_key, "my-secret");
        assert_eq!(provider.region, "us-west-2");
    }

    #[test]
    fn test_with_timeout_provider() {
        let provider = BedrockProvider::with_timeout(
            "my-access".to_string(),
            "my-secret".to_string(),
            "us-west-2".to_string(),
            "https://bedrock-runtime.us-west-2.amazonaws.com".to_string(),
            Duration::from_secs(60),
        );
        assert_eq!(provider.name(), "bedrock");
        assert_eq!(provider.access_key, "my-access");
    }

    #[test]
    fn test_endpoint_url() {
        let provider = create_provider();
        let url = provider.endpoint_url("anthropic.claude-3-5-sonnet-20241022-v2:0");
        assert!(url.contains("bedrock-runtime.us-east-1.amazonaws.com"));
        assert!(url.contains("/model/anthropic.claude-3-5-sonnet-20241022-v2:0/converse"));
    }

    #[test]
    fn test_endpoint_url_stream() {
        let provider = create_provider();
        let url = provider.endpoint_url_stream("anthropic.claude-3-5-sonnet-20241022-v2:0");
        assert!(url.contains("bedrock-runtime.us-east-1.amazonaws.com"));
        assert!(url.contains("/model/anthropic.claude-3-5-sonnet-20241022-v2:0/converse-stream"));
    }

    #[test]
    fn test_bedrock_converse_response_deserialization() {
        // Converse wire keys are camelCase: stopReason, inputTokens, outputTokens.
        let json = r#"{
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Hello, how can I help?"}]
                }
            },
            "usage": {
                "inputTokens": 10,
                "outputTokens": 20
            },
            "stopReason": "end_turn"
        }"#;
        let response: BedrockConverseResponse = serde_json::from_str(json).unwrap();
        assert_eq!(response.output.message.role, "assistant");
        match &response.output.message.content[0] {
            BedrockResponseContent::Text { text } => {
                assert_eq!(text, "Hello, how can I help?");
            }
            other => panic!("Expected text block, got {other:?}"),
        }
        assert_eq!(response.usage.input_tokens, 10);
        assert_eq!(response.usage.output_tokens, 20);
        assert_eq!(response.stop_reason.as_deref(), Some("end_turn"));
    }

    /// Build a real eventstream frame (headers + payload + CRC slots).
    fn encode_header(name: &str, value: &str) -> Vec<u8> {
        let mut header = Vec::new();
        header.push(name.len() as u8);
        header.extend_from_slice(name.as_bytes());
        header.push(7); // string value type
        header.extend_from_slice(&(value.len() as u16).to_be_bytes());
        header.extend_from_slice(value.as_bytes());
        header
    }

    fn make_frame(event_type: &str, payload: &str) -> Vec<u8> {
        let mut headers = encode_header(":message-type", "event");
        headers.extend(encode_header(":event-type", event_type));
        let headers_len = headers.len() as u32;
        let total = (12 + headers.len() + payload.len() + 4) as u32;
        let mut frame = Vec::new();
        frame.extend(total.to_be_bytes());
        frame.extend(headers_len.to_be_bytes());
        frame.extend(0u32.to_be_bytes()); // prelude CRC (not validated)
        frame.extend(headers);
        frame.extend(payload.as_bytes());
        frame.extend(0u32.to_be_bytes()); // message CRC (not validated)
        frame
    }

    #[test]
    fn test_eventstream_frame_decoding_across_chunk_boundaries() {
        let frame = make_frame("messageStop", r#"{"stopReason":"toolUse"}"#);

        let mut buf = Vec::new();
        buf.extend_from_slice(&frame[..5]);
        assert!(
            take_eventstream_frame(&mut buf).is_none(),
            "partial frame must wait for more bytes"
        );

        buf.extend_from_slice(&frame[5..]);
        let (event_type, payload) = take_eventstream_frame(&mut buf).expect("complete frame");
        assert_eq!(event_type, "messageStop");
        assert_eq!(
            String::from_utf8(payload).unwrap(),
            r#"{"stopReason":"toolUse"}"#
        );
        assert!(buf.is_empty(), "frame must be consumed");
    }

    #[test]
    fn test_eventstream_decoder_skips_garbage() {
        // A length prefix far beyond any sane frame: structurally invalid, so
        // the buffer is cleared instead of desyncing forever.
        let mut buf = vec![0xFFu8; 20];
        assert!(take_eventstream_frame(&mut buf).is_none());
        assert!(buf.is_empty(), "garbage must be discarded");

        // Two frames back-to-back decode in order.
        let mut buf = make_frame("contentBlockStop", r#"{"contentBlockIndex":0}"#);
        buf.extend(make_frame("messageStop", r#"{"stopReason":"end_turn"}"#));
        let first = take_eventstream_frame(&mut buf).unwrap();
        assert_eq!(first.0, "contentBlockStop");
        let second = take_eventstream_frame(&mut buf).unwrap();
        assert_eq!(second.0, "messageStop");
        assert!(buf.is_empty());
    }

    fn weather_tool() -> crate::types::ToolDefinition {
        crate::types::ToolDefinition {
            r#type: "function".to_string(),
            function: crate::types::ToolFunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: serde_json::json!({"type":"object","properties":{}}),
            },
        }
    }

    #[test]
    fn test_build_request_pins_camel_case_tool_config() {
        let mut request = create_request("anthropic.claude-3-5-sonnet-20241022");
        request.max_tokens = Some(256);
        request.tools = Some(vec![weather_tool()]);
        request.tool_choice = Some(ToolChoice::Function {
            r#type: "function".to_string(),
            function: crate::types::ToolChoiceFunction {
                name: "get_weather".to_string(),
            },
        });

        let upstream = serde_json::to_value(BedrockProvider::build_request(&request)).unwrap();

        // snake_case spellings must not appear anywhere in the wire payload.
        let wire = upstream.to_string();
        assert!(!wire.contains("tool_config"), "snake_case leaked: {wire}");
        assert!(!wire.contains("tool_spec"), "snake_case leaked: {wire}");
        assert!(!wire.contains("input_schema"), "snake_case leaked: {wire}");
        assert!(!wire.contains("tool_choice"), "snake_case leaked: {wire}");
        assert!(
            !wire.contains("inference_config"),
            "snake_case leaked: {wire}"
        );
        assert!(!wire.contains("max_tokens"), "snake_case leaked: {wire}");

        let config = &upstream["toolConfig"];
        assert_eq!(config["tools"][0]["toolSpec"]["name"], "get_weather");
        assert_eq!(config["tools"][0]["toolSpec"]["description"], "Get weather");
        assert_eq!(
            config["tools"][0]["toolSpec"]["inputSchema"]["type"],
            "object"
        );
        assert_eq!(
            config["toolChoice"],
            serde_json::json!({"tool": {"name": "get_weather"}})
        );
        assert_eq!(upstream["inferenceConfig"]["maxTokens"], 256);
    }

    #[test]
    fn test_convert_tool_config_maps_tool_choice_values() {
        let mut request = create_request("anthropic.claude-3-5-sonnet-20241022");
        request.tools = Some(vec![weather_tool()]);

        let cases = [
            (
                ToolChoice::Mode(ToolChoiceMode::Auto),
                serde_json::json!({"auto": {}}),
            ),
            (
                ToolChoice::Mode(ToolChoiceMode::Required),
                serde_json::json!({"any": {}}),
            ),
        ];
        for (choice, expected) in cases {
            request.tool_choice = Some(choice);
            let config = BedrockProvider::convert_tool_config(&request).expect("tool config");
            assert_eq!(serde_json::to_value(config.tool_choice).unwrap(), expected);
        }

        // `none` and empty/absent tools omit the whole toolConfig.
        request.tool_choice = Some(ToolChoice::Mode(ToolChoiceMode::None));
        assert!(BedrockProvider::convert_tool_config(&request).is_none());
        request.tool_choice = None;
        request.tools = Some(vec![]);
        assert!(BedrockProvider::convert_tool_config(&request).is_none());
        request.tools = None;
        assert!(BedrockProvider::convert_tool_config(&request).is_none());
    }

    #[test]
    fn test_convert_messages_multi_turn_tool_traffic() {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: String::new(),
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![crate::types::ToolCall {
                    id: "call_1".to_string(),
                    r#type: "function".to_string(),
                    function: crate::types::ToolCallFunction {
                        name: "get_weather".to_string(),
                        arguments: "{\"city\":\"Paris\"}".to_string(),
                    },
                }]),
            },
            Message {
                role: Role::Tool,
                content: "sunny".to_string(),
                name: None,
                tool_call_id: Some("call_1".to_string()),
                tool_calls: None,
            },
        ];

        let (_, converted) = BedrockProvider::convert_messages(&messages);
        assert_eq!(converted.len(), 2);

        assert_eq!(converted[0].role, "assistant");
        assert_eq!(
            serde_json::to_value(&converted[0].content).unwrap(),
            serde_json::json!([
                {"toolUse": {"toolUseId": "call_1", "name": "get_weather", "input": {"city": "Paris"}}}
            ])
        );

        assert_eq!(converted[1].role, "user");
        assert_eq!(
            serde_json::to_value(&converted[1].content).unwrap(),
            serde_json::json!([
                {"toolResult": {"toolUseId": "call_1", "content": [{"text": "sunny"}]}}
            ])
        );
    }

    #[test]
    fn test_to_chat_response_translates_tool_use_blocks() {
        let json = r#"{
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "Checking weather. "},
                        {"toolUse": {"toolUseId": "call_1", "name": "get_weather", "input": {"city": "Paris"}}}
                    ]
                }
            },
            "usage": {"inputTokens": 7, "outputTokens": 3},
            "stopReason": "toolUse"
        }"#;
        let provider = create_provider();
        let response: BedrockConverseResponse = serde_json::from_str(json).unwrap();
        let resp = provider.to_chat_response(response, "anthropic.claude-3-5-sonnet-20241022".to_string());

        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(resp.content, "Checking weather. ");
        let calls = resp.tool_calls.as_ref().expect("tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"Paris\"}");
        assert_eq!(resp.usage.total_tokens, 10);
    }

    #[test]
    fn test_to_chat_response_text_stop_reason_maps_to_stop() {
        let json = r#"{
            "output": {"message": {"role": "assistant", "content": [{"text": "Hi"}]}},
            "usage": {"inputTokens": 1, "outputTokens": 1},
            "stopReason": "end_turn"
        }"#;
        let provider = create_provider();
        let response: BedrockConverseResponse = serde_json::from_str(json).unwrap();
        let resp = provider.to_chat_response(response, "amazon.titan-text-lite-v1".to_string());
        assert_eq!(resp.content, "Hi");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert!(resp.tool_calls.is_none());
    }

    #[test]
    fn test_stream_translator_assembles_tool_call_deltas() {
        let events = [
            ("contentBlockStart", r#"{"contentBlockIndex":0,"start":{}}"#),
            (
                "contentBlockStart",
                r#"{"contentBlockIndex":1,"start":{"toolUse":{"toolUseId":"call_1","name":"get_weather"}}}"#,
            ),
            (
                "contentBlockDelta",
                r#"{"contentBlockIndex":1,"delta":{"toolUse":{"input":"{\"city\":"}}}"#,
            ),
            (
                "contentBlockDelta",
                r#"{"contentBlockIndex":1,"delta":{"toolUse":{"input":"\"Paris\"}"}}}"#,
            ),
            ("messageStop", r#"{"stopReason":"toolUse"}"#),
            (
                "metadata",
                r#"{"usage":{"inputTokens":7,"outputTokens":3}}"#,
            ),
        ];

        let mut translator = BedrockStreamTranslator::new("anthropic.claude-3-5-sonnet-20241022".to_string());
        let mut chunks = Vec::new();
        for (event_type, payload) in events {
            chunks.extend(translator.handle(event_type, payload.as_bytes()));
        }

        // text-block start emits nothing; opening + 2 fragments + terminal + usage.
        assert_eq!(chunks.len(), 5);

        let opening = chunks[0].delta.tool_calls.as_ref().expect("opening");
        assert_eq!(opening[0].index, 0, "block index 1 maps to tool index 0");
        assert_eq!(opening[0].id.as_deref(), Some("call_1"));
        assert_eq!(opening[0].r#type.as_deref(), Some("function"));
        assert_eq!(
            opening[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather")
        );

        let mut arguments = String::new();
        for chunk in &chunks[1..3] {
            let calls = chunk.delta.tool_calls.as_ref().expect("fragment");
            assert_eq!(calls[0].index, 0);
            assert!(calls[0].id.is_none());
            arguments.push_str(
                calls[0]
                    .function
                    .as_ref()
                    .unwrap()
                    .arguments
                    .as_deref()
                    .unwrap_or(""),
            );
        }
        assert_eq!(arguments, "{\"city\":\"Paris\"}");

        let terminal = &chunks[3];
        assert_eq!(terminal.finish_reason.as_deref(), Some("tool_calls"));
        assert!(terminal.usage.is_none(), "usage arrives with metadata");

        let usage_chunk = &chunks[4];
        assert!(usage_chunk.finish_reason.is_none());
        assert_eq!(usage_chunk.usage.as_ref().unwrap().total_tokens, 10);
    }
}
