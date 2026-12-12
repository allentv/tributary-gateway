use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use tracing::instrument;

use crate::error::GatewayError;
use crate::providers::traits::Provider;
use crate::types::{
    ChatChunk, ChatRequest, ChatResponse, Delta, Message, Role, TokenUsage, ToolCall, ToolCallDelta, ToolCallFunction,
    ToolCallFunctionDelta, ToolChoice, ToolChoiceMode,
};
use serde_json::Value;

const ANTHROPIC_MODELS: &[&str] = &[
    "claude-sonnet-4-20250514",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
];

/// Anthropic API request format
#[derive(Debug, Serialize)]
struct AnthropicRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    system: Option<String>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<AnthropicToolChoice>,
}

/// Anthropic's flattened tool definition (`input_schema`, not `parameters`).
#[derive(Debug, Serialize)]
struct AnthropicTool {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    input_schema: Value,
}

/// Anthropic's `tool_choice` variants: `{"type":"auto"|"any"|"tool"|"none"}`.
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum AnthropicToolChoice {
    Auto,
    Any,
    Tool { name: String },
    None,
}

#[derive(Debug, Serialize)]
struct AnthropicMessage {
    role: String,
    content: AnthropicContentBody,
}

/// String content for plain messages, block arrays for tool traffic.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum AnthropicContentBody {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
    },
}

/// Anthropic API response format
#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    id: String,
    content: Vec<AnthropicResponseContent>,
    model: String,
    usage: Option<AnthropicUsage>,
    #[serde(default)]
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicResponseContent {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

/// Map an Anthropic `stop_reason` onto an OpenAI `finish_reason`.
fn map_finish_reason(stop_reason: &str) -> String {
    match stop_reason {
        "tool_use" => "tool_calls".to_string(),
        "max_tokens" => "length".to_string(),
        "end_turn" | "stop_sequence" | "pause_turn" => "stop".to_string(),
        other => other.to_string(),
    }
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

/// Anthropic streaming response events
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
#[allow(dead_code)]
enum AnthropicStreamEvent {
    #[serde(rename = "content_block_delta")]
    ContentBlockDelta { index: usize, delta: AnthropicDelta },
    #[serde(rename = "content_block_start")]
    ContentBlockStart {
        index: usize,
        content_block: AnthropicStreamContentBlock,
    },
    #[serde(rename = "content_block_stop")]
    ContentBlockStop { index: usize },
    #[serde(rename = "message_stop")]
    MessageStop,
    #[serde(rename = "message_start")]
    MessageStart { message: AnthropicStreamMessage },
    #[serde(rename = "message_delta")]
    MessageDelta {
        usage: AnthropicStreamUsage,
        #[serde(default)]
        stop_reason: Option<String>,
    },
    #[serde(rename = "ping")]
    Ping,
}

#[derive(Debug, Deserialize)]
struct AnthropicDelta {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    partial_json: Option<String>,
}

/// Start-of-block payload: `{"type":"tool_use","id":…,"name":…}` for tools.
#[derive(Debug, Deserialize)]
struct AnthropicStreamContentBlock {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct AnthropicStreamMessage {
    id: String,
    #[serde(default)]
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicStreamUsage {
    #[serde(default)]
    output_tokens: u32,
}

/// Default request timeout for Anthropic API calls (30 seconds)
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// Anthropic provider implementation
pub struct AnthropicProvider {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
}

impl AnthropicProvider {
    /// Create a new Anthropic provider with default timeout
    pub fn new(api_key: String, base_url: String) -> Self {
        Self::with_timeout(api_key, base_url, DEFAULT_TIMEOUT)
    }

    /// Create a new Anthropic provider with a custom request timeout
    pub fn with_timeout(api_key: String, base_url: String, timeout: Duration) -> Self {
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .expect("Failed to build reqwest client");
        Self {
            client,
            api_key,
            base_url,
        }
    }

    /// Join `endpoint` onto a configured base URL, producing
    /// `{root}/v1/{endpoint}` whether or not the base ends with `/v1`
    /// (trailing slashes are ignored).
    ///
    /// Both `https://api.anthropic.com` and `https://api.anthropic.com/v1`
    /// normalize to `https://api.anthropic.com/v1/messages`.
    pub fn endpoint_url(base_url: &str, endpoint: &str) -> String {
        let base = base_url.trim_end_matches('/');
        let root = base.strip_suffix("/v1").unwrap_or(base);
        format!("{root}/v1/{endpoint}")
    }

    fn convert_messages(messages: &[Message]) -> (Option<String>, Vec<AnthropicMessage>) {
        let mut system = None;
        let mut api_messages = Vec::new();

        for msg in messages {
            match msg.role {
                Role::System => {
                    system = Some(msg.content.clone());
                }
                Role::User => {
                    api_messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: AnthropicContentBody::Text(msg.content.clone()),
                    });
                }
                Role::Assistant => {
                    let content = match &msg.tool_calls {
                        Some(calls) if !calls.is_empty() => {
                            let mut blocks = Vec::new();
                            if !msg.content.is_empty() {
                                blocks.push(AnthropicContentBlock::Text {
                                    text: msg.content.clone(),
                                });
                            }
                            for call in calls {
                                blocks.push(AnthropicContentBlock::ToolUse {
                                    id: call.id.clone(),
                                    name: call.function.name.clone(),
                                    input: crate::types::parse_tool_arguments(&call.function.arguments),
                                });
                            }
                            AnthropicContentBody::Blocks(blocks)
                        }
                        _ => AnthropicContentBody::Text(msg.content.clone()),
                    };
                    api_messages.push(AnthropicMessage {
                        role: "assistant".to_string(),
                        content,
                    });
                }
                Role::Tool => {
                    // Tool results ride in a user message as a tool_result block.
                    api_messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: AnthropicContentBody::Blocks(vec![AnthropicContentBlock::ToolResult {
                            tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                            content: msg.content.clone(),
                        }]),
                    });
                }
            }
        }

        (system, api_messages)
    }

    /// Translate OpenAI-shaped tools into Anthropic's flattened form.
    /// Returns `(None, None)` when there is nothing to send, so `tools: []`
    /// stays a no-op.
    fn convert_tools(request: &ChatRequest) -> (Option<Vec<AnthropicTool>>, Option<AnthropicToolChoice>) {
        let Some(tools) = request.tools.as_ref().filter(|t| !t.is_empty()) else {
            return (None, None);
        };

        let converted = tools
            .iter()
            .map(|t| AnthropicTool {
                name: t.function.name.clone(),
                description: t.function.description.clone(),
                input_schema: t.function.parameters.clone(),
            })
            .collect();

        let choice = request.tool_choice.as_ref().map(|c| match c {
            ToolChoice::Mode(ToolChoiceMode::Auto) => AnthropicToolChoice::Auto,
            ToolChoice::Mode(ToolChoiceMode::None) => AnthropicToolChoice::None,
            ToolChoice::Mode(ToolChoiceMode::Required) => AnthropicToolChoice::Any,
            ToolChoice::Function { function, .. } => AnthropicToolChoice::Tool {
                name: function.name.clone(),
            },
        });

        (Some(converted), choice)
    }

    /// Build the upstream payload (shared by streaming and non-streaming).
    fn build_request(request: &ChatRequest, stream: bool) -> AnthropicRequest {
        let (system, messages) = Self::convert_messages(&request.messages);
        let (tools, tool_choice) = Self::convert_tools(request);
        AnthropicRequest {
            model: request.model.clone(),
            messages,
            max_tokens: request.max_tokens.unwrap_or(4096),
            temperature: request.temperature,
            system,
            stream,
            tools,
            tool_choice,
        }
    }

    /// Translate a parsed upstream response: text blocks are joined, `tool_use`
    /// blocks become OpenAI `tool_calls`, and `stop_reason` drives
    /// `finish_reason`.
    fn to_chat_response(&self, anthropic_response: AnthropicResponse) -> ChatResponse {
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        for block in &anthropic_response.content {
            match block {
                AnthropicResponseContent::Text { text } => content.push_str(text),
                AnthropicResponseContent::ToolUse { id, name, input } => {
                    tool_calls.push(ToolCall {
                        id: id.clone(),
                        r#type: "function".to_string(),
                        function: ToolCallFunction {
                            name: name.clone(),
                            arguments: input.to_string(),
                        },
                    });
                }
            }
        }

        let usage = anthropic_response
            .usage
            .map(|u| TokenUsage::new(u.input_tokens, u.output_tokens))
            .unwrap_or_else(|| TokenUsage::new(0, 0));

        ChatResponse {
            id: anthropic_response.id,
            content,
            usage,
            model: anthropic_response.model,
            provider: self.name().to_string(),
            created_at: chrono::Utc::now(),
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            finish_reason: anthropic_response
                .stop_reason
                .as_deref()
                .map(map_finish_reason),
        }
    }
}

/// Stateful Anthropic SSE → [`ChatChunk`] translation: `tool_use` blocks
/// become OpenAI `delta.tool_calls` (sequential index, `id`+`name` on the
/// opening chunk, argument fragments afterwards) and the captured stop reason
/// drives the terminal chunk's `finish_reason`.
struct AnthropicStreamTranslator {
    id: String,
    model: String,
    next_tool_index: usize,
    tool_index_by_block: std::collections::HashMap<usize, usize>,
    stop_reason: Option<String>,
    input_tokens: u32,
    output_tokens: u32,
}

impl AnthropicStreamTranslator {
    fn new(model: String) -> Self {
        Self {
            id: String::new(),
            model,
            next_tool_index: 0,
            tool_index_by_block: std::collections::HashMap::new(),
            stop_reason: None,
            input_tokens: 0,
            output_tokens: 0,
        }
    }

    fn usage(&self) -> Option<TokenUsage> {
        (self.input_tokens > 0 || self.output_tokens > 0)
            .then(|| TokenUsage::new(self.input_tokens, self.output_tokens))
    }

    fn handle(&mut self, event: AnthropicStreamEvent) -> Vec<ChatChunk> {
        match event {
            AnthropicStreamEvent::MessageStart { message } => {
                if !message.id.is_empty() {
                    self.id = message.id;
                }
                if let Some(usage) = message.usage {
                    self.input_tokens = usage.input_tokens;
                }
                Vec::new()
            }
            AnthropicStreamEvent::MessageDelta { usage, stop_reason } => {
                self.output_tokens = usage.output_tokens;
                if stop_reason.is_some() {
                    self.stop_reason = stop_reason;
                }
                Vec::new()
            }
            AnthropicStreamEvent::ContentBlockStart {
                index,
                content_block,
            } => {
                if content_block.kind.as_deref() != Some("tool_use") {
                    return Vec::new();
                }
                let tool_index = self.next_tool_index;
                self.next_tool_index += 1;
                self.tool_index_by_block.insert(index, tool_index);
                vec![self.chunk(
                    Delta {
                        role: None,
                        content: None,
                        tool_calls: Some(vec![ToolCallDelta {
                            index: tool_index,
                            id: content_block.id,
                            r#type: Some("function".to_string()),
                            function: Some(ToolCallFunctionDelta {
                                name: content_block.name,
                                arguments: Some(String::new()),
                            }),
                        }]),
                    },
                    None,
                    None,
                )]
            }
            AnthropicStreamEvent::ContentBlockDelta { index, delta } => {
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
                let Some(partial_json) = delta.partial_json else {
                    return Vec::new();
                };
                let tool_index = self
                    .tool_index_by_block
                    .get(&index)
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
                                arguments: Some(partial_json),
                            }),
                        }]),
                    },
                    None,
                    None,
                )]
            }
            AnthropicStreamEvent::ContentBlockStop { .. } | AnthropicStreamEvent::Ping => Vec::new(),
            AnthropicStreamEvent::MessageStop => {
                let finish_reason = self.stop_reason.as_deref().map(map_finish_reason);
                let usage = self.usage();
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
impl Provider for AnthropicProvider {
    #[instrument(skip(self, request), fields(provider = "anthropic"))]
    async fn complete_chat(&self, request: ChatRequest) -> Result<ChatResponse, GatewayError> {
        if !self.supports_model(&request.model) {
            return Err(GatewayError::ModelNotSupported {
                model: request.model.clone(),
                provider: self.name().to_string(),
            });
        }

        let anthropic_request = Self::build_request(&request, false);

        let url = Self::endpoint_url(&self.base_url, "messages");

        let response = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("Content-Type", "application/json")
            .json(&anthropic_request)
            .send()
            .await
            .map_err(|e| GatewayError::provider("anthropic", e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".to_string());
            return Err(GatewayError::provider(
                "anthropic",
                format!("HTTP {status}: {body}"),
            ));
        }

        let anthropic_response: AnthropicResponse = response
            .json()
            .await
            .map_err(|e| GatewayError::provider("anthropic", e.to_string()))?;

        Ok(self.to_chat_response(anthropic_response))
    }

    #[instrument(skip(self, request), fields(provider = "anthropic"))]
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

        let anthropic_request = Self::build_request(&request, true);

        let url = Self::endpoint_url(&self.base_url, "messages");

        let response = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("Content-Type", "application/json")
            .json(&anthropic_request)
            .send()
            .await
            .map_err(|e| GatewayError::provider("anthropic", e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".to_string());
            return Err(GatewayError::provider(
                "anthropic",
                format!("HTTP {status}: {body}"),
            ));
        }

        let mut translator = AnthropicStreamTranslator::new(request.model.clone());

        let stream = response
            .bytes_stream()
            .flat_map(move |result| match result {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    let mut chunks = Vec::new();
                    for line in text.lines() {
                        let line = line.trim();
                        if line.is_empty() || !line.starts_with("data: ") {
                            continue;
                        }
                        let data = &line[6..];
                        if let Ok(event) = serde_json::from_str::<AnthropicStreamEvent>(data) {
                            for chunk in translator.handle(event) {
                                chunks.push(Ok(chunk));
                            }
                        }
                    }
                    futures::stream::iter(chunks).boxed()
                }
                Err(e) => futures::stream::once(async move { Err(GatewayError::provider("anthropic", e.to_string())) })
                    .boxed(),
            })
            .boxed();

        Ok(stream)
    }

    fn name(&self) -> &str {
        "anthropic"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn supported_models(&self) -> Vec<&str> {
        ANTHROPIC_MODELS.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        ChatRequest, Message, Role, ToolChoice, ToolChoiceFunction, ToolChoiceMode, ToolDefinition,
        ToolFunctionDefinition,
    };

    fn create_provider() -> AnthropicProvider {
        AnthropicProvider::new(
            "test-api-key".to_string(),
            "https://api.anthropic.com/v1".to_string(),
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
        assert_eq!(provider.name(), "anthropic");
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
        assert!(models.contains(&"claude-sonnet-4-20250514"));
        assert!(models.contains(&"claude-3-5-sonnet-20241022"));
        assert!(models.contains(&"claude-3-5-haiku-20241022"));
        assert!(models.contains(&"claude-3-opus-20240229"));
        assert!(models.contains(&"claude-3-sonnet-20240229"));
        assert!(models.contains(&"claude-3-haiku-20240307"));
        assert_eq!(models.len(), 6);
    }

    #[test]
    fn test_supports_model_known() {
        let provider = create_provider();
        assert!(provider.supports_model("claude-3-5-sonnet-20241022"));
        assert!(provider.supports_model("claude-3-opus-20240229"));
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
                assert_eq!(p, "anthropic");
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
                assert_eq!(p, "anthropic");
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
                name: Some("user1".to_string()),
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
                tool_call_id: Some("call_7".to_string()),
                tool_calls: None,
            },
        ];

        let (system, converted) = AnthropicProvider::convert_messages(&messages);
        assert_eq!(system, Some("You are a helper".to_string()));
        assert_eq!(converted.len(), 3);
        assert_eq!(converted[0].role, "user");
        assert_eq!(serde_json::to_value(&converted[0].content).unwrap(), "Hi");
        assert_eq!(converted[1].role, "assistant");
        assert_eq!(
            serde_json::to_value(&converted[1].content).unwrap(),
            "Hello!"
        );
        assert_eq!(converted[2].role, "user");
        assert_eq!(
            serde_json::to_value(&converted[2].content).unwrap(),
            serde_json::json!([
                {"type": "tool_result", "tool_use_id": "call_7", "content": "tool result"}
            ])
        );
    }

    #[test]
    fn test_endpoint_url_normalizes_v1() {
        // Config base without /v1 (as shipped in config/default.yaml)
        assert_eq!(
            AnthropicProvider::endpoint_url("https://api.anthropic.com", "messages"),
            "https://api.anthropic.com/v1/messages"
        );
        // Config base already ending in /v1 (as in README)
        assert_eq!(
            AnthropicProvider::endpoint_url("https://api.anthropic.com/v1", "messages"),
            "https://api.anthropic.com/v1/messages"
        );
        // Trailing slash variants
        assert_eq!(
            AnthropicProvider::endpoint_url("https://api.anthropic.com/", "messages"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            AnthropicProvider::endpoint_url("https://api.anthropic.com/v1/", "messages"),
            "https://api.anthropic.com/v1/messages"
        );
        // The models endpoint normalizes the same way
        assert_eq!(
            AnthropicProvider::endpoint_url("https://api.anthropic.com", "models"),
            "https://api.anthropic.com/v1/models"
        );
        assert_eq!(
            AnthropicProvider::endpoint_url("https://api.anthropic.com/v1", "models"),
            "https://api.anthropic.com/v1/models"
        );
    }

    #[test]
    fn test_new_provider_stores_config() {
        let provider = AnthropicProvider::new(
            "my-key".to_string(),
            "https://custom.api.com/v1".to_string(),
        );
        assert_eq!(provider.name(), "anthropic");
        assert_eq!(provider.api_key, "my-key");
        assert_eq!(provider.base_url, "https://custom.api.com/v1");
    }

    #[test]
    fn test_with_timeout_provider() {
        let provider = AnthropicProvider::with_timeout(
            "my-key".to_string(),
            "https://custom.api.com/v1".to_string(),
            Duration::from_secs(60),
        );
        assert_eq!(provider.name(), "anthropic");
        assert_eq!(provider.api_key, "my-key");
        assert_eq!(provider.base_url, "https://custom.api.com/v1");
    }

    #[test]
    fn test_message_start_with_usage_deserialization() {
        let json = r#"{
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 0
                }
            }
        }"#;
        let event: AnthropicStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            AnthropicStreamEvent::MessageStart { message } => {
                assert!(message.usage.is_some());
                let usage = message.usage.unwrap();
                assert_eq!(usage.input_tokens, 10);
                assert_eq!(usage.output_tokens, 0);
            }
            _ => panic!("Expected MessageStart"),
        }
    }

    #[test]
    fn test_message_delta_usage_deserialization() {
        let json = r#"{
            "type": "message_delta",
            "usage": {
                "output_tokens": 25
            }
        }"#;
        let event: AnthropicStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            AnthropicStreamEvent::MessageDelta { usage, stop_reason } => {
                assert_eq!(usage.output_tokens, 25);
                assert!(stop_reason.is_none());
            }
            _ => panic!("Expected MessageDelta"),
        }
    }

    #[test]
    fn test_message_start_without_usage_deserialization() {
        let json = r#"{
            "type": "message_start",
            "message": {
                "id": "msg_123"
            }
        }"#;
        let event: AnthropicStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            AnthropicStreamEvent::MessageStart { message } => {
                assert!(message.usage.is_none());
            }
            _ => panic!("Expected MessageStart"),
        }
    }

    #[test]
    fn test_stream_usage_accumulation_via_atomic() {
        use std::sync::atomic::{AtomicU32, Ordering};

        // Simulate the accumulation logic from stream_chat
        let input_tokens = AtomicU32::new(0);
        let output_tokens = AtomicU32::new(0);

        // Simulate message_start with input_tokens
        input_tokens.store(10, Ordering::Relaxed);

        // Simulate message_delta with output_tokens
        output_tokens.store(25, Ordering::Relaxed);

        let inp = input_tokens.load(Ordering::Relaxed);
        let out = output_tokens.load(Ordering::Relaxed);
        let usage = if inp > 0 || out > 0 {
            Some(TokenUsage::new(inp, out))
        } else {
            None
        };

        assert!(usage.is_some());
        let u = usage.unwrap();
        assert_eq!(u.prompt_tokens, 10);
        assert_eq!(u.completion_tokens, 25);
        assert_eq!(u.total_tokens, 35);
    }

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            r#type: "function".to_string(),
            function: ToolFunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: serde_json::json!({"type":"object","properties":{}}),
            },
        }
    }

    #[test]
    fn test_convert_tools_flattens_definitions() {
        let mut request = create_request("claude-3-5-sonnet-20241022");
        request.tools = Some(vec![weather_tool()]);

        let (tools, _) = AnthropicProvider::convert_tools(&request);
        let tools = tools.expect("tools");
        assert_eq!(
            serde_json::to_value(&tools[0]).unwrap(),
            serde_json::json!({
                "name": "get_weather",
                "description": "Get weather",
                "input_schema": {"type": "object", "properties": {}}
            })
        );
    }

    #[test]
    fn test_convert_tools_maps_every_tool_choice() {
        let mut request = create_request("claude-3-5-sonnet-20241022");
        request.tools = Some(vec![weather_tool()]);

        let cases = [
            (
                ToolChoice::Mode(ToolChoiceMode::Auto),
                serde_json::json!({"type": "auto"}),
            ),
            (
                ToolChoice::Mode(ToolChoiceMode::Required),
                serde_json::json!({"type": "any"}),
            ),
            (
                ToolChoice::Mode(ToolChoiceMode::None),
                serde_json::json!({"type": "none"}),
            ),
            (
                ToolChoice::Function {
                    r#type: "function".to_string(),
                    function: ToolChoiceFunction {
                        name: "get_weather".to_string(),
                    },
                },
                serde_json::json!({"type": "tool", "name": "get_weather"}),
            ),
        ];
        for (choice, expected) in cases {
            request.tool_choice = Some(choice);
            let (_, converted) = AnthropicProvider::convert_tools(&request);
            let converted = converted.expect("tool_choice");
            assert_eq!(serde_json::to_value(&converted).unwrap(), expected);
        }

        // Absent and empty tools are both no-ops.
        request.tool_choice = None;
        request.tools = Some(vec![]);
        assert!(AnthropicProvider::convert_tools(&request).0.is_none());
        request.tools = None;
        assert!(AnthropicProvider::convert_tools(&request).0.is_none());
    }

    #[test]
    fn test_build_request_carries_system_messages_and_tools() {
        let mut request = create_request("claude-3-5-sonnet-20241022");
        request.messages.insert(
            0,
            Message {
                role: Role::System,
                content: "Be terse".to_string(),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        );
        request.tools = Some(vec![weather_tool()]);
        request.tool_choice = Some(ToolChoice::Mode(ToolChoiceMode::Required));

        let upstream = serde_json::to_value(AnthropicProvider::build_request(&request, false)).unwrap();
        assert_eq!(upstream["system"], "Be terse");
        assert_eq!(upstream["stream"], false);
        assert_eq!(upstream["tools"][0]["name"], "get_weather");
        assert!(upstream["tools"][0]["input_schema"].is_object());
        assert_eq!(upstream["tool_choice"], serde_json::json!({"type": "any"}));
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

        let (system, converted) = AnthropicProvider::convert_messages(&messages);
        assert!(system.is_none());
        assert_eq!(converted.len(), 2);

        assert_eq!(converted[0].role, "assistant");
        assert_eq!(
            serde_json::to_value(&converted[0].content).unwrap(),
            serde_json::json!([
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
            ])
        );

        assert_eq!(converted[1].role, "user");
        assert_eq!(
            serde_json::to_value(&converted[1].content).unwrap(),
            serde_json::json!([
                {"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}
            ])
        );
    }

    #[test]
    fn test_to_chat_response_translates_tool_use_blocks() {
        let json = r#"{
            "id": "msg_1",
            "model": "claude-3-5-sonnet-20241022",
            "content": [
                {"type": "text", "text": "Checking weather. "},
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }"#;
        let provider = create_provider();
        let resp = provider.to_chat_response(serde_json::from_str(json).unwrap());

        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(resp.content, "Checking weather. ");
        let calls = resp.tool_calls.as_ref().expect("tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].r#type, "function");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"Paris\"}");
        assert_eq!(resp.usage.total_tokens, 15);
    }

    #[test]
    fn test_to_chat_response_text_stop_reason_maps_to_stop() {
        let json = r#"{
            "id": "msg_2",
            "model": "claude-3-5-sonnet-20241022",
            "content": [{"type": "text", "text": "Hi there"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2}
        }"#;
        let provider = create_provider();
        let resp = provider.to_chat_response(serde_json::from_str(json).unwrap());
        assert_eq!(resp.content, "Hi there");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert!(resp.tool_calls.is_none());
    }

    #[test]
    fn test_stream_translator_assembles_tool_call_deltas() {
        let events = [
            r#"{"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 10, "output_tokens": 0}}}"#,
            r#"{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}"#,
            r#"{"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "call_1", "name": "get_weather"}}"#,
            r#"{"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"city\":"}}"#,
            r#"{"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"Paris\"}"}}"#,
            r#"{"type": "message_delta", "usage": {"output_tokens": 5}, "stop_reason": "tool_use"}"#,
            r#"{"type": "message_stop"}"#,
        ];

        let mut translator = AnthropicStreamTranslator::new("claude-3-5-sonnet-20241022".to_string());
        let mut chunks = Vec::new();
        for json in events {
            let event: AnthropicStreamEvent = serde_json::from_str(json).unwrap();
            chunks.extend(translator.handle(event));
        }

        // message_start/text block produce no chunks; tool_opening + 2 fragments + terminal.
        assert_eq!(chunks.len(), 4);

        let opening = chunks[0].delta.tool_calls.as_ref().expect("opening");
        assert_eq!(
            opening[0].index, 0,
            "content-block index maps to tool index 0"
        );
        assert_eq!(opening[0].id.as_deref(), Some("call_1"));
        assert_eq!(opening[0].r#type.as_deref(), Some("function"));
        assert_eq!(
            opening[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather")
        );
        assert_eq!(
            opening[0].function.as_ref().unwrap().arguments.as_deref(),
            Some("")
        );

        for fragment in &chunks[1..3] {
            let calls = fragment.delta.tool_calls.as_ref().expect("fragment");
            assert_eq!(calls[0].index, 0);
            assert!(calls[0].id.is_none());
            assert!(calls[0].function.as_ref().unwrap().name.is_none());
        }

        let mut arguments = String::new();
        for chunk in &chunks[..3] {
            if let Some(calls) = &chunk.delta.tool_calls {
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
        }
        assert_eq!(arguments, "{\"city\":\"Paris\"}");

        let terminal = chunks.last().unwrap();
        assert_eq!(terminal.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(terminal.usage.as_ref().unwrap().total_tokens, 15);
        assert_eq!(terminal.id, "msg_1");
    }
}
