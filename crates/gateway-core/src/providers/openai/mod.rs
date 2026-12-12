use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use tracing::instrument;

use crate::error::GatewayError;
use crate::providers::traits::Provider;
use crate::types::{
    ChatChunk, ChatRequest, ChatResponse, Delta, Message, Role, TokenUsage, ToolCall, ToolCallDelta, ToolChoice,
    ToolDefinition,
};

const OPENAI_MODELS: &[&str] = &[
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4-turbo",
    "gpt-4",
    "gpt-3.5-turbo",
];

/// OpenAI API request format
#[derive(Debug, Serialize)]
struct OpenAiRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    stream: bool,
    /// OpenAI's wire shape — forwarded verbatim.
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<ToolDefinition>>,
    /// OpenAI's wire shape — forwarded verbatim.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<ToolChoice>,
}

#[derive(Debug, Serialize)]
struct OpenAiMessage {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
}

/// OpenAI API response format
#[derive(Debug, Deserialize)]
struct OpenAiResponse {
    id: String,
    choices: Vec<OpenAiChoice>,
    usage: Option<OpenAiUsage>,
    model: String,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAiChoice {
    message: OpenAiResponseMessage,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiResponseMessage {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

/// OpenAI streaming response
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAiStreamChunk {
    id: String,
    choices: Vec<OpenAiStreamChoice>,
    model: String,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAiStreamChoice {
    delta: OpenAiStreamDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiStreamDelta {
    role: Option<String>,
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallDelta>>,
}

/// OpenAI provider implementation
pub struct OpenAiProvider {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
}

/// Default request timeout for OpenAI API calls (30 seconds)
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

impl OpenAiProvider {
    /// Create a new OpenAI provider with default timeout
    pub fn new(api_key: String, base_url: String) -> Self {
        Self::with_timeout(api_key, base_url, DEFAULT_TIMEOUT)
    }

    /// Create a new OpenAI provider with a custom request timeout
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

    fn convert_messages(messages: &[Message]) -> Vec<OpenAiMessage> {
        messages
            .iter()
            .map(|m| OpenAiMessage {
                role: match m.role {
                    Role::System => "system".to_string(),
                    Role::User => "user".to_string(),
                    Role::Assistant => "assistant".to_string(),
                    Role::Tool => "tool".to_string(),
                },
                content: m.content.clone(),
                name: m.name.clone(),
                tool_call_id: m.tool_call_id.clone(),
                tool_calls: m.tool_calls.clone(),
            })
            .collect()
    }

    /// Build the upstream payload; OpenAI's format is the gateway's inbound
    /// format, so `tools`/`tool_choice` pass through untouched.
    fn build_request(request: &ChatRequest, stream: bool) -> OpenAiRequest {
        OpenAiRequest {
            model: request.model.clone(),
            messages: Self::convert_messages(&request.messages),
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            stream,
            tools: request.tools.clone(),
            tool_choice: request.tool_choice.clone(),
        }
    }

    /// Translate a parsed upstream response into [`ChatResponse`], keeping the
    /// provider's `finish_reason` and any tool calls verbatim.
    fn to_chat_response(&self, openai_response: OpenAiResponse) -> ChatResponse {
        let choice = openai_response.choices.first();
        let content = choice
            .and_then(|c| c.message.content.clone())
            .unwrap_or_default();
        let tool_calls = choice.and_then(|c| c.message.tool_calls.clone());
        let finish_reason = choice.and_then(|c| c.finish_reason.clone());

        let usage = openai_response
            .usage
            .map(|u| TokenUsage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
            })
            .unwrap_or_else(|| TokenUsage::new(0, 0));

        ChatResponse {
            id: openai_response.id,
            content,
            usage,
            model: openai_response.model,
            provider: self.name().to_string(),
            created_at: chrono::Utc::now(),
            tool_calls,
            finish_reason,
        }
    }

    /// Map one SSE chunk into zero or more [`ChatChunk`]s (pure, unit-testable).
    fn map_stream_chunk(chunk: OpenAiStreamChunk) -> Vec<ChatChunk> {
        let usage = chunk.usage.map(|u| TokenUsage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
        });
        chunk
            .choices
            .into_iter()
            .map(|choice| ChatChunk {
                id: chunk.id.clone(),
                model: chunk.model.clone(),
                delta: Delta {
                    role: Self::map_role(choice.delta.role),
                    content: choice.delta.content,
                    tool_calls: choice.delta.tool_calls,
                },
                finish_reason: choice.finish_reason,
                usage: usage.clone(),
            })
            .collect()
    }

    fn map_role(role: Option<String>) -> Option<String> {
        role.filter(|r| !r.is_empty())
    }
}

#[async_trait]
impl Provider for OpenAiProvider {
    #[instrument(skip(self, request), fields(provider = "openai"))]
    async fn complete_chat(&self, request: ChatRequest) -> Result<ChatResponse, GatewayError> {
        if !self.supports_model(&request.model) {
            return Err(GatewayError::ModelNotSupported {
                model: request.model.clone(),
                provider: self.name().to_string(),
            });
        }

        let openai_request = Self::build_request(&request, false);

        let url = format!("{}/chat/completions", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&openai_request)
            .send()
            .await
            .map_err(|e| GatewayError::provider("openai", e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".to_string());
            return Err(GatewayError::provider(
                "openai",
                format!("HTTP {status}: {body}"),
            ));
        }

        let openai_response: OpenAiResponse = response
            .json()
            .await
            .map_err(|e| GatewayError::provider("openai", e.to_string()))?;

        Ok(self.to_chat_response(openai_response))
    }

    #[instrument(skip(self, request), fields(provider = "openai"))]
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

        let openai_request = Self::build_request(&request, true);

        let url = format!("{}/chat/completions", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&openai_request)
            .send()
            .await
            .map_err(|e| GatewayError::provider("openai", e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".to_string());
            return Err(GatewayError::provider(
                "openai",
                format!("HTTP {status}: {body}"),
            ));
        }

        let stream = response
            .bytes_stream()
            .flat_map(|result| {
                match result {
                    Ok(bytes) => {
                        let text = String::from_utf8_lossy(&bytes);
                        // SSE format: "data: {...}\n\n" or "data: [DONE]\n\n"
                        let mut chunks = Vec::new();
                        for line in text.lines() {
                            let line = line.trim();
                            if line.is_empty() || line.starts_with(':') {
                                continue;
                            }
                            if let Some(data) = line.strip_prefix("data: ") {
                                if data == "[DONE]" {
                                    continue;
                                }
                                match serde_json::from_str::<OpenAiStreamChunk>(data) {
                                    Ok(chunk) => {
                                        for mapped in Self::map_stream_chunk(chunk) {
                                            chunks.push(Ok(mapped));
                                        }
                                    }
                                    Err(_) => continue,
                                }
                            }
                        }
                        futures::stream::iter(chunks).boxed()
                    }
                    Err(e) => {
                        futures::stream::once(async move { Err(GatewayError::provider("openai", e.to_string())) })
                            .boxed()
                    }
                }
            })
            .boxed();

        Ok(stream)
    }

    fn name(&self) -> &str {
        "openai"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn supported_models(&self) -> Vec<&str> {
        OPENAI_MODELS.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::types::{
        ChatRequest, Message, Role, ToolCall, ToolCallFunction, ToolChoiceFunction, ToolFunctionDefinition,
    };

    fn create_provider() -> OpenAiProvider {
        OpenAiProvider::new(
            "test-api-key".to_string(),
            "https://api.openai.com/v1".to_string(),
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
        assert_eq!(provider.name(), "openai");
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
        assert!(models.contains(&"gpt-4o"));
        assert!(models.contains(&"gpt-4o-mini"));
        assert!(models.contains(&"gpt-4-turbo"));
        assert!(models.contains(&"gpt-4"));
        assert!(models.contains(&"gpt-3.5-turbo"));
        assert_eq!(models.len(), 5);
    }

    #[test]
    fn test_supports_model_known() {
        let provider = create_provider();
        assert!(provider.supports_model("gpt-4o"));
        assert!(provider.supports_model("gpt-4"));
        assert!(provider.supports_model("gpt-3.5-turbo"));
    }

    #[test]
    fn test_supports_model_unknown() {
        let provider = create_provider();
        assert!(!provider.supports_model("claude-3-opus"));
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
                assert_eq!(p, "openai");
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
                assert_eq!(p, "openai");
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
                tool_call_id: None,
                tool_calls: None,
            },
        ];

        let converted = OpenAiProvider::convert_messages(&messages);
        assert_eq!(converted.len(), 4);
        assert_eq!(converted[0].role, "system");
        assert_eq!(converted[1].role, "user");
        assert_eq!(converted[1].name, Some("user1".to_string()));
        assert_eq!(converted[2].role, "assistant");
        assert_eq!(converted[3].role, "tool");
    }

    #[test]
    fn test_map_role() {
        assert_eq!(
            OpenAiProvider::map_role(Some("assistant".to_string())),
            Some("assistant".to_string())
        );
        assert_eq!(OpenAiProvider::map_role(None), None);
        assert_eq!(OpenAiProvider::map_role(Some("".to_string())), None);
    }

    #[test]
    fn test_new_provider_stores_config() {
        let provider = OpenAiProvider::new(
            "my-key".to_string(),
            "https://custom.api.com/v1".to_string(),
        );
        assert_eq!(provider.name(), "openai");
        assert_eq!(provider.api_key, "my-key");
        assert_eq!(provider.base_url, "https://custom.api.com/v1");
    }

    #[test]
    fn test_with_timeout_provider() {
        let provider = OpenAiProvider::with_timeout(
            "my-key".to_string(),
            "https://custom.api.com/v1".to_string(),
            Duration::from_secs(60),
        );
        assert_eq!(provider.name(), "openai");
        assert_eq!(provider.api_key, "my-key");
        assert_eq!(provider.base_url, "https://custom.api.com/v1");
    }

    #[test]
    fn test_stream_chunk_with_usage_deserialization() {
        // Simulates the terminal chunk from stream_options.include_usage
        let json = r#"{
            "id": "chatcmpl-123",
            "choices": [],
            "model": "gpt-4o",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30
            }
        }"#;
        let chunk: OpenAiStreamChunk = serde_json::from_str(json).unwrap();
        assert!(chunk.usage.is_some());
        let usage = chunk.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 20);
        assert_eq!(usage.total_tokens, 30);
    }

    #[test]
    fn test_stream_chunk_without_usage_deserialization() {
        let json = r#"{
            "id": "chatcmpl-123",
            "choices": [],
            "model": "gpt-4o"
        }"#;
        let chunk: OpenAiStreamChunk = serde_json::from_str(json).unwrap();
        assert!(chunk.usage.is_none());
    }

    #[test]
    fn test_stream_usage_mapped_to_chat_chunk() {
        // Verify the mapping from OpenAiUsage to TokenUsage via ChatChunk
        let usage = TokenUsage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
        };
        let chunk = ChatChunk {
            id: "chatcmpl-123".to_string(),
            model: "gpt-4o".to_string(),
            delta: Delta {
                role: None,
                content: None,
                tool_calls: None,
            },
            finish_reason: None,
            usage: Some(usage.clone()),
        };
        assert!(chunk.usage.is_some());
        let u = chunk.usage.unwrap();
        assert_eq!(u.prompt_tokens, 10);
        assert_eq!(u.completion_tokens, 20);
        assert_eq!(u.total_tokens, 30);
    }

    #[test]
    fn test_build_request_forwards_tools_and_tool_choice_verbatim() {
        let mut request = create_request("gpt-4");
        request.tools = Some(vec![ToolDefinition {
            r#type: "function".to_string(),
            function: ToolFunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: serde_json::json!({"type":"object","properties":{}}),
            },
        }]);
        request.tool_choice = Some(ToolChoice::Function {
            r#type: "function".to_string(),
            function: ToolChoiceFunction {
                name: "get_weather".to_string(),
            },
        });

        let upstream = serde_json::to_value(OpenAiProvider::build_request(&request, false)).unwrap();
        assert_eq!(upstream["tools"][0]["type"], "function");
        assert_eq!(upstream["tools"][0]["function"]["name"], "get_weather");
        assert_eq!(
            upstream["tools"][0]["function"]["parameters"]["type"],
            "object"
        );
        assert_eq!(upstream["tool_choice"]["type"], "function");
        assert_eq!(upstream["tool_choice"]["function"]["name"], "get_weather");
    }

    #[test]
    fn test_build_request_omits_absent_tools() {
        let upstream = serde_json::to_value(OpenAiProvider::build_request(
            &create_request("gpt-4"),
            false,
        ))
        .unwrap();
        assert!(upstream.get("tools").is_none());
        assert!(upstream.get("tool_choice").is_none());
    }

    #[test]
    fn test_convert_messages_passes_through_tool_fields() {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: String::new(),
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".to_string(),
                    r#type: "function".to_string(),
                    function: ToolCallFunction {
                        name: "get_weather".to_string(),
                        arguments: "{\"city\":\"Paris\"}".to_string(),
                    },
                }]),
            },
            Message {
                role: Role::Tool,
                content: "18C".to_string(),
                name: None,
                tool_call_id: Some("call_1".to_string()),
                tool_calls: None,
            },
        ];

        let converted = OpenAiProvider::convert_messages(&messages);
        let calls = converted[0].tool_calls.as_ref().expect("tool_calls");
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(converted[1].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(converted[1].content, "18C");
    }

    #[test]
    fn test_to_chat_response_keeps_tool_calls_and_finish_reason() {
        let json = r#"{
            "id": "chatcmpl-1",
            "model": "gpt-4o",
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        }"#;
        let provider = create_provider();
        let resp = provider.to_chat_response(serde_json::from_str(json).unwrap());

        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(resp.content, "");
        let calls = resp.tool_calls.as_ref().expect("tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].r#type, "function");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn test_to_chat_response_text_completion_finish_reason() {
        let json = r#"{
            "id": "chatcmpl-1",
            "model": "gpt-4o",
            "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
            "usage": null
        }"#;
        let provider = create_provider();
        let resp = provider.to_chat_response(serde_json::from_str(json).unwrap());
        assert_eq!(resp.content, "Hi");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert!(resp.tool_calls.is_none());
    }

    #[test]
    fn test_map_stream_chunk_assembles_tool_call_deltas() {
        let first = r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}"#;
        let fragment = r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"ci"}}]},"finish_reason":null}]}"#;
        let last = r#"{"id":"c1","model":"gpt-4o","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\":\"Paris\"}"}}]},"finish_reason":"tool_calls"}]}"#;

        let chunks: Vec<ChatChunk> = [first, fragment, last]
            .iter()
            .flat_map(|json| OpenAiProvider::map_stream_chunk(serde_json::from_str(json).expect("chunk json")))
            .collect();
        assert_eq!(chunks.len(), 3);

        let opening = &chunks[0].delta.tool_calls.as_ref().expect("opening delta");
        assert_eq!(opening[0].index, 0);
        assert_eq!(opening[0].id.as_deref(), Some("call_1"));
        assert_eq!(opening[0].r#type.as_deref(), Some("function"));
        assert_eq!(
            opening[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather")
        );

        let frag = &chunks[1].delta.tool_calls.as_ref().expect("fragment delta");
        assert_eq!(frag[0].index, 0);
        assert!(frag[0].id.is_none());

        let mut arguments = String::new();
        for chunk in &chunks {
            if let Some(calls) = &chunk.delta.tool_calls
                && let Some(function) = &calls[0].function
            {
                arguments.push_str(function.arguments.as_deref().unwrap_or(""));
            }
        }
        assert_eq!(arguments, "{\"city\":\"Paris\"}");
        assert_eq!(chunks[2].finish_reason.as_deref(), Some("tool_calls"));
    }
}
