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
    ToolCallFunctionDelta, ToolChoice, ToolChoiceMode, parse_tool_arguments,
};
use serde_json::Value;

const VERTEX_MODELS: &[&str] = &[
    "gemini-2.0-flash",
    "gemini-2.0-pro",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
];

/// Google Vertex AI API request format for generateContent (wire keys are
/// camelCase: `systemInstruction`, `generationConfig`, `toolConfig`, …)
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VertexGenerateContentRequest {
    contents: Vec<VertexContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<VertexContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_config: Option<VertexGenerationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<VertexTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_config: Option<VertexToolConfig>,
}

#[derive(Debug, Serialize)]
struct VertexContent {
    role: String,
    parts: Vec<VertexPart>,
}

/// One content part: text, a model function call, or a tool result.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum VertexPart {
    Text {
        text: String,
    },
    FunctionCall {
        #[serde(rename = "functionCall")]
        function_call: VertexFunctionCall,
    },
    FunctionResponse {
        #[serde(rename = "functionResponse")]
        function_response: VertexFunctionResponse,
    },
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VertexFunctionCall {
    name: String,
    args: Value,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VertexFunctionResponse {
    name: String,
    response: Value,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VertexGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

/// `tools: [{functionDeclarations: […]}]`
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VertexTool {
    function_declarations: Vec<VertexFunctionDeclaration>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VertexFunctionDeclaration {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    parameters: Value,
}

/// `toolConfig: {functionCallingConfig: {mode, allowedFunctionNames}}`
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VertexToolConfig {
    function_calling_config: VertexFunctionCallingConfig,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VertexFunctionCallingConfig {
    /// `AUTO` | `ANY` | `NONE`
    mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    allowed_function_names: Option<Vec<String>>,
}

/// Google Vertex AI API response format for generateContent
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexGenerateContentResponse {
    candidates: Vec<VertexCandidate>,
    usage_metadata: Option<VertexUsageMetadata>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexCandidate {
    content: VertexResponseContent,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct VertexResponseContent {
    parts: Vec<VertexResponsePart>,
}

/// Response parts: `{"text":…}` or `{"functionCall":{name,args}}`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum VertexResponsePart {
    Text {
        text: String,
    },
    FunctionCall {
        #[serde(rename = "functionCall")]
        function_call: VertexResponseFunctionCall,
    },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexResponseFunctionCall {
    name: String,
    #[serde(default)]
    args: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexUsageMetadata {
    prompt_token_count: Option<u32>,
    candidates_token_count: Option<u32>,
    total_token_count: Option<u32>,
}

/// Google Vertex AI streaming response
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexStreamChunk {
    candidates: Vec<VertexCandidate>,
    usage_metadata: Option<VertexUsageMetadata>,
}

/// Map a Gemini `finishReason` onto an OpenAI `finish_reason`.
fn map_finish_reason(finish_reason: &str) -> String {
    match finish_reason {
        "STOP" => "stop".to_string(),
        "MAX_TOKENS" => "length".to_string(),
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "PII" => "content_filter".to_string(),
        other => other.to_ascii_lowercase(),
    }
}

/// Default request timeout for Google Vertex AI API calls (30 seconds)
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// Google Vertex AI provider implementation
///
/// Vertex AI uses a different API format than OpenAI. The endpoint is:
/// `https://{location}-aiplatform.googleapis.com/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent`
///
/// Authentication uses an API key (for simple use cases) or service account (for production).
pub struct VertexAiProvider {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
    project: String,
    location: String,
}

impl VertexAiProvider {
    /// Create a new Vertex AI provider with default timeout
    pub fn new(api_key: String, base_url: String, project: String, location: String) -> Self {
        Self::with_timeout(api_key, base_url, project, location, DEFAULT_TIMEOUT)
    }

    /// Create a new Vertex AI provider with a custom request timeout
    pub fn with_timeout(
        api_key: String,
        base_url: String,
        project: String,
        location: String,
        timeout: Duration,
    ) -> Self {
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .expect("Failed to build reqwest client");
        Self {
            client,
            api_key,
            base_url,
            project,
            location,
        }
    }

    /// Convert internal messages to Vertex AI format
    fn convert_messages(messages: &[Message]) -> (Option<VertexContent>, Vec<VertexContent>) {
        // Vertex's functionResponse needs the function name, which only rides
        // along in the assistant message that issued the call.
        let mut tool_names: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
        for msg in messages {
            if let Some(calls) = &msg.tool_calls {
                for call in calls {
                    tool_names.insert(call.id.as_str(), call.function.name.as_str());
                }
            }
        }

        let mut system_instruction = None;
        let mut contents = Vec::new();

        for msg in messages {
            match msg.role {
                Role::System => {
                    system_instruction = Some(VertexContent {
                        role: "user".to_string(),
                        parts: vec![VertexPart::Text {
                            text: msg.content.clone(),
                        }],
                    });
                }
                Role::User => {
                    contents.push(VertexContent {
                        role: "user".to_string(),
                        parts: vec![VertexPart::Text {
                            text: msg.content.clone(),
                        }],
                    });
                }
                Role::Assistant => {
                    let parts = match &msg.tool_calls {
                        Some(calls) if !calls.is_empty() => {
                            let mut parts = Vec::new();
                            if !msg.content.is_empty() {
                                parts.push(VertexPart::Text {
                                    text: msg.content.clone(),
                                });
                            }
                            for call in calls {
                                parts.push(VertexPart::FunctionCall {
                                    function_call: VertexFunctionCall {
                                        name: call.function.name.clone(),
                                        args: parse_tool_arguments(&call.function.arguments),
                                    },
                                });
                            }
                            parts
                        }
                        _ => vec![VertexPart::Text {
                            text: msg.content.clone(),
                        }],
                    };
                    contents.push(VertexContent {
                        role: "model".to_string(),
                        parts,
                    });
                }
                Role::Tool => {
                    // functionResponse rides in a user turn; the name comes from
                    // the assistant call that produced it (falling back to the
                    // tool_call_id so the call is never silently dropped).
                    let fallback = msg.tool_call_id.clone().unwrap_or_default();
                    let name = msg
                        .tool_call_id
                        .as_deref()
                        .and_then(|id| tool_names.get(id))
                        .map(|n| n.to_string())
                        .unwrap_or(fallback);
                    // Gemini expects a JSON object; wrap free-form results.
                    let response = match serde_json::from_str::<Value>(&msg.content) {
                        Ok(value @ Value::Object(_)) => value,
                        _ => serde_json::json!({ "content": msg.content }),
                    };
                    contents.push(VertexContent {
                        role: "user".to_string(),
                        parts: vec![VertexPart::FunctionResponse {
                            function_response: VertexFunctionResponse { name, response },
                        }],
                    });
                }
            }
        }

        (system_instruction, contents)
    }

    /// Build the generateContent payload (shared by streaming and
    /// non-streaming).
    fn build_request(request: &ChatRequest) -> VertexGenerateContentRequest {
        let (system_instruction, contents) = Self::convert_messages(&request.messages);
        let (tools, tool_config) = Self::convert_tools(request);
        VertexGenerateContentRequest {
            contents,
            system_instruction,
            generation_config: Some(VertexGenerationConfig {
                max_output_tokens: request.max_tokens,
                temperature: request.temperature,
            }),
            tools,
            tool_config,
        }
    }

    /// Translate OpenAI-shaped tools into Gemini's
    /// `functionDeclarations` + `functionCallingConfig` (camelCase).
    fn convert_tools(request: &ChatRequest) -> (Option<Vec<VertexTool>>, Option<VertexToolConfig>) {
        let Some(tools) = request.tools.as_ref().filter(|t| !t.is_empty()) else {
            return (None, None);
        };

        let declarations = tools
            .iter()
            .map(|t| VertexFunctionDeclaration {
                name: t.function.name.clone(),
                description: t.function.description.clone(),
                parameters: t.function.parameters.clone(),
            })
            .collect();

        let tool_config = request.tool_choice.as_ref().map(|choice| {
            let (mode, allowed_function_names) = match choice {
                ToolChoice::Mode(ToolChoiceMode::Auto) => ("AUTO", None),
                ToolChoice::Mode(ToolChoiceMode::None) => ("NONE", None),
                ToolChoice::Mode(ToolChoiceMode::Required) => ("ANY", None),
                ToolChoice::Function { function, .. } => ("ANY", Some(vec![function.name.clone()])),
            };
            VertexToolConfig {
                function_calling_config: VertexFunctionCallingConfig {
                    mode: mode.to_string(),
                    allowed_function_names,
                },
            }
        });

        (
            Some(vec![VertexTool {
                function_declarations: declarations,
            }]),
            tool_config,
        )
    }

    /// Translate a parsed generateContent response: text parts are joined,
    /// `functionCall` parts become OpenAI `tool_calls` (with synthesized ids —
    /// Gemini does not assign any) and `finishReason` drives `finish_reason`.
    fn to_chat_response(&self, vertex_response: VertexGenerateContentResponse, model: String) -> ChatResponse {
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut finish_reason = None;

        if let Some(candidate) = vertex_response.candidates.first() {
            finish_reason = candidate
                .finish_reason
                .as_deref()
                .filter(|r| !r.is_empty())
                .map(map_finish_reason);
            for part in &candidate.content.parts {
                match part {
                    VertexResponsePart::Text { text } => content.push_str(text),
                    VertexResponsePart::FunctionCall { function_call } => {
                        tool_calls.push(ToolCall {
                            id: format!("call_{}", uuid::Uuid::new_v4()),
                            r#type: "function".to_string(),
                            function: ToolCallFunction {
                                name: function_call.name.clone(),
                                arguments: function_call
                                    .args
                                    .clone()
                                    .unwrap_or_else(|| serde_json::json!({}))
                                    .to_string(),
                            },
                        });
                    }
                }
            }
        }

        let usage = vertex_response
            .usage_metadata
            .map(|u| TokenUsage {
                prompt_tokens: u.prompt_token_count.unwrap_or(0),
                completion_tokens: u.candidates_token_count.unwrap_or(0),
                total_tokens: u.total_token_count.unwrap_or(0),
            })
            .unwrap_or_else(|| TokenUsage::new(0, 0));

        ChatResponse {
            id: format!("vertex-{}", chrono::Utc::now().timestamp_millis()),
            content,
            usage,
            model,
            provider: self.name().to_string(),
            created_at: chrono::Utc::now(),
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            finish_reason,
        }
    }

    /// Build the Vertex AI endpoint URL for a model
    fn endpoint_url(&self, model: &str, stream: bool) -> String {
        let action = if stream {
            "streamGenerateContent?alt=sse"
        } else {
            "generateContent"
        };
        format!(
            "https://{}-aiplatform.googleapis.com/v1/projects/{}/locations/{}/publishers/google/models/{}:{}",
            self.location, self.project, self.location, model, action
        )
    }
}

/// Stateful streamGenerateContent translation: whole `functionCall` parts
/// become opening `delta.tool_calls` chunks with sequential indexes and
/// synthesized ids; the candidate's `finishReason` (plus usage) lands on a
/// terminal chunk.
struct VertexStreamTranslator {
    id: String,
    model: String,
    next_tool_index: usize,
}

impl VertexStreamTranslator {
    fn new(model: String) -> Self {
        Self {
            id: format!("vertex-{}", chrono::Utc::now().timestamp_millis()),
            model,
            next_tool_index: 0,
        }
    }

    fn handle(&mut self, chunk: VertexStreamChunk) -> Vec<ChatChunk> {
        let usage = chunk.usage_metadata.map(|u| TokenUsage {
            prompt_tokens: u.prompt_token_count.unwrap_or(0),
            completion_tokens: u.candidates_token_count.unwrap_or(0),
            total_tokens: u.total_token_count.unwrap_or(0),
        });

        let mut out = Vec::new();
        let mut finish_reason = None;
        for candidate in chunk.candidates {
            if let Some(reason) = candidate.finish_reason.as_deref().filter(|r| !r.is_empty()) {
                finish_reason = Some(map_finish_reason(reason));
            }
            for part in candidate.content.parts {
                match part {
                    VertexResponsePart::Text { text } => {
                        if !text.is_empty() {
                            out.push(self.chunk(
                                Delta {
                                    role: None,
                                    content: Some(text),
                                    tool_calls: None,
                                },
                                None,
                                None,
                            ));
                        }
                    }
                    VertexResponsePart::FunctionCall { function_call } => {
                        let index = self.next_tool_index;
                        self.next_tool_index += 1;
                        out.push(self.chunk(
                            Delta {
                                role: None,
                                content: None,
                                tool_calls: Some(vec![ToolCallDelta {
                                    index,
                                    id: Some(format!("call_{}", uuid::Uuid::new_v4())),
                                    r#type: Some("function".to_string()),
                                    function: Some(ToolCallFunctionDelta {
                                        name: Some(function_call.name),
                                        arguments: Some(
                                            function_call
                                                .args
                                                .map(|a| a.to_string())
                                                .unwrap_or_else(|| "{}".to_string()),
                                        ),
                                    }),
                                }]),
                            },
                            None,
                            None,
                        ));
                    }
                }
            }
        }

        if finish_reason.is_some() || usage.is_some() {
            out.push(self.chunk(
                Delta {
                    role: None,
                    content: None,
                    tool_calls: None,
                },
                finish_reason,
                usage,
            ));
        }
        out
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
impl Provider for VertexAiProvider {
    #[instrument(skip(self, request), fields(provider = "vertex"))]
    async fn complete_chat(&self, request: ChatRequest) -> Result<ChatResponse, GatewayError> {
        if !self.supports_model(&request.model) {
            return Err(GatewayError::ModelNotSupported {
                model: request.model.clone(),
                provider: self.name().to_string(),
            });
        }

        let vertex_request = Self::build_request(&request);

        let url = self.endpoint_url(&request.model, false);

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&vertex_request)
            .send()
            .await
            .map_err(|e| GatewayError::provider("vertex", e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".to_string());
            return Err(GatewayError::provider(
                "vertex",
                format!("HTTP {status}: {body}"),
            ));
        }

        let vertex_response: VertexGenerateContentResponse = response
            .json()
            .await
            .map_err(|e| GatewayError::provider("vertex", e.to_string()))?;

        Ok(self.to_chat_response(vertex_response, request.model))
    }

    #[instrument(skip(self, request), fields(provider = "vertex"))]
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

        let vertex_request = Self::build_request(&request);

        let url = self.endpoint_url(&request.model, true);

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&vertex_request)
            .send()
            .await
            .map_err(|e| GatewayError::provider("vertex", e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "unknown error".to_string());
            return Err(GatewayError::provider(
                "vertex",
                format!("HTTP {status}: {body}"),
            ));
        }

        let mut translator = VertexStreamTranslator::new(request.model.clone());

        let stream = response
            .bytes_stream()
            .flat_map(move |result| match result {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    let mut chunks = Vec::new();
                    for line in text.lines() {
                        let line = line.trim();
                        if line.is_empty() || line.starts_with(':') {
                            continue;
                        }
                        if let Some(data) = line.strip_prefix("data: ")
                            && let Ok(chunk) = serde_json::from_str::<VertexStreamChunk>(data)
                        {
                            for mapped in translator.handle(chunk) {
                                chunks.push(Ok(mapped));
                            }
                        }
                    }
                    futures::stream::iter(chunks).boxed()
                }
                Err(e) => {
                    futures::stream::once(async move { Err(GatewayError::provider("vertex", e.to_string())) }).boxed()
                }
            })
            .boxed();

        Ok(stream)
    }

    fn name(&self) -> &str {
        "vertex"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    fn supported_models(&self) -> Vec<&str> {
        VERTEX_MODELS.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::types::{ChatRequest, Message, Role};

    fn create_provider() -> VertexAiProvider {
        VertexAiProvider::new(
            "test-api-key".to_string(),
            "https://us-central1-aiplatform.googleapis.com".to_string(),
            "my-project".to_string(),
            "us-central1".to_string(),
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
        assert_eq!(provider.name(), "vertex");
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
        assert!(models.contains(&"gemini-2.0-flash"));
        assert!(models.contains(&"gemini-2.0-pro"));
        assert!(models.contains(&"gemini-1.5-flash"));
        assert!(models.contains(&"gemini-1.5-pro"));
        assert_eq!(models.len(), 4);
    }

    #[test]
    fn test_supports_model_known() {
        let provider = create_provider();
        assert!(provider.supports_model("gemini-2.0-flash"));
        assert!(provider.supports_model("gemini-1.5-pro"));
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
                assert_eq!(p, "vertex");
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
                assert_eq!(p, "vertex");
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
                tool_call_id: Some("call_42".to_string()),
                tool_calls: None,
            },
        ];

        let (system, contents) = VertexAiProvider::convert_messages(&messages);
        let system = system.expect("system instruction");
        assert_eq!(
            serde_json::to_value(&system.parts[0]).unwrap(),
            serde_json::json!({"text": "You are a helper"})
        );
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[0].role, "user");
        assert_eq!(contents[1].role, "model");
        assert_eq!(contents[2].role, "user");
        // No matching assistant call in this conversation → the id is the name.
        assert_eq!(
            serde_json::to_value(&contents[2].parts[0]).unwrap(),
            serde_json::json!({"functionResponse": {"name": "call_42", "response": {"content": "tool result"}}})
        );
    }

    #[test]
    fn test_new_provider_stores_config() {
        let provider = VertexAiProvider::new(
            "my-key".to_string(),
            "https://us-central1-aiplatform.googleapis.com".to_string(),
            "my-project".to_string(),
            "us-central1".to_string(),
        );
        assert_eq!(provider.name(), "vertex");
        assert_eq!(provider.api_key, "my-key");
        assert_eq!(provider.project, "my-project");
        assert_eq!(provider.location, "us-central1");
    }

    #[test]
    fn test_with_timeout_provider() {
        let provider = VertexAiProvider::with_timeout(
            "my-key".to_string(),
            "https://us-central1-aiplatform.googleapis.com".to_string(),
            "my-project".to_string(),
            "us-central1".to_string(),
            Duration::from_secs(60),
        );
        assert_eq!(provider.name(), "vertex");
        assert_eq!(provider.api_key, "my-key");
    }

    #[test]
    fn test_endpoint_url_non_streaming() {
        let provider = create_provider();
        let url = provider.endpoint_url("gemini-2.0-flash", false);
        assert!(url.contains("projects/my-project"));
        assert!(url.contains("locations/us-central1"));
        assert!(url.contains("publishers/google/models/gemini-2.0-flash:generateContent"));
        assert!(!url.contains("stream"));
    }

    #[test]
    fn test_endpoint_url_streaming() {
        let provider = create_provider();
        let url = provider.endpoint_url("gemini-2.0-flash", true);
        assert!(url.contains("streamGenerateContent?alt=sse"));
    }

    #[test]
    fn test_vertex_response_deserialization() {
        // Gemini wire keys are camelCase: finishReason, promptTokenCount, …
        let json = r#"{
            "candidates": [{
                "content": {
                    "parts": [{"text": "Hello, how can I help?"}]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "totalTokenCount": 30
            }
        }"#;
        let response: VertexGenerateContentResponse = serde_json::from_str(json).unwrap();
        assert_eq!(response.candidates.len(), 1);
        match &response.candidates[0].content.parts[0] {
            VertexResponsePart::Text { text } => {
                assert_eq!(text, "Hello, how can I help?");
            }
            other => panic!("Expected text part, got {other:?}"),
        }
        assert_eq!(
            response.candidates[0].finish_reason.as_deref(),
            Some("STOP")
        );
        let usage = response.usage_metadata.unwrap();
        assert_eq!(usage.prompt_token_count, Some(10));
        assert_eq!(usage.candidates_token_count, Some(20));
        assert_eq!(usage.total_token_count, Some(30));
    }

    #[test]
    fn test_vertex_stream_chunk_deserialization() {
        let json = r#"{
            "candidates": [{
                "content": {
                    "parts": [{"text": "Hello"}]
                },
                "finishReason": null
            }]
        }"#;
        let chunk: VertexStreamChunk = serde_json::from_str(json).unwrap();
        assert_eq!(chunk.candidates.len(), 1);
        assert!(chunk.usage_metadata.is_none());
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
    fn test_build_request_pins_camel_case_tools() {
        let mut request = create_request("gemini-2.0-flash");
        request.max_tokens = Some(128);
        request.tools = Some(vec![weather_tool()]);
        request.tool_choice = Some(ToolChoice::Function {
            r#type: "function".to_string(),
            function: crate::types::ToolChoiceFunction {
                name: "get_weather".to_string(),
            },
        });

        let upstream = serde_json::to_value(VertexAiProvider::build_request(&request)).unwrap();
        let wire = upstream.to_string();
        assert!(
            !wire.contains("function_declarations"),
            "snake leaked: {wire}"
        );
        assert!(!wire.contains("tool_config"), "snake leaked: {wire}");
        assert!(!wire.contains("generation_config"), "snake leaked: {wire}");
        assert!(!wire.contains("max_output_tokens"), "snake leaked: {wire}");

        assert_eq!(
            upstream["tools"][0]["functionDeclarations"][0]["name"],
            "get_weather"
        );
        assert_eq!(
            upstream["tools"][0]["functionDeclarations"][0]["description"],
            "Get weather"
        );
        assert_eq!(
            upstream["tools"][0]["functionDeclarations"][0]["parameters"]["type"],
            "object"
        );
        assert_eq!(
            upstream["toolConfig"]["functionCallingConfig"]["mode"],
            "ANY"
        );
        assert_eq!(
            upstream["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
            "get_weather"
        );
        assert_eq!(upstream["generationConfig"]["maxOutputTokens"], 128);
    }

    #[test]
    fn test_convert_tools_maps_tool_choice_modes() {
        let mut request = create_request("gemini-2.0-flash");
        request.tools = Some(vec![weather_tool()]);

        let cases = [
            (ToolChoice::Mode(ToolChoiceMode::Auto), "AUTO"),
            (ToolChoice::Mode(ToolChoiceMode::Required), "ANY"),
            (ToolChoice::Mode(ToolChoiceMode::None), "NONE"),
        ];
        for (choice, expected_mode) in cases {
            request.tool_choice = Some(choice);
            let (_, config) = VertexAiProvider::convert_tools(&request);
            let config = config.expect("tool config");
            assert_eq!(
                config.function_calling_config.mode, expected_mode,
                "mode mapping for {expected_mode}"
            );
            assert!(
                config
                    .function_calling_config
                    .allowed_function_names
                    .is_none()
            );
        }

        // Absent/empty tools are a no-op; tool_choice without tools sends nothing.
        request.tool_choice = None;
        request.tools = Some(vec![]);
        assert!(VertexAiProvider::convert_tools(&request).0.is_none());
        request.tools = None;
        assert!(VertexAiProvider::convert_tools(&request).0.is_none());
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

        let (_, contents) = VertexAiProvider::convert_messages(&messages);
        assert_eq!(contents.len(), 2);
        assert_eq!(contents[0].role, "model");
        assert_eq!(
            serde_json::to_value(&contents[0].parts[0]).unwrap(),
            serde_json::json!({"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}})
        );
        assert_eq!(contents[1].role, "user");
        // Name resolved from the assistant call, not the raw tool_call_id.
        assert_eq!(
            serde_json::to_value(&contents[1].parts[0]).unwrap(),
            serde_json::json!({"functionResponse": {"name": "get_weather", "response": {"content": "sunny"}}})
        );
    }

    #[test]
    fn test_to_chat_response_translates_function_call() {
        let json = r#"{
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "Let me check. "},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 6, "totalTokenCount": 10}
        }"#;
        let provider = create_provider();
        let response: VertexGenerateContentResponse = serde_json::from_str(json).unwrap();
        let resp = provider.to_chat_response(response, "gemini-2.0-flash".to_string());

        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert_eq!(resp.content, "Let me check. ");
        let calls = resp.tool_calls.as_ref().expect("tool_calls");
        assert_eq!(calls.len(), 1);
        assert!(calls[0].id.starts_with("call_"), "synthesized id");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"Paris\"}");
        assert_eq!(resp.usage.total_tokens, 10);
    }

    #[test]
    fn test_to_chat_response_maps_finish_reasons() {
        for (raw, expected) in [
            ("STOP", "stop"),
            ("MAX_TOKENS", "length"),
            ("SAFETY", "content_filter"),
        ] {
            let json = serde_json::json!({
                "candidates": [{
                    "content": {"parts": [{"text": "x"}]},
                    "finishReason": raw,
                }],
            });
            let provider = create_provider();
            let response: VertexGenerateContentResponse = serde_json::from_value(json).expect("response json");
            let resp = provider.to_chat_response(response, "gemini-2.0-flash".to_string());
            assert_eq!(resp.finish_reason.as_deref(), Some(expected), "{raw}");
            assert!(resp.tool_calls.is_none());
        }
    }

    #[test]
    fn test_stream_translator_emits_function_call_deltas() {
        let chunk_json = r#"{
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "Checking "},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 6, "totalTokenCount": 10}
        }"#;
        let chunk: VertexStreamChunk = serde_json::from_str(chunk_json).unwrap();

        let mut translator = VertexStreamTranslator::new("gemini-2.0-flash".to_string());
        let chunks = translator.handle(chunk);
        assert_eq!(chunks.len(), 3, "text + tool opening + terminal");

        assert_eq!(chunks[0].delta.content.as_deref(), Some("Checking "));

        let opening = chunks[1].delta.tool_calls.as_ref().expect("tool delta");
        assert_eq!(opening[0].index, 0);
        assert!(opening[0].id.as_deref().unwrap().starts_with("call_"));
        assert_eq!(opening[0].r#type.as_deref(), Some("function"));
        assert_eq!(
            opening[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather")
        );
        assert_eq!(
            opening[0].function.as_ref().unwrap().arguments.as_deref(),
            Some("{\"city\":\"Paris\"}")
        );

        let terminal = &chunks[2];
        assert_eq!(terminal.finish_reason.as_deref(), Some("stop"));
        assert_eq!(terminal.usage.as_ref().unwrap().total_tokens, 10);
    }
}
