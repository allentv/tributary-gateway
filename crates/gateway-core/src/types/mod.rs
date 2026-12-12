use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

/// A message in a chat conversation
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct Message {
    pub role: Role,
    #[serde(deserialize_with = "deserialize_content")]
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Id of the tool call this message responds to (set on `role: tool` messages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool calls issued by the assistant in this message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// Role of a message participant
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// Deserializer for [`Message::content`]: plain strings only, so multimodal
/// (array-valued) content is rejected with an error naming the field instead
/// of a bare type mismatch. `null` — OpenAI's "no content" marker for
/// tool-call-only assistant messages — becomes an empty string.
fn deserialize_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct ContentVisitor;

    impl<'de> serde::de::Visitor<'de> for ContentVisitor {
        type Value = String;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a string for field `content` (multimodal content arrays are not supported)")
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(v.to_owned())
        }

        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(v)
        }

        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(String::new())
        }
    }

    deserializer.deserialize_any(ContentVisitor)
}

/// A function tool offered to the model (OpenAI wire shape).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub r#type: String,
    pub function: ToolFunctionDefinition,
}

/// The function behind a [`ToolDefinition`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ToolFunctionDefinition {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON schema describing the function's arguments.
    #[serde(default = "default_tool_parameters")]
    pub parameters: Value,
}

fn default_tool_parameters() -> Value {
    serde_json::json!({ "type": "object", "properties": {} })
}

/// How the model should pick tools (OpenAI `tool_choice` wire shape:
/// `"auto" | "none" | "required" | {"type":"function","function":{"name":…}}`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(ToolChoiceMode),
    Function {
        #[serde(rename = "type")]
        r#type: String,
        function: ToolChoiceFunction,
    },
}

/// The string forms of [`ToolChoice`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum ToolChoiceMode {
    Auto,
    None,
    Required,
}

/// Names the single function a [`ToolChoice::Function`] forces.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ToolChoiceFunction {
    pub name: String,
}

/// A tool call the model wants executed (OpenAI wire shape).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub r#type: String,
    pub function: ToolCallFunction,
}

/// Function name plus JSON-encoded argument string of a [`ToolCall`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ToolCallFunction {
    pub name: String,
    /// JSON-encoded arguments (OpenAI keeps these as a string).
    pub arguments: String,
}

/// An incremental tool call fragment inside a streaming delta (OpenAI
/// `delta.tool_calls` wire shape).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ToolCallDelta {
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<ToolCallFunctionDelta>,
}

/// Partial function payload of a [`ToolCallDelta`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ToolCallFunctionDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// Parse an OpenAI `function.arguments` JSON string into the object native
/// provider formats expect as `input`/`args`. Malformed arguments stay
/// visible as a string so the upstream rejects them honestly instead of the
/// call being silently emptied.
pub fn parse_tool_arguments(arguments: &str) -> Value {
    serde_json::from_str(arguments).unwrap_or_else(|_| Value::String(arguments.to_string()))
}

/// Request for chat completion
///
/// Unknown fields are rejected (`deny_unknown_fields`) so unsupported
/// parameters surface as an honest error instead of being silently dropped.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Tool definitions forwarded to the provider (MCP tools injected here
    /// when MCP is enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// How the model should pick tools (OpenAI `tool_choice`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Tool calls in the LLM response (for routing tool calls back through MCP).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// Response from chat completion
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ChatResponse {
    pub id: String,
    pub content: String,
    pub usage: TokenUsage,
    pub model: String,
    pub provider: String,
    pub created_at: DateTime<Utc>,
    /// Tool calls the model wants the client to execute (OpenAI wire shape).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Provider-derived finish reason (`stop`, `length`, `tool_calls`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// Token usage information
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

impl TokenUsage {
    pub fn new(prompt_tokens: u32, completion_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}

/// A single chunk in a streaming response
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ChatChunk {
    pub id: String,
    pub model: String,
    pub delta: Delta,
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
}

/// Delta content in a streaming response
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Incremental tool call fragments (OpenAI `delta.tool_calls`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// Unique request identifier
#[derive(Debug, Clone)]
pub struct RequestId(String);

impl RequestId {
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for RequestId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for RequestId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_usage_new_calculates_total() {
        let usage = TokenUsage::new(100, 50);
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 50);
        assert_eq!(usage.total_tokens, 150);
    }

    #[test]
    fn test_token_usage_new_zeros() {
        let usage = TokenUsage::new(0, 0);
        assert_eq!(usage.total_tokens, 0);
    }

    #[test]
    fn test_request_id_new_produces_valid_uuid() {
        let id = RequestId::new();
        let uuid_str = id.as_str();
        // UUID v4 format: 8-4-4-4-12 hex digits
        assert_eq!(uuid_str.len(), 36);
        assert_eq!(uuid_str.chars().filter(|c| *c == '-').count(), 4);
        // Verify it parses as a valid UUID
        assert!(uuid::Uuid::parse_str(uuid_str).is_ok());
    }

    #[test]
    fn test_request_id_as_str() {
        let id = RequestId::new();
        let s = id.as_str();
        assert!(!s.is_empty());
        assert_eq!(s.len(), 36);
    }

    #[test]
    fn test_request_id_display() {
        let id = RequestId::new();
        let displayed = format!("{id}");
        assert_eq!(displayed, id.as_str());
    }

    #[test]
    fn test_request_id_default() {
        let id = RequestId::default();
        assert!(!id.as_str().is_empty());
    }

    #[test]
    fn test_request_id_unique() {
        let id1 = RequestId::new();
        let id2 = RequestId::new();
        assert_ne!(id1.as_str(), id2.as_str());
    }

    #[test]
    fn test_message_serialization_roundtrip() {
        let msg = Message {
            role: Role::User,
            content: "Hello, world!".to_string(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        };
        let json = serde_json::to_string(&msg).unwrap();
        let deserialized: Message = serde_json::from_str(&json).unwrap();
        assert_eq!(msg, deserialized);
    }

    #[test]
    fn test_message_serialization_with_name() {
        let msg = Message {
            role: Role::Assistant,
            content: "Hi there!".to_string(),
            name: Some("assistant".to_string()),
            tool_call_id: None,
            tool_calls: None,
        };
        let json = serde_json::to_string(&msg).unwrap();
        assert!(json.contains("\"name\":\"assistant\""));
        let deserialized: Message = serde_json::from_str(&json).unwrap();
        assert_eq!(msg, deserialized);
    }

    #[test]
    fn test_message_role_serialization() {
        let roles = vec![
            (Role::System, "\"system\""),
            (Role::User, "\"user\""),
            (Role::Assistant, "\"assistant\""),
            (Role::Tool, "\"tool\""),
        ];
        for (role, expected_json) in roles {
            let msg = Message {
                role,
                content: "test".to_string(),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            };
            let json = serde_json::to_string(&msg).unwrap();
            assert!(
                json.contains(expected_json),
                "Expected {expected_json} in {json}"
            );
        }
    }

    #[test]
    fn test_chat_request_serialization_roundtrip() {
        let req = ChatRequest {
            messages: vec![Message {
                role: Role::User,
                content: "Hello".to_string(),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            }],
            model: "gpt-4".to_string(),
            max_tokens: Some(1000),
            temperature: Some(0.7),
            stream: false,
            provider: Some("openai".to_string()),
            tools: None,
            tool_calls: None,
            tool_choice: None,
        };
        let json = serde_json::to_string(&req).unwrap();
        let deserialized: ChatRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(req.model, deserialized.model);
        assert_eq!(req.max_tokens, deserialized.max_tokens);
        assert_eq!(req.temperature, deserialized.temperature);
        assert!(!deserialized.stream);
    }

    #[test]
    fn test_chat_request_defaults() {
        let json = r#"{
            "messages": [{"role": "user", "content": "Hi"}],
            "model": "gpt-4"
        }"#;
        let req: ChatRequest = serde_json::from_str(json).unwrap();
        assert!(!req.stream);
        assert!(req.max_tokens.is_none());
        assert!(req.temperature.is_none());
        assert!(req.provider.is_none());
    }

    #[test]
    fn test_chat_response_serialization_roundtrip() {
        let resp = ChatResponse {
            id: "test-id".to_string(),
            content: "Hello!".to_string(),
            usage: TokenUsage::new(10, 20),
            model: "gpt-4".to_string(),
            provider: "openai".to_string(),
            created_at: Utc::now(),
            tool_calls: None,
            finish_reason: None,
        };
        let json = serde_json::to_string(&resp).unwrap();
        let deserialized: ChatResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(resp.id, deserialized.id);
        assert_eq!(resp.content, deserialized.content);
        assert_eq!(resp.model, deserialized.model);
    }

    #[test]
    fn test_chat_chunk_serialization_roundtrip() {
        let chunk = ChatChunk {
            id: "chunk-1".to_string(),
            model: "gpt-4".to_string(),
            delta: Delta {
                role: Some("assistant".to_string()),
                content: Some("Hello".to_string()),
                tool_calls: None,
            },
            finish_reason: None,
            usage: Some(TokenUsage::new(5, 10)),
        };
        let json = serde_json::to_string(&chunk).unwrap();
        let deserialized: ChatChunk = serde_json::from_str(&json).unwrap();
        assert_eq!(chunk.id, deserialized.id);
        assert_eq!(chunk.delta.content, deserialized.delta.content);
        assert!(deserialized.finish_reason.is_none());
    }

    #[test]
    fn test_chat_chunk_minimal() {
        let chunk = ChatChunk {
            id: "chunk-2".to_string(),
            model: "gpt-4".to_string(),
            delta: Delta {
                role: None,
                content: Some(" world".to_string()),
                tool_calls: None,
            },
            finish_reason: Some("stop".to_string()),
            usage: None,
        };
        let json = serde_json::to_string(&chunk).unwrap();
        // role should be skipped when None
        assert!(!json.contains("\"role\""));
        // usage should be skipped when None
        assert!(!json.contains("\"usage\""));
        assert!(json.contains("\"finish_reason\":\"stop\""));
    }

    #[test]
    fn test_chat_request_rejects_unknown_fields_naming_them() {
        for field in [
            "response_format",
            "top_p",
            "stop",
            "seed",
            "n",
            "logprobs",
            "reasoning_effort",
        ] {
            let json = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"model":"gpt-4","{field}":null}}"#);
            let Err(err) = serde_json::from_str::<ChatRequest>(&json) else {
                panic!("field {field} should be rejected");
            };
            let msg = err.to_string();
            assert!(
                msg.contains("unknown field") && msg.contains(field),
                "error for {field} must name it: {msg}"
            );
        }
    }

    #[test]
    fn test_chat_request_rejects_multimodal_content_naming_field() {
        let json = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"model":"gpt-4"}"#;
        let err = serde_json::from_str::<ChatRequest>(json).expect_err("array content must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("`content`"),
            "error must name `content`: {msg}"
        );
    }

    #[test]
    fn test_chat_request_null_content_is_empty_string() {
        // OpenAI marks tool-call-only assistant messages with content: null.
        let json = r#"{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]}],"model":"gpt-4"}"#;
        let req: ChatRequest = serde_json::from_str(json).expect("null content must be accepted");
        assert_eq!(req.messages[0].content, "");
        let calls = req.messages[0].tool_calls.as_ref().expect("tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "f");
    }

    #[test]
    fn test_tool_choice_parses_and_roundtrips_wire_forms() {
        let cases = [
            (r#""auto""#, ToolChoice::Mode(ToolChoiceMode::Auto)),
            (r#""none""#, ToolChoice::Mode(ToolChoiceMode::None)),
            (r#""required""#, ToolChoice::Mode(ToolChoiceMode::Required)),
            (
                r#"{"type":"function","function":{"name":"get_weather"}}"#,
                ToolChoice::Function {
                    r#type: "function".to_string(),
                    function: ToolChoiceFunction {
                        name: "get_weather".to_string(),
                    },
                },
            ),
        ];
        for (json, expected) in cases {
            let parsed: ToolChoice = serde_json::from_str(json).unwrap_or_else(|e| panic!("{json}: {e}"));
            assert_eq!(parsed, expected, "wire form {json}");
            assert_eq!(serde_json::to_string(&parsed).unwrap(), json, "roundtrip");
        }
    }

    #[test]
    fn test_chat_request_tools_and_tool_choice_parse() {
        let json = r#"{
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object"}}}],
            "tool_choice": "required"
        }"#;
        let req: ChatRequest = serde_json::from_str(json).unwrap();
        let tools = req.tools.as_ref().expect("tools present");
        assert_eq!(tools[0].r#type, "function");
        assert_eq!(tools[0].function.name, "get_weather");
        assert!(matches!(
            req.tool_choice,
            Some(ToolChoice::Mode(ToolChoiceMode::Required))
        ));
    }
}
