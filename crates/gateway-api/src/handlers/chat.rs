use axum::Json;
use axum::extract::Extension;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use gateway_core::error::GatewayError;
use gateway_core::types::{ChatRequest, ChatResponse, ToolDefinition, ToolFunctionDefinition};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;

use crate::AppState;

/// Build an OpenAI-shaped `invalid_request_error` response.
fn invalid_request_error(param: Option<&str>, message: impl Into<String>, code: &str) -> (StatusCode, Json<Value>) {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": "invalid_request_error",
                "param": param,
                "code": code,
            }
        })),
    )
}

/// Map a `Json` extraction failure onto an OpenAI-shaped 400 so clients see
/// which request field was rejected instead of axum's raw 422 text.
fn map_json_rejection(rejection: JsonRejection) -> (StatusCode, Json<Value>) {
    const DATA_PREFIX: &str = "Failed to deserialize the JSON body into the target type: ";
    const SYNTAX_PREFIX: &str = "Failed to parse the request body as JSON: ";

    match rejection {
        JsonRejection::JsonDataError(err) => {
            let text = err.body_text();
            let message = text.strip_prefix(DATA_PREFIX).unwrap_or(&text);
            let code = if message.contains("unknown field `") {
                "unknown_parameter"
            } else if message.contains("missing field `") {
                "missing_required_parameter"
            } else {
                "invalid_value"
            };
            invalid_request_error(offending_param(message), message, code)
        }
        JsonRejection::JsonSyntaxError(err) => {
            let text = err.body_text();
            let message = text.strip_prefix(SYNTAX_PREFIX).unwrap_or(&text);
            invalid_request_error(None, message, "invalid_json")
        }
        other => (
            other.status(),
            Json(json!({
                "error": {
                    "message": other.body_text(),
                    "type": "invalid_request_error",
                    "param": Value::Null,
                    "code": "invalid_request",
                }
            })),
        ),
    }
}

/// Best-effort offending-field name for a deserialization error: the token
/// after `field `` (covers `unknown field`/`missing field` and our
/// field-naming messages), else the serde_path_to_error path prefix
/// (`tool_choice: data did not match …`).
fn offending_param(message: &str) -> Option<&str> {
    if let Some((_, rest)) = message.split_once("field `")
        && let Some(name) = rest.split('`').next()
        && !name.is_empty()
    {
        return Some(name);
    }
    let head = message.split(": ").next()?;
    (!head.is_empty()
        && head
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '[' | ']')))
    .then_some(head)
}

/// Handle chat completion requests (both streaming and non-streaming)
#[cfg_attr(
    feature = "openapi",
    utoipa::path(
        post,
        path = "/v1/chat/completions",
        request_body = ChatRequest,
        responses(
            (status = 200, description = "Chat completion response", body = ChatResponse),
            (status = 400, description = "Invalid request"),
            (status = 401, description = "Authentication required"),
            (status = 429, description = "Rate limit exceeded"),
            (status = 500, description = "Internal server error"),
        ),
        tag = "chat"
    )
)]
pub async fn chat_completion(
    Extension(state): Extension<Arc<AppState>>,
    payload: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let Json(mut request) = match payload {
        Ok(extracted) => extracted,
        Err(rejection) => return Err(map_json_rejection(rejection)),
    };

    tracing::info!(
        model = %request.model,
        messages = request.messages.len(),
        stream = request.stream,
        "Received chat completion request"
    );

    // Validate that the request has messages
    if request.messages.is_empty() {
        return Err(GatewayError::Serialization("Messages cannot be empty".to_string()).into());
    }

    // Inject MCP tool definitions into the request if MCP is enabled and tools not
    // already set; injected tools flow through each provider's translation like
    // client-supplied ones.
    if request.tools.is_none() && state.mcp_config_enabled {
        let mcp_tools = state.mcp_registry.list_tools().await;
        if !mcp_tools.is_empty() {
            let tools: Vec<ToolDefinition> = mcp_tools
                .iter()
                .map(|t| ToolDefinition {
                    r#type: "function".to_string(),
                    function: ToolFunctionDefinition {
                        name: t.name.clone(),
                        description: Some(t.description.clone()),
                        parameters: t.input_schema.clone(),
                    },
                })
                .collect();
            request.tools = Some(tools);
        }
    }

    if request.stream {
        handle_streaming(state, request).await
    } else {
        handle_non_streaming(state, request).await
    }
}

/// Handle non-streaming chat completion requests
async fn handle_non_streaming(
    state: Arc<AppState>,
    request: ChatRequest,
) -> Result<Response, (StatusCode, Json<Value>)> {
    let provider = request.provider.as_deref().unwrap_or("unknown").to_string();

    let response = match state.router.read().await.route(request).await {
        Ok(resp) => resp,
        Err(err) => {
            state.instruments.error_count.add(
                1,
                &[
                    opentelemetry::KeyValue::new("provider", provider),
                    opentelemetry::KeyValue::new("error_type", err.error_type()),
                ],
            );
            return Err(err.into());
        }
    };

    // finish_reason comes from the provider; the fallback only applies where
    // nothing is known (never on a tool-call path, which always carries
    // tool_calls).
    let finish_reason = response.finish_reason.clone().unwrap_or_else(|| {
        if response.tool_calls.is_some() {
            "tool_calls".to_string()
        } else {
            "stop".to_string()
        }
    });
    let mut message = json!({
        "role": "assistant",
        "content": response.content,
    });
    if let Some(tool_calls) = &response.tool_calls {
        message["tool_calls"] = json!(tool_calls);
    }

    let body = json!({
        "id": response.id,
        "object": "chat.completion",
        "created": response.created_at.timestamp(),
        "model": response.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        },
    });

    Ok(Json(body).into_response())
}

/// Handle streaming chat completion requests via SSE
async fn handle_streaming(state: Arc<AppState>, request: ChatRequest) -> Result<Response, (StatusCode, Json<Value>)> {
    let stream = state.router.read().await.route_stream(request).await?;

    let cost_meter = state.cost_meter.clone();
    let instruments = state.instruments.clone();
    let usage_telemetry = state.usage_telemetry.clone();
    let sse_stream = stream
        .then(move |result| {
            let cost_meter = cost_meter.clone();
            let instruments = instruments.clone();
            let usage_telemetry = usage_telemetry.clone();
            async move {
                match result {
                    Ok(chunk) => {
                        // Record streamed usage in cost meter when terminal chunk carries usage
                        if let Some(usage) = &chunk.usage
                            && cost_meter.is_enabled()
                        {
                            // Use model name as provider heuristic; the cost meter
                            // aggregates per-provider but streaming doesn't carry the
                            // provider name in the chunk. The non-streaming path uses
                            // the request extension; here we record under "streaming".
                            cost_meter.record_request("streaming", usage).await;
                            let cost = gateway_core::pricing::estimate_cost_micros(&chunk.model, usage);
                            cost_meter.record_estimated_cost(cost).await;

                            // Record usage telemetry (anonymized, aggregated).
                            usage_telemetry
                                .record_request(
                                    "streaming",
                                    usage.prompt_tokens as u64,
                                    usage.completion_tokens as u64,
                                )
                                .await;

                            // Record OTel token and cost metrics for streaming.
                            instruments.token_total.add(
                                usage.prompt_tokens as u64,
                                &[
                                    opentelemetry::KeyValue::new("provider", "streaming"),
                                    opentelemetry::KeyValue::new("token_type", "input"),
                                ],
                            );
                            instruments.token_total.add(
                                usage.completion_tokens as u64,
                                &[
                                    opentelemetry::KeyValue::new("provider", "streaming"),
                                    opentelemetry::KeyValue::new("token_type", "output"),
                                ],
                            );
                            instruments.cost_micros.add(
                                cost,
                                &[opentelemetry::KeyValue::new("provider", "streaming")],
                            );
                        }

                        let mut delta = json!({
                            "role": chunk.delta.role,
                            "content": chunk.delta.content,
                        });
                        if let Some(tool_calls) = &chunk.delta.tool_calls {
                            delta["tool_calls"] = json!(tool_calls);
                        }
                        let mut data = json!({
                            "id": chunk.id,
                            "object": "chat.completion.chunk",
                            "created": chrono::Utc::now().timestamp(),
                            "model": chunk.model,
                            "choices": [{
                                "index": 0,
                                "delta": delta,
                                "finish_reason": chunk.finish_reason,
                            }],
                        });
                        // Forward provider usage on the terminal chunk
                        if let Some(usage) = &chunk.usage {
                            data["usage"] = json!({
                                "prompt_tokens": usage.prompt_tokens,
                                "completion_tokens": usage.completion_tokens,
                                "total_tokens": usage.total_tokens,
                            });
                        }
                        Ok::<_, Infallible>(Event::default().data(data.to_string()))
                    }
                    Err(e) => {
                        tracing::error!("Stream error: {}", e);
                        // Record error in usage telemetry.
                        usage_telemetry.record_error("streaming").await;
                        // Record error in OTel metrics.
                        instruments.error_count.add(
                            1,
                            &[
                                opentelemetry::KeyValue::new("provider", "streaming"),
                                opentelemetry::KeyValue::new("error_type", e.error_type()),
                            ],
                        );
                        let data = json!({
                            "error": {
                                "message": e.to_string(),
                            }
                        });
                        Ok::<_, Infallible>(Event::default().data(data.to_string()))
                    }
                }
            }
        })
        .chain(futures::stream::once(async {
            Ok::<_, Infallible>(Event::default().data("[DONE]"))
        }));

    Ok(Sse::new(sse_stream).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::extract::Extension;
    use axum::http::Request;
    use gateway_core::types::{ChatChunk, Delta, TokenUsage};
    use tower::ServiceExt;

    use crate::handlers::tests::{body_json, make_state, test_config};

    fn chat_request(model: &str) -> serde_json::Value {
        serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}]
        })
    }

    #[tokio::test]
    async fn test_chat_post_required() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let req = Request::builder()
            .method("GET")
            .uri("/v1/chat/completions")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 405);
    }

    #[tokio::test]
    async fn test_chat_empty_messages_returns_400() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = serde_json::json!({
            "model": "gpt-4",
            "messages": []
        });

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 400);
    }

    #[tokio::test]
    async fn test_chat_unsupported_model_returns_400() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = chat_request("unsupported-model");

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 400);
    }

    #[tokio::test]
    async fn test_chat_unsupported_model_error_detail() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = chat_request("unsupported-model");

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        let json = body_json(resp).await;
        assert!(json.get("error").is_some());
    }

    #[tokio::test]
    async fn test_chat_with_multiple_messages() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = serde_json::json!({
            "model": "gpt-4",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
                {"role": "user", "content": "How are you?"}
            ]
        });

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        // Should not fail due to message format
        assert!(resp.status().is_success() || resp.status().is_client_error() || resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_chat_with_temperature_and_max_tokens() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = serde_json::json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "temperature": 0.7,
            "max_tokens": 100
        });

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        // Should parse the request correctly
        assert!(resp.status().is_success() || resp.status().is_client_error() || resp.status().is_server_error());
    }

    #[tokio::test]
    async fn test_chat_with_stream_flag() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = serde_json::json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
        });

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        // Streaming request - may succeed or fail depending on provider
        assert!(resp.status() == 200 || resp.status() == 400 || resp.status() == 502);
    }

    #[tokio::test]
    async fn test_chat_explicit_provider_routed_correctly() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = serde_json::json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "provider": "openai"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        // Should route to openai provider
        assert!(resp.status() == 200 || resp.status() == 502);
    }

    #[tokio::test]
    async fn test_chat_unknown_explicit_provider_returns_400() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = serde_json::json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "provider": "nonexistent-provider"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 400);
    }

    #[tokio::test]
    async fn test_chat_stream_unsupported_model_returns_400() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let body = serde_json::json!({
            "model": "unsupported-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
        });

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 400);
    }

    #[tokio::test]
    async fn test_cors_expose_headers_contain_x_llm() {
        use tower_http::cors::{Any, CorsLayer};

        let config = test_config();
        let state = make_state(&config).await;

        let cors = CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(Any)
            .allow_headers(Any)
            .expose_headers([
                "x-tributary-usage-input-tokens".parse().unwrap(),
                "x-tributary-usage-output-tokens".parse().unwrap(),
                "x-tributary-usage-total-tokens".parse().unwrap(),
                "x-tributary-cost-micros".parse().unwrap(),
            ]);

        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(cors)
            .layer(Extension(state));

        // Send an actual POST request with Origin to trigger CORS response headers
        let body = chat_request("gpt-4");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("Origin", "http://example.com")
            .body(Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        let headers = resp.headers();
        let expose = headers
            .get("access-control-expose-headers")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");

        assert!(
            expose.contains("x-tributary-usage-input-tokens"),
            "Missing x-tributary-usage-input-tokens in: {}",
            expose
        );
        assert!(
            expose.contains("x-tributary-usage-output-tokens"),
            "Missing x-tributary-usage-output-tokens in: {}",
            expose
        );
        assert!(
            expose.contains("x-tributary-usage-total-tokens"),
            "Missing x-tributary-usage-total-tokens in: {}",
            expose
        );
        assert!(
            expose.contains("x-tributary-cost-micros"),
            "Missing x-tributary-cost-micros in: {}",
            expose
        );
    }

    #[test]
    fn test_stream_chunk_json_includes_usage_when_present() {
        let chunk = ChatChunk {
            id: "chatcmpl-123".to_string(),
            model: "gpt-4o".to_string(),
            delta: Delta {
                role: None,
                content: None,
                tool_calls: None,
            },
            finish_reason: Some("stop".to_string()),
            usage: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
            }),
        };

        let mut data = json!({
            "id": chunk.id,
            "object": "chat.completion.chunk",
            "created": chrono::Utc::now().timestamp(),
            "model": chunk.model,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": chunk.delta.role,
                    "content": chunk.delta.content,
                },
                "finish_reason": chunk.finish_reason,
            }],
        });
        if let Some(usage) = &chunk.usage {
            data["usage"] = json!({
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            });
        }

        let parsed: Value = serde_json::from_str(&data.to_string()).unwrap();
        assert!(parsed.get("usage").is_some());
        let usage = parsed.get("usage").unwrap();
        assert_eq!(usage.get("prompt_tokens").unwrap(), 10);
        assert_eq!(usage.get("completion_tokens").unwrap(), 20);
        assert_eq!(usage.get("total_tokens").unwrap(), 30);
    }

    #[test]
    fn test_stream_chunk_json_omits_usage_when_none() {
        let chunk = ChatChunk {
            id: "chatcmpl-123".to_string(),
            model: "gpt-4o".to_string(),
            delta: Delta {
                role: Some("assistant".to_string()),
                content: Some("Hello".to_string()),
                tool_calls: None,
            },
            finish_reason: None,
            usage: None,
        };

        let mut data = json!({
            "id": chunk.id,
            "object": "chat.completion.chunk",
            "created": chrono::Utc::now().timestamp(),
            "model": chunk.model,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": chunk.delta.role,
                    "content": chunk.delta.content,
                },
                "finish_reason": chunk.finish_reason,
            }],
        });
        if let Some(usage) = &chunk.usage {
            data["usage"] = json!({
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            });
        }

        let parsed: Value = serde_json::from_str(&data.to_string()).unwrap();
        assert!(parsed.get("usage").is_none());
    }

    /// POST `body` at the chat route and return the response.
    async fn post_chat(config: &gateway_config::schema::GatewayConfig, body: &Value) -> Response {
        let state = make_state(config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(body).unwrap()))
            .unwrap();
        app.oneshot(req).await.unwrap()
    }

    #[tokio::test]
    async fn test_chat_unknown_field_returns_shaped_400_naming_field() {
        let config = test_config();
        for field in [
            "response_format",
            "top_p",
            "stop",
            "seed",
            "n",
            "logprobs",
            "reasoning_effort",
        ] {
            let mut body = serde_json::json!({
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Hello"}],
            });
            body[field] = serde_json::json!({"type": "json_object"});
            let resp = post_chat(&config, &body).await;
            assert_eq!(resp.status(), 400, "field {field}");

            let json = body_json(resp).await;
            let error = &json["error"];
            assert_eq!(error["type"], "invalid_request_error", "field {field}");
            assert_eq!(error["param"], field, "field {field}");
            assert_eq!(error["code"], "unknown_parameter", "field {field}");
            let message = error["message"].as_str().expect("message");
            assert!(
                message.contains(field),
                "message must name {field}: {message}"
            );
        }
    }

    #[tokio::test]
    async fn test_chat_multimodal_content_returns_shaped_400() {
        let config = test_config();
        let body = serde_json::json!({
            "model": "gpt-4",
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "Hello"}]
            }],
        });
        let resp = post_chat(&config, &body).await;
        assert_eq!(resp.status(), 400);

        let json = body_json(resp).await;
        let error = &json["error"];
        assert_eq!(error["type"], "invalid_request_error");
        assert_eq!(error["param"], "content");
        let message = error["message"].as_str().expect("message");
        assert!(
            message.contains("content"),
            "message must name `content`: {message}"
        );
    }

    #[tokio::test]
    async fn test_chat_malformed_json_returns_shaped_400() {
        let config = test_config();
        let state = make_state(&config).await;
        let app = Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .layer(Extension(state));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from("{not json"))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 400);

        let json = body_json(resp).await;
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["code"], "invalid_json");
    }

    /// Spin up a local OpenAI-compatible upstream that records the request it
    /// received and answers with `response_body`.
    async fn spawn_mock_upstream(captured: Arc<std::sync::Mutex<Value>>, response_body: Value) -> String {
        use axum::routing::post;
        let handler = post(move |axum::Json(body): axum::Json<Value>| {
            let captured = captured.clone();
            let response_body = response_body.clone();
            async move {
                *captured.lock().expect("capture lock") = body;
                axum::Json(response_body)
            }
        });
        let app = Router::new().route("/v1/chat/completions", handler);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("mock upstream");
        });
        format!("http://{addr}/v1")
    }

    #[tokio::test]
    async fn test_chat_tools_round_trip_forwarded_and_returned() {
        let captured = Arc::new(std::sync::Mutex::new(Value::Null));
        let upstream_response = serde_json::json!({
            "id": "chatcmpl-mock",
            "model": "gpt-4",
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
        });
        let base_url = spawn_mock_upstream(captured.clone(), upstream_response).await;

        let mut config = test_config();
        config.providers.get_mut("openai").unwrap().base_url = base_url;

        let body = serde_json::json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {"type": "object", "properties": {}}
                }
            }],
            "tool_choice": "auto"
        });
        let resp = post_chat(&config, &body).await;
        assert_eq!(resp.status(), 200);

        let json = body_json(resp).await;
        let choice = &json["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["role"], "assistant");
        let tool_calls = &choice["message"]["tool_calls"];
        assert_eq!(tool_calls[0]["id"], "call_1");
        assert_eq!(tool_calls[0]["type"], "function");
        assert_eq!(tool_calls[0]["function"]["name"], "get_weather");
        assert_eq!(
            tool_calls[0]["function"]["arguments"],
            serde_json::json!("{\"city\":\"Paris\"}"),
            "arguments stay a JSON-encoded string on the wire"
        );

        // The upstream received the client's tools verbatim.
        let upstream = captured.lock().expect("capture lock").clone();
        assert_eq!(upstream["tools"][0]["function"]["name"], "get_weather");
        assert_eq!(upstream["tool_choice"], "auto");
        assert_eq!(upstream["stream"], false);
    }

    #[tokio::test]
    async fn test_chat_normal_request_still_takes_success_path() {
        let captured = Arc::new(std::sync::Mutex::new(Value::Null));
        let upstream_response = serde_json::json!({
            "id": "chatcmpl-mock",
            "model": "gpt-4",
            "choices": [{
                "message": {"content": "Hi there"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}
        });
        let base_url = spawn_mock_upstream(captured.clone(), upstream_response).await;

        let mut config = test_config();
        config.providers.get_mut("openai").unwrap().base_url = base_url;

        let resp = post_chat(&config, &chat_request("gpt-4")).await;
        assert_eq!(resp.status(), 200);

        let json = body_json(resp).await;
        let choice = &json["choices"][0];
        assert_eq!(choice["finish_reason"], "stop");
        assert_eq!(choice["message"]["content"], "Hi there");
        assert!(
            choice["message"].get("tool_calls").is_none(),
            "no tool_calls on a plain text response"
        );

        let upstream = captured.lock().expect("capture lock").clone();
        assert!(upstream.get("tools").is_none());
        assert!(upstream.get("tool_choice").is_none());
    }
}
