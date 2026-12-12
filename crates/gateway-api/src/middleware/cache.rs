use axum::body::Body;
use axum::extract::{Extension, Request};
use axum::http::{self, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use std::sync::Arc;

use gateway_core::middleware::CachedResponse;
use gateway_core::types::ChatRequest;
use gateway_events::types::GatewayEvent;

use super::RequestId;
use crate::AppState;

/// Cache middleware: serve cached chat responses and populate cache for
/// non-streaming requests.
///
/// Only non-streaming requests interact with the cache at all: a streaming
/// (SSE) request passes straight through, so it can neither be served a
/// buffered JSON envelope nor have its stream recorded as JSON. Cached
/// entries store the handler's raw body plus status and content-type, so a
/// hit replays exactly what the miss path returned.
pub(crate) async fn cache(Extension(state): Extension<Arc<AppState>>, request: Request, next: Next) -> Response {
    // Only intercept POST requests with JSON content type.
    if request.method() != http::Method::POST
        || !request
            .headers()
            .get(http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|ct| ct.starts_with("application/json"))
            .unwrap_or(false)
    {
        return next.run(request).await;
    }

    let rid = request
        .extensions()
        .get::<RequestId>()
        .map(|r| r.0.clone())
        .unwrap_or_default();

    let (parts, body) = request.into_parts();
    let body_bytes = match axum::body::to_bytes(body, 2 * 1024 * 1024).await {
        Ok(b) => b,
        Err(_) => {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Body::from("Failed to read request body"))
                .unwrap();
        }
    };

    let chat_request: ChatRequest = match serde_json::from_slice(&body_bytes) {
        Ok(req) => req,
        Err(_) => {
            // Not a valid chat request; pass through.
            let mut request = Request::from_parts(parts, Body::from(body_bytes));
            request.extensions_mut().insert(RequestId(rid));
            return next.run(request).await;
        }
    };

    // Streaming requests bypass the cache entirely: no lookup (an SSE client
    // must never be handed a stored JSON envelope) and no store.
    if chat_request.stream {
        let mut request = Request::from_parts(parts, Body::from(body_bytes));
        request.extensions_mut().insert(RequestId(rid));
        return next.run(request).await;
    }

    // Check cache for hit.
    if let Some(cached) = state.cache.get_cached(&chat_request).await {
        tracing::debug!("Cache hit for model={}", chat_request.model);
        state.event_bus.publish(GatewayEvent::CacheHit {
            request_id: rid,
            key: chat_request.model.clone(),
        });
        return replay(cached);
    }

    // Cache miss — forward to handler.
    state.event_bus.publish(GatewayEvent::CacheMiss {
        request_id: rid.clone(),
        key: chat_request.model.clone(),
    });
    let mut request = Request::from_parts(parts, Body::from(body_bytes));
    request.extensions_mut().insert(RequestId(rid));
    let response = next.run(request).await;

    // Store OK responses as the raw body plus status/content-type so a hit
    // returns the identical envelope.
    if response.status() == StatusCode::OK {
        let (resp_parts, resp_body) = response.into_parts();
        if let Ok(resp_bytes) = axum::body::to_bytes(resp_body, usize::MAX).await
            && !resp_bytes.is_empty()
        {
            let content_type = resp_parts
                .headers
                .get(http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            state
                .cache
                .put_cached(
                    &chat_request,
                    &CachedResponse {
                        status: resp_parts.status.as_u16(),
                        content_type,
                        body: resp_bytes.clone(),
                    },
                )
                .await;
            return Response::from_parts(resp_parts, Body::from(resp_bytes));
        }
        return Response::from_parts(resp_parts, Body::empty());
    }

    response
}

/// Rebuild a response from a cache entry exactly as the handler produced
/// it: stored status, content-type, and raw body bytes.
fn replay(cached: CachedResponse) -> Response {
    let mut builder = Response::builder().status(StatusCode::from_u16(cached.status).unwrap_or(StatusCode::OK));
    if let Some(content_type) = &cached.content_type {
        builder = builder.header(http::header::CONTENT_TYPE, content_type.as_str());
    }
    builder.body(Body::from(cached.body)).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::response::IntoResponse;
    use gateway_core::cache::CacheInstances;
    use gateway_core::hot_reload::Rebuildable;
    use gateway_core::middleware::ChatCache;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tower::ServiceExt;

    const OPENAI_BODY: &str = r#"{"id":"chatcmpl-123","object":"chat.completion","created":1700000000,"model":"gpt-4","choices":[{"index":0,"message":{"role":"assistant","content":"Hello from the handler"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11}}"#;
    const SSE_BODY: &str = "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\"}\n\ndata: [DONE]\n\n";

    fn test_config() -> gateway_config::schema::GatewayConfig {
        let mut providers = HashMap::new();
        providers.insert(
            "openai".to_string(),
            gateway_config::schema::ProviderConfig {
                api_key: "test-key".to_string(),
                base_url: "https://api.openai.com/v1".to_string(),
                models: vec!["gpt-4".to_string()],
                rate_limit: None,
                deployment: None,
                api_version: None,
                project: None,
                location: None,
                access_key: None,
                secret_key: None,
                region: None,
                connection_pool: None,
                tls: None,
            },
        );
        gateway_config::schema::GatewayConfig {
            server: gateway_config::schema::ServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                workers: 1,
                tls: Default::default(),
                http2: Default::default(),
                http3: Default::default(),
                limits: Default::default(),
            },
            providers,
            routing: gateway_config::schema::RoutingConfig {
                default_provider: "openai".to_string(),
                fallback_providers: vec![],
            },
            cache: gateway_config::schema::CacheConfig::default(),
            telemetry: gateway_config::schema::TelemetryConfig::default(),
            metering: gateway_config::schema::MeteringConfig::default(),
            auth: gateway_config::schema::AuthConfig::default(),
            storage: gateway_config::schema::StorageConfig::default(),
            usage_telemetry: gateway_config::schema::UsageTelemetryConfig::default(),
            events: gateway_config::schema::EventConfig::default(),
            mcp: Default::default(),
            governance: None,
            virtual_keys: Default::default(),
            audit: Default::default(),
            alerting: Default::default(),
        }
    }

    /// Build a test AppState with the given config.
    async fn test_state() -> Arc<crate::AppState> {
        let config = test_config();
        let router = gateway_core::router::Router::new(&config).expect("router");
        let (_, _, instruments) = gateway_core::telemetry::init(&config.telemetry).unwrap();
        let event_bus = gateway_events::EventBus::new(256);
        let cache_instances = Arc::new(CacheInstances::from_config(&config.cache).await.unwrap());
        Arc::new(crate::AppState {
            router: Rebuildable::new(router),
            rate_limiter: Rebuildable::new(gateway_core::middleware::ProviderRateLimiter::with_backend(
                &config.providers,
                cache_instances.rate_limit(),
            )),
            key_rate_limiter: Rebuildable::new(gateway_core::middleware::KeyRateLimiter::from_config(
                config.auth.rate_limit.as_ref(),
            )),
            cache: Arc::new(ChatCache::from_backend(cache_instances.response().clone())),
            session: Arc::new(gateway_core::cache::SessionCache::new(
                cache_instances.session(),
            )),
            cache_instances,
            auth: Rebuildable::new(gateway_core::middleware::AuthValidator::new(
                config.auth.api_keys.clone(),
                config.auth.required,
            )),
            cost_meter: Arc::new(gateway_core::middleware::CostMeter::new(&config.metering)),
            instruments: Arc::new(instruments),
            readiness_targets: std::sync::RwLock::new(vec![]),
            storage: None,
            auth_manager: None,
            key_store: None,
            jwt: None,
            usage_telemetry: Arc::new(gateway_core::usage_telemetry::UsageTelemetry::new(
                &config.usage_telemetry,
            )),
            event_bus: event_bus.clone(),
            plugin_manager: Arc::new(gateway_events::PluginManager::new(event_bus)),
            plugin_registry: Arc::new(gateway_events::PluginRegistry::new()),
            subscription_store: Arc::new(gateway_events::SubscriptionStore::new()),
            mcp_registry: Arc::new(gateway_core::mcp::McpRegistry::new()),
            mcp_config_enabled: false,
            password_auth_disabled: false,
            governance_engine: None,
            sso: None,
            provider_registry: Arc::new(gateway_core::router::ProviderRegistry::new(
                &config.providers,
            )),
            key_usage: Arc::new(gateway_core::key_store::budget::KeyUsageTracker::new()),
            alerting: None,
            audit_store: None,
            config,
        })
    }

    fn chat_body(stream: bool) -> String {
        serde_json::to_string(&gateway_core::types::ChatRequest {
            messages: vec![],
            model: "gpt-4".to_string(),
            max_tokens: None,
            temperature: None,
            stream,
            provider: None,
            tools: None,
            tool_calls: None,
            tool_choice: None,
        })
        .unwrap()
    }

    fn chat_post(body: String) -> Request {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(http::header::CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .unwrap()
    }

    /// Router with the cache middleware layered over a counting handler that
    /// emits the given body with the given content type.
    fn build_app(
        state: Arc<crate::AppState>,
        calls: Arc<AtomicUsize>,
        body: &'static str,
        content_type: &'static str,
    ) -> Router {
        let handler = move || {
            let calls = calls.clone();
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                ([(http::header::CONTENT_TYPE, content_type)], body).into_response()
            }
        };
        Router::new()
            .route("/v1/chat/completions", axum::routing::post(handler))
            .layer(axum::middleware::from_fn_with_state(state.clone(), cache))
            .layer(Extension(state))
    }

    /// put-then-hit round trip: the hit replays the handler's body and
    /// content-type byte-for-byte, without invoking the handler again.
    #[tokio::test]
    async fn hit_replays_identical_body_and_content_type() {
        let state = test_state().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let app = build_app(
            state,
            calls.clone(),
            OPENAI_BODY,
            "application/json; charset=utf-8",
        );

        let miss = app
            .clone()
            .oneshot(chat_post(chat_body(false)))
            .await
            .unwrap();
        assert_eq!(miss.status(), StatusCode::OK);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let miss_ct = miss
            .headers()
            .get(http::header::CONTENT_TYPE)
            .unwrap()
            .clone();
        let miss_body = axum::body::to_bytes(miss.into_body(), usize::MAX)
            .await
            .unwrap();

        let hit = app.oneshot(chat_post(chat_body(false))).await.unwrap();
        assert_eq!(hit.status(), StatusCode::OK);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "second request must be served from cache"
        );
        assert_eq!(
            hit.headers().get(http::header::CONTENT_TYPE).unwrap(),
            &miss_ct
        );
        let hit_body = axum::body::to_bytes(hit.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&hit_body[..], &miss_body[..]);
        // The replayed envelope is exactly the handler's OpenAI shape.
        let json: serde_json::Value = serde_json::from_slice(&hit_body).unwrap();
        assert_eq!(json["object"], "chat.completion");
    }

    /// Streaming requests are never written to the cache and always reach
    /// the handler.
    #[tokio::test]
    async fn stream_requests_are_never_stored() {
        let state = test_state().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let app = build_app(state.clone(), calls.clone(), SSE_BODY, "text/event-stream");

        for _ in 0..2 {
            let resp = app
                .clone()
                .oneshot(chat_post(chat_body(true)))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                resp.headers()[http::header::CONTENT_TYPE].to_str().unwrap(),
                "text/event-stream"
            );
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(&body[..], SSE_BODY.as_bytes());
        }

        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "each stream request must reach the handler"
        );
        assert_eq!(
            state.cache.stats().entry_count,
            0,
            "streaming responses must not be stored"
        );
    }

    /// Streaming requests never read the cache, even when an entry exists
    /// under their key.
    #[tokio::test]
    async fn stream_requests_never_read_the_cache() {
        let state = test_state().await;
        let stream_request = gateway_core::types::ChatRequest {
            messages: vec![],
            model: "gpt-4".to_string(),
            max_tokens: None,
            temperature: None,
            stream: true,
            provider: None,
            tools: None,
            tool_calls: None,
            tool_choice: None,
        };
        state
            .cache
            .put_cached(
                &stream_request,
                &CachedResponse {
                    status: 200,
                    content_type: Some("application/json".to_string()),
                    body: axum::body::Bytes::from_static(b"POISONED"),
                },
            )
            .await;

        let calls = Arc::new(AtomicUsize::new(0));
        let app = build_app(state, calls.clone(), SSE_BODY, "text/event-stream");
        let resp = app.oneshot(chat_post(chat_body(true))).await.unwrap();

        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "handler must run even though the cache holds an entry"
        );
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            &body[..],
            SSE_BODY.as_bytes(),
            "the cached envelope must never be replayed for a streaming request"
        );
    }
}
