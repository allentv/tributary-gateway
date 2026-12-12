use axum::Json;
use axum::extract::Extension;
use axum::http::StatusCode;
use serde_json::{Value, json};
use std::sync::Arc;

use crate::AppState;

/// Credential style a readiness probe must use.
#[derive(Debug, PartialEq, Eq)]
enum ProbeAuth {
    Bearer,
    XApiKey,
}

/// A cheap liveness probe: where to GET and how to authenticate.
struct Probe {
    url: String,
    auth: ProbeAuth,
}

/// Build the liveness probe for a readiness target, or `None` when the
/// provider has no cheap endpoint to check (reported as unchecked).
fn probe_for(name: &str, base_url: &str) -> Option<Probe> {
    match name {
        "openai" => Some(Probe {
            url: format!("{}/models", base_url.trim_end_matches('/')),
            auth: ProbeAuth::Bearer,
        }),
        // Anthropic requires the /v1 prefix (normalized whether or not the
        // configured base includes it) and `x-api-key` instead of a bearer
        // token.
        "anthropic" => Some(Probe {
            url: gateway_core::providers::AnthropicProvider::endpoint_url(base_url, "models"),
            auth: ProbeAuth::XApiKey,
        }),
        // Azure's models endpoint needs an `api-version` this probe doesn't
        // carry; Vertex and Bedrock expose no models-list endpoint at all.
        // None of them can be cheaply probed — report as unchecked.
        _ => None,
    }
}

/// Readiness probe: check that every configured provider with a cheap
/// liveness endpoint is reachable.
///
/// Probes are provider-appropriate: OpenAI via `GET {base}/models` with a
/// bearer token, Anthropic via `GET {base}/v1/models` with `x-api-key`.
/// Providers with no cheap liveness endpoint (Azure, Vertex, Bedrock) are
/// reported as `unchecked` instead of failing the check.
///
/// Returns 200 OK when every probed provider responds, 503 Service
/// Unavailable otherwise.
#[cfg_attr(
    feature = "openapi",
    utoipa::path(
        get,
        path = "/ready",
        responses(
            (status = 200, description = "All providers ready", body = Value),
            (status = 503, description = "One or more providers unreachable", body = Value),
        ),
        tag = "health"
    )
)]
pub async fn readiness_check(Extension(state): Extension<Arc<AppState>>) -> (StatusCode, Json<Value>) {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let mut ready = Vec::new();
    let mut unreachable = Vec::new();
    let mut unchecked = Vec::new();

    // Clone targets out of the lock — probes await inside the loop.
    let targets = state
        .readiness_targets
        .read()
        .expect("readiness_targets lock poisoned")
        .clone();
    for (name, base_url, api_key) in &targets {
        let Some(probe) = probe_for(name, base_url) else {
            tracing::debug!(
                "Readiness probe for provider '{}' skipped: no cheap liveness endpoint",
                name
            );
            unchecked.push(name.clone());
            continue;
        };
        let mut req = client.get(&probe.url);
        if !api_key.is_empty() {
            req = match probe.auth {
                ProbeAuth::Bearer => req.bearer_auth(api_key),
                ProbeAuth::XApiKey => req.header("x-api-key", api_key),
            };
        }

        match req.send().await {
            Ok(resp) if resp.status().is_success() => ready.push(name.clone()),
            Ok(resp) => {
                tracing::warn!(
                    "Readiness probe for provider '{}' returned status {}",
                    name,
                    resp.status()
                );
                unreachable.push(name.clone());
            }
            Err(e) => {
                tracing::warn!("Readiness probe for provider '{}' failed: {}", name, e);
                unreachable.push(name.clone());
            }
        }
    }

    if unreachable.is_empty() {
        (
            StatusCode::OK,
            Json(json!({
                "status": "ready",
                "providers": ready,
                "unchecked": unchecked,
            })),
        )
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "not_ready",
                "providers": ready,
                "unreachable": unreachable,
                "unchecked": unchecked,
            })),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::extract::Extension;
    use axum::http::Request;
    use tower::ServiceExt;

    use crate::handlers::tests::{body_json, empty_router_state, state_with_readiness_targets};

    #[tokio::test]
    async fn test_readiness_no_targets_returns_ready() {
        let state = empty_router_state().await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 200);
    }

    #[tokio::test]
    async fn test_readiness_response_shape_ready() {
        let state = empty_router_state().await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        let body = body_json(resp).await;
        let obj = body.as_object().unwrap();
        assert!(obj.contains_key("status"));
        assert!(obj.contains_key("providers"));
    }

    #[tokio::test]
    async fn test_readiness_unreachable_provider_returns_503() {
        // Use a non-routable address to simulate unreachable provider
        let targets = vec![(
            "openai".to_string(),
            "http://192.0.2.1:1".to_string(),
            "test-key".to_string(),
        )];
        let state = state_with_readiness_targets(targets).await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 503);
    }

    #[tokio::test]
    async fn test_readiness_response_shape_not_ready() {
        let targets = vec![(
            "openai".to_string(),
            "http://192.0.2.1:1".to_string(),
            "test-key".to_string(),
        )];
        let state = state_with_readiness_targets(targets).await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        let body = body_json(resp).await;
        let obj = body.as_object().unwrap();
        assert!(obj.contains_key("status"));
        assert!(obj.contains_key("unreachable"));
    }

    #[tokio::test]
    async fn test_readiness_get_only() {
        let state = empty_router_state().await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .method("POST")
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 405);
    }

    #[tokio::test]
    async fn test_readiness_empty_api_key() {
        let targets = vec![(
            "openai".to_string(),
            "http://192.0.2.1:1".to_string(),
            String::new(),
        )];
        let state = state_with_readiness_targets(targets).await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        // Should still return 503 since the provider is unreachable
        assert_eq!(resp.status(), 503);
    }

    #[tokio::test]
    async fn test_readiness_multiple_unreachable() {
        let targets = vec![
            (
                "openai".to_string(),
                "http://192.0.2.1:1".to_string(),
                "key1".to_string(),
            ),
            (
                "anthropic".to_string(),
                "http://192.0.2.1:2".to_string(),
                "key2".to_string(),
            ),
        ];
        let state = state_with_readiness_targets(targets).await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 503);
        let body = body_json(resp).await;
        let unreachable = body.get("unreachable").unwrap().as_array().unwrap();
        assert_eq!(unreachable.len(), 2);
    }

    #[test]
    fn test_probe_for_anthropic_normalizes_v1_and_uses_x_api_key() {
        for base in [
            "https://api.anthropic.com",
            "https://api.anthropic.com/v1",
            "https://api.anthropic.com/",
            "https://api.anthropic.com/v1/",
        ] {
            let probe = probe_for("anthropic", base).expect("anthropic must be probeable");
            assert_eq!(probe.url, "https://api.anthropic.com/v1/models");
            assert_eq!(probe.auth, ProbeAuth::XApiKey);
        }
    }

    #[test]
    fn test_probe_for_openai_uses_bearer_on_models() {
        let probe = probe_for("openai", "https://api.openai.com/v1").unwrap();
        assert_eq!(probe.url, "https://api.openai.com/v1/models");
        assert_eq!(probe.auth, ProbeAuth::Bearer);
    }

    #[test]
    fn test_probe_for_unprobeable_providers_is_none() {
        for name in ["azure", "vertex", "bedrock"] {
            assert!(
                probe_for(name, "https://example.com").is_none(),
                "{name} should be reported unchecked, not probed"
            );
        }
    }

    #[tokio::test]
    async fn test_readiness_unchecked_provider_does_not_fail() {
        // Vertex has no cheap liveness endpoint — an unreachable base_url
        // must not fail the readiness check.
        let targets = vec![(
            "vertex".to_string(),
            "http://192.0.2.1:1".to_string(),
            "test-key".to_string(),
        )];
        let state = state_with_readiness_targets(targets).await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 200);
        let body = body_json(resp).await;
        assert_eq!(body.get("status").unwrap(), "ready");
        let unchecked = body.get("unchecked").unwrap().as_array().unwrap();
        assert_eq!(unchecked.len(), 1);
        assert_eq!(unchecked[0], "vertex");
    }

    #[tokio::test]
    async fn test_readiness_anthropic_probe_hits_v1_models_with_x_api_key() {
        use axum::http::HeaderMap;

        let seen: Arc<std::sync::Mutex<Option<(String, HeaderMap)>>> = Arc::new(std::sync::Mutex::new(None));
        let recorder = seen.clone();
        let probe_app = Router::new().route(
            "/v1/models",
            axum::routing::get(move |req: axum::extract::Request| {
                let recorder = recorder.clone();
                async move {
                    *recorder.lock().unwrap() = Some((req.uri().path().to_string(), req.headers().clone()));
                    StatusCode::OK
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, probe_app).await.unwrap();
        });

        // Base URL deliberately omits /v1 — the probe must add it.
        let targets = vec![(
            "anthropic".to_string(),
            format!("http://{addr}"),
            "probe-key".to_string(),
        )];
        let state = state_with_readiness_targets(targets).await;
        let app = Router::new()
            .route("/ready", axum::routing::get(readiness_check))
            .layer(Extension(state));

        let req = Request::builder()
            .uri("/ready")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), 200);
        let body = body_json(resp).await;
        assert_eq!(body.get("status").unwrap(), "ready");
        assert_eq!(body.get("providers").unwrap()[0], "anthropic");

        let (path, headers) = seen
            .lock()
            .unwrap()
            .clone()
            .expect("probe request must reach the provider");
        assert_eq!(path, "/v1/models");
        assert_eq!(headers["x-api-key"].to_str().unwrap(), "probe-key");
        assert!(headers.get("authorization").is_none());
    }
}
