use super::*;
use gateway_config::schema::{RoutingConfig, ServerConfig};

fn test_config() -> GatewayConfig {
    let mut providers = HashMap::new();
    providers.insert(
        "openai".to_string(),
        ProviderConfig {
            api_key: "test-key".to_string(),
            base_url: "https://api.openai.com/v1".to_string(),
            models: vec!["gpt-4".to_string(), "gpt-3.5-turbo".to_string()],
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
    providers.insert(
        "anthropic".to_string(),
        ProviderConfig {
            api_key: "test-key".to_string(),
            base_url: "https://api.anthropic.com".to_string(),
            models: vec!["claude-3-opus-20240229".to_string()],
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

    GatewayConfig {
        server: ServerConfig {
            host: "0.0.0.0".to_string(),
            port: 8080,
            workers: 4,
            tls: Default::default(),
            http2: Default::default(),
            http3: Default::default(),
            limits: Default::default(),
        },
        providers,
        routing: RoutingConfig {
            default_provider: "openai".to_string(),
            fallback_providers: vec!["anthropic".to_string()],
        },
        cache: Default::default(),
        telemetry: Default::default(),
        metering: Default::default(),
        auth: Default::default(),
        storage: Default::default(),
        usage_telemetry: Default::default(),
        events: Default::default(),
        mcp: Default::default(),
        governance: None,
        virtual_keys: Default::default(),
        audit: Default::default(),
        alerting: Default::default(),
    }
}

fn provider_config(models: &[&str]) -> ProviderConfig {
    ProviderConfig {
        api_key: "test-key".to_string(),
        base_url: "https://api.example.com/v1".to_string(),
        models: models.iter().map(|s| s.to_string()).collect(),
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
    }
}

#[test]
fn test_router_creation() {
    let config = test_config();
    let router = Router::new(&config);
    assert!(router.is_ok());
    let router = router.unwrap();
    assert_eq!(router.default_provider_name(), "openai");
}

#[test]
fn test_available_providers() {
    let config = test_config();
    let router = Router::new(&config).unwrap();
    let providers = router.available_providers();
    assert!(providers.contains(&"openai"));
    assert!(providers.contains(&"anthropic"));
}

#[test]
fn test_available_models() {
    let config = test_config();
    let router = Router::new(&config).unwrap();
    let models = router.available_models();
    assert!(models.contains(&"gpt-4".to_string()));
    assert!(models.contains(&"gpt-3.5-turbo".to_string()));
    assert!(models.contains(&"claude-3-opus-20240229".to_string()));
}

#[test]
fn test_is_model_supported() {
    let config = test_config();
    let router = Router::new(&config).unwrap();
    assert!(router.is_model_supported("gpt-4"));
    assert!(router.is_model_supported("claude-3-opus-20240229"));
    assert!(!router.is_model_supported("nonexistent-model"));
}

#[test]
fn test_invalid_default_provider() {
    let mut config = test_config();
    config.routing.default_provider = "nonexistent".to_string();
    let router = Router::new(&config);
    assert!(router.is_err());
}

#[test]
fn test_get_provider() {
    let config = test_config();
    let router = Router::new(&config).unwrap();
    assert!(router.get_provider("openai").is_some());
    assert!(router.get_provider("nonexistent").is_none());
}

#[tokio::test]
async fn test_resolve_provider_known_model_default() {
    let config = test_config();
    let router = Router::new(&config).unwrap();
    let request = ChatRequest {
        messages: vec![crate::types::Message {
            role: crate::types::Role::User,
            content: "Hello".to_string(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        model: "gpt-4".to_string(),
        max_tokens: None,
        temperature: None,
        stream: false,
        provider: None,
        tools: None,
        tool_calls: None,
        tool_choice: None,
    };
    let result = router.route(request).await;
    assert!(!matches!(result, Err(GatewayError::ProviderNotFound(_))));
}

#[tokio::test]
async fn test_resolve_provider_explicit_provider() {
    let config = test_config();
    let router = Router::new(&config).unwrap();
    let request = ChatRequest {
        messages: vec![crate::types::Message {
            role: crate::types::Role::User,
            content: "Hello".to_string(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        model: "claude-3-opus-20240229".to_string(),
        max_tokens: None,
        temperature: None,
        stream: false,
        provider: Some("anthropic".to_string()),
        tools: None,
        tool_calls: None,
        tool_choice: None,
    };
    let result = router.route(request).await;
    assert!(!matches!(result, Err(GatewayError::ProviderNotFound(_))));
}

#[tokio::test]
async fn test_resolve_provider_fallback_for_unsupported_model() {
    let config = test_config();
    let router = Router::new(&config).unwrap();
    let request = ChatRequest {
        messages: vec![crate::types::Message {
            role: crate::types::Role::User,
            content: "Hello".to_string(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        model: "claude-3-opus-20240229".to_string(),
        max_tokens: None,
        temperature: None,
        stream: false,
        provider: None,
        tools: None,
        tool_calls: None,
        tool_choice: None,
    };
    let result = router.route(request).await;
    assert!(!matches!(result, Err(GatewayError::ProviderNotFound(_))));
}

#[tokio::test]
async fn test_resolve_provider_unknown_model_no_fallback() {
    let config = test_config();
    let router = Router::new(&config).unwrap();
    let request = ChatRequest {
        messages: vec![crate::types::Message {
            role: crate::types::Role::User,
            content: "Hello".to_string(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        model: "nonexistent-model".to_string(),
        max_tokens: None,
        temperature: None,
        stream: false,
        provider: None,
        tools: None,
        tool_calls: None,
        tool_choice: None,
    };
    let result = router.route(request).await;
    match result {
        Err(GatewayError::ModelNotSupported { model, .. }) => {
            assert_eq!(model, "nonexistent-model");
        }
        other => panic!("Expected ModelNotSupported error, got: {:?}", other),
    }
}

// ── rebuild_with_dynamic ───────────────────────────────────────────

#[test]
fn test_rebuild_with_dynamic_empty_sets_matches_new() {
    let config = test_config();
    let dynamic = HashMap::new();
    let removed = HashSet::new();
    let router = Router::rebuild_with_dynamic(&config, &dynamic, &removed).unwrap();
    assert_eq!(router.default_provider_name(), "openai");
    assert!(router.available_providers().contains(&"openai"));
    assert!(router.available_providers().contains(&"anthropic"));
    assert!(router.is_model_supported("gpt-4"));
}

#[test]
fn test_rebuild_with_dynamic_overrides_static() {
    let mut config = test_config();
    let mut static_azure = provider_config(&["gpt-4o"]);
    static_azure.base_url = "https://static.example.com".to_string();
    config.providers.insert("azure".to_string(), static_azure);
    let mut dynamic = HashMap::new();
    let mut dynamic_azure = provider_config(&["gpt-4o"]);
    dynamic_azure.base_url = "https://dynamic.example.com".to_string();
    dynamic.insert("azure".to_string(), dynamic_azure);
    let removed = HashSet::new();
    let router = Router::rebuild_with_dynamic(&config, &dynamic, &removed).unwrap();
    // Dynamic entry wins: the rebuilt provider uses the dynamic config.
    assert_eq!(
        router.get_provider("azure").unwrap().base_url(),
        "https://dynamic.example.com"
    );
}

#[test]
fn test_rebuild_with_dynamic_removed_static_gone() {
    let mut config = test_config();
    // An unimplemented name may sit in static config as long as it is
    // removed before reconstruction — removal skips creation entirely.
    config
        .providers
        .insert("legacy".to_string(), provider_config(&["legacy-model"]));
    let dynamic = HashMap::new();
    let removed = HashSet::from(["legacy".to_string()]);
    let router = Router::rebuild_with_dynamic(&config, &dynamic, &removed).unwrap();
    assert!(!router.available_providers().contains(&"legacy"));
    assert!(router.get_provider("legacy").is_none());
    assert!(!router.is_model_supported("legacy-model"));
    // Untouched static providers remain
    assert!(router.available_providers().contains(&"openai"));
}

#[test]
fn test_rebuild_with_dynamic_brand_new_provider_present() {
    let config = test_config();
    let mut dynamic = HashMap::new();
    dynamic.insert("azure".to_string(), provider_config(&["gpt-4o"]));
    let removed = HashSet::new();
    let router = Router::rebuild_with_dynamic(&config, &dynamic, &removed).unwrap();
    assert!(router.available_providers().contains(&"azure"));
    assert!(router.get_provider("azure").is_some());
    assert!(router.is_model_supported("gpt-4o"));
}

#[test]
fn test_rebuild_with_dynamic_default_resolution_intact() {
    let config = test_config();
    // Dynamic set omits the default provider entirely
    let mut dynamic = HashMap::new();
    dynamic.insert("azure".to_string(), provider_config(&["gpt-4o"]));
    let removed = HashSet::new();
    let router = Router::rebuild_with_dynamic(&config, &dynamic, &removed).unwrap();
    assert_eq!(router.default_provider_name(), "openai");
    let request = ChatRequest {
        messages: vec![crate::types::Message {
            role: crate::types::Role::User,
            content: "Hello".to_string(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        model: "gpt-4".to_string(),
        max_tokens: None,
        temperature: None,
        stream: false,
        provider: None,
        tools: None,
        tool_calls: None,
        tool_choice: None,
    };
    // Default (openai) still resolves for its own model
    assert_eq!(router.resolve_provider(&request).unwrap(), "openai");
    // Fallback chain intact: claude model on default openai → anthropic
    let request = ChatRequest {
        model: "claude-3-opus-20240229".to_string(),
        provider: None,
        ..request
    };
    assert_eq!(router.resolve_provider(&request).unwrap(), "anthropic");
}

#[test]
fn test_rebuild_with_dynamic_removed_default_errors() {
    let config = test_config();
    let dynamic = HashMap::new();
    let removed = HashSet::from(["openai".to_string()]);
    let err = Router::rebuild_with_dynamic(&config, &dynamic, &removed)
        .err()
        .unwrap();
    assert!(matches!(&err, GatewayError::Configuration(msg) if msg.contains("openai")));
}

#[test]
fn test_rebuild_with_registry_round_trip() {
    let mut config = test_config();
    config
        .providers
        .insert("legacy".to_string(), provider_config(&["legacy-model"]));
    let registry = ProviderRegistry::new(&config.providers);
    // Runtime CRUD: remove a static provider, add a dynamic one
    registry.remove("legacy").unwrap();
    registry.add("azure", provider_config(&["gpt-4o"])).unwrap();
    let (dynamic, removed) = registry.rebuild_args();
    let router = Router::rebuild_with_dynamic(&config, &dynamic, &removed).unwrap();
    assert!(!router.available_providers().contains(&"legacy"));
    assert!(router.available_providers().contains(&"azure"));
    assert!(router.is_model_supported("gpt-4o"));
    // Default resolution intact
    assert_eq!(router.default_provider_name(), "openai");
}

// ── unimplemented providers are rejected ───────────────────────────

#[test]
fn test_router_rejects_google_stub() {
    let mut config = test_config();
    config
        .providers
        .insert("google".to_string(), provider_config(&["gemini-2.0-flash"]));
    let err = Router::new(&config).err().unwrap();
    assert!(
        matches!(&err, GatewayError::Configuration(msg)
            if msg.contains("google") && msg.contains("not implemented")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_router_rejects_unknown_provider_name() {
    let mut config = test_config();
    config
        .providers
        .insert("local-llama".to_string(), provider_config(&["llama3"]));
    let err = Router::new(&config).err().unwrap();
    assert!(
        matches!(&err, GatewayError::Configuration(msg)
            if msg.contains("local-llama") && msg.contains("not implemented")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn test_rebuild_rejects_unimplemented_dynamic_provider() {
    let config = test_config();
    let mut dynamic = HashMap::new();
    dynamic.insert("myproxy".to_string(), provider_config(&["my-model"]));
    let removed = HashSet::new();
    let err = Router::rebuild_with_dynamic(&config, &dynamic, &removed)
        .err()
        .unwrap();
    assert!(
        matches!(&err, GatewayError::Configuration(msg)
            if msg.contains("myproxy") && msg.contains("not implemented")),
        "unexpected error: {err:?}"
    );
}
