use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::bus::EventBus;
use crate::types::EventType;
use crate::webhook::{WebhookDeliverer, WebhookTarget};

#[cfg(test)]
mod tests;

/// A webhook subscription that delivers events to an external URL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Subscription {
    /// Unique subscription identifier.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Target URL for POST delivery.
    pub url: String,
    /// Event types to forward. Empty means all events.
    pub events: Vec<EventType>,
    /// Optional bearer token for Authorization header.
    pub auth_token: Option<String>,
    /// Max retry attempts on delivery failure.
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
}

fn default_max_retries() -> u32 {
    3
}

/// Request body for creating a webhook subscription.
#[derive(Debug, Deserialize)]
pub struct CreateSubscriptionRequest {
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub events: Vec<String>,
    pub auth_token: Option<String>,
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
}

/// In-memory store for webhook subscriptions.
///
/// Known limitation (tracked): subscriptions are process-local. Config-seeded
/// subscriptions are re-created on every startup, but subscriptions created at
/// runtime via the API are lost on restart — the store stays in-memory until
/// persistent storage for them lands.
pub struct SubscriptionStore {
    subscriptions: RwLock<HashMap<String, Subscription>>,
    /// Shared deliverer used to POST events for targets in this store.
    deliverer: WebhookDeliverer,
}

impl SubscriptionStore {
    pub fn new() -> Self {
        Self {
            subscriptions: RwLock::new(HashMap::new()),
            deliverer: WebhookDeliverer::new(),
        }
    }

    /// Starts background delivery of matching events to `target`'s URL.
    ///
    /// The store owns the [`WebhookDeliverer`] so handlers and startup wiring
    /// can start delivery without threading a deliverer through app state.
    /// The bus subscription is created before this call returns.
    pub fn start_delivery(&self, bus: &EventBus, target: WebhookTarget) -> tokio::task::JoinHandle<()> {
        self.deliverer.start_delivery(bus, target)
    }

    /// Creates a new subscription and returns its ID.
    pub async fn create(&self, req: CreateSubscriptionRequest) -> Subscription {
        let id = uuid::Uuid::new_v4().to_string();
        let events: Vec<EventType> = req
            .events
            .iter()
            .filter_map(|e| serde_json::from_str(&format!("\"{e}\"")).ok())
            .collect();

        let sub = Subscription {
            id: id.clone(),
            name: req.name,
            url: req.url,
            events,
            auth_token: req.auth_token,
            max_retries: req.max_retries,
        };

        self.subscriptions
            .write()
            .await
            .insert(id.clone(), sub.clone());

        sub
    }

    /// Returns a subscription by ID.
    pub async fn get(&self, id: &str) -> Option<Subscription> {
        self.subscriptions.read().await.get(id).cloned()
    }

    /// Lists all subscriptions.
    pub async fn list(&self) -> Vec<Subscription> {
        self.subscriptions.read().await.values().cloned().collect()
    }

    /// Deletes a subscription by ID. Returns true if it existed.
    pub async fn delete(&self, id: &str) -> bool {
        self.subscriptions.write().await.remove(id).is_some()
    }

    /// Returns the number of active subscriptions.
    pub async fn count(&self) -> usize {
        self.subscriptions.read().await.len()
    }
}

impl Default for SubscriptionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SubscriptionStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubscriptionStore").finish_non_exhaustive()
    }
}
