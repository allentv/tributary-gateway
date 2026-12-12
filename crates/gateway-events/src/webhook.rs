use std::collections::HashSet;
use std::time::Duration;

use crate::bus::EventBus;
use crate::subscription::Subscription;
use crate::types::EventType;

#[cfg(test)]
mod tests;

/// Header carrying the HMAC-SHA256 signature of the webhook request body:
/// `X-Gateway-Signature: sha256=<hex hmac-sha256 of body>`.
pub const SIGNATURE_HEADER: &str = "X-Gateway-Signature";

/// Base delay before the first retry (100ms, 200ms, 400ms, ...).
const BACKOFF_BASE_MS: u64 = 100;

/// Upper bound for the backoff exponent — caps the delay at
/// `100ms * 2^10` (~102s) and keeps `2u64.pow` from overflowing (it would
/// panic in debug builds at attempt >= 65).
const MAX_BACKOFF_EXPONENT: u32 = 10;

/// Configuration for a single webhook endpoint.
#[derive(Debug, Clone)]
pub struct WebhookTarget {
    /// Human-readable name for logging.
    pub name: String,
    /// The URL to POST events to.
    pub url: String,
    /// Event types to forward. Empty means all events (unfiltered subscription).
    pub events: HashSet<EventType>,
    /// Optional bearer token for Authorization header.
    pub auth_token: Option<String>,
    /// Max retry attempts after a failed delivery. The initial attempt always
    /// runs, so a delivery makes at most `1 + max_retries` HTTP requests.
    pub max_retries: u32,
    /// Optional HMAC-SHA256 signing secret. When set, every delivery carries
    /// an [`SIGNATURE_HEADER`] over the request body.
    pub signing_secret: Option<String>,
}

impl WebhookTarget {
    /// Builds a delivery target from a stored [`Subscription`]. An empty
    /// `events` list subscribes the target to every event type.
    pub fn from_subscription(sub: &Subscription) -> Self {
        Self {
            name: sub.name.clone(),
            url: sub.url.clone(),
            events: sub.events.iter().copied().collect(),
            auth_token: sub.auth_token.clone(),
            max_retries: sub.max_retries,
            signing_secret: None,
        }
    }
}

/// Computes the `X-Gateway-Signature` value for a request body:
/// `sha256=<hex-encoded HMAC-SHA256 of the body keyed by `secret>`.
pub fn sign_body(secret: &str, body: &str) -> String {
    use hmac::{Hmac, Mac};
    let mut mac = Hmac::<sha2::Sha256>::new_from_slice(secret.as_bytes()).expect("HMAC accepts keys of any length");
    mac.update(body.as_bytes());
    format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
}

/// Exponential backoff delay after `attempt` failed attempts:
/// 100ms, 200ms, 400ms, ...
///
/// The exponent is capped at [`MAX_BACKOFF_EXPONENT`] so the delay saturates
/// instead of overflowing for large attempt counts.
fn backoff_delay(attempt: u32) -> Duration {
    let exponent = attempt.saturating_sub(1).min(MAX_BACKOFF_EXPONENT);
    Duration::from_millis(BACKOFF_BASE_MS << exponent)
}

/// Delivers gateway events to external webhook endpoints via HTTP POST.
///
/// Each webhook target gets a subscription on the [`EventBus`] — filtered to
/// the target's event types, or unfiltered when the set is empty — and
/// forwards matching events as JSON to the configured URL.
pub struct WebhookDeliverer {
    client: reqwest::Client,
}

impl WebhookDeliverer {
    /// Creates a new deliverer with a shared HTTP client.
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .expect("failed to create HTTP client"),
        }
    }

    /// Starts a background task that delivers events to the given webhook
    /// target. Returns a handle that can be used to stop the task.
    ///
    /// The bus subscription is created synchronously, so an event published
    /// after this call returns is guaranteed to be seen by the task.
    pub fn start_delivery(&self, bus: &EventBus, target: WebhookTarget) -> tokio::task::JoinHandle<()> {
        let client = self.client.clone();
        let url = target.url.clone();
        let name = target.name.clone();
        let auth_token = target.auth_token.clone();
        let signing_secret = target.signing_secret.clone();
        let max_retries = target.max_retries;
        // Empty event set = no filter: consume every event on the bus.
        let filter = if target.events.is_empty() {
            None
        } else {
            Some(target.events)
        };

        let mut subscriber = bus.subscribe_matching(filter);

        tokio::spawn(async move {
            tracing::info!(webhook = %name, url = %url, "webhook delivery started");
            while let Some(event) = subscriber.recv().await {
                let payload = match serde_json::to_string(&event) {
                    Ok(p) => p,
                    Err(e) => {
                        tracing::error!(webhook = %name, error = %e, "failed to serialize event");
                        continue;
                    }
                };

                let mut attempt = 0;
                loop {
                    attempt += 1;
                    let mut req = client.post(&url).header("Content-Type", "application/json");
                    if let Some(token) = &auth_token {
                        req = req.bearer_auth(token);
                    }
                    if let Some(secret) = &signing_secret {
                        req = req.header(SIGNATURE_HEADER, sign_body(secret, &payload));
                    }
                    match req.body(payload.clone()).send().await {
                        Ok(resp) if resp.status().is_success() => {
                            tracing::debug!(webhook = %name, status = %resp.status(), "event delivered");
                            break;
                        }
                        Ok(resp) => {
                            tracing::warn!(
                                webhook = %name,
                                status = %resp.status(),
                                attempt,
                                "webhook delivery failed"
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                webhook = %name,
                                error = %e,
                                attempt,
                                "webhook delivery error"
                            );
                        }
                    }
                    // Initial attempt plus `max_retries` retries.
                    if attempt > max_retries {
                        tracing::error!(
                            webhook = %name,
                            attempts = attempt,
                            "webhook delivery gave up after max retries"
                        );
                        break;
                    }
                    tokio::time::sleep(backoff_delay(attempt)).await;
                }
            }
            tracing::info!(webhook = %name, "webhook delivery stopped");
        })
    }
}

impl Default for WebhookDeliverer {
    fn default() -> Self {
        Self::new()
    }
}
