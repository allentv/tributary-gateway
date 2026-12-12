use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

use super::{WebhookDeliverer, WebhookTarget, backoff_delay, sign_body};
use crate::bus::EventBus;
use crate::subscription::{CreateSubscriptionRequest, SubscriptionStore};
use crate::types::{EventType, GatewayEvent};

/// A captured HTTP request (headers as received, plus the body).
#[derive(Debug, Clone)]
struct ReceivedRequest {
    head: String,
    body: String,
}

impl ReceivedRequest {
    /// Case-insensitive header lookup.
    fn header(&self, name: &str) -> Option<String> {
        self.head.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case(name)
                .then(|| value.trim().to_string())
        })
    }
}

/// Start a tiny HTTP server that records every POST it receives.
/// `status` is the response status line (e.g. `"200 OK"`, `"500 Server Error"`).
/// Returns the bound address and a shared recorder.
async fn start_collector(status: &'static str) -> (SocketAddr, Arc<Mutex<Vec<ReceivedRequest>>>) {
    let received: Arc<Mutex<Vec<ReceivedRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let received_clone = received.clone();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let received_clone = received_clone.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(stream);
                // Read request line + headers until blank line.
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).await.unwrap_or(0);
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    head.push_str(&line);
                }
                // Extract Content-Length.
                let content_length: usize = head
                    .lines()
                    .find(|l| l.to_lowercase().starts_with("content-length:"))
                    .and_then(|l| l.split(':').nth(1))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0);
                // Read body.
                let mut body = vec![0u8; content_length];
                if content_length > 0 {
                    let _ = reader.read_exact(&mut body).await;
                }
                received_clone.lock().await.push(ReceivedRequest {
                    head,
                    body: String::from_utf8_lossy(&body).to_string(),
                });
                // Reply with the configured status.
                let mut stream = reader.into_inner();
                let response = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                let _ = stream.write_all(response.as_bytes()).await;
            });
        }
    });

    (addr, received)
}

async fn delivered_bodies(received: &Arc<Mutex<Vec<ReceivedRequest>>>) -> Vec<String> {
    received
        .lock()
        .await
        .iter()
        .map(|r| r.body.clone())
        .collect()
}

#[tokio::test]
async fn webhook_delivers_matching_event() {
    let (addr, received) = start_collector("200 OK").await;

    let bus = EventBus::new(16);
    let deliverer = WebhookDeliverer::new();

    deliverer.start_delivery(
        &bus,
        WebhookTarget {
            name: "test-wh".into(),
            url: format!("http://{addr}/webhook"),
            events: HashSet::from([EventType::CacheHit]),
            auth_token: None,
            max_retries: 1,
            signing_secret: None,
        },
    );

    // Publish a matching event.
    bus.publish(GatewayEvent::CacheHit {
        request_id: "r1".into(),
        key: "k".into(),
    });

    // Give the delivery task time to run.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let bodies = delivered_bodies(&received).await;
    assert_eq!(bodies.len(), 1, "should have received exactly one delivery");
    assert!(
        bodies[0].contains("CacheHit"),
        "body should contain event type"
    );
}

#[tokio::test]
async fn webhook_skips_non_matching_event() {
    let (addr, received) = start_collector("200 OK").await;

    let bus = EventBus::new(16);
    let deliverer = WebhookDeliverer::new();

    deliverer.start_delivery(
        &bus,
        WebhookTarget {
            name: "test-wh-filtered".into(),
            url: format!("http://{addr}/webhook"),
            events: HashSet::from([EventType::CacheHit]),
            auth_token: None,
            max_retries: 1,
            signing_secret: None,
        },
    );

    // Publish a non-matching event.
    bus.publish(GatewayEvent::CacheMiss {
        request_id: "r1".into(),
        key: "k".into(),
    });

    tokio::time::sleep(Duration::from_millis(200)).await;

    let bodies = delivered_bodies(&received).await;
    assert_eq!(bodies.len(), 0, "should not receive non-matching events");
}

#[tokio::test]
async fn webhook_empty_event_set_subscribes_unfiltered() {
    let (addr, received) = start_collector("200 OK").await;

    let bus = EventBus::new(16);
    let deliverer = WebhookDeliverer::new();

    deliverer.start_delivery(
        &bus,
        WebhookTarget {
            name: "test-wh-all".into(),
            url: format!("http://{addr}/webhook"),
            events: HashSet::new(), // empty = all events
            auth_token: None,
            max_retries: 0,
            signing_secret: None,
        },
    );

    bus.publish(GatewayEvent::ConfigReloaded {
        timestamp: chrono::Utc::now(),
    });
    bus.publish(GatewayEvent::CacheMiss {
        request_id: "r1".into(),
        key: "k".into(),
    });

    tokio::time::sleep(Duration::from_millis(300)).await;

    let bodies = delivered_bodies(&received).await;
    assert_eq!(
        bodies.len(),
        2,
        "unfiltered target should receive every event"
    );
    assert!(bodies[0].contains("ConfigReloaded"));
    assert!(bodies[1].contains("CacheMiss"));
}

#[tokio::test]
async fn webhook_retries_initial_attempt_plus_max_retries() {
    let (addr, received) = start_collector("500 Internal Server Error").await;

    let bus = EventBus::new(16);
    let deliverer = WebhookDeliverer::new();

    deliverer.start_delivery(
        &bus,
        WebhookTarget {
            name: "test-wh-retry".into(),
            url: format!("http://{addr}/webhook"),
            events: HashSet::from([EventType::CacheHit]),
            auth_token: None,
            max_retries: 2,
            signing_secret: None,
        },
    );

    bus.publish(GatewayEvent::CacheHit {
        request_id: "r1".into(),
        key: "k".into(),
    });

    // Attempts: t=0, +100ms, +200ms backoff → all done well within 2s.
    tokio::time::sleep(Duration::from_secs(2)).await;

    let count = received.lock().await.len();
    assert_eq!(
        count, 3,
        "should make 1 initial attempt + 2 retries against a failing sink"
    );
}

#[tokio::test]
async fn webhook_signs_delivery_with_hmac_header() {
    let (addr, received) = start_collector("200 OK").await;

    let bus = EventBus::new(16);
    let deliverer = WebhookDeliverer::new();

    deliverer.start_delivery(
        &bus,
        WebhookTarget {
            name: "test-wh-hmac".into(),
            url: format!("http://{addr}/webhook"),
            events: HashSet::from([EventType::CacheHit]),
            auth_token: None,
            max_retries: 1,
            signing_secret: Some("s3cr3t".into()),
        },
    );

    bus.publish(GatewayEvent::CacheHit {
        request_id: "r1".into(),
        key: "k".into(),
    });

    tokio::time::sleep(Duration::from_millis(200)).await;

    let requests = received.lock().await;
    assert_eq!(requests.len(), 1);
    let sig = requests[0]
        .header("X-Gateway-Signature")
        .expect("signature header should be sent");
    assert!(sig.starts_with("sha256="), "signature format: {sig}");
    assert_eq!(sig, sign_body("s3cr3t", &requests[0].body));
}

#[test]
fn sign_body_matches_known_hmac_vector() {
    // RFC 4231 test case 2.
    assert_eq!(
        sign_body("Jefe", "what do ya want for nothing?"),
        "sha256=5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );
}

#[test]
fn backoff_delay_caps_instead_of_overflowing() {
    assert_eq!(backoff_delay(1), Duration::from_millis(100));
    assert_eq!(backoff_delay(2), Duration::from_millis(200));
    assert_eq!(backoff_delay(3), Duration::from_millis(400));

    // The exponent saturates at MAX_BACKOFF_EXPONENT (10): no overflow panic
    // at the attempt counts that used to blow up `2u64.pow(attempt - 1)`.
    let capped = Duration::from_millis(100 << 10);
    assert_eq!(backoff_delay(11), capped);
    assert_eq!(backoff_delay(64), capped);
    assert_eq!(backoff_delay(65), capped);
    assert_eq!(backoff_delay(u32::MAX), capped);
}

#[tokio::test]
async fn subscription_created_then_event_then_delivery() {
    let (addr, received) = start_collector("200 OK").await;

    let bus = EventBus::new(16);
    let store = SubscriptionStore::new();

    // The same path POST /events/subscribe takes.
    let sub = store
        .create(CreateSubscriptionRequest {
            name: "store-wh".into(),
            url: format!("http://{addr}/webhook"),
            events: vec!["CacheHit".into()],
            auth_token: None,
            max_retries: 1,
        })
        .await;
    store.start_delivery(&bus, WebhookTarget::from_subscription(&sub));

    bus.publish(GatewayEvent::CacheHit {
        request_id: "r1".into(),
        key: "k".into(),
    });

    tokio::time::sleep(Duration::from_millis(200)).await;

    let bodies = delivered_bodies(&received).await;
    assert_eq!(bodies.len(), 1, "stored subscription should deliver");
    assert!(bodies[0].contains("CacheHit"));
}
