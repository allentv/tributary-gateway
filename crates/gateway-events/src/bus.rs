use std::collections::HashSet;

use tokio::sync::broadcast;

use crate::types::{EventType, GatewayEvent};

#[cfg(test)]
mod tests;

/// In-process event bus backed by a tokio broadcast channel.
///
/// All events are [`GatewayEvent`] values. Subscribers receive every published
/// event (fan-out). Slow subscribers will lag and eventually receive a
/// [`broadcast::error::RecvError::Lagged`] — callers should handle this.
#[derive(Debug, Clone)]
pub struct EventBus {
    sender: broadcast::Sender<GatewayEvent>,
}

impl EventBus {
    /// Creates a new event bus with the given channel capacity.
    pub fn new(capacity: usize) -> Self {
        let (sender, _) = broadcast::channel(capacity);
        Self { sender }
    }

    /// Publishes an event to all current subscribers.
    ///
    /// If there are no active subscribers the event is silently dropped and a
    /// warning is logged.
    pub fn publish(&self, event: GatewayEvent) {
        tracing::debug!(event_type = ?event.event_type(), "publishing event");
        if self.sender.receiver_count() == 0 {
            tracing::warn!(event_type = ?event.event_type(), "no subscribers, event dropped");
            return;
        }
        // Ignore send errors (receivers lagged or all dropped).
        let _ = self.sender.send(event);
    }

    /// Returns a new receiver that will see every event published after this
    /// call.
    pub fn subscribe(&self) -> broadcast::Receiver<GatewayEvent> {
        tracing::trace!(subscribers = self.subscriber_count() + 1, "new subscriber");
        self.sender.subscribe()
    }

    /// Returns a [`FilteredSubscriber`] that only yields events matching the
    /// given set of [`EventType`]s. Unmatched events are silently skipped.
    pub fn subscribe_filtered(&self, event_types: HashSet<EventType>) -> FilteredSubscriber {
        self.subscribe_matching(Some(event_types))
    }

    /// Returns a [`FilteredSubscriber`] over every event when `filter` is
    /// `None`, or only events whose type is in the set otherwise.
    pub fn subscribe_matching(&self, filter: Option<HashSet<EventType>>) -> FilteredSubscriber {
        tracing::trace!(
            subscribers = self.subscriber_count() + 1,
            ?filter,
            "new filtered subscriber"
        );
        FilteredSubscriber {
            rx: self.sender.subscribe(),
            event_types: filter,
        }
    }

    /// Returns the number of active subscribers.
    pub fn subscriber_count(&self) -> usize {
        self.sender.receiver_count()
    }
}

/// A subscriber that yields events matching a set of [`EventType`]s, or every
/// event when created with a `None` filter.
///
/// Created by [`EventBus::subscribe_filtered`] / [`EventBus::subscribe_matching`].
/// Events not matching the filter are silently consumed and dropped.
pub struct FilteredSubscriber {
    rx: broadcast::Receiver<GatewayEvent>,
    /// `None` yields every event; `Some(set)` yields only matching events.
    event_types: Option<HashSet<EventType>>,
}

impl FilteredSubscriber {
    /// Waits for the next event matching the filter set.
    ///
    /// Returns `None` only when the underlying broadcast channel is closed.
    pub async fn recv(&mut self) -> Option<GatewayEvent> {
        loop {
            match self.rx.recv().await {
                Ok(event)
                    if self
                        .event_types
                        .as_ref()
                        .is_none_or(|types| types.contains(&event.event_type())) =>
                {
                    return Some(event);
                }
                Ok(_) => continue, // unmatched event — skip
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    tracing::warn!(skipped = n, "filtered subscriber lagged");
                    continue;
                }
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    }
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new(256)
    }
}
