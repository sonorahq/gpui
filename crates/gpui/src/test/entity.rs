use crate::{App, Entity, EventEmitter, TestAppContext, TestBackgroundExecutorExt as _};
use futures::channel::oneshot;
use postage::prelude::{Sink as _, Stream as _};
use std::time::Duration;

/// Wait for events, notifications and state changes on an entity in a test.
pub trait TestEntityExt<T: 'static> {
    /// Subscribe now and resolve with the first event of this type.
    fn next_event<Event>(&self, cx: &mut TestAppContext) -> impl Future<Output = Event>
    where
        Event: Send + Clone + 'static,
        T: EventEmitter<Event>;

    /// Subscribe before advancing the test clock, then wait for the next notification.
    fn next_notification(
        &self,
        advance_clock_by: Duration,
        cx: &TestAppContext,
    ) -> impl Future<Output = ()>;

    /// Check the predicate on the first poll and after notifications or events of this type.
    fn condition<Evt>(
        &self,
        cx: &TestAppContext,
        predicate: impl FnMut(&T, &App) -> bool,
    ) -> impl Future<Output = ()>
    where
        Evt: 'static,
        T: EventEmitter<Evt>;
}

impl<T: 'static> TestEntityExt<T> for Entity<T> {
    fn next_event<Event>(&self, cx: &mut TestAppContext) -> impl Future<Output = Event>
    where
        Event: Send + Clone + 'static,
        T: EventEmitter<Event>,
    {
        let (tx, rx) = oneshot::channel();
        let mut tx = Some(tx);
        let subscription = self.update(cx, |_, cx| {
            cx.subscribe(self, move |_, _, event, _| {
                if let Some(tx) = tx.take() {
                    _ = tx.send(event.clone());
                }
            })
        });

        async move {
            let event = rx.await.expect("no event emitted");
            drop(subscription);
            event
        }
    }

    fn next_notification(
        &self,
        advance_clock_by: Duration,
        cx: &TestAppContext,
    ) -> impl Future<Output = ()> {
        let (mut tx, mut rx) = postage::mpsc::channel(1);
        let subscription = cx.update(|cx| {
            cx.observe(self, move |_, _| {
                tx.try_send(()).ok();
            })
        });

        cx.background_executor().advance_clock(advance_clock_by);

        async move {
            rx.recv()
                .await
                .expect("entity dropped while test was waiting for its next notification");
            drop(subscription);
        }
    }

    fn condition<Evt>(
        &self,
        cx: &TestAppContext,
        mut predicate: impl FnMut(&T, &App) -> bool,
    ) -> impl Future<Output = ()>
    where
        Evt: 'static,
        T: EventEmitter<Evt>,
    {
        let (tx, mut rx) = postage::mpsc::channel(1024);
        let subscriptions = cx.update(|cx| {
            (
                cx.observe(self, {
                    let mut tx = tx.clone();
                    move |_, _| {
                        tx.blocking_send(()).ok();
                    }
                }),
                cx.subscribe(self, {
                    let mut tx = tx;
                    move |_, _: &Evt, _| {
                        tx.blocking_send(()).ok();
                    }
                }),
            )
        });

        let app = cx.application_handle().clone();
        let handle = self.downgrade();

        async move {
            loop {
                if handle
                    .upgrade()
                    .expect("view dropped with pending condition")
                    .read_with(&app, &mut predicate)
                {
                    break;
                }

                rx.recv()
                    .await
                    .expect("view dropped with pending condition");
            }
            drop(subscriptions);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{EventEmitter, TestAppContext, prelude::*};
    use futures::FutureExt as _;
    use std::{pin::pin, time::Duration};

    #[gpui::test]
    fn entity_waits_subscribe_before_the_first_poll(cx: &mut TestAppContext) {
        struct Counter(u32);
        impl EventEmitter<u32> for Counter {}

        let counter = cx.new(|_| Counter(0));
        let mut writer = cx.clone();
        let notification = counter.next_notification(Duration::ZERO, cx);
        let mut condition = pin!(counter.condition::<u32>(cx, |counter, _| counter.0 == 2));
        assert!(condition.as_mut().now_or_never().is_none());
        counter.update(&mut writer, |counter, cx| {
            counter.0 = 1;
            cx.notify();
        });
        assert_eq!(notification.now_or_never(), Some(()));
        assert!(condition.as_mut().now_or_never().is_none());

        let mut reader = cx.clone();
        let event = counter.next_event::<u32>(&mut reader);
        counter.update(&mut writer, |counter, cx| {
            counter.0 = 2;
            cx.emit(2u32);
            cx.emit(3u32);
        });
        assert_eq!(event.now_or_never(), Some(2));
        assert_eq!(condition.now_or_never(), Some(()));
    }
}
