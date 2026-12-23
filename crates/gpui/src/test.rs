//! Test support for GPUI.
//!
//! GPUI provides first-class support for testing, which includes a macro to run test that rely on having a context,
//! and a test implementation of the `ForegroundExecutor` and `BackgroundExecutor` which ensure that your tests run
//! deterministically even in the face of arbitrary parallelism.
//!
//! The output of the `gpui::test` macro is understood by other rust test runners, so you can use it with `cargo test`
//! or `cargo-nextest`, or another runner of your choice.
//!
//! To test collaborative interfaces, request a separate context for each participant.
//!
//! ## Example
//!
//! ```
//! use gpui;
//!
//! #[gpui::test]
//! async fn test_example(cx: &TestAppContext) {
//!   assert!(true)
//! }
//!
//! #[gpui::test]
//! async fn test_collaboration_example(cx_a: &TestAppContext, cx_b: &TestAppContext) {
//!   assert!(true)
//! }
//! ```
mod entity;
mod executor;

pub use entity::TestEntityExt;
pub use executor::TestBackgroundExecutorExt;
#[cfg(not(target_family = "wasm"))]
pub use executor::TestForegroundExecutorExt;
#[cfg(not(target_family = "wasm"))]
pub(crate) use executor::wait_for;

use crate::{Entity, Subscription, TestAppContext, calculate_seeds};
use futures::StreamExt as _;
use gpui_scheduler::{TestRuntime, TestSchedulerConfig};
use proptest::prelude::{Just, Strategy, any};
use std::{
    panic::{self, RefUnwindSafe, UnwindSafe},
    pin::Pin,
};

pub(crate) fn default_seed() -> u64 {
    crate::seeds::env_seed().unwrap_or(0)
}

pub(crate) fn new_runtime(seed: u64) -> TestRuntime {
    TestRuntime::new(TestSchedulerConfig::with_seed(seed))
}

/// Strategy injected into `#[gpui::property_test]` tests to control the seed
/// given to the scheduler. Doesn't shrink, since all scheduler seeds are
/// equivalent in complexity. If `$SEED` is set, it always uses that value.
///
/// Note: this function is not intended to be used directly. Rather, it is
/// public so that it can be used from the `property_test` macro.
pub fn seed_strategy() -> impl Strategy<Value = u64> {
    match crate::seeds::env_seed() {
        Some(seed) => Just(seed).boxed(),
        None => any::<u64>().no_shrink().boxed(),
    }
}

/// Applies a fixed RNG seed to a proptest config so that case generation
/// is deterministic. Uses `$SEED` if set, otherwise defaults to `0`.
/// This bridges the GPUI `SEED` env var to proptest's RNG seed, so that
/// a single variable controls both the scheduler seed and case generation.
///
/// Note: this function is not intended to be used directly. Rather, it is
/// public so that it can be used from the `property_test` macro.
pub fn apply_seed_to_proptest_config(
    mut config: proptest::test_runner::Config,
) -> proptest::test_runner::Config {
    config.rng_seed = proptest::test_runner::RngSeed::Fixed(default_seed());
    config
}

/// Installs `env_logger` so that a failing test's output includes what it
/// logged. `RUST_LOG` sets the filter; without it only errors are logged. Does
/// nothing if the test process already has a logger.
fn init_logger() {
    env_logger::builder().is_test(true).try_init().ok();
}

/// Similar to [`run_test`], but only runs the callback once, allowing
/// [`FnOnce`] callbacks. This is intended for use with the
/// `gpui::property_test` macro and generally should not be used directly.
///
/// Doesn't support many features of [`run_test`], since these are provided by
/// proptest. As there, the callback must call [`TestRuntime::finish`].
pub fn run_test_once<R>(seed: u64, test_fn: Box<dyn UnwindSafe + FnOnce(TestRuntime) -> R>) -> R {
    init_logger();
    let result = panic::catch_unwind(|| test_fn(new_runtime(seed)));

    match result {
        Ok(r) => r,
        Err(e) => panic::resume_unwind(e),
    }
}

/// Run the given test function with the configured parameters.
/// This is intended for use with the `gpui::test` macro
/// and generally should not be used directly.
///
/// The callback owns the runtime. It must call [`TestRuntime::finish`] once its
/// apps have shut down, to cancel pending tasks and detect nondeterminism.
pub fn run_test(
    num_iterations: usize,
    explicit_seeds: &[u64],
    max_retries: usize,
    test_fn: &mut (dyn RefUnwindSafe + Fn(TestRuntime, u64)),
    on_fail_fn: Option<fn()>,
) {
    init_logger();
    let (seeds, is_multiple_runs) = calculate_seeds(num_iterations as u64, explicit_seeds);

    for seed in seeds {
        let mut attempt = 0;
        loop {
            if is_multiple_runs {
                eprintln!("seed = {seed}");
            }
            let result = panic::catch_unwind(|| test_fn(new_runtime(seed), seed));

            match result {
                Ok(_) => break,
                Err(error) => {
                    if attempt < max_retries {
                        println!("attempt {} failed, retrying", attempt);
                        attempt += 1;
                        // The panic payload might itself trigger an unwind on drop:
                        // https://doc.rust-lang.org/std/panic/fn.catch_unwind.html#notes
                        std::mem::forget(error);
                    } else {
                        if is_multiple_runs {
                            eprintln!("failing seed: {seed}");
                            eprintln!(
                                "You can rerun from this seed by setting the environmental variable SEED to {seed}"
                            );
                        }
                        if let Some(on_fail_fn) = on_fail_fn {
                            on_fail_fn()
                        }
                        panic::resume_unwind(error);
                    }
                }
            }
        }
    }
}

/// A test stream that unsubscribes from its source when dropped.
pub struct Observation<T> {
    rx: Pin<Box<async_channel::Receiver<T>>>,
    _subscription: Subscription,
}

impl<T> Observation<T> {
    pub(crate) fn new(rx: async_channel::Receiver<T>, subscription: Subscription) -> Self {
        Self {
            rx: Box::pin(rx),
            _subscription: subscription,
        }
    }
}

impl<T: 'static> futures::Stream for Observation<T> {
    type Item = T;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.rx.poll_next_unpin(cx)
    }
}

impl<T: 'static> futures::stream::FusedStream for Observation<T> {
    fn is_terminated(&self) -> bool {
        self.rx.is_terminated()
    }
}

/// Observes entity notifications until the entity is released or the stream is dropped.
pub fn observe<T: 'static>(entity: &Entity<T>, cx: &mut TestAppContext) -> Observation<()> {
    let (tx, rx) = async_channel::unbounded();
    let subscription = cx.update(|cx| {
        cx.observe(entity, move |_, _| {
            let _ = tx.try_send(());
        })
    });
    Observation::new(rx, subscription)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::channel::oneshot;
    use std::{cell::RefCell, rc::Rc};

    #[test]
    fn failing_tests_reclaim_parked_tasks() {
        thread_local! {
            static WAKE: RefCell<Option<oneshot::Sender<()>>> = const { RefCell::new(None) };
            static RESOURCE: RefCell<std::rc::Weak<()>> = const { RefCell::new(std::rc::Weak::new()) };
        }

        // The task owns an executor, so only teardown can break the cycle.
        fn park_and_fail(runtime: TestRuntime) {
            let scheduler = runtime.scheduler();
            let (wake, woken) = oneshot::channel::<()>();
            let resource = Rc::new(());
            RESOURCE.set(Rc::downgrade(&resource));
            WAKE.set(Some(wake));
            let executor = scheduler.foreground();
            scheduler
                .foreground()
                .spawn(async move {
                    woken.await.ok();
                    drop((resource, executor));
                })
                .detach();
            scheduler.run();
            assert!(RESOURCE.with_borrow(|resource| resource.upgrade().is_some()));
            panic!("expected test failure");
        }

        let runs: [fn(); 2] = [
            || run_test(1, &[], 0, &mut |runtime, _| park_and_fail(runtime), None),
            || run_test_once(0, Box::new(park_and_fail)),
        ];
        for run in runs {
            panic::catch_unwind(run).unwrap_err();
            assert!(RESOURCE.with_borrow(|resource| resource.upgrade().is_none()));
            assert!(WAKE.take().unwrap().send(()).is_err());
        }
    }
}
