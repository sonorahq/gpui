#![doc = include_str!("../README.md")]

mod clock;
mod executor;
#[cfg(any(test, feature = "test-support"))]
mod test_clock;
#[cfg(any(test, feature = "test-support"))]
mod test_scheduler;
#[cfg(test)]
mod tests;

pub use clock::*;
pub use executor::*;
#[cfg(any(test, feature = "test-support"))]
pub use test_clock::*;
#[cfg(any(test, feature = "test-support"))]
pub use test_scheduler::*;

static TEST_SCHEDULER_CREATED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether this process has created a `TestScheduler`.
///
/// Test harnesses create one before the test body runs, and applications never
/// do. Code with no executor at hand, such as expensive data-structure invariant
/// checks, can use this to run only in test processes. Code that has an
/// executor should prefer [`BackgroundExecutor::is_test`], which is correct per
/// executor.
pub fn test_scheduler_created() -> bool {
    TEST_SCHEDULER_CREATED.load(std::sync::atomic::Ordering::Relaxed)
}

use async_task::Runnable;
use futures::channel::oneshot;
use std::{
    future::Future,
    panic::Location,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

/// When to poll a task on its local queue. The policy never changes its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalDispatch {
    /// Enqueue each poll as ordinary local work.
    Normal,
    /// Prefer idle time where supported. The timeout applies separately to each poll.
    WhenIdle {
        /// Maximum deferral before requesting an ordinary poll, if any.
        timeout: Option<Duration>,
    },
}

/// Task priority for background tasks.
///
/// Higher priority tasks are more likely to be scheduled before lower priority tasks,
/// but this is not a strict guarantee - the scheduler may interleave tasks of different
/// priorities to prevent starvation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Priority {
    /// Dedicated realtime audio work, not a queue priority.
    #[deprecated(
        since = "0.4.0",
        note = "use spawn_dedicated_with_priority(ThreadPriority::High, ...) instead"
    )]
    RealtimeAudio,
    /// High priority - use for tasks critical to user experience/responsiveness.
    High,
    /// Medium priority - suitable for most use cases.
    #[default]
    Medium,
    /// Low priority - use for background work that can be deprioritized.
    Low,
}

impl Priority {
    /// Returns the relative probability weight for this priority level.
    /// Used by schedulers to determine task selection probability.
    pub const fn weight(self) -> u32 {
        match self {
            Priority::High => 60,
            Priority::Medium => 30,
            Priority::Low => 10,
            #[allow(deprecated)]
            Priority::RealtimeAudio => 0,
        }
    }
}

/// OS scheduling policy for a dedicated thread, ignored by the test scheduler
/// and by platforms that don't support the requested policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ThreadPriority {
    /// Use the platform default.
    #[default]
    Normal,
    /// Request realtime scheduling for latency-sensitive audio processing.
    High,
    /// Prioritize work that directly affects input or rendering latency.
    UserInteractive,
    /// Run long-lived work that can yield to interactive tasks.
    Utility,
}

impl From<Priority> for ThreadPriority {
    fn from(priority: Priority) -> Self {
        match priority {
            #[allow(deprecated)]
            Priority::RealtimeAudio => Self::High,
            Priority::High => Self::UserInteractive,
            Priority::Medium => Self::Normal,
            Priority::Low => Self::Utility,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpawnTime(pub Instant);

/// Metadata attached to runnables for debugging and profiling.
#[derive(Clone, Debug)]
pub struct RunnableMeta {
    /// The source location where the task was spawned.
    pub location: &'static Location<'static>,
    /// The moment the task was spawned.
    pub spawned: SpawnTime,
}

impl RunnableMeta {
    #[track_caller]
    pub fn new_with_callers_location() -> Self {
        Self {
            location: core::panic::Location::caller(),
            spawned: SpawnTime(Instant::now()),
        }
    }
}

pub trait Scheduler: Send + Sync {
    /// Whether the current execution context is the scheduler's main thread.
    fn is_main_thread(&self) -> bool;

    /// Number of logical CPUs available for background work.
    fn num_cpus(&self) -> usize;

    /// Block until the given future completes or timeout occurs.
    ///
    /// Returns `true` if the future completed, `false` if it timed out.
    /// The future is passed as a pinned mutable reference so the caller
    /// retains ownership and can continue polling or return it on timeout.
    #[cfg(not(target_family = "wasm"))]
    fn block(
        &self,
        session_id: Option<SessionId>,
        future: Pin<&mut dyn Future<Output = ()>>,
        timeout: Option<Duration>,
    ) -> bool;

    /// Schedule a runnable on the local (session-pinned) queue for `session_id`.
    /// Runnables scheduled here run in order on the thread draining the session.
    /// Queues without idle scheduling can treat both policies as ordinary work.
    fn schedule_local(
        &self,
        session_id: SessionId,
        runnable: Runnable<RunnableMeta>,
        policy: LocalDispatch,
    );

    /// Remaining time in the current idle slice, if metered.
    fn idle_time_remaining(&self) -> Option<Duration> {
        None
    }

    /// Schedule a background task with the given priority.
    fn schedule_background_with_priority(
        &self,
        runnable: Runnable<RunnableMeta>,
        priority: Priority,
    );

    /// Enqueues synchronous work that may occupy a worker until it returns.
    /// Use a separate blocking pool where available. Single-threaded schedulers
    /// can explicitly delegate to [`Self::schedule_background`].
    fn schedule_blocking(&self, runnable: Runnable<RunnableMeta>);

    /// Spawn a closure on a dedicated realtime thread for audio processing.
    #[deprecated(since = "0.4.0", note = "use BackgroundExecutor::dedicated instead")]
    fn spawn_realtime(&self, f: Box<dyn FnOnce() + Send>) {
        self.spawn_dedicated_thread("realtime".into(), ThreadPriority::High, f);
    }

    /// Starts a dedicated session's run loop on a fresh thread without
    /// blocking the caller. Apply `priority` where supported.
    fn spawn_dedicated_thread(
        &self,
        name: String,
        priority: ThreadPriority,
        body: Box<dyn FnOnce() + Send>,
    );

    /// Schedule a background task with default (medium) priority.
    fn schedule_background(&self, runnable: Runnable<RunnableMeta>) {
        self.schedule_background_with_priority(runnable, Priority::default());
    }

    #[track_caller]
    fn timer(&self, timeout: Duration) -> Timer;
    fn clock(&self) -> Arc<dyn Clock>;

    /// Starts a session without waiting for its thread to initialize.
    /// Thread-backed schedulers delegate to [`DedicatedExecutor::start_thread`].
    fn start_dedicated_session(self: Arc<Self>, options: DedicatedOptions) -> DedicatedExecutor;

    #[cfg(any(test, feature = "test-support"))]
    fn as_test(&self) -> Option<&TestScheduler> {
        None
    }
}

impl dyn Scheduler {
    /// Without `test-support`, there is no `TestScheduler` to run on.
    pub(crate) fn is_test(&self) -> bool {
        cfg_select! {
            any(test, feature = "test-support") => self.as_test().is_some(),
            _ => false,
        }
    }
}

/// Options for dedicated work, set through [`DedicatedBuilder`].
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct DedicatedOptions {
    /// The name of the thread the work runs on. Without one, the thread is
    /// named after its session.
    pub name: Option<String>,
    /// The scheduling priority of the dedicated thread.
    pub priority: ThreadPriority,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SessionId(u16);

impl SessionId {
    pub fn new(id: u16) -> Self {
        SessionId(id)
    }
}

/// A delay registered when the timer is created, not when it is first polled.
pub struct Timer(Option<oneshot::Receiver<()>>);

impl Timer {
    #[track_caller]
    fn after(scheduler: &dyn Scheduler, duration: Duration) -> Self {
        if duration.is_zero() {
            return Self(None);
        }
        scheduler.timer(duration)
    }

    /// Creates a timer that completes when the sender signals or is dropped.
    pub fn new(rx: oneshot::Receiver<()>) -> Self {
        Self(Some(rx))
    }
}

impl Future for Timer {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<()> {
        let Some(receiver) = &mut self.0 else {
            return Poll::Ready(());
        };
        Pin::new(receiver).poll(cx).map(|_| ())
    }
}
