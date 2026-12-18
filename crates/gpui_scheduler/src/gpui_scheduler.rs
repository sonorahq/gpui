#![doc = include_str!("../README.md")]

mod clock;
mod executor;
mod test_scheduler;
#[cfg(test)]
mod tests;

pub use clock::*;
pub use executor::*;
pub use test_scheduler::*;

static TEST_SCHEDULER_CREATED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether this process has created a [`TestScheduler`].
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
    any::Any,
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
    /// Runnables scheduled here run in order on whichever thread drains the
    /// session — the main thread for ordinary sessions, or a dedicated OS
    /// thread for sessions created via `spawn_dedicated_thread`.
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
    #[deprecated(since = "0.4.0", note = "use spawn_dedicated_with instead")]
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

    /// Spawn a closure on a fresh session pinned to its own [`LocalExecutor`].
    ///
    /// `PlatformScheduler` runs the closure on a new OS thread (see
    /// [`spawn_dedicated_thread`]). `TestScheduler` runs it on the test
    /// scheduler's loop alongside everything else so determinism under
    /// `TestScheduler::many` is preserved.
    ///
    /// This is the dyn-safe entry point: the closure's output is type-erased
    /// as `Box<dyn Any + Send + Sync>` so the trait stays object-safe.
    /// Callers typically reach for the type-safe wrappers on
    /// [`LocalExecutor::spawn_dedicated`] and
    /// [`BackgroundExecutor::spawn_dedicated`], which compose this method
    /// with [`Task::downcast`] to recover the closure's concrete return type.
    fn spawn_dedicated(
        self: Arc<Self>,
        f: Box<
            dyn FnOnce(
                    LocalExecutor,
                )
                    -> Pin<Box<dyn Future<Output = Box<dyn Any + Send + Sync>> + 'static>>
                + Send
                + 'static,
        >,
    ) -> Task<Box<dyn Any + Send + Sync>>;

    /// Like [`spawn_dedicated`](Self::spawn_dedicated), with options such as
    /// the thread's name. Schedulers that create threads should override this
    /// and have `spawn_dedicated` call it with default options. The default
    /// ignores `options`.
    fn spawn_dedicated_with(
        self: Arc<Self>,
        options: DedicatedOptions,
        f: Box<
            dyn FnOnce(
                    LocalExecutor,
                )
                    -> Pin<Box<dyn Future<Output = Box<dyn Any + Send + Sync>> + 'static>>
                + Send
                + 'static,
        >,
    ) -> Task<Box<dyn Any + Send + Sync>> {
        let _ = options;
        self.spawn_dedicated(f)
    }

    fn as_test(&self) -> Option<&TestScheduler> {
        None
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

/// Spawn work on a fresh OS thread that's exclusive to the returned task and
/// anything spawned on the executor it provides. Blocking syscalls inside that
/// work don't disturb any other executor in the process.
///
/// `f` is called on the dedicated thread with a [`LocalExecutor`] pinned
/// to it. The future `f` returns may freely be `!Send`. The returned `Task`
/// resolves to that future's output: dropping it cancels the root, but
/// detached children keep running until they finish. The thread shuts down
/// once the executor and every task on it are gone.
///
/// This function never blocks: the returned task starts as an asynchronous
/// rendezvous that resolves to the root task's handle once the dedicated
/// thread has spawned it, and behaves like that handle from then on. That
/// makes it safe to call from threads that must not block, provided
/// [`Scheduler::spawn_dedicated_thread`] also returns without waiting.
///
/// The caller is responsible for supplying a `session_id` that's distinct from
/// every other live session on `scheduler`. Concrete schedulers typically wrap
/// this in an inherent method that allocates the id from their own counter.
pub fn spawn_dedicated_thread<F, Fut>(
    session_id: SessionId,
    scheduler: Arc<dyn Scheduler>,
    f: F,
) -> Task<Fut::Output>
where
    F: FnOnce(LocalExecutor) -> Fut + Send + 'static,
    Fut: Future + 'static,
    Fut::Output: Send + 'static,
{
    spawn_dedicated_thread_with(session_id, scheduler, DedicatedOptions::default(), f)
}

/// Like [`spawn_dedicated_thread`], with options such as the thread's name.
pub fn spawn_dedicated_thread_with<F, Fut>(
    session_id: SessionId,
    scheduler: Arc<dyn Scheduler>,
    options: DedicatedOptions,
    f: F,
) -> Task<Fut::Output>
where
    F: FnOnce(LocalExecutor) -> Fut + Send + 'static,
    Fut: Future + 'static,
    Fut::Output: Send + 'static,
{
    let (task, delivery) = Task::rendezvous();
    let DedicatedOptions { name, priority } = options;
    let thread_scheduler = scheduler.clone();
    let thread_body = move || {
        let (runnable_sender, runnable_receiver) = flume::unbounded::<Runnable<RunnableMeta>>();
        let dispatch = move |runnable: Runnable<RunnableMeta>| {
            let _ = runnable_sender.send(runnable);
        };
        let executor = LocalExecutor::new(session_id, scheduler, dispatch);
        let root_task = executor.spawn(f(executor.clone()));
        // If the caller already dropped or detached the rendezvous task,
        // delivery applies that disposition to the root task here.
        delivery.deliver(root_task);
        // After this drop, every strong reference to the runnable sender
        // lives inside a spawned task or a user-held executor clone. The
        // recv loop exits once all of those are gone.
        drop(executor);

        while let Ok(runnable) = runnable_receiver.recv() {
            runnable.run();
        }
    };
    let thread_name = name.unwrap_or_else(|| format!("spawn_dedicated session {session_id:?}"));
    thread_scheduler.spawn_dedicated_thread(thread_name, priority, Box::new(thread_body));
    task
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
