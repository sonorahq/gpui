use crate::{
    DedicatedOptions, Instant, LocalDispatch, Priority, RunnableMeta, Scheduler, SessionId,
    SystemTime, ThreadPriority, Timer,
};
use async_task::{Runnable, WeakWaker};
use indexmap::IndexMap;
use std::{
    future::Future,
    marker::PhantomData,
    mem::{self, ManuallyDrop},
    panic::Location,
    pin::Pin,
    rc::Rc,
    sync::Arc,
    task::{Context, Poll},
    thread::{self, ThreadId},
    time::Duration,
};

type LocalDestination = dyn Fn(Runnable<RunnableMeta>, LocalDispatch) + Send + Sync;

/// A `!Send` executor pinned to a single session. Tasks spawned on it run in
/// order on whichever thread drains the dispatch destination supplied at
/// construction time — typically the main thread for the default session, or
/// a dedicated OS thread for sessions created by [`DedicatedExecutor::start_thread`].
#[derive(Clone)]
pub struct LocalExecutor {
    session_id: SessionId,
    scheduler: Arc<dyn Scheduler>,
    // Spawned tasks' schedule callbacks each hold an `Arc` clone of this
    // closure, so the destination it captures stays alive as long as work
    // could still land on it.
    dispatch: Arc<LocalDestination>,
    not_send: PhantomData<Rc<()>>,
}

impl LocalExecutor {
    /// Routes local tasks through the scheduler's queue for an existing session.
    ///
    /// Panics if `scheduler` is a `TestScheduler` that was created on another
    /// thread, because it couldn't run or drop the tasks.
    #[track_caller]
    pub fn for_session(scheduler: Arc<dyn Scheduler>, session_id: SessionId) -> Self {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(test) = scheduler.as_test() {
            test.assert_can_create_local_executor();
        }
        let weak = Arc::downgrade(&scheduler);
        let thread = thread::current().id();
        Self {
            session_id,
            scheduler,
            dispatch: Arc::new(move |runnable, policy| match weak.upgrade() {
                Some(scheduler) => scheduler.schedule_local(session_id, runnable, policy),
                None => discard_local(runnable, thread),
            }),
            not_send: PhantomData,
        }
    }

    /// Constructs a local executor that runs spawned tasks by sending their
    /// runnables through `dispatch`. The `scheduler` is retained for access to
    /// clocks, timers, and other scheduler-level services.
    ///
    /// Prefer [`Self::for_session`] unless the destination is custom, such as
    /// the channel of a dedicated thread.
    pub fn new(
        session_id: SessionId,
        scheduler: Arc<dyn Scheduler>,
        dispatch: impl Fn(Runnable<RunnableMeta>) + Send + Sync + 'static,
    ) -> Self {
        Self {
            session_id,
            scheduler,
            dispatch: Arc::new(move |runnable, _policy| dispatch(runnable)),
            not_send: PhantomData,
        }
    }

    /// Creates a thread-safe handle that submits `Send` futures to this executor's dispatch destination.
    pub fn to_send(&self) -> SendLocalExecutor {
        SendLocalExecutor {
            _scheduler: self.scheduler.clone(),
            dispatch: self.dispatch.clone(),
        }
    }

    pub fn session_id(&self) -> SessionId {
        self.session_id
    }

    pub fn scheduler(&self) -> &Arc<dyn Scheduler> {
        &self.scheduler
    }

    /// Whether this executor runs on a `TestScheduler`.
    pub fn is_test(&self) -> bool {
        self.scheduler.is_test()
    }

    #[track_caller]
    pub fn spawn<F>(&self, future: F) -> Task<F::Output>
    where
        F: Future + 'static,
        F::Output: 'static,
    {
        let dispatch = self.dispatch.clone();
        self.spawn_with_dispatch(future, move |runnable| {
            dispatch(runnable, LocalDispatch::Normal)
        })
    }

    /// Request idle polls on this executor's queue. Custom destinations created
    /// with [`Self::new`] deliver them as ordinary local work.
    #[track_caller]
    pub fn spawn_when_idle<F>(&self, timeout: Option<Duration>, future: F) -> Task<F::Output>
    where
        F: Future + 'static,
        F::Output: 'static,
    {
        let dispatch = self.dispatch.clone();
        self.spawn_with_dispatch(future, move |runnable| {
            dispatch(runnable, LocalDispatch::WhenIdle { timeout })
        })
    }

    /// Like [`Self::spawn`], but routes the task's runnables through the
    /// given dispatch destination instead of this executor's own. The
    /// destination must deliver runnables to this executor's thread: the
    /// future is polled and dropped on the spawning thread.
    #[track_caller]
    pub fn spawn_with_dispatch<F>(
        &self,
        future: F,
        dispatch: impl Fn(Runnable<RunnableMeta>) + Send + Sync + 'static,
    ) -> Task<F::Output>
    where
        F: Future + 'static,
        F::Output: 'static,
    {
        let metadata = RunnableMeta::new_with_callers_location();
        let future = thread_bound(future, metadata.location);
        // SAFETY: The future checks thread affinity at poll and drop. The
        // schedule closure and metadata are Send + Sync, all values are
        // 'static, and the task handle is Send only for Send outputs.
        let (runnable, task) = unsafe {
            async_task::Builder::new()
                .metadata(metadata)
                .spawn_unchecked(move |_| future, dispatch)
        };
        runnable.schedule();
        Task(TaskState::Spawned(task))
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn block_on<Fut: Future>(&self, future: Fut) -> Fut::Output {
        use std::cell::Cell;

        let output = Cell::new(None);
        let future = async {
            output.set(Some(future.await));
        };
        let mut future = std::pin::pin!(future);

        self.scheduler
            .block(Some(self.session_id), future.as_mut(), None);

        output.take().expect("block_on future did not complete")
    }

    /// Block until the future completes or timeout occurs.
    /// Returns Ok(output) if completed, Err(future) if timed out.
    #[cfg(not(target_family = "wasm"))]
    pub fn block_with_timeout<Fut: Future>(
        &self,
        timeout: Duration,
        future: Fut,
    ) -> Result<Fut::Output, impl Future<Output = Fut::Output> + use<Fut>> {
        use std::cell::Cell;

        let output = Cell::new(None);
        let mut future = Box::pin(future);

        {
            let future_ref = &mut future;
            let wrapper = async {
                output.set(Some(future_ref.await));
            };
            let mut wrapper = std::pin::pin!(wrapper);

            self.scheduler
                .block(Some(self.session_id), wrapper.as_mut(), Some(timeout));
        }

        match output.take() {
            Some(value) => Ok(value),
            None => Err(future),
        }
    }

    /// Starts a timer now. A zero duration is immediately ready.
    #[track_caller]
    pub fn timer(&self, duration: Duration) -> Timer {
        Timer::after(self.scheduler.as_ref(), duration)
    }

    pub fn now(&self) -> Instant {
        self.scheduler.clock().now()
    }

    /// Spawn a closure on a fresh session pinned to its own [`LocalExecutor`].
    /// The closure runs on a new OS thread under `PlatformScheduler`, or on
    /// the test scheduler's loop under `TestScheduler`.
    ///
    /// The returned `Task` represents the dedicated work: dropping it cancels
    /// the dedicated closure, `.await`ing it yields the closure's return
    /// value, `.detach()`ing it lets the dedicated work run independently of
    /// the caller.
    #[track_caller]
    pub fn spawn_dedicated<F, Fut>(&self, f: F) -> Task<Fut::Output>
    where
        F: FnOnce(LocalExecutor) -> Fut + Send + 'static,
        Fut: Future + 'static,
        Fut::Output: Send + 'static,
    {
        self.dedicated().spawn(f)
    }

    /// Returns a builder for dedicated work, which can name the thread it runs on.
    pub fn dedicated(&self) -> DedicatedBuilder {
        DedicatedBuilder::new(self.scheduler.clone())
    }
}

/// Submits `Send` futures from any thread to a [`LocalExecutor`]'s dispatch destination.
///
/// Retains the scheduler and dispatch destination independently of the original executor.
#[derive(Clone)]
pub struct SendLocalExecutor {
    _scheduler: Arc<dyn Scheduler>,
    dispatch: Arc<LocalDestination>,
}

impl SendLocalExecutor {
    /// Spawns a future whose polls run on the original executor's dispatch thread.
    #[track_caller]
    pub fn spawn<F>(&self, future: F) -> Task<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let dispatch = self.dispatch.clone();
        let location = Location::caller();
        let (runnable, task) = async_task::Builder::new()
            .metadata(RunnableMeta {
                location,
                spawned: crate::SpawnTime(Instant::now()),
            })
            .spawn(
                move |_| future,
                move |runnable| dispatch(runnable, LocalDispatch::Normal),
            );
        runnable.schedule();
        Task(TaskState::Spawned(task))
    }
}

/// Configures dedicated work before spawning it, like [`std::thread::Builder`].
///
/// Returned by [`LocalExecutor::dedicated`] and [`BackgroundExecutor::dedicated`].
/// [`spawn`](Self::spawn) behaves like `spawn_dedicated` on those executors.
#[must_use = "dedicated work only starts when `spawn` or `executor` is called"]
pub struct DedicatedBuilder {
    scheduler: Arc<dyn Scheduler>,
    options: DedicatedOptions,
}

impl DedicatedBuilder {
    fn new(scheduler: Arc<dyn Scheduler>) -> Self {
        Self {
            scheduler,
            options: DedicatedOptions::default(),
        }
    }

    /// Names the thread the work runs on, as shown in debuggers, profilers and
    /// crash reports. Schedulers that don't create a thread, such as
    /// `TestScheduler`, ignore the name.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.options.name = Some(name.into());
        self
    }

    /// Sets the scheduling priority of the dedicated thread.
    ///
    /// Prefer [`ThreadPriority`]. For compatibility, [`Priority::High`] and
    /// [`Priority::Low`] map to [`ThreadPriority::UserInteractive`] and
    /// [`ThreadPriority::Utility`], respectively.
    pub fn priority(mut self, priority: impl Into<ThreadPriority>) -> Self {
        self.options.priority = priority.into();
        self
    }

    /// Starts a long-lived [`DedicatedExecutor`] with these options.
    ///
    /// Under `TestScheduler` the session runs on the deterministic test loop
    /// and thread options such as name and priority are ignored.
    #[track_caller]
    pub fn executor(self) -> DedicatedExecutor {
        self.scheduler.start_dedicated_session(self.options)
    }

    /// Spawns `f` on a fresh session pinned to its own [`LocalExecutor`]. See
    /// [`BackgroundExecutor::spawn_dedicated`].
    #[track_caller]
    pub fn spawn<F, Fut>(self, f: F) -> Task<Fut::Output>
    where
        F: FnOnce(LocalExecutor) -> Fut + Send + 'static,
        Fut: Future + 'static,
        Fut::Output: Send + 'static,
    {
        let executor = self.scheduler.clone().start_dedicated_session(self.options);
        // A simulated session lives in the scheduler's own queue. Retaining
        // the scheduler there would form a cycle before the first poll.
        let weak = Arc::downgrade(&self.scheduler);
        let scheduler = (!self.scheduler.is_test()).then_some(self.scheduler);
        // The task outlives this executor, so submit it without tracking it.
        let session = &executor.session;
        let session_id = session.session_id;
        let location = Location::caller();
        let dispatch = session.dispatch.clone();
        let (runnable, task) = session.prepare(async move {
            let scheduler = scheduler
                .or_else(|| weak.upgrade())
                .expect("test scheduler is polling its queue");
            let local =
                LocalExecutor::new(session_id, scheduler, move |runnable| dispatch(runnable));
            thread_bound(f(local), location).await
        });
        runnable.schedule();
        Task(TaskState::Spawned(task))
    }
}

#[derive(Clone)]
pub struct BackgroundExecutor {
    scheduler: Arc<dyn Scheduler>,
}

impl BackgroundExecutor {
    pub fn new(scheduler: Arc<dyn Scheduler>) -> Self {
        Self { scheduler }
    }

    #[track_caller]
    pub fn spawn<F>(&self, future: F) -> Task<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        self.spawn_with_priority(Priority::default(), future)
    }

    #[track_caller]
    pub fn spawn_with_priority<F>(&self, priority: Priority, future: F) -> Task<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        #[allow(deprecated)]
        if priority == Priority::RealtimeAudio {
            return self.spawn_realtime(future);
        }
        self.spawn_with_dispatch(future, move |scheduler, runnable| {
            scheduler.schedule_background_with_priority(runnable, priority);
        })
    }

    /// Runs synchronous work through [`Scheduler::schedule_blocking`].
    /// Dropping the task cannot interrupt a closure that has started.
    ///
    /// `TestScheduler` queues the closure on its own thread by default.
    /// A synchronous wait for another task or timer on that scheduler can deadlock.
    /// Await dependencies first, or opt into `TestScheduler::allow_blocking_threads`
    /// in native tests that require concurrency.
    #[track_caller]
    pub fn spawn_blocking<R: Send + 'static>(
        &self,
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Task<R> {
        self.spawn_with_dispatch(async move { work() }, |scheduler, runnable| {
            scheduler.schedule_blocking(runnable);
        })
    }

    #[track_caller]
    fn spawn_with_dispatch<F>(
        &self,
        future: F,
        dispatch: impl Fn(&dyn Scheduler, Runnable<RunnableMeta>) + Send + Sync + 'static,
    ) -> Task<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let scheduler = Arc::downgrade(&self.scheduler);
        let schedule = move |runnable| {
            if let Some(scheduler) = scheduler.upgrade() {
                dispatch(scheduler.as_ref(), runnable);
            }
        };
        let (runnable, task) = async_task::Builder::new()
            .metadata(RunnableMeta::new_with_callers_location())
            .spawn(move |_| future, schedule);
        runnable.schedule();
        Task(TaskState::Spawned(task))
    }

    /// Spawns a future on a dedicated realtime thread for audio processing.
    #[deprecated(
        since = "0.4.0",
        note = "use spawn_dedicated_with_priority(ThreadPriority::High, ...) instead"
    )]
    #[track_caller]
    pub fn spawn_realtime<F>(&self, future: F) -> Task<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        self.spawn_dedicated_with_priority(ThreadPriority::High, move |_| future)
    }

    /// Starts a timer now. A zero duration is immediately ready.
    #[track_caller]
    pub fn timer(&self, duration: Duration) -> Timer {
        Timer::after(self.scheduler.as_ref(), duration)
    }

    pub fn now(&self) -> Instant {
        self.scheduler.clock().now()
    }

    /// Returns UTC wall-clock time, using the virtual clock in tests.
    pub fn utc_now(&self) -> SystemTime {
        self.scheduler.clock().utc_now()
    }

    pub fn scheduler(&self) -> &Arc<dyn Scheduler> {
        &self.scheduler
    }

    /// Whether this executor runs on a `TestScheduler`.
    pub fn is_test(&self) -> bool {
        self.scheduler.is_test()
    }

    /// Spawn a closure on a fresh session pinned to its own [`LocalExecutor`].
    /// The closure runs on a new OS thread under `PlatformScheduler`, or on
    /// the test scheduler's loop under `TestScheduler`.
    ///
    /// The returned `Task` represents the dedicated work: dropping it cancels
    /// the dedicated closure, `.await`ing it yields the closure's return
    /// value, `.detach()`ing it lets the dedicated work run independently of
    /// the caller.
    #[track_caller]
    pub fn spawn_dedicated<F, Fut>(&self, f: F) -> Task<Fut::Output>
    where
        F: FnOnce(LocalExecutor) -> Fut + Send + 'static,
        Fut: Future + 'static,
        Fut::Output: Send + 'static,
    {
        self.dedicated().spawn(f)
    }

    /// Like [`Self::spawn_dedicated`], requesting an OS scheduling priority.
    /// The test scheduler runs the session deterministically and ignores priority.
    #[track_caller]
    pub fn spawn_dedicated_with_priority<F, Fut>(
        &self,
        priority: ThreadPriority,
        f: F,
    ) -> Task<Fut::Output>
    where
        F: FnOnce(LocalExecutor) -> Fut + Send + 'static,
        Fut: Future + 'static,
        Fut::Output: Send + 'static,
    {
        self.dedicated().priority(priority).spawn(f)
    }

    /// Returns a builder for dedicated work, which can name the thread it runs on.
    pub fn dedicated(&self) -> DedicatedBuilder {
        DedicatedBuilder::new(self.scheduler.clone())
    }
}

/// A long-lived handle to one dedicated session: every future spawned on it
/// runs on that session's single thread, never on the background pool.
///
/// Use this when tasks rely on thread-local state being coherent across
/// spawns, or when the per-thread setup cost of the work is high enough that
/// it should be paid once. Creating the session costs a thread (on the web, a
/// worker — expensive); later spawns share its queue.
///
/// Dropping this handle cancels all unfinished tasks spawned on it, including
/// detached ones. Their futures are dropped on the session's thread, after the
/// current poll if one is running. The drop doesn't wait for that.
pub struct DedicatedExecutor {
    session: DedicatedSession,
    tasks: CancelOnDrop,
}

/// The queue of a dedicated session. Unlike [`DedicatedExecutor`], it doesn't
/// cancel anything when dropped: each live future keeps the queue available.
struct DedicatedSession {
    session_id: SessionId,
    dispatch: Arc<dyn Fn(Runnable<RunnableMeta>) + Send + Sync>,
    panic_target: PanicTarget,
}

enum PanicTarget {
    Awaiter,
    #[cfg(any(test, feature = "test-support"))]
    TestScheduler,
}

// The browser's main thread can't park while the session's worker holds the lock.
cfg_select! {
    target_family = "wasm" => {
        use spin::Mutex;
    }
    _ => {
        use parking_lot::Mutex;
    }
}

/// Unfinished tasks. Finished tasks remove themselves. Only hold the lock for
/// changes to the map, never to wake or drop a task.
#[derive(Default)]
struct LiveTasks {
    next_id: u64,
    /// Iterates in a reproducible order, so that cancelling is deterministic in tests.
    tasks: IndexMap<u64, WeakWaker>,
}

struct CancelOnDrop(Arc<Mutex<LiveTasks>>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        // Cancelling schedules the task, so don't hold the lock meanwhile.
        let tasks = mem::take(&mut self.0.lock().tasks);
        for task in tasks.into_values() {
            task.cancel();
        }
    }
}

impl DedicatedExecutor {
    /// Starts a dedicated session on `executor` and returns a handle that
    /// spawns futures onto it. Under `TestScheduler` the session runs on the
    /// deterministic test loop; no real thread is created.
    #[track_caller]
    pub fn new(executor: &BackgroundExecutor) -> Self {
        executor.dedicated().executor()
    }

    /// Builds a handle for a custom session queue. `dispatch` must enqueue
    /// without blocking, even from the session thread or a wake callback.
    /// Never run or drop the runnable inline. Keep draining the queue until
    /// the last copy of the dispatch closure is released.
    pub fn from_dispatch(
        session_id: SessionId,
        dispatch: impl Fn(Runnable<RunnableMeta>) + Send + Sync + 'static,
    ) -> Self {
        Self::with_panic_target(session_id, dispatch, PanicTarget::Awaiter)
    }

    fn with_panic_target(
        session_id: SessionId,
        dispatch: impl Fn(Runnable<RunnableMeta>) + Send + Sync + 'static,
        panic_target: PanicTarget,
    ) -> Self {
        Self {
            session: DedicatedSession {
                session_id,
                dispatch: Arc::new(dispatch),
                panic_target,
            },
            tasks: CancelOnDrop(Arc::default()),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn simulated(
        session_id: SessionId,
        dispatch: impl Fn(Runnable<RunnableMeta>) + Send + Sync + 'static,
    ) -> Self {
        Self::with_panic_target(session_id, dispatch, PanicTarget::TestScheduler)
    }

    /// Starts a thread-backed session with an ID allocated by `scheduler`.
    /// The caller can submit work immediately, before the thread starts.
    pub fn start_thread(
        scheduler: Arc<dyn Scheduler>,
        session_id: SessionId,
        options: DedicatedOptions,
    ) -> Self {
        use futures::{StreamExt, channel::mpsc, executor::block_on};
        let DedicatedOptions { name, priority } = options;
        let name = name.unwrap_or_else(|| format!("spawn_dedicated session {session_id:?}"));
        // Dropping the receiver drains queued runnables, including when a
        // backend discards the worker body before it can start.
        let (sender, mut receiver) = mpsc::unbounded::<Runnable<RunnableMeta>>();
        scheduler.spawn_dedicated_thread(
            name,
            priority,
            Box::new(move || {
                while let Some(runnable) = block_on(receiver.next()) {
                    runnable.run();
                }
            }),
        );
        Self::from_dispatch(session_id, move |runnable| {
            let _ = sender.unbounded_send(runnable);
        })
    }

    /// Spawns a future onto the dedicated session's thread.
    ///
    /// The returned task has the usual semantics: dropping it cancels the
    /// future, `.await`ing it yields the output, `.detach()`ing it lets it
    /// run without the handle for as long as this executor exists. Awaiting a
    /// task that was cancelled by dropping the executor panics. Use
    /// [`Task::fallible`] to handle that. Worker panics propagate to the task's
    /// awaiter. Under `TestScheduler`, panics unwind the scheduler itself so
    /// assertions in detached tasks fail the test.
    #[track_caller]
    pub fn spawn<F>(&self, future: F) -> Task<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let id = {
            let mut tasks = self.tasks.0.lock();
            tasks.next_id += 1;
            tasks.next_id
        };
        let untrack = mem::DropGuard::new(self.tasks.0.clone(), move |tasks| {
            tasks.lock().tasks.swap_remove(&id);
        });
        let (runnable, task) = self.session.prepare(async move {
            let _untrack = untrack;
            future.await
        });
        self.tasks.0.lock().tasks.insert(id, runnable.weak_waker());
        runnable.schedule();
        Task(TaskState::Spawned(task))
    }
}

impl DedicatedSession {
    /// Creates a task that runs on this session once its runnable is scheduled.
    #[track_caller]
    fn prepare<F>(
        &self,
        future: F,
    ) -> (
        Runnable<RunnableMeta>,
        async_task::Task<F::Output, RunnableMeta>,
    )
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        // Stale wakers and completed handles retain the scheduling closure,
        // so only the future should hold a strong reference to the queue.
        let destination = self.dispatch.clone();
        let dispatch = Arc::downgrade(&destination);
        let schedule = move |runnable| {
            let dispatch = dispatch
                .upgrade()
                .expect("a scheduled future owns its queue");
            dispatch(runnable);
        };
        async_task::Builder::new()
            .metadata(RunnableMeta::new_with_callers_location())
            .propagate_panic(match self.panic_target {
                PanicTarget::Awaiter => true,
                #[cfg(any(test, feature = "test-support"))]
                PanicTarget::TestScheduler => false,
            })
            .spawn(
                move |_| async move {
                    let _destination = destination;
                    future.await
                },
                schedule,
            )
    }
}

/// Task is a primitive that allows work to happen in the background.
///
/// It implements [`Future`] so you can `.await` on it.
///
/// If you drop a task it will be cancelled immediately. Calling [`Task::detach`] allows
/// the task to continue running, but with no way to return a value.
#[must_use]
pub struct Task<T>(TaskState<T>);

enum TaskState<T> {
    /// A task that is ready to return a value
    Ready(Option<T>),

    /// A task that is currently running.
    Spawned(async_task::Task<T, RunnableMeta>),
}

impl<T> Task<T> {
    /// Creates a new task that will resolve with the value
    pub fn ready(val: T) -> Self {
        Task(TaskState::Ready(Some(val)))
    }

    /// Creates a Task from an async_task::Task
    pub fn from_async_task(task: async_task::Task<T, RunnableMeta>) -> Self {
        Task(TaskState::Spawned(task))
    }

    pub fn is_ready(&self) -> bool {
        match &self.0 {
            TaskState::Ready(_) => true,
            TaskState::Spawned(task) => task.is_finished(),
        }
    }

    /// Detaching a task runs it to completion in the background
    pub fn detach(self) {
        match self {
            Task(TaskState::Ready(_)) => {}
            Task(TaskState::Spawned(task)) => task.detach(),
        }
    }

    /// Converts this task into a fallible task that returns `Option<T>`.
    pub fn fallible(self) -> FallibleTask<T> {
        FallibleTask(match self.0 {
            TaskState::Ready(val) => FallibleTaskState::Ready(val),
            TaskState::Spawned(task) => FallibleTaskState::Spawned(task.fallible()),
        })
    }
}

impl<T> std::fmt::Debug for Task<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            TaskState::Ready(_) => f.debug_tuple("Task::Ready").finish(),
            TaskState::Spawned(task) => f.debug_tuple("Task::Spawned").field(task).finish(),
        }
    }
}

/// A task that returns `Option<T>` instead of panicking when cancelled.
#[must_use]
pub struct FallibleTask<T>(FallibleTaskState<T>);

enum FallibleTaskState<T> {
    /// A task that is ready to return a value
    Ready(Option<T>),

    /// A task that is currently running (wraps async_task::FallibleTask).
    Spawned(async_task::FallibleTask<T, RunnableMeta>),
}

impl<T> FallibleTask<T> {
    /// Creates a new fallible task that will resolve with the value.
    pub fn ready(val: T) -> Self {
        FallibleTask(FallibleTaskState::Ready(Some(val)))
    }

    /// Detaching a task runs it to completion in the background.
    pub fn detach(self) {
        match self.0 {
            FallibleTaskState::Ready(_) => {}
            FallibleTaskState::Spawned(task) => task.detach(),
        }
    }
}

impl<T> Unpin for FallibleTask<T> {}

impl<T> Future for FallibleTask<T> {
    type Output = Option<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context) -> Poll<Self::Output> {
        match &mut self.get_mut().0 {
            FallibleTaskState::Ready(val) => Poll::Ready(val.take()),
            FallibleTaskState::Spawned(task) => Pin::new(task).poll(cx),
        }
    }
}

impl<T> std::fmt::Debug for FallibleTask<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            FallibleTaskState::Ready(_) => f.debug_tuple("FallibleTask::Ready").finish(),
            FallibleTaskState::Spawned(task) => {
                f.debug_tuple("FallibleTask::Spawned").field(task).finish()
            }
        }
    }
}

impl<T> Unpin for Task<T> {}

impl<T> Future for Task<T> {
    type Output = T;

    fn poll(self: Pin<&mut Self>, cx: &mut Context) -> Poll<Self::Output> {
        match &mut self.get_mut().0 {
            TaskState::Ready(val) => Poll::Ready(val.take().unwrap()),
            TaskState::Spawned(task) => Pin::new(task).poll(cx),
        }
    }
}

/// Discards a runnable that can no longer run on `thread`, its session's thread.
///
/// Its future may be thread-bound, and dropping such a future elsewhere aborts
/// the process. A late wake can end up here on any thread, so leak it there.
pub(crate) fn discard_local(runnable: Runnable<RunnableMeta>, thread: ThreadId) {
    if thread::current().id() == thread {
        drop(runnable);
    } else {
        std::mem::forget(runnable);
    }
}

/// Binds a future to its construction thread, including inside a worker's first poll.
fn thread_bound<Fut: Future>(
    future: Fut,
    location: &'static Location<'static>,
) -> impl Future<Output = Fut::Output> + Send {
    #[inline]
    fn thread_id() -> ThreadId {
        std::thread_local! {
            static ID: ThreadId = thread::current().id();
        }
        ID.try_with(|id| *id)
            .unwrap_or_else(|_| thread::current().id())
    }

    struct Checked<F> {
        id: ThreadId,
        inner: ManuallyDrop<F>,
        location: &'static Location<'static>,
    }

    // SAFETY: The private wrapper never exposes the inner future. Poll and
    // Drop check the creating thread before accessing it, and ManuallyDrop
    // prevents an off-thread destructor even if the check panics.
    unsafe impl<F> Send for Checked<F> {}

    impl<F> Drop for Checked<F> {
        fn drop(&mut self) {
            assert_eq!(
                self.id,
                thread_id(),
                "local task dropped by a thread that didn't spawn it. Task spawned at {}",
                self.location
            );
            // SAFETY: `inner` is wrapped in `ManuallyDrop`, so this is the only
            // place it is dropped. The thread check above ensures local futures
            // are dropped on the thread that created them.
            unsafe { ManuallyDrop::drop(&mut self.inner) };
        }
    }

    impl<F: Future> Future for Checked<F> {
        type Output = F::Output;

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            // SAFETY: We don't move any fields out of `self`; this mutable
            // reference is only used to check metadata and to project the pin to
            // `inner` below.
            let this = unsafe { self.get_unchecked_mut() };
            assert!(
                this.id == thread_id(),
                "local task polled by a thread that didn't spawn it. Task spawned at {}",
                this.location
            );
            // SAFETY: `inner` is structurally pinned by `Checked`; after
            // `Checked` is pinned, `inner` is never moved. The thread check
            // above ensures the local future is only polled by its spawning
            // thread.
            unsafe { Pin::new_unchecked(&mut *this.inner).poll(cx) }
        }
    }

    Checked {
        id: thread_id(),
        inner: ManuallyDrop::new(future),
        location,
    }
}

#[cfg(test)]
mod tests {
    use crate::TestRuntime;

    #[test]
    fn finished_dedicated_tasks_are_no_longer_tracked() {
        let runtime = TestRuntime::new(Default::default());
        let scheduler = runtime.scheduler();
        let dedicated = scheduler.background().dedicated().executor();
        let live = || dedicated.tasks.0.lock().tasks.len();
        let cancelled = dedicated.spawn(std::future::pending::<()>());
        dedicated.spawn(async {}).detach();
        let _parked = dedicated.spawn(std::future::pending::<()>());
        assert_eq!(live(), 3);
        drop(cancelled);
        scheduler.run();
        assert_eq!(live(), 1);
    }
}
