use crate::{
    BackgroundExecutor, Clock, Instant, LocalDispatch, LocalExecutor, Priority, RunnableMeta,
    Scheduler, SessionId, TestClock, ThreadPriority, Timer, executor::discard_local,
};
use async_task::{Runnable, WeakWaker};
use backtrace::{Backtrace, BacktraceFrame};
use futures::channel::oneshot;
use indexmap::IndexMap;
use parking_lot::{Mutex, MutexGuard};
use rand::{
    distr::{StandardUniform, uniform::SampleRange, uniform::SampleUniform},
    prelude::*,
};
use std::{
    any::type_name_of_val,
    collections::{BTreeMap, HashSet, VecDeque},
    env,
    fmt::Write,
    future::Future,
    marker::PhantomData,
    mem,
    ops::RangeInclusive,
    pin::Pin,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::SeqCst},
    },
    task::{Context, Poll, RawWaker, RawWakerVTable, Waker},
    thread::{self, Thread},
    time::Duration,
};

const PENDING_TRACES_VAR_NAME: &str = "PENDING_TRACES";

/// Owns a [`TestScheduler`] and cancels its outstanding tasks when dropped.
///
/// Tasks and executors share the scheduler and can keep it alive from any
/// thread, so they can't decide when the test is over. This owner does: it isn't
/// `Send`, so it always cancels tasks on the thread that local futures are bound
/// to.
///
/// Executors and scheduler handles may outlive the runtime. They can still read
/// the clock, but new tasks are cancelled without being polled. Session tasks
/// submitted from another thread are leaked instead, so awaiting them hangs.
pub struct TestRuntime {
    scheduler: Arc<TestScheduler>,
    not_send: PhantomData<Rc<()>>,
}

impl TestRuntime {
    /// Creates a scheduler that runs on the current thread.
    pub fn new(config: TestSchedulerConfig) -> Self {
        Self {
            scheduler: Arc::new(TestScheduler::new(config)),
            not_send: PhantomData,
        }
    }

    /// The scheduler, for creating executors and driving their tasks.
    pub fn scheduler(&self) -> &Arc<TestScheduler> {
        &self.scheduler
    }

    /// Cancels all outstanding tasks, then panics if the scheduler saw
    /// nondeterministic activity. Dropping the runtime skips that check.
    pub fn finish(self) {
        self.scheduler.close();
        let mut state = self.scheduler.state.lock();
        if let Some((message, backtrace)) = &state.non_determinism_error {
            if cfg!(miri) {
                // miri cannot debug print backtraces with `miri-disable-isolation` enabled
                panic!("{}", message)
            } else {
                panic!("{}\n{:?}", message, backtrace)
            }
        }
        state.phase = Phase::Finished;
    }
}

impl Drop for TestRuntime {
    fn drop(&mut self) {
        self.scheduler.close();
    }
}

/// A deterministic scheduler, shared by the executors of a test.
///
/// Create one with [`Self::once`], [`Self::many`] or [`TestRuntime::new`]. Only
/// the thread that created it can run its tasks.
pub struct TestScheduler {
    clock: Arc<TestClock>,
    rng: Arc<Mutex<StdRng>>,
    state: Arc<Mutex<SchedulerState>>,
    thread: Thread,
}

impl TestScheduler {
    /// Run a test once with default configuration (seed 0)
    pub fn once<R>(f: impl AsyncFnOnce(Arc<TestScheduler>) -> R) -> R {
        Self::with_seed(0, f)
    }

    /// Run a test multiple times with sequential seeds (0, 1, 2, ...)
    pub fn many<R>(
        default_iterations: usize,
        mut f: impl AsyncFnMut(Arc<TestScheduler>) -> R,
    ) -> Vec<R> {
        let num_iterations = std::env::var("ITERATIONS")
            .map(|iterations| iterations.parse().unwrap())
            .unwrap_or(default_iterations);

        let seed = std::env::var("SEED")
            .map(|seed| seed.parse().unwrap())
            .unwrap_or(0);

        let interactive = !std::env::var("SCHEDULER_NONINTERACTIVE").is_ok();

        (seed..seed + num_iterations as u64)
            .map(|seed| {
                let mut unwind_safe_f = std::panic::AssertUnwindSafe(&mut f);
                if interactive {
                    eprintln!("Running seed: {seed}");
                }
                match std::panic::catch_unwind(move || Self::with_seed(seed, &mut *unwind_safe_f)) {
                    Ok(result) => result,
                    Err(error) => {
                        eprintln!("\x1b[31mFailing Seed: {seed}\x1b[0m");
                        std::panic::resume_unwind(error);
                    }
                }
            })
            .collect()
    }

    fn with_seed<R>(seed: u64, f: impl AsyncFnOnce(Arc<TestScheduler>) -> R) -> R {
        // Declared first to drop after the test future.
        let runtime = TestRuntime::new(TestSchedulerConfig::with_seed(seed));
        let scheduler = runtime.scheduler();
        let output = std::cell::Cell::new(None);
        let future = f(scheduler.clone());
        let future = async {
            output.set(Some(future.await));
        };
        let mut future = std::pin::pin!(future);
        scheduler.block_until(None, future.as_mut(), None);
        let result = output.take().expect("test future did not complete");
        scheduler.run(); // Ensure spawned tasks finish up before returning in tests
        result
    }

    fn block_until(
        &self,
        session_id: Option<SessionId>,
        mut future: Pin<&mut dyn Future<Output = ()>>,
        timeout: Option<Duration>,
    ) -> bool {
        self.assert_can_run();
        if let Some(session_id) = session_id {
            self.state.lock().blocked_sessions.push(session_id);
        }

        let deadline = timeout.map(|timeout| Instant::now() + timeout);
        let awoken = Arc::new(AtomicBool::new(false));
        let waker = Box::new(TracingWaker {
            id: None,
            awoken: awoken.clone(),
            thread: self.thread.clone(),
            state: self.state.clone(),
        });
        let waker = unsafe { Waker::new(Box::into_raw(waker) as *const (), &WAKER_VTABLE) };
        let max_ticks = if timeout.is_some() {
            // Release `state` before locking `rng`: `schedule_*` lock `state` then `rng` and
            // can be called from other threads, so holding `rng` while locking `state` deadlocks.
            let timeout_ticks = self.state.lock().timeout_ticks.clone();
            self.rng.lock().random_range(timeout_ticks)
        } else {
            usize::MAX
        };
        let mut cx = Context::from_waker(&waker);

        let mut completed = false;
        for _ in 0..max_ticks {
            match future.as_mut().poll(&mut cx) {
                Poll::Ready(()) => {
                    completed = true;
                    break;
                }
                Poll::Pending => {}
            }

            let mut stepped = None;
            while self.rng.lock().random() {
                let stepped = stepped.get_or_insert(false);
                if self.step() {
                    *stepped = true;
                } else {
                    break;
                }
            }

            let stepped = stepped.unwrap_or(true);
            let awoken = awoken.swap(false, SeqCst);
            if !stepped && !awoken && !self.park(deadline) {
                break;
            }
        }

        if session_id.is_some() {
            self.state.lock().blocked_sessions.pop();
        }

        completed
    }

    fn new(config: TestSchedulerConfig) -> Self {
        crate::TEST_SCHEDULER_CREATED.store(true, std::sync::atomic::Ordering::Relaxed);
        Self {
            rng: Arc::new(Mutex::new(StdRng::seed_from_u64(config.seed))),
            state: Arc::new(Mutex::new(SchedulerState {
                runnables: VecDeque::new(),
                timers: Vec::new(),
                parked: IndexMap::new(),
                blocked_sessions: Vec::new(),
                randomize_order: config.randomize_order,
                allow_parking: config.allow_parking,
                blocking: BlockingTasks::default(),
                timeout_ticks: config.timeout_ticks,
                next_session_id: SessionId(0),
                capture_pending_traces: config.capture_pending_traces,
                pending_traces: BTreeMap::new(),
                next_trace_id: TraceId(0),
                is_main_thread: true,
                num_cpus_override: None,
                non_determinism_error: None,
                phase: Phase::Running,
                parking_allowed_once: false,
                unparked: false,
            })),
            clock: Arc::new(TestClock::new()),
            thread: thread::current(),
        }
    }

    pub fn clock(&self) -> Arc<TestClock> {
        self.clock.clone()
    }

    pub fn rng(&self) -> SharedRng {
        SharedRng(self.rng.clone())
    }

    pub fn set_timeout_ticks(&self, timeout_ticks: RangeInclusive<usize>) {
        self.state.lock().timeout_ticks = timeout_ticks;
    }

    pub fn allow_parking(&self) {
        let mut state = self.state.lock();
        state.allow_parking = true;
        state.parking_allowed_once = true;
    }

    pub fn forbid_parking(&self) {
        self.state.lock().allow_parking = false;
    }

    pub fn parking_allowed(&self) -> bool {
        self.state.lock().allow_parking
    }

    /// Runs subsequent `spawn_blocking` closures on the native blocking pool.
    /// The rest of the scheduler stays single-threaded. While a worker is
    /// outstanding, the scheduler may park to wait for its result.
    #[cfg(not(target_family = "wasm"))]
    pub fn allow_blocking_threads(&self) {
        self.state.lock().blocking.enabled = true;
    }

    /// Returns subsequent `spawn_blocking` calls to the test queue.
    /// Work already submitted to the pool is unaffected.
    #[cfg(not(target_family = "wasm"))]
    pub fn forbid_blocking_threads(&self) {
        self.state.lock().blocking.enabled = false;
    }

    pub fn is_main_thread(&self) -> bool {
        self.thread.id() == thread::current().id() && self.state.lock().is_main_thread
    }

    /// Override the CPU count for every session. Zero restores the default of four.
    pub fn set_num_cpus(&self, count: usize) {
        self.state.lock().num_cpus_override = std::num::NonZeroUsize::new(count);
    }

    /// The configured CPU count, if overridden.
    pub fn num_cpus_override(&self) -> Option<usize> {
        self.state.lock().num_cpus_override.map(|count| count.get())
    }

    pub fn allocate_session_id(&self) -> SessionId {
        let mut state = self.state.lock();
        state.next_session_id.0 += 1;
        state.next_session_id
    }

    /// Create a local executor for this scheduler.
    ///
    /// Panics on any thread other than the one that created the scheduler.
    #[track_caller]
    pub fn foreground(self: &Arc<Self>) -> LocalExecutor {
        LocalExecutor::for_session(self.clone(), self.allocate_session_id())
    }

    /// Create a background executor for this scheduler
    pub fn background(self: &Arc<Self>) -> BackgroundExecutor {
        BackgroundExecutor::new(self.clone())
    }

    pub fn yield_random(&self) -> Yield {
        let rng = &mut *self.rng.lock();
        if rng.random_bool(0.1) {
            Yield(rng.random_range(10..20))
        } else {
            Yield(rng.random_range(0..2))
        }
    }

    pub fn run(&self) {
        while self.step() {
            // Continue until no work remains
        }
    }

    pub fn run_with_clock_advancement(&self) {
        while self.step() || self.advance_clock_to_next_timer() {
            // Continue until no work remains
        }
    }

    /// Execute one tick of the scheduler, processing expired timers and running
    /// at most one task. Returns true if any work was done.
    pub fn tick(&self) -> bool {
        self.step_filtered(StepFilter::All)
    }

    /// Execute one tick, but only run background tasks (no foreground/session tasks).
    /// Returns true if any work was done.
    pub fn tick_background_only(&self) -> bool {
        self.step_filtered(StepFilter::BackgroundOnly)
    }

    /// Check if there are any pending tasks or timers that could run.
    pub fn has_pending_tasks(&self) -> bool {
        let state = self.state.lock();
        !state.runnables.is_empty() || !state.timers.is_empty() || state.blocking.pending > 0
    }

    /// Returns counts of (foreground_tasks, background_tasks) currently queued.
    /// Foreground tasks are those with a session_id, background tasks have none.
    pub fn pending_task_counts(&self) -> (usize, usize) {
        let state = self.state.lock();
        let foreground = state
            .runnables
            .iter()
            .filter(|r| r.session_id.is_some())
            .count();
        let background = state
            .runnables
            .iter()
            .filter(|r| r.session_id.is_none())
            .count();
        (foreground, background)
    }

    fn step(&self) -> bool {
        self.step_filtered(StepFilter::All)
    }

    fn step_filtered(&self, filter: StepFilter) -> bool {
        self.assert_can_run();
        let (elapsed_count, runnables_before) = {
            let mut state = self.state.lock();
            let end_ix = state
                .timers
                .partition_point(|timer| timer.expiration <= self.clock.now());
            let elapsed: Vec<_> = state.timers.drain(..end_ix).collect();
            let count = elapsed.len();
            let runnables = state.runnables.len();
            drop(state);
            // Dropping elapsed timers here wakes the waiting futures
            drop(elapsed);
            (count, runnables)
        };

        if elapsed_count > 0 {
            let runnables_after = self.state.lock().runnables.len();
            if std::env::var("DEBUG_SCHEDULER").is_ok() {
                eprintln!(
                    "[scheduler] Expired {} timers at {:?}, runnables: {} -> {}",
                    elapsed_count,
                    self.clock.now(),
                    runnables_before,
                    runnables_after
                );
            }
            return true;
        }

        let runnable = {
            let state = &mut *self.state.lock();

            // Find candidate tasks:
            // - For foreground tasks (with session_id), only the first task from each session
            //   is a candidate (to preserve intra-session ordering)
            // - For background tasks (no session_id), all are candidates
            // - Tasks from blocked sessions are excluded
            // - With `StepFilter::BackgroundOnly`, skip foreground tasks entirely
            let mut seen_sessions = HashSet::new();
            let candidate_indices: Vec<usize> = state
                .runnables
                .iter()
                .enumerate()
                .filter(|(_, runnable)| {
                    if let Some(session_id) = runnable.session_id {
                        match filter {
                            StepFilter::All => {}
                            StepFilter::BackgroundOnly => return false,
                        }
                        // Exclude tasks from blocked sessions
                        if state.blocked_sessions.contains(&session_id) {
                            return false;
                        }
                        // Only include first task from each session (insert returns true if new)
                        seen_sessions.insert(session_id)
                    } else {
                        // Background tasks are always candidates
                        true
                    }
                })
                .map(|(ix, _)| ix)
                .collect();

            if candidate_indices.is_empty() {
                None
            } else if state.randomize_order {
                // Use priority-weighted random selection
                let weights: Vec<u32> = candidate_indices
                    .iter()
                    .map(|&ix| state.runnables[ix].priority.weight())
                    .collect();
                let total_weight: u32 = weights.iter().sum();

                if total_weight == 0 {
                    // Fallback to uniform random if all weights are zero
                    let choice = self.rng.lock().random_range(0..candidate_indices.len());
                    state.runnables.remove(candidate_indices[choice])
                } else {
                    let mut target = self.rng.lock().random_range(0..total_weight);
                    let mut selected_idx = 0;
                    for (i, &weight) in weights.iter().enumerate() {
                        if target < weight {
                            selected_idx = i;
                            break;
                        }
                        target -= weight;
                    }
                    state.runnables.remove(candidate_indices[selected_idx])
                }
            } else {
                // Non-randomized: just take the first candidate task
                state.runnables.remove(candidate_indices[0])
            }
        };

        if let Some(runnable) = runnable {
            // Copied out to release the lock, which destructors may take.
            let phase = self.state.lock().phase;
            match phase {
                Phase::Running => {}
                Phase::Closing | Phase::Closed | Phase::Finished => {
                    // A destructor is driving the scheduler. Cancel the task, so
                    // that waiting for it still makes progress.
                    drop(runnable);
                    return true;
                }
            }
            let is_foreground = runnable.session_id.is_some();
            let was_main_thread = self.state.lock().is_main_thread;
            self.state.lock().is_main_thread = is_foreground;
            // Restore on unwind too: teardown still runs destructors after a panic.
            let _restore = mem::DropGuard::new(&self.state, |state| {
                state.lock().is_main_thread = was_main_thread;
            });
            self.run_and_track(runnable.runnable);
            return true;
        }

        false
    }

    /// Runs a task and remembers it if it parks, so that teardown can reach it
    /// even when only a producer outside the scheduler can wake it.
    fn run_and_track(&self, runnable: Runnable<RunnableMeta>) {
        let key = runnable.waker().data().addr();
        let waker = runnable.weak_waker();
        self.state.lock().parked.swap_remove(&key);
        runnable.run();

        // Finished tasks and those that nothing can wake no longer upgrade.
        let Some(strong_waker) = waker.upgrade() else {
            return;
        };
        let mut state = self.state.lock();
        match state.phase {
            Phase::Running => {
                state.parked.insert(key, waker);
            }
            Phase::Closing | Phase::Closed | Phase::Finished => {
                // The task dropped the runtime while it ran, so it is the only
                // one left. Waking it cancels it.
                drop(state);
                strong_waker.wake();
                return;
            }
        }
        // Dropping a waker can schedule its task, which takes the lock.
        drop(state);
        drop(strong_waker);
    }

    /// Cancels all outstanding tasks without polling them, whether they are
    /// queued or parked on a wake source outside the scheduler, then rejects new
    /// ones. Only the runtime calls this, so it runs on the scheduler's thread.
    fn close(&self) {
        {
            let mut state = self.state.lock();
            match state.phase {
                Phase::Running | Phase::Closing => state.phase = Phase::Closing,
                Phase::Closed | Phase::Finished => return,
            }
        }
        // Destructors may spawn or wake tasks. Keep queueing those until nothing
        // is left, so that no task is destroyed inside the call that wakes it.
        loop {
            let mut state = self.state.lock();
            let runnables = mem::take(&mut state.runnables);
            let timers = mem::take(&mut state.timers);
            let parked = mem::take(&mut state.parked);
            if runnables.is_empty() && timers.is_empty() && parked.is_empty() {
                state.phase = Phase::Closed;
                break;
            }
            drop(state);
            drop(timers);
            drop(runnables);
            // Waking a task queues it, and the next iteration drops the queue.
            for waker in parked.into_values() {
                if let Some(waker) = waker.upgrade() {
                    waker.wake();
                }
            }
        }
    }

    #[track_caller]
    fn assert_can_run(&self) {
        assert_eq!(
            thread::current().id(),
            self.thread.id(),
            "a test scheduler can only run on the thread that created it"
        );
    }

    /// A local task is bound to the thread that spawns it. The scheduler can't
    /// run a task from another thread, and dropping it would abort the process.
    #[track_caller]
    pub(crate) fn assert_can_create_local_executor(&self) {
        assert_eq!(
            thread::current().id(),
            self.thread.id(),
            "a test scheduler's local executors can only be created on the thread that created it"
        );
    }

    fn schedule(
        &self,
        session_id: Option<SessionId>,
        priority: Priority,
        runnable: Runnable<RunnableMeta>,
    ) {
        let mut state = self.state.lock();
        match state.phase {
            Phase::Running | Phase::Closing => {}
            Phase::Closed | Phase::Finished => {
                drop(state);
                match session_id {
                    Some(_) => discard_local(runnable, self.thread.id()),
                    None => drop(runnable),
                }
                assert_correct_thread(&self.thread, &mut self.state.lock());
                return;
            }
        }
        assert_correct_thread(&self.thread, &mut state);

        let ix = if state.randomize_order {
            // Tasks of one session stay in order.
            let start_ix = session_id
                .and_then(|session_id| {
                    state
                        .runnables
                        .iter()
                        .rposition(|task| task.session_id == Some(session_id))
                })
                .map_or(0, |ix| ix + 1);
            self.rng
                .lock()
                .random_range(start_ix..=state.runnables.len())
        } else {
            state.runnables.len()
        };
        state.runnables.insert(
            ix,
            ScheduledRunnable {
                session_id,
                priority,
                runnable,
            },
        );
        state.unparked = true;
        drop(state);
        self.thread.unpark();
    }

    pub fn advance_clock_to_next_timer(&self) -> bool {
        if let Some(timer) = self.state.lock().timers.first() {
            self.clock.advance(timer.expiration - self.clock.now());
            true
        } else {
            false
        }
    }

    pub fn advance_clock(&self, duration: Duration) {
        let debug = std::env::var("DEBUG_SCHEDULER").is_ok();
        let start = self.clock.now();
        let next_now = start + duration;
        if debug {
            let timer_count = self.state.lock().timers.len();
            eprintln!(
                "[scheduler] advance_clock({:?}) from {:?}, {} pending timers",
                duration, start, timer_count
            );
        }
        loop {
            self.run();
            if let Some(timer) = self.state.lock().timers.first()
                && timer.expiration <= next_now
            {
                let advance_to = timer.expiration;
                if debug {
                    eprintln!(
                        "[scheduler] Advancing clock {:?} -> {:?} for timer",
                        self.clock.now(),
                        advance_to
                    );
                }
                self.clock.advance(advance_to - self.clock.now());
            } else {
                break;
            }
        }
        self.clock.advance(next_now - self.clock.now());
        if debug {
            eprintln!(
                "[scheduler] advance_clock done, now at {:?}",
                self.clock.now()
            );
        }
    }

    fn park(&self, deadline: Option<Instant>) -> bool {
        let parking_allowed = {
            let mut state = self.state.lock();
            if mem::take(&mut state.blocking.completed_since_poll) {
                return true;
            }
            state.allow_parking || state.blocking.pending > 0
        };
        if parking_allowed {
            let start = Instant::now();
            // Enforce a hard timeout to prevent tests from hanging indefinitely
            let hard_deadline = start + Duration::from_secs(15);

            // Use the earlier of the provided deadline or the hard timeout deadline
            let effective_deadline = deadline
                .map(|d| d.min(hard_deadline))
                .unwrap_or(hard_deadline);

            // Park in small intervals to allow checking both deadlines
            const PARK_INTERVAL: Duration = Duration::from_millis(100);
            loop {
                let now = Instant::now();
                if now >= effective_deadline {
                    // Check if we hit the hard timeout
                    if now >= hard_deadline {
                        panic!(
                            "Test timed out after 15 seconds while parking. \
                            This may indicate a deadlock or missing waker.",
                        );
                    }
                    // Hit the provided deadline
                    return false;
                }

                let remaining = effective_deadline.saturating_duration_since(now);
                let park_duration = remaining.min(PARK_INTERVAL);
                let before_park = Instant::now();
                thread::park_timeout(park_duration);
                let elapsed = before_park.elapsed();

                // Advance the test clock by the real elapsed time while parking
                self.clock.advance(elapsed);

                // Check if any timers have expired after advancing the clock.
                // If so, return so the caller can process them.
                if self
                    .state
                    .lock()
                    .timers
                    .first()
                    .map_or(false, |t| t.expiration <= self.clock.now())
                {
                    return true;
                }

                // Check if we were woken up by a different thread.
                // We use a flag because timing-based detection is unreliable:
                // OS scheduling delays can cause elapsed >= park_duration even when
                // we were woken early by unpark().
                if std::mem::take(&mut self.state.lock().unparked) {
                    return true;
                }
            }
        } else if self.advance_clock_to_next_timer() {
            true
        } else if deadline.is_some() {
            false
        } else if cfg!(miri) {
            // miri cannot debug print backtraces with `miri-disable-isolation` enabled
            panic!("Parking forbidden.");
        } else if self.state.lock().capture_pending_traces {
            let mut pending_traces = String::new();
            for (_, trace) in mem::take(&mut self.state.lock().pending_traces) {
                writeln!(pending_traces, "{:?}", exclude_wakers_from_trace(trace)).unwrap();
            }
            panic!("Parking forbidden. Pending traces:\n{}", pending_traces);
        } else {
            panic!(
                "Parking forbidden. Re-run with {PENDING_TRACES_VAR_NAME}=1 to show pending traces"
            );
        }
    }
}

fn assert_correct_thread(expected: &Thread, state: &mut SchedulerState) {
    let current_thread = thread::current();
    if state.parking_allowed_once || current_thread.id() == expected.id() {
        return;
    }
    if state.blocking.workers.contains(&current_thread.id()) {
        return;
    }

    let message = format!(
        "Detected activity on thread {:?} {:?}, but test scheduler is running on {:?} {:?}. Your test is not deterministic.",
        current_thread.name(),
        current_thread.id(),
        expected.name(),
        expected.id(),
    );
    match state.phase {
        Phase::Running | Phase::Closing => {
            state.non_determinism_error = Some((message, Backtrace::new()))
        }
        // Nobody can report the error.
        Phase::Closed => {}
        Phase::Finished => panic!("{}", message),
    }
}

impl Scheduler for TestScheduler {
    fn is_main_thread(&self) -> bool {
        self.is_main_thread()
    }

    fn num_cpus(&self) -> usize {
        self.num_cpus_override().unwrap_or(4)
    }

    /// Block until the given future completes, with an optional timeout. If the
    /// future is unable to make progress at any moment before the timeout and
    /// no other tasks or timers remain, we panic unless parking is allowed. If
    /// parking is allowed, we block up to the timeout or indefinitely if none
    /// is provided. This is to allow testing a mix of deterministic and
    /// non-deterministic async behavior, such as when interacting with I/O in
    /// an otherwise deterministic test.
    #[cfg(not(target_family = "wasm"))]
    fn block(
        &self,
        session_id: Option<SessionId>,
        future: Pin<&mut dyn Future<Output = ()>>,
        timeout: Option<Duration>,
    ) -> bool {
        self.block_until(session_id, future, timeout)
    }

    fn schedule_local(
        &self,
        session_id: SessionId,
        runnable: Runnable<RunnableMeta>,
        _policy: LocalDispatch,
    ) {
        self.schedule(Some(session_id), Priority::default(), runnable);
    }

    fn schedule_background_with_priority(
        &self,
        runnable: Runnable<RunnableMeta>,
        priority: Priority,
    ) {
        self.schedule(None, priority, runnable);
    }

    fn schedule_blocking(&self, runnable: Runnable<RunnableMeta>) {
        #[cfg(not(target_family = "wasm"))]
        let use_pool = {
            let mut state = self.state.lock();
            let use_pool = match state.phase {
                Phase::Running => state.blocking.enabled,
                Phase::Closing | Phase::Closed | Phase::Finished => false,
            };
            state.blocking.pending += usize::from(use_pool);
            use_pool
        };
        #[cfg(not(target_family = "wasm"))]
        if use_pool {
            let thread = self.thread.clone();
            let completion = mem::DropGuard::new(self.state.clone(), move |state| {
                let mut state = state.lock();
                state.blocking.workers.remove(&thread::current().id());
                state.blocking.pending -= 1;
                state.blocking.completed_since_poll = true;
                state.unparked = true;
                drop(state);
                thread.unpark();
            });
            blocking::unblock(move || {
                completion
                    .lock()
                    .blocking
                    .workers
                    .insert(thread::current().id());
                runnable.run();
            })
            .detach();
            return;
        }
        self.schedule_background(runnable);
    }

    fn spawn_dedicated_thread(
        &self,
        _name: String,
        _priority: ThreadPriority,
        _body: Box<dyn FnOnce() + Send>,
    ) {
        panic!("TestScheduler runs dedicated sessions on its own queue, not OS threads");
    }

    fn spawn_realtime(&self, f: Box<dyn FnOnce() + Send>) {
        let (runnable, task) = async_task::Builder::new()
            .metadata(RunnableMeta::new_with_callers_location())
            .spawn(move |_| async move { f() }, |runnable| drop(runnable));
        task.detach();
        self.schedule_local(self.allocate_session_id(), runnable, LocalDispatch::Normal);
    }

    #[track_caller]
    fn timer(&self, duration: Duration) -> Timer {
        let (tx, rx) = oneshot::channel();
        let state = &mut *self.state.lock();
        state.timers.push(ScheduledTimer {
            expiration: self.clock.now() + duration,
            _notify: tx,
        });
        state.timers.sort_by_key(|timer| timer.expiration);
        Timer::new(rx)
    }

    fn clock(&self) -> Arc<dyn Clock> {
        self.clock.clone()
    }

    fn start_dedicated_session(
        self: Arc<Self>,
        _options: crate::DedicatedOptions,
    ) -> crate::DedicatedExecutor {
        let session_id = self.allocate_session_id();
        let weak_scheduler = Arc::downgrade(&self);
        let thread = self.thread.id();
        crate::DedicatedExecutor::simulated(session_id, move |runnable| {
            match weak_scheduler.upgrade() {
                Some(scheduler) => {
                    scheduler.schedule_local(session_id, runnable, LocalDispatch::Normal)
                }
                None => discard_local(runnable, thread),
            }
        })
    }

    fn as_test(&self) -> Option<&TestScheduler> {
        Some(self)
    }
}

#[derive(Clone, Debug)]
pub struct TestSchedulerConfig {
    pub seed: u64,
    pub randomize_order: bool,
    pub allow_parking: bool,
    pub capture_pending_traces: bool,
    pub timeout_ticks: RangeInclusive<usize>,
}

impl TestSchedulerConfig {
    pub fn with_seed(seed: u64) -> Self {
        Self {
            seed,
            ..Default::default()
        }
    }
}

impl Default for TestSchedulerConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            randomize_order: true,
            allow_parking: false,
            capture_pending_traces: env::var(PENDING_TRACES_VAR_NAME)
                .map_or(false, |var| var == "1" || var == "true"),
            timeout_ticks: 1..=1000,
        }
    }
}

#[derive(Clone, Copy)]
enum StepFilter {
    All,
    BackgroundOnly,
}

struct ScheduledRunnable {
    session_id: Option<SessionId>,
    priority: Priority,
    runnable: Runnable<RunnableMeta>,
}

struct ScheduledTimer {
    expiration: Instant,
    _notify: oneshot::Sender<()>,
}

#[derive(Default)]
struct BlockingTasks {
    #[cfg(not(target_family = "wasm"))]
    enabled: bool,
    pending: usize,
    workers: HashSet<thread::ThreadId>,
    /// The last worker may finish between polling the test and deciding to park.
    completed_since_poll: bool,
}

/// Where a scheduler is in the life of its [`TestRuntime`].
#[derive(Clone, Copy)]
enum Phase {
    /// The runtime exists and accepts work.
    Running,
    /// The runtime is cancelling its tasks. Destructors can still queue work,
    /// but it is cancelled without running.
    Closing,
    /// The runtime is gone. New work is cancelled.
    Closed,
    /// As `Closed`, but nondeterministic activity was already checked for, so
    /// further activity from another thread panics there.
    Finished,
}

struct SchedulerState {
    runnables: VecDeque<ScheduledRunnable>,
    timers: Vec<ScheduledTimer>,
    /// Tasks whose last poll was pending, keyed by the address of the task.
    /// A `WeakWaker` keeps that address from being reused. Addresses vary
    /// between runs, so this needs a map whose iteration order ignores them.
    parked: IndexMap<usize, WeakWaker>,
    blocked_sessions: Vec<SessionId>,
    randomize_order: bool,
    allow_parking: bool,
    blocking: BlockingTasks,
    timeout_ticks: RangeInclusive<usize>,
    next_session_id: SessionId,
    capture_pending_traces: bool,
    next_trace_id: TraceId,
    pending_traces: BTreeMap<TraceId, Backtrace>,
    is_main_thread: bool,
    num_cpus_override: Option<std::num::NonZeroUsize>,
    non_determinism_error: Option<(String, Backtrace)>,
    parking_allowed_once: bool,
    phase: Phase,
    unparked: bool,
}

const WAKER_VTABLE: RawWakerVTable = RawWakerVTable::new(
    TracingWaker::clone_raw,
    TracingWaker::wake_raw,
    TracingWaker::wake_by_ref_raw,
    TracingWaker::drop_raw,
);

#[derive(Copy, Clone, Eq, PartialEq, PartialOrd, Ord)]
struct TraceId(usize);

struct TracingWaker {
    id: Option<TraceId>,
    awoken: Arc<AtomicBool>,
    thread: Thread,
    state: Arc<Mutex<SchedulerState>>,
}

impl Clone for TracingWaker {
    fn clone(&self) -> Self {
        let mut state = self.state.lock();
        let id = if state.capture_pending_traces {
            let id = state.next_trace_id;
            state.next_trace_id.0 += 1;
            state.pending_traces.insert(id, Backtrace::new_unresolved());
            Some(id)
        } else {
            None
        };
        Self {
            id,
            awoken: self.awoken.clone(),
            thread: self.thread.clone(),
            state: self.state.clone(),
        }
    }
}

impl Drop for TracingWaker {
    fn drop(&mut self) {
        assert_correct_thread(&self.thread, &mut self.state.lock());

        if let Some(id) = self.id {
            self.state.lock().pending_traces.remove(&id);
        }
    }
}

impl TracingWaker {
    fn wake(self) {
        self.wake_by_ref();
    }

    fn wake_by_ref(&self) {
        assert_correct_thread(&self.thread, &mut self.state.lock());

        let mut state = self.state.lock();
        if let Some(id) = self.id {
            state.pending_traces.remove(&id);
        }
        state.unparked = true;
        drop(state);
        self.awoken.store(true, SeqCst);
        self.thread.unpark();
    }

    fn clone_raw(waker: *const ()) -> RawWaker {
        let waker = waker as *const TracingWaker;
        let waker = unsafe { &*waker };
        RawWaker::new(
            Box::into_raw(Box::new(waker.clone())) as *const (),
            &WAKER_VTABLE,
        )
    }

    fn wake_raw(waker: *const ()) {
        let waker = unsafe { Box::from_raw(waker as *mut TracingWaker) };
        waker.wake();
    }

    fn wake_by_ref_raw(waker: *const ()) {
        let waker = waker as *const TracingWaker;
        let waker = unsafe { &*waker };
        waker.wake_by_ref();
    }

    fn drop_raw(waker: *const ()) {
        let waker = unsafe { Box::from_raw(waker as *mut TracingWaker) };
        drop(waker);
    }
}

pub struct Yield(usize);

/// A wrapper around `Arc<Mutex<StdRng>>` that provides convenient methods
/// for random number generation without requiring explicit locking.
#[derive(Clone)]
pub struct SharedRng(Arc<Mutex<StdRng>>);

impl SharedRng {
    /// Lock the inner RNG for direct access. Use this when you need multiple
    /// random operations without re-locking between each one.
    pub fn lock(&self) -> MutexGuard<'_, StdRng> {
        self.0.lock()
    }

    /// Generate a random value in the given range.
    pub fn random_range<T, R>(&self, range: R) -> T
    where
        T: SampleUniform,
        R: SampleRange<T>,
    {
        self.0.lock().random_range(range)
    }

    /// Generate a random boolean with the given probability of being true.
    pub fn random_bool(&self, p: f64) -> bool {
        self.0.lock().random_bool(p)
    }

    /// Generate a random value of the given type.
    pub fn random<T>(&self) -> T
    where
        StandardUniform: Distribution<T>,
    {
        self.0.lock().random()
    }

    /// Generate a random ratio - true with probability `numerator/denominator`.
    pub fn random_ratio(&self, numerator: u32, denominator: u32) -> bool {
        self.0.lock().random_ratio(numerator, denominator)
    }
}

impl Future for Yield {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<Self::Output> {
        if self.0 == 0 {
            Poll::Ready(())
        } else {
            self.0 -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

fn exclude_wakers_from_trace(mut trace: Backtrace) -> Backtrace {
    trace.resolve();
    let mut frames: Vec<BacktraceFrame> = trace.into();
    let waker_clone_frame_ix = frames.iter().position(|frame| {
        frame.symbols().iter().any(|symbol| {
            symbol
                .name()
                .is_some_and(|name| format!("{name:#?}") == type_name_of_val(&Waker::clone))
        })
    });

    if let Some(waker_clone_frame_ix) = waker_clone_frame_ix {
        frames.drain(..waker_clone_frame_ix + 1);
    }

    Backtrace::from(frames)
}
