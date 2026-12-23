use super::*;
use futures::{
    FutureExt,
    channel::{mpsc, oneshot},
    executor::block_on,
    future,
    sink::SinkExt,
    stream::{FuturesUnordered, StreamExt},
};
use std::{
    cell::RefCell,
    collections::{BTreeSet, HashSet},
    mem,
    pin::Pin,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::SeqCst},
    },
    task::{Context, Poll, Waker},
};

#[test]
#[allow(deprecated)]
fn realtime_priority_stays_on_the_test_scheduler() {
    TestScheduler::once(async |scheduler| {
        let task = scheduler
            .background()
            .spawn_with_priority(Priority::RealtimeAudio, async {
                std::cell::Cell::new(std::thread::current().id())
            });
        assert_eq!(scheduler.pending_task_counts(), (1, 0));
        assert_eq!(task.await.get(), std::thread::current().id());
    });
}

#[test]
fn test_foreground_executor_spawn() {
    let result = TestScheduler::once(async |scheduler| {
        let task = scheduler.foreground().spawn(async move { 42 });
        task.await
    });
    assert_eq!(result, 42);
}

#[test]
fn idle_polls_stay_on_the_custom_destination() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let (sender, queue) = flume::unbounded();
    let executor = LocalExecutor::new(
        scheduler.allocate_session_id(),
        scheduler.clone(),
        move |runnable| {
            sender.send(runnable).unwrap();
        },
    );
    let (wake, wait) = oneshot::channel();
    let task = executor.spawn_when_idle(None, async move { wait.await.unwrap() });
    queue.try_recv().unwrap().run();
    wake.send(42).unwrap();
    queue.try_recv().unwrap().run();
    assert_eq!(task.now_or_never(), Some(42));
    assert!(!scheduler.has_pending_tasks());
}

#[test]
fn test_send_local_executor_worker_submission_and_wakeup() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let dispatch_thread = std::thread::current().id();
    let (runnable_sender, runnable_receiver) = flume::unbounded();
    let executor = LocalExecutor::new(SessionId::new(0), scheduler, move |runnable| {
        runnable_sender
            .send(runnable)
            .expect("dispatch receiver dropped");
    });
    let executor = Arc::new(executor.to_send());
    let (waker_sender, waker_receiver) = flume::bounded::<Waker>(1);
    let (result_sender, result_receiver) = flume::bounded(1);
    let timeout = Duration::from_secs(5);

    let worker = std::thread::spawn({
        move || {
            assert_ne!(std::thread::current().id(), dispatch_thread);
            let mut polls = 0;
            let task = executor.spawn(future::poll_fn(move |cx| {
                assert_eq!(std::thread::current().id(), dispatch_thread);
                polls += 1;
                if polls == 1 {
                    waker_sender
                        .send(cx.waker().clone())
                        .expect("worker dropped");
                    Poll::Pending
                } else {
                    assert_eq!(polls, 2);
                    Poll::Ready(std::cell::Cell::new(42))
                }
            }));
            waker_receiver
                .recv_timeout(timeout)
                .expect("task was not polled")
                .wake();
            result_sender
                .send(block_on(task).get())
                .expect("result receiver dropped");
        }
    });

    for _ in 0..2 {
        runnable_receiver
            .recv_timeout(timeout)
            .expect("task was not dispatched")
            .run();
    }
    assert_eq!(
        result_receiver
            .recv_timeout(timeout)
            .expect("task did not complete"),
        42
    );
    worker.join().expect("worker panicked");
}

#[test]
fn test_send_local_executor_retains_scheduler() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let weak_scheduler = Arc::downgrade(&scheduler);
    let executor = scheduler.foreground();
    let send_executor = executor.to_send();
    let executor_clone = send_executor.clone();
    drop(send_executor);
    drop(executor);
    drop(scheduler);

    let task = std::thread::spawn(move || {
        let task = executor_clone.spawn(async { 42 });
        (executor_clone, task)
    })
    .join()
    .expect("worker panicked");
    let (executor, task) = task;
    runtime.scheduler().run();
    assert_eq!(block_on(task), 42);
    drop(runtime);
    assert!(weak_scheduler.upgrade().is_some());
    drop(executor);
    assert!(weak_scheduler.upgrade().is_none());
}

#[test]
fn test_background_executor_spawn() {
    TestScheduler::once(async |scheduler| {
        let task = scheduler.background().spawn(async move { 42 });
        let result = task.await;
        assert_eq!(result, 42);
    });
}

#[test]
fn test_background_executor_spawn_blocking() {
    TestScheduler::many(20, async |scheduler| {
        let caller = std::thread::current().id();
        let (send, receive) = std::sync::mpsc::channel();
        let task = scheduler.background().spawn_blocking(move || {
            assert_eq!(std::thread::current().id(), caller);
            receive.try_recv().unwrap()
        });
        send.send(42).unwrap();
        assert_eq!(task.await, 42);
    });
}

#[test]
fn spawn_blocking_cancelled_before_start() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let task = scheduler.background().spawn_blocking(|| {
        panic!("cancelled work must not start");
    });
    drop(task);
    scheduler.run();
}

#[test]
fn dedicated_executor_submits_each_task_directly_to_its_session() {
    let runtime = TestRuntime::new(Default::default());
    let scheduler = runtime.scheduler().clone();
    let dedicated = scheduler.background().dedicated().executor();
    assert_eq!(scheduler.pending_task_counts(), (0, 0));
    let first = dedicated.spawn(async { 1 });
    let second = dedicated.spawn(async { 2 });
    assert_eq!(scheduler.pending_task_counts(), (2, 0));
    assert!(scheduler.tick());
    assert_eq!(first.now_or_never(), Some(1));
    assert!(!second.is_ready());
    scheduler.run();
    assert_eq!(second.now_or_never(), Some(2));
}

#[test]
fn detached_submission_is_not_destroyed_inside_wake_or_executor_drop() {
    struct Unregister {
        lock: Arc<std::sync::Mutex<()>>,
        result: std::sync::mpsc::Sender<bool>,
    }

    impl Drop for Unregister {
        fn drop(&mut self) {
            self.result.send(self.lock.try_lock().is_ok()).unwrap();
        }
    }

    let runtime = TestRuntime::new(Default::default());
    let scheduler = runtime.scheduler().clone();
    let dedicated = scheduler.background().dedicated().executor();
    let lock = Arc::new(std::sync::Mutex::new(()));
    let (result, cleanup) = std::sync::mpsc::channel();
    let unregister = Unregister {
        lock: lock.clone(),
        result,
    };
    let (wake, wait) = oneshot::channel::<()>();
    dedicated
        .spawn(async move {
            let _unregister = unregister;
            wait.await.unwrap();
        })
        .detach();
    scheduler.run();
    {
        let _guard = lock.lock().unwrap();
        drop(dedicated);
        wake.send(()).unwrap();
    }
    scheduler.run();
    assert!(cleanup.try_recv().unwrap(), "cleanup ran too early");
}

#[test]
fn late_dedicated_wake_does_not_offload_nested_local_cancellation() {
    let runtime = TestRuntime::new(Default::default());
    let scheduler = runtime.scheduler().clone();
    let dedicated = scheduler.background().dedicated().executor();
    let (wake, wait) = oneshot::channel::<()>();
    let (notify, dropped) = std::sync::mpsc::channel();
    let root = scheduler.background().spawn_dedicated(move |_| async move {
        let value = Rc::new(42);
        let _guard = std::mem::DropGuard::new(notify, |tx| {
            let _ = tx.send(std::thread::current().id());
        });
        future::pending::<()>().await;
        *value
    });
    dedicated
        .spawn(async move {
            let _root = root;
            let _ = wait.await;
        })
        .detach();
    scheduler.run();
    runtime.finish();
    drop(scheduler);
    let _ = wake.send(());
    assert_eq!(dropped.try_recv().unwrap(), std::thread::current().id());
}

#[test]
fn dedicated_dispatch_lives_until_cleanup_not_until_the_last_waker() {
    let (sender, queue) = flume::unbounded();
    let dedicated = DedicatedExecutor::from_dispatch(SessionId::new(0), move |entry| {
        sender.send(entry).unwrap()
    });
    let (tx, rx) = oneshot::channel();
    let mut tx = Some(tx);
    let task = dedicated.spawn(future::poll_fn(move |cx| {
        tx.take().unwrap().send(cx.waker().clone()).unwrap();
        Poll::<()>::Pending
    }));
    queue.try_recv().unwrap().run();
    let stale = rx.now_or_never().unwrap().unwrap();
    drop(dedicated);
    assert!(!queue.is_disconnected());
    drop(task);
    queue.try_recv().unwrap().run();
    assert!(queue.is_disconnected());
    stale.wake();
}

#[test]
fn unreachable_detached_submission_releases_its_executor() {
    let runtime = TestRuntime::new(Default::default());
    let scheduler = runtime.scheduler().clone();
    let dedicated = Arc::new(scheduler.background().dedicated().executor());
    let weak = Arc::downgrade(&dedicated);
    let captured = dedicated.clone();
    dedicated
        .spawn(async move {
            let _keep_alive = captured;
            future::pending::<()>().await;
        })
        .detach();
    scheduler.run();
    drop(dedicated);
    assert!(weak.upgrade().is_none());
}

#[test]
#[should_panic(expected = "dedicated root")]
fn detached_dedicated_root_panics_fail_the_test() {
    TestScheduler::once(async |scheduler| {
        scheduler
            .background()
            .spawn_dedicated(|_| async {
                panic!("dedicated root");
            })
            .detach();
    });
}

#[test]
#[should_panic(expected = "detached submission")]
fn detached_dedicated_submission_panics_fail_the_test() {
    let runtime = TestRuntime::new(Default::default());
    let scheduler = runtime.scheduler();
    let dedicated = scheduler.background().dedicated().executor();
    dedicated
        .spawn(async { panic!("detached submission") })
        .detach();
    scheduler.run();
}

#[test]
#[should_panic(expected = "unobserved submission")]
fn simulated_dedicated_panics_fail_before_late_detach() {
    TestScheduler::once(async |scheduler| {
        let dedicated = scheduler.background().dedicated().executor();
        let task = dedicated.spawn(async { panic!("unobserved submission") });
        scheduler.run();
        task.detach();
    });
}

#[test]
fn custom_dedicated_queue_propagates_panics_to_the_awaiter() {
    let (sender, queue) = flume::unbounded();
    let dedicated = DedicatedExecutor::from_dispatch(SessionId::new(0), move |entry| {
        sender.send(entry).unwrap()
    });
    let failed = dedicated.spawn(async { panic!("failed submission") });
    let next = dedicated.spawn(async { 42 });
    queue.try_recv().unwrap().run();
    queue.try_recv().unwrap().run();
    assert_eq!(next.now_or_never(), Some(42));
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| failed.now_or_never()))
        .unwrap_err();
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"failed submission"));
}

struct RecordDrop<T: Copy>(T, Arc<parking_lot::Mutex<Vec<T>>>);

impl<T: Copy> Drop for RecordDrop<T> {
    fn drop(&mut self) {
        self.1.lock().push(self.0);
    }
}

#[test]
fn dropping_a_dedicated_executor_cancels_its_tasks() {
    let runtime = TestRuntime::new(Default::default());
    let scheduler = runtime.scheduler();
    let (sender, custom_queue) = flume::unbounded::<async_task::Runnable<RunnableMeta>>();
    let run_custom_queue = || {
        for runnable in custom_queue.try_iter() {
            runnable.run();
        }
    };
    let custom = DedicatedExecutor::from_dispatch(scheduler.allocate_session_id(), move |entry| {
        sender.send(entry).unwrap()
    });
    for dedicated in [scheduler.background().dedicated().executor(), custom] {
        let run = || {
            scheduler.run();
            run_custom_queue();
        };
        let drops = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let record = |name| RecordDrop(name, drops.clone());

        let finished = dedicated.spawn(async { 42 });
        let mut wakes = Vec::new();
        let mut park = |name| {
            let (wake, woken) = oneshot::channel::<()>();
            wakes.push(wake);
            let record = record(name);
            dedicated.spawn(async move {
                woken.await.ok();
                drop(record);
            })
        };
        let parked = park("parked");
        park("parked, detached").detach();
        run();

        let polled = Arc::new(AtomicBool::new(false));
        let enqueue = |name| {
            let (polled, record) = (polled.clone(), record(name));
            dedicated.spawn(async move {
                polled.store(true, SeqCst);
                drop(record);
            })
        };
        let queued = enqueue("queued");
        enqueue("queued, detached").detach();

        drop(dedicated);
        assert!(drops.lock().is_empty());
        for wake in wakes {
            wake.send(()).ok();
        }
        run();
        let mut dropped = mem::take(&mut *drops.lock());
        dropped.sort();
        assert_eq!(
            dropped,
            ["parked", "parked, detached", "queued", "queued, detached"]
        );
        assert!(!polled.load(SeqCst));
        assert_eq!(finished.now_or_never(), Some(42));
        for task in [parked, queued] {
            assert_eq!(task.fallible().now_or_never(), Some(None));
        }
    }
    // The cancelled futures released the queue.
    assert!(custom_queue.is_disconnected());
}

#[test]
fn dropping_a_dedicated_executor_cancels_its_tasks_in_a_fixed_order() {
    let run = || {
        let runtime = TestRuntime::new(TestSchedulerConfig::with_seed(7));
        let scheduler = runtime.scheduler();
        let dedicated = scheduler.background().dedicated().executor();
        let order = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let mut wakes = Vec::new();
        for ix in 0..50 {
            let (wake, woken) = oneshot::channel::<()>();
            wakes.push(Some(wake));
            let record = RecordDrop(ix, order.clone());
            dedicated
                .spawn(async move {
                    woken.await.ok();
                    drop(record);
                })
                .detach();
        }
        scheduler.run();
        // Finish some tasks, which reorders the remaining entries.
        for wake in wakes.iter_mut().step_by(3) {
            wake.take().unwrap().send(()).unwrap();
        }
        scheduler.run();
        drop(dedicated);
        scheduler.run();
        mem::take(&mut *order.lock())
    };
    let first = run();
    assert_eq!(first.len(), 50);
    assert_eq!(first, run());
}

#[test]
fn dedicated_task_that_drops_its_executor_is_cancelled_after_the_current_poll() {
    let runtime = TestRuntime::new(Default::default());
    let scheduler = runtime.scheduler();
    let dedicated = scheduler.background().dedicated().executor();
    let (sender, receiver) = oneshot::channel::<DedicatedExecutor>();
    let (reached, events) = std::sync::mpsc::channel();
    let (_wake, woken) = oneshot::channel::<()>();
    let task = dedicated.spawn(async move {
        drop(receiver.await.unwrap());
        reached.send(()).unwrap();
        woken.await.ok();
    });
    sender.send(dedicated).ok().unwrap();
    scheduler.run();
    assert_eq!(events.try_recv(), Ok(()));
    assert_eq!(
        events.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Disconnected)
    );
    assert_eq!(task.fallible().now_or_never(), Some(None));
}

#[test]
fn test_dedicated_executor_spawn() {
    TestScheduler::once(async |scheduler| {
        let dedicated = DedicatedExecutor::new(&scheduler.background());
        let task = dedicated.spawn(async move { 42 });
        assert_eq!(task.await, 42);
    });
}

#[test]
fn cancelling_a_parked_dedicated_root_does_not_retain_the_test_scheduler() {
    let runtime = TestRuntime::new(Default::default());
    let scheduler = runtime.scheduler().clone();
    let weak = Arc::downgrade(&scheduler);
    let task = scheduler.background().spawn_dedicated(|_| async {
        let value = Rc::new(42);
        future::pending::<()>().await;
        *value
    });
    scheduler.run();
    drop(task);
    drop(scheduler);
    drop(runtime);
    assert!(weak.upgrade().is_none());
}

#[test]
fn test_scheduler_drops_with_stalled_detached_foreground_task() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let weak_scheduler = Arc::downgrade(&scheduler);
    let (sender, receiver) = oneshot::channel::<()>();

    scheduler
        .foreground()
        .spawn(async move {
            receiver.await.ok();
        })
        .detach();
    scheduler.run();

    drop(scheduler);
    drop(runtime);
    assert!(weak_scheduler.upgrade().is_none());
    drop(sender);
}

#[test]
fn test_scheduler_drops_with_stalled_detached_background_task() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let weak_scheduler = Arc::downgrade(&scheduler);
    let (sender, receiver) = oneshot::channel::<()>();

    scheduler
        .background()
        .spawn(async move {
            receiver.await.ok();
        })
        .detach();
    scheduler.run();

    drop(scheduler);
    drop(runtime);
    assert!(weak_scheduler.upgrade().is_none());
    drop(sender);
}

#[test]
fn test_foreground_ordering() {
    let mut traces = HashSet::new();

    TestScheduler::many(if cfg!(miri) { 5 } else { 100 }, async |scheduler| {
        #[derive(Hash, PartialEq, Eq)]
        struct TraceEntry {
            session: usize,
            task: usize,
        }

        let trace = Rc::new(RefCell::new(Vec::new()));

        let foreground_1 = scheduler.foreground();
        for task in 0..10 {
            foreground_1
                .spawn({
                    let trace = trace.clone();
                    async move {
                        trace.borrow_mut().push(TraceEntry { session: 0, task });
                    }
                })
                .detach();
        }

        let foreground_2 = scheduler.foreground();
        for task in 0..10 {
            foreground_2
                .spawn({
                    let trace = trace.clone();
                    async move {
                        trace.borrow_mut().push(TraceEntry { session: 1, task });
                    }
                })
                .detach();
        }

        scheduler.run();

        assert_eq!(
            trace
                .borrow()
                .iter()
                .filter(|entry| entry.session == 0)
                .map(|entry| entry.task)
                .collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );
        assert_eq!(
            trace
                .borrow()
                .iter()
                .filter(|entry| entry.session == 1)
                .map(|entry| entry.task)
                .collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );

        traces.insert(trace.take());
    });

    assert!(traces.len() > 1, "Expected at least two traces");
}

#[test]
fn zero_duration_timers_are_ready_without_scheduling() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    assert_eq!(
        scheduler.background().timer(Duration::ZERO).now_or_never(),
        Some(())
    );
    assert_eq!(
        scheduler.foreground().timer(Duration::ZERO).now_or_never(),
        Some(())
    );
    assert!(!scheduler.has_pending_tasks());
}

#[test]
fn test_timer_ordering() {
    TestScheduler::many(1, async |scheduler| {
        let background = scheduler.background();
        let futures = FuturesUnordered::new();
        futures.push(
            async {
                background.timer(Duration::from_millis(100)).await;
                2
            }
            .boxed(),
        );
        futures.push(
            async {
                background.timer(Duration::from_millis(50)).await;
                1
            }
            .boxed(),
        );
        futures.push(
            async {
                background.timer(Duration::from_millis(150)).await;
                3
            }
            .boxed(),
        );
        assert_eq!(futures.collect::<Vec<_>>().await, vec![1, 2, 3]);
    });
}

#[test]
fn test_foreground_task_can_hold_mut_borrow_across_await() {
    TestScheduler::once(async |scheduler| {
        let foreground = scheduler.foreground();
        let (sender, mut receiver) = mpsc::unbounded::<()>();

        foreground
            .spawn(async move {
                receiver.next().await;
            })
            .detach();

        scheduler.run();
        sender.unbounded_send(()).unwrap();
        scheduler.run();
    });
}

#[test]
fn test_send_from_bg_to_fg() {
    TestScheduler::once(async |scheduler| {
        let foreground = scheduler.foreground();
        let background = scheduler.background();

        let (sender, receiver) = oneshot::channel::<i32>();

        background
            .spawn(async move {
                sender.send(42).unwrap();
            })
            .detach();

        let task = foreground.spawn(async move { receiver.await.unwrap() });
        let result = task.await;
        assert_eq!(result, 42);
    });
}

#[test]
fn test_randomize_order() {
    // Test deterministic mode: different seeds should produce same execution order
    let mut deterministic_results = HashSet::new();
    for seed in 0..10 {
        let config = TestSchedulerConfig {
            seed,
            randomize_order: false,
            ..Default::default()
        };
        let order = block_on(capture_execution_order(config));
        assert_eq!(order.len(), 6);
        deterministic_results.insert(order);
    }

    // All deterministic runs should produce the same result
    assert_eq!(
        deterministic_results.len(),
        1,
        "Deterministic mode should always produce same execution order"
    );

    // Test randomized mode: different seeds can produce different execution orders
    let mut randomized_results = HashSet::new();
    for seed in 0..20 {
        let config = TestSchedulerConfig::with_seed(seed);
        let order = block_on(capture_execution_order(config));
        assert_eq!(order.len(), 6);
        randomized_results.insert(order);
    }

    // Randomized mode should produce multiple different execution orders
    assert!(
        randomized_results.len() > 1,
        "Randomized mode should produce multiple different orders"
    );
}

async fn capture_execution_order(config: TestSchedulerConfig) -> Vec<String> {
    let runtime = TestRuntime::new(config);
    let scheduler = runtime.scheduler().clone();
    let foreground = scheduler.foreground();
    let background = scheduler.background();

    let (sender, receiver) = mpsc::unbounded::<String>();

    // Spawn foreground tasks
    for i in 0..3 {
        let mut sender = sender.clone();
        foreground
            .spawn(async move {
                sender.send(format!("fg-{}", i)).await.ok();
            })
            .detach();
    }

    // Spawn background tasks
    for i in 0..3 {
        let mut sender = sender.clone();
        background
            .spawn(async move {
                sender.send(format!("bg-{}", i)).await.ok();
            })
            .detach();
    }

    drop(sender); // Close sender to signal no more messages
    scheduler.run();

    receiver.collect().await
}

#[test]
fn test_block() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let (tx, rx) = oneshot::channel();

    // Spawn background task to send value
    scheduler
        .background()
        .spawn(async move {
            tx.send(42).unwrap();
        })
        .detach();

    // Block on receiving the value
    let result = scheduler.foreground().block_on(async { rx.await.unwrap() });
    assert_eq!(result, 42);
}

#[test]
#[should_panic(expected = "Parking forbidden.")]
fn test_parking_panics() {
    let config = TestSchedulerConfig {
        capture_pending_traces: true,
        ..Default::default()
    };
    let runtime = TestRuntime::new(config);
    let scheduler = runtime.scheduler().clone();
    scheduler.foreground().block_on(async {
        let (_tx, rx) = oneshot::channel::<()>();
        rx.await.unwrap(); // This will never complete
    });
}

#[test]
fn test_block_with_parking() {
    let config = TestSchedulerConfig {
        allow_parking: true,
        ..Default::default()
    };
    let runtime = TestRuntime::new(config);
    let scheduler = runtime.scheduler().clone();
    let (tx, rx) = oneshot::channel();

    // Spawn background task to send value
    scheduler
        .background()
        .spawn(async move {
            tx.send(42).unwrap();
        })
        .detach();

    // Block on receiving the value (will park if needed)
    let result = scheduler.foreground().block_on(async { rx.await.unwrap() });
    assert_eq!(result, 42);
}

#[test]
fn test_helper_methods() {
    // Test the once method
    let result = TestScheduler::once(async |scheduler: Arc<TestScheduler>| {
        let background = scheduler.background();
        background.spawn(async { 42 }).await
    });
    assert_eq!(result, 42);

    // Test the many method
    let results = TestScheduler::many(3, async |scheduler: Arc<TestScheduler>| {
        let background = scheduler.background();
        background.spawn(async { 10 }).await
    });
    assert_eq!(results, vec![10, 10, 10]);
}

#[test]
fn test_many_with_arbitrary_seed() {
    for seed in [0u64, 1, 5, 42] {
        let mut seeds_seen = Vec::new();
        let iterations = 3usize;

        for current_seed in seed..seed + iterations as u64 {
            let runtime = TestRuntime::new(TestSchedulerConfig::with_seed(current_seed));
            let scheduler = runtime.scheduler().clone();
            let captured_seed = current_seed;
            scheduler
                .foreground()
                .block_on(async { seeds_seen.push(captured_seed) });
            scheduler.run();
        }

        assert_eq!(
            seeds_seen,
            (seed..seed + iterations as u64).collect::<Vec<_>>(),
            "Expected {iterations} iterations starting at seed {seed}"
        );
    }
}

#[test]
fn test_block_with_timeout() {
    // Test case: future completes within timeout
    TestScheduler::once(async |scheduler| {
        let foreground = scheduler.foreground();
        let future = future::ready(42);
        let output = foreground.block_with_timeout(Duration::from_millis(100), future);
        assert_eq!(output.ok(), Some(42));
    });

    // Test case: future times out
    TestScheduler::once(async |scheduler| {
        // Make timeout behavior deterministic by forcing the timeout tick budget to be exactly 0.
        // This prevents `block_with_timeout` from making progress via extra scheduler stepping and
        // accidentally completing work that we expect to time out.
        scheduler.set_timeout_ticks(0..=0);

        let foreground = scheduler.foreground();
        let future = future::pending::<()>();
        let output = foreground.block_with_timeout(Duration::from_millis(50), future);
        assert!(output.is_err(), "future should not have finished");
    });

    // Test case: future makes progress via timer but still times out
    let mut results = BTreeSet::new();
    TestScheduler::many(if cfg!(miri) { 5 } else { 100 }, async |scheduler| {
        // Keep the existing probabilistic behavior here (do not force 0 ticks), since this subtest
        // is explicitly checking that some seeds/timeouts can complete while others can time out.
        let task = scheduler.background().spawn(async move {
            Yield { polls: 10 }.await;
            42
        });
        let output = scheduler
            .foreground()
            .block_with_timeout(Duration::from_millis(50), task);
        results.insert(output.ok());
    });
    assert_eq!(
        results.into_iter().collect::<Vec<_>>(),
        if cfg!(miri) {
            vec![Some(42)]
        } else {
            vec![None, Some(42)]
        }
    );

    // Regression test:
    // A timed-out future must not be cancelled. The returned future should still be
    // pollable to completion later. We also want to ensure time only advances when we
    // explicitly advance it (not by yielding).
    TestScheduler::once(async |scheduler| {
        // Force immediate timeout: the timeout tick budget is 0 so we will not step or
        // advance timers inside `block_with_timeout`.
        scheduler.set_timeout_ticks(0..=0);

        let background = scheduler.background();

        // This task should only complete once time is explicitly advanced.
        let task = background.spawn({
            let scheduler = scheduler.clone();
            async move {
                scheduler.timer(Duration::from_millis(100)).await;
                123
            }
        });

        // This should time out before we advance time enough for the timer to fire.
        let timed_out = scheduler
            .foreground()
            .block_with_timeout(Duration::from_millis(50), task);
        assert!(
            timed_out.is_err(),
            "expected timeout before advancing the clock enough for the timer"
        );

        // Now explicitly advance time and ensure the returned future can complete.
        let mut task = timed_out.err().unwrap();
        scheduler.advance_clock(Duration::from_millis(100));
        scheduler.run();

        let output = scheduler.foreground().block_on(&mut task);
        assert_eq!(output, 123);
    });
}

// Regression test for https://github.com/zed-industries/zed/issues/66801.
// A timed block on the test thread used to lock `rng` and then `state`, while scheduling from
// another thread locks `state` and then `rng`, so the two could deadlock.
#[test]
#[cfg_attr(miri, ignore)]
fn test_block_with_timeout_does_not_deadlock_with_off_thread_scheduling() {
    const SPAWN_COUNT: usize = 2_000;

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let runtime = TestRuntime::new(TestSchedulerConfig {
            allow_parking: true,
            timeout_ticks: 0..=0,
            ..Default::default()
        });
        let scheduler = runtime.scheduler().clone();
        let foreground = scheduler.foreground();
        let background = scheduler.background();

        let start = Arc::new(std::sync::Barrier::new(2));
        let spawner_finished = Arc::new(AtomicBool::new(false));
        let spawner = std::thread::spawn({
            let start = start.clone();
            let spawner_finished = spawner_finished.clone();
            move || {
                start.wait();
                for _ in 0..SPAWN_COUNT {
                    background.spawn(async {}).detach();
                }
                spawner_finished.store(true, SeqCst);
            }
        });

        start.wait();
        while !spawner_finished.load(SeqCst) {
            let timed_out = foreground
                .block_with_timeout(Duration::ZERO, future::pending::<()>())
                .is_err();
            assert!(timed_out);
        }
        spawner.join().expect("spawner thread panicked");
        scheduler.run();
        done_tx.send(()).ok();
    });

    match done_rx.recv_timeout(Duration::from_secs(60)) {
        Ok(()) => {}
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("timed block on the test thread deadlocked with scheduling from another thread")
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            panic!("test scheduler thread panicked")
        }
    }
}

// When calling block, we shouldn't make progress on foreground-spawned futures with the same session id.
#[test]
fn test_block_does_not_progress_same_session_foreground() {
    let mut task2_made_progress_once = false;
    TestScheduler::many(if cfg!(miri) { 5 } else { 1000 }, async |scheduler| {
        let foreground1 = scheduler.foreground();
        let foreground2 = scheduler.foreground();

        let task1 = foreground1.spawn(async move {});
        let task2 = foreground2.spawn(async move {});

        foreground1.block_on(async {
            scheduler.yield_random().await;
            assert!(!task1.is_ready());
            task2_made_progress_once |= task2.is_ready();
        });

        task1.await;
        task2.await;
    });

    assert!(
        task2_made_progress_once,
        "Expected task from different foreground executor to make progress (at least once)"
    );
}

struct Yield {
    polls: usize,
}

impl Future for Yield {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.polls -= 1;
        if self.polls == 0 {
            Poll::Ready(())
        } else {
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

#[test]
fn test_nondeterministic_wake_detection() {
    let config = TestSchedulerConfig {
        allow_parking: false,
        ..Default::default()
    };
    let runtime = TestRuntime::new(config);
    let scheduler = runtime.scheduler().clone();

    // A future that captures its waker and sends it to an external thread
    struct SendWakerToThread {
        waker_tx: Option<std::sync::mpsc::Sender<Waker>>,
    }

    impl Future for SendWakerToThread {
        type Output = ();

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            if let Some(tx) = self.waker_tx.take() {
                tx.send(cx.waker().clone()).ok();
            }
            Poll::Ready(())
        }
    }

    let (waker_tx, waker_rx) = std::sync::mpsc::channel::<Waker>();

    // Get a waker by running a future that sends it
    scheduler.foreground().block_on(SendWakerToThread {
        waker_tx: Some(waker_tx),
    });

    // Spawn a real OS thread that will call wake() on the waker
    let handle = std::thread::spawn(move || {
        if let Ok(waker) = waker_rx.recv() {
            // This should trigger the non-determinism detection
            waker.wake();
        }
    });

    // Wait for the spawned thread to complete
    handle.join().ok();

    // The non-determinism error should be detected when the test finishes
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        runtime.finish();
    }));
    assert!(result.is_err(), "Expected finish to panic");
    let panic_payload = result.unwrap_err();
    let panic_message = panic_payload
        .downcast_ref::<String>()
        .map(|s| s.as_str())
        .or_else(|| panic_payload.downcast_ref::<&str>().copied())
        .unwrap_or("<unknown panic>");
    assert!(
        panic_message.contains("Your test is not deterministic"),
        "Expected panic message to contain non-determinism error, got: {}",
        panic_message
    );
}

#[test]
fn test_nondeterministic_wake_allowed_with_parking() {
    let config = TestSchedulerConfig {
        allow_parking: true,
        ..Default::default()
    };
    let runtime = TestRuntime::new(config);
    let scheduler = runtime.scheduler().clone();

    // A future that captures its waker and sends it to an external thread
    struct WakeFromExternalThread {
        waker_sent: bool,
        waker_tx: Option<std::sync::mpsc::Sender<Waker>>,
    }

    impl Future for WakeFromExternalThread {
        type Output = ();

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            if !self.waker_sent {
                self.waker_sent = true;
                if let Some(tx) = self.waker_tx.take() {
                    tx.send(cx.waker().clone()).ok();
                }
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        }
    }

    let (waker_tx, waker_rx) = std::sync::mpsc::channel::<Waker>();

    // Spawn a real OS thread that will call wake() on the waker
    std::thread::spawn(move || {
        if let Ok(waker) = waker_rx.recv() {
            // With allow_parking, this should NOT panic
            waker.wake();
        }
    });

    // This should complete without panicking
    scheduler.foreground().block_on(WakeFromExternalThread {
        waker_sent: false,
        waker_tx: Some(waker_tx),
    });
}

#[test]
fn test_nondeterministic_waker_drop_detection() {
    let config = TestSchedulerConfig {
        allow_parking: false,
        ..Default::default()
    };
    let runtime = TestRuntime::new(config);
    let scheduler = runtime.scheduler().clone();

    // A future that captures its waker and sends it to an external thread
    struct SendWakerToThread {
        waker_tx: Option<std::sync::mpsc::Sender<Waker>>,
    }

    impl Future for SendWakerToThread {
        type Output = ();

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            if let Some(tx) = self.waker_tx.take() {
                tx.send(cx.waker().clone()).ok();
            }
            Poll::Ready(())
        }
    }

    let (waker_tx, waker_rx) = std::sync::mpsc::channel::<Waker>();

    // Get a waker by running a future that sends it
    scheduler.foreground().block_on(SendWakerToThread {
        waker_tx: Some(waker_tx),
    });

    // Spawn a real OS thread that will drop the waker without calling wake
    let handle = std::thread::spawn(move || {
        if let Ok(waker) = waker_rx.recv() {
            // This should trigger the non-determinism detection on drop
            drop(waker);
        }
    });

    // Wait for the spawned thread to complete
    handle.join().ok();

    // The non-determinism error should be detected when the test finishes
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        runtime.finish();
    }));
    assert!(result.is_err(), "Expected finish to panic");
    let panic_payload = result.unwrap_err();
    let panic_message = panic_payload
        .downcast_ref::<String>()
        .map(|s| s.as_str())
        .or_else(|| panic_payload.downcast_ref::<&str>().copied())
        .unwrap_or("<unknown panic>");
    assert!(
        panic_message.contains("Your test is not deterministic"),
        "Expected panic message to contain non-determinism error, got: {}",
        panic_message
    );
}

#[test]
fn test_background_priority_scheduling() {
    use parking_lot::Mutex;

    // Run many iterations to get statistical significance
    let mut high_before_low_count = 0;
    let iterations = if cfg!(miri) { 5 } else { 100 };

    for seed in 0..iterations {
        let config = TestSchedulerConfig::with_seed(seed);
        let runtime = TestRuntime::new(config);
        let scheduler = runtime.scheduler().clone();
        let background = scheduler.background();

        let execution_order = Arc::new(Mutex::new(Vec::new()));

        // Spawn low priority tasks first
        for i in 0..3 {
            let order = execution_order.clone();
            background
                .spawn_with_priority(Priority::Low, async move {
                    order.lock().push(format!("low-{}", i));
                })
                .detach();
        }

        // Spawn high priority tasks second
        for i in 0..3 {
            let order = execution_order.clone();
            background
                .spawn_with_priority(Priority::High, async move {
                    order.lock().push(format!("high-{}", i));
                })
                .detach();
        }

        scheduler.run();

        // Count how many high priority tasks ran in the first half
        let order = execution_order.lock();
        let high_in_first_half = order
            .iter()
            .take(3)
            .filter(|s| s.starts_with("high"))
            .count();

        if high_in_first_half >= 2 {
            high_before_low_count += 1;
        }
    }

    // High priority tasks should tend to run before low priority tasks
    // With weights of 60 vs 10, high priority should dominate early execution
    assert!(
        high_before_low_count > iterations / 2,
        "Expected high priority tasks to run before low priority tasks more often. \
         Got {} out of {} iterations",
        high_before_low_count,
        iterations
    );
}

#[test]
fn test_spawn_dedicated_basic_round_trip() {
    let result = TestScheduler::once(async |scheduler| {
        scheduler
            .background()
            .spawn_dedicated(|_executor| async { 42 })
            .await
    });
    assert_eq!(result, 42);
}

#[test]
fn test_dedicated_builder_runs_named_work_on_the_test_loop() {
    let result = TestScheduler::once(async |scheduler| {
        scheduler
            .background()
            .dedicated()
            .name("named-dedicated")
            .spawn(|_executor| async { 42 })
            .await
    });
    assert_eq!(result, 42);
}

#[test]
fn test_spawn_dedicated_not_send_future() {
    let result = TestScheduler::once(async |scheduler| {
        scheduler
            .background()
            .spawn_dedicated(|_executor| async move {
                // `Rc<RefCell<_>>` is `!Send`. If `spawn_dedicated` required
                // the returned future to be `Send`, this wouldn't compile.
                let state = Rc::new(RefCell::new(0_i32));
                for _ in 0..5 {
                    *state.borrow_mut() += 1;
                }
                *state.borrow()
            })
            .await
    });
    assert_eq!(result, 5);
}

#[test]
fn test_spawn_dedicated_send_closure_captures() {
    use parking_lot::Mutex;

    let observed = TestScheduler::once(async |scheduler| {
        let shared = Arc::new(Mutex::new(0_i32));
        let shared_for_closure = shared.clone();
        let returned = scheduler
            .background()
            .spawn_dedicated(move |_executor| {
                // `shared_for_closure` crossed the `Send` boundary of the
                // closure; we then mutate it from inside the !Send future.
                let local = shared_for_closure;
                async move {
                    *local.lock() = 7;
                }
            })
            .await;
        let _: () = returned;
        *shared.lock()
    });
    assert_eq!(observed, 7);
}

#[test]
fn test_spawn_dedicated_inner_spawn_local() {
    let result = TestScheduler::once(async |scheduler| {
        scheduler
            .background()
            .spawn_dedicated(|executor| async move {
                // The provided executor can spawn additional `!Send` work
                // onto the same dedicated session.
                let inner = Rc::new(RefCell::new(0_i32));
                let inner_for_child = inner.clone();
                let child = executor.spawn(async move {
                    *inner_for_child.borrow_mut() = 99;
                    *inner_for_child.borrow()
                });
                child.await
            })
            .await
    });
    assert_eq!(result, 99);
}

#[test]
fn test_spawn_dedicated_determinism_under_many() {
    use parking_lot::Mutex;

    let outcomes = TestScheduler::many(if cfg!(miri) { 4 } else { 20 }, async |scheduler| {
        let trace = Arc::new(Mutex::new(Vec::<u32>::new()));

        let background = scheduler.background();
        let mut tasks = Vec::new();
        for id in 0..4_u32 {
            let trace = trace.clone();
            let task = background.spawn_dedicated(move |executor| async move {
                for step in 0..3 {
                    trace.lock().push(id * 100 + step);
                    executor.spawn(async {}).await;
                }
                id
            });
            tasks.push(task);
        }

        let mut outputs = Vec::new();
        for task in tasks {
            outputs.push(task.await);
        }

        (trace.lock().clone(), outputs)
    });

    // Re-running with the same seed should produce the same trace. Run a
    // second pass with identical seeds and compare to the first.
    let outcomes_replay = TestScheduler::many(if cfg!(miri) { 4 } else { 20 }, async |scheduler| {
        let trace = Arc::new(Mutex::new(Vec::<u32>::new()));

        let background = scheduler.background();
        let mut tasks = Vec::new();
        for id in 0..4_u32 {
            let trace = trace.clone();
            let task = background.spawn_dedicated(move |executor| async move {
                for step in 0..3 {
                    trace.lock().push(id * 100 + step);
                    executor.spawn(async {}).await;
                }
                id
            });
            tasks.push(task);
        }

        let mut outputs = Vec::new();
        for task in tasks {
            outputs.push(task.await);
        }

        (trace.lock().clone(), outputs)
    });

    assert_eq!(
        outcomes, outcomes_replay,
        "per-seed outcomes should be reproducible"
    );

    // Sanity: at least one seed produced a non-monotonic trace,
    // demonstrating that dedicated tasks really do interleave under the
    // scheduler's randomization.
    let any_interleaved = outcomes.iter().any(|(trace, _)| {
        trace
            .windows(2)
            .any(|window| window[0] / 100 != window[1] / 100)
    });
    assert!(
        any_interleaved,
        "expected at least one seed to interleave dedicated tasks"
    );
}

#[test]
fn test_spawn_dedicated_dropping_task_cancels_future() {
    use parking_lot::Mutex;

    let counter_after = TestScheduler::once(async |scheduler| {
        let counter = Arc::new(Mutex::new(0_u32));
        let (resume_tx, resume_rx) = oneshot::channel::<()>();

        let task = {
            let counter = counter.clone();
            scheduler
                .background()
                .spawn_dedicated(move |_executor| async move {
                    *counter.lock() = 1;
                    // Park here until the test resumes us. If the task is
                    // dropped before this resolves, the second assignment
                    // below must never happen.
                    let _ = resume_rx.await;
                    *counter.lock() = 2;
                })
        };

        // Let the dedicated future make its first observable step.
        scheduler.run();
        assert_eq!(*counter.lock(), 1);

        // Cancel by dropping the root task, then unblock the parked oneshot.
        // The future must not advance past the await: counter stays at 1.
        drop(task);
        let _ = resume_tx.send(());
        scheduler.run();

        *counter.lock()
    });

    assert_eq!(
        counter_after, 1,
        "dropping the dedicated task must cancel the root future before its second write"
    );
}

#[test]
fn test_spawn_dedicated_detached_child_runs_after_root_completes() {
    use parking_lot::Mutex;

    let child_ran = TestScheduler::once(async |scheduler| {
        let child_ran = Arc::new(Mutex::new(false));

        let task = {
            let child_ran = child_ran.clone();
            scheduler
                .background()
                .spawn_dedicated(move |executor| async move {
                    executor
                        .spawn(async move {
                            *child_ran.lock() = true;
                        })
                        .detach();
                    // Root returns immediately, before the child has had a
                    // chance to run.
                })
        };

        task.await;

        // Drain the dedicated session. The detached child must run.
        scheduler.run();

        *child_ran.lock()
    });

    assert!(
        child_ran,
        "detached child must complete after the root, not be cancelled with it"
    );
}

// The production smoke test for `spawn_dedicated` lives in the `gpui` crate
// alongside `PlatformScheduler`, which is the real production implementation
// of the `Scheduler` trait. See `crates/gpui/src/platform_scheduler.rs`.

/// Records where a parked future was destroyed, and whether that happened
/// inside a wake whose caller holds `producer_lock`.
struct DropProbe {
    producer_lock: Arc<parking_lot::Mutex<()>>,
    drops: Arc<parking_lot::Mutex<Vec<DropRecord>>>,
}

#[derive(Debug, PartialEq, Eq)]
struct DropRecord {
    thread: std::thread::ThreadId,
    inside_wake: bool,
}

impl DropProbe {
    fn new() -> Self {
        Self {
            producer_lock: Arc::default(),
            drops: Arc::default(),
        }
    }

    fn share(&self) -> Self {
        Self {
            producer_lock: self.producer_lock.clone(),
            drops: self.drops.clone(),
        }
    }
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        let inside_wake = self.producer_lock.try_lock().is_none();
        self.drops.lock().push(DropRecord {
            thread: std::thread::current().id(),
            inside_wake,
        });
    }
}

#[derive(Clone, Copy, Debug)]
enum OuterTask {
    Foreground,
    SendLocal,
    Background,
    Blocking,
    Dedicated,
    DedicatedExecutor,
}

impl OuterTask {
    const ALL: [Self; 6] = [
        Self::Foreground,
        Self::SendLocal,
        Self::Background,
        Self::Blocking,
        Self::Dedicated,
        Self::DedicatedExecutor,
    ];

    fn spawn_detached(
        self,
        scheduler: &Arc<TestScheduler>,
        future: impl Future<Output = ()> + Send + 'static,
    ) -> Option<DedicatedExecutor> {
        match self {
            Self::Foreground => scheduler.foreground().spawn(future).detach(),
            Self::SendLocal => scheduler.foreground().to_send().spawn(future).detach(),
            // `spawn_blocking` work cannot park, so it submits work that can.
            Self::Blocking => {
                let background = scheduler.background();
                scheduler
                    .background()
                    .spawn_blocking(move || background.spawn(future).detach())
                    .detach();
            }
            Self::Background => scheduler.background().spawn(future).detach(),
            Self::Dedicated => scheduler
                .background()
                .spawn_dedicated(move |_| future)
                .detach(),
            Self::DedicatedExecutor => {
                let executor = DedicatedExecutor::new(&scheduler.background());
                executor.spawn(future).detach();
                return Some(executor);
            }
        }
        None
    }
}

/// Parks a local future owned by a parked `outer` task. The local future holds
/// an executor, and so the scheduler, strongly.
fn park_nested_tasks(
    scheduler: &Arc<TestScheduler>,
    outer: OuterTask,
    probe: &DropProbe,
) -> (oneshot::Sender<()>, Option<DedicatedExecutor>) {
    let (wake, woken) = oneshot::channel::<()>();
    let executor = scheduler.foreground();
    let local_probe = Rc::new(probe.share());
    let local = scheduler.foreground().spawn(async move {
        future::pending::<()>().await;
        drop((local_probe, executor));
        0i32
    });
    let outer_probe = probe.share();
    let dedicated = outer.spawn_detached(scheduler, async move {
        woken.await.ok();
        drop(outer_probe);
        local.await;
    });
    scheduler.run();
    assert!(probe.drops.lock().is_empty());
    (wake, dedicated)
}

#[test]
fn teardown_reclaims_parked_tasks_before_late_wakes() {
    for outer in OuterTask::ALL {
        for wake_on_other_thread in [false, true] {
            let runtime = TestRuntime::new(TestSchedulerConfig::default());
            let scheduler = runtime.scheduler().clone();
            let weak_scheduler = Arc::downgrade(&scheduler);
            let probe = DropProbe::new();
            let (wake, dedicated) = park_nested_tasks(&scheduler, outer, &probe);

            runtime.finish();
            let expected = [(); 2].map(|()| DropRecord {
                thread: std::thread::current().id(),
                inside_wake: false,
            });
            assert_eq!(*probe.drops.lock(), expected, "{outer:?}");
            drop(dedicated);
            drop(scheduler);
            assert!(weak_scheduler.upgrade().is_none(), "{outer:?}");

            let producer_lock = probe.producer_lock.clone();
            let late_wake = move || {
                let _guard = producer_lock.lock();
                wake.send(()).ok();
            };
            if wake_on_other_thread {
                std::thread::spawn(late_wake).join().unwrap();
            } else {
                late_wake();
            }
            assert_eq!(*probe.drops.lock(), expected, "{outer:?}");
        }
    }
}

#[test]
fn every_test_exit_reclaims_parked_tasks() {
    fn unwind(test: impl FnOnce()) {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(test)).unwrap_err();
    }

    let exits: [(&str, fn(&DropProbe) -> oneshot::Sender<()>); 3] = [
        ("once", |probe| {
            TestScheduler::once(async |scheduler| {
                park_nested_tasks(&scheduler, OuterTask::Background, probe).0
            })
        }),
        ("unwinding", |probe| {
            let mut wake = None;
            unwind(|| {
                TestScheduler::once(async |scheduler| {
                    wake = Some(park_nested_tasks(&scheduler, OuterTask::Background, probe).0);
                    panic!("expected test failure");
                })
            });
            wake.unwrap()
        }),
        ("finish", |probe| {
            let runtime = TestRuntime::new(TestSchedulerConfig::default());
            let scheduler = runtime.scheduler().clone();
            let (wake, _) = park_nested_tasks(&scheduler, OuterTask::Background, probe);
            runtime.finish();
            wake
        }),
    ];
    for (name, exit) in exits {
        let probe = DropProbe::new();
        let wake = exit(&probe);
        assert_eq!(probe.drops.lock().len(), 2, "{name}");
        wake.send(()).ok();
        assert_eq!(probe.drops.lock().len(), 2, "{name}");
    }
}

#[test]
fn teardown_drops_work_spawned_by_destructors_without_polling_it() {
    struct SpawnOnDrop {
        executor: BackgroundExecutor,
        probe: DropProbe,
        remaining: usize,
        polled: Arc<AtomicBool>,
    }

    impl Drop for SpawnOnDrop {
        fn drop(&mut self) {
            if self.remaining == 0 {
                return;
            }
            let next = SpawnOnDrop {
                executor: self.executor.clone(),
                probe: self.probe.share(),
                remaining: self.remaining - 1,
                polled: self.polled.clone(),
            };
            let polled = self.polled.clone();
            self.executor
                .spawn(async move {
                    polled.store(true, SeqCst);
                    drop(next);
                })
                .detach();
        }
    }

    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let probe = DropProbe::new();
    let polled = Arc::new(AtomicBool::new(false));
    let bomb = SpawnOnDrop {
        executor: scheduler.background(),
        probe: probe.share(),
        remaining: 3,
        polled: polled.clone(),
    };
    let (_wake, woken) = oneshot::channel::<()>();
    scheduler
        .background()
        .spawn(async move {
            woken.await.ok();
            drop(bomb);
        })
        .detach();
    scheduler.run();

    drop(runtime);
    assert_eq!(probe.drops.lock().len(), 4);
    assert!(!polled.load(SeqCst));
    assert!(!scheduler.has_pending_tasks());
}

#[test]
fn teardown_cancels_parked_tasks_for_outside_awaiters() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let task = scheduler.background().spawn(future::pending::<()>());
    scheduler.run();
    drop(runtime);
    assert_eq!(task.fallible().now_or_never(), Some(None));
}

#[test]
fn teardown_cancels_parked_tasks_in_a_fixed_order() {
    let run = || {
        let runtime = TestRuntime::new(TestSchedulerConfig::with_seed(7));
        let scheduler = runtime.scheduler().clone();
        let order = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let mut wakes = Vec::new();
        for ix in 0..50 {
            let (wake, mut woken) = mpsc::unbounded::<()>();
            wakes.push(wake);
            let record = RecordDrop(ix, order.clone());
            scheduler
                .background()
                .spawn(async move {
                    while woken.next().await.is_some() {}
                    drop(record);
                })
                .detach();
        }
        scheduler.run();
        // Park some tasks again, which removes and re-adds their entries.
        for wake in wakes.iter().step_by(3) {
            wake.unbounded_send(()).unwrap();
        }
        scheduler.run();
        drop(runtime);
        mem::take(&mut *order.lock())
    };
    let first = run();
    assert_eq!(first.len(), 50);
    assert_eq!(first, run());
}

#[test]
fn tracking_does_not_keep_unreachable_tasks_alive() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let probe = DropProbe::new();
    let task_probe = probe.share();
    // Nothing holds this task's waker once it parks.
    scheduler
        .foreground()
        .spawn(async move {
            future::pending::<()>().await;
            drop(task_probe);
        })
        .detach();
    scheduler.run();
    assert_eq!(probe.drops.lock().len(), 1);
}

#[test]
fn dropping_the_runtime_reclaims_parked_tasks_while_the_scheduler_is_shared() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let probe = DropProbe::new();
    let task_probe = probe.share();
    let (wake, woken) = oneshot::channel::<()>();
    scheduler
        .foreground()
        .spawn(async move {
            woken.await.ok();
            drop(task_probe);
        })
        .detach();
    scheduler.run();
    assert!(probe.drops.lock().is_empty());

    drop(runtime);
    assert_eq!(probe.drops.lock().len(), 1);
    wake.send(()).unwrap_err();
}

static_assertions::assert_not_impl_any!(TestRuntime: Send, Sync);
static_assertions::assert_impl_all!(TestScheduler: Send, Sync);

#[test]
fn local_tasks_are_cancelled_before_other_threads_can_own_the_scheduler() {
    type Spawn = fn(&Arc<TestScheduler>, DropProbe);
    let spawns: [Spawn; 2] = [
        // Queued.
        |scheduler, probe| {
            let task = scheduler.foreground().spawn(async move { drop(probe) });
            task.detach();
        },
        // Waiting on a timer.
        |scheduler, probe| {
            let timer = scheduler.background().timer(Duration::from_secs(1));
            let task = scheduler.foreground().spawn(async move {
                timer.await;
                drop(probe);
            });
            task.detach();
            scheduler.run();
        },
    ];
    for spawn in spawns {
        let runtime = TestRuntime::new(TestSchedulerConfig::default());
        let weak_scheduler = Arc::downgrade(runtime.scheduler());
        let background = runtime.scheduler().background();
        let probe = DropProbe::new();
        spawn(runtime.scheduler(), probe.share());
        drop(runtime);
        assert_eq!(probe.drops.lock().len(), 1);
        // Dropping a local future there would abort the process.
        std::thread::spawn(move || drop(background)).join().unwrap();
        assert!(weak_scheduler.upgrade().is_none());
    }
}

#[test]
fn work_submitted_after_the_runtime_is_cancelled_without_running() {
    for outer in OuterTask::ALL {
        for use_blocking_threads in [false, true] {
            let runtime = TestRuntime::new(TestSchedulerConfig::default());
            let scheduler = runtime.scheduler().clone();
            if use_blocking_threads {
                scheduler.allow_blocking_threads();
            }
            drop(runtime);

            let probe = DropProbe::new();
            let task_probe = probe.share();
            let ran = Arc::new(AtomicBool::new(false));
            let flag = ran.clone();
            let _dedicated = outer.spawn_detached(&scheduler, async move {
                flag.store(true, SeqCst);
                drop(task_probe);
            });
            assert_eq!(probe.drops.lock().len(), 1, "{outer:?}");
            assert!(!scheduler.has_pending_tasks(), "{outer:?}");
            scheduler.run();
            assert!(!ran.load(SeqCst), "{outer:?}");
        }
    }
}

#[test]
fn tasks_spawned_by_destructors_during_teardown_never_run() {
    for outer in OuterTask::ALL {
        for use_blocking_threads in [false, true] {
            let runtime = TestRuntime::new(TestSchedulerConfig::default());
            let scheduler = runtime.scheduler().clone();
            if use_blocking_threads {
                scheduler.allow_blocking_threads();
            }
            let (ran, on_run) = std::sync::mpsc::channel();
            let probe = DropProbe::new();
            let task_probe = probe.share();
            let spawn_on_drop = mem::DropGuard::new(scheduler.clone(), move |scheduler| {
                // Destructors can use the scheduler while it cancels their task.
                let use_on_drop = mem::DropGuard::new(scheduler.background(), |background| {
                    background.spawn(async {}).detach();
                });
                let _dedicated = outer.spawn_detached(&scheduler, async move {
                    ran.send(()).unwrap();
                    drop((task_probe, use_on_drop));
                });
                scheduler.run();
            });
            scheduler
                .background()
                .spawn(async move { drop(spawn_on_drop) })
                .detach();
            drop(runtime);
            // Fails once every sender is gone, so this also waits for a worker.
            assert!(on_run.recv().is_err(), "{outer:?}");
            assert_eq!(
                *probe.drops.lock(),
                [DropRecord {
                    thread: std::thread::current().id(),
                    inside_wake: false,
                }],
                "{outer:?}"
            );
            assert!(!scheduler.has_pending_tasks(), "{outer:?}");
        }
    }
}

#[test]
fn local_executors_can_only_be_created_on_the_scheduler_thread() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let creates: [fn(Arc<TestScheduler>); 2] = [
        |scheduler| drop(scheduler.foreground()),
        |scheduler| {
            let session_id = scheduler.allocate_session_id();
            drop(LocalExecutor::for_session(scheduler, session_id));
        },
    ];
    for create in creates {
        let scheduler = runtime.scheduler().clone();
        let panic = std::thread::spawn(move || create(scheduler))
            .join()
            .unwrap_err();
        let message = panic.downcast_ref::<String>().unwrap();
        assert!(message.contains("created it"), "{message}");
    }
}

#[test]
fn local_wake_racing_with_teardown_does_not_drop_the_task_on_the_waking_thread() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let session_id = scheduler.allocate_session_id();
    // Hold the runnable like a waker that hasn't reached the queue yet.
    let (sender, in_flight) = flume::unbounded();
    let executor = LocalExecutor::new(session_id, scheduler.clone(), move |runnable| {
        sender.send(runnable).unwrap()
    });
    let probe = DropProbe::new();
    let local = Rc::new(probe.share());
    executor.spawn(async move { drop(local) }).detach();
    let raw = in_flight.try_recv().unwrap().into_raw();
    // SAFETY: `raw` comes from `into_raw`.
    let runnable = unsafe { async_task::Runnable::<RunnableMeta>::from_raw(raw) };
    drop(runtime);

    std::thread::spawn(move || {
        scheduler.schedule_local(session_id, runnable, LocalDispatch::Normal)
    })
    .join()
    .unwrap();
    assert!(probe.drops.lock().is_empty());

    // SAFETY: The scheduler leaked `runnable`, as the assertion above shows, so
    // this is the only handle left. It is dropped on the future's own thread.
    drop(unsafe { async_task::Runnable::<RunnableMeta>::from_raw(raw) });
    assert_eq!(probe.drops.lock().len(), 1);
}

#[test]
fn teardown_does_not_cancel_a_task_inside_a_destructor_that_wakes_it() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler();
    let probe = DropProbe::new();
    let task_probe = probe.share();
    let (wake, woken) = oneshot::channel::<()>();
    scheduler
        .background()
        .spawn(async move {
            woken.await.ok();
            drop(task_probe);
        })
        .detach();
    scheduler.run();

    let wake_on_drop = mem::DropGuard::new(
        (wake, probe.producer_lock.clone()),
        |(wake, producer_lock)| {
            let _guard = producer_lock.lock();
            wake.send(()).ok();
        },
    );
    scheduler
        .background()
        .spawn(async move { drop(wake_on_drop) })
        .detach();
    drop(runtime);
    assert_eq!(
        *probe.drops.lock(),
        [DropRecord {
            thread: std::thread::current().id(),
            inside_wake: false,
        }]
    );
}

#[test]
fn task_that_drops_the_runtime_is_cancelled_when_it_parks() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let probe = DropProbe::new();
    let (own_probe, other_probe) = (probe.share(), probe.share());
    let (_other_wake, other_woken) = oneshot::channel::<()>();
    scheduler
        .background()
        .spawn(async move {
            other_woken.await.ok();
            drop(other_probe);
        })
        .detach();
    scheduler.run();

    let (_wake, woken) = oneshot::channel::<()>();
    let drops = probe.drops.clone();
    scheduler
        .foreground()
        .spawn(async move {
            drop(runtime);
            assert_eq!(drops.lock().len(), 1);
            woken.await.ok();
            drop(own_probe);
        })
        .detach();
    scheduler.run();
    assert_eq!(probe.drops.lock().len(), 2);
}

#[test]
fn only_the_creating_thread_can_run_the_scheduler() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let runs: [fn(&TestScheduler); 2] = [
        |scheduler| scheduler.run(),
        |scheduler| {
            scheduler.block(None, std::pin::pin!(async {}), None);
        },
    ];
    for run in runs {
        let scheduler = runtime.scheduler().clone();
        let panic = std::thread::spawn(move || run(&scheduler))
            .join()
            .unwrap_err();
        let message = panic.downcast_ref::<String>().unwrap();
        assert!(message.contains("thread that created it"), "{message}");
    }
}

#[test]
fn teardown_reclaims_every_parked_task_among_many_finished_ones() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    let probe = DropProbe::new();
    let mut wakes = Vec::new();
    for _ in 0..100 {
        scheduler.background().spawn(async {}).detach();
        let (wake, woken) = oneshot::channel::<()>();
        wakes.push(wake);
        let task_probe = probe.share();
        scheduler
            .background()
            .spawn(async move {
                woken.await.ok();
                drop(task_probe);
            })
            .detach();
        scheduler.run();
    }

    drop(runtime);
    assert_eq!(probe.drops.lock().len(), 100);
}

#[test]
fn panicking_background_task_restores_the_main_thread_context() {
    let runtime = TestRuntime::new(TestSchedulerConfig::default());
    let scheduler = runtime.scheduler().clone();
    scheduler
        .background()
        .spawn(async { panic!("expected task panic") })
        .detach();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scheduler.run())).unwrap_err();
    assert!(scheduler.is_main_thread());
}
