# gpui_scheduler

Task executors and deterministic scheduling for [GPUI](https://gpui.rs).
`TestScheduler::once` runs a test with a fixed seed. Use `TestScheduler::many`
to exercise different task orderings and `SEED` to reproduce a particular run.
To keep a scheduler outside a closure, create a `TestRuntime`, which cancels
pending tasks when dropped.

The test clock lets you advance time without waiting for real time to pass:

```rust
use gpui_scheduler::{Clock, TestScheduler};
use std::time::Duration;

TestScheduler::once(async |scheduler| {
    let clock = scheduler.clock();
    let start = clock.now();
    clock.advance(Duration::from_secs(60));
    assert_eq!(clock.now() - start, Duration::from_secs(60));
});
```

[API reference](https://docs.rs/gpui_scheduler)
