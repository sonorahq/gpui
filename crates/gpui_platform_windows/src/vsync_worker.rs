use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use anyhow::Result;
use parking_lot::{Condvar, Mutex, WaitTimeoutResult};

// Keep checking for device loss and missed native notifications while idle.
const IDLE_CHECK_INTERVAL: Duration = Duration::from_millis(500);

/// How long a window that is uncovered or uncloaked can go on showing its last frame.
const UNCOVER_POLL: Duration = Duration::from_millis(50);

/// When the worker has to look at the windows again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pace {
    /// With the display, since a window draws.
    Vsync,
    /// Soon, since a window is on the desktop but cannot be seen and nothing tells when it can.
    Unseen,
    /// When it is woken.
    Idle,
}

#[derive(Default)]
pub(crate) struct VsyncWorker {
    stopped: AtomicBool,
    generation: Mutex<u64>,
    changed: Condvar,
}

impl VsyncWorker {
    pub(crate) fn wake(&self) {
        let mut generation = self.generation.lock();
        *generation = generation.wrapping_add(1);
        self.changed.notify_one();
    }

    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.wake();
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    fn check_device(&self, check: impl FnOnce() -> Result<()>) -> Option<u64> {
        // Recovery can synchronously call the UI thread. Take the snapshot
        // first and hold no lock across recovery or the following window scan.
        let generation = *self.generation.lock();
        if self.is_stopped() {
            return None;
        }
        let result = check();
        if self.is_stopped() {
            return None;
        }
        if let Err(err) = result {
            panic!("Device lost: {err}");
        }
        Some(generation)
    }

    fn wait_while_idle(&self, seen: u64, timeout: Duration) -> WaitTimeoutResult {
        self.changed.wait_while_for(
            &mut self.generation.lock(),
            |generation| *generation == seen && !self.is_stopped(),
            timeout,
        )
    }

    #[cfg(test)]
    pub(crate) fn woken_by(&self, action: impl FnOnce()) -> bool {
        let seen = self.check_device(|| Ok(())).unwrap();
        action();
        !self.wait_while_idle(seen, Duration::ZERO).timed_out() && !self.is_stopped()
    }

    pub(crate) fn run(
        &self,
        mut wait_for_vsync: impl FnMut() -> gpui::FrameRequestSource,
        mut check_device: impl FnMut() -> Result<()>,
        mut request_frames: impl FnMut(
            Option<gpui_scheduler::Instant>,
            gpui::FrameRequestSource,
        ) -> Option<Pace>,
    ) {
        let mut active = false;
        while !self.is_stopped() {
            let source = if active {
                wait_for_vsync()
            } else {
                gpui::FrameRequestSource::LocalSchedule
            };
            let at = gpui::PlatformFrameSignal::capture(gpui_scheduler::Instant::now);
            let Some(generation) = self.check_device(&mut check_device) else {
                break;
            };
            let Some(pace) = request_frames(at, source) else {
                break;
            };
            active = pace == Pace::Vsync;
            // Both waits end at once when the worker was woken since before the scan.
            match pace {
                Pace::Vsync => {}
                Pace::Unseen => {
                    self.wait_while_idle(generation, UNCOVER_POLL);
                }
                Pace::Idle => {
                    self.wait_while_idle(generation, IDLE_CHECK_INTERVAL);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_restore_racing_with_idle_rescans_before_vsync() {
        use gpui::FrameRequestSource::{LocalSchedule, NativeCallback};

        let worker = VsyncWorker::default();
        let mut scans = [
            (LocalSchedule, Some(Pace::Vsync)),
            (NativeCallback, Some(Pace::Idle)),
            (LocalSchedule, Some(Pace::Vsync)),
            (NativeCallback, None),
        ]
        .into_iter();
        worker.run(
            || NativeCallback,
            || Ok(()),
            |_, source| {
                let (expected, pace) = scans.next().unwrap();
                assert_eq!(source, expected);
                if pace == Some(Pace::Idle) {
                    // A restore arrived after the scan found the last window minimized.
                    worker.wake();
                }
                pace
            },
        );
        assert!(scans.next().is_none());
    }

    /// While a window is covered the worker looks for it without the clock of the display, soon when
    /// nothing happens and at once when something asks for a frame during the scan.
    #[test]
    fn a_window_nobody_sees_is_looked_at_without_vsync() {
        for woken in [false, true] {
            let worker = VsyncWorker::default();
            let mut scans = 0;
            let started = std::time::Instant::now();
            worker.run(
                || unreachable!("nothing draws"),
                || Ok(()),
                |_, _| {
                    scans += 1;
                    if woken {
                        worker.wake();
                    }
                    (scans < 3).then_some(Pace::Unseen)
                },
            );
            let waited = started.elapsed();
            match woken {
                true => assert!(waited < UNCOVER_POLL, "{waited:?}"),
                false => assert!(waited >= UNCOVER_POLL * 2, "{waited:?}"),
            }
            assert!(waited < IDLE_CHECK_INTERVAL, "{waited:?}");
        }
    }

    #[test]
    fn a_wake_during_device_check_prevents_parking() {
        let worker = VsyncWorker::default();
        let seen = worker
            .check_device(|| {
                worker.wake();
                Ok(())
            })
            .unwrap();
        // A zero deadline distinguishes a stale snapshot from a timed-out wait.
        assert!(!worker.wait_while_idle(seen, Duration::ZERO).timed_out());
    }

    #[test]
    fn a_wake_during_the_scan_only_invalidates_the_current_wait() {
        let worker = VsyncWorker::default();
        let seen = worker.check_device(|| Ok(())).unwrap();
        worker.wake();
        worker.wake();
        assert!(!worker.wait_while_idle(seen, Duration::ZERO).timed_out());
        let next = worker.check_device(|| Ok(())).unwrap();
        assert!(worker.wait_while_idle(next, Duration::ZERO).timed_out());
    }

    #[test]
    fn stopping_during_vsync_or_recovery_skips_the_next_scan() {
        let worker = VsyncWorker::default();
        let mut scans = 0;
        worker.run(
            || {
                worker.stop();
                gpui::FrameRequestSource::NativeCallback
            },
            || Ok(()),
            |_, _| {
                scans += 1;
                Some(Pace::Vsync)
            },
        );
        assert_eq!(scans, 1);

        let replacement = VsyncWorker::default();
        replacement.run(
            || unreachable!(),
            || {
                replacement.stop();
                anyhow::bail!("the old device was removed")
            },
            |_, _| unreachable!(),
        );
        assert!(replacement.is_stopped());
    }
}
