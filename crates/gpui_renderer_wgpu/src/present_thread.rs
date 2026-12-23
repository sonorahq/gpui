//! Presenting frames on a thread of their own, for software adapters.
//!
//! On a CPU adapter such as lavapipe, `Queue::present` blocks until the adapter's own threads have
//! rasterised the frame and copied it to the compositor. That takes longer than gpui needs to lay
//! out and paint the next frame, and the main thread used to sit idle through it. Handing the
//! present to [`PresentThread`] lets the next frame's CPU work overlap the rasterisation. A
//! hardware adapter's present only queues the image, so it gains nothing and never starts one.

use std::{
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use gpui::frame_stats::{self, Phase};

/// The environment variable that turns the present thread off when set to `0`.
const ENV_VAR: &str = "GPUI_PRESENT_THREAD";

/// A thread that presents the frames it is handed, one at a time.
///
/// At most one frame is in flight. The owner calls [`Self::finish`] before it takes the next
/// swapchain image, configures or drops the surface, or changes other state the compositor
/// applies together with the frame. Dropping it waits for the frame in flight.
pub(crate) struct PresentThread {
    jobs: Option<mpsc::SyncSender<Job>>,
    done: mpsc::Receiver<Duration>,
    in_flight: bool,
    thread: Option<thread::JoinHandle<()>>,
}

/// A frame on its way to the present thread, with the queue it was rendered on.
struct Job {
    queue: wgpu::Queue,
    frame: wgpu::SurfaceTexture,
}

impl PresentThread {
    /// Starts a present thread for `adapter`. Returns `None` unless it is a software Vulkan
    /// adapter, when `GPUI_PRESENT_THREAD=0` turns it off, or when the thread cannot start. A GL
    /// context is bound to the thread that presents, so a software GL adapter keeps presenting
    /// in place.
    pub(crate) fn for_adapter(adapter: &wgpu::AdapterInfo) -> Option<Self> {
        if adapter.device_type != wgpu::DeviceType::Cpu
            || adapter.backend != wgpu::Backend::Vulkan
            || std::env::var_os(ENV_VAR).is_some_and(|value| value == "0")
        {
            return None;
        }
        let (jobs, incoming) = mpsc::sync_channel::<Job>(1);
        let (finished, done) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("gpui-present".into())
            .spawn(move || {
                for Job { queue, frame } in incoming {
                    let start = Instant::now();
                    queue.present(frame);
                    if finished.send(start.elapsed()).is_err() {
                        break;
                    }
                }
            })
            .inspect_err(|error| log::warn!("present: cannot start the present thread: {error}"))
            .ok()?;
        log::info!("present: presenting on a thread of its own for the software adapter");
        Some(Self {
            jobs: Some(jobs),
            done,
            in_flight: false,
            thread: Some(thread),
        })
    }

    /// Hands `frame` to the thread and returns at once. The previous frame must have been
    /// finished. Gives the frame back when the thread is gone, for the caller to present.
    pub(crate) fn present(
        &mut self,
        queue: &wgpu::Queue,
        frame: wgpu::SurfaceTexture,
    ) -> Result<(), wgpu::SurfaceTexture> {
        debug_assert!(!self.in_flight, "a frame is already being presented");
        let Some(jobs) = &self.jobs else {
            return Err(frame);
        };
        let job = Job {
            queue: queue.clone(),
            frame,
        };
        match jobs.send(job) {
            Ok(()) => {
                self.in_flight = true;
                Ok(())
            }
            Err(mpsc::SendError(job)) => {
                self.jobs = None;
                Err(job.frame)
            }
        }
    }

    /// Blocks until the frame in flight, if any, has been presented. A panic the present raised
    /// on the thread is raised again here, where a present made in place would have raised it.
    pub(crate) fn finish(&mut self) {
        if !std::mem::take(&mut self.in_flight) {
            return;
        }
        let wait_start = frame_stats::start();
        match self.done.recv() {
            Ok(presenting) => {
                frame_stats::record(Phase::PresentWait, wait_start);
                frame_stats::add(Phase::ThreadPresent, presenting);
            }
            Err(mpsc::RecvError) => {
                self.jobs = None;
                if let Some(thread) = self.thread.take()
                    && let Err(panic) = thread.join()
                {
                    std::panic::resume_unwind(panic);
                }
            }
        }
    }
}

impl Drop for PresentThread {
    fn drop(&mut self) {
        // Closing the channel ends the thread's loop once the frame in flight is presented.
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            // A panic from the thread is not raised again here, as it may meet one in progress.
            thread.join().ok();
        }
    }
}
