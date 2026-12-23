//! Work around presenting: freeing GPU memory an idle window does not need, timing presents a
//! backend finishes later, and coasting touchpad scrolls the platform sends no momentum for.

use super::*;

/// How long a window may go without presenting before its renderer frees the GPU memory it
/// keeps only while drawing.
const IDLE_GPU_RELEASE: Duration = Duration::from_secs(3);

/// When the window presented last, for [`Window::arm_idle_gpu_release`].
pub(super) struct IdleGpuRelease {
    last_present: gpui_scheduler::Instant,
    armed: bool,
}

impl IdleGpuRelease {
    pub(super) fn new(cx: &App) -> Self {
        Self {
            last_present: cx.background_executor().now(),
            armed: false,
        }
    }
}

impl Window {
    /// Notes that the window just presented and makes sure a task is waiting to free the
    /// renderer's offscreen targets once it stops. A renderer only notices idle targets while it
    /// draws, so a window that goes still would otherwise keep whatever its last busy frame
    /// allocated.
    pub(super) fn arm_idle_gpu_release(&mut self, cx: &mut App) {
        self.idle_gpu_release.last_present = cx.background_executor().now();
        if self.idle_gpu_release.armed || !self.platform_window.can_release_idle_gpu_memory() {
            return;
        }
        self.idle_gpu_release.armed = true;
        let handle = self.handle;
        cx.spawn(async move |cx| {
            loop {
                cx.background_executor().timer(IDLE_GPU_RELEASE).await;
                let now = cx.background_executor().now();
                let released = handle.update(cx, |_, window, _| {
                    if now.duration_since(window.idle_gpu_release.last_present) < IDLE_GPU_RELEASE {
                        return false;
                    }
                    window.platform_window.release_idle_gpu_memory();
                    window.idle_gpu_release.armed = false;
                    true
                });
                if released.unwrap_or(true) {
                    break;
                }
            }
        })
        .detach();
    }

    /// Takes the draw-ahead result before starting work on the next frame.
    #[cfg(feature = "profiler")]
    pub(super) fn record_deferred_present(&mut self) {
        if let Some(pending) = self.pending_present.take()
            && let Some((start, end)) = self.platform_window.take_present_timing(None)
        {
            self.window_profiler
                .record_pending_present(start, end, self.active.get(), pending);
        }
    }

    /// Stops a touchpad scroll coasting on after the fingers lifted, for a listener that has
    /// already acted on the gesture, such as one that turned the page, so the momentum does not
    /// carry on into whatever is shown next.
    pub fn stop_scroll_coast(&mut self) {
        if let Some(coast) = self.scroll_coast.as_mut() {
            coast.stop();
        }
    }

    /// Queues the next step of a touchpad coast, unless one is queued already. The step is
    /// dispatched where the pointer is, which on a touchpad has not moved since the scroll.
    pub(super) fn schedule_scroll_coast_tick(&mut self) {
        let Some(coast) = self.scroll_coast.as_mut() else {
            return;
        };
        if coast.ticking {
            return;
        }
        coast.ticking = true;
        self.on_next_frame(|window, cx| {
            let position = window.mouse_position;
            let scale_factor = window.scale_factor();
            let Some(coast) = window.scroll_coast.as_mut() else {
                return;
            };
            coast.ticking = false;
            if let Some(step) = coast.tick(position, scale_factor) {
                cx.propagate();
                window.dispatch_mouse_event(&step, cx);
            }
            if window
                .scroll_coast
                .as_ref()
                .is_some_and(ScrollCoast::has_momentum)
            {
                window.schedule_scroll_coast_tick();
            }
        });
    }
}
