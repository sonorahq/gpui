use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, Message, define_class, msg_send,
    rc::Retained,
    runtime::{AnyObject, Sel},
    sel,
};
use objc2_foundation::{NSObject, NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes};
use objc2_quartz_core::CACurrentMediaTime;
pub use objc2_quartz_core::CADisplayLink;
use std::{
    cell::{Cell, RefCell},
    ops::Range,
    time::{Duration, Instant},
};

struct DisplayLinkTargetIvars {
    callback: Box<dyn Fn()>,
}

define_class!(
    // SAFETY: `NSObject` has no subclassing requirements.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = DisplayLinkTargetIvars]
    struct DisplayLinkTarget;

    unsafe impl NSObjectProtocol for DisplayLinkTarget {}

    impl DisplayLinkTarget {
        #[unsafe(method(displayLinkFired:))]
        fn display_link_fired(&self, _link: &CADisplayLink) {
            // The callback may drop its `DisplayLink`, which calls `invalidate`
            // and releases the link's strong reference to `self`.
            let target = self.retain();
            (target.ivars().callback)();
        }
    }
);

impl DisplayLinkTarget {
    fn new(main_thread: MainThreadMarker, callback: impl Fn() + 'static) -> Retained<Self> {
        let this = Self::alloc(main_thread).set_ivars(DisplayLinkTargetIvars {
            callback: Box::new(callback),
        });
        // SAFETY: `NSObject`'s `init` is its designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

/// A main-run-loop `CADisplayLink` shared across Apple platforms (macOS 14+ and
/// iOS/iPadOS).
///
/// Unlike `CAMetalDisplayLink`, `CADisplayLink` only paces frames: the renderer
/// acquires drawables from `CAMetalLayer` and presents them immediately instead
/// of queuing them for a `targetPresentationTimestamp` several refreshes ahead.
pub struct DisplayLink {
    link: Retained<CADisplayLink>,
    target: Retained<DisplayLinkTarget>,
    invalidated: Cell<bool>,
    _main_thread: MainThreadMarker,
}

impl DisplayLink {
    /// Starts delivering vsync ticks on the main run loop in common modes using
    /// the `CADisplayLink` returned by `create(target, selector)`.
    pub fn new(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self::build(main_thread, false, create, callback)
    }

    /// Creates a `CADisplayLink` registered on the main run loop in common
    /// modes, initially paused until [`Self::set_paused`] resumes it.
    pub fn new_paused(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self::build(main_thread, true, create, callback)
    }

    fn build(
        main_thread: MainThreadMarker,
        paused: bool,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        let target = DisplayLinkTarget::new(main_thread, callback);
        let link = Self::attach(&target, paused, create);
        Self {
            link,
            target,
            invalidated: Cell::new(false),
            _main_thread: main_thread,
        }
    }

    fn attach(
        target: &DisplayLinkTarget,
        paused: bool,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
    ) -> Retained<CADisplayLink> {
        let link = create(target, sel!(displayLinkFired:));
        link.setPaused(paused);
        // SAFETY: `DisplayLinkTarget` is main-thread-only, so this runs on the
        // main thread, and the main run loop outlives the link.
        unsafe { link.addToRunLoop_forMode(&NSRunLoop::mainRunLoop(), NSRunLoopCommonModes) };
        link
    }

    /// Replaces the `CADisplayLink` with a new one from `create`, keeping the
    /// callback and paused state. Does nothing once invalidated.
    pub fn recreate(&mut self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        if self.is_invalidated() {
            return;
        }
        let paused = self.is_paused();
        self.link.invalidate();
        self.link = Self::attach(&self.target, paused, create);
    }

    /// Starts delivering vsync ticks for the main display on iOS/iPadOS.
    #[cfg(target_os = "ios")]
    pub fn for_main_display(main_thread: MainThreadMarker, callback: impl Fn() + 'static) -> Self {
        Self::new(
            main_thread,
            |target, selector| {
                // SAFETY: `DisplayLink::new` supplies a target implementing `selector`.
                unsafe { CADisplayLink::displayLinkWithTarget_selector(target, selector) }
            },
            callback,
        )
    }

    pub fn set_paused(&self, paused: bool) {
        self.link.setPaused(paused);
    }

    pub fn is_paused(&self) -> bool {
        self.link.isPaused()
    }

    pub fn invalidate(&self) {
        if !self.invalidated.replace(true) {
            self.link.invalidate();
        }
    }

    pub fn is_invalidated(&self) -> bool {
        self.invalidated.get()
    }

    /// The current tick's deadline. Only meaningful while the link's
    /// callback runs.
    fn frame_deadline(&self) -> Option<FrameDeadline> {
        FrameDeadline::new(
            self.link.timestamp(),
            self.link.targetTimestamp(),
            self.link.duration(),
            CACurrentMediaTime(),
            Instant::now(),
        )
    }
}

fn positive_seconds(seconds: f64) -> Option<Duration> {
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|duration| !duration.is_zero())
}

impl Drop for DisplayLink {
    fn drop(&mut self) {
        self.invalidate();
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DisplayLinkDebugState {
    pub attached: bool,
    pub active: bool,
    pub paused: bool,
    pub woken: bool,
}

/// When the frame a tick draws is due on screen.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FrameDeadline {
    /// The tick's refresh interval.
    interval: Duration,
    /// The tick's target time, when the display shows the next frame.
    due: Instant,
}

impl FrameDeadline {
    /// Computes a tick's deadline from the `CADisplayLink` times, as Apple's
    /// `duration` documentation recommends, given the media time `now` and
    /// the `Instant` read with it. `None` if the link reports no interval.
    fn new(
        timestamp: f64,
        target_timestamp: f64,
        duration: f64,
        now: f64,
        now_instant: Instant,
    ) -> Option<Self> {
        let interval = positive_seconds(target_timestamp - timestamp)
            .or_else(|| positive_seconds(duration))?;
        let left = positive_seconds(target_timestamp - now).unwrap_or_default();
        Some(Self {
            interval,
            due: now_instant + left,
        })
    }
}

#[derive(Default)]
struct FrameDemand {
    /// Whether the owner currently permits display-link ticks (e.g. visible and
    /// not inside a synchronous transaction draw).
    active: Cell<bool>,
    /// Whether GPUI asked for a frame since the current tick began.
    woken: Cell<bool>,
    /// Whether GPUI has presented since the last tick that wasn't skipped
    /// began.
    presented: Cell<bool>,
    /// The deadline of the tick that ran last.
    deadline: Cell<Option<FrameDeadline>>,
    /// Whether the next tick draws nothing, so the present queue drains.
    skip_tick: Cell<bool>,
}

impl FrameDemand {
    fn stop(&self) {
        self.active.set(false);
        self.presented.set(false);
        self.skip_tick.set(false);
    }

    fn wake(&self) -> bool {
        self.woken.set(true);
        self.active.get()
    }

    fn can_draw_early(&self) -> bool {
        self.active.get() && !self.presented.get()
    }

    fn begin_frame(&self) {
        self.woken.set(false);
        self.presented.set(false);
    }

    fn take_skip_tick(&self) -> bool {
        self.skip_tick.take()
    }

    /// Once the present queue holds a frame more than usual, only a refresh
    /// without a present can empty it, and a continuously redrawing window
    /// never has one: every frame blocks in `nextDrawable` until the tick's
    /// target time. So a frame that waited longer than half the time left
    /// until the target, and at least a quarter of a refresh, makes the next
    /// tick draw nothing.
    fn did_wait_for_drawable(&self, wait: Range<Instant>, gpu_time: Option<Duration>) {
        if !self.presented.get() {
            return;
        }
        let Some(deadline) = self.deadline.get() else {
            return;
        };
        // A GPU that needs more than a refresh per frame can't finish a frame
        // every refresh, so frames wait for drawables however short the queue
        // is, and skipping a tick would only drop a frame.
        if gpu_time.is_some_and(|gpu_time| gpu_time > deadline.interval) {
            return;
        }
        // A frame that finds every drawable in flight waits until the target
        // time, while one with a drawable to spare gets it within a fraction
        // of a millisecond. Counting at least half a refresh as left keeps a
        // frame whose CPU work ran up to or past the target from skipping a
        // tick after a short wait.
        let left = deadline.due.saturating_duration_since(wait.start);
        let threshold = left.max(deadline.interval / 2) / 2;
        if wait.end.saturating_duration_since(wait.start) > threshold {
            self.skip_tick.set(true);
        }
    }

    fn should_pause_after_frame(&self) -> bool {
        !self.presented.get() && !self.woken.get()
    }
}

/// Demand-driven `CADisplayLink` frame state shared with GPUI's frame waker so
/// that waking a paused link does not need to acquire a platform window lock.
///
/// The link pauses after any tick in which GPUI neither presented nor asked for
/// another frame, so an idle window receives no callbacks.
pub struct DisplayLinkFrames {
    link: RefCell<DisplayLink>,
    demand: FrameDemand,
}

impl DisplayLinkFrames {
    pub fn new(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self {
            link: RefCell::new(DisplayLink::new_paused(main_thread, create, callback)),
            demand: FrameDemand::default(),
        }
    }

    pub fn resume(&self) {
        self.demand.active.set(true);
        self.link.borrow().set_paused(false);
    }

    pub fn stop(&self) {
        self.demand.stop();
        self.link.borrow().set_paused(true);
    }

    pub fn invalidate(&self) {
        self.demand.stop();
        self.link.borrow().invalidate();
    }

    /// Replaces the `CADisplayLink` with a new one from `create`, keeping the
    /// frame demand and paused state.
    pub fn rebuild(&self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        self.link.borrow_mut().recreate(create);
    }

    /// Whether the owner currently lets the link tick, which it stops while the window is hidden.
    pub fn is_active(&self) -> bool {
        self.demand.active.get()
    }

    pub fn wake(&self) {
        if self.demand.wake() {
            self.link.borrow().set_paused(false);
        }
    }

    pub fn has_pending_wake(&self) -> bool {
        self.demand.woken.get()
    }

    pub fn clear_pending_wake(&self) {
        self.demand.woken.set(false);
    }

    pub fn did_present(&self) {
        self.demand.presented.set(true);
    }

    /// Whether an input-triggered draw can present immediately without
    /// presenting more than once in the current refresh interval, or in a
    /// refresh whose tick was skipped.
    pub fn can_draw_early(&self) -> bool {
        self.demand.can_draw_early()
    }

    /// Whether this tick should draw nothing so the present queue can drain,
    /// leaving GPUI's frame request to the tick after it. Clears the skip.
    pub fn take_skip_tick(&self) -> bool {
        self.demand.take_skip_tick()
    }

    pub fn begin_frame(&self) {
        self.demand.begin_frame();
        let deadline = self.link.borrow().frame_deadline();
        self.demand.deadline.set(deadline);
    }

    /// Reports when the frame this tick drew asked `nextDrawable` for a
    /// drawable and when it got one, with the GPU time of the last drawn
    /// frame that finished rendering, if any. Ignored if the tick didn't
    /// present. Draws outside ticks don't report.
    pub fn did_wait_for_drawable(&self, wait: Range<Instant>, gpu_time: Option<Duration>) {
        self.demand.did_wait_for_drawable(wait, gpu_time);
    }

    /// Ends a tick, pausing the link if GPUI neither presented nor asked for
    /// another frame while it ran. Returns whether it paused.
    pub fn end_frame(&self) -> bool {
        let pause = self.demand.should_pause_after_frame();
        if pause {
            self.link.borrow().set_paused(true);
        }
        pause
    }

    pub fn debug_state(&self) -> DisplayLinkDebugState {
        DisplayLinkDebugState {
            attached: !self.link.borrow().is_invalidated(),
            active: self.demand.active.get(),
            paused: self.link.borrow().is_paused(),
            woken: self.demand.woken.get(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_pause_only_when_gpui_neither_presents_nor_asks_again() {
        let demand = FrameDemand::default();

        demand.begin_frame();
        demand.presented.set(true);
        assert!(
            !demand.should_pause_after_frame(),
            "a frame that presented keeps the link running"
        );

        demand.begin_frame();
        demand.wake();
        assert!(
            !demand.should_pause_after_frame(),
            "a wake during the tick, like a throttled frame's retry, keeps it running"
        );

        demand.wake();
        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "a wake before the tick was served by it"
        );

        demand.presented.set(true);
        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "a present before the tick, like an input-driven frame, was not this tick's"
        );

        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "an idle tick pauses the link"
        );
    }

    #[test]
    fn early_draws_cap_at_one_present_until_next_tick() {
        let demand = FrameDemand::default();
        assert!(
            !demand.can_draw_early(),
            "an inactive link does not draw early"
        );

        demand.active.set(true);
        assert!(
            demand.can_draw_early(),
            "idle active window draws the first keypress immediately"
        );

        demand.presented.set(true);
        assert!(
            !demand.can_draw_early(),
            "a second keypress before vsync waits for the display-link tick"
        );

        demand.begin_frame();
        assert!(
            demand.can_draw_early(),
            "the next vsync tick re-allows an early draw once idle"
        );

        demand.presented.set(true);
        demand.stop();
        assert!(!demand.can_draw_early());
        demand.active.set(true);
        assert!(
            demand.can_draw_early(),
            "stopping resets the presented flag"
        );
    }

    const REFRESH_120_HZ: Duration = Duration::from_nanos(8_333_333);

    #[derive(Debug, PartialEq)]
    enum Tick {
        Skipped,
        Ran { paused: bool },
    }

    const DREW: Tick = Tick::Ran { paused: false };

    /// A tick at 120 Hz, driven the way the macOS backend drives it. `frame`
    /// is when GPUI's frame asked for a drawable, from the tick's start, and
    /// how long it waited, in microseconds; `None` if GPUI drew nothing. The
    /// last frame that finished rendering took 0.5 ms on the GPU.
    fn tick(demand: &FrameDemand, frame: Option<(u64, u64)>, wake: bool) -> Tick {
        tick_after_gpu(demand, frame, wake, 500)
    }

    /// Like [`tick`], after a frame that took `gpu_us` on the GPU.
    fn tick_after_gpu(
        demand: &FrameDemand,
        frame: Option<(u64, u64)>,
        wake: bool,
        gpu_us: u64,
    ) -> Tick {
        if demand.take_skip_tick() {
            return Tick::Skipped;
        }
        let start = Instant::now();
        demand.begin_frame();
        demand.deadline.set(Some(FrameDeadline {
            interval: REFRESH_120_HZ,
            due: start + REFRESH_120_HZ,
        }));
        if wake {
            demand.wake();
        }
        if let Some((asked_us, wait_us)) = frame {
            demand.presented.set(true);
            let asked = start + Duration::from_micros(asked_us);
            demand.did_wait_for_drawable(
                asked..asked + Duration::from_micros(wait_us),
                Some(Duration::from_micros(gpu_us)),
            );
        }
        Tick::Ran {
            paused: demand.should_pause_after_frame(),
        }
    }

    #[test]
    fn a_frame_that_waits_for_a_drawable_skips_the_next_tick() {
        let demand = FrameDemand::default();
        demand.active.set(true);

        assert_eq!(tick(&demand, Some((500, 200)), true), DREW);
        // Less than half the 7.8 ms left until the target time.
        assert_eq!(tick(&demand, Some((500, 3_000)), true), DREW);
        assert_eq!(
            tick(&demand, Some((500, 200)), true),
            DREW,
            "the tick after a short wait draws"
        );
        // The present queue holds a frame more than usual, so every drawable
        // is in flight and the frame waits until the target time.
        assert_eq!(tick(&demand, Some((500, 7_800)), true), DREW);
        assert_eq!(
            tick(&demand, None, false),
            Tick::Skipped,
            "the tick after a wait until the target draws nothing, so the queue drains"
        );
        assert!(demand.woken.get(), "GPUI's frame request stays pending");
        assert!(
            !demand.can_draw_early(),
            "an input-driven frame doesn't present in the skipped refresh either"
        );
        assert_eq!(
            tick(&demand, Some((500, 200)), true),
            DREW,
            "the tick after it draws the pending frame"
        );
        assert_eq!(tick(&demand, Some((500, 200)), true), DREW);
    }

    #[test]
    fn a_frame_with_long_cpu_work_skips_after_waiting_out_the_refresh() {
        let demand = FrameDemand::default();
        demand.active.set(true);

        // Every drawable is in flight, so a frame that asks 6 ms into the
        // tick waits the 2.3 ms left until the target time.
        assert_eq!(tick(&demand, Some((6_000, 2_300)), true), DREW);
        assert_eq!(tick(&demand, None, false), Tick::Skipped);

        // A frame that asks for a drawable past the target time.
        assert_eq!(tick(&demand, Some((9_000, 1_000)), true), DREW);
        assert_eq!(
            tick(&demand, Some((500, 200)), true),
            DREW,
            "the tick after a frame late on the CPU and a short wait draws"
        );
    }

    #[test]
    fn a_skipped_tick_keeps_the_link_running_until_an_idle_tick() {
        let demand = FrameDemand::default();
        demand.active.set(true);

        // The last frame of an animation waited for a drawable.
        assert_eq!(tick(&demand, Some((500, 7_800)), false), DREW);
        assert_eq!(
            tick(&demand, None, false),
            Tick::Skipped,
            "a skipped tick doesn't pause the link"
        );
        assert_eq!(
            tick(&demand, None, false),
            Tick::Ran { paused: true },
            "the idle tick after it does"
        );
    }

    #[test]
    fn a_gpu_bound_window_does_not_skip_ticks() {
        let demand = FrameDemand::default();
        demand.active.set(true);

        // Each frame takes the GPU 9 ms, more than a refresh, so every frame
        // waits for a drawable with nothing queued ahead of it.
        let ticks: Vec<Tick> = (0..6)
            .map(|_| tick_after_gpu(&demand, Some((500, 7_800)), true, 9_000))
            .collect();
        assert_eq!(ticks, [DREW, DREW, DREW, DREW, DREW, DREW]);
    }

    #[test]
    fn a_fast_gpu_skips_after_every_long_wait() {
        let demand = FrameDemand::default();
        demand.active.set(true);

        let ticks: Vec<Tick> = (0..6)
            .map(|_| tick(&demand, Some((500, 7_800)), true))
            .collect();
        assert_eq!(
            ticks,
            [
                DREW,
                Tick::Skipped,
                DREW,
                Tick::Skipped,
                DREW,
                Tick::Skipped
            ]
        );
    }

    #[test]
    fn a_tick_that_did_not_present_ignores_an_earlier_wait() {
        let demand = FrameDemand::default();
        demand.active.set(true);
        let start = Instant::now();

        demand.begin_frame();
        demand.deadline.set(Some(FrameDeadline {
            interval: REFRESH_120_HZ,
            due: start + REFRESH_120_HZ,
        }));
        demand.did_wait_for_drawable(start..start + Duration::from_millis(8), None);
        assert!(!demand.take_skip_tick());
    }

    #[test]
    fn stopping_clears_a_pending_skip() {
        let demand = FrameDemand::default();
        demand.active.set(true);

        assert_eq!(tick(&demand, Some((500, 7_800)), true), DREW);
        demand.stop();
        demand.active.set(true);
        assert_eq!(
            tick(&demand, Some((500, 200)), true),
            DREW,
            "a restarted link draws on its first tick"
        );
    }

    #[test]
    fn a_tick_deadline_comes_from_its_target_time() {
        let now = Instant::now();
        // Seconds exact in binary: a 7.8125 ms refresh at a reduced frame
        // rate, while `duration` reports the display's fastest, 3.90625 ms.
        assert_eq!(
            FrameDeadline::new(1.0, 1.0078125, 0.00390625, 1.001953125, now),
            Some(FrameDeadline {
                interval: Duration::from_nanos(7_812_500),
                due: now + Duration::from_nanos(5_859_375),
            })
        );
        assert_eq!(
            FrameDeadline::new(1.0, 1.0, 0.00390625, 1.0, now).map(|deadline| deadline.interval),
            Some(Duration::from_nanos(3_906_250)),
            "without a target time after the timestamp, `duration` gives the interval"
        );
        assert_eq!(
            FrameDeadline::new(1.0, 1.0078125, 0.00390625, 1.5, now).map(|deadline| deadline.due),
            Some(now),
            "a tick past its target time is due at once"
        );
        assert_eq!(
            FrameDeadline::new(0.0, 0.0, 0.0, 1.0, now),
            None,
            "a link that hasn't fired reports no interval"
        );

        let demand = FrameDemand::default();
        demand.active.set(true);
        demand.begin_frame();
        demand.presented.set(true);
        demand.did_wait_for_drawable(now..now + Duration::from_millis(8), None);
        assert!(
            !demand.take_skip_tick(),
            "without a deadline, a long wait doesn't skip a tick"
        );
    }
}
