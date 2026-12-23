use crate::{
    Action, AnyWindowHandle, App, AppContext, ApplicationHandle, AssetSource, Bounds, Entity,
    Global, GlobalContext, InputEvent, Keystroke, Modifiers, MouseButton, Pixels, Platform, Point,
    Render, Result, Size, TestBackgroundExecutorExt as _, VisualTestPlatform, Window, WindowBounds,
    WindowHandle, WindowOptions,
    app::{test_context::start_test_app, test_input},
};
use gpui_scheduler::TestRuntime;
use std::{rc::Rc, sync::Arc, time::Duration};

/// A test context that uses native windows and rendering instead of mocked rendering.
/// This is used for visual tests that need to capture actual screenshots.
///
/// Unlike `TestAppContext` which uses `TestPlatform` with mocked rendering,
/// `VisualTestAppContext` wraps the platform's real backend, such as
/// `gpui_platform::visual_test_platform()`, to produce actual rendered output. Construct it on
/// the main thread. Linux and FreeBSD need a Wayland or X11 display.
///
/// The backend's crate must be built with its `test-support` feature, which
/// `gpui_platform/test-support` turns on.
///
/// Windows created through this context are positioned off-screen (at coordinates like -10000, -10000)
/// where the platform lets applications choose a position. Screenshots come from GPUI's own render through
/// [`Window::render_to_image`], not from the compositor, so they don't need the window on screen.
#[derive(Clone)]
pub struct VisualTestAppContext {
    /// Declared before `app`, so that tasks release their entity handles before
    /// the app checks for leaked ones.
    _runtime: Rc<TestRuntime>,
    app: ApplicationHandle,
    platform: Rc<VisualTestPlatform>,
}

impl VisualTestAppContext {
    /// The embedded application driven by this context.
    pub fn application_handle(&self) -> &ApplicationHandle {
        &self.app
    }

    /// The native platform wrapper driving this application.
    pub fn platform(&self) -> &VisualTestPlatform {
        &self.platform
    }

    /// Creates a new `VisualTestAppContext` with the platform's real rendering
    /// and deterministic task scheduling.
    ///
    /// This provides:
    /// - Real GPU rendering for accurate screenshots
    /// - Deterministic task scheduling
    /// - Controllable time via `advance_clock`
    ///
    /// Note: This uses a no-op asset source, so SVG icons won't render.
    /// Use `with_asset_source` to provide real assets for icon rendering.
    pub fn new(platform: Rc<dyn Platform>) -> Self {
        Self::with_asset_source(platform, Arc::new(()))
    }

    /// Creates a new `VisualTestAppContext` with a custom asset source.
    ///
    /// Use this when you need SVG icons to render properly in visual tests.
    /// Pass the real `Assets` struct to enable icon rendering.
    pub fn with_asset_source(
        platform: Rc<dyn Platform>,
        asset_source: Arc<dyn AssetSource>,
    ) -> Self {
        let runtime = Rc::new(crate::test::new_runtime(crate::test::default_seed()));
        let platform = Rc::new(VisualTestPlatform::new(
            platform,
            runtime.scheduler().foreground().into(),
        ));
        let app = start_test_app(platform.clone(), asset_source);
        Self {
            _runtime: runtime,
            app,
            platform,
        }
    }

    /// Opens a window positioned off-screen for invisible rendering.
    ///
    /// The window is requested at (-10000, -10000) so it's not visible on any display. Wayland
    /// ignores the position, but never shows a window that hasn't presented a frame. An X11
    /// window manager may move the window onto a display.
    /// [`Self::capture_screenshot`] still captures it, since it renders the window's scene
    /// to a texture.
    ///
    /// # Arguments
    /// * `size` - The size of the window to create
    /// * `build_root` - A closure that builds the root view for the window
    pub fn open_offscreen_window<V: Render + 'static>(
        &mut self,
        size: Size<Pixels>,
        build_root: impl FnOnce(&mut Window, &mut App) -> Entity<V>,
    ) -> Result<WindowHandle<V>> {
        use crate::{point, px};

        let bounds = Bounds {
            origin: point(px(-10000.0), px(-10000.0)),
            size,
        };

        self.app.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                focus: false,
                show: true,
                ..Default::default()
            },
            build_root,
        )
    }

    /// Opens an off-screen window with default size (1280x800).
    pub fn open_offscreen_window_default<V: Render + 'static>(
        &mut self,
        build_root: impl FnOnce(&mut Window, &mut App) -> Entity<V>,
    ) -> Result<WindowHandle<V>> {
        use crate::{px, size};
        self.open_offscreen_window(size(px(1280.0), px(800.0)), build_root)
    }

    /// Runs all pending foreground and background tasks until there's nothing left to do.
    /// This is essential for processing async operations like tooltip timers.
    pub fn run_until_parked(&self) {
        self.app.background_executor().run_until_parked();
    }

    /// Advances the simulated clock by the given duration and processes any tasks
    /// that become ready. This is essential for testing time-based behaviors like
    /// tooltip delays.
    pub fn advance_clock(&self, duration: Duration) {
        self.app.background_executor().advance_clock(duration);
    }

    /// Updates the app state.
    pub fn update<R>(&mut self, f: impl FnOnce(&mut App) -> R) -> R {
        self.app.update(f)
    }

    /// Reads from the app state.
    pub fn read<R>(&self, f: impl FnOnce(&App) -> R) -> R {
        self.app.read(f)
    }

    /// Checks if a global of type G exists.
    pub fn has_global<G: Global>(&self) -> bool {
        self.read(App::has_global::<G>)
    }

    /// Sets a global value.
    pub fn set_global<G: Global>(&mut self, global: G) {
        self.update(|cx| cx.set_global(global));
    }

    /// Updates a global value.
    pub fn update_global<G: Global, R>(&mut self, f: impl FnOnce(&mut G, &mut App) -> R) -> R {
        self.update(|cx| cx.update_global(f))
    }

    /// Simulates a sequence of keystrokes on the given window.
    ///
    /// Keystrokes are separated by whitespace, e.g., "cmd-p escape".
    #[track_caller]
    pub fn simulate_keystrokes(&mut self, window: AnyWindowHandle, keystrokes: &str) {
        let os = self.read(|cx| cx.platform_info().os);
        for source in keystrokes.split_whitespace() {
            self.dispatch_keystroke(window, test_input::parse_keystroke(source, os));
        }
        self.run_until_parked();
    }

    /// Presses and releases a key in a window.
    #[track_caller]
    pub fn dispatch_keystroke(&mut self, window: AnyWindowHandle, keystroke: Keystroke) {
        test_input::dispatch_keystroke(self, window, keystroke);
    }

    /// Simulates typing text input on the given window.
    #[track_caller]
    pub fn simulate_input(&mut self, window: AnyWindowHandle, input: &str) {
        for keystroke in test_input::text(input) {
            self.dispatch_keystroke(window, keystroke);
        }
        self.run_until_parked();
    }

    /// Simulates a mouse move event.
    #[track_caller]
    pub fn simulate_mouse_move(
        &mut self,
        window: AnyWindowHandle,
        position: Point<Pixels>,
        button: impl Into<Option<MouseButton>>,
        modifiers: Modifiers,
    ) {
        self.simulate_event(
            window,
            test_input::mouse_move(position, button.into(), modifiers),
        );
    }

    /// Simulates a mouse down event.
    #[track_caller]
    pub fn simulate_mouse_down(
        &mut self,
        window: AnyWindowHandle,
        position: Point<Pixels>,
        button: MouseButton,
        modifiers: Modifiers,
    ) {
        self.simulate_event(window, test_input::mouse_down(position, button, modifiers));
    }

    /// Simulates a mouse up event.
    #[track_caller]
    pub fn simulate_mouse_up(
        &mut self,
        window: AnyWindowHandle,
        position: Point<Pixels>,
        button: MouseButton,
        modifiers: Modifiers,
    ) {
        self.simulate_event(window, test_input::mouse_up(position, button, modifiers));
    }

    /// Simulates a click (mouse down followed by mouse up).
    #[track_caller]
    pub fn simulate_click(
        &mut self,
        window: AnyWindowHandle,
        position: Point<Pixels>,
        modifiers: Modifiers,
    ) {
        self.simulate_mouse_down(window, position, MouseButton::Left, modifiers);
        self.simulate_mouse_up(window, position, MouseButton::Left, modifiers);
    }

    /// Redraws a dirty window before dispatching input, then drains ready tasks.
    #[track_caller]
    pub fn simulate_event<E: InputEvent>(&mut self, window: AnyWindowHandle, event: E) {
        self.update_window(window, |_, window, cx| {
            window.draw_if_dirty(cx);
            window.dispatch_event(event.to_platform_input(), cx);
        })
        .expect("failed to dispatch input event to test window");
        self.run_until_parked();
    }

    /// Redraws a dirty window before dispatching to the focused node, then drains ready tasks.
    #[track_caller]
    pub fn dispatch_action(&mut self, window: AnyWindowHandle, action: impl Action) {
        test_input::dispatch_action(self, window, action);
        self.run_until_parked();
    }

    /// Polls every 10 ms of test time, including at the deadline.
    pub async fn wait_for<T: 'static>(
        &mut self,
        entity: &Entity<T>,
        predicate: impl Fn(&T) -> bool,
        timeout: Duration,
    ) -> Result<()> {
        crate::test::wait_for(self.app.background_executor(), timeout, || {
            self.read(|cx| predicate(entity.read(cx)))
        })
        .await
    }

    /// Captures a screenshot of the specified window using direct texture capture.
    ///
    /// This renders the scene to an offscreen texture and reads the pixels directly,
    /// which does not require the window to be visible on screen.
    #[cfg(any(test, feature = "test-support"))]
    pub fn capture_screenshot(&mut self, window: AnyWindowHandle) -> Result<crate::BgraImage> {
        self.update_window(window, |_, window, cx| window.capture_screenshot(cx))?
    }

    /// Waits 32 ms of test time and drains ready tasks, not necessarily all animations.
    pub async fn wait_for_animations(&self) {
        self.app
            .background_executor()
            .timer(Duration::from_millis(32))
            .await;
        self.run_until_parked();
    }
}

impl AppContext for VisualTestAppContext {
    fn read_app<R>(&self, read: impl FnOnce(&App) -> R) -> R {
        self.app.read(read)
    }
    fn update_app<R>(&mut self, update: impl FnOnce(&mut App) -> R) -> R {
        self.app.update(update)
    }
}

#[cfg(test)]
mod tests {
    use super::VisualTestAppContext;
    use crate::{AppContext as _, Empty, Modifiers, platform::TestPlatform, point, px};

    #[test]
    #[should_panic(expected = "failed to dispatch input event to test window: window not found")]
    fn visual_click_on_a_closed_window_panics_but_screenshot_returns_an_error() {
        let runtime = crate::test::new_runtime(0);
        let mut cx =
            VisualTestAppContext::new(TestPlatform::new(runtime.scheduler().foreground().into()));
        let window = cx
            .open_offscreen_window_default(|_, app| app.new(|_| Empty))
            .expect("open visual test window")
            .into();
        cx.update_window(window, |_, window, _| window.remove_window())
            .expect("close visual test window");
        assert!(cx.capture_screenshot(window).is_err());
        cx.simulate_click(window, point(px(10.), px(10.)), Modifiers::none());
    }

    #[test]
    fn last_visual_context_cancels_pending_tasks_before_the_leak_check() {
        let platform_runtime = crate::test::new_runtime(0);
        let mut cx = VisualTestAppContext::new(TestPlatform::new(
            platform_runtime.scheduler().foreground().into(),
        ));
        let entity = cx.new(|_| ());
        let (wake, woken) = futures::channel::oneshot::channel::<()>();
        cx.application_handle()
            .foreground_executor()
            .spawn(async move {
                woken.await.ok();
                drop(entity);
            })
            .detach();
        cx.run_until_parked();

        let clone = cx.clone();
        drop(cx);
        assert!(!wake.is_canceled());
        drop(clone);
        assert!(wake.is_canceled());
    }
}
