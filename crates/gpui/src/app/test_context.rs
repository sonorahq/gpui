use crate::{
    Action, AnyWindowHandle, App, AppContext, Application, ApplicationHandle, AssetSource,
    AsyncApp, AvailableSpace, BackgroundExecutor, Bounds, Capslock, Element, Empty, EventEmitter,
    ForegroundExecutor, Global, GlobalContext, InputEvent, Keystroke, Modifiers,
    ModifiersChangedEvent, MouseButton, Observation, Pixels, Platform, PlatformHeadlessRenderer,
    PlatformTextSystem, Point, Render, Result, Size, Task, TextSystem, Window, WindowBounds,
    WindowContext, WindowHandle, WindowOptions, WindowVisibility,
    app::test_input,
    platform::{TestPlatform, TestWindow},
};
use anyhow::{anyhow, bail};
use futures::StreamExt;
use gpui_scheduler::{TestRuntime, TestScheduler};

use std::{future::Future, rc::Rc, sync::Arc, time::Duration};

pub(super) fn start_test_app(
    platform: Rc<dyn Platform>,
    assets: Arc<dyn AssetSource>,
) -> ApplicationHandle {
    Application::with_platform(platform)
        .with_shared_assets(assets)
        .with_http_client(http_client::FakeHttpClient::with_404_response())
        .with_quit_mode(crate::QuitMode::Explicit)
        .run_embedded(|_| {})
}

pub(super) fn test_window_options(bounds: Bounds<Pixels>) -> WindowOptions {
    WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        ..Default::default()
    }
}

enum TestSchedule {
    Standalone(Option<u64>),
    Shared {
        scheduler: Arc<TestScheduler>,
        runtime: Option<Rc<TestRuntime>>,
        fn_name: Option<&'static str>,
    },
}

/// Configures a test application with its own foreground session.
pub struct TestAppBuilder {
    schedule: TestSchedule,
    assets: Arc<dyn AssetSource>,
    text_system: Arc<dyn PlatformTextSystem>,
    renderer_factory: Option<Rc<crate::platform::HeadlessRendererFn>>,
}

impl TestAppBuilder {
    fn new(schedule: TestSchedule) -> Self {
        Self {
            schedule,
            assets: Arc::new(()),
            text_system: Arc::new(crate::NoopTextSystem),
            renderer_factory: None,
        }
    }

    /// Selects an independent scheduler, replacing any shared scheduler.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.schedule = TestSchedule::Standalone(Some(seed));
        self
    }

    /// Joins an existing scheduler in a fresh session, replacing any seed.
    /// Keep the [`TestRuntime`] or context that owns the scheduler alive: the new
    /// app doesn't. To share ownership, use [`TestAppContext::new_app_builder`].
    pub fn with_scheduler(mut self, scheduler: Arc<TestScheduler>) -> Self {
        self.schedule = TestSchedule::Shared {
            scheduler,
            runtime: None,
            fn_name: None,
        };
        self
    }

    /// Supplies assets to the embedded application.
    pub fn with_assets(mut self, assets: Arc<dyn AssetSource>) -> Self {
        self.assets = assets;
        self
    }

    /// Replaces the default no-op text system.
    pub fn with_text_system(mut self, text_system: Arc<dyn PlatformTextSystem>) -> Self {
        self.text_system = text_system;
        self
    }

    /// Creates a headless renderer for each window when it opens.
    pub fn with_renderer_factory(
        mut self,
        factory: impl Fn() -> Result<Option<Box<dyn PlatformHeadlessRenderer>>> + 'static,
    ) -> Self {
        self.renderer_factory = Some(Rc::new(factory));
        self
    }

    /// Starts the configured application.
    pub fn build(self) -> TestAppContext {
        let (scheduler, runtime, fn_name) = match self.schedule {
            TestSchedule::Standalone(seed) => {
                let runtime =
                    crate::test::new_runtime(seed.unwrap_or_else(crate::test::default_seed));
                (runtime.scheduler().clone(), Some(Rc::new(runtime)), None)
            }
            TestSchedule::Shared {
                scheduler,
                runtime,
                fn_name,
            } => (scheduler, runtime, fn_name),
        };
        let test_platform = TestPlatform::with_resources(
            scheduler.foreground().into(),
            self.text_system,
            self.renderer_factory,
        );
        let app = start_test_app(test_platform.clone(), self.assets);
        TestAppContext {
            runtime,
            scheduler,
            test_platform,
            fn_name,
            app,
        }
    }
}

/// Drives an embedded application on the deterministic test platform.
/// `#[gpui::test]` shuts down the applications it supplies. For manually
/// created apps, see [`Self::quit`]. Dropping a context doesn't request shutdown.
///
/// A context from [`Self::single`] or [`Self::builder`] owns its scheduler
/// together with its clones and the peers that [`Self::new_app`] creates.
/// Dropping the last of them cancels all pending tasks without running them, even
/// if an [`ApplicationHandle`] or executor remains.
#[derive(Clone)]
pub struct TestAppContext {
    /// `None` if the test harness or another context owns the scheduler.
    /// Declared before `app`, so that tasks release their entity handles before
    /// the app checks for leaked ones.
    runtime: Option<Rc<TestRuntime>>,
    scheduler: Arc<TestScheduler>,
    test_platform: Rc<TestPlatform>,
    fn_name: Option<&'static str>,
    app: ApplicationHandle,
}

impl AppContext for TestAppContext {
    fn read_app<R>(&self, read: impl FnOnce(&App) -> R) -> R {
        self.read(read)
    }

    fn update_app<R>(&mut self, update: impl FnOnce(&mut App) -> R) -> R {
        self.update(update)
    }
}

impl TestAppContext {
    /// The embedded application driven by this context.
    pub fn application_handle(&self) -> &ApplicationHandle {
        &self.app
    }

    /// Returns the scheduler shared by the app and its test dependencies.
    /// Use `scheduler().foreground()` for a separate foreground session.
    pub fn scheduler(&self) -> &Arc<TestScheduler> {
        &self.scheduler
    }

    /// Configures a standalone app. The seed defaults to `SEED` or zero.
    pub fn builder() -> TestAppBuilder {
        TestAppBuilder::new(TestSchedule::Standalone(None))
    }

    #[doc(hidden)]
    pub fn for_test(scheduler: &Arc<TestScheduler>, name: &'static str) -> Self {
        TestAppBuilder::new(TestSchedule::Shared {
            scheduler: scheduler.clone(),
            runtime: None,
            fn_name: Some(name),
        })
        .build()
    }

    /// Create a single TestAppContext, for non-multi-client tests
    pub fn single() -> Self {
        Self::builder().build()
    }

    /// The name of the test function that created this `TestAppContext`
    pub fn test_function_name(&self) -> Option<&'static str> {
        self.fn_name
    }

    /// Starts another app in a fresh foreground session on this scheduler.
    pub fn new_app(&self) -> TestAppContext {
        self.new_app_builder().build()
    }

    /// Configures another app on this scheduler with default assets, text system and no renderer.
    pub fn new_app_builder(&self) -> TestAppBuilder {
        TestAppBuilder::new(TestSchedule::Shared {
            scheduler: self.scheduler.clone(),
            runtime: self.runtime.clone(),
            fn_name: self.fn_name,
        })
    }

    /// Requests shutdown through the platform. Call [`Self::run_until_parked`]
    /// outside app access to process the request. Test macros do both at teardown.
    pub fn quit(&self) {
        self.platform().quit();
    }

    /// Returns an executor (for running tasks in the background)
    pub fn executor(&self) -> BackgroundExecutor {
        self.background_executor().clone()
    }

    /// Returns the application's background executor without cloning it.
    pub fn background_executor(&self) -> &BackgroundExecutor {
        self.app.background_executor()
    }

    /// Returns an executor (for running tasks on the main thread)
    pub fn foreground_executor(&self) -> &ForegroundExecutor {
        self.app.foreground_executor()
    }

    /// Gives you an `&mut App` for the duration of the closure
    pub fn update<R>(&self, f: impl FnOnce(&mut App) -> R) -> R {
        self.app.update(f)
    }

    /// Gives you an `&App` for the duration of the closure
    pub fn read<R>(&self, f: impl FnOnce(&App) -> R) -> R {
        self.app.read(f)
    }

    /// Adds a new window. The Window will always be backed by a `TestWindow` which
    /// can be retrieved with `self.platform().window(handle.into())`.
    pub fn add_window<F, V>(&mut self, build_window: F) -> WindowHandle<V>
    where
        F: FnOnce(&mut Window, &mut Context<V>) -> V,
        V: 'static + Render,
    {
        let bounds = self.read(|cx| Bounds::maximized(None, cx));
        self.open_window_with_bounds(bounds, build_window)
    }

    /// Opens a new window with a specific size.
    ///
    /// Unlike `add_window` which uses maximized bounds, this allows controlling
    /// the window dimensions, which is important for layout-sensitive tests.
    pub fn open_window<F, V>(
        &mut self,
        window_size: Size<Pixels>,
        build_window: F,
    ) -> WindowHandle<V>
    where
        F: FnOnce(&mut Window, &mut Context<V>) -> V,
        V: 'static + Render,
    {
        self.open_window_with_bounds(Bounds::new(Point::default(), window_size), build_window)
    }

    fn open_window_with_bounds<V: Render + 'static>(
        &self,
        bounds: Bounds<Pixels>,
        build_window: impl FnOnce(&mut Window, &mut Context<V>) -> V,
    ) -> WindowHandle<V> {
        self.app
            .open_window(test_window_options(bounds), |window, cx| {
                cx.new(|cx| build_window(window, cx))
            })
            .expect("failed to open test window")
    }

    /// Adds a new window with no content.
    pub fn add_empty_window(&mut self) -> VisualTestContext {
        self.add_window_view(|_, _| Empty).1
    }

    /// Adds a new window, and returns its root view and a `VisualTestContext` which can be used
    /// as a `Window` and `App` for the rest of the test. Typically you would shadow this context with
    /// the returned one. `let (view, mut cx) = cx.add_window_view(...);`
    pub fn add_window_view<F, V>(&mut self, build_root_view: F) -> (Entity<V>, VisualTestContext)
    where
        F: FnOnce(&mut Window, &mut Context<V>) -> V,
        V: 'static + Render,
    {
        let window = self.add_window(build_root_view);
        let view = window
            .entity(self)
            .expect("failed to read test window root");
        let cx = VisualTestContext::from_window(window.into(), self);
        (view, cx)
    }

    /// returns the TextSystem
    pub fn text_system(&self) -> &Arc<TextSystem> {
        self.app.text_system()
    }

    /// Returns the simulated platform for this app without borrowing [`App`].
    pub fn platform(&self) -> &TestPlatform {
        &self.test_platform
    }

    /// Returns all windows open in the test.
    pub fn windows(&self) -> Vec<AnyWindowHandle> {
        self.read(App::windows)
    }

    /// Run the given task on the main thread.
    #[track_caller]
    pub fn spawn<Fut, R>(&self, f: impl FnOnce(AsyncApp) -> Fut) -> Task<R>
    where
        Fut: Future<Output = R> + 'static,
        R: 'static,
    {
        self.foreground_executor().spawn(f(self.to_async()))
    }

    /// Runs synchronous work on the test thread by default. If the closure must
    /// wait for another scheduled task, call `cx.executor().allow_blocking_threads()`
    /// first (native tests only). Enabling parking alone does not move the closure.
    #[track_caller]
    pub fn spawn_blocking<R: Send + 'static>(
        &self,
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Task<R> {
        self.background_executor().spawn_blocking(work)
    }

    /// true if the given global is defined
    pub fn has_global<G: Global>(&self) -> bool {
        self.read(App::has_global::<G>)
    }

    /// runs the given closure with a reference to the global (if set)
    pub fn try_read_global<G: Global, R>(&self, read: impl FnOnce(&G, &App) -> R) -> Option<R> {
        self.read(|app| Some(read(app.try_global()?, app)))
    }

    /// sets the global in this context.
    pub fn set_global<G: Global>(&mut self, global: G) {
        self.update(|cx| cx.set_global(global))
    }

    /// updates the global in this context. (panics if `has_global` would return false)
    pub fn update_global<G: Global, R>(&mut self, update: impl FnOnce(&mut G, &mut App) -> R) -> R {
        self.update(|cx| cx.update_global(update))
    }

    /// Returns an `AsyncApp` which can be used to run tasks that expect to be on a background
    /// thread on the current thread in tests.
    pub fn to_async(&self) -> AsyncApp {
        self.app.to_async()
    }

    /// Drain ready tasks without delivering display ticks or advancing time.
    pub fn run_until_parked(&self) {
        self.scheduler.run();
    }

    /// Deliver one display tick to each scheduled window in this app.
    ///
    /// Returns whether any tick was delivered. This does not drain tasks or advance
    /// time. Follow-up frames wait for another tick. To target just one window,
    /// use [`TestWindow::simulate_scheduled_frame`].
    pub fn run_frame(&self) -> bool {
        self.platform()
            .dispatch_pending_frames(|| true, TestWindow::simulate_scheduled_frame)
    }

    /// Drain ready tasks, deliver one display tick, then drain tasks started by it.
    ///
    /// Like [`Self::run_frame`], this ticks only scheduled windows in this app.
    /// It does not advance virtual time or deliver follow-up frames.
    pub fn run_until_parked_with_frame(&self) {
        self.run_until_parked();
        if self.run_frame() {
            self.run_until_parked();
        }
    }

    /// Redraws a dirty window before dispatching to the focused node, then drains ready tasks.
    #[track_caller]
    pub fn dispatch_action<A>(&mut self, window: AnyWindowHandle, action: A)
    where
        A: Action,
    {
        test_input::dispatch_action(self, window, action);
        self.run_until_parked()
    }

    /// Types a whitespace-separated sequence of keystrokes, such as `"cmd-k left"`,
    /// and runs the background executor until it's parked.
    #[track_caller]
    pub fn simulate_keystrokes(&mut self, window: AnyWindowHandle, keystrokes: &str) {
        let os = self.read(|cx| cx.platform_info().os);
        for source in keystrokes.split_whitespace() {
            self.dispatch_keystroke(window, test_input::parse_keystroke(source, os));
        }

        self.run_until_parked()
    }

    /// Types literal text one character at a time, then drains ready tasks.
    #[track_caller]
    pub fn simulate_input(&mut self, window: AnyWindowHandle, input: &str) {
        for keystroke in test_input::text(input) {
            self.dispatch_keystroke(window, keystroke);
        }

        self.run_until_parked()
    }

    /// Presses and releases a key without pumping the scheduler. To hold a key down,
    /// pass a [`KeyDownEvent`](crate::KeyDownEvent) to [`VisualTestContext::simulate_event`].
    #[track_caller]
    pub fn dispatch_keystroke(&mut self, window: AnyWindowHandle, keystroke: Keystroke) {
        test_input::dispatch_keystroke(self, window, keystroke);
    }

    /// Returns a stream of notifications whenever the entity calls [`Context::notify`].
    /// The stream drains and ends when the entity is released. Dropping it unsubscribes.
    pub fn notifications<T: 'static>(&mut self, entity: &Entity<T>) -> Observation<()> {
        crate::observe(entity, self)
    }

    /// Returns a stream of events emitted by the given entity.
    /// The stream drains and ends when the entity is released. Dropping it unsubscribes.
    pub fn events<Evt, T: 'static + EventEmitter<Evt>>(
        &mut self,
        entity: &Entity<T>,
    ) -> Observation<Evt>
    where
        Evt: 'static + Clone,
    {
        let (tx, rx) = async_channel::unbounded();
        let subscription = self.update(|cx| {
            cx.subscribe(entity, move |_, event: &Evt, _| {
                let _ = tx.try_send(event.clone());
            })
        });
        Observation::new(rx, subscription)
    }

    /// Runs until the given condition becomes true. (Prefer `run_until_parked` if you
    /// don't need to jump in at a specific time).
    pub async fn condition<T: 'static>(
        &mut self,
        entity: &Entity<T>,
        mut predicate: impl FnMut(&mut T, &mut Context<T>) -> bool,
    ) {
        let timer = self.executor().timer(Duration::from_secs(3));
        let mut notifications = self.notifications(entity);

        use futures::FutureExt as _;
        use futures_concurrency::future::Race as _;

        (
            async {
                loop {
                    if entity.update(self, &mut predicate) {
                        return Ok(());
                    }

                    if notifications.next().await.is_none() {
                        bail!("entity dropped")
                    }
                }
            },
            timer.map(|_| Err(anyhow!("condition timed out"))),
        )
            .race()
            .await
            .unwrap();
    }
}

use derive_more::{Deref, DerefMut};

use super::{Context, Entity};
#[derive(Deref, DerefMut, Clone)]
/// Drives one simulated window and keeps its application alive.
pub struct VisualTestContext {
    #[deref]
    #[deref_mut]
    /// The shared test application, also accessible via `Deref`.
    pub cx: TestAppContext,
    window: AnyWindowHandle,
}

impl VisualTestContext {
    /// Provides a `Window` and `App` for the duration of the closure.
    pub fn update<R>(&mut self, f: impl FnOnce(&mut Window, &mut App) -> R) -> R {
        self.cx
            .update_window(self.window, |_, window, cx| f(window, cx))
            .expect("failed to update test window")
    }

    /// Creates a new VisualTestContext. You would typically shadow the passed in
    /// TestAppContext with this, as this is typically more useful.
    /// `let cx = VisualTestContext::from_window(window, cx);`
    pub fn from_window(window: AnyWindowHandle, cx: &TestAppContext) -> Self {
        Self {
            cx: cx.clone(),
            window,
        }
    }

    /// Returns this window's simulated platform handle. Panics if the window closed.
    #[track_caller]
    pub fn platform_window(&self) -> TestWindow {
        self.platform().expect_window(self.window)
    }

    /// Dispatch the action to the currently focused node.
    #[track_caller]
    pub fn dispatch_action<A>(&mut self, action: A)
    where
        A: Action,
    {
        self.cx.dispatch_action(self.window, action)
    }

    /// Read the title off the window (set by `Window#set_window_title`)
    #[track_caller]
    pub fn window_title(&self) -> Option<String> {
        self.platform_window().title()
    }

    /// Read the document path off the window (set by `Window#set_document_path`)
    #[track_caller]
    pub fn document_path(&self) -> Option<std::path::PathBuf> {
        self.platform_window().document_path()
    }

    /// Read the last previewed file and its dismiss keystrokes off the window
    /// (set by `Window#preview_file`)
    #[track_caller]
    pub fn previewed_file(&self) -> Option<(std::path::PathBuf, Vec<crate::KeybindingKeystroke>)> {
        self.platform_window().previewed_file()
    }

    /// Simulate a sequence of keystrokes `cx.simulate_keystrokes("cmd-p escape")`
    /// Automatically runs until parked.
    #[track_caller]
    pub fn simulate_keystrokes(&mut self, keystrokes: &str) {
        self.cx.simulate_keystrokes(self.window, keystrokes)
    }

    /// Simulate typing text `cx.simulate_input("hello")`
    /// Automatically runs until parked.
    #[track_caller]
    pub fn simulate_input(&mut self, input: &str) {
        self.cx.simulate_input(self.window, input)
    }

    /// Simulate a mouse move event to the given point
    #[track_caller]
    pub fn simulate_mouse_move(
        &mut self,
        position: Point<Pixels>,
        button: impl Into<Option<MouseButton>>,
        modifiers: Modifiers,
    ) {
        self.simulate_event(test_input::mouse_move(position, button.into(), modifiers))
    }

    /// Simulate a mouse down event to the given point
    #[track_caller]
    pub fn simulate_mouse_down(
        &mut self,
        position: Point<Pixels>,
        button: MouseButton,
        modifiers: Modifiers,
    ) {
        self.simulate_event(test_input::mouse_down(position, button, modifiers))
    }

    /// Simulate a mouse up event to the given point
    #[track_caller]
    pub fn simulate_mouse_up(
        &mut self,
        position: Point<Pixels>,
        button: MouseButton,
        modifiers: Modifiers,
    ) {
        self.simulate_event(test_input::mouse_up(position, button, modifiers))
    }

    /// Simulate a primary mouse click at the given point
    #[track_caller]
    pub fn simulate_click(&mut self, position: Point<Pixels>, modifiers: Modifiers) {
        self.simulate_mouse_down(position, MouseButton::Left, modifiers);
        self.simulate_mouse_up(position, MouseButton::Left, modifiers);
    }

    /// Simulates a precise pointer scroll, as from a trackpad.
    #[track_caller]
    pub fn simulate_scroll(&mut self, position: Point<Pixels>, delta: Point<Pixels>) {
        self.simulate_event(crate::ScrollEvent {
            position,
            delta: crate::ScrollDelta::Pixels(delta),
            modifiers: Modifiers::default(),
            touch_phase: crate::TouchPhase::Moved,
            source: crate::ScrollSource::Pointer,
            inverted: false,
        });
    }

    /// Simulate a modifiers changed event
    pub fn simulate_modifiers_change(&mut self, modifiers: Modifiers) {
        self.simulate_event(ModifiersChangedEvent {
            modifiers,
            capslock: Capslock { on: false },
        })
    }

    /// Simulate a capslock changed event
    pub fn simulate_capslock_change(&mut self, on: bool) {
        self.simulate_event(ModifiersChangedEvent {
            modifiers: Modifiers::none(),
            capslock: Capslock { on },
        })
    }

    /// Simulates the user resizing the window to the new size.
    #[track_caller]
    pub fn simulate_resize(&self, size: Size<Pixels>) {
        self.platform_window().simulate_resize(size)
    }

    /// Simulates a change in whether the platform is presenting this window.
    #[track_caller]
    pub fn simulate_visibility_change(&self, visibility: WindowVisibility) {
        self.platform_window()
            .simulate_visibility_change(visibility);
    }

    /// Simulates the window moving to a display with a different scale factor.
    #[track_caller]
    pub fn simulate_scale_factor_change(&self, scale_factor: f32) {
        self.platform_window()
            .simulate_scale_factor_change(scale_factor)
    }

    /// Returns the bounds of the element with the given debug selector.
    ///
    /// Returns `None` in builds without `debug_assertions`, which don't record
    /// selectors; see [`crate::InteractiveElement::debug_selector`].
    pub fn debug_bounds(&mut self, selector: &'static str) -> Option<Bounds<Pixels>> {
        self.update(|window, _| window.debug_bounds(selector))
    }

    /// Simulates a screen reader connecting to this window.
    #[track_caller]
    pub fn simulate_accessibility_activation(&self) {
        self.platform_window().simulate_accessibility_activation();
        self.run_until_parked();
    }

    /// Deliver pending window work before painting the element so it remains
    /// the hit-test target for the next simulated event.
    #[track_caller]
    pub fn draw<E>(
        &mut self,
        origin: Point<Pixels>,
        space: impl Into<Size<AvailableSpace>>,
        f: impl FnOnce(&mut Window, &mut App) -> E,
    ) -> (E::RequestLayoutState, E::PrepaintState)
    where
        E: Element,
    {
        self.platform_window().simulate_scheduled_frame();
        self.update(|window, cx| window.draw_element_for_test(origin, space.into(), f, cx))
    }

    /// Deliver a pending frame before platform input so hit testing uses the
    /// latest layout. Drain ready tasks after dispatch.
    ///
    /// The first mouse move hovers the window until it receives a
    /// [`MouseExitEvent`](crate::MouseExitEvent). Entering and leaving redraw the window.
    #[track_caller]
    pub fn simulate_event<E: InputEvent>(&mut self, event: E) {
        let event = event.to_platform_input();
        self.platform_window().simulate_scheduled_frame();
        // The frame callback may close the window.
        if let Some(window) = self.platform().window(self.window) {
            window.simulate_input(event);
        }
        self.run_until_parked();
    }

    /// Simulates the user blurring the window.
    #[track_caller]
    pub fn deactivate_window(&self) {
        self.platform_window();
        if Some(self.window) == self.platform().active_window() {
            self.platform().set_active_window(None)
        }
        self.run_until_parked();
    }

    /// Asks the window's close handler whether the window may close.
    #[track_caller]
    pub fn simulate_close(&self) -> bool {
        self.platform_window().simulate_should_close()
    }
}

impl AppContext for VisualTestContext {
    fn read_app<R>(&self, read: impl FnOnce(&App) -> R) -> R {
        self.cx.read(read)
    }

    fn update_app<R>(&mut self, update: impl FnOnce(&mut App) -> R) -> R {
        self.cx.update(update)
    }

    fn update_for_entity_creation<R>(&mut self, create: impl FnOnce(&mut App) -> R) -> R {
        self.update(|_, cx| create(cx))
    }
}

impl WindowContext for VisualTestContext {
    type Result<T> = T;

    fn window_handle(&self) -> AnyWindowHandle {
        self.window
    }

    fn update_context_window<R>(&mut self, update: impl FnOnce(&mut Window, &mut App) -> R) -> R {
        self.update(update)
    }

    fn update_window_entity<V: 'static, R>(
        &mut self,
        view: &Entity<V>,
        update: impl FnOnce(&mut V, &mut Window, &mut Context<V>) -> R,
    ) -> R {
        let view = view.clone();
        self.cx
            .with_window(view.entity_id(), |window, app| {
                view.update(app, |v, cx| update(v, window, cx))
            })
            .expect("entity has no current window; use `update` instead of `update_in`")
    }
}

#[cfg(test)]
mod tests {
    use crate::TestBackgroundExecutorExt as _;
    use crate::{
        App, AppContext as _, EventEmitter, PathPromptOptions, SystemNotification,
        SystemNotificationAction, SystemNotificationResponse, TestAppContext,
    };
    use futures::{FutureExt as _, StreamExt as _, stream::FusedStream as _};
    use std::cell::{Cell, RefCell};
    use std::mem::DropGuard;
    use std::path::PathBuf;
    use std::rc::Rc;

    struct StreamEmitter;
    impl EventEmitter<u32> for StreamEmitter {}

    #[gpui::test]
    fn display_change_flushes_effects(cx: &mut TestAppContext) {
        let flushed = Rc::new(Cell::new(false));
        let _subscription = cx.read(|cx| {
            let flushed = flushed.clone();
            cx.observe_displays(move |_, cx| {
                let flushed = flushed.clone();
                cx.defer(move |_| flushed.set(true));
            })
        });
        cx.platform()
            .simulate_display_added(crate::DisplayId::new(2), None);
        assert!(flushed.get());
    }

    #[gpui::test]
    fn async_subscribe_flushes_effects(cx: &mut TestAppContext) {
        let source = cx.new(|_| StreamEmitter);
        let _subscription = cx.to_async().subscribe(&source, |_, _: &u32, _| {});
        cx.read(|cx| assert!(cx.pending_effects.is_empty()));
    }

    #[test]
    fn pending_tasks_release_entities_before_a_standalone_app_checks_for_leaks() {
        let mut cx = TestAppContext::single();
        let entity = cx.new(|_| ());
        let (_wake, woken) = futures::channel::oneshot::channel::<()>();
        cx.foreground_executor()
            .spawn(async move {
                woken.await.ok();
                drop(entity);
            })
            .detach();
        cx.run_until_parked();
    }

    #[test]
    fn application_installs_callbacks_at_launch() {
        let runtime = crate::test::new_runtime(0);
        let platform = crate::TestPlatform::new(runtime.scheduler().foreground().into());
        let application = crate::Application::new_inaccessible(platform.clone());
        let text_system = application.text_system();
        let reopened = Rc::new(Cell::new(0));
        application.on_reopen(|_| panic!("replaced callback"));
        application.on_reopen({
            let reopened = reopened.clone();
            move |cx| {
                let reopened = reopened.clone();
                cx.defer(move |_| reopened.set(reopened.get() + 1));
            }
        });
        assert!(platform.app_lifecycle_callback.borrow().is_none());
        assert!(platform.reopen_callback.take().is_none());
        let launched = Rc::new(Cell::new(false));
        let flag = launched.clone();
        let handle = application.run_embedded(move |cx| {
            assert!(std::sync::Arc::ptr_eq(&text_system, cx.text_system()));
            assert!(cx.accessibility_force_disabled);
            cx.defer(move |_| flag.set(true));
        });
        assert!(launched.get());
        assert!(platform.app_lifecycle_callback.borrow().is_some());
        let mut reopen = platform.reopen_callback.take().unwrap();
        reopen();
        assert_eq!(reopened.get(), 1);
        drop(handle);
        reopen();
        assert_eq!(reopened.get(), 1);
    }

    #[test]
    fn application_receives_opened_urls() {
        let runtime = crate::test::new_runtime(0);
        let platform = crate::TestPlatform::new(runtime.scheduler().foreground().into());
        let application = crate::Application::with_platform(platform.clone());
        let opened = Rc::new(RefCell::new(Vec::new()));
        application.on_open_urls({
            let opened = opened.clone();
            move |urls| opened.borrow_mut().extend(urls)
        });
        let mut open_urls = platform
            .open_urls_callback
            .take()
            .expect("the application registers its callback");
        open_urls(vec!["example://one".into()]);
        assert_eq!(opened.take(), ["example://one"]);
    }

    #[gpui::test]
    async fn credentials_round_trip(cx: &mut TestAppContext) {
        let (key, other_key) = ("com.example.app:one", "com.example.app:two");
        let read = |key| cx.read(|cx| cx.read_credentials(key));
        let write = |key, username, password: &[u8]| {
            cx.read(|cx| cx.write_credentials(key, username, password))
        };

        assert_eq!(read(key).await.unwrap(), None);
        write(key, "alice", b"first").await.unwrap();
        write(other_key, "carol", b"other").await.unwrap();
        write(key, "bob", b"second").await.unwrap();
        assert_eq!(
            read(key).await.unwrap(),
            Some(("bob".into(), b"second".to_vec()))
        );

        cx.read(|cx| cx.delete_credentials(key)).await.unwrap();
        assert_eq!(read(key).await.unwrap(), None);
        assert_eq!(
            read(other_key).await.unwrap(),
            Some(("carol".into(), b"other".to_vec()))
        );
    }

    #[gpui::test]
    fn unavailable_and_recorded_platform_paths(cx: &mut TestAppContext) {
        let path = PathBuf::from("/tmp/revealed");
        assert_eq!(cx.platform().revealed_path(), None);
        cx.read(|cx| {
            cx.reveal_path(&path);
            assert!(cx.app_path().is_err());
            assert!(cx.path_for_auxiliary_executable("helper").is_err());
        });
        assert_eq!(cx.platform().revealed_path(), Some(path));
    }

    #[test]
    fn embedded_updates_flush_at_the_outermost_scope() {
        let runtime = crate::test::new_runtime(0);
        let platform = crate::TestPlatform::new(runtime.scheduler().foreground().into());
        let mut handle = crate::Application::with_platform(platform).run_embedded(|_| {});
        let other = handle.clone();
        let flushed = Rc::new(Cell::new(false));
        handle.update_app(|cx| {
            let flag = flushed.clone();
            cx.update_app(|cx| cx.defer(move |_| flag.set(true)));
            assert!(!flushed.get());
            let error = other
                .open_window::<crate::Empty>(Default::default(), |_, _| {
                    panic!("nested window creation should not run the builder")
                })
                .unwrap_err();
            assert!(matches!(
                error.downcast_ref(),
                Some(crate::AppAccessError::Borrowed { .. })
            ));
        });
        assert!(flushed.get());
        let mut built = false;
        handle
            .open_window(Default::default(), |_, cx| {
                built = true;
                cx.new(|_| crate::Empty)
            })
            .unwrap();
        assert!(built);
    }

    #[gpui::test]
    fn test_window_lookup_during_update(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| crate::EmptyView);
        let visual = crate::VisualTestContext::from_window(window.into(), cx);
        window
            .update(cx, |_, _, _| {
                visual.platform_window();
            })
            .unwrap();
    }

    #[gpui::test]
    #[should_panic(expected = "simulated test window not found: WindowId(")]
    fn closed_window_diagnostic_identifies_the_window(cx: &mut TestAppContext) {
        let mut visual = cx.add_empty_window();
        visual.update(|window, _| window.remove_window());
        visual.platform_window();
    }

    #[gpui::test]
    fn closing_an_active_window_releases_registration(cx: &mut TestAppContext) {
        use crate::Platform as _;
        let window = cx.add_window(|_, _| crate::EmptyView);
        let inspection = cx.platform().window(window.into()).unwrap();
        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();
        assert_eq!(cx.platform().active_window(), Some(window.into()));
        window
            .update(cx, |_, window, _| window.remove_window())
            .unwrap();
        assert!(cx.platform().window(window.into()).is_none());
        assert_eq!(cx.platform().active_window(), None);
        drop(inspection);
    }

    #[gpui::test]
    fn entity_streams_unsubscribe_on_drop(cx: &mut TestAppContext) {
        let entity = cx.new(|_| StreamEmitter);
        drop(cx.notifications(&entity));
        drop(cx.events(&entity));

        cx.read(|app| {
            let id = entity.entity_id();
            let observers = app.observers.remove(&id).into_iter().count();
            let release_listeners = app.release_listeners.remove(&id).into_iter().count();
            let event_listeners = app.event_listeners.remove(&id).into_iter().count();
            assert_eq!((observers, release_listeners, event_listeners), (0, 0, 0));
        });
    }

    #[gpui::test]
    fn entity_streams_unsubscribe_when_condition_is_cancelled(cx: &mut TestAppContext) {
        let entity = cx.new(|_| StreamEmitter);
        let condition = cx.condition(&entity, |_, _| false);
        assert_eq!(condition.now_or_never(), None);
        cx.read(|app| {
            let id = entity.entity_id();
            assert_eq!(app.observers.remove(&id).into_iter().count(), 0);
            assert_eq!(app.release_listeners.remove(&id).into_iter().count(), 0);
        });
    }

    #[gpui::test]
    fn entity_streams_do_not_access_the_emitter(cx: &mut TestAppContext) {
        let entity = cx.new(|_| StreamEmitter);
        cx.update(App::clear_accessed_entities);
        let mut events = cx.events(&entity);
        assert!(cx.update(|app| app.entities.take_accessed().is_empty()));
        cx.update(|app| {
            entity.update(app, |_, cx| cx.emit(1));
            app.clear_accessed_entities();
        });
        assert!(cx.update(|app| app.entities.take_accessed().is_empty()));
        assert_eq!(events.next().now_or_never(), Some(Some(1)));
    }

    #[gpui::test]
    fn entity_streams_drain_on_release(cx: &mut TestAppContext) {
        let entity = cx.new(|_| StreamEmitter);
        let mut notifications = cx.notifications(&entity);
        let mut events = cx.events(&entity);
        entity.update(cx, |_, cx| {
            cx.notify();
            cx.emit(1);
            cx.emit(2);
        });
        drop(entity);
        cx.update(|_| ());

        assert!(!events.is_terminated());
        assert_eq!(notifications.next().now_or_never(), Some(Some(())));
        assert_eq!(notifications.next().now_or_never(), Some(None));
        assert_eq!(events.next().now_or_never(), Some(Some(1)));
        assert_eq!(events.next().now_or_never(), Some(Some(2)));
        assert_eq!(events.next().now_or_never(), Some(None));
        assert!(events.is_terminated());
    }

    #[test]
    fn entity_streams_drain_on_app_drop() {
        let mut cx = TestAppContext::single();
        let entity = cx.new(|_| StreamEmitter);
        let mut notifications = cx.notifications(&entity);
        let mut events = cx.events(&entity);
        entity.update(&mut cx, |_, cx| {
            cx.notify();
            cx.emit(1);
        });
        drop(entity);
        drop(cx);

        assert_eq!(notifications.next().now_or_never(), Some(Some(())));
        assert_eq!(notifications.next().now_or_never(), Some(None));
        assert_eq!(events.next().now_or_never(), Some(Some(1)));
        assert_eq!(events.next().now_or_never(), Some(None));
    }

    fn expect_shutdown(app: &App) {
        let completed = Rc::new(DropGuard::new(Cell::new(false), |completed| {
            assert!(
                completed.get() || std::thread::panicking(),
                "quit future was not polled"
            );
        }));
        app.on_app_quit(move |_| {
            let completed = completed.clone();
            async move { completed.set(true) }
        })
        .detach();
    }

    #[cfg(not(target_family = "wasm"))]
    #[gpui::test]
    async fn spawn_blocking_can_wait_for_test_thread(cx: &mut TestAppContext) {
        let executor = cx.executor();
        let caller = std::thread::current().id();
        executor.allow_blocking_threads();
        assert_eq!(
            executor.spawn(async { std::thread::current().id() }).await,
            caller
        );
        let (started, ready) = futures::channel::oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let worker_executor = executor.clone();
        let task = cx.spawn_blocking(move || {
            let worker = std::thread::current().id();
            assert!(!worker_executor.is_main_thread());
            started.send(worker).unwrap();
            wait.recv_timeout(std::time::Duration::from_secs(5))
                .unwrap()
        });
        executor.forbid_blocking_threads();
        assert_ne!(ready.await.unwrap(), caller);
        assert_eq!(
            cx.spawn_blocking(|| std::thread::current().id()).await,
            caller
        );
        release.send(42).unwrap();
        assert_eq!(task.await, 42);

        executor.allow_parking();
        assert_eq!(
            cx.spawn_blocking(|| std::thread::current().id()).await,
            caller
        );
        executor.forbid_parking();
    }

    #[gpui::test]
    fn cloned_context_keeps_its_session(cx: &TestAppContext) {
        let clone = cx.clone();
        assert!(std::sync::Arc::ptr_eq(clone.scheduler(), cx.scheduler()));
        assert!(std::ptr::eq(
            clone.foreground_executor(),
            cx.foreground_executor()
        ));
        assert!(std::ptr::eq(
            clone.background_executor(),
            cx.background_executor()
        ));
    }

    #[gpui::test]
    fn test_contexts_get_distinct_sessions(cx: &TestAppContext, other: &TestAppContext) {
        let sibling = cx.new_app();
        assert_eq!(
            sibling.test_function_name(),
            Some("test_contexts_get_distinct_sessions")
        );
        let peer = TestAppContext::builder()
            .with_seed(5)
            .with_scheduler(cx.scheduler().clone())
            .build();
        let independent = cx.new_app_builder().with_seed(5).build();
        assert!(!std::sync::Arc::ptr_eq(
            cx.scheduler(),
            independent.scheduler()
        ));
        let mut sessions = std::collections::HashSet::new();
        for app in [cx, other, &sibling, &peer] {
            assert!(std::sync::Arc::ptr_eq(cx.scheduler(), app.scheduler()));
            let executor = app.foreground_executor().as_ref();
            assert!(std::sync::Arc::ptr_eq(
                executor.scheduler(),
                cx.foreground_executor().as_ref().scheduler()
            ));
            assert!(sessions.insert(executor.session_id()));
        }
    }

    #[gpui::test]
    fn test_context_shares_the_application_text_system(cx: &TestAppContext) {
        cx.read(|app| assert!(std::sync::Arc::ptr_eq(cx.text_system(), app.text_system())));
    }

    #[gpui::test]
    fn visual_context_owns_its_app_without_driving_sibling_tasks(cx: &mut TestAppContext) {
        let mut other = cx.new_app();
        let weak = other.to_async();
        let mut visual = other.add_empty_window();
        drop(other);
        visual.update(|_, _| {});
        let ran = Rc::new(Cell::new(false));
        let flag = ran.clone();
        cx.foreground_executor()
            .spawn(async move { flag.set(true) })
            .detach();
        cx.update(|_| drop(visual));
        assert!(!ran.get());
        assert!(matches!(
            weak.try_read(|_| ()),
            Err(crate::AppAccessError::Released)
        ));
        cx.run_until_parked();
        assert!(ran.get());
    }

    #[gpui::test]
    fn quit_is_a_platform_request(cx: &mut TestAppContext) {
        for from_app in [false, true] {
            let other = cx.new_app();
            let completed = Rc::new(Cell::new(false));
            let flag = completed.clone();
            other.read(|app| {
                app.on_app_quit(move |_| {
                    flag.set(true);
                    async {}
                })
                .detach();
            });
            if from_app {
                other.update(|app| app.quit());
            } else {
                other.quit();
            }
            assert!(!completed.get());
            other.run_until_parked();
            assert!(completed.get());
        }
    }

    #[gpui::test(seeds(0, 3085))]
    async fn test_context_runs_shutdown(cx: &mut TestAppContext) {
        cx.read(expect_shutdown);
    }

    #[gpui::test]
    fn borrowed_app_runs_shutdown(cx: &mut App) {
        expect_shutdown(cx);
    }

    #[gpui::property_test(config = proptest::test_runner::Config { cases: 1, ..Default::default() })]
    fn property_test_runs_shutdown(cx: &mut TestAppContext) {
        cx.read(expect_shutdown);
    }

    #[gpui::test]
    async fn test_open_with_system_and_register_url_scheme(cx: &mut TestAppContext) {
        let path = PathBuf::from("/tmp/gpui-test-platform");
        cx.update(|cx| cx.open_with_system(&path));
        assert_eq!(cx.platform().opened_path(), Some(path));

        cx.update(|cx| cx.register_url_scheme("gpui-test-platform"))
            .await
            .expect("register_url_scheme should be a no-op in tests");
    }

    #[gpui::test]
    fn test_mobile_lifecycle_subscriptions(cx: &mut TestAppContext) {
        use crate::AppLifecyclePhase;

        let phases = Rc::new(RefCell::new(Vec::new()));
        let subscription = cx.update(|cx| {
            cx.on_app_lifecycle({
                let phases = phases.clone();
                move |phase, cx| {
                    phases.borrow_mut().push(phase);
                    cx.defer(|cx| {
                        cx.set_global(LifecycleObserved);
                    });
                }
            })
        });
        struct LifecycleObserved;
        impl crate::Global for LifecycleObserved {}

        let mut callback = cx
            .test_platform
            .app_lifecycle_callback
            .borrow_mut()
            .take()
            .expect("App registers the native lifecycle callback");
        for phase in [
            AppLifecyclePhase::Foreground,
            AppLifecyclePhase::Active,
            AppLifecyclePhase::Inactive,
            AppLifecyclePhase::Background,
            AppLifecyclePhase::Disconnected,
        ] {
            callback(phase);
        }
        assert_eq!(phases.borrow().len(), 5);
        assert_eq!(
            phases.borrow().last(),
            Some(&AppLifecyclePhase::Disconnected)
        );
        cx.update(|cx| assert!(cx.has_global::<LifecycleObserved>()));
        drop(subscription);
        callback(AppLifecyclePhase::Foreground);
        assert_eq!(phases.borrow().len(), 5);
    }

    #[gpui::test]
    fn test_memory_warning_subscriptions(cx: &mut TestAppContext) {
        let warnings = Rc::new(std::cell::Cell::new(0));
        let subscription = cx.update(|cx| {
            cx.on_memory_warning({
                let warnings = warnings.clone();
                move |_| warnings.set(warnings.get() + 1)
            })
        });
        let mut callback = cx
            .test_platform
            .memory_warning_callback
            .borrow_mut()
            .take()
            .expect("App registers the native memory warning callback");
        callback();
        callback();
        assert_eq!(warnings.get(), 2);
        drop(subscription);
        callback();
        assert_eq!(warnings.get(), 2);
    }

    #[gpui::test]
    async fn test_system_notifications_require_identity_and_replace_matching_tags(
        cx: &mut TestAppContext,
    ) {
        cx.update(|cx| {
            cx.show_system_notification(SystemNotification {
                tag: "thread-1".into(),
                title: "Task started".into(),
                body: "Running tests".into(),
                actions: Vec::new(),
            });
        });
        assert!(cx.platform().shown_system_notifications().is_empty());
        assert!(cx.platform().delivered_system_notifications().is_empty());

        cx.update(|cx| {
            cx.set_app_identity("com.example.tasks", "Tasks");
            cx.show_system_notification(SystemNotification {
                tag: "thread-1".into(),
                title: "Task started".into(),
                body: "Running tests".into(),
                actions: Vec::new(),
            });
            cx.show_system_notification(SystemNotification {
                tag: "thread-1".into(),
                title: "Task finished".into(),
                body: "All tests passed".into(),
                actions: vec![SystemNotificationAction {
                    id: "open".into(),
                    label: "Open".into(),
                }],
            });
        });

        assert_eq!(
            cx.platform().app_identity(),
            Some(("com.example.tasks".into(), "Tasks".into()))
        );
        assert_eq!(cx.platform().shown_system_notifications().len(), 2);
        assert_eq!(
            cx.platform().delivered_system_notifications(),
            [SystemNotification {
                tag: "thread-1".into(),
                title: "Task finished".into(),
                body: "All tests passed".into(),
                actions: vec![SystemNotificationAction {
                    id: "open".into(),
                    label: "Open".into(),
                }],
            }]
        );

        cx.update(|cx| cx.dismiss_system_notification("thread-1").detach());
        assert!(cx.platform().delivered_system_notifications().is_empty());
        assert_eq!(cx.platform().dismissed_system_notifications(), ["thread-1"]);
    }

    #[gpui::test]
    async fn test_system_notification_body_and_action_responses(cx: &mut TestAppContext) {
        let responses = Rc::new(RefCell::new(Vec::new()));
        cx.update(|cx| {
            cx.on_system_notification_response({
                let responses = responses.clone();
                move |response, _cx| responses.borrow_mut().push(response)
            });
        });

        cx.platform()
            .simulate_system_notification_response(SystemNotificationResponse {
                tag: "thread-1".into(),
                action_id: None,
            });
        cx.platform()
            .simulate_system_notification_response(SystemNotificationResponse {
                tag: "thread-1".into(),
                action_id: Some("default".into()),
            });

        assert_eq!(
            responses.borrow().as_slice(),
            &[
                SystemNotificationResponse {
                    tag: "thread-1".into(),
                    action_id: None,
                },
                SystemNotificationResponse {
                    tag: "thread-1".into(),
                    action_id: Some("default".into()),
                },
            ]
        );
    }

    #[gpui::test]
    async fn test_system_notification_response_handler_can_be_replaced(cx: &mut TestAppContext) {
        let first_responses = Rc::new(RefCell::new(Vec::new()));
        let second_responses = Rc::new(RefCell::new(Vec::new()));
        cx.update(|cx| {
            cx.on_system_notification_response({
                let first_responses = first_responses.clone();
                move |response, _cx| first_responses.borrow_mut().push(response)
            });
            cx.on_system_notification_response({
                let second_responses = second_responses.clone();
                move |response, _cx| second_responses.borrow_mut().push(response)
            });
        });

        let response = SystemNotificationResponse {
            tag: "thread-1".into(),
            action_id: None,
        };
        cx.platform()
            .simulate_system_notification_response(response.clone());

        assert!(first_responses.borrow().is_empty());
        assert_eq!(second_responses.borrow().as_slice(), &[response]);
    }

    #[gpui::test]
    async fn test_system_notification_response_handler_can_reenter_app(cx: &mut TestAppContext) {
        cx.update(|cx| {
            cx.set_app_identity("com.example.tasks", "Tasks");
            cx.show_system_notification(SystemNotification {
                tag: "thread-1".into(),
                title: "Task finished".into(),
                body: "All tests passed".into(),
                actions: Vec::new(),
            });
            cx.on_system_notification_response(|response, cx| {
                cx.defer(move |cx| cx.dismiss_system_notification(&response.tag).detach());
            });
        });

        cx.platform()
            .simulate_system_notification_response(SystemNotificationResponse {
                tag: "thread-1".into(),
                action_id: None,
            });

        assert!(cx.platform().delivered_system_notifications().is_empty());
        assert_eq!(cx.platform().dismissed_system_notifications(), ["thread-1"]);
    }

    #[gpui::test]
    async fn test_simulate_path_prompt_response(cx: &mut TestAppContext) {
        assert!(!cx.platform().did_prompt_for_paths());

        let receiver = cx.update(|cx| {
            cx.prompt_for_paths(PathPromptOptions {
                files: false,
                directories: true,
                multiple: true,
                prompt: None,
            })
        });
        assert!(cx.platform().did_prompt_for_paths());

        let selected = vec![PathBuf::from("/a"), PathBuf::from("/b")];
        cx.platform().simulate_path_prompt_response({
            let selected = selected.clone();
            move |options| {
                assert!(options.multiple);
                Some(selected)
            }
        });
        assert!(!cx.platform().did_prompt_for_paths());

        let response = receiver.await.unwrap().unwrap();
        assert_eq!(response, Some(selected));
    }

    #[gpui::test]
    async fn test_simulate_path_prompt_cancellation(cx: &mut TestAppContext) {
        let receiver = cx.update(|cx| {
            cx.prompt_for_paths(PathPromptOptions {
                files: true,
                directories: false,
                multiple: false,
                prompt: None,
            })
        });

        cx.platform().simulate_path_prompt_response(|_options| None);

        let response = receiver.await.unwrap().unwrap();
        assert_eq!(response, None);
    }
}
