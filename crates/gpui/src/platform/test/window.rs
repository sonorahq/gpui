use crate::{
    AnyWindowHandle, Bounds, Capslock, Decorations, DevicePixels, DispatchEventResult, DisplayId,
    DrawOutcome, GpuSpecs, HeadlessAtlas, KeyDownEvent, Modifiers, NativeViewId, Pixels, Platform,
    PlatformAtlas, PlatformDisplay, PlatformHeadlessRenderer, PlatformInput, PlatformInputHandler,
    PlatformWindow, Point, PromptButton, RequestFrameOptions, Scene, Size, TextInputConfiguration,
    TextInputStateChange, WindowAppearance, WindowBackgroundAppearance, WindowBounds,
    WindowControlArea, WindowInsets, WindowParams, WindowVisibility, platform::test::TestPlatform,
};
#[cfg(any(test, feature = "test-support"))]
use crate::{FileDropEvent, platform::test::TestDisplay};
use gpui_util::ResultExt as _;
use parking_lot::Mutex;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::{
    cell::Cell,
    path::PathBuf,
    rc::{Rc, Weak},
};

pub(super) struct TestWindowState {
    a11y_callbacks: Option<crate::A11yCallbacks>,
    bounds: Bounds<Pixels>,
    handle: AnyWindowHandle,
    display: Rc<dyn PlatformDisplay>,
    title: Option<String>,
    #[cfg(target_os = "macos")]
    edited: bool,
    #[cfg(any(target_os = "macos", test, feature = "test-support"))]
    document_path: Option<std::path::PathBuf>,
    previewed_file: Option<(std::path::PathBuf, Vec<crate::KeybindingKeystroke>)>,
    platform: Weak<TestPlatform>,
    sprite_atlas: Rc<dyn PlatformAtlas>,
    renderer: Option<Box<dyn PlatformHeadlessRenderer>>,
    should_close_handler: Option<Box<dyn FnMut() -> bool>>,
    close_callback: Option<Box<dyn FnOnce()>>,
    hit_test_window_control_callback: Option<Box<dyn FnMut() -> Option<WindowControlArea>>>,
    attached_native_views: Rc<Cell<usize>>,
    focused_native_view: Option<NativeViewId>,
    hit_test_native_view_callback: Option<Box<dyn FnMut(Point<Pixels>) -> Option<NativeViewId>>>,
    native_view_focused_callback: Option<Box<dyn FnMut(NativeViewId)>>,
    key_down_before_native_view_callback: Option<Box<dyn FnMut(KeyDownEvent) -> bool>>,
    input_callback: Option<Box<dyn FnMut(PlatformInput) -> DispatchEventResult>>,
    active_status_change_callback: Option<Box<dyn FnMut(bool)>>,
    visibility: WindowVisibility,
    visibility_callback: Option<Box<dyn FnMut(WindowVisibility)>>,
    hovered: bool,
    hover_status_change_callback: Option<Box<dyn FnMut(bool)>>,
    resize_callback: Option<Box<dyn FnMut(Size<Pixels>, f32)>>,
    visual_viewport: Option<Bounds<Pixels>>,
    visual_viewport_callback: Option<Box<dyn FnMut()>>,
    insets: WindowInsets,
    insets_callback: Option<Box<dyn FnMut(WindowInsets)>>,
    virtual_keyboard_requests: usize,
    virtual_keyboard_dismissals: usize,
    moved_callback: Option<Box<dyn FnMut()>>,
    display_changed_callback: Option<Box<dyn FnMut()>>,
    appearance_change_callback: Option<Box<dyn FnMut()>>,
    request_frame_callback: Option<Box<dyn FnMut(RequestFrameOptions)>>,
    frame_wake_count: Rc<Cell<usize>>,
    frame_scheduled: Rc<Cell<bool>>,
    next_draw_outcome: Option<DrawOutcome>,
    draw_count: usize,
    input_handler: Option<PlatformInputHandler>,
    text_input_configurations: Vec<TextInputConfiguration>,
    text_input_state_changes: Vec<TextInputStateChange>,
    /// Kept while fullscreen, so that leaving fullscreen returns to the maximized state.
    is_maximized: bool,
    is_fullscreen: bool,
    is_active: bool,
    mouse_position: Point<Pixels>,
    modifiers: Modifiers,
    capslock: Capslock,
    minimize_count: usize,
    window_move_count: usize,
    window_menu_position: Option<Point<Pixels>>,
    scale_factor: f32,
    appearance: WindowAppearance,
    decorations: Decorations,
    external_drag_files: Vec<(PathBuf, bool)>,
    start_external_drag_result: bool,
}

impl TestWindowState {
    /// Remembers the pointer and modifier state that native windows can query
    /// from the OS at any time.
    #[cfg(any(test, feature = "test-support"))]
    fn track_input(&mut self, event: &PlatformInput) {
        let (position, modifiers) = match event {
            PlatformInput::MouseDown(event) => (event.position, event.modifiers),
            PlatformInput::MouseUp(event) => (event.position, event.modifiers),
            PlatformInput::MousePressure(event) => (event.position, event.modifiers),
            PlatformInput::MouseMove(event) => (event.position, event.modifiers),
            PlatformInput::MouseExited(event) => (event.position, event.modifiers),
            PlatformInput::Scroll(event) => (event.position, event.modifiers),
            PlatformInput::Pinch(event) => (event.position, event.modifiers),
            PlatformInput::FileDrop(
                FileDropEvent::Entered { position, paths: _ }
                | FileDropEvent::Pending { position }
                | FileDropEvent::Submit { position },
            ) => (*position, self.modifiers),
            PlatformInput::ModifiersChanged(event) => {
                self.capslock = event.capslock;
                (self.mouse_position, event.modifiers)
            }
            PlatformInput::KeyDown(_)
            | PlatformInput::KeyUp(_)
            | PlatformInput::FileDrop(FileDropEvent::Exited | FileDropEvent::Ended)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::Touch(_) => return,
        };
        self.mouse_position = position;
        self.modifiers = modifiers;
    }
}

/// A simulated window. Only the original platform window owns the registration;
/// inspection handles share the state without extending the registration's lifetime.
pub struct TestWindow(
    pub(super) Rc<Mutex<TestWindowState>>,
    Option<(Weak<TestPlatform>, crate::WindowId)>,
);

impl Clone for TestWindow {
    fn clone(&self) -> Self {
        Self::from_state(self.0.clone())
    }
}

impl Drop for TestWindow {
    fn drop(&mut self) {
        if let Some((platform, id)) = self.1.take()
            && let Some(platform) = platform.upgrade()
        {
            platform.remove_window(id);
        }
    }
}

// Test windows are not backed by a real platform window, so there is no raw
// handle to report; `NotSupported` is `raw_window_handle`'s variant for exactly this.
impl HasWindowHandle for TestWindow {
    fn window_handle(
        &self,
    ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
        Err(raw_window_handle::HandleError::NotSupported)
    }
}

impl HasDisplayHandle for TestWindow {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        Err(raw_window_handle::HandleError::NotSupported)
    }
}

impl TestWindow {
    pub(super) fn from_state(state: Rc<Mutex<TestWindowState>>) -> Self {
        Self(state, None)
    }

    #[cfg(feature = "bench-support")]
    pub(crate) fn take_gpu_stats(&self) -> anyhow::Result<crate::GpuStats> {
        match self.0.lock().renderer.as_mut() {
            Some(renderer) => renderer.take_gpu_stats(),
            None => Err(crate::GpuStatsUnsupported.into()),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn title(&self) -> Option<String> {
        self.0.lock().title.clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn document_path(&self) -> Option<PathBuf> {
        self.0.lock().document_path.clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn previewed_file(&self) -> Option<(PathBuf, Vec<crate::KeybindingKeystroke>)> {
        self.0.lock().previewed_file.clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn simulate_accessibility_activation(&self) {
        let callbacks = self.0.lock().a11y_callbacks.take();
        if let Some(callbacks) = callbacks {
            (callbacks.activation)();
            self.0.lock().a11y_callbacks = Some(callbacks);
        }
    }

    pub(crate) fn new(
        handle: AnyWindowHandle,
        params: WindowParams,
        platform: Weak<TestPlatform>,
        display: Rc<dyn PlatformDisplay>,
        renderer: Option<Box<dyn PlatformHeadlessRenderer>>,
    ) -> Self {
        let sprite_atlas: Rc<dyn PlatformAtlas> = match &renderer {
            Some(r) => r.sprite_atlas(),
            None => Rc::new(HeadlessAtlas::default()),
        };
        let registration = (platform.clone(), handle.window_id());
        let (is_maximized, is_fullscreen) = match params.window_bounds {
            WindowBounds::Windowed(_) => (false, false),
            WindowBounds::Maximized(_) => (true, false),
            WindowBounds::Fullscreen(_) => (false, true),
        };
        let state = TestWindowState {
            a11y_callbacks: None,
            bounds: params.window_bounds.get_bounds(),
            display,
            platform,
            handle,
            sprite_atlas,
            renderer,
            title: params
                .titlebar
                .and_then(|bar| bar.title)
                .map(|title| title.to_string()),
            #[cfg(target_os = "macos")]
            edited: false,
            #[cfg(any(target_os = "macos", test, feature = "test-support"))]
            document_path: None,
            previewed_file: None,
            should_close_handler: None,
            close_callback: None,
            hit_test_window_control_callback: None,
            input_callback: None,
            active_status_change_callback: None,
            visibility: WindowVisibility::Visible,
            visibility_callback: None,
            hovered: false,
            hover_status_change_callback: None,
            resize_callback: None,
            visual_viewport: None,
            visual_viewport_callback: None,
            insets: WindowInsets::default(),
            insets_callback: None,
            virtual_keyboard_requests: 0,
            virtual_keyboard_dismissals: 0,
            moved_callback: None,
            display_changed_callback: None,
            appearance_change_callback: None,
            attached_native_views: Rc::new(Cell::new(0)),
            focused_native_view: None,
            hit_test_native_view_callback: None,
            native_view_focused_callback: None,
            key_down_before_native_view_callback: None,
            request_frame_callback: None,
            frame_wake_count: Rc::new(Cell::new(0)),
            frame_scheduled: Rc::default(),
            next_draw_outcome: None,
            draw_count: 0,
            input_handler: None,
            text_input_configurations: Vec::new(),
            text_input_state_changes: Vec::new(),
            is_maximized,
            is_fullscreen,
            is_active: false,
            mouse_position: Point::default(),
            modifiers: Modifiers::default(),
            capslock: Capslock::default(),
            minimize_count: 0,
            window_move_count: 0,
            window_menu_position: None,
            // Preserve the test platform's historical 2x default.
            scale_factor: 2.0,
            appearance: WindowAppearance::Light,
            decorations: Decorations::default(),
            external_drag_files: Vec::new(),
            start_external_drag_result: false,
        };
        Self(Rc::new(Mutex::new(state)), Some(registration))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn simulate_should_close(&self) -> bool {
        let Some(mut handler) = self.0.lock().should_close_handler.take() else {
            return false;
        };
        let should_close = handler();
        self.on_should_close(handler);
        should_close
    }

    #[cfg(test)]
    pub(crate) fn simulate_close(&self) {
        let callback = self.0.lock().close_callback.take();
        if let Some(callback) = callback {
            callback();
        }
    }

    /// Requests an immediate redraw and presentation even when no frame is scheduled.
    /// Call between app updates. This does not drain tasks or advance virtual time.
    #[cfg(any(test, feature = "test-support"))]
    pub fn force_frame(&self) {
        self.simulate_frame_request(RequestFrameOptions {
            force_render: true,
            require_presentation: true,
            ..Default::default()
        });
    }

    /// Deliver one pending tick, bypassing only the inactive-window interval.
    /// Returns whether a tick was delivered, not whether the window needed a redraw.
    /// Call between updates. This does not drain tasks or advance virtual time.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_scheduled_frame(&self) -> bool {
        self.frame_scheduled()
            && self.simulate_frame_request(RequestFrameOptions {
                bypass_inactive_throttling: true,
                ..Default::default()
            })
    }

    /// Deliver a platform tick even without a pending request. Use default
    /// options to exercise normal frame pacing. Call between updates.
    pub fn simulate_frame_request(&self, options: RequestFrameOptions) -> bool {
        let mut state = self.0.lock();
        let Some(mut callback) = state.request_frame_callback.take() else {
            return false;
        };
        state.frame_scheduled.set(false);
        drop(state);
        callback(options);
        self.0.lock().request_frame_callback = Some(callback);
        true
    }

    /// Returns whether a display tick is pending, even if no redraw is needed.
    pub fn frame_scheduled(&self) -> bool {
        self.0.lock().frame_scheduled.get()
    }

    /// Changes the window's visibility and notifies the application.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_visibility_change(&self, visibility: WindowVisibility) {
        let callback = {
            let mut state = self.0.lock();
            state.visibility = visibility;
            state.visibility_callback.take()
        };
        if let Some(mut callback) = callback {
            callback(visibility);
            self.0.lock().visibility_callback = Some(callback);
        }
    }

    /// Moves the window to the display with the given ID.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_move_to_display(&self, display_id: DisplayId) {
        let callback = {
            let mut state = self.0.lock();
            state.display = Rc::new(TestDisplay::with_id(display_id));
            state.display_changed_callback.take()
        };
        if let Some(mut callback) = callback {
            callback();
            self.0.lock().display_changed_callback = Some(callback);
        }
    }

    /// Changes the visible viewport without resizing the window.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_visual_viewport_change(&self, bounds: Bounds<Pixels>) {
        let callback = {
            let mut state = self.0.lock();
            state.visual_viewport = Some(bounds);
            state.visual_viewport_callback.take()
        };
        if let Some(mut callback) = callback {
            callback();
            self.0.lock().visual_viewport_callback = Some(callback);
        }
    }

    #[cfg(test)]
    pub(crate) fn simulate_insets_change(&self, insets: WindowInsets) {
        let callback = {
            let mut state = self.0.lock();
            state.insets = insets.clone();
            state.insets_callback.take()
        };
        if let Some(mut callback) = callback {
            callback(insets);
            self.0.lock().insets_callback = Some(callback);
        }
    }

    #[cfg(test)]
    pub(crate) fn virtual_keyboard_requests(&self) -> usize {
        self.0.lock().virtual_keyboard_requests
    }

    #[cfg(test)]
    pub(crate) fn virtual_keyboard_dismissals(&self) -> usize {
        self.0.lock().virtual_keyboard_dismissals
    }

    /// Every [`TextInputConfiguration`] forwarded to this window, in order.
    #[cfg(test)]
    pub(crate) fn text_input_configurations(&self) -> Vec<TextInputConfiguration> {
        self.0.lock().text_input_configurations.clone()
    }

    #[cfg(test)]
    pub(crate) fn text_input_state_changes(&self) -> Vec<TextInputStateChange> {
        self.0.lock().text_input_state_changes.clone()
    }

    /// Resizes the window in logical pixels and notifies the application.
    pub fn simulate_resize(&self, size: Size<Pixels>) {
        let scale_factor = self.scale_factor();
        let mut lock = self.0.lock();
        // Always update bounds, even if no callback is registered
        lock.bounds.size = size;
        let Some(mut callback) = lock.resize_callback.take() else {
            return;
        };
        drop(lock);
        callback(size, scale_factor);
        self.0.lock().resize_callback = Some(callback);
    }

    /// Simulates a display scale change through the resize callback, preserving logical bounds.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_scale_factor_change(&self, scale_factor: f32) {
        let size = {
            let mut lock = self.0.lock();
            lock.scale_factor = scale_factor;
            lock.bounds.size
        };
        self.simulate_resize(size);
    }

    /// How many native views are attached to the window.
    #[cfg(test)]
    pub(crate) fn attached_native_view_count(&self) -> usize {
        self.0.lock().attached_native_views.get()
    }

    /// The native view the window last gave keyboard input to.
    #[cfg(test)]
    pub(crate) fn focused_native_view(&self) -> Option<NativeViewId> {
        self.0.lock().focused_native_view
    }

    /// Asks the window which native view a mouse event at `position` reaches.
    #[cfg(test)]
    pub(crate) fn hit_test_native_view(&self, position: Point<Pixels>) -> Option<NativeViewId> {
        let mut callback = self.0.lock().hit_test_native_view_callback.take()?;
        let id = callback(position);
        self.0.lock().hit_test_native_view_callback = Some(callback);
        id
    }

    /// Acts as if the user pressed a key while a native view had keyboard input,
    /// and returns whether the window used the key before the view saw it.
    #[cfg(test)]
    pub(crate) fn simulate_key_down_before_native_view(&self, event: KeyDownEvent) -> bool {
        let Some(mut callback) = self.0.lock().key_down_before_native_view_callback.take() else {
            return false;
        };
        let handled = callback(event);
        self.0.lock().key_down_before_native_view_callback = Some(callback);
        handled
    }

    /// Acts as if the user moved keyboard input to a native view through the platform.
    #[cfg(test)]
    pub(crate) fn simulate_native_view_focused(&self, id: NativeViewId) {
        let mut lock = self.0.lock();
        lock.focused_native_view = Some(id);
        let Some(mut callback) = lock.native_view_focused_callback.take() else {
            return;
        };
        drop(lock);
        callback(id);
        self.0.lock().native_view_focused_callback = Some(callback);
    }

    pub(crate) fn simulate_active_status_change(&self, active: bool) {
        let mut lock = self.0.lock();
        lock.is_active = active;
        let Some(mut callback) = lock.active_status_change_callback.take() else {
            return;
        };
        drop(lock);
        callback(active);
        self.0.lock().active_status_change_callback = Some(callback);
    }

    #[cfg(test)]
    pub(crate) fn simulate_appearance_change(&self, appearance: WindowAppearance) {
        let mut lock = self.0.lock();
        lock.appearance = appearance;
        let Some(mut callback) = lock.appearance_change_callback.take() else {
            return;
        };
        drop(lock);
        callback();
        self.0.lock().appearance_change_callback = Some(callback);
    }

    /// Changes the window decorations and notifies the application.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_decorations_change(&self, decorations: Decorations) {
        let mut lock = self.0.lock();
        lock.decorations = decorations;
        let Some(mut callback) = lock.appearance_change_callback.take() else {
            return;
        };
        drop(lock);
        callback();
        self.0.lock().appearance_change_callback = Some(callback);
    }

    /// Returns how many times this window's frame waker has been invoked.
    #[cfg(test)]
    pub(crate) fn frame_wake_count(&self) -> usize {
        self.0.lock().frame_wake_count.get()
    }

    /// Sets the [`DrawOutcome`] returned by the next [`PlatformWindow::draw`] call.
    #[cfg(all(test, feature = "profiler"))]
    pub(crate) fn set_next_draw_outcome(&self, outcome: DrawOutcome) {
        self.0.lock().next_draw_outcome = Some(outcome);
    }

    /// Returns how many times [`PlatformWindow::draw`] has been called on this window.
    #[cfg(any(test, feature = "test-support"))]
    pub fn draw_count(&self) -> usize {
        self.0.lock().draw_count
    }

    /// Returns how many times the application asked to minimize this window.
    #[cfg(any(test, feature = "test-support"))]
    pub fn minimize_count(&self) -> usize {
        self.0.lock().minimize_count
    }

    /// Returns how many times the application handed a window move to the platform.
    #[cfg(any(test, feature = "test-support"))]
    pub fn window_move_count(&self) -> usize {
        self.0.lock().window_move_count
    }

    /// Returns where the application last asked to open the native window menu.
    #[cfg(any(test, feature = "test-support"))]
    pub fn window_menu_position(&self) -> Option<Point<Pixels>> {
        self.0.lock().window_menu_position
    }

    /// Reports a hover transition to the application. Does nothing if the state is unchanged.
    #[cfg(any(test, feature = "test-support"))]
    fn set_hovered(&self, hovered: bool) {
        let callback = {
            let mut state = self.0.lock();
            if state.hovered == hovered {
                return;
            }
            state.hovered = hovered;
            state.hover_status_change_callback.take()
        };
        if let Some(mut callback) = callback {
            callback(hovered);
            self.0.lock().hover_status_change_callback = Some(callback);
        }
    }

    /// Updates the window's hover state from mouse moves and exits, then delivers the event.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn simulate_input(&self, event: PlatformInput) -> bool {
        match &event {
            PlatformInput::MouseMove(_) => self.set_hovered(true),
            PlatformInput::MouseExited(_) => self.set_hovered(false),
            // Native windows are entered by moving the pointer, before any other pointer input.
            PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::FileDrop(_)
            | PlatformInput::KeyDown(_)
            | PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_)
            | PlatformInput::Touch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_) => {}
        }
        let mut lock = self.0.lock();
        if let PlatformInput::MouseMove(_) = &event
            && let Some(platform) = lock.platform.upgrade()
        {
            platform.restore_cursor_visibility();
        }
        lock.track_input(&event);
        let Some(mut callback) = lock.input_callback.take() else {
            return false;
        };
        drop(lock);
        let result = callback(event);
        self.0.lock().input_callback = Some(callback);
        !result.propagate
    }

    /// Returns the window control under the pointer using the platform hit-test callback.
    #[cfg(test)]
    pub(crate) fn simulate_window_control_hit_test(&self) -> Option<WindowControlArea> {
        let mut callback = self.0.lock().hit_test_window_control_callback.take()?;
        let area = callback();
        self.0.lock().hit_test_window_control_callback = Some(callback);
        area
    }

    #[cfg(test)]
    pub(crate) fn external_drag_files(&self) -> Vec<(PathBuf, bool)> {
        self.0.lock().external_drag_files.clone()
    }

    #[cfg(test)]
    pub(crate) fn set_start_external_drag_result(&self, result: bool) {
        self.0.lock().start_external_drag_result = result;
    }

    /// Applies an application's request to change the window's geometry and
    /// notifies it from the foreground executor, as the native backends do.
    fn change_bounds(&self, bounds: Bounds<Pixels>, display: Option<Rc<dyn PlatformDisplay>>) {
        let (platform, size_changed, origin_changed, display_changed) = {
            let mut lock = self.0.lock();
            let display_changed = display.is_some_and(|display| {
                let changed = lock.display.id() != display.id();
                lock.display = display;
                changed
            });
            let prev = std::mem::replace(&mut lock.bounds, bounds);
            (
                lock.platform.upgrade(),
                prev.size != bounds.size,
                prev.origin != bounds.origin,
                display_changed,
            )
        };
        if !(size_changed || origin_changed || display_changed) {
            return;
        }
        let Some(platform) = platform else {
            return;
        };
        let state = Rc::downgrade(&self.0);
        platform
            .foreground_executor()
            .spawn(async move {
                let Some(state) = state.upgrade() else {
                    return;
                };
                if display_changed {
                    let callback = state.lock().display_changed_callback.take();
                    if let Some(mut callback) = callback {
                        callback();
                        state
                            .lock()
                            .display_changed_callback
                            .get_or_insert(callback);
                    }
                }
                if size_changed {
                    let (size, scale, callback) = {
                        let mut lock = state.lock();
                        (
                            lock.bounds.size,
                            lock.scale_factor,
                            lock.resize_callback.take(),
                        )
                    };
                    if let Some(mut callback) = callback {
                        callback(size, scale);
                        state.lock().resize_callback.get_or_insert(callback);
                    }
                } else if origin_changed {
                    let callback = state.lock().moved_callback.take();
                    if let Some(mut callback) = callback {
                        callback();
                        state.lock().moved_callback.get_or_insert(callback);
                    }
                }
            })
            .detach();
    }

    fn report_size_later(&self) {
        let Some(platform) = self.0.lock().platform.upgrade() else {
            return;
        };
        let window = self.clone();
        platform
            .foreground_executor()
            .spawn(async move {
                let size = window.bounds().size;
                window.simulate_resize(size);
            })
            .detach();
    }
}

impl PlatformWindow for TestWindow {
    fn a11y_init(&self, callbacks: crate::A11yCallbacks) {
        self.0.lock().a11y_callbacks = Some(callbacks);
    }

    fn visual_viewport_bounds(&self) -> Bounds<Pixels> {
        let state = self.0.lock();
        state
            .visual_viewport
            .unwrap_or_else(|| Bounds::new(Point::default(), state.bounds.size))
    }

    fn on_visual_viewport_changed(&self, callback: Box<dyn FnMut()>) {
        self.0.lock().visual_viewport_callback = Some(callback);
    }

    fn insets(&self) -> WindowInsets {
        self.0.lock().insets.clone()
    }

    fn on_insets_changed(&self, callback: Box<dyn FnMut(WindowInsets)>) {
        self.0.lock().insets_callback = Some(callback);
    }

    fn show_soft_keyboard(&self) {
        self.0.lock().virtual_keyboard_requests += 1;
    }

    fn hide_soft_keyboard(&self) {
        self.0.lock().virtual_keyboard_dismissals += 1;
    }

    fn bounds(&self) -> Bounds<Pixels> {
        self.0.lock().bounds
    }

    fn window_bounds(&self) -> WindowBounds {
        let state = self.0.lock();
        if state.is_fullscreen {
            WindowBounds::Fullscreen(state.bounds)
        } else if state.is_maximized {
            WindowBounds::Maximized(state.bounds)
        } else {
            WindowBounds::Windowed(state.bounds)
        }
    }

    fn is_maximized(&self) -> bool {
        let state = self.0.lock();
        state.is_maximized && !state.is_fullscreen
    }

    fn content_size(&self) -> Size<Pixels> {
        self.bounds().size
    }

    fn resize(&mut self, size: Size<Pixels>) {
        let origin = self.bounds().origin;
        self.change_bounds(Bounds { origin, size }, None);
    }

    fn set_bounds(&mut self, bounds: Bounds<Pixels>, display_id: Option<DisplayId>) {
        if self.is_fullscreen() || self.is_maximized() {
            return;
        }
        let display = match display_id {
            Some(display_id) => {
                let platform = self.0.lock().platform.upgrade();
                let Some(display) =
                    platform.and_then(|p| p.displays().into_iter().find(|d| d.id() == display_id))
                else {
                    return;
                };
                Some(display)
            }
            None => None,
        };
        self.change_bounds(bounds, display);
    }

    fn scale_factor(&self) -> f32 {
        self.0.lock().scale_factor
    }

    fn appearance(&self) -> WindowAppearance {
        self.0.lock().appearance
    }

    fn display(&self) -> Option<std::rc::Rc<dyn crate::PlatformDisplay>> {
        Some(self.0.lock().display.clone())
    }

    fn mouse_position(&self) -> Point<Pixels> {
        self.0.lock().mouse_position
    }

    fn modifiers(&self) -> Modifiers {
        self.0.lock().modifiers
    }

    fn capslock(&self) -> Capslock {
        self.0.lock().capslock
    }

    fn set_input_handler(&mut self, input_handler: PlatformInputHandler) {
        self.0.lock().input_handler = Some(input_handler);
    }

    fn take_input_handler(&mut self) -> Option<PlatformInputHandler> {
        self.0.lock().input_handler.take()
    }

    fn set_text_input_configuration(&mut self, configuration: TextInputConfiguration) {
        self.0.lock().text_input_configurations.push(configuration);
    }

    fn text_input_state_changed(&self, change: TextInputStateChange) {
        self.0.lock().text_input_state_changes.push(change);
    }

    fn prompt(
        &self,
        _level: crate::PromptLevel,
        msg: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
    ) -> Option<futures::channel::oneshot::Receiver<usize>> {
        Some(
            self.0
                .lock()
                .platform
                .upgrade()
                .expect("platform dropped")
                .prompt(msg, detail, answers),
        )
    }

    fn activate(&self) {
        let state = self.0.lock();
        if let Some(platform) = state.platform.upgrade()
            && platform.window(state.handle).is_some()
        {
            platform.set_active_window(Some(state.handle));
        }
    }

    fn is_active(&self) -> bool {
        self.0.lock().is_active
    }

    fn visibility(&self) -> WindowVisibility {
        self.0.lock().visibility
    }

    fn is_hovered(&self) -> bool {
        self.0.lock().hovered
    }

    fn background_appearance(&self) -> WindowBackgroundAppearance {
        WindowBackgroundAppearance::Opaque
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        false
    }

    fn get_title(&self) -> String {
        self.0.lock().title.clone().unwrap_or_default()
    }

    fn set_title(&mut self, title: &str) {
        self.0.lock().title = Some(title.to_owned());
    }

    fn set_app_id(&mut self, _app_id: &str) {}

    fn set_background_appearance(&self, _background: WindowBackgroundAppearance) {}

    #[cfg(target_os = "macos")]
    fn set_edited(&mut self, edited: bool) {
        self.0.lock().edited = edited;
    }

    #[cfg(target_os = "macos")]
    fn set_document_path(&self, path: Option<&std::path::Path>) {
        self.0.lock().document_path = path.map(|p| p.to_path_buf());
    }

    #[cfg(target_os = "macos")]
    fn toggle_simple_fullscreen(&self) {}

    #[cfg(target_os = "macos")]
    fn is_simple_fullscreen(&self) -> bool {
        false
    }

    #[cfg(target_os = "macos")]
    fn set_traffic_light_position(&self, _position: Point<Pixels>) {}

    #[cfg(target_os = "macos")]
    fn tabbed_windows(&self) -> Option<Vec<crate::SystemWindowTab>> {
        None
    }

    #[cfg(target_os = "macos")]
    fn tab_bar_visible(&self) -> bool {
        false
    }

    #[cfg(target_os = "macos")]
    fn on_move_tab_to_new_window(&self, _callback: Box<dyn FnMut()>) {}

    #[cfg(target_os = "macos")]
    fn on_merge_all_windows(&self, _callback: Box<dyn FnMut()>) {}

    #[cfg(target_os = "macos")]
    fn on_select_previous_tab(&self, _callback: Box<dyn FnMut()>) {}

    #[cfg(target_os = "macos")]
    fn on_select_next_tab(&self, _callback: Box<dyn FnMut()>) {}

    #[cfg(target_os = "macos")]
    fn on_toggle_tab_bar(&self, _callback: Box<dyn FnMut()>) {}

    #[cfg(target_os = "macos")]
    fn merge_all_windows(&self) {}

    #[cfg(target_os = "macos")]
    fn move_tab_to_new_window(&self) {}

    #[cfg(target_os = "macos")]
    fn toggle_window_tab_overview(&self) {}

    #[cfg(target_os = "macos")]
    fn set_tabbing_identifier(&self, _identifier: Option<String>) {}

    fn can_preview_files(&self) -> bool {
        true
    }

    fn preview_file(
        &self,
        path: &std::path::Path,
        dismiss_keystrokes: Vec<crate::KeybindingKeystroke>,
    ) {
        self.0.lock().previewed_file = Some((path.to_path_buf(), dismiss_keystrokes));
    }

    #[cfg(target_os = "macos")]
    fn show_character_palette(&self) {}

    fn minimize(&self) {
        self.0.lock().minimize_count += 1;
    }

    /// Like [`Self::toggle_fullscreen`], keeps the bounds and reports a resize later.
    fn zoom(&self) {
        {
            let mut state = self.0.lock();
            if state.is_fullscreen {
                return;
            }
            state.is_maximized = !state.is_maximized;
        }
        self.report_size_later();
    }

    fn toggle_fullscreen(&self) {
        {
            let mut state = self.0.lock();
            state.is_fullscreen = !state.is_fullscreen;
        }
        self.report_size_later();
    }

    fn is_fullscreen(&self) -> bool {
        self.0.lock().is_fullscreen
    }

    fn frame_waker(&self) -> Option<Rc<dyn Fn()>> {
        let state = self.0.lock();
        let frame_wake_count = state.frame_wake_count.clone();
        let frame_scheduled = state.frame_scheduled.clone();
        Some(Rc::new(move || {
            frame_wake_count.set(frame_wake_count.get() + 1);
            frame_scheduled.set(true);
        }))
    }

    fn on_request_frame(&self, callback: Box<dyn FnMut(RequestFrameOptions)>) {
        self.0.lock().request_frame_callback = Some(callback);
    }

    fn schedule_frame(&self) {
        self.0.lock().frame_scheduled.set(true);
    }

    fn on_input(&self, callback: Box<dyn FnMut(crate::PlatformInput) -> DispatchEventResult>) {
        self.0.lock().input_callback = Some(callback)
    }

    fn on_active_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.0.lock().active_status_change_callback = Some(callback)
    }

    fn on_visibility_change(&self, callback: Box<dyn FnMut(WindowVisibility)>) {
        self.0.lock().visibility_callback = Some(callback);
    }

    fn on_hover_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.0.lock().hover_status_change_callback = Some(callback)
    }

    fn on_resize(&self, callback: Box<dyn FnMut(Size<Pixels>, f32)>) {
        self.0.lock().resize_callback = Some(callback)
    }

    fn on_moved(&self, callback: Box<dyn FnMut()>) {
        self.0.lock().moved_callback = Some(callback)
    }

    fn on_display_changed(&self, callback: Box<dyn FnMut()>) {
        self.0.lock().display_changed_callback = Some(callback)
    }

    fn on_should_close(&self, callback: Box<dyn FnMut() -> bool>) {
        self.0.lock().should_close_handler = Some(callback);
    }

    fn on_close(&self, callback: Box<dyn FnOnce()>) {
        self.0.lock().close_callback = Some(callback);
    }

    fn on_hit_test_window_control(&self, callback: Box<dyn FnMut() -> Option<WindowControlArea>>) {
        self.0.lock().hit_test_window_control_callback = Some(callback);
    }

    /// Counts the view as attached without ever reading `_view`, so tests may
    /// pass a dangling pointer.
    unsafe fn attach_native_view(
        &self,
        _id: NativeViewId,
        _view: std::ptr::NonNull<std::ffi::c_void>,
    ) -> Option<Box<dyn std::any::Any>> {
        struct Attachment(Rc<Cell<usize>>);

        impl Drop for Attachment {
            fn drop(&mut self) {
                self.0.set(self.0.get() - 1);
            }
        }

        let attached_native_views = self.0.lock().attached_native_views.clone();
        attached_native_views.set(attached_native_views.get() + 1);
        Some(Box::new(Attachment(attached_native_views)))
    }

    fn set_focused_native_view(&self, id: Option<NativeViewId>) {
        self.0.lock().focused_native_view = id;
    }

    fn on_key_down_before_native_view(&self, callback: Box<dyn FnMut(KeyDownEvent) -> bool>) {
        self.0.lock().key_down_before_native_view_callback = Some(callback);
    }

    fn on_hit_test_native_view(
        &self,
        callback: Box<dyn FnMut(Point<Pixels>) -> Option<NativeViewId>>,
    ) {
        self.0.lock().hit_test_native_view_callback = Some(callback);
    }

    fn on_native_view_focused(&self, callback: Box<dyn FnMut(NativeViewId)>) {
        self.0.lock().native_view_focused_callback = Some(callback);
    }

    fn on_appearance_changed(&self, callback: Box<dyn FnMut()>) {
        self.0.lock().appearance_change_callback = Some(callback);
    }

    fn draw(&self, scene: &Scene) -> DrawOutcome {
        let scale_factor = self.scale_factor();
        let mut state = self.0.lock();
        state.draw_count += 1;
        if let Some(outcome) = state.next_draw_outcome.take()
            && outcome != DrawOutcome::Presented
        {
            return outcome;
        }
        // A successful presentation is followed by a compositor callback.
        state.frame_scheduled.set(true);
        let device_size: Size<DevicePixels> = state.bounds.size.to_device_pixels(scale_factor);
        if let Some(renderer) = &mut state.renderer {
            renderer.render_scene(scene, device_size).warn_on_err();
        }
        DrawOutcome::Presented
    }

    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.0.lock().sprite_atlas.clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    fn render_to_image(&self, scene: &Scene) -> anyhow::Result<crate::BgraImage> {
        let scale_factor = self.scale_factor();
        let mut state = self.0.lock();
        let size = state.bounds.size;
        if let Some(renderer) = &mut state.renderer {
            let device_size: Size<DevicePixels> = size.to_device_pixels(scale_factor);
            renderer.render_scene_to_image(scene, device_size)
        } else {
            anyhow::bail!("render_to_image not available: no HeadlessRenderer configured")
        }
    }

    #[cfg(target_os = "windows")]
    fn get_raw_handle(&self) -> windows::Win32::Foundation::HWND {
        unimplemented!()
    }

    fn show_window_menu(&self, position: Point<Pixels>) {
        self.0.lock().window_menu_position = Some(position);
    }

    fn start_window_move(&self) {
        self.0.lock().window_move_count += 1;
    }

    fn can_start_external_drag(&self) -> bool {
        true
    }

    fn start_external_drag(&self, payload: &crate::ExternalDragPayload) -> bool {
        let mut state = self.0.lock();
        match payload {
            crate::ExternalDragPayload::Files(paths) => {
                state.external_drag_files.extend_from_slice(paths.entries());
            }
        }
        state.start_external_drag_result
    }

    fn update_ime_position(&self, _bounds: Bounds<Pixels>) {}

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        None
    }

    fn window_decorations(&self) -> Decorations {
        self.0.lock().decorations
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    fn request_decorations(&self, _decorations: crate::WindowDecorations) {}

    if_x11! {
        fn map_window(&mut self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    if_wayland! {
        fn set_exclusive_zone(&self, _zone: Pixels) {}

        fn set_exclusive_edge(&self, _edge: crate::layer_shell::Anchor) {}

        fn set_client_corner_radii(&self, _radii: crate::Corners<Pixels>) {}
    }
}
