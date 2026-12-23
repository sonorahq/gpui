//! Controls and inspection of simulated windows for tests. Benchmarks don't compile this.

use super::{TestWindow, TestWindowState};
use crate::{
    Bounds, Decorations, DisplayId, FileDropEvent, Pixels, PlatformInput, PlatformWindow as _,
    Point, RequestFrameOptions, WindowVisibility, platform::test::TestDisplay,
};
#[cfg(test)]
use crate::{
    KeyDownEvent, NativeViewId, TextInputConfiguration, TextInputStateChange, WindowAppearance,
    WindowControlArea, WindowInsets,
};
use std::{path::PathBuf, rc::Rc};

impl TestWindowState {
    /// Remembers the pointer and modifier state that native windows can query
    /// from the OS at any time.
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

impl TestWindow {
    pub(crate) fn title(&self) -> Option<String> {
        self.0.lock().title.clone()
    }

    pub(crate) fn document_path(&self) -> Option<PathBuf> {
        self.0.lock().document_path.clone()
    }

    pub(crate) fn previewed_file(&self) -> Option<(PathBuf, Vec<crate::KeybindingKeystroke>)> {
        self.0.lock().previewed_file.clone()
    }

    pub(crate) fn simulate_accessibility_activation(&self) {
        let callbacks = self.0.lock().a11y_callbacks.take();
        if let Some(callbacks) = callbacks {
            (callbacks.activation)();
            self.0.lock().a11y_callbacks = Some(callbacks);
        }
    }

    pub(crate) fn simulate_should_close(&self) -> bool {
        let Some(mut handler) = self.0.lock().should_close_handler.take() else {
            return false;
        };
        let should_close = handler();
        self.on_should_close(handler);
        should_close
    }

    /// Requests an immediate redraw and presentation even when no frame is scheduled.
    /// Call between app updates. This does not drain tasks or advance virtual time.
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
    pub fn simulate_scheduled_frame(&self) -> bool {
        self.frame_scheduled()
            && self.simulate_frame_request(RequestFrameOptions {
                bypass_inactive_throttling: true,
                ..Default::default()
            })
    }

    /// Changes the window's visibility and notifies the application.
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

    /// Simulates a display scale change through the resize callback, preserving logical bounds.
    pub fn simulate_scale_factor_change(&self, scale_factor: f32) {
        let size = {
            let mut lock = self.0.lock();
            lock.scale_factor = scale_factor;
            lock.bounds.size
        };
        self.simulate_resize(size);
    }

    /// Changes the window decorations and notifies the application.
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

    /// Returns how many times [`PlatformWindow::draw`] has been called on this window.
    pub fn draw_count(&self) -> usize {
        self.0.lock().draw_count
    }

    /// Returns how many times the application asked to minimize this window.
    pub fn minimize_count(&self) -> usize {
        self.0.lock().minimize_count
    }

    /// Returns how many times the application handed a window move to the platform.
    pub fn window_move_count(&self) -> usize {
        self.0.lock().window_move_count
    }

    /// Returns where the application last asked to open the native window menu.
    pub fn window_menu_position(&self) -> Option<Point<Pixels>> {
        self.0.lock().window_menu_position
    }

    /// Reports a hover transition to the application. Does nothing if the state is unchanged.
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
}

#[cfg(test)]
impl TestWindow {
    pub(crate) fn simulate_close(&self) {
        let callback = self.0.lock().close_callback.take();
        if let Some(callback) = callback {
            callback();
        }
    }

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

    pub(crate) fn virtual_keyboard_requests(&self) -> usize {
        self.0.lock().virtual_keyboard_requests
    }

    pub(crate) fn virtual_keyboard_dismissals(&self) -> usize {
        self.0.lock().virtual_keyboard_dismissals
    }

    /// Every [`TextInputConfiguration`] forwarded to this window, in order.
    pub(crate) fn text_input_configurations(&self) -> Vec<TextInputConfiguration> {
        self.0.lock().text_input_configurations.clone()
    }

    pub(crate) fn text_input_state_changes(&self) -> Vec<TextInputStateChange> {
        self.0.lock().text_input_state_changes.clone()
    }

    /// How many native views are attached to the window.
    pub(crate) fn attached_native_view_count(&self) -> usize {
        self.0.lock().attached_native_views.get()
    }

    /// The native view the window last gave keyboard input to.
    pub(crate) fn focused_native_view(&self) -> Option<NativeViewId> {
        self.0.lock().focused_native_view
    }

    /// Asks the window which native view a mouse event at `position` reaches.
    pub(crate) fn hit_test_native_view(&self, position: Point<Pixels>) -> Option<NativeViewId> {
        let mut callback = self.0.lock().hit_test_native_view_callback.take()?;
        let id = callback(position);
        self.0.lock().hit_test_native_view_callback = Some(callback);
        id
    }

    /// Acts as if the user pressed a key while a native view had keyboard input,
    /// and returns whether the window used the key before the view saw it.
    pub(crate) fn simulate_key_down_before_native_view(&self, event: KeyDownEvent) -> bool {
        let Some(mut callback) = self.0.lock().key_down_before_native_view_callback.take() else {
            return false;
        };
        let handled = callback(event);
        self.0.lock().key_down_before_native_view_callback = Some(callback);
        handled
    }

    /// Acts as if the user moved keyboard input to a native view through the platform.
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

    /// Returns how many times this window's frame waker has been invoked.
    pub(crate) fn frame_wake_count(&self) -> usize {
        self.0.lock().frame_wake_count.get()
    }

    /// Returns the window control under the pointer using the platform hit-test callback.
    pub(crate) fn simulate_window_control_hit_test(&self) -> Option<WindowControlArea> {
        let mut callback = self.0.lock().hit_test_window_control_callback.take()?;
        let area = callback();
        self.0.lock().hit_test_window_control_callback = Some(callback);
        area
    }

    pub(crate) fn external_drag_files(&self) -> Vec<(PathBuf, bool)> {
        self.0.lock().external_drag_files.clone()
    }

    pub(crate) fn set_start_external_drag_result(&self, result: bool) {
        self.0.lock().start_external_drag_result = result;
    }
}
