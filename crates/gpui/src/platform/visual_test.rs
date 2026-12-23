//! Visual test platform combining native windows and rendering with deterministic scheduling.
//!
//! This platform is used for visual tests that need:
//! - Real rendering with the platform's GPU backend for accurate screenshots
//! - Deterministic task scheduling
//! - Controllable time via `advance_clock`

use crate::{
    ActivityGuard, AnyWindowHandle, ClipboardItem, CursorStyle, ForegroundExecutor,
    PathPromptOptions, Platform, PlatformDisplay, PlatformKeyboardLayout, PlatformTextSystem,
    PlatformWindow, Task, WindowAppearance, WindowParams,
};
use anyhow::Result;
use futures::channel::oneshot;
use parking_lot::Mutex;
#[cfg(target_os = "windows")]
use smallvec::SmallVec;

use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

/// A platform that combines native windows and rendering with deterministic scheduling.
///
/// This allows visual tests to:
/// - Render real UI with the platform's GPU backend for accurate screenshots
/// - Control task scheduling using the application's executors
/// - Advance simulated time for testing time-based behaviors (tooltips, animations, etc.)
///
/// It never runs the native event loop. Windows receive only the native events the OS delivers
/// while a call into it is in progress, and work the native platform defers to its own executor
/// doesn't run.
pub struct VisualTestPlatform {
    foreground_executor: ForegroundExecutor,
    quit_callback: super::test::QuitCallback,
    platform: Rc<dyn Platform>,
    clipboard: Mutex<Option<ClipboardItem>>,
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    primary: Mutex<Option<ClipboardItem>>,
    #[cfg(target_os = "macos")]
    find_pasteboard: Mutex<Option<ClipboardItem>>,
}

impl VisualTestPlatform {
    /// Creates a new VisualTestPlatform with the given random seed.
    ///
    /// `platform` must already be able to open windows, since this never calls its `run`. Use
    /// `gpui_platform::visual_test_platform()`.
    ///
    /// The seed controls the test scheduler's execution order.
    pub fn new(platform: Rc<dyn Platform>, seed: u64) -> Self {
        let foreground_executor = crate::test::new_scheduler(seed).foreground().into();

        Self {
            foreground_executor,
            quit_callback: Default::default(),
            platform,
            clipboard: Mutex::new(None),
            #[cfg(any(target_os = "linux", target_os = "freebsd"))]
            primary: Mutex::new(None),
            #[cfg(target_os = "macos")]
            find_pasteboard: Mutex::new(None),
        }
    }
}

impl Platform for VisualTestPlatform {
    fn platform_info(&self) -> crate::PlatformInfo {
        self.platform.platform_info()
    }

    fn foreground_executor(&self) -> ForegroundExecutor {
        self.foreground_executor.clone()
    }

    fn text_system(&self) -> Arc<dyn PlatformTextSystem> {
        self.platform.text_system()
    }

    fn run(&self, on_finish_launching: Box<dyn 'static + FnOnce()>) {
        on_finish_launching();
    }

    fn quit(&self) {
        self.quit_callback.request(&self.foreground_executor);
    }

    fn restart(&self, _binary_path: Option<PathBuf>, _arguments: Vec<std::ffi::OsString>) {}

    fn activate(&self, _ignoring_other_apps: bool) {}

    #[cfg(target_os = "macos")]
    fn set_activation_policy(&self, _policy: crate::ActivationPolicy) {}

    #[cfg(target_os = "macos")]
    fn hide(&self) {}

    #[cfg(target_os = "macos")]
    fn hide_other_apps(&self) {}

    #[cfg(target_os = "macos")]
    fn unhide_other_apps(&self) {}

    #[cfg(target_os = "windows")]
    fn perform_dock_menu_action(&self, _action: usize) {}

    #[cfg(target_os = "windows")]
    fn update_jump_list(
        &self,
        _menus: Vec<crate::MenuItem>,
        _entries: Vec<SmallVec<[PathBuf; 2]>>,
    ) -> Task<Vec<SmallVec<[PathBuf; 2]>>> {
        Task::ready(Vec::new())
    }

    fn compositor_name(&self) -> &'static str {
        self.platform.compositor_name()
    }

    fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        self.platform.displays()
    }

    fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        self.platform.primary_display()
    }

    fn on_displays_changed(&self, callback: Box<dyn FnMut()>) {
        self.platform.on_displays_changed(callback)
    }

    fn active_window(&self) -> Option<AnyWindowHandle> {
        self.platform.active_window()
    }

    fn window_stack(&self) -> Option<Vec<AnyWindowHandle>> {
        self.platform.window_stack()
    }

    fn open_window(
        &self,
        handle: AnyWindowHandle,
        options: WindowParams,
    ) -> Result<Box<dyn PlatformWindow>> {
        self.platform.open_window(handle, options)
    }

    fn window_appearance(&self) -> WindowAppearance {
        self.platform.window_appearance()
    }

    fn open_url(&self, url: &str) {
        self.platform.open_url(url)
    }

    fn on_open_urls(&self, _callback: Box<dyn FnMut(Vec<String>)>) {}

    fn register_url_scheme(&self, _url: &str) -> Task<Result<()>> {
        Task::ready(Ok(()))
    }

    fn prompt_for_paths(
        &self,
        _options: PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        let (tx, rx) = oneshot::channel();
        tx.send(Ok(None)).ok();
        rx
    }

    fn prompt_for_new_path(
        &self,
        _directory: &Path,
        _suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        let (tx, rx) = oneshot::channel();
        tx.send(Ok(None)).ok();
        rx
    }

    fn can_select_mixed_files_and_dirs(&self) -> bool {
        true
    }

    fn reveal_path(&self, path: &Path) {
        self.platform.reveal_path(path)
    }

    fn open_with_system(&self, path: &Path) {
        self.platform.open_with_system(path)
    }

    fn on_quit(&self, callback: Box<dyn FnMut() -> bool>) {
        self.quit_callback.set(callback);
    }

    fn on_reopen(&self, _callback: Box<dyn FnMut()>) {}

    fn app_path(&self) -> Result<PathBuf> {
        self.platform.app_path()
    }

    fn path_for_auxiliary_executable(&self, name: &str) -> Result<PathBuf> {
        self.platform.path_for_auxiliary_executable(name)
    }

    fn set_cursor_style(&self, style: CursorStyle) {
        self.platform.set_cursor_style(style)
    }

    fn hide_cursor_until_mouse_moves(&self) {
        self.platform.hide_cursor_until_mouse_moves();
    }

    fn is_cursor_visible(&self) -> bool {
        self.platform.is_cursor_visible()
    }

    fn should_auto_hide_scrollbars(&self) -> bool {
        self.platform.should_auto_hide_scrollbars()
    }

    fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        self.clipboard.lock().clone()
    }

    fn write_to_clipboard(&self, item: ClipboardItem) {
        *self.clipboard.lock() = Some(item);
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    fn read_from_primary(&self) -> Option<ClipboardItem> {
        self.primary.lock().clone()
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    fn write_to_primary(&self, item: ClipboardItem) {
        *self.primary.lock() = Some(item);
    }

    #[cfg(target_os = "macos")]
    fn read_from_find_pasteboard(&self) -> Option<ClipboardItem> {
        self.find_pasteboard.lock().clone()
    }

    #[cfg(target_os = "macos")]
    fn write_to_find_pasteboard(&self, item: ClipboardItem) {
        *self.find_pasteboard.lock() = Some(item);
    }

    fn write_credentials(&self, _url: &str, _username: &str, _password: &[u8]) -> Task<Result<()>> {
        Task::ready(Ok(()))
    }

    fn read_credentials(&self, _url: &str) -> Task<Result<Option<(String, Vec<u8>)>>> {
        Task::ready(Ok(None))
    }

    fn delete_credentials(&self, _url: &str) -> Task<Result<()>> {
        Task::ready(Ok(()))
    }

    fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout> {
        self.platform.keyboard_layout()
    }

    fn on_keyboard_layout_change(&self, _callback: Box<dyn FnMut()>) {}

    fn prevent_app_nap(&self, _reason: &str) -> ActivityGuard {
        ActivityGuard::noop()
    }

    fn prevent_idle_sleep(&self, reason: &str) -> Task<Result<ActivityGuard>> {
        Task::ready(Err(anyhow::anyhow!(
            "Idle sleep prevention for {reason:?} is not supported in visual tests"
        )))
    }
}
