use crate::{
    ActivityGuard, AnyWindowHandle, AppLifecyclePhase, ClipboardItem, CursorStyle,
    ForegroundExecutor, Platform, PlatformDisplay, PlatformKeyboardLayout, PlatformTextSystem,
    PromptButton, SharedString, SystemNotification, SystemNotificationResponse, Task,
    WindowAppearance, WindowId, WindowParams,
    platform::{
        HeadlessRendererFn,
        test::{TestDisplay, TestWindow, window::TestWindowState},
    },
};
#[cfg(any(test, feature = "test-support"))]
use crate::{DisplayId, PathPromptOptions};
use anyhow::Result;
use futures::channel::oneshot;
use parking_lot::Mutex;
#[cfg(target_os = "windows")]
use smallvec::SmallVec;
#[cfg(any(test, feature = "test-support"))]
use std::collections::VecDeque;
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    path::{Path, PathBuf},
    rc::{Rc, Weak},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

/// In-memory windowing backend for GPUI tests and benchmarks.
pub struct TestPlatform {
    platform_info: Cell<crate::PlatformInfo>,
    foreground_executor: ForegroundExecutor,
    quit_callback: super::QuitCallback,

    windows: RefCell<BTreeMap<WindowId, Weak<Mutex<TestWindowState>>>>,
    active_window: Cell<Option<AnyWindowHandle>>,
    pub(crate) menu_command_state:
        RefCell<Option<Box<dyn FnMut(&dyn crate::Action) -> Option<crate::MenuCommandState>>>>,
    displays: RefCell<Vec<TestDisplay>>,
    displays_changed_callback: RefCell<Option<Box<dyn FnMut()>>>,
    active_cursor: Mutex<CursorStyle>,
    cursor_visible: Cell<bool>,
    current_clipboard_item: Mutex<Option<ClipboardItem>>,
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    current_primary_item: Mutex<Option<ClipboardItem>>,
    #[cfg(target_os = "macos")]
    current_find_pasteboard_item: Mutex<Option<ClipboardItem>>,
    #[cfg(any(test, feature = "test-support"))]
    prompts: RefCell<TestPrompts>,
    opened_url: RefCell<Option<String>>,
    revealed_path: RefCell<Option<PathBuf>>,
    /// Usernames and passwords by the key they were stored under.
    credentials: RefCell<BTreeMap<String, (String, Vec<u8>)>>,
    opened_path: RefCell<Option<PathBuf>>,
    system_notifications: RefCell<TestSystemNotifications>,
    text_system: Arc<dyn PlatformTextSystem>,
    expect_restart: RefCell<Option<oneshot::Sender<(Option<PathBuf>, Vec<std::ffi::OsString>)>>>,
    idle_sleep_prevention_count: Arc<AtomicUsize>,
    idle_sleep_prevention_delay: Cell<Duration>,
    idle_sleep_prevention_fails: Cell<bool>,
    headless_renderer_factory: Option<Rc<HeadlessRendererFn>>,
    weak: Weak<Self>,
    pub(crate) open_urls_callback: Cell<Option<Box<dyn FnMut(Vec<String>)>>>,
    pub(crate) reopen_callback: Cell<Option<Box<dyn FnMut()>>>,
    pub(crate) app_lifecycle_callback: RefCell<Option<Box<dyn FnMut(AppLifecyclePhase)>>>,
    pub(crate) memory_warning_callback: RefCell<Option<Box<dyn FnMut()>>>,
}

#[cfg(any(test, feature = "test-support"))]
struct TestPrompt {
    msg: String,
    detail: Option<String>,
    answers: Vec<String>,
    tx: oneshot::Sender<usize>,
}

#[derive(Default)]
struct TestSystemNotifications {
    app_identity: Option<(SharedString, SharedString)>,
    shown: Vec<SystemNotification>,
    delivered: Vec<SystemNotification>,
    dismissed: Vec<SharedString>,
    response_callback: Option<Box<dyn FnMut(SystemNotificationResponse)>>,
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Default)]
struct TestPrompts {
    multiple_choice: VecDeque<TestPrompt>,
    new_path: VecDeque<(PathBuf, oneshot::Sender<Result<Option<PathBuf>>>)>,
    paths: VecDeque<(
        PathPromptOptions,
        oneshot::Sender<Result<Option<Vec<PathBuf>>>>,
    )>,
}

impl TestPlatform {
    /// Sets the runtime platform identity reported to the application.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_platform_info(&self, info: crate::PlatformInfo) {
        self.platform_info.set(info);
    }

    /// Returns the last URL the application asked the platform to open.
    #[cfg(any(test, feature = "test-support"))]
    pub fn opened_url(&self) -> Option<String> {
        self.opened_url.borrow().clone()
    }

    /// Returns the last path the application asked to reveal in the file manager.
    #[cfg(any(test, feature = "test-support"))]
    pub fn revealed_path(&self) -> Option<PathBuf> {
        self.revealed_path.borrow().clone()
    }

    /// Returns the last path the application opened with the system.
    #[cfg(any(test, feature = "test-support"))]
    pub fn opened_path(&self) -> Option<PathBuf> {
        self.opened_path.borrow().clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn restore_cursor_visibility(&self) {
        self.cursor_visible.set(true);
    }

    #[cfg(test)]
    pub(crate) fn cursor_style(&self) -> CursorStyle {
        *self.active_cursor.lock()
    }

    #[cfg(test)]
    pub(crate) fn new(foreground_executor: ForegroundExecutor) -> Rc<Self> {
        Self::with_resources(foreground_executor, Arc::new(crate::NoopTextSystem), None)
    }

    /// Simulates connecting a display and notifies the application.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_display_added(
        &self,
        display_id: DisplayId,
        refresh_interval: Option<Duration>,
    ) {
        self.connect_display(display_id, refresh_interval);
        self.report_displays_changed();
    }

    /// Adds a display without telling App yet, as when the platform's
    /// notifications about a window arrive before those about displays.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn connect_display(
        &self,
        display_id: DisplayId,
        refresh_interval: Option<Duration>,
    ) {
        let mut display = TestDisplay::with_id(display_id);
        display.refresh_interval = refresh_interval;
        self.displays.borrow_mut().push(display);
    }

    /// Simulates disconnecting a display and notifies the application.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_display_removed(&self, display_id: DisplayId) {
        self.displays
            .borrow_mut()
            .retain(|display| display.id() != display_id);
        self.report_displays_changed();
    }

    /// Simulates a connected display changing its refresh interval.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_display_refresh_interval_change(
        &self,
        display_id: DisplayId,
        refresh_interval: Option<Duration>,
    ) {
        for display in self.displays.borrow_mut().iter_mut() {
            if display.id() == display_id {
                display.refresh_interval = refresh_interval;
            }
        }
        self.report_displays_changed();
    }

    #[cfg(any(test, feature = "test-support"))]
    fn report_displays_changed(&self) {
        let callback = self.displays_changed_callback.borrow_mut().take();
        if let Some(mut callback) = callback {
            callback();
            self.displays_changed_callback
                .borrow_mut()
                .get_or_insert(callback);
        }
    }

    pub(crate) fn with_resources(
        foreground_executor: ForegroundExecutor,
        text_system: Arc<dyn PlatformTextSystem>,
        headless_renderer_factory: Option<Rc<HeadlessRendererFn>>,
    ) -> Rc<Self> {
        Rc::new_cyclic(|weak| TestPlatform {
            platform_info: Cell::new(crate::PlatformInfo {
                os: std::cfg_select! {
                    target_os = "macos" => { crate::OperatingSystem::Mac }
                    target_os = "windows" => { crate::OperatingSystem::Windows }
                    target_os = "linux" => { crate::OperatingSystem::Linux }
                    target_os = "freebsd" => { crate::OperatingSystem::FreeBsd }
                    target_os = "ios" => { crate::OperatingSystem::Ios }
                    target_os = "android" => { crate::OperatingSystem::Android }
                    target_family = "wasm" => {
                        // Browser tests must supply the host OS with set_platform_info.
                        crate::OperatingSystem::Unknown
                    }
                    _ => { compile_error!("unsupported test platform operating system") }
                },
                target: std::cfg_select! {
                    target_family = "wasm" => { crate::PlatformTarget::Web }
                    any(
                        target_os = "macos",
                        target_os = "windows",
                        target_os = "linux",
                        target_os = "freebsd",
                        target_os = "ios",
                        target_os = "android"
                    ) => { crate::PlatformTarget::Native }
                    _ => { compile_error!("unsupported test platform target") }
                },
            }),
            foreground_executor,
            quit_callback: Default::default(),
            #[cfg(any(test, feature = "test-support"))]
            prompts: Default::default(),
            active_cursor: Default::default(),
            cursor_visible: Cell::new(true),
            displays: RefCell::new(vec![TestDisplay::new()]),
            displays_changed_callback: Default::default(),
            windows: Default::default(),
            active_window: Default::default(),
            menu_command_state: Default::default(),
            expect_restart: Default::default(),
            current_clipboard_item: Mutex::new(None),
            #[cfg(any(target_os = "linux", target_os = "freebsd"))]
            current_primary_item: Mutex::new(None),
            #[cfg(target_os = "macos")]
            current_find_pasteboard_item: Mutex::new(None),
            idle_sleep_prevention_count: Arc::new(AtomicUsize::new(0)),
            idle_sleep_prevention_delay: Cell::new(Duration::ZERO),
            idle_sleep_prevention_fails: Cell::new(false),
            weak: weak.clone(),
            opened_url: Default::default(),
            revealed_path: Default::default(),
            credentials: Default::default(),
            opened_path: Default::default(),
            system_notifications: Default::default(),
            text_system,
            headless_renderer_factory,
            open_urls_callback: Default::default(),
            reopen_callback: Default::default(),
            app_lifecycle_callback: Default::default(),
            memory_warning_callback: Default::default(),
        })
    }

    /// Receives the executable path and arguments from the next restart request.
    #[cfg(any(test, feature = "test-support"))]
    pub fn expect_restart(&self) -> oneshot::Receiver<(Option<PathBuf>, Vec<std::ffi::OsString>)> {
        let (tx, rx) = oneshot::channel();
        self.expect_restart.borrow_mut().replace(tx);
        rx
    }

    /// Answers the oldest pending save dialog. Return `None` to cancel.
    ///
    /// Panics if there is no pending save dialog.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_new_path_selection(
        &self,
        select_path: impl FnOnce(&std::path::Path) -> Option<std::path::PathBuf>,
    ) {
        let (path, tx) = self
            .prompts
            .borrow_mut()
            .new_path
            .pop_front()
            .expect("no pending new path prompt");
        tx.send(Ok(select_path(&path))).ok();
    }

    /// Answers the oldest pending open dialog. Return `None` to cancel.
    ///
    /// Panics if there is no pending open dialog or if the selection contains
    /// multiple paths when the dialog only allows one.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_path_prompt_response(
        &self,
        select_paths: impl FnOnce(&PathPromptOptions) -> Option<Vec<std::path::PathBuf>>,
    ) {
        let (options, tx) = self
            .prompts
            .borrow_mut()
            .paths
            .pop_front()
            .expect("no pending paths prompt");
        let selection = select_paths(&options);
        if let Some(paths) = &selection
            && !options.multiple
            && paths.len() > 1
        {
            panic!(
                "selected {} paths for a prompt that does not allow multiple selection",
                paths.len()
            );
        }
        tx.send(Ok(selection)).ok();
    }

    /// Returns whether an open dialog is pending.
    #[cfg(any(test, feature = "test-support"))]
    pub fn did_prompt_for_paths(&self) -> bool {
        !self.prompts.borrow().paths.is_empty()
    }

    /// Simulates clicking a button by its label in the oldest pending alert.
    ///
    /// Panics if there is no pending alert or if none of its buttons has that label.
    #[cfg(any(test, feature = "test-support"))]
    #[track_caller]
    pub fn simulate_prompt_answer(&self, response: &str) {
        let prompt = self
            .prompts
            .borrow_mut()
            .multiple_choice
            .pop_front()
            .expect("no pending multiple choice prompt");
        let Some(ix) = prompt.answers.iter().position(|a| a == response) else {
            panic!(
                "PROMPT: {}\n{:?}\n{:?}\nCannot respond with {}",
                prompt.msg, prompt.detail, prompt.answers, response
            )
        };
        prompt.tx.send(ix).ok();
    }

    /// Returns whether an alert dialog is pending.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_pending_prompt(&self) -> bool {
        !self.prompts.borrow().multiple_choice.is_empty()
    }

    /// Returns the oldest pending alert's message and detail, or `None` if no
    /// alert is pending. An alert without detail returns an empty detail string.
    #[cfg(any(test, feature = "test-support"))]
    pub fn pending_prompt(&self) -> Option<(String, String)> {
        let prompts = self.prompts.borrow();
        let prompt = prompts.multiple_choice.front()?;
        Some((
            prompt.msg.clone(),
            prompt.detail.clone().unwrap_or_default(),
        ))
    }

    /// Queues the prompt so a test can later inspect or answer it through
    /// [`Self::pending_prompt`] and [`Self::simulate_prompt_answer`].
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn prompt(
        &self,
        msg: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
    ) -> oneshot::Receiver<usize> {
        let (tx, rx) = oneshot::channel();
        let answers: Vec<String> = answers.iter().map(|s| s.label().to_string()).collect();
        self.prompts
            .borrow_mut()
            .multiple_choice
            .push_back(TestPrompt {
                msg: msg.to_string(),
                detail: detail.map(|s| s.to_string()),
                answers,
                tx,
            });
        rx
    }

    /// Benchmarks have no API to answer a prompt, so this doesn't retain it
    /// for later inspection; dropping the sender immediately cancels the
    /// returned receiver instead of leaving it pending indefinitely.
    #[cfg(not(any(test, feature = "test-support")))]
    pub(crate) fn prompt(
        &self,
        _msg: &str,
        _detail: Option<&str>,
        _answers: &[PromptButton],
    ) -> oneshot::Receiver<usize> {
        oneshot::channel().1
    }

    /// Looks up a window of this application without borrowing the app.
    /// Returns `None` after the window closes, even if an inspection handle remains.
    pub fn window(&self, handle: AnyWindowHandle) -> Option<TestWindow> {
        self.window_by_id(handle.window_id())
    }

    #[track_caller]
    pub(crate) fn expect_window(&self, handle: AnyWindowHandle) -> TestWindow {
        let Some(window) = self.window(handle) else {
            panic!("simulated test window not found: {:?}", handle.window_id());
        };
        window
    }

    pub(crate) fn window_by_id(&self, id: WindowId) -> Option<TestWindow> {
        self.windows
            .borrow()
            .get(&id)?
            .upgrade()
            .map(TestWindow::from_state)
    }

    #[cfg(feature = "bench-support")]
    pub(crate) fn windows(&self) -> Vec<TestWindow> {
        self.windows
            .borrow()
            .values()
            .filter_map(Weak::upgrade)
            .map(TestWindow::from_state)
            .collect()
    }

    fn pending_frames(&self) -> Vec<WindowId> {
        self.windows
            .borrow()
            .iter()
            .filter_map(|(&id, state)| {
                TestWindow::from_state(state.upgrade()?)
                    .frame_scheduled()
                    .then_some(id)
            })
            .collect()
    }

    /// Deliver one display tick. Recheck registration because a callback can close
    /// another window, and leave frames requested during this tick for the next one.
    pub(crate) fn dispatch_pending_frames(
        &self,
        mut should_continue: impl FnMut() -> bool,
        deliver: impl Fn(&TestWindow) -> bool,
    ) -> bool {
        let mut dispatched = false;
        for id in self.pending_frames() {
            if !should_continue() {
                break;
            }
            if let Some(window) = self.window_by_id(id) {
                dispatched |= deliver(&window);
            }
        }
        dispatched
    }

    pub(super) fn remove_window(&self, id: WindowId) {
        self.windows.borrow_mut().remove(&id);
        if self
            .active_window
            .get()
            .is_some_and(|handle| handle.window_id() == id)
        {
            self.active_window.set(None);
        }
    }

    pub(crate) fn set_active_window(&self, window: Option<AnyWindowHandle>) {
        let previous = self.active_window.replace(window);
        if previous == window {
            return;
        }

        let platform = self.weak.clone();
        self.foreground_executor
            .spawn(async move {
                let Some(platform) = platform.upgrade() else {
                    return;
                };
                if let Some(previous) = previous.and_then(|handle| platform.window(handle)) {
                    previous.simulate_active_status_change(false);
                }
                if let Some(window) = window.and_then(|handle| platform.window(handle)) {
                    window.simulate_active_status_change(true);
                }
            })
            .detach();
    }

    /// Returns whether a save dialog is pending.
    #[cfg(any(test, feature = "test-support"))]
    pub fn did_prompt_for_new_path(&self) -> bool {
        !self.prompts.borrow().new_path.is_empty()
    }

    /// Returns the number of active idle sleep prevention tokens.
    #[cfg(any(test, feature = "test-support"))]
    pub fn active_idle_sleep_preventions(&self) -> usize {
        self.idle_sleep_prevention_count.load(Ordering::SeqCst)
    }

    /// Sets the delay for subsequent idle sleep prevention acquisitions.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_idle_sleep_prevention_delay(&self, delay: Duration) {
        self.idle_sleep_prevention_delay.set(delay);
    }

    /// Sets whether subsequent idle sleep prevention acquisitions fail.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_idle_sleep_prevention_fails(&self, fails: bool) {
        self.idle_sleep_prevention_fails.set(fails);
    }

    /// Returns the application identity configured for system notifications.
    #[cfg(any(test, feature = "test-support"))]
    pub fn app_identity(&self) -> Option<(SharedString, SharedString)> {
        self.system_notifications.borrow().app_identity.clone()
    }

    /// Returns all system notifications shown during this test, in order.
    #[cfg(any(test, feature = "test-support"))]
    pub fn shown_system_notifications(&self) -> Vec<SystemNotification> {
        self.system_notifications.borrow().shown.clone()
    }

    /// Returns the system notifications currently delivered by the test platform.
    #[cfg(any(test, feature = "test-support"))]
    pub fn delivered_system_notifications(&self) -> Vec<SystemNotification> {
        self.system_notifications.borrow().delivered.clone()
    }

    /// Returns the tags of all system notifications dismissed during this test, in order.
    #[cfg(any(test, feature = "test-support"))]
    pub fn dismissed_system_notifications(&self) -> Vec<SharedString> {
        self.system_notifications.borrow().dismissed.clone()
    }

    /// Simulates the user activating a system notification.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_system_notification_response(&self, response: SystemNotificationResponse) {
        let callback = self
            .system_notifications
            .borrow_mut()
            .response_callback
            .take();
        if let Some(mut callback) = callback {
            callback(response);
            self.system_notifications
                .borrow_mut()
                .response_callback
                .get_or_insert(callback);
        }
    }
}

impl Platform for TestPlatform {
    fn platform_info(&self) -> crate::PlatformInfo {
        self.platform_info.get()
    }

    fn foreground_executor(&self) -> ForegroundExecutor {
        self.foreground_executor.clone()
    }

    fn text_system(&self) -> Arc<dyn PlatformTextSystem> {
        self.text_system.clone()
    }

    fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout> {
        Box::new(TestKeyboardLayout)
    }

    fn on_keyboard_layout_change(&self, _: Box<dyn FnMut()>) {}

    fn prevent_app_nap(&self, _reason: &str) -> ActivityGuard {
        ActivityGuard::noop()
    }

    fn prevent_idle_sleep(&self, reason: &str) -> Task<Result<ActivityGuard>> {
        let count = self.idle_sleep_prevention_count.clone();
        let fails = self.idle_sleep_prevention_fails.get();
        let reason = reason.to_owned();
        let acquire = move || {
            if fails {
                anyhow::bail!("Idle sleep prevention for {reason:?} is set to fail in this test");
            }
            count.fetch_add(1, Ordering::SeqCst);
            Ok(ActivityGuard::new(move || {
                count.fetch_sub(1, Ordering::SeqCst);
            }))
        };

        let delay = self.idle_sleep_prevention_delay.get();
        if delay.is_zero() {
            Task::ready(acquire())
        } else {
            let delay = self.foreground_executor.background_executor().timer(delay);
            self.foreground_executor.spawn(async move {
                delay.await;
                acquire()
            })
        }
    }

    fn run(&self, on_finish_launching: Box<dyn FnOnce()>) {
        on_finish_launching();
    }

    fn quit(&self) {
        self.quit_callback.request(&self.foreground_executor);
    }

    fn restart(&self, path: Option<PathBuf>, arguments: Vec<std::ffi::OsString>) {
        if let Some(tx) = self.expect_restart.take() {
            tx.send((path, arguments)).unwrap();
        }
    }

    fn activate(&self, _ignoring_other_apps: bool) {
        //
    }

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

    fn displays(&self) -> Vec<std::rc::Rc<dyn crate::PlatformDisplay>> {
        self.displays
            .borrow()
            .iter()
            .map(|display| Rc::new(display.clone()) as Rc<dyn PlatformDisplay>)
            .collect()
    }

    fn primary_display(&self) -> Option<std::rc::Rc<dyn crate::PlatformDisplay>> {
        self.displays
            .borrow()
            .first()
            .map(|display| Rc::new(display.clone()) as Rc<dyn PlatformDisplay>)
    }

    fn on_displays_changed(&self, callback: Box<dyn FnMut()>) {
        *self.displays_changed_callback.borrow_mut() = Some(callback);
    }

    fn on_validate_app_menu_command(
        &self,
        callback: Box<dyn FnMut(&dyn crate::Action) -> Option<crate::MenuCommandState>>,
    ) {
        self.menu_command_state.replace(Some(callback));
    }

    fn active_window(&self) -> Option<crate::AnyWindowHandle> {
        self.active_window.get()
    }

    fn open_window(
        &self,
        handle: AnyWindowHandle,
        params: WindowParams,
    ) -> anyhow::Result<Box<dyn crate::PlatformWindow>> {
        let renderer = match self.headless_renderer_factory.as_ref() {
            Some(factory) => factory()?,
            None => None,
        };
        let display = params
            .display_id
            .and_then(|display_id| {
                self.displays()
                    .into_iter()
                    .find(|display| display.id() == display_id)
            })
            .or_else(|| self.primary_display())
            .unwrap_or_else(|| Rc::new(TestDisplay::new()));
        let window = TestWindow::new(handle, params, self.weak.clone(), display, renderer);
        self.windows
            .borrow_mut()
            .insert(handle.window_id(), Rc::downgrade(&window.0));
        Ok(Box::new(window))
    }

    fn window_appearance(&self) -> WindowAppearance {
        WindowAppearance::Light
    }

    fn open_url(&self, url: &str) {
        *self.opened_url.borrow_mut() = Some(url.to_string())
    }

    fn on_open_urls(&self, callback: Box<dyn FnMut(Vec<String>)>) {
        self.open_urls_callback.set(Some(callback));
    }

    /// Queues the prompt so a test can later answer it through
    /// [`Self::simulate_path_prompt_response`].
    #[cfg(any(test, feature = "test-support"))]
    fn prompt_for_paths(
        &self,
        options: crate::PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<std::path::PathBuf>>>> {
        let (tx, rx) = oneshot::channel();
        self.prompts.borrow_mut().paths.push_back((options, tx));
        rx
    }

    /// Benchmarks have no API to answer a path prompt, so this doesn't
    /// retain it for later inspection; dropping the sender immediately
    /// cancels the returned receiver instead of leaving it pending
    /// indefinitely.
    #[cfg(not(any(test, feature = "test-support")))]
    fn prompt_for_paths(
        &self,
        _options: crate::PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<std::path::PathBuf>>>> {
        oneshot::channel().1
    }

    /// Queues the prompt so a test can later answer it through
    /// [`Self::simulate_new_path_selection`].
    #[cfg(any(test, feature = "test-support"))]
    fn prompt_for_new_path(
        &self,
        directory: &std::path::Path,
        _suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<std::path::PathBuf>>> {
        let (tx, rx) = oneshot::channel();
        self.prompts
            .borrow_mut()
            .new_path
            .push_back((directory.to_path_buf(), tx));
        rx
    }

    /// Benchmarks have no API to answer a new-path prompt, so this doesn't
    /// retain it for later inspection; dropping the sender immediately
    /// cancels the returned receiver instead of leaving it pending
    /// indefinitely.
    #[cfg(not(any(test, feature = "test-support")))]
    fn prompt_for_new_path(
        &self,
        _directory: &std::path::Path,
        _suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<std::path::PathBuf>>> {
        oneshot::channel().1
    }

    fn can_select_mixed_files_and_dirs(&self) -> bool {
        true
    }

    fn reveal_path(&self, path: &std::path::Path) {
        *self.revealed_path.borrow_mut() = Some(path.to_path_buf());
    }

    fn on_quit(&self, callback: Box<dyn FnMut() -> bool>) {
        self.quit_callback.set(callback);
    }

    fn on_reopen(&self, callback: Box<dyn FnMut()>) {
        self.reopen_callback.set(Some(callback));
    }

    fn on_app_lifecycle(&self, callback: Box<dyn FnMut(AppLifecyclePhase)>) {
        *self.app_lifecycle_callback.borrow_mut() = Some(callback);
    }

    fn on_memory_warning(&self, callback: Box<dyn FnMut()>) {
        *self.memory_warning_callback.borrow_mut() = Some(callback);
    }

    fn set_app_identity(&self, identifier: &str, name: &str) {
        self.system_notifications.borrow_mut().app_identity =
            Some((identifier.to_string().into(), name.to_string().into()));
    }

    fn show_system_notification(&self, notification: SystemNotification) {
        let mut system_notifications = self.system_notifications.borrow_mut();
        if system_notifications.app_identity.is_none() {
            return;
        }

        let delivered = system_notifications
            .delivered
            .iter_mut()
            .find(|delivered| delivered.tag == notification.tag);
        if let Some(delivered) = delivered {
            *delivered = notification.clone();
        } else {
            system_notifications.delivered.push(notification.clone());
        }
        system_notifications.shown.push(notification);
    }

    fn dismiss_system_notification(&self, tag: &str) -> Task<()> {
        let mut system_notifications = self.system_notifications.borrow_mut();
        system_notifications
            .delivered
            .retain(|notification| notification.tag != tag);
        system_notifications
            .dismissed
            .push(SharedString::from(tag.to_string()));
        Task::ready(())
    }

    fn on_system_notification_response(
        &self,
        callback: Box<dyn FnMut(SystemNotificationResponse)>,
    ) {
        self.system_notifications.borrow_mut().response_callback = Some(callback);
    }

    fn add_recent_document(&self, _paths: &Path) {}

    fn app_path(&self) -> Result<std::path::PathBuf> {
        anyhow::bail!("app_path is not available on the test platform")
    }

    fn path_for_auxiliary_executable(&self, _name: &str) -> Result<std::path::PathBuf> {
        anyhow::bail!("path_for_auxiliary_executable is not available on the test platform")
    }

    fn set_cursor_style(&self, style: crate::CursorStyle) {
        *self.active_cursor.lock() = style;
    }

    fn hide_cursor_until_mouse_moves(&self) {
        self.cursor_visible.set(false);
    }

    fn is_cursor_visible(&self) -> bool {
        self.cursor_visible.get()
    }

    fn should_auto_hide_scrollbars(&self) -> bool {
        false
    }

    fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        self.current_clipboard_item.lock().clone()
    }

    fn write_to_clipboard(&self, item: ClipboardItem) {
        *self.current_clipboard_item.lock() = Some(item);
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    fn read_from_primary(&self) -> Option<ClipboardItem> {
        self.current_primary_item.lock().clone()
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    fn write_to_primary(&self, item: ClipboardItem) {
        *self.current_primary_item.lock() = Some(item);
    }

    #[cfg(target_os = "macos")]
    fn read_from_find_pasteboard(&self) -> Option<ClipboardItem> {
        self.current_find_pasteboard_item.lock().clone()
    }

    #[cfg(target_os = "macos")]
    fn write_to_find_pasteboard(&self, item: ClipboardItem) {
        *self.current_find_pasteboard_item.lock() = Some(item);
    }

    fn write_credentials(&self, key: &str, username: &str, password: &[u8]) -> Task<Result<()>> {
        self.credentials
            .borrow_mut()
            .insert(key.to_owned(), (username.to_owned(), password.to_vec()));
        Task::ready(Ok(()))
    }

    fn read_credentials(&self, key: &str) -> Task<Result<Option<(String, Vec<u8>)>>> {
        Task::ready(Ok(self.credentials.borrow().get(key).cloned()))
    }

    fn delete_credentials(&self, key: &str) -> Task<Result<()>> {
        self.credentials.borrow_mut().remove(key);
        Task::ready(Ok(()))
    }

    fn register_url_scheme(&self, _: &str) -> Task<anyhow::Result<()>> {
        Task::ready(Ok(()))
    }

    fn open_with_system(&self, path: &Path) {
        *self.opened_path.borrow_mut() = Some(path.to_path_buf());
    }
}

struct TestKeyboardLayout;

impl PlatformKeyboardLayout for TestKeyboardLayout {
    fn id(&self) -> &str {
        "gpui.keyboard.example"
    }

    fn name(&self) -> &str {
        "gpui.keyboard.example"
    }
}
