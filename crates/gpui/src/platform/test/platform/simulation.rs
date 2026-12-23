//! Controls and inspection of the simulated platform for tests. Benchmarks don't compile this.

use super::TestPlatform;
#[cfg(test)]
use crate::CursorStyle;
use crate::{
    DisplayId, PathPromptOptions, PlatformDisplay as _, PromptButton, SharedString,
    SystemNotification, SystemNotificationResponse, platform::test::TestDisplay,
};
use anyhow::Result;
use futures::channel::oneshot;
use std::{collections::VecDeque, path::PathBuf, sync::atomic::Ordering, time::Duration};

struct TestPrompt {
    msg: String,
    detail: Option<String>,
    answers: Vec<String>,
    tx: oneshot::Sender<usize>,
}

#[derive(Default)]
pub(super) struct TestPrompts {
    multiple_choice: VecDeque<TestPrompt>,
    pub(super) new_path: VecDeque<(PathBuf, oneshot::Sender<Result<Option<PathBuf>>>)>,
    pub(super) paths: VecDeque<(
        PathPromptOptions,
        oneshot::Sender<Result<Option<Vec<PathBuf>>>>,
    )>,
}

impl TestPlatform {
    /// Sets the runtime platform identity reported to the application.
    pub fn set_platform_info(&self, info: crate::PlatformInfo) {
        self.platform_info.set(info);
    }

    /// Returns the last URL the application asked the platform to open.
    pub fn opened_url(&self) -> Option<String> {
        self.opened_url.borrow().clone()
    }

    /// Returns the last path the application asked to reveal in the file manager.
    pub fn revealed_path(&self) -> Option<PathBuf> {
        self.revealed_path.borrow().clone()
    }

    /// Returns the last path the application opened with the system.
    pub fn opened_path(&self) -> Option<PathBuf> {
        self.opened_path.borrow().clone()
    }

    pub(crate) fn restore_cursor_visibility(&self) {
        self.cursor_visible.set(true);
    }

    /// Simulates connecting a display and notifies the application.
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
    pub fn simulate_display_removed(&self, display_id: DisplayId) {
        self.displays
            .borrow_mut()
            .retain(|display| display.id() != display_id);
        self.report_displays_changed();
    }

    /// Simulates a connected display changing its refresh interval.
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

    fn report_displays_changed(&self) {
        let callback = self.displays_changed_callback.borrow_mut().take();
        if let Some(mut callback) = callback {
            callback();
            self.displays_changed_callback
                .borrow_mut()
                .get_or_insert(callback);
        }
    }

    /// Receives the executable path and arguments from the next restart request.
    pub fn expect_restart(&self) -> oneshot::Receiver<(Option<PathBuf>, Vec<std::ffi::OsString>)> {
        let (tx, rx) = oneshot::channel();
        self.expect_restart.borrow_mut().replace(tx);
        rx
    }

    /// Answers the oldest pending save dialog. Return `None` to cancel.
    ///
    /// Panics if there is no pending save dialog.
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
    pub fn did_prompt_for_paths(&self) -> bool {
        !self.prompts.borrow().paths.is_empty()
    }

    /// Simulates clicking a button by its label in the oldest pending alert.
    ///
    /// Panics if there is no pending alert or if none of its buttons has that label.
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
    pub fn has_pending_prompt(&self) -> bool {
        !self.prompts.borrow().multiple_choice.is_empty()
    }

    /// Returns the oldest pending alert's message and detail, or `None` if no
    /// alert is pending. An alert without detail returns an empty detail string.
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

    /// Returns whether a save dialog is pending.
    pub fn did_prompt_for_new_path(&self) -> bool {
        !self.prompts.borrow().new_path.is_empty()
    }

    /// Returns the number of active idle sleep prevention tokens.
    pub fn active_idle_sleep_preventions(&self) -> usize {
        self.idle_sleep_prevention_count.load(Ordering::SeqCst)
    }

    /// Sets the delay for subsequent idle sleep prevention acquisitions.
    pub fn set_idle_sleep_prevention_delay(&self, delay: Duration) {
        self.idle_sleep_prevention_delay.set(delay);
    }

    /// Sets whether subsequent idle sleep prevention acquisitions fail.
    pub fn set_idle_sleep_prevention_fails(&self, fails: bool) {
        self.idle_sleep_prevention_fails.set(fails);
    }

    /// Returns the application identity configured for system notifications.
    pub fn app_identity(&self) -> Option<(SharedString, SharedString)> {
        self.system_notifications.borrow().app_identity.clone()
    }

    /// Returns all system notifications shown during this test, in order.
    pub fn shown_system_notifications(&self) -> Vec<SystemNotification> {
        self.system_notifications.borrow().shown.clone()
    }

    /// Returns the system notifications currently delivered by the test platform.
    pub fn delivered_system_notifications(&self) -> Vec<SystemNotification> {
        self.system_notifications.borrow().delivered.clone()
    }

    /// Returns the tags of all system notifications dismissed during this test, in order.
    pub fn dismissed_system_notifications(&self) -> Vec<SharedString> {
        self.system_notifications.borrow().dismissed.clone()
    }

    /// Simulates the user activating a system notification.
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

#[cfg(test)]
impl TestPlatform {
    pub(crate) fn cursor_style(&self) -> CursorStyle {
        *self.active_cursor.lock()
    }
}
