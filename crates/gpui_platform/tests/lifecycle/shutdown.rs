use std::{env, rc::Rc, time::Duration};

use async_process::Command;
use futures::{FutureExt, channel::oneshot, select};
use gpui::{
    AppContext, AsyncApp, Context, IntoElement, QuitMode, Render, Styled, Window, WindowHandle,
    WindowKind, WindowOptions, div, rgb,
};
use libtest_mimic::{Arguments, Failed, Trial};

use crate::desktop;

const CHILD: &str = "GPUI_LIFECYCLE_SCENARIO";
const COMPLETED: &str = "GPUI shutdown completed";

#[derive(Clone, Copy)]
enum Scenario {
    QuitWithOpenWindows,
    LastWindowClosed,
    ExplicitQuit,
    Headless,
}

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Self::QuitWithOpenWindows => "quit_releases_open_windows_and_awaits_observers",
            Self::LastWindowClosed => "closing_only_the_last_window_quits",
            Self::ExplicitQuit => "explicit_quit_allows_reopening_after_last_close",
            Self::Headless => "headless_windows_draw_and_resize",
        }
    }
}

pub(crate) fn run() {
    let scenarios = [
        Scenario::QuitWithOpenWindows,
        Scenario::LastWindowClosed,
        Scenario::ExplicitQuit,
        Scenario::Headless,
    ];
    if let Some(name) = env::var_os(CHILD) {
        let scenario = scenarios
            .into_iter()
            .find(|s| name == s.name())
            .expect("unknown scenario");
        let mode = match scenario {
            Scenario::Headless => return crate::headless::run_child(COMPLETED),
            Scenario::LastWindowClosed => QuitMode::LastWindowClosed,
            Scenario::QuitWithOpenWindows | Scenario::ExplicitQuit => QuitMode::Explicit,
        };
        desktop::application(mode).run(move |cx| {
            desktop::check_compositor(cx);
            cx.spawn(async move |cx| exercise(scenario, cx).await)
                .detach();
        });
        return;
    }

    let mut args = Arguments::from_args();
    args.test_threads = Some(1);
    let trials = scenarios
        .into_iter()
        .map(|scenario| {
            Trial::test(scenario.name(), move || {
                async_io::block_on(run_child(scenario))
            })
            .with_ignored_flag(match scenario {
                Scenario::Headless => false,
                Scenario::QuitWithOpenWindows
                | Scenario::LastWindowClosed
                | Scenario::ExplicitQuit => desktop::skip_without_display(),
            })
        })
        .collect();
    libtest_mimic::run(&args, trials).exit();
}

#[expect(
    clippy::disallowed_methods,
    reason = "the parent has no GPUI executor; the watchdog must outlive a wedged child event loop"
)]
async fn run_child(scenario: Scenario) -> Result<(), Failed> {
    let mut command = Command::new(env::current_exe()?);
    command.env(CHILD, scenario.name()).kill_on_drop(true);
    let output = select! {
        output = command.output().fuse() => output?,
        _ = async_io::Timer::after(Duration::from_secs(30)).fuse() => {
            return Err("application did not exit after 30 seconds".into());
        }
    };
    // AppKit terminates the process rather than returning from Application::run.
    // Require evidence from inside the shutdown future as well as a clean exit.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let completions = stdout.lines().filter(|line| *line == COMPLETED).count();
    if !output.status.success() || completions != 1 {
        return Err(format!(
            "child exited with {}; expected one shutdown completion, got {completions}\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(())
}

struct LifecycleView;

impl Render for LifecycleView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().bg(rgb(0x505050))
    }
}

async fn open(cx: &mut AsyncApp, options: WindowOptions) -> WindowHandle<LifecycleView> {
    cx.open_window(options, |_, cx| cx.new(|_| LifecycleView))
        .await
        .unwrap()
}

async fn exercise(scenario: Scenario, cx: &mut AsyncApp) {
    let hidden = || WindowOptions {
        show: false,
        ..desktop::window_options()
    };
    let first = open(cx, hidden()).await;
    let popup = WindowOptions {
        show: true,
        kind: WindowKind::PopUp,
        ..desktop::window_options()
    };
    let (second, expected_open) = match scenario {
        Scenario::ExplicitQuit => {
            first
                .update(cx, |_, window, _| window.remove_window())
                .unwrap();
            assert!(cx.update(|cx| cx.windows().is_empty()));
            (open(cx, popup).await, 1)
        }
        Scenario::LastWindowClosed => {
            // Exercise a normal application window except on AppKit, where
            // an occluded window may never receive a frame signal.
            let visible = cfg_select! {
                target_os = "macos" => popup,
                _ => WindowOptions { show: true, ..desktop::window_options() },
            };
            let second = open(cx, visible).await;
            first
                .update(cx, |_, window, _| window.remove_window())
                .unwrap();
            assert_eq!(cx.update(|cx| cx.windows()), vec![second.into()]);
            (second, 0)
        }
        Scenario::QuitWithOpenWindows => (open(cx, hidden()).await, 2),
        Scenario::Headless => unreachable!("runs in its own application"),
    };
    if !matches!(scenario, Scenario::QuitWithOpenWindows) {
        // Callbacks run before presentation. Keep the surviving or reopened
        // window alive through the first frame and into the next one.
        let (send, frame) = oneshot::channel();
        second
            .update(cx, |_, window, _| {
                window.on_next_frame(move |window, _| {
                    window.on_next_frame(move |_, _| {
                        let _ = send.send(());
                    });
                });
            })
            .unwrap();
        frame.await.unwrap();
    }
    let (root, text) = second
        .update(cx, |_, window, cx| {
            (cx.weak_entity(), Rc::downgrade(window.text_system()))
        })
        .unwrap();
    cx.update(|cx| {
        cx.on_app_quit(move |cx| {
            let count = cx.windows().len();
            let root = root.clone();
            let text = text.clone();
            async move {
                assert_eq!(count, expected_open);
                assert!(root.upgrade().is_none(), "retained root view");
                assert!(text.upgrade().is_none(), "retained window text system");
                // A runner that polls observers just once must not pass.
                let mut pending = true;
                std::future::poll_fn(|cx| {
                    if std::mem::take(&mut pending) {
                        cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    } else {
                        std::task::Poll::Ready(())
                    }
                })
                .await;
                println!("{COMPLETED}");
            }
        })
        .detach();
    });
    second
        .update(cx, |_, window, cx| match scenario {
            Scenario::LastWindowClosed => window.remove_window(),
            Scenario::ExplicitQuit => cx.quit(),
            Scenario::QuitWithOpenWindows => {
                window.on_next_frame(|_, _| {});
                cx.quit();
            }
            Scenario::Headless => unreachable!("runs in its own application"),
        })
        .unwrap();
}
