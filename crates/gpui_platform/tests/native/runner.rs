use std::{panic, sync::mpsc, time::Duration};

use futures::{FutureExt, StreamExt, channel::mpsc::unbounded, future::LocalBoxFuture};
use gpui::{AsyncApp, QuitMode};
use libtest_mimic::{Arguments, Completion, Trial};

pub(crate) struct NativeTest {
    pub name: &'static str,
    pub window_manager: bool,
    pub run: fn(&mut AsyncApp) -> LocalBoxFuture<'_, Completion>,
}

inventory::collect!(NativeTest);

/// Only the window test script sets this marker, after starting its own server.
/// `--ignored` and `GPUI_TEST_WINDOW_MANAGER` are not clipboard or input opt-ins.
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
pub(crate) fn isolated_display(cx: &AsyncApp) -> bool {
    use std::env::var_os;
    let compositor = cx.update(|cx| cx.compositor_name());
    let display = match compositor {
        "X11" => var_os("DISPLAY"),
        "Wayland" => var_os("WAYLAND_DISPLAY"),
        _ => return false,
    };
    var_os("GPUI_TEST_COMPOSITOR").is_some_and(|name| name == compositor)
        && display.is_some()
        && var_os("GPUI_TEST_ISOLATED_DISPLAY") == display
}

pub(crate) fn run() {
    let mut args = Arguments::from_args();
    args.test_threads = Some(1);
    let ignore = crate::desktop::skip_without_display();
    let managed = std::env::var("GPUI_TEST_WINDOW_MANAGER").as_deref() == Ok("1");
    let (send, mut cases) = unbounded();
    let trials = inventory::iter::<NativeTest>
        .into_iter()
        .map(|case| {
            let send = send.clone();
            Trial::ignorable_test(case.name, move || {
                let (reply, result) = mpsc::channel();
                send.unbounded_send((case, reply)).unwrap();
                match result.recv_timeout(Duration::from_secs(30)) {
                    Ok(Ok(completion)) => Ok(completion),
                    Ok(Err(payload)) => panic::resume_unwind(payload),
                    Err(error) => {
                        // The event loop may be wedged. Don't queue more cases behind this one.
                        eprintln!("{}: waiting for native event loop: {error}", case.name);
                        std::process::exit(1);
                    }
                }
            })
            .with_ignored_flag(ignore || (case.window_manager && !managed))
        })
        .collect::<Vec<_>>();

    // Discovery and headless test runs don't need a display connection.
    if args.list
        || trials
            .iter()
            .all(|trial| args.is_filtered_out(trial) || args.is_ignored(trial))
    {
        libtest_mimic::run(&args, trials).exit();
    }

    // The synchronous runner waits off-thread so the platform can keep dispatching
    // events on main, including while a test awaits a native callback.
    // Closing the last window between cases must not exit the application.
    let app = crate::desktop::application(QuitMode::Explicit);
    // Managed cases need a regular app for fullscreen and Dock minimization.
    // Keep the policy stable while AppKit finishes transitions between cases.
    #[cfg(target_os = "macos")]
    let app = if managed || args.ignored || args.include_ignored {
        app.with_windowing(gpui::WindowingRequest::Windowed(
            gpui::GraphicalEnvironment::detect(),
        ))
    } else {
        app
    };
    app.background_executor()
        .dedicated()
        .name("native-test-runner")
        .spawn(move |_| async move { libtest_mimic::run(&args, trials).exit() })
        .detach();
    app.run(move |cx| {
        crate::desktop::check_compositor(cx);
        cx.spawn(async move |cx| {
            while let Some((case, reply)) = cases.next().await {
                let result = panic::AssertUnwindSafe((case.run)(cx)).catch_unwind().await;
                for handle in cx.update(|cx| cx.windows()) {
                    // A panic inside WindowHandle::update can leave the window
                    // unavailable. Don't mask the original assertion failure.
                    let _ = handle.update(cx, |_, window, _| window.remove_window());
                }
                let _ = reply.send(result);
            }
        })
        .detach();
    });
    panic!("Native event loop exited before the test runner finished");
}
