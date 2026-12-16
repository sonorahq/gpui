use std::{panic, sync::mpsc, time::Duration};

use futures::{FutureExt, StreamExt, channel::mpsc::unbounded, future::LocalBoxFuture};
use gpui::{AsyncApp, QuitMode};
use libtest_mimic::{Arguments, Trial};

pub(crate) struct NativeTest {
    pub name: &'static str,
    pub run: fn(&mut AsyncApp) -> LocalBoxFuture<'_, ()>,
}

inventory::collect!(NativeTest);

pub(crate) fn run() {
    let mut args = Arguments::from_args();
    args.test_threads = Some(1);
    cfg_select! {
        any(target_os = "linux", target_os = "freebsd") => {
            use std::env::var_os;
            let x11 = cfg!(feature = "x11") && var_os("DISPLAY").is_some();
            let wayland = cfg!(feature = "wayland")
                && (var_os("WAYLAND_DISPLAY").is_some() || var_os("WAYLAND_SOCKET").is_some());
            // A missing display in a smoke job must fail rather than skip.
            let ignore = var_os("GPUI_SMOKE_COMPOSITOR").is_none()
                && (var_os("GPUI_HEADLESS").is_some() || !(x11 || wayland));
        }
        _ => { let ignore = false; }
    }
    let (send, mut cases) = unbounded();
    let trials = inventory::iter::<NativeTest>
        .into_iter()
        .map(|case| {
            let send = send.clone();
            Trial::test(case.name, move || {
                let (reply, result) = mpsc::channel();
                send.unbounded_send((case, reply)).unwrap();
                match result.recv_timeout(Duration::from_secs(30)) {
                    Ok(Ok(())) => Ok(()),
                    Ok(Err(payload)) => panic::resume_unwind(payload),
                    Err(error) => {
                        // The event loop may be wedged. Don't queue more cases behind this one.
                        eprintln!("{}: waiting for native event loop: {error}", case.name);
                        std::process::exit(1);
                    }
                }
            })
            .with_ignored_flag(ignore)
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
    let app = gpui_platform::application().with_quit_mode(QuitMode::Explicit);
    // On macOS this hides the Dock icon without disabling native windows.
    #[cfg(target_os = "macos")]
    let app = app.with_windowing(gpui::WindowingRequest::Headless);
    app.background_executor()
        .dedicated()
        .name("native-test-runner")
        .spawn(move |_| async move { libtest_mimic::run(&args, trials).exit() })
        .detach();
    app.run(move |cx| {
        #[cfg(any(target_os = "linux", target_os = "freebsd"))]
        if let Ok(expected) = std::env::var("GPUI_SMOKE_COMPOSITOR") {
            assert_eq!(cx.compositor_name(), expected);
        }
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
