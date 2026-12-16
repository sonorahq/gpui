use crate::{
    test,
    transition::{change_bounds, open_managed_window, wait_for_visibility},
    window::wait_for_wayland_presentation,
};
use futures::channel::oneshot;
use gpui::{AsyncApp, Bounds, EmptyView, Pixels, WindowBounds, WindowHandle, WindowVisibility};
use libtest_mimic::Completion;

#[test(window_manager)]
async fn fullscreen_restores_windowed_bounds(cx: &mut AsyncApp) {
    let handle = open_managed_window(cx).await;
    let initial = handle.update(cx, |_, window, _| window.bounds()).unwrap();
    for entering in [true, false] {
        cfg_select! {
            target_os = "macos" => {
                // SAFETY: Both notification names are available on every supported macOS.
                let name = unsafe {
                    if entering {
                        objc2_app_kit::NSWindowDidEnterFullScreenNotification
                    } else {
                        objc2_app_kit::NSWindowDidExitFullScreenNotification
                    }
                };
                crate::macos::change_and_wait(handle, name, |window| window.toggle_fullscreen(), cx).await;
            }
            _ => {
                let before = handle.update(cx, |_, window, _| window.bounds()).unwrap();
                change_bounds(
                    handle,
                    |window| window.toggle_fullscreen(),
                    move |window| {
                        let frame = window.bounds();
                        eprintln!("fullscreen request {entering}: fullscreen={}, frame={frame:?}, before={before:?}", window.is_fullscreen());
                        (window.is_fullscreen() == entering && frame.size != before.size).then_some(())
                    },
                    cx,
                ).await;
            }
        }
        let (fullscreen, frame, saved) = handle
            .update(cx, |_, window, _| {
                (
                    window.is_fullscreen(),
                    window.bounds(),
                    window.window_bounds(),
                )
            })
            .unwrap();
        assert_eq!(fullscreen, entering);
        if entering {
            assert_ne!(frame.size, initial.size);
            // A Wayland configure precedes presentation. Let the compositor
            // receive the fullscreen buffer before reversing the transition.
            wait_for_wayland_presentation(handle, cx).await;
            // X11 reports current geometry, not the WM's private restore frame.
            if cx.update(|cx| cx.compositor_name() != "X11") {
                let WindowBounds::Fullscreen(restore) = saved else {
                    panic!("expected fullscreen restore bounds, got {saved:?}");
                };
                assert_eq!(restore.size, initial.size);
                #[cfg(any(target_os = "macos", target_os = "windows"))]
                assert_eq!(restore.origin, initial.origin);
            }
            handle
                .update(cx, |_, window, _| window.set_bounds(initial, None))
                .unwrap();
            cx.foreground_executor().spawn(async {}).await;
            assert_eq!(
                handle.update(cx, |_, window, _| window.bounds()).unwrap(),
                frame
            );
        } else {
            assert_eq!(frame.size, initial.size);
            // AppKit can reposition the restored window against the menu bar.
            // Its saved origin was checked before leaving fullscreen.
            #[cfg(target_os = "windows")]
            assert_eq!(frame.origin, initial.origin);
            assert_eq!(saved, WindowBounds::Windowed(frame));
        }
    }
}

async fn maximize(handle: WindowHandle<EmptyView>, cx: &mut AsyncApp) -> Bounds<Pixels> {
    let initial = handle.update(cx, |_, window, _| window.bounds()).unwrap();
    let (frame, saved) = change_bounds(
        handle,
        |window| window.zoom_window(),
        move |window| {
            // X11 may report the WM state before the new geometry.
            (window.is_maximized() && window.bounds().size != initial.size)
                .then(|| (window.bounds(), window.window_bounds()))
        },
        cx,
    )
    .await;
    assert!(frame.size.width > initial.size.width || frame.size.height > initial.size.height);
    cfg_select! {
        target_os = "macos" => assert_eq!(saved, WindowBounds::Windowed(frame)),
        target_os = "windows" => assert_eq!(saved, WindowBounds::Maximized(initial)),
        _ => assert!(matches!(saved, WindowBounds::Maximized(_))),
    }

    initial
}

#[test(window_manager)]
async fn zoom_twice_restores_the_windowed_frame(cx: &mut AsyncApp) -> Completion {
    if std::env::var("GPUI_SMOKE_COMPOSITOR").as_deref() == Ok("Wayland") {
        return Completion::ignored_with("Sway does not implement xdg_toplevel maximization");
    }

    let handle = open_managed_window(cx).await;
    let initial = maximize(handle, cx).await;
    let restored = change_bounds(
        handle,
        |window| window.zoom_window(),
        move |window| {
            (!window.is_maximized() && window.bounds() == initial).then(|| window.window_bounds())
        },
        cx,
    )
    .await;
    assert_eq!(restored, WindowBounds::Windowed(initial));
    Completion::Completed
}

async fn minimize(handle: WindowHandle<EmptyView>, cx: &mut AsyncApp) {
    cfg_select! {
        target_os = "macos" => {
            // A covered AppKit window may already be hidden before minimization.
            // SAFETY: This notification is available on every supported macOS.
            let name = unsafe { objc2_app_kit::NSWindowDidMiniaturizeNotification };
            crate::macos::change_and_wait(handle, name, |window| window.minimize_window(), cx).await;
        }
        _ => {
            handle.update(cx, |_, window, _| window.minimize_window()).unwrap();
        }
    }
    wait_for_visibility(handle, WindowVisibility::Hidden, cx).await;
}

async fn minimize_and_reactivate(handle: WindowHandle<EmptyView>, cx: &mut AsyncApp) {
    let (initial, was_maximized) = handle
        .update(cx, |_, window, _| (window.bounds(), window.is_maximized()))
        .unwrap();
    minimize(handle, cx).await;
    cfg_select! {
        target_os = "macos" => {
            // SAFETY: This notification is available on every supported macOS.
            let name = unsafe { objc2_app_kit::NSWindowDidDeminiaturizeNotification };
            crate::macos::change_and_wait(handle, name, |window| window.activate_window(), cx).await;
        }
        _ => {
            handle.update(cx, |_, window, _| window.activate_window()).unwrap();
        }
    }
    // The OS may deny foreground focus. Check presentation, not focus stealing.
    wait_for_visibility(handle, WindowVisibility::Visible, cx).await;
    let (send, frame) = oneshot::channel();
    handle
        .update(cx, |_, window, _| {
            window.on_next_frame(move |window, cx| {
                let _ = send.send((
                    window.bounds(),
                    window.is_maximized(),
                    window.display(cx).map(|d| d.visible_bounds()),
                ));
            });
        })
        .unwrap();
    let (restored, maximized, work_area) = frame.await.unwrap();
    assert_eq!(restored, initial);
    // macOS derives is_maximized from the current visible screen size. The
    // Dock can change that size when adding/removing a minimized window.
    let expected = if cfg!(target_os = "macos") {
        restored.size == work_area.expect("restored window has a display").size
    } else {
        was_maximized
    };
    assert_eq!(maximized, expected);
}

#[test(window_manager)]
async fn activation_restores_a_minimized_window_and_resumes_frames(
    cx: &mut AsyncApp,
) -> Completion {
    if cx.update(|cx| cx.compositor_name() == "Wayland") {
        return Completion::ignored_with(
            "Wayland has no minimized-state acknowledgement or unminimize request",
        );
    }
    let handle = open_managed_window(cx).await;
    minimize_and_reactivate(handle, cx).await;
    maximize(handle, cx).await;
    minimize_and_reactivate(handle, cx).await;
    Completion::Completed
}

#[test(window_manager)]
async fn closing_a_minimized_window_releases_its_root(cx: &mut AsyncApp) -> Completion {
    if cx.update(|cx| cx.compositor_name() == "Wayland") {
        return Completion::ignored_with("Wayland has no minimized-state acknowledgement");
    }
    let handle = open_managed_window(cx).await;
    minimize(handle, cx).await;
    let root = handle
        .update(cx, |_, window, cx| {
            window.remove_window();
            cx.weak_entity()
        })
        .unwrap();
    assert!(root.upgrade().is_none());
    Completion::Completed
}
