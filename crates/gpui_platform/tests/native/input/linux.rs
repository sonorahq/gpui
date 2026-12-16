use super::Probe;
use async_process::Command;
use gpui::{AsyncApp, Pixels, Point, WindowHandle};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

fn x11_window(handle: WindowHandle<Probe>, cx: &mut AsyncApp) -> String {
    handle
        .update(cx, |_, window, _| {
            let RawWindowHandle::Xcb(raw) =
                HasWindowHandle::window_handle(window).unwrap().as_raw()
            else {
                panic!("expected an XCB window");
            };
            raw.window.to_string()
        })
        .unwrap()
}

pub(super) async fn press_f8(handle: WindowHandle<Probe>, cx: &mut AsyncApp) {
    assert!(crate::runner::isolated_display(cx));
    let status = if cx.update(|cx| cx.compositor_name() == "Wayland") {
        // A headless seat can have no keyboard until wtype creates one. Its
        // stdin command blocks after uploading the keymap. Close the pipe to
        // allow F8 only once the compositor has focused our window.
        let mut keyboard = Command::new("wtype")
            .args(["-", "-k", "F8"])
            .stdin(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let (send, focused) = futures::channel::oneshot::channel();
        let subscription = handle
            .update(cx, |_, window, cx| {
                if window.is_window_active() {
                    return None;
                }
                let mut send = Some(send);
                Some(cx.observe_window_activation(window, move |_, window, _| {
                    if window.is_window_active()
                        && let Some(send) = send.take()
                    {
                        let _ = send.send(());
                    }
                }))
            })
            .unwrap();
        if let Some(_subscription) = subscription {
            focused.await.unwrap();
        }
        drop(keyboard.stdin.take());
        keyboard.status().await
    } else {
        Command::new("xdotool")
            .args(["windowfocus", &x11_window(handle, cx), "key", "F8"])
            .status()
            .await
    };
    assert!(status.unwrap().success());
}

pub(super) async fn click(handle: WindowHandle<Probe>, position: Point<Pixels>, cx: &mut AsyncApp) {
    assert!(crate::runner::isolated_display(cx));
    let p = handle
        .update(cx, |_, window, _| {
            super::device_point(position, window.scale_factor())
        })
        .unwrap();
    let status = Command::new("xdotool")
        .args([
            "mousemove",
            "--window",
            &x11_window(handle, cx),
            &p.x.to_string(),
            &p.y.to_string(),
            "click",
            "1",
        ])
        .status()
        .await
        .unwrap();
    assert!(status.success());
}
