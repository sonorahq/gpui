use crate::desktop::window_options;
use futures::channel::oneshot;
use gpui::{AppContext, AsyncApp, EmptyView, Render, Window, WindowHandle, WindowOptions};

pub(crate) async fn open_window(cx: &mut AsyncApp) -> WindowHandle<EmptyView> {
    open_with_options(window_options(), cx).await
}

pub(crate) async fn open_with_options(
    options: WindowOptions,
    cx: &mut AsyncApp,
) -> WindowHandle<EmptyView> {
    let handle = cx
        .open_window(options, |_, cx| cx.new(|_| EmptyView))
        .await
        .unwrap();
    // Wayland's first configure can overwrite an early resize.
    wait_for_wayland_presentation(handle, cx).await;
    handle
}

/// The first callback precedes presentation; the next follows the buffer commit.
pub(crate) async fn wait_for_wayland_presentation<V: Render + 'static>(
    handle: WindowHandle<V>,
    cx: &mut AsyncApp,
) {
    if cx.update(|cx| cx.compositor_name() == "Wayland") {
        let (send, mapped) = oneshot::channel();
        handle
            .update(cx, |_, window, _| {
                window.on_next_frame(move |window, _| {
                    window.on_next_frame(move |_, _| {
                        let _ = send.send(());
                    });
                });
            })
            .unwrap();
        mapped.await.unwrap();
    }
}

/// Subscribe before making the request. A move, resize and state change can
/// arrive in separate callbacks or be coalesced into a single notification.
pub(crate) async fn change_bounds<T: 'static>(
    handle: WindowHandle<EmptyView>,
    request: impl FnOnce(&mut Window),
    sample: impl Fn(&Window) -> Option<T> + 'static,
    cx: &mut AsyncApp,
) -> T {
    let (send, observed) = oneshot::channel();
    let _subscription = handle
        .update(cx, |_, window, cx| {
            let mut send = Some(send);
            let subscription = cx.observe_window_bounds(window, move |_, window, _| {
                if let Some(value) = sample(window)
                    && let Some(send) = send.take()
                {
                    let _ = send.send(value);
                }
            });
            request(window);
            subscription
        })
        .unwrap();
    observed
        .await
        .expect("window closed before the bounds changed")
}

/// X11 routes placement requests through the window manager only after MapNotify.
/// On Windows the initial ShowWindow is queued on the foreground executor.
pub(crate) async fn open_managed_window(cx: &mut AsyncApp) -> WindowHandle<EmptyView> {
    let handle = open_with_options(
        WindowOptions {
            show: true,
            ..window_options()
        },
        cx,
    )
    .await;
    // AppKit orders the window synchronously. Its visibility reports occlusion,
    // so a mapped but covered window might never become visible.
    if cfg!(target_os = "macos") {
        return handle;
    }
    wait_for_visibility(handle, gpui::WindowVisibility::Visible, cx).await;
    handle
}

pub(crate) async fn wait_for_visibility<V: gpui::Render + 'static>(
    handle: WindowHandle<V>,
    expected: gpui::WindowVisibility,
    cx: &mut AsyncApp,
) {
    let (send, changed) = oneshot::channel();
    let subscription = handle
        .update(cx, |_, window, _| {
            if window.visibility() == expected {
                return None;
            }
            let mut send = Some(send);
            Some(window.observe_window_visibility(move |visibility, _, _| {
                if visibility == expected
                    && let Some(send) = send.take()
                {
                    let _ = send.send(());
                }
            }))
        })
        .unwrap();
    if let Some(_subscription) = subscription {
        changed.await.unwrap();
    }
}
