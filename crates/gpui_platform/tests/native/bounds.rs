use crate::{
    desktop::window_options,
    test,
    transition::{change_bounds, open_managed_window},
    window::{open_window, open_with_options},
};
use futures::channel::oneshot;
use gpui::{
    AppContext, AsyncApp, Bounds, EmptyView, Pixels, Size, TitlebarOptions, Window, WindowBounds,
    WindowHandle, WindowOptions, point, px, size,
};

#[test]
async fn explicit_size_applies_to_the_initial_frame(cx: &mut AsyncApp) {
    let options = window_options();
    let requested = options.window_bounds.unwrap().get_bounds().size;
    let (send, initial) = oneshot::channel();
    cx.open_window(options, move |window, cx| {
        // Inspect the frame before a window manager can reconfigure it. A native
        // title bar can make the viewport smaller than the requested frame.
        let scale = window.scale_factor();
        send.send((window.bounds().size, scale)).unwrap();
        cx.new(|_| EmptyView)
    })
    .await
    .unwrap();
    let (actual, scale) = initial.await.unwrap();
    assert_eq!(
        actual.to_device_pixels(scale),
        requested.to_device_pixels(scale)
    );
}

#[test]
async fn windowed_bounds_describe_the_open_frame(cx: &mut AsyncApp) {
    let handle = open_window(cx).await;
    let (frame, restore, viewport) = handle
        .update(cx, |_, window, _| {
            (
                window.bounds(),
                window.window_bounds(),
                window.viewport_size(),
            )
        })
        .unwrap();
    // The compositor controls placement, and the frame may include native decorations.
    assert_eq!(restore, WindowBounds::Windowed(frame));
    assert!(viewport.width > px(0.) && viewport.height > px(0.));
    assert!(frame.size.width >= viewport.width && frame.size.height >= viewport.height);
}

#[test]
async fn small_frame_uses_the_platform_viewport(cx: &mut AsyncApp) {
    // Leave room for a native titlebar even on platforms that don't clamp the frame.
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds::new(
            point(px(40.), px(40.)),
            size(px(320.), px(64.)),
        ))),
        ..window_options()
    };
    let handle = open_with_options(options, cx).await;
    let (viewport, native) = handle
        .update(cx, |_, window, _| {
            (window.viewport_size(), window.visual_viewport_bounds().size)
        })
        .unwrap();
    assert_eq!(viewport, native);
    assert!(viewport.width > px(0.) && viewport.height > px(0.));
}

// `resize` targets the drawable area; `set_bounds` targets the outer frame.
async fn change_size(
    handle: WindowHandle<EmptyView>,
    requested: Size<Pixels>,
    measure: fn(&Window) -> Size<Pixels>,
    change: impl FnOnce(&mut Window),
    cx: &mut AsyncApp,
) {
    let (frame, restore) = change_bounds(
        handle,
        change,
        move |window| {
            let scale = window.scale_factor();
            (measure(window).to_device_pixels(scale) == requested.to_device_pixels(scale))
                .then(|| (window.bounds(), window.window_bounds()))
        },
        cx,
    )
    .await;
    assert_eq!(restore, WindowBounds::Windowed(frame));
    // A later notification in the same dispatch must not restore a stale size.
    let (actual, scale) = handle
        .update(cx, |_, window, _| (measure(window), window.scale_factor()))
        .unwrap();
    assert_eq!(
        actual.to_device_pixels(scale),
        requested.to_device_pixels(scale)
    );
}

#[test]
async fn resize_updates_viewport_with_and_without_a_titlebar(cx: &mut AsyncApp) {
    for titlebar in [None, Some(TitlebarOptions::default())] {
        let handle = open_with_options(
            WindowOptions {
                titlebar,
                ..window_options()
            },
            cx,
        )
        .await;
        let requested = size(px(480.), px(320.));
        change_size(
            handle,
            requested,
            Window::viewport_size,
            |window| window.resize(requested),
            cx,
        )
        .await;
        handle
            .update(cx, |_, window, _| window.remove_window())
            .unwrap();
    }
}

#[test]
async fn successive_resize_bursts_apply_the_last_request(cx: &mut AsyncApp) {
    let handle = open_window(cx).await;
    // Backends can coalesce intermediate sizes. Wait for each burst to finish
    // before reversing direction on the same window.
    let mut sizes = [
        size(px(400.), px(280.)),
        size(px(480.), px(320.)),
        size(px(560.), px(400.)),
    ];
    for _ in 0..2 {
        change_size(
            handle,
            sizes[2],
            Window::viewport_size,
            |window| {
                for size in sizes {
                    window.resize(size);
                }
            },
            cx,
        )
        .await;
        sizes.reverse();
    }
}

#[test]
async fn set_bounds_round_trips_through_reopening(cx: &mut AsyncApp) {
    let handle = open_window(cx).await;
    let requested = Bounds::new(point(px(80.), px(80.)), size(px(520.), px(360.)));
    change_size(
        handle,
        requested.size,
        |window| window.bounds().size,
        |window| window.set_bounds(requested, None),
        cx,
    )
    .await;
    let (frame, saved, display_id, scale) = handle
        .update(cx, |_, window, cx| {
            let display_id = window.display(cx).map(|display| display.id());
            window.remove_window();
            (
                window.bounds(),
                window.window_bounds(),
                display_id,
                window.scale_factor(),
            )
        })
        .unwrap();
    assert_eq!(saved, WindowBounds::Windowed(frame));
    let reopened = open_with_options(
        WindowOptions {
            window_bounds: Some(saved),
            display_id,
            ..window_options()
        },
        cx,
    )
    .await;
    let restored = reopened.update(cx, |_, window, _| window.bounds()).unwrap();
    // Wayland owns placement and X11 window managers can override it.
    assert_eq!(
        restored.size.to_device_pixels(scale),
        frame.size.to_device_pixels(scale)
    );
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        assert_eq!(
            frame.to_device_pixels(scale),
            requested.to_device_pixels(scale)
        );
        assert_eq!(
            restored.to_device_pixels(scale),
            frame.to_device_pixels(scale)
        );
    }
}

#[test(window_manager)]
async fn mapped_window_accepts_a_new_frame_size(cx: &mut AsyncApp) {
    let handle = open_managed_window(cx).await;
    let initial = handle.update(cx, |_, window, _| window.bounds()).unwrap();
    let mut requested = initial;
    requested.size = size(px(480.), px(320.));
    for frame in [requested, initial] {
        change_size(
            handle,
            frame.size,
            |window| window.bounds().size,
            |window| window.set_bounds(frame, None),
            cx,
        )
        .await;
    }
}

// X11 and Wayland ignore the display argument, not the bounds request.
#[cfg(any(target_os = "macos", target_os = "windows"))]
#[test]
async fn disconnected_display_does_not_change_bounds(cx: &mut AsyncApp) {
    let handle = open_window(cx).await;
    let before = handle
        .update(cx, |_, window, _| {
            let before = window.bounds();
            let requested = Bounds::new(point(px(80.), px(80.)), size(px(520.), px(360.)));
            window.set_bounds(requested, Some(gpui::DisplayId::new(0)));
            before
        })
        .unwrap();
    // Both backends queue placement on the foreground executor.
    cx.foreground_executor().spawn(async {}).await;
    assert_eq!(
        handle.update(cx, |_, window, _| window.bounds()).unwrap(),
        before
    );
}
