//! Shared setup for the native window and process lifecycle test targets.

use gpui::{App, Application, Bounds, QuitMode, WindowBounds, WindowOptions, point, px, size};

pub(crate) fn window_options() -> WindowOptions {
    WindowOptions {
        app_id: Some("gpui-native-test".into()),
        window_bounds: Some(WindowBounds::Windowed(Bounds::new(
            point(px(40.), px(40.)),
            size(px(360.), px(240.)),
        ))),
        show: cfg!(any(target_os = "linux", target_os = "freebsd")),
        focus: false,
        ..Default::default()
    }
}

pub(crate) fn skip_without_display() -> bool {
    cfg_select! {
        any(target_os = "linux", target_os = "freebsd") => {
            use std::env::var_os;
            let x11 = cfg!(feature = "x11") && var_os("DISPLAY").is_some();
            let wayland = cfg!(feature = "wayland")
                && (var_os("WAYLAND_DISPLAY").is_some() || var_os("WAYLAND_SOCKET").is_some());
            // A missing display in a window test job must fail rather than skip.
            var_os("GPUI_TEST_COMPOSITOR").is_none()
                && (var_os("GPUI_HEADLESS").is_some() || !(x11 || wayland))
        }
        _ => false,
    }
}

pub(crate) fn application(mode: QuitMode) -> Application {
    let app = gpui_platform::application().with_quit_mode(mode);
    // On macOS this hides the Dock icon without disabling native windows.
    #[cfg(target_os = "macos")]
    let app = app.with_windowing(gpui::WindowingRequest::Headless);
    app
}

pub(crate) fn check_compositor(cx: &App) {
    if let Ok(expected) = std::env::var("GPUI_TEST_COMPOSITOR") {
        assert_eq!(cx.compositor_name(), expected);
    }
}
