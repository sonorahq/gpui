use gpui::{Bounds, WindowBounds, WindowOptions, point, px, size};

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
