use crate::{
    desktop::window_options,
    test,
    transition::{change_bounds, open_with_options},
};
use gpui::{AsyncApp, WindowKind, WindowOptions, px, size};
use libtest_mimic::Completion;

#[test]
async fn popup_keeps_requested_origin_after_resize(cx: &mut AsyncApp) -> Completion {
    if cx.update(|cx| cx.compositor_name()) != "X11" {
        return Completion::ignored_with("requires X11 override-redirect windows");
    }

    let options = WindowOptions {
        kind: WindowKind::PopUp,
        ..window_options()
    };
    let requested = options.window_bounds.unwrap().get_bounds();
    let handle = open_with_options(options, cx).await;
    let resized = size(px(480.), px(320.));
    let (actual, scale) = change_bounds(
        handle,
        |window| window.resize(resized),
        move |window| {
            let scale = window.scale_factor();
            let actual = window.window_bounds().get_bounds().to_device_pixels(scale);
            (actual.size == resized.to_device_pixels(scale)).then_some((actual, scale))
        },
        cx,
    )
    .await;
    assert_eq!(actual.origin, requested.to_device_pixels(scale).origin);
    Completion::Completed
}
