use crate::{test, window::open_window};
use gpui::AsyncApp;
use objc2::MainThreadMarker;
use objc2_app_kit::NSApplication;

#[test]
fn runs_on_appkit_main_thread() {
    let main = MainThreadMarker::new().expect("native tests must run on the main thread");
    assert!(NSApplication::sharedApplication(main).isRunning());
}

#[test]
async fn window_title_round_trip(cx: &mut AsyncApp) {
    let handle = open_window(cx).await;
    let title = handle
        .update(cx, |_, window, _| {
            window.set_window_title("GPUI – native");
            window.window_title()
        })
        .unwrap();
    assert_eq!(title, "GPUI – native");
}
