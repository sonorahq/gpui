use crate::{test, window::open_window};
use block2::RcBlock;
use futures::{StreamExt, channel::mpsc};
use gpui::{AsyncApp, EmptyView, Window, WindowHandle};
use objc2::MainThreadMarker;
use objc2_app_kit::{NSApplication, NSView};
use objc2_foundation::{NSNotification, NSNotificationCenter, NSNotificationName};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

/// Bounds can change before AppKit finishes animating a transition. Wait for
/// the specific window's completion notification before requesting the inverse.
pub(crate) async fn change_and_wait(
    handle: WindowHandle<EmptyView>,
    name: &NSNotificationName,
    change: impl FnOnce(&mut Window),
    cx: &mut AsyncApp,
) {
    let center = NSNotificationCenter::defaultCenter();
    let (send, mut received) = mpsc::unbounded();
    let block = RcBlock::new(move |_: std::ptr::NonNull<NSNotification>| {
        let _ = send.unbounded_send(());
    });
    let observer = handle
        .update(cx, |_, window, _| {
            let RawWindowHandle::AppKit(raw) =
                HasWindowHandle::window_handle(window).unwrap().as_raw()
            else {
                panic!("expected an AppKit view");
            };
            // SAFETY: GPUI owns the live NSView for this update on the main thread.
            let view = unsafe { raw.ns_view.cast::<NSView>().as_ref() };
            let native = view.window().expect("view is attached to its window");
            // SAFETY: The object matches the window notification. The center copies
            // the block, which only sends on a thread-safe channel.
            let observer = unsafe {
                center.addObserverForName_object_queue_usingBlock(
                    Some(name),
                    Some(&native),
                    None,
                    &block,
                )
            };
            change(window);
            observer
        })
        .unwrap();
    received.next().await.unwrap();
    // SAFETY: This is the registration token returned by this center above.
    unsafe { center.removeObserver(observer.as_ref()) };
}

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
