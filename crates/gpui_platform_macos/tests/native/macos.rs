use crate::input::ime::{Edit, field};
use crate::test;
use block2::RcBlock;
use futures::{StreamExt, channel::mpsc};
use gpui::{AppContext, WindowBounds, WindowOptions, WindowVisibility};
use gpui::{AsyncApp, EmptyView, Window, WindowHandle};
use objc2::{MainThreadMarker, class, msg_send, rc::Retained};
use objc2_app_kit::{NSApplication, NSCursor, NSView};
use objc2_foundation::{NSNotification, NSNotificationCenter, NSNotificationName};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

pub(crate) fn native_view(window: &Window) -> objc2::rc::Retained<NSView> {
    let RawWindowHandle::AppKit(raw) = HasWindowHandle::window_handle(window).unwrap().as_raw()
    else {
        panic!("expected an AppKit view");
    };
    // SAFETY: GPUI owns a live NSView for this update on the main thread.
    unsafe { objc2::rc::Retained::retain(raw.ns_view.cast::<NSView>().as_ptr()) }.unwrap()
}

/// Bounds can change before AppKit finishes animating a transition. Wait for
/// the specific window's completion notification before requesting the inverse.
async fn change_and_wait(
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
            let view = native_view(window);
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
async fn hover_follows_tracking_events_without_focus(cx: &mut AsyncApp) {
    use objc2_app_kit::{NSEvent, NSEventModifierFlags, NSEventType};
    use objc2_foundation::NSPoint;

    let handle = open_window(false, cx).await;
    let view = handle
        .update(cx, |_, window, _| native_view(window))
        .unwrap();
    let number = view.window().unwrap().windowNumber();
    for (kind, hovered) in [
        (NSEventType::MouseEntered, true),
        (NSEventType::MouseExited, false),
    ] {
        // SAFETY: The event carries no user data and targets the live test window.
        let event = unsafe {
            NSEvent::enterExitEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_trackingNumber_userData(
                kind, NSPoint::ZERO, NSEventModifierFlags::empty(), 0., number, None, 0, 0, std::ptr::null_mut(),
            )
        }.unwrap();
        if hovered {
            view.mouseEntered(&event);
        } else {
            view.mouseExited(&event);
        }
        cx.foreground_executor().spawn(async {}).await;
        handle
            .update(cx, |_, window, _| {
                assert!(!window.is_window_active());
                assert_eq!(window.is_window_hovered(), hovered);
            })
            .unwrap();
    }
}

#[test]
async fn window_title_round_trip(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    let title = handle
        .update(cx, |_, window, _| {
            window.set_window_title("GPUI – native");
            window.window_title()
        })
        .unwrap();
    assert_eq!(title, "GPUI – native");
}

#[test]
async fn window_reports_metal_device(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    let specs = handle
        .update(cx, |_, window, _| window.gpu_specs())
        .unwrap()
        .unwrap();
    assert!(!specs.device_name.is_empty());
    assert_eq!(specs.driver_name, "Metal");
    assert!(!specs.driver_info.is_empty());
}

#[test]
async fn window_resize_cursors_are_distinct_from_column_and_row_cursors(cx: &mut AsyncApp) {
    MainThreadMarker::new().expect("cursors must be used on the main thread");
    // SAFETY: These `NSCursor` class methods return cursors, and this runs on the
    // main thread. GPUI uses the same private methods for its window resize styles.
    let (east_west, north_south): (Retained<NSCursor>, Retained<NSCursor>) = unsafe {
        (
            msg_send![class!(NSCursor), _windowResizeEastWestCursor],
            msg_send![class!(NSCursor), _windowResizeNorthSouthCursor],
        )
    };
    #[expect(
        deprecated,
        reason = "GPUI uses these cursors for its column and row styles"
    )]
    let (column, row) = (
        NSCursor::resizeLeftRightCursor(),
        NSCursor::resizeUpDownCursor(),
    );

    // `debug_state` maps AppKit's current cursor back to the style GPUI sets it for.
    let original = NSCursor::currentCursor();
    let styles = [&east_west, &column, &north_south, &row].map(|cursor| {
        cursor.set();
        cx.update(|cx| cx.debug_state())["platform"]["current_cursor_style"].clone()
    });
    original.set();

    assert_eq!(
        styles,
        [
            "ResizeLeftRight",
            "ResizeColumn",
            "ResizeUpDown",
            "ResizeRow"
        ]
    );
}

async fn open_window(show: bool, cx: &mut AsyncApp) -> WindowHandle<EmptyView> {
    let options = WindowOptions {
        show,
        ..crate::desktop::window_options()
    };
    cx.open_window(options, |_, cx| cx.new(|_| EmptyView))
        .await
        .unwrap()
}

#[test(window_manager)]
async fn fullscreen_restores_windowed_bounds(cx: &mut AsyncApp) {
    let handle = open_window(true, cx).await;
    let initial = handle.update(cx, |_, window, _| window.bounds()).unwrap();
    // SAFETY: Both notification names are available on every supported macOS.
    let (enter, exit) = unsafe {
        (
            objc2_app_kit::NSWindowDidEnterFullScreenNotification,
            objc2_app_kit::NSWindowDidExitFullScreenNotification,
        )
    };
    change_and_wait(handle, enter, |window| window.toggle_fullscreen(), cx).await;
    let frame = handle
        .update(cx, |_, window, _| {
            assert!(window.is_fullscreen());
            assert_eq!(window.window_bounds(), WindowBounds::Fullscreen(initial));
            let frame = window.bounds();
            assert_ne!(frame.size, initial.size);
            window.set_bounds(initial, None);
            frame
        })
        .unwrap();
    cx.foreground_executor().spawn(async {}).await;
    assert_eq!(
        handle.update(cx, |_, window, _| window.bounds()).unwrap(),
        frame
    );
    change_and_wait(handle, exit, |window| window.toggle_fullscreen(), cx).await;
    handle
        .update(cx, |_, window, _| {
            assert!(!window.is_fullscreen());
            // AppKit may reposition the restored window against the menu bar.
            assert_eq!(window.bounds().size, initial.size);
            assert_eq!(
                window.window_bounds(),
                WindowBounds::Windowed(window.bounds())
            );
        })
        .unwrap();
}

async fn minimize(handle: WindowHandle<EmptyView>, cx: &mut AsyncApp) {
    // A covered AppKit window may already be hidden before minimization.
    // SAFETY: This notification is available on every supported macOS.
    let name = unsafe { objc2_app_kit::NSWindowDidMiniaturizeNotification };
    change_and_wait(handle, name, |window| window.minimize_window(), cx).await;
    wait_for_visibility(handle, WindowVisibility::Hidden, cx).await;
}

// GPUI can publish the visibility change after the AppKit notification.
async fn wait_for_visibility(
    handle: WindowHandle<EmptyView>,
    expected: WindowVisibility,
    cx: &mut AsyncApp,
) {
    let (send, changed) = futures::channel::oneshot::channel();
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

#[test(window_manager)]
async fn closing_a_minimized_window_releases_its_root(cx: &mut AsyncApp) {
    let handle = open_window(true, cx).await;
    minimize(handle, cx).await;
    let root = handle
        .update(cx, |_, window, cx| {
            window.remove_window();
            cx.weak_entity()
        })
        .unwrap();
    assert!(root.upgrade().is_none());
}

#[test]
async fn maximized_state_matches_appkit_for_near_and_offset_frames(cx: &mut AsyncApp) {
    let handle = open_window(false, cx).await;
    handle
        .update(cx, |_, window, _| {
            let native = native_view(window).window().unwrap();
            let work_area = native.screen().unwrap().visibleFrame();
            // Keep the top edge fixed, as when the Dock changes height.
            let mut shorter = work_area;
            shorter.origin.y += 2.;
            shorter.size.height -= 2.;
            let mut offset = work_area;
            offset.origin.x += 20.;
            for frame in [shorter, offset] {
                native.setFrame_display(frame, false);
                assert_eq!(
                    window.is_maximized(),
                    native.isZoomed(),
                    "frame {:?}, work area {work_area:?}",
                    native.frame()
                );
            }
        })
        .unwrap();
}

#[test(window_manager)]
async fn activation_restores_a_minimized_window_and_resumes_frames(cx: &mut AsyncApp) {
    let handle = open_window(true, cx).await;
    minimize_and_restore(handle, RestoreState::Windowed, cx).await;
    let (send, maximized) = futures::channel::oneshot::channel();
    let subscription = handle
        .update(cx, |_, window, cx| {
            let mut send = Some(send);
            let subscription = cx.observe_window_bounds(window, move |_, window, _| {
                if window.is_maximized()
                    && let Some(send) = send.take()
                {
                    let _ = send.send(());
                }
            });
            window.zoom_window();
            subscription
        })
        .unwrap();
    maximized.await.unwrap();
    drop(subscription);
    minimize_and_restore(handle, RestoreState::Zoomed, cx).await;
}

enum RestoreState {
    Windowed,
    Zoomed,
}

async fn minimize_and_restore(
    handle: WindowHandle<EmptyView>,
    state: RestoreState,
    cx: &mut AsyncApp,
) {
    let initial = handle.update(cx, |_, window, _| window.bounds()).unwrap();
    minimize(handle, cx).await;
    // SAFETY: This notification is available on every supported macOS.
    let name = unsafe { objc2_app_kit::NSWindowDidDeminiaturizeNotification };
    change_and_wait(handle, name, |window| window.activate_window(), cx).await;
    wait_for_visibility(handle, WindowVisibility::Visible, cx).await;
    let (send, frame) = futures::channel::oneshot::channel();
    handle
        .update(cx, |_, window, _| {
            window.on_next_frame(move |window, _| {
                let _ = send.send((window.bounds(), window.visibility(), window.is_maximized()));
            });
        })
        .unwrap();
    let (bounds, visibility, maximized) = frame.await.unwrap();
    assert_eq!(visibility, WindowVisibility::Visible);
    match state {
        RestoreState::Windowed => {
            assert_eq!(bounds, initial);
            assert!(!maximized);
        }
        // The Dock can change the zoomed frame during minimization.
        RestoreState::Zoomed => assert!(maximized, "restored {bounds:?}, initially {initial:?}"),
    }
}

#[test]
async fn appkit_preserves_utf16_ranges_and_unmarks_without_a_commit(cx: &mut AsyncApp) {
    use objc2::msg_send;
    use objc2_foundation::{NSRange, NSString};

    let (handle, mut edits) = field(cx).await;
    let view = handle
        .update(cx, |_, window, _| crate::macos::native_view(window))
        .unwrap();
    let text = NSString::from_str("🦀あ");
    // SAFETY: GPUI's retained view implements these NSTextInputClient methods.
    // The NSString and NSRange values live through the synchronous calls.
    unsafe {
        let _: () = msg_send![&*view, setMarkedText: &*text, selectedRange: NSRange::new(2, 1), replacementRange: NSRange::new(0, 0)];
        let marked: NSRange = msg_send![&*view, markedRange];
        assert_eq!(marked, NSRange::new(0, 3));
        let _: () = msg_send![&*view, unmarkText];
        let marked: bool = msg_send![&*view, hasMarkedText];
        assert!(!marked);
    }
    assert_eq!(
        edits.next().await,
        Some(Edit::Mark {
            replacement: Some(0..0),
            text: "🦀あ".into(),
            selection: Some(2..3),
        })
    );
    assert_eq!(edits.next().await, Some(Edit::Unmark));
    assert!(
        edits.try_recv().is_err(),
        "unmark must not also commit text"
    );
}
