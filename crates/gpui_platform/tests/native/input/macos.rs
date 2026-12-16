use super::Probe;
use crate::macos::native_view;
use gpui::{AsyncApp, Pixels, Point, WindowHandle};
use objc2_app_kit::{NSEvent, NSEventModifierFlags, NSEventType};
use objc2_foundation::{NSPoint, NSString};

pub(super) async fn press_f8(handle: WindowHandle<Probe>, cx: &mut AsyncApp) {
    // AppKit calls back into GPUI synchronously. Release the app borrow first.
    let view = handle
        .update(cx, |_, window, _| native_view(window))
        .unwrap();
    let number = view.window().unwrap().windowNumber();
    let key = NSString::from_str("\u{f70b}");
    for kind in [NSEventType::KeyDown, NSEventType::KeyUp] {
        let event = NSEvent::keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode(
            kind, NSPoint::default(), NSEventModifierFlags::Function, 0., number, None, &key, &key, false, 100,
        ).unwrap();
        if kind == NSEventType::KeyDown {
            view.keyDown(&event);
        } else {
            view.keyUp(&event);
        }
    }
}

pub(super) async fn click(handle: WindowHandle<Probe>, position: Point<Pixels>, cx: &mut AsyncApp) {
    let view = handle
        .update(cx, |_, window, _| native_view(window))
        .unwrap();
    let number = view.window().unwrap().windowNumber();
    let location = NSPoint::new(
        position.x.as_f32().into(),
        view.bounds().size.height - f64::from(position.y.as_f32()),
    );
    for kind in [NSEventType::LeftMouseDown, NSEventType::LeftMouseUp] {
        let event = NSEvent::mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure(
            kind, location, NSEventModifierFlags::empty(), 0., number, None, 1, 1, 0.,
        ).unwrap();
        if kind == NSEventType::LeftMouseDown {
            view.mouseDown(&event);
        } else {
            view.mouseUp(&event);
        }
    }
}
