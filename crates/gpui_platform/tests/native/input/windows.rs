use super::Probe;
use gpui::{AsyncApp, Pixels, Point, Window, WindowHandle};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use windows::Win32::{
    Foundation::{HWND, LPARAM, WPARAM},
    UI::{Input::KeyboardAndMouse::VK_F8, WindowsAndMessaging::*},
};

fn hwnd(window: &Window) -> HWND {
    let RawWindowHandle::Win32(raw) = HasWindowHandle::window_handle(window).unwrap().as_raw()
    else {
        panic!("expected an HWND");
    };
    HWND(raw.hwnd.get() as _)
}

pub(super) async fn press_f8(handle: WindowHandle<Probe>, cx: &mut AsyncApp) {
    handle
        .update(cx, |_, window, _| {
            let hwnd = hwnd(window);
            let key = WPARAM(VK_F8.0.into());
            // Repeat count 1, F8 scan code, previous-state and transition bits for release.
            let down = 1 | (0x42 << 16);
            // SAFETY: These queued messages target the live test HWND and carry no pointers.
            unsafe {
                PostMessageW(Some(hwnd), WM_KEYDOWN, key, LPARAM(down)).unwrap();
                PostMessageW(Some(hwnd), WM_KEYUP, key, LPARAM(down | (3 << 30))).unwrap();
            }
        })
        .unwrap();
}

pub(super) async fn click(handle: WindowHandle<Probe>, position: Point<Pixels>, cx: &mut AsyncApp) {
    handle
        .update(cx, |_, window, _| {
            let hwnd = hwnd(window);
            let p = super::device_point(position, window.scale_factor());
            let coords = LPARAM((p.x | (p.y << 16)) as isize);
            // SAFETY: Both messages use client coordinates and target only this live test HWND.
            unsafe {
                PostMessageW(Some(hwnd), WM_LBUTTONDOWN, WPARAM(1), coords).unwrap();
                PostMessageW(Some(hwnd), WM_LBUTTONUP, WPARAM(0), coords).unwrap();
            }
        })
        .unwrap();
}
