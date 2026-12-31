//! Tells whether other windows hide all of a window. The compositor goes on taking frames from a
//! covered window without a word, so the only way to know is to look at what lies above it.

use smallvec::{SmallVec, smallvec};
use windows::Win32::{
    Foundation::{COLORREF, HWND, LPARAM, RECT},
    Graphics::{
        Dwm::{
            DWMSBT_TRANSIENTWINDOW, DWMWA_EXTENDED_FRAME_BOUNDS, DWMWA_SYSTEMBACKDROP_TYPE,
            DWMWINDOWATTRIBUTE, DwmGetWindowAttribute,
        },
        Gdi::{GetWindowRgnBox, RGN_ERROR},
    },
    UI::WindowsAndMessaging::{
        EnumWindows, GWL_EXSTYLE, GetLayeredWindowAttributes, IsZoomed,
        LAYERED_WINDOW_ATTRIBUTES_FLAGS, LWA_ALPHA, WINDOW_EX_STYLE, WS_EX_LAYERED,
        WS_EX_NOREDIRECTIONBITMAP, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT,
    },
};

use crate::display::{available_monitors, get_monitor_info};
use crate::util::get_window_long;
use crate::window::is_window_presentable;

/// How far a rounded window corner can reach into its frame, in physical pixels at 300% scale.
const CORNER: i32 = 24;

/// More separate visible pieces than this count as a visible window.
const MAX_PIECES: usize = 32;

type Pieces = SmallVec<[RECT; 8]>;

/// What is left of a window while the windows above it are walked from the top.
struct Search {
    hwnd: HWND,
    monitors: SmallVec<[RECT; 4]>,
    visible: Pieces,
    /// Whether the walk got as far as the window itself.
    found: bool,
}

/// Whether opaque windows above `hwnd` hide every part of it that lies on a monitor. A window whose
/// styles say that it may let something through counts as if it were not there. One that blends
/// through the compositor, as with `DwmEnableBlurBehindWindow`, looks opaque here.
pub(super) fn is_covered(hwnd: HWND) -> bool {
    let Some(frame) = frame_bounds(hwnd) else {
        return false;
    };
    let monitors: SmallVec<[RECT; 4]> = available_monitors()
        .into_iter()
        .filter_map(|monitor| get_monitor_info(monitor).ok())
        .map(|info| info.monitorInfo.rcMonitor)
        .collect();
    let visible: Pieces = monitors
        .iter()
        .filter_map(|monitor| intersection(frame, *monitor))
        .collect();
    if visible.is_empty() {
        return false;
    }
    let mut search = Search {
        hwnd,
        monitors,
        visible,
        found: false,
    };
    // SAFETY: EnumWindows calls back synchronously, with exclusive access to the search. Stopping
    // the walk early makes it report an error, which says nothing here.
    let _ = unsafe {
        EnumWindows(
            Some(visit),
            LPARAM(std::ptr::from_mut(&mut search) as isize),
        )
    };
    search.found && search.visible.is_empty()
}

unsafe extern "system" fn visit(hwnd: HWND, data: LPARAM) -> windows::core::BOOL {
    // SAFETY: `is_covered` passes a search that outlives the walk and is not used meanwhile.
    let search = unsafe { &mut *(data.0 as *mut Search) };
    if hwnd == search.hwnd {
        search.found = true;
        return false.into();
    }
    if is_opaque(hwnd)
        && let Some(frame) = frame_bounds(hwnd)
    {
        // SAFETY: The query takes a window handle and no pointers.
        let square = unsafe { IsZoomed(hwnd) }.as_bool()
            || search
                .monitors
                .iter()
                .any(|monitor| intersection(frame, *monitor) == Some(*monitor));
        match square {
            true => search.visible = without(&search.visible, frame),
            false => {
                for part in between_corners(frame) {
                    search.visible = without(&search.visible, part);
                }
            }
        }
    }
    (search.visible.len() <= MAX_PIECES).into()
}

/// Whether nothing shows through `hwnd` within its frame, as far as its styles tell.
fn is_opaque(hwnd: HWND) -> bool {
    if !is_window_presentable(hwnd) {
        return false;
    }
    let style = WINDOW_EX_STYLE(get_window_long(hwnd, GWL_EXSTYLE) as u32);
    if style.0 & (WS_EX_TRANSPARENT | WS_EX_NOREDIRECTIONBITMAP | WS_EX_TOOLWINDOW).0 != 0 {
        return false;
    }
    if style.contains(WS_EX_LAYERED) {
        let mut alpha = 0;
        let mut flags = LAYERED_WINDOW_ATTRIBUTES_FLAGS::default();
        // SAFETY: Both pointers are valid for the call. It fails for a window that draws its own
        // alpha.
        let read = unsafe {
            GetLayeredWindowAttributes(
                hwnd,
                None::<*mut COLORREF>,
                Some(&raw mut alpha),
                Some(&raw mut flags),
            )
        };
        if read.is_err() || flags != LWA_ALPHA || alpha != u8::MAX {
            return false;
        }
    }
    let mut region = RECT::default();
    // SAFETY: The rectangle is valid for the call, which fails for a window without a region.
    if unsafe { GetWindowRgnBox(hwnd, &raw mut region) } != RGN_ERROR {
        return false;
    }
    dwm_attribute::<i32>(hwnd, DWMWA_SYSTEMBACKDROP_TYPE) != Some(DWMSBT_TRANSIENTWINDOW.0)
}

/// The part of the screen a window draws on, without its shadow and resize borders.
fn frame_bounds(hwnd: HWND) -> Option<RECT> {
    dwm_attribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS)
}

/// Reads an attribute whose type is the plain integer or rectangle `T`.
fn dwm_attribute<T: Default>(hwnd: HWND, attribute: DWMWINDOWATTRIBUTE) -> Option<T> {
    let mut value = T::default();
    // SAFETY: The buffer is valid for writes of the size passed with it.
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            attribute,
            (&raw mut value).cast(),
            std::mem::size_of::<T>() as u32,
        )
    }
    .ok()
    .map(|()| value)
}

/// The parts of a window's frame that rounded corners leave alone.
fn between_corners(frame: RECT) -> [RECT; 2] {
    [
        RECT {
            left: frame.left + CORNER,
            right: frame.right - CORNER,
            ..frame
        },
        RECT {
            top: frame.top + CORNER,
            bottom: frame.bottom - CORNER,
            ..frame
        },
    ]
}

fn intersection(a: RECT, b: RECT) -> Option<RECT> {
    let both = RECT {
        left: a.left.max(b.left),
        top: a.top.max(b.top),
        right: a.right.min(b.right),
        bottom: a.bottom.min(b.bottom),
    };
    (both.left < both.right && both.top < both.bottom).then_some(both)
}

/// What is left of `pieces` once `cover` is cut out of each.
fn without(pieces: &[RECT], cover: RECT) -> Pieces {
    let mut left = Pieces::new();
    for piece in pieces {
        let Some(cut) = intersection(*piece, cover) else {
            left.push(*piece);
            continue;
        };
        let around: SmallVec<[RECT; 4]> = smallvec![
            RECT {
                bottom: cut.top,
                ..*piece
            },
            RECT {
                top: cut.bottom,
                ..*piece
            },
            RECT {
                top: cut.top,
                bottom: cut.bottom,
                right: cut.left,
                ..*piece
            },
            RECT {
                top: cut.top,
                bottom: cut.bottom,
                left: cut.right,
                ..*piece
            },
        ];
        left.extend(
            around
                .into_iter()
                .filter(|part| part.left < part.right && part.top < part.bottom),
        );
    }
    left
}

#[cfg(test)]
mod tests {
    use super::{RECT, between_corners, without};

    fn rect(left: i32, top: i32, right: i32, bottom: i32) -> RECT {
        RECT {
            left,
            top,
            right,
            bottom,
        }
    }

    #[test]
    fn two_windows_side_by_side_cover_what_neither_covers_alone() {
        let window = [rect(10, 10, 110, 60)];
        let left = without(&window, rect(0, 0, 50, 100));
        assert_eq!(left.as_slice(), [rect(50, 10, 110, 60)]);
        assert!(without(&left, rect(50, 0, 200, 100)).is_empty());
        assert_eq!(without(&left, rect(51, 0, 200, 100)).len(), 1);
    }

    #[test]
    fn a_hole_leaves_the_four_parts_around_it() {
        let left = without(&[rect(0, 0, 100, 100)], rect(40, 40, 60, 60));
        let area: i32 = left
            .iter()
            .map(|part| (part.right - part.left) * (part.bottom - part.top))
            .sum();
        assert_eq!((left.len(), area), (4, 100 * 100 - 20 * 20));
    }

    #[test]
    fn a_window_under_rounded_corners_of_the_same_size_still_shows() {
        let frame = rect(0, 0, 400, 300);
        let mut left = without(&[frame], frame);
        assert!(left.is_empty());
        left = [frame].into_iter().collect();
        for part in between_corners(frame) {
            left = without(&left, part);
        }
        assert_eq!(left.len(), 4);
    }
}
