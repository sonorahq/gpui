use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use gpui::{FrameRequestSource, PlatformFrameSignal};
use gpui_util::ResultExt;
use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;
use windows::Win32::{
    Foundation::{HWND, LPARAM, WPARAM},
    Graphics::Gdi::{RDW_INVALIDATE, RedrawWindow},
    System::Threading::GetCurrentThreadId,
    UI::WindowsAndMessaging::{EnumThreadWindows, IsWindowVisible, PostMessageW},
};

use crate::messages::WM_GPUI_PRESENTABILITY_CHANGED;
use crate::vsync_worker::{Pace, VsyncWorker};
use crate::window::{WindowsWindowInner, cover, is_cloaked, is_shown_and_not_minimized};
use crate::wrapper::SafeHwnd;

/// How long a window that draws can stay covered before it is noticed.
const COVER_CHECK_WHILE_DRAWING: Duration = Duration::from_millis(250);

/// The least time between two looks at a covered window while another one keeps the worker at the
/// pace of the display.
const UNCOVER_CHECK_AT_VSYNC: Duration = Duration::from_millis(10);

/// How old the picture of a covered window that wants to draw can get. Windows does not tell that a
/// window above it blends with what is below, so a covered window may still be seen.
const COVERED_FRAME_INTERVAL: Duration = Duration::from_secs(1);

/// Keeps UI and vsync entries in registration order. Only the UI thread
/// can resolve a registered HWND to its Rust window.
pub(crate) struct WindowRegistry {
    windows: RefCell<SmallVec<[(HWND, Weak<WindowsWindowInner>); 4]>>,
    vsync: Arc<VsyncWindows>,
}

impl WindowRegistry {
    pub(crate) fn new(validation_number: usize) -> Rc<Self> {
        Rc::new(Self {
            windows: RefCell::default(),
            vsync: Arc::new(VsyncWindows {
                windows: RwLock::default(),
                validation_number,
                find_covered: AtomicBool::new(!cfg!(test)),
            }),
        })
    }

    pub(super) fn register(&self, window: &Rc<WindowsWindowInner>) -> anyhow::Result<()> {
        // Native placement can deliver WM_DESTROY before the window is registered.
        anyhow::ensure!(!window.destroyed.get(), "window destroyed during creation");
        let hwnd = window.hwnd;
        let mut windows = self.windows.borrow_mut();
        let mut vsync = self.vsync.windows.write();
        debug_assert_eq!(windows.len(), vsync.len());
        debug_assert!(!windows.iter().any(|(handle, _)| *handle == hwnd));
        windows.push((hwnd, Rc::downgrade(window)));
        vsync.push(VsyncWindow {
            handle: hwnd.into(),
            frame_signal: window.state.frame_signal.clone(),
            frame_requested: window.state.frame_requested.clone(),
            presentable: AtomicBool::new(false),
            covered: window.state.covered.clone(),
            cover_checked: Mutex::new(None),
            covered_frame: Mutex::new(Instant::now()),
        });
        Ok(())
    }

    pub(super) fn remove(&self, hwnd: HWND) {
        let mut windows = self.windows.borrow_mut();
        let Some(index) = windows.iter().position(|(handle, _)| *handle == hwnd) else {
            return;
        };
        let mut vsync = self.vsync.windows.write();
        debug_assert_eq!(windows.len(), vsync.len());
        debug_assert_eq!(vsync[index].handle.as_raw(), hwnd);
        windows.remove(index);
        vsync.remove(index);
    }

    pub(crate) fn get(&self, hwnd: HWND) -> Option<Rc<WindowsWindowInner>> {
        self.windows
            .borrow()
            .iter()
            .find(|(handle, _)| *handle == hwnd)
            .and_then(|(_, window)| window.upgrade())
    }

    /// Keep owned windows and minimized windows in native Z order. Unlike
    /// minimization, hiding clears WS_VISIBLE and takes a window out of the stack.
    pub(crate) fn window_stack(&self) -> Option<impl Iterator<Item = Rc<WindowsWindowInner>>> {
        let windows = thread_windows()?;
        Some(windows.into_iter().filter_map(|hwnd| {
            let window = self.get(hwnd)?;
            // SAFETY: IsWindowVisible queries the HWND without retaining it.
            let visible = unsafe { IsWindowVisible(hwnd) }.as_bool();
            (visible && !window.destroyed.get()).then_some(window)
        }))
    }

    pub(crate) fn activation_target(
        &self,
        active: Option<Rc<WindowsWindowInner>>,
    ) -> Option<Rc<WindowsWindowInner>> {
        if let Some(window) = &active
            && window.can_activate()
        {
            return active;
        }

        let candidates = self.window_stack()?.filter(|window| window.can_activate());
        let mut frontmost = None;
        let mut popup = None;
        for candidate in candidates {
            if let Some(active) = &active {
                let mut owner = candidate.modal_owner;
                while let Some(hwnd) = owner {
                    if hwnd == active.hwnd {
                        return Some(candidate);
                    }
                    owner = self.get(hwnd).and_then(|window| window.modal_owner);
                }
            }
            if candidate.is_popup() {
                popup.get_or_insert(candidate);
            } else if active.is_none() {
                return Some(candidate);
            } else {
                frontmost.get_or_insert(candidate);
            }
        }
        frontmost.or(popup)
    }

    #[cfg(any(feature = "d3d11", test))]
    pub(crate) fn for_each_live_window(&self, mut visit: impl FnMut(HWND)) {
        self.for_each_live_inner(|window| visit(window.hwnd));
    }

    /// Dispatch can re-enter teardown. Release the borrow before the first
    /// callback and skip HWNDs destroyed and possibly reused since the snapshot.
    pub(crate) fn for_each_live_inner(&self, mut visit: impl FnMut(&WindowsWindowInner)) {
        let windows: SmallVec<[_; 4]> = self
            .windows
            .borrow()
            .iter()
            .filter_map(|(_, window)| window.upgrade())
            .collect();
        for window in windows {
            if !window.destroyed.get() {
                visit(&window);
            }
        }
    }

    pub(crate) fn vsync_windows(&self) -> std::sync::Weak<VsyncWindows> {
        Arc::downgrade(&self.vsync)
    }
}

fn thread_windows() -> Option<Vec<HWND>> {
    unsafe extern "system" fn collect(hwnd: HWND, data: LPARAM) -> windows::core::BOOL {
        // SAFETY: EnumThreadWindows calls us synchronously with exclusive access to the vector.
        unsafe { &mut *(data.0 as *mut Vec<HWND>) }.push(hwnd);
        true.into()
    }

    let mut windows = Vec::new();
    let data = LPARAM(std::ptr::from_mut(&mut windows) as isize);
    // SAFETY: The vector lives through the final callback and is not otherwise accessed.
    let result = unsafe { EnumThreadWindows(GetCurrentThreadId(), Some(collect), data) };
    result.as_bool().then_some(windows)
}

/// The vsync thread holds a read lock while using HWNDs. Removing a window
/// waits for that use to finish before the UI thread can destroy the HWND.
pub(crate) struct VsyncWindows {
    windows: RwLock<SmallVec<[VsyncWindow; 4]>>,
    validation_number: usize,
    /// Off in tests, which show windows without raising them above the windows of the desktop
    /// they run on, unless they are about covered windows.
    pub(super) find_covered: AtomicBool,
}

/// What there is to see of a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// Nothing, since it is not shown or is minimized. A window message tells when that ends.
    Hidden,
    /// Nothing, since the compositor keeps it off the screen, as on another virtual desktop.
    Cloaked,
    /// Nothing, since opaque windows lie over all of it.
    Covered,
    Visible,
}

struct VsyncWindow {
    handle: SafeHwnd,
    frame_signal: Arc<PlatformFrameSignal>,
    frame_requested: Arc<AtomicBool>,
    presentable: AtomicBool,
    covered: Arc<AtomicBool>,
    /// When the window was last checked for being covered.
    cover_checked: Mutex<Option<Instant>>,
    /// When the window was last seen or last drew while covered.
    covered_frame: Mutex<Instant>,
}

impl VsyncWindow {
    /// What there is to see of the window now. Windows above it are ignored unless `find_covered`.
    fn look(&self, find_covered: bool) -> Seen {
        let hwnd = self.handle.as_raw();
        let seen = if !is_shown_and_not_minimized(hwnd) {
            Seen::Hidden
        } else if is_cloaked(hwnd) {
            Seen::Cloaked
        } else if find_covered && self.check_covered() {
            Seen::Covered
        } else {
            Seen::Visible
        };
        self.covered.store(seen == Seen::Covered, Ordering::Relaxed);
        seen
    }

    /// Whether other windows hide all of this one, which is shown. The windows above it are only
    /// looked at while it wants a frame, and not again until some time has passed, which is
    /// shorter for a covered window so it draws again soon after it is uncovered.
    fn check_covered(&self) -> bool {
        let covered = self.covered.load(Ordering::Relaxed);
        let interval = match covered {
            true => UNCOVER_CHECK_AT_VSYNC,
            false => COVER_CHECK_WHILE_DRAWING,
        };
        let mut checked = self.cover_checked.lock();
        let recent = checked.is_some_and(|at| at.elapsed() < interval);
        if recent || (!covered && !self.frame_requested.load(Ordering::Relaxed)) {
            return covered;
        }
        *checked = Some(Instant::now());
        cover::is_covered(self.handle.as_raw())
    }

    /// Takes the frame a covered window asked for, once its picture is old enough.
    fn take_covered_frame(&self) -> bool {
        let mut last = self.covered_frame.lock();
        if last.elapsed() < COVERED_FRAME_INTERVAL
            || !self.frame_requested.swap(false, Ordering::AcqRel)
        {
            return false;
        }
        *last = Instant::now();
        true
    }
}

impl VsyncWindows {
    #[cfg(test)]
    pub(crate) fn contains(&self, hwnd: HWND) -> bool {
        self.windows
            .read()
            .iter()
            .any(|window| window.handle.as_raw() == hwnd)
    }

    /// Invalidate each presentable window that requested a frame or just
    /// became presentable. Return when to scan again: with the display after an
    /// invalidated window, which may request another frame, and soon while a
    /// window is cloaked or covered, since either can end without a window
    /// message. A covered window still draws now and then.
    pub(crate) fn request_frames(
        &self,
        worker: &VsyncWorker,
        signal_at: Option<gpui_scheduler::Instant>,
        signal_source: FrameRequestSource,
    ) -> Pace {
        self.request_frames_with(worker, signal_at, signal_source, |hwnd| {
            // SAFETY: The HWND remains registered and invalidation does not force synchronous paint.
            unsafe { RedrawWindow(Some(hwnd), None, None, RDW_INVALIDATE) }.ok()
        })
    }

    pub(super) fn request_frames_with(
        &self,
        worker: &VsyncWorker,
        signal_at: Option<gpui_scheduler::Instant>,
        signal_source: FrameRequestSource,
        mut invalidate: impl FnMut(HWND) -> windows_core::Result<()>,
    ) -> Pace {
        let windows = self.windows.read();
        // A new graphics session may have registered windows while we waited.
        if worker.is_stopped() {
            return Pace::Idle;
        }
        let mut needs_vsync = false;
        let mut unseen = false;
        let find_covered = self.find_covered.load(Ordering::Relaxed);
        for window in windows.iter() {
            let hwnd = window.handle.as_raw();
            let seen = window.look(find_covered);
            let presentable = seen == Seen::Visible;
            let was_presentable = window.presentable.swap(presentable, Ordering::Relaxed);
            if was_presentable != presentable {
                *window.covered_frame.lock() = Instant::now();
                // SAFETY: The read lock keeps the HWND registered. The message carries no pointers.
                unsafe {
                    PostMessageW(
                        Some(hwnd),
                        WM_GPUI_PRESENTABILITY_CHANGED,
                        WPARAM(self.validation_number),
                        LPARAM(0),
                    )
                }
                .log_err();
            }
            if !presentable {
                // Whether the window waits for a frame says nothing here, since an app that is told
                // its window cannot be seen may stop asking for any.
                unseen |= matches!(seen, Seen::Cloaked | Seen::Covered);
                window.frame_signal.take();
                if seen == Seen::Covered
                    && window.take_covered_frame()
                    && invalidate(hwnd).log_err().is_none()
                {
                    window.frame_requested.store(true, Ordering::Release);
                }
                continue;
            }
            // Requests made while the window couldn't be presented are kept
            // until now. A window that just became presentable gets a frame
            // either way.
            let requested = window.frame_requested.swap(false, Ordering::AcqRel);
            if !requested && was_presentable {
                continue;
            }
            needs_vsync = true;
            if let Some(signal_at) = signal_at {
                window.frame_signal.record(signal_at, signal_source);
            }
            if invalidate(hwnd).log_err().is_none() {
                window.frame_requested.store(true, Ordering::Release);
            }
        }
        match (needs_vsync, unseen) {
            (true, _) => Pace::Vsync,
            (false, true) => Pace::Unseen,
            (false, false) => Pace::Idle,
        }
    }
}
