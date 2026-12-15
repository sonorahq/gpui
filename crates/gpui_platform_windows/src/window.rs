#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    cell::{Cell, RefCell},
    num::NonZeroIsize,
    path::PathBuf,
    rc::{Rc, Weak},
    str::FromStr,
    sync::{Arc, Once},
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result};
use futures::channel::oneshot::{self, Receiver};
use gpui_util::ResultExt;
use raw_window_handle as rwh;
use smallvec::SmallVec;
use windows::{
    Win32::{
        Foundation::*,
        Graphics::Dwm::*,
        Graphics::Gdi::*,
        System::{
            Com::*, Diagnostics::Debug::MessageBeep, LibraryLoader::*, Memory::*, Ole::*,
            SystemServices::*,
        },
        UI::{Controls::*, HiDpi::*, Input::KeyboardAndMouse::*, Shell::*, WindowsAndMessaging::*},
    },
    core::*,
};

use crate::direct_manipulation::DirectManipulationHandler;
use crate::graphics::{GraphicsRenderer, WindowGraphics};
use crate::*;
use gpui::*;

pub(crate) struct WindowsWindow {
    inner: Rc<WindowsWindowInner>,
}

impl std::ops::Deref for WindowsWindow {
    type Target = WindowsWindowInner;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

pub(crate) struct WindowsWindowState {
    pub(crate) origin: Cell<Point<Pixels>>,
    pub(crate) logical_size: Cell<Size<Pixels>>,
    pub(crate) min_size: Option<Size<Pixels>>,
    fullscreen_restore_bounds: Cell<Bounds<Pixels>>,
    pub(crate) border_offset: WindowBorderOffset,
    pub(crate) window_theme: RefCell<Option<Owned<HTHEME>>>,
    pub(crate) appearance: Cell<WindowAppearance>,
    background_appearance: Cell<WindowBackgroundAppearance>,
    pub(crate) scale_factor: Cell<f32>,
    pub(crate) restore_from_minimized: Cell<Option<Box<dyn FnMut(RequestFrameOptions)>>>,

    pub(crate) callbacks: Callbacks,
    pub(crate) frame_signal: Arc<PlatformFrameSignal>,
    pub(crate) input_handler: Cell<Option<PlatformInputHandler>>,
    pub(crate) ime_enabled: Cell<bool>,
    pub(crate) pending_surrogate: Cell<Option<u16>>,
    pub(crate) last_reported_modifiers: Cell<Option<Modifiers>>,
    pub(crate) last_reported_capslock: Cell<Option<Capslock>>,
    pub(crate) hovered: Cell<bool>,
    pub(crate) mouse_tracking: Cell<bool>,
    pub(crate) last_visibility: Cell<Option<WindowVisibility>>,
    pub(crate) direct_manipulation: DirectManipulationHandler,

    pub(crate) renderer: RefCell<GraphicsRenderer>,
    /// Set when the next `draw_window` call must be treated as a forced
    /// render. Used after a GPU device-lost recovery, where the next frame
    /// must both re-enable drawing (via `mark_drawable`) and bypass the GPUI
    /// view cache (which would otherwise replay stale atlas tile references
    /// from the previous frame),
    /// and when a forced render was requested while another draw was in
    /// progress and had to be deferred.
    pub(crate) force_render_pending: Cell<bool>,

    pub(crate) click_state: ClickState,
    /// Windows owns the cursor on resize borders until the next WM_SETCURSOR.
    pub(crate) resizing_cursor: Cell<bool>,
    pub(crate) caption_button_press: Cell<CaptionButtonPress>,
    pub(crate) pending_caption_cancel: Cell<Option<Task<()>>>,

    pub(crate) display: Cell<WindowsDisplay>,
    /// Shared with [`WindowsPlatformState::draw_coordinator`] and every other window.
    pub(crate) draw_coordinator: Rc<DrawCoordinator>,
    fullscreen: Cell<Option<StyleAndBounds>>,
    /// Client bounds in destination device pixels requested by `set_bounds`,
    /// held across the synchronous `SetWindowPos` call so `WM_DPICHANGED`
    /// applies them with the new DPI's border offsets instead of Windows'
    /// suggested rectangle.
    pub(crate) pending_dpi_change_bounds: Cell<Option<Bounds<DevicePixels>>>,
    pending_show: Cell<Option<SHOW_WINDOW_CMD>>,
    hwnd: HWND,
    pub(crate) a11y: A11yState,
    pub(crate) mouse_position: Cell<Point<Pixels>>,
    /// The `CF_HDROP` data of a drag that `start_external_drag` accepted, waiting for
    /// `WM_GPUI_START_EXTERNAL_DRAG` to start the OS drag outside of GPUI's update.
    pub(crate) pending_external_drag: RefCell<Option<Owned<HGLOBAL>>>,
}

pub(crate) struct WindowsWindowInner {
    hwnd: HWND,
    pub(crate) platform: Weak<WindowsPlatformInner>,
    pub(crate) destroyed: Cell<bool>,
    pub(crate) dialog_owner: Rc<crate::dialog::DialogOwner>,
    drop_target_helper: IDropTargetHelper,
    pub(crate) state: WindowsWindowState,
    system_settings: WindowsSystemSettings,
    pub(crate) handle: AnyWindowHandle,
    pub(crate) hide_title_bar: bool,
    pub(crate) is_movable: bool,
    pub(crate) is_resizable: bool,
    pub(crate) is_minimizable: bool,
    pub(crate) executor: ForegroundExecutor,
    pub(crate) validation_number: usize,
    pub(crate) main_receiver: PriorityQueueReceiver<RunnableVariant>,
    pub(crate) platform_window_handle: HWND,
    pub(crate) parent_hwnd: Option<HWND>,
    windows_build_number: u32,
}

impl WindowsWindowState {
    fn new(
        hwnd: HWND,
        graphics: &WindowGraphics,
        client_bounds: Bounds<DevicePixels>,
        restore_bounds: Bounds<DevicePixels>,
        fullscreen: Option<StyleAndBounds>,
        display: WindowsDisplay,
        min_size: Option<Size<Pixels>>,
        appearance: WindowAppearance,
        draw_coordinator: Rc<DrawCoordinator>,
        border_offset: WindowBorderOffset,
    ) -> Result<Self> {
        let scale_factor = {
            let monitor_dpi = unsafe { GetDpiForWindow(hwnd) } as f32;
            monitor_dpi / USER_DEFAULT_SCREEN_DPI as f32
        };
        let origin = logical_point(
            client_bounds.origin.x.0 as f32,
            client_bounds.origin.y.0 as f32,
            scale_factor,
        );
        let logical_size = client_bounds.size.to_pixels(scale_factor);
        let fullscreen_restore_bounds = Bounds {
            origin: logical_point(
                restore_bounds.origin.x.0 as f32,
                restore_bounds.origin.y.0 as f32,
                scale_factor,
            ),
            size: restore_bounds.size.to_pixels(scale_factor),
        };
        let restore_from_minimized = None;
        let mut renderer = graphics.create_renderer(hwnd)?;
        renderer.resize(client_bounds.size);
        let callbacks = Callbacks::default();
        let input_handler = None;
        let pending_surrogate = None;
        let last_reported_modifiers = None;
        let last_reported_capslock = None;
        let hovered = false;
        let click_state = ClickState::new();
        let caption_button_press = CaptionButtonPress::default();

        let direct_manipulation = DirectManipulationHandler::new(hwnd, scale_factor)
            .context("initializing Direct Manipulation")?;

        Ok(Self {
            origin: Cell::new(origin),
            logical_size: Cell::new(logical_size),
            fullscreen_restore_bounds: Cell::new(fullscreen_restore_bounds),
            border_offset,
            window_theme: RefCell::new(None),
            appearance: Cell::new(appearance),
            background_appearance: Cell::new(WindowBackgroundAppearance::Opaque),
            scale_factor: Cell::new(scale_factor),
            restore_from_minimized: Cell::new(restore_from_minimized),
            min_size,
            callbacks,
            frame_signal: Arc::new(PlatformFrameSignal::new()),
            input_handler: Cell::new(input_handler),
            ime_enabled: Cell::new(true),
            pending_surrogate: Cell::new(pending_surrogate),
            last_reported_modifiers: Cell::new(last_reported_modifiers),
            last_reported_capslock: Cell::new(last_reported_capslock),
            hovered: Cell::new(hovered),
            mouse_tracking: Cell::new(false),
            last_visibility: Cell::new(None),
            renderer: RefCell::new(renderer),
            force_render_pending: Cell::new(false),
            click_state,
            resizing_cursor: Cell::new(false),
            caption_button_press: Cell::new(caption_button_press),
            pending_caption_cancel: Cell::new(None),
            display: Cell::new(display),
            fullscreen: Cell::new(fullscreen),
            pending_dpi_change_bounds: Cell::new(None),
            pending_show: Cell::new(None),
            hwnd,
            draw_coordinator,
            direct_manipulation,
            a11y: A11yState::default(),
            mouse_position: Cell::new(Point::default()),
            pending_external_drag: RefCell::new(None),
        })
    }

    #[inline]
    pub(crate) fn is_fullscreen(&self) -> bool {
        self.fullscreen.get().is_some()
    }

    pub(crate) fn is_maximized(&self) -> bool {
        !self.is_fullscreen() && unsafe { IsZoomed(self.hwnd) }.as_bool()
    }

    fn bounds(&self) -> Bounds<Pixels> {
        Bounds {
            origin: self.origin.get(),
            size: self.logical_size.get(),
        }
    }

    fn placement(&self) -> Result<WINDOWPLACEMENT> {
        let mut placement = WINDOWPLACEMENT {
            length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
            ..Default::default()
        };
        // SAFETY: The window is alive and placement has the required length.
        unsafe { GetWindowPlacement(self.hwnd, &mut placement) }
            .context("failed to get window placement")?;
        Ok(placement)
    }

    // Calculate the bounds used for saving and whether the window is maximized.
    fn calculate_window_bounds(&self) -> (Bounds<Pixels>, bool) {
        let placement = self.placement().log_err().unwrap_or_default();
        (
            calculate_client_rect(
                placement.rcNormalPosition,
                &self.border_offset,
                self.scale_factor.get(),
            ),
            placement.showCmd == SW_SHOWMAXIMIZED.0 as u32,
        )
    }

    fn window_bounds(&self) -> WindowBounds {
        let (bounds, maximized) = self.calculate_window_bounds();

        if self.is_fullscreen() {
            WindowBounds::Fullscreen(self.fullscreen_restore_bounds.get())
        } else if maximized {
            WindowBounds::Maximized(bounds)
        } else {
            WindowBounds::Windowed(bounds)
        }
    }

    /// get the logical size of the app's drawable area.
    ///
    /// Currently, GPUI uses the logical size of the app to handle mouse interactions (such as
    /// whether the mouse collides with other elements of GPUI).
    fn content_size(&self) -> Size<Pixels> {
        self.logical_size.get()
    }
}

impl WindowsWindowInner {
    pub(crate) fn apply_cursor(&self, cursor: Option<HCURSOR>) -> bool {
        // SAFETY: The window and the shared system cursor belong to the live UI thread.
        unsafe {
            if self.state.resizing_cursor.get() || !IsWindowEnabled(self.hwnd).as_bool() {
                return false;
            }
            SetCursor(cursor);
        }
        true
    }

    pub(crate) fn unregister(&self) {
        if let Some(platform) = self.platform.upgrade() {
            platform.unregister_window(self.hwnd);
        }
    }

    /// Whether the window is being presented: shown and not minimized. Windows
    /// has no notification for a window fully covered by other windows, so
    /// that case reports `Visible`.
    pub(crate) fn visibility(&self) -> WindowVisibility {
        if is_window_presentable(self.hwnd) {
            WindowVisibility::Visible
        } else {
            WindowVisibility::Hidden
        }
    }

    fn new(context: &mut WindowCreateContext, hwnd: HWND) -> Result<Rc<Self>> {
        let state = WindowsWindowState::new(
            hwnd,
            &context.graphics,
            context.client_bounds,
            context.restore_bounds,
            context.fullscreen,
            context.display,
            context.min_size,
            context.appearance,
            context.draw_coordinator.clone(),
            context.border_offset.clone(),
        )?;

        Ok(Rc::new(Self {
            hwnd,
            platform: context.platform.clone(),
            destroyed: Cell::new(false),
            dialog_owner: crate::dialog::DialogOwner::new(hwnd),
            drop_target_helper: context.drop_target_helper.clone(),
            state,
            handle: context.handle,
            hide_title_bar: context.hide_title_bar,
            is_movable: context.is_movable,
            is_resizable: context.is_resizable,
            is_minimizable: context.is_minimizable,
            executor: context.executor.clone(),
            validation_number: context.validation_number,
            main_receiver: context.main_receiver.clone(),
            platform_window_handle: context.platform_window_handle,
            system_settings: WindowsSystemSettings::new(),
            parent_hwnd: context.parent_hwnd,
            windows_build_number: context.windows_build_number,
        }))
    }

    // DWM can only measure the border once we have an HWND. Grow the restored
    // frame upwards before showing it, keeping the requested client bounds.
    fn reserve_visible_frame(&self) -> Result<()> {
        let top = visible_frame_thickness(self.hwnd)?;
        if top == 0 {
            return Ok(());
        }
        if let Some(mut restored) = self.state.fullscreen.get() {
            self.state.border_offset.set_top(top);
            restored.y -= top;
            restored.cy += top;
            self.state.fullscreen.set(Some(restored));
        } else {
            let mut placement = self.state.placement()?;
            placement.rcNormalPosition.top -= top;
            placement.showCmd = SW_HIDE.0 as u32;
            self.state.border_offset.set_top(top);
            // SAFETY: This placement belongs to the still-hidden window being created.
            if let Err(error) = unsafe { SetWindowPlacement(self.hwnd, &placement) } {
                self.state.border_offset.set_top(0);
                return Err(error.into());
            }
        }
        Ok(())
    }

    pub(crate) fn request_window_menu(&self, screen_position: LPARAM) {
        // TrackPopupMenu pumps messages. Start it outside the GPUI update that requested it.
        // SAFETY: The message carries only the window token and signed screen coordinates.
        unsafe {
            PostMessageW(
                Some(self.hwnd),
                WM_GPUI_SHOW_WINDOW_MENU,
                WPARAM(self.validation_number),
                screen_position,
            )
        }
        .log_err();
    }

    fn toggle_fullscreen(self: &Rc<Self>) {
        let this = self.clone();
        self.executor
            .spawn(async move {
                let style = WINDOW_STYLE(get_window_long(this.hwnd, GWL_STYLE) as _);
                let (style, x, y, cx, cy) = match this.state.fullscreen.take() {
                    Some(windowed) => (
                        (style & !WINDOWED_STYLE) | windowed.style,
                        windowed.x,
                        windowed.y,
                        windowed.cx,
                        windowed.cy,
                    ),
                    None => {
                        let (window_bounds, _) = this.state.calculate_window_bounds();
                        this.state.fullscreen_restore_bounds.set(window_bounds);

                        let mut rc = RECT::default();
                        unsafe { GetWindowRect(this.hwnd, &mut rc) }
                            .context("failed to get window rect")
                            .log_err();
                        this.state.fullscreen.set(Some(StyleAndBounds {
                            style: style & WINDOWED_STYLE,
                            x: rc.left,
                            y: rc.top,
                            cx: rc.right - rc.left,
                            cy: rc.bottom - rc.top,
                        }));
                        let monitor = this.state.display.get().physical_bounds();
                        (
                            style & !FRAME_STYLE,
                            monitor.left().0,
                            monitor.top().0,
                            monitor.size.width.0,
                            monitor.size.height.0,
                        )
                    }
                };
                set_non_rude_hwnd(this.hwnd, !this.state.is_fullscreen());
                unsafe { set_window_long(this.hwnd, GWL_STYLE, style.0 as isize) };
                unsafe {
                    SetWindowPos(
                        this.hwnd,
                        None,
                        x,
                        y,
                        cx,
                        cy,
                        SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_NOZORDER,
                    )
                }
                .log_err();
            })
            .detach();
    }

    fn show_initially(&self) {
        let Some(show) = self.state.pending_show.take() else {
            return;
        };
        if let Some(mut request_frame) = self.state.callbacks.request_frame.take() {
            request_frame(RequestFrameOptions {
                require_presentation: true,
                ..Default::default()
            });
            self.state.callbacks.request_frame.set(Some(request_frame));
        }
        unsafe {
            let _ = ShowWindow(self.hwnd, show);
        }
    }

    pub(crate) fn system_settings(&self) -> &WindowsSystemSettings {
        &self.system_settings
    }
}

#[derive(Default)]
pub(crate) struct Callbacks {
    pub(crate) request_frame: Cell<Option<Box<dyn FnMut(RequestFrameOptions)>>>,
    pub(crate) input: Cell<Option<Box<dyn FnMut(PlatformInput) -> DispatchEventResult>>>,
    pub(crate) active_status_change: Cell<Option<Box<dyn FnMut(bool)>>>,
    pub(crate) visibility_change: Cell<Option<Box<dyn FnMut(WindowVisibility)>>>,
    pub(crate) hovered_status_change: Cell<Option<Box<dyn FnMut(bool)>>>,
    pub(crate) resize: Cell<Option<Box<dyn FnMut(Size<Pixels>, f32)>>>,
    pub(crate) moved: Cell<Option<Box<dyn FnMut()>>>,
    pub(crate) display_changed: Cell<Option<Box<dyn FnMut()>>>,
    pub(crate) should_close: Cell<Option<Box<dyn FnMut() -> bool>>>,
    pub(crate) close: Cell<Option<Box<dyn FnOnce()>>>,
    pub(crate) hit_test_window_control: Cell<Option<Box<dyn FnMut() -> Option<WindowControlArea>>>>,
    pub(crate) appearance_changed: Cell<Option<Box<dyn FnMut()>>>,
}

struct WindowCreateContext {
    inner: Option<Result<Rc<WindowsWindowInner>>>,
    handle: AnyWindowHandle,
    hide_title_bar: bool,
    display: WindowsDisplay,
    is_movable: bool,
    is_resizable: bool,
    is_minimizable: bool,
    min_size: Option<Size<Pixels>>,
    executor: ForegroundExecutor,
    drop_target_helper: IDropTargetHelper,
    validation_number: usize,
    main_receiver: PriorityQueueReceiver<RunnableVariant>,
    platform_window_handle: HWND,
    platform: Weak<WindowsPlatformInner>,
    appearance: WindowAppearance,
    windows_build_number: u32,
    graphics: WindowGraphics,
    draw_coordinator: Rc<DrawCoordinator>,
    parent_hwnd: Option<HWND>,
    border_offset: WindowBorderOffset,
    client_bounds: Bounds<DevicePixels>,
    restore_bounds: Bounds<DevicePixels>,
    fullscreen: Option<StyleAndBounds>,
}

impl WindowsWindow {
    pub(crate) fn new(
        handle: AnyWindowHandle,
        params: WindowParams,
        creation_info: WindowCreationInfo,
    ) -> Result<Self> {
        // Native popups are not implemented on Windows yet. Rejecting lets callers fall back to
        // gpui's in-window popovers.
        if let WindowKind::AnchoredPopup(_) = params.kind {
            return Err(popup::PopupNotSupportedError.into());
        }

        let WindowCreationInfo {
            icon,
            executor,
            drop_target_helper,
            validation_number,
            main_receiver,
            platform_window_handle,
            platform,
            windows_build_number,
            graphics,
            draw_coordinator,
        } = creation_info;
        #[cfg(test)]
        anyhow::ensure!(
            !params.show || !matches!(graphics, WindowGraphics::Unrendered),
            "unrendered test windows must stay hidden"
        );
        register_window_class(icon);
        let parent_hwnd = if params.kind == WindowKind::Dialog {
            let parent_window = unsafe { GetActiveWindow() };
            if parent_window.is_invalid() {
                None
            } else {
                // Disable the parent window to make this dialog modal
                unsafe {
                    EnableWindow(parent_window, false).as_bool();
                };
                Some(parent_window)
            }
        } else {
            None
        };
        let hide_title_bar = params
            .titlebar
            .as_ref()
            .map(|titlebar| titlebar.appears_transparent)
            .unwrap_or(true);
        let window_name = HSTRING::from(
            params
                .titlebar
                .as_ref()
                .and_then(|titlebar| titlebar.title.as_ref())
                .map(|title| title.as_ref())
                .unwrap_or(""),
        );

        let (mut dwexstyle, dwstyle) = if params.kind == WindowKind::PopUp {
            (WS_EX_TOOLWINDOW | WS_EX_TOPMOST, WINDOW_STYLE(0x0))
        } else {
            let mut dwstyle = WS_SYSMENU;

            if params.is_resizable {
                dwstyle |= WS_THICKFRAME | WS_MAXIMIZEBOX;
            }

            if params.is_minimizable {
                dwstyle |= WS_MINIMIZEBOX;
            }
            let dwexstyle = if params.kind == WindowKind::Dialog {
                dwstyle |= WS_POPUP | WS_CAPTION;
                WS_EX_DLGMODALFRAME
            } else {
                WS_EX_APPWINDOW
            };

            (dwexstyle, dwstyle)
        };
        let dwstyle = dwstyle | WS_CAPTION | WS_CLIPSIBLINGS;
        dwexstyle |= WS_EX_WINDOWEDGE;
        if graphics.uses_direct_composition() {
            dwexstyle |= WS_EX_NOREDIRECTIONBITMAP;
        }

        let hinstance = get_module_handle();
        let display = if let Some(display_id) = params.display_id {
            WindowsDisplay::new(display_id)
        } else {
            None
        }
        .or_else(WindowsDisplay::primary_monitor)
        .context("failed to find any monitor")?;
        let appearance = system_appearance().unwrap_or_default();
        let restore_bounds = restore_bounds(display, params.window_bounds.get_bounds());
        let border_offset =
            WindowBorderOffset::new(dwstyle, dwexstyle, display.dpi(), hide_title_bar)?;
        let window_rect = calculate_window_rect(restore_bounds, &border_offset);
        let fullscreen = matches!(params.window_bounds, WindowBounds::Fullscreen(_));
        let monitor = display.physical_bounds();
        // What leaving fullscreen restores.
        let windowed = StyleAndBounds {
            style: dwstyle & WINDOWED_STYLE,
            x: window_rect.left,
            y: window_rect.top,
            cx: window_rect.right - window_rect.left,
            cy: window_rect.bottom - window_rect.top,
        };
        let created = match params.window_bounds {
            WindowBounds::Windowed(_) => StyleAndBounds {
                style: dwstyle,
                ..windowed
            },
            WindowBounds::Maximized(_) => StyleAndBounds {
                style: dwstyle | WS_MAXIMIZE,
                ..windowed
            },
            // `WS_POPUP` keeps Windows from adding `WS_CAPTION`.
            WindowBounds::Fullscreen(_) => StyleAndBounds {
                style: (dwstyle & !FRAME_STYLE) | WS_POPUP,
                x: monitor.left().0,
                y: monitor.top().0,
                cx: monitor.size.width.0,
                cy: monitor.size.height.0,
            },
        };
        let mut context = WindowCreateContext {
            inner: None,
            handle,
            hide_title_bar,
            display,
            is_movable: params.is_movable,
            is_resizable: params.is_resizable,
            is_minimizable: params.is_minimizable,
            min_size: params.window_min_size,
            executor,
            drop_target_helper,
            validation_number,
            main_receiver,
            platform_window_handle,
            platform,
            appearance,
            windows_build_number,
            graphics,
            draw_coordinator,
            parent_hwnd,
            border_offset,
            client_bounds: if fullscreen { monitor } else { restore_bounds },
            restore_bounds,
            fullscreen: fullscreen.then_some(windowed),
        };
        let creation_result = unsafe {
            CreateWindowExW(
                dwexstyle,
                WINDOW_CLASS_NAME,
                &window_name,
                created.style,
                created.x,
                created.y,
                created.cx,
                created.cy,
                parent_hwnd,
                None,
                Some(hinstance.into()),
                Some(&context as *const _ as *const _),
            )
        };

        // Failure to create a `WindowsWindowState` can cause window creation to fail,
        // so check the inner result first.
        let this = context.inner.take().transpose()?;
        let hwnd = creation_result?;
        let this = this.unwrap();

        register_drag_drop(&this)?;
        set_non_rude_hwnd(hwnd, !fullscreen);
        configure_dwm_dark_mode(hwnd, appearance);
        if params.kind == WindowKind::PopUp {
            hide_dwm_border(hwnd, windows_build_number);
        } else if hide_title_bar && windows_build_number >= 22000 {
            this.reserve_visible_frame().log_err();
        }
        // Both show the window in the state it was created in, while
        // `SW_SHOWNOACTIVATE` would restore a maximized window.
        let show = if params.show && !params.focus {
            SW_SHOWNA
        } else {
            SW_SHOW
        };
        this.state.pending_show.set(Some(show));

        if params.show {
            // Presenting the first frame and `ShowWindow` both need `App` to be
            // free, so show the window once the caller has returned.
            let window = this.clone();
            this.executor
                .spawn(async move { window.show_initially() })
                .detach();
        }

        Ok(Self { inner: this })
    }
}

impl rwh::HasWindowHandle for WindowsWindow {
    fn window_handle(&self) -> std::result::Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let raw = rwh::Win32WindowHandle::new(unsafe {
            NonZeroIsize::new_unchecked(self.inner.hwnd.0 as isize)
        })
        .into();
        Ok(unsafe { rwh::WindowHandle::borrow_raw(raw) })
    }
}

impl rwh::HasDisplayHandle for WindowsWindow {
    fn display_handle(&self) -> std::result::Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::windows())
    }
}

impl Drop for WindowsWindow {
    fn drop(&mut self) {
        if self.inner.destroyed.get() {
            return;
        }
        self.inner.unregister();
        // Hiding the HWND can report deactivation and visibility changes after
        // the GPUI window is gone.
        self.inner.state.callbacks.active_status_change.take();
        self.inner.state.callbacks.visibility_change.take();
        self.inner.state.callbacks.request_frame.take();
        self.inner.dialog_owner.close();
        unsafe { ShowWindowAsync(self.inner.hwnd, SW_HIDE).ok().log_err() };
        let this = self.inner.clone();
        let destruction = self.inner.executor.spawn(async move {
            this.dialog_owner.when_idle().await;
            if this.destroyed.get() {
                return;
            }
            // SAFETY: the owner thread still has a live HWND and no dialog is using it.
            unsafe {
                RevokeDragDrop(this.hwnd).log_err();
                DestroyWindow(this.hwnd).log_err();
            }
        });
        if let Some(platform) = self.inner.platform.upgrade() {
            platform.track_window_destruction(destruction);
        } else {
            destruction.detach();
        }
    }
}

impl PlatformWindow for WindowsWindow {
    fn bounds(&self) -> Bounds<Pixels> {
        self.state.bounds()
    }

    fn is_maximized(&self) -> bool {
        self.state.is_maximized()
    }

    fn window_bounds(&self) -> WindowBounds {
        self.state.window_bounds()
    }

    /// get the logical size of the app's drawable area.
    ///
    /// Currently, GPUI uses the logical size of the app to handle mouse interactions (such as
    /// whether the mouse collides with other elements of GPUI).
    fn content_size(&self) -> Size<Pixels> {
        self.state.content_size()
    }

    fn resize(&mut self, size: Size<Pixels>) {
        let hwnd = self.inner.hwnd;
        let bounds = gpui::bounds(self.bounds().origin, size).to_device_pixels(self.scale_factor());
        let rect = calculate_window_rect(bounds, &self.state.border_offset);

        self.inner
            .executor
            .spawn(async move {
                unsafe {
                    SetWindowPos(
                        hwnd,
                        None,
                        bounds.origin.x.0,
                        bounds.origin.y.0,
                        rect.right - rect.left,
                        rect.bottom - rect.top,
                        SWP_NOMOVE,
                    )
                    .context("unable to set window content size")
                    .log_err();
                }
            })
            .detach();
    }

    fn set_bounds(&mut self, bounds: Bounds<Pixels>, display_id: Option<DisplayId>) {
        let this = self.inner.clone();
        self.inner
            .executor
            .spawn(async move {
                if this.destroyed.get() || this.state.is_fullscreen() || this.state.is_maximized() {
                    return;
                }
                // SAFETY: `this.hwnd` is still live (checked above) and this task runs on the UI thread.
                if unsafe { IsIconic(this.hwnd) }.as_bool() {
                    return;
                }
                let scale_factor = match display_id {
                    Some(display_id) => {
                        let Some(display) = WindowsDisplay::new(display_id) else {
                            return;
                        };
                        display.scale_factor()
                    }
                    None => this.state.scale_factor.get(),
                };
                let physical_bounds = bounds.to_device_pixels(scale_factor);
                let rect = calculate_window_rect(physical_bounds, &this.state.border_offset);

                this.state
                    .pending_dpi_change_bounds
                    .set(Some(physical_bounds));
                // SAFETY: `this.hwnd` is still live (checked above) and this task runs on the UI thread.
                unsafe {
                    SetWindowPos(
                        this.hwnd,
                        None,
                        rect.left,
                        rect.top,
                        rect.right - rect.left,
                        rect.bottom - rect.top,
                        SWP_NOZORDER | SWP_NOACTIVATE,
                    )
                    .context("unable to set window bounds")
                    .log_err();
                }
                this.state.pending_dpi_change_bounds.set(None);
                this.reconcile_display(this.hwnd);
            })
            .detach();
    }

    fn scale_factor(&self) -> f32 {
        self.state.scale_factor.get()
    }

    fn appearance(&self) -> WindowAppearance {
        self.state.appearance.get()
    }

    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        Some(Rc::new(self.state.display.get()))
    }

    fn mouse_position(&self) -> Point<Pixels> {
        let scale_factor = self.scale_factor();
        let point = unsafe {
            let mut point: POINT = std::mem::zeroed();
            GetCursorPos(&mut point)
                .context("unable to get cursor position")
                .log_err();
            ScreenToClient(self.inner.hwnd, &mut point).ok().log_err();
            point
        };
        logical_point(point.x as f32, point.y as f32, scale_factor)
    }

    fn modifiers(&self) -> Modifiers {
        current_modifiers()
    }

    fn capslock(&self) -> Capslock {
        current_capslock()
    }

    fn set_input_handler(&mut self, input_handler: PlatformInputHandler) {
        self.state.input_handler.set(Some(input_handler));
    }

    fn take_input_handler(&mut self) -> Option<PlatformInputHandler> {
        self.state.input_handler.take()
    }

    fn prompt(
        &self,
        level: PromptLevel,
        msg: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
    ) -> Option<Receiver<usize>> {
        let (mut done_tx, done_rx) = oneshot::channel();
        let msg = msg.to_string();
        let detail_string = detail.map(|detail| detail.to_string());
        let answers = answers.to_vec();
        let dialog = crate::dialog::show_dialog(
            Some(self.inner.dialog_owner.clone()),
            &self.inner.executor,
            move |handle| {
                unsafe {
                    let mut config = TASKDIALOGCONFIG::default();
                    config.cbSize = std::mem::size_of::<TASKDIALOGCONFIG>() as _;
                    config.hwndParent = handle;
                    config.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION;
                    let title;
                    let main_icon;
                    match level {
                        PromptLevel::Info => {
                            title = windows::core::w!("Info");
                            main_icon = TD_INFORMATION_ICON;
                        }
                        PromptLevel::Warning => {
                            title = windows::core::w!("Warning");
                            main_icon = TD_WARNING_ICON;
                        }
                        PromptLevel::Critical => {
                            title = windows::core::w!("Critical");
                            main_icon = TD_ERROR_ICON;
                        }
                    };
                    config.pszWindowTitle = title;
                    config.Anonymous1.pszMainIcon = main_icon;
                    let instruction = HSTRING::from(msg);
                    config.pszMainInstruction = PCWSTR::from_raw(instruction.as_ptr());
                    let hints_encoded;
                    if let Some(ref hints) = detail_string {
                        hints_encoded = HSTRING::from(hints);
                        config.pszContent = PCWSTR::from_raw(hints_encoded.as_ptr());
                    };
                    let mut button_id_map = Vec::with_capacity(answers.len());
                    let mut buttons = Vec::new();
                    let mut btn_encoded = Vec::new();
                    for (index, btn) in answers.iter().enumerate() {
                        let encoded = HSTRING::from(btn.label().as_ref());
                        let button_id = match btn {
                            PromptButton::Ok(_) => IDOK.0,
                            PromptButton::Cancel(_) => IDCANCEL.0,
                            // the first few low integer values are reserved for known buttons
                            // so for simplicity we just go backwards from -1
                            PromptButton::Other(_) => -(index as i32) - 1,
                        };
                        button_id_map.push(button_id);
                        buttons.push(TASKDIALOG_BUTTON {
                            nButtonID: button_id,
                            pszButtonText: PCWSTR::from_raw(encoded.as_ptr()),
                        });
                        btn_encoded.push(encoded);
                    }
                    config.cButtons = buttons.len() as _;
                    config.pButtons = buttons.as_ptr();

                    config.pfCallback = Some(crate::dialog::task_dialog_callback);
                    config.lpCallbackData = button_id_map.contains(&IDCANCEL.0) as isize;
                    let mut res = std::mem::zeroed();
                    TaskDialogIndirect(&config, Some(&mut res), None, None)
                        .context("unable to create task dialog")?;
                    Ok(button_id_map.iter().position(|&button_id| button_id == res))
                }
            },
        );
        self.inner
            .executor
            .spawn(async move {
                if let futures::future::Either::Left((result, _)) =
                    futures::future::select(dialog, done_tx.cancellation()).await
                    && let Some(Some(clicked)) = result
                        .context("native dialog thread stopped")
                        .and_then(|result| result)
                        .log_err()
                {
                    done_tx.send(clicked).ok();
                }
            })
            .detach();

        Some(done_rx)
    }

    fn activate(&self) {
        let hwnd = self.inner.hwnd;
        let this = self.inner.clone();
        self.inner
            .executor
            .spawn(async move {
                this.show_initially();

                unsafe {
                    // If the window is minimized, restore it.
                    if IsIconic(hwnd).as_bool() {
                        ShowWindowAsync(hwnd, SW_RESTORE).ok().log_err();
                    }

                    // Windows may deny activation. A launcher forwarding an open
                    // request can grant permission with AllowSetForegroundWindow.
                    let _ = SetForegroundWindow(hwnd);
                }
            })
            .detach();
    }

    fn request_attention(&self) {
        if self.is_active() {
            return;
        }

        let hwnd = self.inner.hwnd;
        self.inner
            .executor
            .spawn(async move {
                let info = FLASHWINFO {
                    cbSize: std::mem::size_of::<FLASHWINFO>() as u32,
                    hwnd,
                    dwFlags: FLASHW_ALL,
                    uCount: 1,
                    dwTimeout: 0,
                };
                unsafe { FlashWindowEx(&info).ok().log_err() };
            })
            .detach();
    }

    fn is_active(&self) -> bool {
        self.inner.hwnd == unsafe { GetActiveWindow() }
    }

    fn visibility(&self) -> WindowVisibility {
        self.inner.visibility()
    }

    fn is_hovered(&self) -> bool {
        self.state.hovered.get()
    }

    fn background_appearance(&self) -> WindowBackgroundAppearance {
        self.state.background_appearance.get()
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        true
    }

    fn set_title(&mut self, title: &str) {
        unsafe { SetWindowTextW(self.inner.hwnd, &HSTRING::from(title)) }
            .inspect_err(|e| log::error!("Set title failed: {e}"))
            .ok();
    }

    fn set_background_appearance(&self, next: WindowBackgroundAppearance) {
        apply_background_appearance(
            self.inner.hwnd,
            self.inner.windows_build_number,
            &self.state.background_appearance,
            next,
        )
        .log_err();
    }

    fn minimize(&self) {
        if self.state.pending_show.get().is_some() {
            self.state.pending_show.set(Some(SW_SHOWMINNOACTIVE));
            return;
        }
        let hwnd = self.inner.hwnd;
        self.inner
            .executor
            .spawn(async move {
                unsafe { ShowWindowAsync(hwnd, SW_MINIMIZE).ok().log_err() };
            })
            .detach();
    }

    fn zoom(&self) {
        unsafe {
            if IsWindowVisible(self.inner.hwnd).as_bool() {
                ShowWindowAsync(self.inner.hwnd, SW_MAXIMIZE).ok().log_err();
            } else if self.state.pending_show.get().is_some() {
                // Windows can't maximize a hidden window without showing it,
                // so maximize it when it is first shown.
                self.state.pending_show.set(Some(SW_SHOWMAXIMIZED));
            }
        }
    }

    fn toggle_fullscreen(&self) {
        self.inner.toggle_fullscreen();
    }

    fn is_fullscreen(&self) -> bool {
        self.state.is_fullscreen()
    }

    fn on_request_frame(&self, callback: Box<dyn FnMut(RequestFrameOptions)>) {
        self.state.callbacks.request_frame.set(Some(callback));
    }

    fn on_input(&self, callback: Box<dyn FnMut(PlatformInput) -> DispatchEventResult>) {
        self.state.callbacks.input.set(Some(callback));
    }

    fn on_active_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.inner
            .state
            .callbacks
            .active_status_change
            .set(Some(callback));
    }

    fn on_visibility_change(&self, callback: Box<dyn FnMut(WindowVisibility)>) {
        self.inner
            .state
            .last_visibility
            .set(Some(self.inner.visibility()));
        self.inner
            .state
            .callbacks
            .visibility_change
            .set(Some(callback));
    }

    fn on_hover_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.inner
            .state
            .callbacks
            .hovered_status_change
            .set(Some(callback));
    }

    fn on_resize(&self, callback: Box<dyn FnMut(Size<Pixels>, f32)>) {
        self.state.callbacks.resize.set(Some(callback));
    }

    fn on_display_changed(&self, callback: Box<dyn FnMut()>) {
        self.state.callbacks.display_changed.set(Some(callback));
    }

    fn on_moved(&self, callback: Box<dyn FnMut()>) {
        self.state.callbacks.moved.set(Some(callback));
    }

    fn on_should_close(&self, callback: Box<dyn FnMut() -> bool>) {
        self.state.callbacks.should_close.set(Some(callback));
    }

    fn on_close(&self, callback: Box<dyn FnOnce()>) {
        self.state.callbacks.close.set(Some(callback));
    }

    fn on_hit_test_window_control(&self, callback: Box<dyn FnMut() -> Option<WindowControlArea>>) {
        self.inner
            .state
            .callbacks
            .hit_test_window_control
            .set(Some(callback));
    }

    fn on_appearance_changed(&self, callback: Box<dyn FnMut()>) {
        self.inner
            .state
            .callbacks
            .appearance_changed
            .set(Some(callback));
    }

    fn draw(&self, scene: &Scene) {
        self.state
            .renderer
            .borrow_mut()
            .draw(scene, self.state.background_appearance.get())
            .log_err();
    }

    #[cfg(feature = "test-support")]
    fn render_to_image(&self, scene: &Scene) -> anyhow::Result<gpui::BgraImage> {
        self.state
            .renderer
            .borrow_mut()
            .render_to_image(scene, self.state.background_appearance.get())
    }

    fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.state.renderer.borrow().sprite_atlas()
    }

    fn get_raw_handle(&self) -> HWND {
        self.inner.hwnd
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.state.renderer.borrow().gpu_specs()
    }

    fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        let scale_factor = self.state.scale_factor.get();
        let caret_position = POINT {
            x: (bounds.origin.x.as_f32() * scale_factor) as i32,
            y: (bounds.origin.y.as_f32() * scale_factor) as i32
                + ((bounds.size.height.as_f32() * scale_factor) as i32 / 2),
        };

        self.inner
            .update_ime_position(self.inner.hwnd, caret_position);
    }

    fn show_window_menu(&self, position: Point<Pixels>) {
        let position = position.scale(self.scale_factor());
        let mut screen = POINT {
            x: position.x.as_f32().round() as i32,
            y: position.y.as_f32().round() as i32,
        };
        // SAFETY: The window is alive and screen is a writable client point.
        if unsafe { ClientToScreen(self.hwnd, &mut screen) }.as_bool() {
            let packed = (screen.y as u32) << 16 | screen.x as u16 as u32;
            self.request_window_menu(LPARAM(packed as isize));
        }
    }

    fn can_start_external_drag(&self) -> bool {
        true
    }

    fn start_external_drag(&self, payload: &ExternalDragPayload) -> bool {
        let ExternalDragPayload::Files(paths) = payload;
        // Encode the paths now so a payload with nothing draggable declines the drag
        // instead of handing GPUI's drag to an OS drag that never starts.
        let global = match drop_files_global(paths) {
            Ok(global) => global,
            Err(error) => {
                log::warn!("start_external_drag declined: {error:#}");
                return false;
            }
        };
        self.state.pending_external_drag.replace(Some(global));
        // SAFETY: `self.hwnd` is this window's handle, and the message carries no pointers.
        let posted = unsafe {
            PostMessageW(
                Some(self.hwnd),
                WM_GPUI_START_EXTERNAL_DRAG,
                WPARAM(self.validation_number),
                LPARAM(0),
            )
        }
        .log_err()
        .is_some();
        if !posted {
            self.state.pending_external_drag.take();
        }
        posted
    }

    fn play_system_bell(&self) {
        // MB_OK: The sound specified as the Windows Default Beep sound.
        let _ = unsafe { MessageBeep(MB_OK) };
    }

    fn a11y_init(&self, callbacks: gpui::A11yCallbacks) {
        let action_handler = A11yActionHandler(callbacks.action);
        let is_focused = unsafe { GetForegroundWindow() } == self.inner.hwnd;

        let adapter = accesskit_windows::Adapter::new(
            accesskit_windows::HWND(self.inner.hwnd.0),
            is_focused,
            action_handler,
        );

        let activation_handler = A11yActivationHandler {
            callback: callbacks.activation,
        };

        *self.state.a11y.adapter.borrow_mut() = Some(A11yAdapter {
            adapter,
            activation_handler,
        });
    }

    fn a11y_tree_update(&self, tree_update: accesskit::TreeUpdate) {
        let events = self
            .state
            .a11y
            .with_adapter(|a11y| a11y.adapter.update_if_active(|| tree_update));
        // Release the adapter before raising events, because
        // `events.raise()` calls `UiaRaiseAutomationPropertyChangedEvent`
        // which may send a nested `WM_GETOBJECT` back into this window
        // procedure, re-entering `handle_wm_getobject` which also needs the adapter.
        if let Some(events) = events {
            events.raise();
        }
    }

    fn a11y_update_window_bounds(&self) {
        // Windows UIA handles window bounds tracking automatically.
    }
}

#[derive(Default)]
pub(crate) struct A11yState {
    adapter: RefCell<Option<A11yAdapter>>,
    pending_focus: Cell<Option<bool>>,
}

impl A11yState {
    pub(crate) fn with_adapter<T>(
        &self,
        f: impl FnOnce(&mut A11yAdapter) -> Option<T>,
    ) -> Option<T> {
        let result = self.adapter.borrow_mut().as_mut().and_then(f);
        self.flush_pending_focus();
        result
    }

    #[cfg(test)]
    pub(crate) fn hold_adapter(&self) -> impl Drop + '_ {
        let adapter = self.adapter.borrow_mut();
        gpui_util::defer(move || {
            drop(adapter);
            self.flush_pending_focus();
        })
    }

    fn flush_pending_focus(&self) {
        if let Some(focused) = self.pending_focus.take() {
            self.update_window_focus(focused);
        }
    }

    pub(crate) fn update_window_focus(&self, focused: bool) {
        // A nested message loop can run the activation task while AccessKit is still
        // building the tree. The outer borrow will apply the latest focus on return.
        let Ok(mut adapter) = self.adapter.try_borrow_mut() else {
            self.pending_focus.set(Some(focused));
            return;
        };
        let events = adapter
            .as_mut()
            .and_then(|a11y| a11y.adapter.update_window_focus_state(focused));
        drop(adapter);
        if let Some(events) = events {
            events.raise();
        }
    }
}

pub(crate) struct A11yAdapter {
    pub(crate) adapter: accesskit_windows::Adapter,
    pub(crate) activation_handler: A11yActivationHandler,
}

pub(crate) struct A11yActivationHandler {
    callback: Box<dyn Fn() -> Option<accesskit::TreeUpdate> + Send + 'static>,
}

impl accesskit::ActivationHandler for A11yActivationHandler {
    fn request_initial_tree(&mut self) -> Option<accesskit::TreeUpdate> {
        (self.callback)()
    }
}

struct A11yActionHandler(Box<dyn Fn(accesskit::ActionRequest) + Send + 'static>);

impl accesskit::ActionHandler for A11yActionHandler {
    fn do_action(&mut self, request: accesskit::ActionRequest) {
        (self.0)(request);
    }
}

#[implement(IDropTarget)]
struct WindowsDragDropHandler(Rc<WindowsWindowInner>);

impl WindowsDragDropHandler {
    fn handle_drag_drop(&self, input: PlatformInput) {
        if let Some(mut func) = self.0.state.callbacks.input.take() {
            func(input);
            self.0.state.callbacks.input.set(Some(func));
        }
    }
}

#[allow(non_snake_case)]
impl IDropTarget_Impl for WindowsDragDropHandler_Impl {
    fn DragEnter(
        &self,
        pdataobj: windows::core::Ref<IDataObject>,
        _grfkeystate: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        unsafe {
            let idata_obj = pdataobj.ok()?;
            let config = FORMATETC {
                cfFormat: CF_HDROP.0,
                ptd: std::ptr::null_mut() as _,
                dwAspect: DVASPECT_CONTENT.0,
                lindex: -1,
                tymed: TYMED_HGLOBAL.0 as _,
            };
            let cursor_position = POINT { x: pt.x, y: pt.y };
            if idata_obj.QueryGetData(&config as _) == S_OK {
                *pdweffect = DROPEFFECT_COPY;
                let Some(mut idata) = idata_obj.GetData(&config as _).log_err() else {
                    return Ok(());
                };
                if idata.u.hGlobal.is_invalid() {
                    return Ok(());
                }
                let hdrop = HDROP(idata.u.hGlobal.0);
                let mut paths = SmallVec::<[PathBuf; 2]>::new();
                with_file_names(hdrop, |file_name| {
                    if let Some(path) = PathBuf::from_str(&file_name).log_err() {
                        paths.push(path);
                    }
                });
                ReleaseStgMedium(&mut idata);
                let mut cursor_position = cursor_position;
                ScreenToClient(self.0.hwnd, &mut cursor_position)
                    .ok()
                    .log_err();
                let scale_factor = self.0.state.scale_factor.get();
                let input = PlatformInput::FileDrop(FileDropEvent::Entered {
                    position: logical_point(
                        cursor_position.x as f32,
                        cursor_position.y as f32,
                        scale_factor,
                    ),
                    paths: ExternalPaths(paths),
                });
                self.handle_drag_drop(input);
            } else {
                *pdweffect = DROPEFFECT_NONE;
            }
            self.0
                .drop_target_helper
                .DragEnter(self.0.hwnd, idata_obj, &cursor_position, *pdweffect)
                .log_err();
        }
        Ok(())
    }

    fn DragOver(
        &self,
        _grfkeystate: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        let mut cursor_position = POINT { x: pt.x, y: pt.y };
        unsafe {
            *pdweffect = DROPEFFECT_COPY;
            self.0
                .drop_target_helper
                .DragOver(&cursor_position, *pdweffect)
                .log_err();
            ScreenToClient(self.0.hwnd, &mut cursor_position)
                .ok()
                .log_err();
        }
        let scale_factor = self.0.state.scale_factor.get();
        let input = PlatformInput::FileDrop(FileDropEvent::Pending {
            position: logical_point(
                cursor_position.x as f32,
                cursor_position.y as f32,
                scale_factor,
            ),
        });
        self.handle_drag_drop(input);

        Ok(())
    }

    fn DragLeave(&self) -> windows::core::Result<()> {
        unsafe {
            self.0.drop_target_helper.DragLeave().log_err();
        }
        let input = PlatformInput::FileDrop(FileDropEvent::Exited);
        self.handle_drag_drop(input);

        Ok(())
    }

    fn Drop(
        &self,
        pdataobj: windows::core::Ref<IDataObject>,
        _grfkeystate: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        let idata_obj = pdataobj.ok()?;
        let mut cursor_position = POINT { x: pt.x, y: pt.y };
        unsafe {
            *pdweffect = DROPEFFECT_COPY;
            self.0
                .drop_target_helper
                .Drop(idata_obj, &cursor_position, *pdweffect)
                .log_err();
            ScreenToClient(self.0.hwnd, &mut cursor_position)
                .ok()
                .log_err();
        }
        let scale_factor = self.0.state.scale_factor.get();
        let input = PlatformInput::FileDrop(FileDropEvent::Submit {
            position: logical_point(
                cursor_position.x as f32,
                cursor_position.y as f32,
                scale_factor,
            ),
        });
        self.handle_drag_drop(input);

        Ok(())
    }
}

/// Runs the OS drag loop for `global`, the `CF_HDROP` data built by [`drop_files_global`].
pub(crate) fn start_file_drag(hwnd: HWND, global: Owned<HGLOBAL>) -> Result<DROPEFFECT> {
    // SAFETY: `hwnd` is the source window's handle. `format` and `medium` describe `global`,
    // a valid moveable global holding `CF_HDROP` data, and both outlive the `SetData` call.
    // With `fRelease` set, a successful `SetData` takes ownership of `global`, so it is
    // forgotten rather than freed; on failure `?` returns and `global` frees it. The data
    // object keeps the data alive for as long as drop targets can query it.
    unsafe {
        let data_object: IDataObject = SHCreateDataObject(None, None, None::<&IDataObject>)?;
        let format = FORMATETC {
            cfFormat: CF_HDROP.0,
            ptd: std::ptr::null_mut(),
            dwAspect: DVASPECT_CONTENT.0,
            lindex: -1,
            tymed: TYMED_HGLOBAL.0 as _,
        };
        let medium = STGMEDIUM {
            tymed: TYMED_HGLOBAL.0 as _,
            u: STGMEDIUM_0 { hGlobal: *global },
            pUnkForRelease: std::mem::ManuallyDrop::new(None),
        };
        data_object.SetData(&format, &medium, true)?;
        // `SetData` took ownership of the handle and frees it when the data object is released.
        // Dropping `global` would free it while drop targets can still read it.
        std::mem::forget(global);
        Ok(SHDoDragDrop(
            Some(hwnd),
            &data_object,
            None::<&IDropSource>,
            DROPEFFECT_COPY,
        )?)
    }
}

fn drop_files_global(paths: &FileDragPaths) -> Result<Owned<HGLOBAL>> {
    use std::os::windows::ffi::OsStrExt as _;

    let mut wide = Vec::<u16>::new();
    for (path, _) in paths.entries() {
        let start = wide.len();
        wide.extend(path.as_os_str().encode_wide());
        if wide[start..].contains(&0) {
            log::warn!("start_external_drag skipped path containing a nul character");
            wide.truncate(start);
            continue;
        }
        wide.push(0);
    }
    anyhow::ensure!(!wide.is_empty(), "no paths to drag");
    wide.push(0);

    let header_size = std::mem::size_of::<DROPFILES>();
    // SAFETY: The allocation holds the `DROPFILES` header followed by `wide`, and both writes
    // stay within it. `GlobalLock` returns memory aligned for any type, and the header size
    // keeps the path list `u16`-aligned. `global` frees the memory on the error path.
    unsafe {
        let global = Owned::new(GlobalAlloc(
            GMEM_MOVEABLE,
            header_size + std::mem::size_of_val(wide.as_slice()),
        )?);
        let ptr = GlobalLock(*global);
        anyhow::ensure!(!ptr.is_null(), "GlobalLock returned null");
        ptr.cast::<DROPFILES>().write(DROPFILES {
            pFiles: header_size as u32,
            pt: POINT::default(),
            fNC: false.into(),
            fWide: true.into(),
        });
        std::ptr::copy_nonoverlapping(
            wide.as_ptr(),
            ptr.cast::<u8>().add(header_size).cast::<u16>(),
            wide.len(),
        );
        GlobalUnlock(*global).ok();
        Ok(global)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CaptionButton {
    Minimize,
    Maximize,
    Close,
}

impl CaptionButton {
    pub(crate) fn from_hit(hit: u32) -> Option<Self> {
        match hit {
            HTMINBUTTON => Some(Self::Minimize),
            HTMAXBUTTON => Some(Self::Maximize),
            HTCLOSE => Some(Self::Close),
            _ => None,
        }
    }
}

/// Tracks capture separately from permission to perform the caption action.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum CaptionButtonPress {
    #[default]
    Idle,
    /// The app consumed the down but still needs a matching release.
    AppHandled,
    Held(CaptionButton),
}

impl CaptionButtonPress {
    pub(crate) fn is_held(self) -> bool {
        self != Self::Idle
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ClickState {
    button: Cell<MouseButton>,
    last_click: Cell<Instant>,
    last_position: Cell<Point<DevicePixels>>,
    double_click_spatial_tolerance_width: Cell<i32>,
    double_click_spatial_tolerance_height: Cell<i32>,
    double_click_interval: Cell<Duration>,
    pub(crate) current_count: Cell<usize>,
}

impl ClickState {
    pub(crate) fn new() -> Self {
        let double_click_spatial_tolerance_width = unsafe { GetSystemMetrics(SM_CXDOUBLECLK) };
        let double_click_spatial_tolerance_height = unsafe { GetSystemMetrics(SM_CYDOUBLECLK) };
        let double_click_interval = Duration::from_millis(unsafe { GetDoubleClickTime() } as u64);

        ClickState {
            button: Cell::new(MouseButton::Left),
            last_click: Cell::new(Instant::now()),
            last_position: Cell::new(Point::default()),
            double_click_spatial_tolerance_width: Cell::new(double_click_spatial_tolerance_width),
            double_click_spatial_tolerance_height: Cell::new(double_click_spatial_tolerance_height),
            double_click_interval: Cell::new(double_click_interval),
            current_count: Cell::new(0),
        }
    }

    /// update self and return the needed click count
    pub(crate) fn update(&self, button: MouseButton, new_position: Point<DevicePixels>) -> usize {
        if self.button.get() == button && self.is_double_click(new_position) {
            self.current_count.update(|it| it + 1);
        } else {
            self.current_count.set(1);
        }
        self.last_click.set(Instant::now());
        self.last_position.set(new_position);
        self.button.set(button);

        self.current_count.get()
    }

    pub(crate) fn system_update(&self, wparam: usize) {
        match wparam {
            // SPI_SETDOUBLECLKWIDTH
            29 => self
                .double_click_spatial_tolerance_width
                .set(unsafe { GetSystemMetrics(SM_CXDOUBLECLK) }),
            // SPI_SETDOUBLECLKHEIGHT
            30 => self
                .double_click_spatial_tolerance_height
                .set(unsafe { GetSystemMetrics(SM_CYDOUBLECLK) }),
            // SPI_SETDOUBLECLICKTIME
            32 => self
                .double_click_interval
                .set(Duration::from_millis(unsafe { GetDoubleClickTime() } as u64)),
            _ => {}
        }
    }

    #[inline]
    fn is_double_click(&self, new_position: Point<DevicePixels>) -> bool {
        let diff = self.last_position.get() - new_position;

        self.last_click.get().elapsed() < self.double_click_interval.get()
            && diff.x.0.abs() <= self.double_click_spatial_tolerance_width.get()
            && diff.y.0.abs() <= self.double_click_spatial_tolerance_height.get()
    }
}

/// Removed from a window's style to make it fullscreen.
const FRAME_STYLE: WINDOW_STYLE = WINDOW_STYLE(
    WS_CAPTION.0 | WS_THICKFRAME.0 | WS_SYSMENU.0 | WS_MINIMIZEBOX.0 | WS_MAXIMIZEBOX.0,
);

/// Saved when a window becomes fullscreen and put back when it leaves.
const WINDOWED_STYLE: WINDOW_STYLE = WINDOW_STYLE(FRAME_STYLE.0 | WS_POPUP.0);

#[derive(Copy, Clone)]
struct StyleAndBounds {
    style: WINDOW_STYLE,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
}

#[repr(C)]
struct WINDOWCOMPOSITIONATTRIBDATA {
    attrib: u32,
    pv_data: *mut std::ffi::c_void,
    cb_data: usize,
}

#[repr(C)]
struct AccentPolicy {
    accent_state: u32,
    accent_flags: u32,
    gradient_color: u32,
    animation_id: u32,
}

type Color = (u8, u8, u8, u8);

#[derive(Debug, Default, Clone)]
pub(crate) struct WindowBorderOffset {
    pub(crate) width_offset: Cell<i32>,
    pub(crate) height_offset: Cell<i32>,
    /// Distance from the window rect's top-left corner to the client area's, in device pixels.
    /// Without a system title bar only the visible DWM border remains above the client.
    pub(crate) left_offset: Cell<i32>,
    pub(crate) top_offset: Cell<i32>,
    caption_height: Cell<i32>,
}

impl WindowBorderOffset {
    fn set_top(&self, top: i32) {
        let delta = top - self.top_offset.replace(top);
        self.height_offset.set(self.height_offset.get() + delta);
    }

    pub(crate) fn new(
        style: WINDOW_STYLE,
        ex_style: WINDOW_EX_STYLE,
        dpi: u32,
        hide_title_bar: bool,
    ) -> anyhow::Result<Self> {
        let mut frame = RECT::default();
        unsafe { AdjustWindowRectExForDpi(&mut frame, style, false, ex_style, dpi)? };
        let top = if hide_title_bar { 0 } else { -frame.top };
        let this = Self::default();
        this.left_offset.set(-frame.left);
        this.top_offset.set(top);
        this.width_offset.set(frame.right - frame.left);
        this.height_offset.set(top + frame.bottom);
        this.caption_height.set(-frame.top);
        Ok(this)
    }

    /// Recomputes the frame from the window's current styles at `dpi`.
    pub(crate) fn update(&self, hwnd: HWND, dpi: u32, hide_title_bar: bool) -> anyhow::Result<()> {
        let style = WINDOW_STYLE(get_window_long(hwnd, GWL_STYLE) as _);
        let ex_style = WINDOW_EX_STYLE(get_window_long(hwnd, GWL_EXSTYLE) as _);
        let new = Self::new(style, ex_style, dpi, hide_title_bar)?;
        if hide_title_bar && self.top_offset.get() > 0 {
            new.set_top(visible_frame_thickness(hwnd).unwrap_or(self.top_offset.get()));
        }
        self.left_offset.set(new.left_offset.get());
        self.top_offset.set(new.top_offset.get());
        self.width_offset.set(new.width_offset.get());
        self.height_offset.set(new.height_offset.get());
        self.caption_height.set(new.caption_height.get());
        Ok(())
    }

    pub(crate) fn caption_height(&self) -> i32 {
        self.caption_height.get()
    }

    /// Frame thickness on the left, top, right and bottom, in device pixels.
    pub(crate) fn sides(&self) -> (i32, i32, i32, i32) {
        let (width, height) = (self.width_offset.get(), self.height_offset.get());
        let left = self.left_offset.get().clamp(0, width.max(0));
        let top = self.top_offset.get().clamp(0, height.max(0));
        (left, top, width - left, height - top)
    }
}

const WINDOW_CLASS_NAME: PCWSTR = w!("Zed::Window");

fn register_window_class(icon_handle: HICON) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let wc = WNDCLASSW {
            lpfnWndProc: Some(window_procedure),
            hIcon: icon_handle,
            lpszClassName: PCWSTR(WINDOW_CLASS_NAME.as_ptr()),
            style: CS_HREDRAW | CS_VREDRAW,
            hInstance: get_module_handle().into(),
            hbrBackground: unsafe { CreateSolidBrush(COLORREF(0x00000000)) },
            ..Default::default()
        };
        unsafe { RegisterClassW(&wc) };
    });
}

unsafe extern "system" fn window_procedure(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_NCCREATE {
        let window_params = unsafe { &*(lparam.0 as *const CREATESTRUCTW) };
        let window_creation_context = window_params.lpCreateParams as *mut WindowCreateContext;
        let window_creation_context = unsafe { &mut *window_creation_context };
        return match WindowsWindowInner::new(window_creation_context, hwnd) {
            Ok(window_state) => {
                let weak = Box::new(Rc::downgrade(&window_state));
                unsafe { set_window_long(hwnd, GWLP_USERDATA, Box::into_raw(weak) as isize) };
                window_creation_context.inner = Some(Ok(window_state));
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            Err(error) => {
                window_creation_context.inner = Some(Err(error));
                LRESULT(0)
            }
        };
    }

    let ptr = get_window_long(hwnd, GWLP_USERDATA) as *mut Weak<WindowsWindowInner>;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let inner = unsafe { &*ptr };
    let result = if let Some(inner) = inner.upgrade() {
        if msg == WM_NCDESTROY {
            inner.dialog_owner.close();
        }
        inner.handle_msg(hwnd, msg, wparam, lparam)
    } else {
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    };

    if msg == WM_NCDESTROY {
        unsafe { set_window_long(hwnd, GWLP_USERDATA, 0) };
        unsafe { drop(Box::from_raw(ptr)) };
    }

    result
}

pub(crate) fn window_from_hwnd(hwnd: HWND) -> Option<Rc<WindowsWindowInner>> {
    if hwnd.is_invalid() {
        return None;
    }

    let ptr = get_window_long(hwnd, GWLP_USERDATA) as *mut Weak<WindowsWindowInner>;
    if !ptr.is_null() {
        let inner = unsafe { &*ptr };
        inner.upgrade()
    } else {
        None
    }
}

fn get_module_handle() -> HMODULE {
    unsafe {
        let mut h_module = std::mem::zeroed();
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            windows::core::w!("ZedModule"),
            &mut h_module,
        )
        .expect("Unable to get module handle"); // this should never fail

        h_module
    }
}

fn register_drag_drop(window: &Rc<WindowsWindowInner>) -> Result<()> {
    let window_handle = window.hwnd;
    let handler = WindowsDragDropHandler(window.clone());
    // The lifetime of `IDropTarget` is handled by Windows, it won't release until
    // we call `RevokeDragDrop`.
    // So, it's safe to drop it here.
    let drag_drop_handler: IDropTarget = handler.into();
    unsafe {
        RegisterDragDrop(window_handle, &drag_drop_handler)
            .context("unable to register drag-drop event")?;
    }
    Ok(())
}

pub(crate) fn calculate_window_rect(
    bounds: Bounds<DevicePixels>,
    border_offset: &WindowBorderOffset,
) -> RECT {
    // NOTE:
    // The reason we're not using `AdjustWindowRectEx()` here is
    // that the size reported by this function is incorrect.
    // You can test it, and there are similar discussions online.
    // See: https://stackoverflow.com/questions/12423584/how-to-set-exact-client-size-for-overlapped-window-winapi
    //
    // So we manually calculate these values here.
    let mut rect = RECT {
        left: bounds.left().0,
        top: bounds.top().0,
        right: bounds.right().0,
        bottom: bounds.bottom().0,
    };
    let (left_offset, top_offset, right_offset, bottom_offset) = border_offset.sides();
    rect.left -= left_offset;
    rect.top -= top_offset;
    rect.right += right_offset;
    rect.bottom += bottom_offset;
    rect
}

fn calculate_client_rect(
    rect: RECT,
    border_offset: &WindowBorderOffset,
    scale_factor: f32,
) -> Bounds<Pixels> {
    let (left_offset, top_offset, right_offset, bottom_offset) = border_offset.sides();
    let left = rect.left + left_offset;
    let top = rect.top + top_offset;
    let right = rect.right - right_offset;
    let bottom = rect.bottom - bottom_offset;
    let physical_size = size(DevicePixels(right - left), DevicePixels(bottom - top));
    Bounds {
        origin: logical_point(left as f32, top as f32, scale_factor),
        size: physical_size.to_pixels(scale_factor),
    }
}

/// The client bounds a new window restores to, in device pixels.
fn restore_bounds(display: WindowsDisplay, requested: Bounds<Pixels>) -> Bounds<DevicePixels> {
    // the bounds may be not inside the display
    let bounds = if display.check_given_bounds(requested) {
        requested
    } else {
        display.default_bounds()
    };
    // `bounds` is expressed in logical pixels for `display`, so it is converted
    // with that display's own scale factor, not the window's.
    bounds.to_device_pixels(display.scale_factor())
}

fn system_backdrop(
    previous: WindowBackgroundAppearance,
    next: WindowBackgroundAppearance,
) -> Option<DWM_SYSTEMBACKDROP_TYPE> {
    use WindowBackgroundAppearance::*;

    match next {
        MicaBackdrop => Some(DWMSBT_MAINWINDOW),
        MicaAltBackdrop => Some(DWMSBT_TABBEDWINDOW),
        // The accent policy doesn't clear a system backdrop. Leave DWM's default
        // alone until the window has used Mica.
        Opaque | Transparent | Blurred => match previous {
            MicaBackdrop | MicaAltBackdrop => Some(DWMSBT_NONE),
            Opaque | Transparent | Blurred => None,
        },
    }
}

fn apply_background_appearance(
    hwnd: HWND,
    build_number: u32,
    current: &Cell<WindowBackgroundAppearance>,
    next: WindowBackgroundAppearance,
) -> Result<()> {
    use WindowBackgroundAppearance::{Blurred, MicaAltBackdrop, MicaBackdrop, Opaque, Transparent};

    if build_number >= 22621
        && let Some(backdrop) = system_backdrop(current.get(), next)
    {
        // SAFETY: DWM reads one DWM_SYSTEMBACKDROP_TYPE for the duration of the call.
        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_SYSTEMBACKDROP_TYPE,
                (&raw const backdrop).cast(),
                std::mem::size_of_val(&backdrop) as u32,
            )?;
        }
    }

    current.set(next);
    match next {
        Opaque => set_window_composition_attribute(hwnd, build_number, None, 0),
        Transparent => set_window_composition_attribute(hwnd, build_number, None, 2),
        Blurred => set_window_composition_attribute(hwnd, build_number, Some((0, 0, 0, 0)), 4),
        MicaBackdrop | MicaAltBackdrop => {}
    }
    Ok(())
}

fn visible_frame_thickness(hwnd: HWND) -> Result<i32> {
    let mut thickness = 0u32;
    // SAFETY: The attribute writes a UINT into the supplied buffer.
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_VISIBLE_FRAME_BORDER_THICKNESS,
            (&raw mut thickness).cast(),
            std::mem::size_of_val(&thickness) as u32,
        )?;
    }
    Ok(thickness as i32)
}

/// Pop-ups are created as overlapped windows, which Windows 11 outlines with its window border.
fn hide_dwm_border(hwnd: HWND, windows_build_number: u32) {
    // DWMWA_BORDER_COLOR is available only on Windows 11 (build 22000) or later
    if windows_build_number < 22000 {
        return;
    }

    let color = DWMWA_COLOR_NONE;
    unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            &color as *const _ as *const _,
            std::mem::size_of_val(&color) as u32,
        )
        .log_err();
    }
}

fn set_window_composition_attribute(
    hwnd: HWND,
    windows_build_number: u32,
    color: Option<Color>,
    state: u32,
) {
    if windows_build_number < 17763 {
        return;
    }

    unsafe {
        type SetWindowCompositionAttributeType =
            unsafe extern "system" fn(HWND, *mut WINDOWCOMPOSITIONATTRIBDATA) -> BOOL;
        let module_name = PCSTR::from_raw(c"user32.dll".as_ptr() as *const u8);
        if let Some(user32) = GetModuleHandleA(module_name)
            .context("Unable to get user32.dll handle")
            .log_err()
        {
            let func_name = PCSTR::from_raw(c"SetWindowCompositionAttribute".as_ptr() as *const u8);
            let Some(raw_set_window_composition_attribute) = GetProcAddress(user32, func_name)
            else {
                return;
            };
            let set_window_composition_attribute: SetWindowCompositionAttributeType =
                std::mem::transmute(raw_set_window_composition_attribute);
            let mut color = color.unwrap_or_default();
            let is_acrylic = state == 4;
            if is_acrylic && color.3 == 0 {
                color.3 = 1;
            }
            let accent = AccentPolicy {
                accent_state: state,
                accent_flags: if is_acrylic { 0 } else { 2 },
                gradient_color: (color.0 as u32)
                    | ((color.1 as u32) << 8)
                    | ((color.2 as u32) << 16)
                    | ((color.3 as u32) << 24),
                animation_id: 0,
            };
            let mut data = WINDOWCOMPOSITIONATTRIBDATA {
                attrib: 0x13,
                pv_data: &accent as *const _ as *mut _,
                cb_data: std::mem::size_of::<AccentPolicy>(),
            };
            let _ = set_window_composition_attribute(hwnd, &mut data as *mut _ as _);
        }
    }
}

// When the platform title bar is hidden, Windows may think that our application is meant to appear 'fullscreen'
// and will stop the taskbar from appearing on top of our window. Prevent this.
// https://devblogs.microsoft.com/oldnewthing/20250522-00/?p=111211
fn set_non_rude_hwnd(hwnd: HWND, non_rude: bool) {
    if non_rude {
        unsafe { SetPropW(hwnd, w!("NonRudeHWND"), Some(HANDLE(1 as _))) }.log_err();
    } else {
        unsafe { RemovePropW(hwnd, w!("NonRudeHWND")) }.log_err();
    }
}

/// Whether the window's contents can reach the screen: it's shown, not
/// minimized, and not cloaked by DWM, which hides windows on other virtual
/// desktops without changing their visible state.
pub(crate) fn is_window_presentable(hwnd: HWND) -> bool {
    unsafe { IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool() && !is_cloaked(hwnd) }
}

fn is_cloaked(hwnd: HWND) -> bool {
    let mut cloaked = 0u32;
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            (&raw mut cloaked).cast(),
            std::mem::size_of::<u32>() as u32,
        )
    }
    .is_ok_and(|()| cloaked != 0)
}

#[cfg(test)]
mod tests {
    use super::{
        CaptionButton, ClickState, WindowBorderOffset, calculate_client_rect,
        calculate_window_rect, drop_files_global, system_backdrop,
    };
    use anyhow::Context as _;
    use gpui::{Bounds, DevicePixels, FileDragPaths, MouseButton, point, px, size};
    use std::{cell::Cell, path::PathBuf, time::Duration};
    use windows::Win32::UI::Shell::HDROP;
    use windows::Win32::UI::WindowsAndMessaging::{HTCAPTION, HTCLOSE, HTMAXBUTTON, HTMINBUTTON};

    #[test]
    fn caption_capture_loss_balances_mouse_down() -> anyhow::Result<()> {
        use gpui::{DispatchEventResult, PlatformInput};
        use std::rc::Rc;
        use windows::Win32::{
            Foundation::WPARAM,
            UI::{
                Input::KeyboardAndMouse::{GetCapture, ReleaseCapture, SetCapture},
                WindowsAndMessaging::{
                    SendMessageW, WM_CANCELMODE, WM_LBUTTONDOWN, WM_NCLBUTTONDOWN,
                },
            },
        };

        let mut counts = Vec::new();
        for (propagate, next_press) in [(true, false), (false, false), (true, true)] {
            let (captured, released, releases) = with_custom_title_bar(move |_, hwnd, _, _| {
                let inner = super::window_from_hwnd(hwnd).unwrap();
                let releases = Rc::new(Cell::new(0));
                inner.state.callbacks.input.set(Some(Box::new({
                    let releases = releases.clone();
                    move |event| {
                        if let PlatformInput::MouseUp(event) = event
                            && event.button == MouseButton::Left
                        {
                            releases.set(releases.get() + 1);
                        }
                        DispatchEventResult {
                            propagate,
                            default_prevented: false,
                        }
                    }
                })));
                // SAFETY: Both HWNDs are live on this UI thread. The messages carry no pointers.
                unsafe {
                    SendMessageW(hwnd, WM_NCLBUTTONDOWN, Some(WPARAM(HTCLOSE as usize)), None);
                    let captured = GetCapture() == hwnd;
                    if propagate {
                        SendMessageW(hwnd, WM_CANCELMODE, None, None);
                    } else {
                        SetCapture(inner.platform_window_handle);
                        ReleaseCapture().unwrap();
                    }
                    let released = GetCapture().is_invalid();
                    if next_press {
                        SendMessageW(hwnd, WM_LBUTTONDOWN, None, None);
                        ReleaseCapture().unwrap();
                    }
                    (captured, released, releases)
                }
            })?;
            assert!(captured && released);
            counts.push(releases.get());
        }
        assert_eq!(counts, [1, 1, 0]);
        Ok(())
    }

    #[test]
    fn captured_caption_release_respects_resize_border() -> anyhow::Result<()> {
        use gpui::{DispatchEventResult, PlatformInput, WindowControlArea};
        use std::rc::Rc;
        use windows::Win32::{
            Foundation::{LPARAM, POINT, RECT, WPARAM},
            Graphics::Gdi::ScreenToClient,
            UI::{
                Input::KeyboardAndMouse::GetCapture,
                WindowsAndMessaging::{
                    GetWindowRect, HTTOP, MSG, PM_REMOVE, PeekMessageW, SendMessageW, WM_CLOSE,
                    WM_LBUTTONUP, WM_NCHITTEST, WM_NCLBUTTONDOWN,
                },
            },
        };

        let (border, results) = with_custom_title_bar(|_, hwnd, _, _| {
            let inner = super::window_from_hwnd(hwnd).unwrap();
            let pack = |p: POINT| LPARAM((p.x as u16 as u32 | (p.y as u32) << 16) as isize);
            // SAFETY: The HWND belongs to this thread, and rect and edge are writable.
            let (down, edge, border) = unsafe {
                let mut rect = RECT::default();
                GetWindowRect(hwnd, &mut rect).unwrap();
                let mut edge = POINT {
                    x: (rect.left + rect.right) / 2,
                    y: rect.top + 2,
                };
                let down = pack(POINT {
                    x: edge.x,
                    y: edge.y + 32,
                });
                inner
                    .state
                    .callbacks
                    .hit_test_window_control
                    .set(Some(Box::new(|| Some(WindowControlArea::Close))));
                let border = SendMessageW(hwnd, WM_NCHITTEST, None, Some(pack(edge))).0;
                ScreenToClient(hwnd, &mut edge).ok().unwrap();
                (down, edge, border)
            };
            let inside = POINT { x: 32, y: 32 };
            let results = [
                (POINT { x: -20, y: -20 }, None, true),
                (edge, Some(WindowControlArea::Close), true),
                (inside, Some(WindowControlArea::Max), true),
                (inside, Some(WindowControlArea::Close), false),
                (inside, Some(WindowControlArea::Close), true),
            ]
            .map(|(position, area, propagate)| {
                let hit = Rc::new(Cell::new(Some(WindowControlArea::Close)));
                inner
                    .state
                    .callbacks
                    .hit_test_window_control
                    .set(Some(Box::new({
                        let hit = hit.clone();
                        move || hit.get()
                    })));
                inner.state.callbacks.input.set(Some(Box::new(move |event| {
                    if matches!(event, PlatformInput::MouseUp(_)) {
                        hit.set(area);
                    }
                    DispatchEventResult {
                        propagate: propagate || !matches!(event, PlatformInput::MouseDown(_)),
                        default_prevented: false,
                    }
                })));
                // SAFETY: Send coordinates to this live HWND and remove only its close requests.
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_NCLBUTTONDOWN,
                        Some(WPARAM(HTCLOSE as usize)),
                        Some(down),
                    );
                    let captured = GetCapture() == hwnd;
                    SendMessageW(hwnd, WM_LBUTTONUP, None, Some(pack(position)));
                    let close = || {
                        PeekMessageW(
                            &mut MSG::default(),
                            Some(hwnd),
                            WM_CLOSE,
                            WM_CLOSE,
                            PM_REMOVE,
                        )
                        .as_bool()
                    };
                    (captured, GetCapture().is_invalid(), close(), close())
                }
            });
            (border, results)
        })?;
        assert_eq!(border, HTTOP as isize);
        for (captured, released, _, duplicate) in results {
            assert!(captured && released && !duplicate);
        }
        assert_eq!(
            results.map(|(_, _, close, _)| close),
            [false, false, false, false, true]
        );
        Ok(())
    }

    #[test]
    fn caption_buttons_from_native_hit_tests() {
        assert_eq!(CaptionButton::from_hit(HTCAPTION), None);
        assert_eq!(CaptionButton::from_hit(HTCLOSE), Some(CaptionButton::Close));
        assert_eq!(
            CaptionButton::from_hit(HTMINBUTTON),
            Some(CaptionButton::Minimize)
        );
        assert_eq!(
            CaptionButton::from_hit(HTMAXBUTTON),
            Some(CaptionButton::Maximize)
        );
    }

    fn with_custom_title_bar<T: 'static>(
        inspect: impl FnOnce(
            &gpui::Window,
            super::HWND,
            Bounds<DevicePixels>,
            &crate::WindowsPlatform,
        ) -> T
        + 'static,
    ) -> anyhow::Result<T> {
        use gpui::{AppContext, Application, Empty, WindowBounds, WindowOptions};
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        use std::rc::Rc;
        use windows::Win32::{Foundation::HWND, UI::WindowsAndMessaging::PostQuitMessage};

        let result = Rc::new(Cell::new(None));
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        Application::with_platform(platform.clone()).run({
            let result = result.clone();
            move |cx| {
                let bounds = Bounds::centered(None, size(px(400.), px(300.)), cx);
                let options = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    titlebar: None,
                    show: false,
                    ..Default::default()
                };
                let window = cx.open_window(options, move |window, cx| {
                    let RawWindowHandle::Win32(handle) =
                        HasWindowHandle::window_handle(window).unwrap().as_raw()
                    else {
                        unreachable!()
                    };
                    let hwnd = HWND(handle.hwnd.get() as _);
                    let requested = bounds.to_device_pixels(window.scale_factor());
                    result.set(Some(inspect(window, hwnd, requested, &platform)));
                    cx.new(|_| Empty)
                });
                cx.foreground_executor()
                    .spawn(async move {
                        window.await.expect("hidden window did not open");
                        // SAFETY: This is the test's own UI thread.
                        unsafe { PostQuitMessage(0) };
                    })
                    .detach();
            }
        });
        result.take().context("hidden window did not open")
    }

    #[test]
    fn cursor_selection_reads_the_latest_style_before_dispatch() -> anyhow::Result<()> {
        use crate::load_cursor;
        use gpui::{CursorStyle, Platform};
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::WindowsAndMessaging::{HTCLIENT, SendMessageW, SetCursor, WM_SETCURSOR},
        };

        let (displayed, hand) = with_custom_title_bar(|_, hwnd, _, platform| {
            let hand = load_cursor(CursorStyle::PointingHand).unwrap();
            platform.set_cursor_style(CursorStyle::IBeam);
            platform.set_cursor_style(CursorStyle::PointingHand);
            // SAFETY: The test HWND and shared system cursors outlive dispatch.
            let displayed = unsafe {
                let previous = SetCursor(None);
                SendMessageW(
                    hwnd,
                    WM_SETCURSOR,
                    Some(WPARAM(hwnd.0 as usize)),
                    Some(LPARAM(HTCLIENT as isize)),
                );
                SetCursor((!previous.is_invalid()).then_some(previous))
            };
            (displayed, hand)
        })?;
        assert_eq!(displayed, hand);
        Ok(())
    }

    #[test]
    fn restoring_the_cursor_leaves_resize_borders_to_windows() -> anyhow::Result<()> {
        use crate::load_cursor;
        use gpui::{CursorStyle, Platform};
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::WindowsAndMessaging::{
                HTLEFT, SendMessageW, SetCursor, WM_NCMOUSEMOVE, WM_SETCURSOR,
            },
        };

        let displayed = with_custom_title_bar(|_, hwnd, _, platform| {
            platform.hide_cursor_until_mouse_moves();
            // SAFETY: Both messages target the live test HWND and carry only scalar values.
            unsafe {
                let previous = SetCursor(None);
                SendMessageW(
                    hwnd,
                    WM_SETCURSOR,
                    Some(WPARAM(hwnd.0 as usize)),
                    Some(LPARAM((HTLEFT | WM_NCMOUSEMOVE << 16) as isize)),
                );
                SendMessageW(hwnd, WM_NCMOUSEMOVE, Some(WPARAM(HTLEFT as usize)), None);
                SetCursor((!previous.is_invalid()).then_some(previous))
            }
        })?;
        assert_eq!(displayed, load_cursor(CursorStyle::ResizeLeftRight)?);
        Ok(())
    }

    #[test]
    fn synthetic_mouse_move_keeps_the_cursor_hidden() -> anyhow::Result<()> {
        use gpui::Platform;
        use windows::Win32::UI::WindowsAndMessaging::{SendMessageW, WM_MOUSEMOVE};

        let (stationary, moved) = with_custom_title_bar(|_, hwnd, _, platform| {
            // SAFETY: The messages target the live test window and carry client coordinates.
            unsafe {
                SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(super::LPARAM(0x0010_0010)));
                platform.hide_cursor_until_mouse_moves();
                SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(super::LPARAM(0x0010_0010)));
                let stationary = platform.is_cursor_visible();
                SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(super::LPARAM(0x0010_0011)));
                (stationary, platform.is_cursor_visible())
            }
        })?;
        assert!(!stationary);
        assert!(moved);
        Ok(())
    }

    #[test]
    fn cursor_refresh_respects_capture_but_not_stale_hover() -> anyhow::Result<()> {
        use crate::{WM_GPUI_CURSOR_STYLE_CHANGED, load_cursor};
        use gpui::{CursorStyle, Platform};
        use windows::Win32::UI::{
            Input::KeyboardAndMouse::{ReleaseCapture, SetCapture},
            WindowsAndMessaging::{DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, SetCursor},
        };

        let (captured, released) = with_custom_title_bar(|_, hwnd, _, platform| {
            let inner = super::window_from_hwnd(hwnd).unwrap();
            let arrow = load_cursor(CursorStyle::Arrow).unwrap();
            // SAFETY: Dispatch only the platform's cursor notification on its UI thread.
            let refresh = || unsafe {
                let mut msg = MSG::default();
                let previous = SetCursor(Some(arrow));
                let posted = PeekMessageW(
                    &mut msg,
                    Some(inner.platform_window_handle),
                    WM_GPUI_CURSOR_STYLE_CHANGED,
                    WM_GPUI_CURSOR_STYLE_CHANGED,
                    PM_REMOVE,
                )
                .as_bool();
                if posted {
                    DispatchMessageW(&msg);
                }
                let displayed = SetCursor((!previous.is_invalid()).then_some(previous));
                posted.then_some(displayed)
            };
            // SAFETY: Capture is scoped to the live test HWND on this thread.
            unsafe { SetCapture(hwnd) };
            platform.set_cursor_style(CursorStyle::IBeam);
            platform.set_cursor_style(CursorStyle::PointingHand);
            let captured = refresh();
            // SAFETY: Release the capture acquired above before processing the next message.
            unsafe { ReleaseCapture() }.unwrap();
            inner.state.hovered.set(true);
            let released = refresh();
            (captured, released)
        })?;
        assert_eq!(captured, Some(load_cursor(CursorStyle::PointingHand)?));
        assert_eq!(released, Some(load_cursor(CursorStyle::Arrow)?));
        Ok(())
    }

    #[test]
    fn custom_title_bar_keeps_the_client_below_the_visible_frame() -> anyhow::Result<()> {
        use windows::Win32::UI::WindowsAndMessaging::{GetWindowInfo, WINDOWINFO};
        if crate::util::windows_build_number() < 22000 {
            return Ok(());
        }
        let (info, thickness, requested) = with_custom_title_bar(|_, hwnd, requested, _| {
            let mut info = WINDOWINFO {
                cbSize: std::mem::size_of::<WINDOWINFO>() as u32,
                ..Default::default()
            };
            // SAFETY: The window is alive and info has the required size.
            unsafe { GetWindowInfo(hwnd, &mut info) }.unwrap();
            (
                info,
                super::visible_frame_thickness(hwnd).unwrap(),
                requested,
            )
        })?;
        assert_eq!(info.rcClient.top - info.rcWindow.top, thickness);
        assert_eq!(info.rcClient.top, requested.top().0);
        assert_eq!(info.rcClient.bottom, requested.bottom().0);
        Ok(())
    }

    #[test]
    fn set_bounds_updates_client_rect_and_ignores_disconnected_display() -> anyhow::Result<()> {
        use gpui::{AppContext, Application, DisplayId, Empty, WindowBounds, WindowOptions};
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        use std::rc::Rc;
        use windows::Win32::{
            Foundation::HWND,
            UI::WindowsAndMessaging::{GetWindowInfo, PostQuitMessage, WINDOWINFO},
        };

        let result = Rc::new(Cell::new(None));
        Application::with_platform(Rc::new(crate::WindowsPlatform::for_window_tests()?)).run({
            let result = result.clone();
            move |cx| {
                let initial = Bounds::centered(None, size(px(400.), px(300.)), cx);
                let requested = Bounds::new(
                    initial.origin + point(px(30.), px(40.)),
                    size(px(520.), px(360.)),
                );
                let options = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(initial)),
                    titlebar: None,
                    show: false,
                    ..Default::default()
                };
                let window = cx.open_window(options, move |window, cx| {
                    window.set_bounds(requested, None);
                    // Explicit disconnected monitor ID must not clobber the requested bounds.
                    window.set_bounds(
                        Bounds::new(point(px(0.), px(0.)), size(px(200.), px(200.))),
                        Some(DisplayId::new(0)),
                    );
                    cx.new(|_| Empty)
                });
                let executor = cx.foreground_executor().clone();
                cx.spawn(async move |cx| {
                    let handle = window.await.unwrap();
                    // Wait one foreground turn so the FIFO tasks queued by `set_bounds` run.
                    executor.spawn(async {}).await;
                    let (info, expected) = cx.update(|cx| {
                        handle
                            .update(cx, |_, window, _| {
                                let RawWindowHandle::Win32(raw) =
                                    HasWindowHandle::window_handle(window).unwrap().as_raw()
                                else {
                                    unreachable!()
                                };
                                let hwnd = HWND(raw.hwnd.get() as _);
                                let mut info = WINDOWINFO {
                                    cbSize: std::mem::size_of::<WINDOWINFO>() as u32,
                                    ..Default::default()
                                };
                                // SAFETY: The window is alive and `info` has the required size.
                                unsafe { GetWindowInfo(hwnd, &mut info) }.unwrap();
                                (info, requested.to_device_pixels(window.scale_factor()))
                            })
                            .unwrap()
                    });
                    result.set(Some((info, expected)));
                    // SAFETY: This is the test's own UI thread.
                    unsafe { PostQuitMessage(0) };
                })
                .detach();
            }
        });
        let (info, expected) = result.take().expect("window did not open");
        assert_eq!(info.rcClient.left, expected.left().0);
        assert_eq!(info.rcClient.top, expected.top().0);
        assert_eq!(info.rcClient.right, expected.right().0);
        assert_eq!(info.rcClient.bottom, expected.bottom().0);
        Ok(())
    }

    #[test]
    fn custom_caption_requests_the_window_menu_at_the_release_point() -> anyhow::Result<()> {
        use crate::{HiLoWord, WM_GPUI_SHOW_WINDOW_MENU};
        use gpui::DispatchEventResult;
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::WindowsAndMessaging::{
                HTCAPTION, MSG, PM_REMOVE, PeekMessageW, SendMessageW, WM_NCRBUTTONDOWN,
                WM_NCRBUTTONUP,
            },
        };

        let (consumed, prevented, unhandled, explicit, expected) =
            with_custom_title_bar(|window, hwnd, bounds, _| {
                let inner = super::window_from_hwnd(hwnd).unwrap();
                let request = || {
                    let mut msg = MSG::default();
                    // SAFETY: Inspect only this window's posted request, without entering a modal loop.
                    unsafe {
                        PeekMessageW(
                            &mut msg,
                            Some(hwnd),
                            WM_GPUI_SHOW_WINDOW_MENU,
                            WM_GPUI_SHOW_WINDOW_MENU,
                            PM_REMOVE,
                        )
                    }
                    .as_bool()
                    .then_some((
                        i32::from(msg.lParam.signed_loword()),
                        i32::from(msg.lParam.signed_hiword()),
                    ))
                };
                let click = |result: DispatchEventResult| {
                    inner
                        .state
                        .callbacks
                        .input
                        .set(Some(Box::new(move |_| result.clone())));
                    let caption = Some(WPARAM(HTCAPTION as usize));
                    // SAFETY: Both mouse messages carry coordinates, not pointers.
                    unsafe {
                        SendMessageW(hwnd, WM_NCRBUTTONDOWN, caption, Some(LPARAM(0x0010_fffc)));
                        SendMessageW(hwnd, WM_NCRBUTTONUP, caption, Some(LPARAM(0x0011_fffd)));
                    }
                    request()
                };
                let consumed = click(DispatchEventResult::default());
                let prevented = click(DispatchEventResult {
                    propagate: true,
                    default_prevented: true,
                });
                let unhandled = click(DispatchEventResult {
                    propagate: true,
                    default_prevented: false,
                });
                window.show_window_menu(point(px(32.), px(16.)));
                let offset = size(px(32.), px(16.)).to_device_pixels(window.scale_factor());
                let expected = (
                    bounds.origin.x.0 + offset.width.0,
                    bounds.origin.y.0 + offset.height.0,
                );
                (consumed, prevented, unhandled, request(), expected)
            })?;
        assert_eq!(consumed, None);
        assert_eq!(prevented, None);
        assert_eq!(unhandled, Some((-3, 17)));
        assert_eq!(explicit, Some(expected));
        Ok(())
    }

    #[test]
    fn leaving_mica_clears_the_window_backdrop() -> anyhow::Result<()> {
        use gpui::WindowBackgroundAppearance::{MicaBackdrop, Opaque};
        use windows::Win32::Graphics::Dwm::{
            DWM_SYSTEMBACKDROP_TYPE, DWMSBT_MAINWINDOW, DWMSBT_NONE, DWMWA_SYSTEMBACKDROP_TYPE,
            DwmGetWindowAttribute,
        };

        if crate::util::windows_build_number() < 22621 {
            return Ok(());
        }
        let (before, after) = with_custom_title_bar(|window, hwnd, _, _| {
            let backdrop = || -> windows::core::Result<_> {
                let mut value = DWM_SYSTEMBACKDROP_TYPE::default();
                // SAFETY: The live window's backdrop attribute writes one DWM_SYSTEMBACKDROP_TYPE.
                unsafe {
                    DwmGetWindowAttribute(
                        hwnd,
                        DWMWA_SYSTEMBACKDROP_TYPE,
                        (&raw mut value).cast(),
                        std::mem::size_of_val(&value) as u32,
                    )?;
                }
                Ok(value)
            };
            window.set_background_appearance(MicaBackdrop);
            let before = backdrop();
            window.set_background_appearance(Opaque);
            (before, backdrop())
        })?;
        assert_eq!(before?, DWMSBT_MAINWINDOW);
        assert_eq!(after?, DWMSBT_NONE);
        Ok(())
    }

    #[test]
    fn failed_backdrop_clear_keeps_mica_for_retry() {
        use gpui::WindowBackgroundAppearance::{MicaBackdrop, Transparent};
        use windows::Win32::Foundation::HWND;

        let current = Cell::new(MicaBackdrop);
        let result =
            super::apply_background_appearance(HWND::default(), 22621, &current, Transparent);
        assert!(result.is_err());
        assert_eq!(current.get(), MicaBackdrop);
    }

    #[test]
    fn test_system_backdrop_transitions() {
        use gpui::WindowBackgroundAppearance::*;
        use windows::Win32::Graphics::Dwm::{DWMSBT_MAINWINDOW, DWMSBT_NONE, DWMSBT_TABBEDWINDOW};

        let ordinary = [Opaque, Transparent, Blurred];
        let mica = [MicaBackdrop, MicaAltBackdrop];
        for previous in ordinary.into_iter().chain(mica) {
            assert_eq!(
                system_backdrop(previous, MicaBackdrop),
                Some(DWMSBT_MAINWINDOW)
            );
            assert_eq!(
                system_backdrop(previous, MicaAltBackdrop),
                Some(DWMSBT_TABBEDWINDOW)
            );
        }
        for next in ordinary {
            for previous in mica {
                assert_eq!(system_backdrop(previous, next), Some(DWMSBT_NONE));
            }
            for previous in ordinary {
                assert_eq!(system_backdrop(previous, next), None);
            }
        }
    }

    fn border(width: i32, height: i32, left: i32, top: i32) -> WindowBorderOffset {
        WindowBorderOffset {
            width_offset: Cell::new(width),
            height_offset: Cell::new(height),
            left_offset: Cell::new(left),
            top_offset: Cell::new(top),
            caption_height: Cell::new(top),
        }
    }

    fn requested() -> Bounds<DevicePixels> {
        Bounds::new(
            point(DevicePixels(200), DevicePixels(150)),
            size(DevicePixels(360), DevicePixels(240)),
        )
    }

    #[test]
    fn test_frame_sides_follow_the_real_client_offset() {
        // System title bar: the caption is all above the client area.
        assert_eq!(border(16, 39, 8, 31).sides(), (8, 31, 8, 8));
        // Frameless: the client top stays at the window top, the whole frame height is below.
        assert_eq!(border(16, 8, 8, 0).sides(), (8, 0, 8, 8));
        // Offsets outside the frame are clamped instead of producing negative sides.
        assert_eq!(border(16, 8, 20, -3).sides(), (16, 0, 0, 8));
    }

    #[test]
    fn test_window_rect_keeps_the_requested_client_origin() {
        // (border, expected window rect as left, top, right, bottom)
        for (border, expected) in [
            (border(16, 39, 8, 31), (192, 119, 568, 398)),
            (border(16, 8, 8, 0), (192, 150, 568, 398)),
        ] {
            let rect = calculate_window_rect(requested(), &border);
            assert_eq!((rect.left, rect.top, rect.right, rect.bottom), expected);

            let client = calculate_client_rect(rect, &border, 1.0);
            assert_eq!(client.origin, point(px(200.), px(150.)));
            assert_eq!(client.size, size(px(360.), px(240.)));
        }
    }

    #[test]
    fn test_drop_files_global_round_trips_paths() {
        let paths = FileDragPaths::new([
            (PathBuf::from(r"C:\Users\Public\Documents"), true),
            (PathBuf::from(r"C:\Temp\naïve file.txt"), false),
            (PathBuf::from("C:\\Temp\\bad\0name"), false),
            (PathBuf::from(r"C:\Temp\after skipped.txt"), false),
        ]);
        let global = drop_files_global(&paths).unwrap();
        let mut names = Vec::new();
        crate::with_file_names(HDROP(global.0), |name| names.push(name));
        assert_eq!(
            names,
            [
                r"C:\Users\Public\Documents",
                r"C:\Temp\naïve file.txt",
                r"C:\Temp\after skipped.txt",
            ]
        );

        let only_invalid = FileDragPaths::new([(PathBuf::from("C:\\bad\0name"), false)]);
        assert!(drop_files_global(&only_invalid).is_err());
    }

    #[test]
    fn test_double_click_interval() {
        let state = ClickState::new();
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(0))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Right, point(DevicePixels(0), DevicePixels(0))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(0))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(0))),
            2
        );
        state
            .last_click
            .update(|it| it - Duration::from_millis(700));
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(0))),
            1
        );
    }

    #[test]
    fn test_double_click_spatial_tolerance() {
        let state = ClickState::new();
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(-3), DevicePixels(0))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Left, point(DevicePixels(0), DevicePixels(3))),
            2
        );
        assert_eq!(
            state.update(MouseButton::Right, point(DevicePixels(3), DevicePixels(2))),
            1
        );
        assert_eq!(
            state.update(MouseButton::Right, point(DevicePixels(10), DevicePixels(0))),
            1
        );
    }
}
