use std::{
    cell::Cell,
    ffi::{c_uint, c_void},
};

use gpui_util::ResultExt;
use windows::Win32::UI::WindowsAndMessaging::{
    SPI_GETWHEELSCROLLCHARS, SPI_GETWHEELSCROLLLINES, SPI_SETWHEELSCROLLCHARS,
    SPI_SETWHEELSCROLLLINES, SYSTEM_PARAMETERS_INFO_ACTION, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
    SystemParametersInfoW,
};

/// Windows settings pulled from SystemParametersInfo
/// https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-systemparametersinfow
#[derive(Default, Debug, Clone)]
pub(crate) struct WindowsSystemSettings {
    pub(crate) mouse_wheel_settings: MouseWheelSettings,
}

/// How far one wheel notch scrolls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WheelScrollAmount {
    /// One screen, for the "One screen at a time" setting.
    Page,
    /// A number of lines, or characters for horizontal scrolling.
    Units(u32),
}

impl WheelScrollAmount {
    fn from_system_parameter(value: u32) -> Self {
        /// Not exposed by the `windows` crate.
        const WHEEL_PAGESCROLL: u32 = u32::MAX;

        match value {
            WHEEL_PAGESCROLL => Self::Page,
            units => Self::Units(units),
        }
    }
}

impl Default for WheelScrollAmount {
    fn default() -> Self {
        Self::Units(0)
    }
}

#[derive(Default, Debug, Clone)]
pub(crate) struct MouseWheelSettings {
    /// SEE: SPI_GETWHEELSCROLLCHARS
    pub(crate) wheel_scroll_chars: Cell<WheelScrollAmount>,
    /// SEE: SPI_GETWHEELSCROLLLINES
    pub(crate) wheel_scroll_lines: Cell<WheelScrollAmount>,
}

impl WindowsSystemSettings {
    pub(crate) fn new() -> Self {
        let mut settings = Self::default();
        settings.init();
        settings
    }

    fn init(&mut self) {
        self.mouse_wheel_settings.update();
    }

    pub(crate) fn update(&self, wparam: usize) {
        match SYSTEM_PARAMETERS_INFO_ACTION(wparam as u32) {
            SPI_SETWHEELSCROLLLINES | SPI_SETWHEELSCROLLCHARS => self.update_mouse_wheel_settings(),
            _ => {}
        }
    }

    fn update_mouse_wheel_settings(&self) {
        self.mouse_wheel_settings.update();
    }
}

impl MouseWheelSettings {
    fn update(&self) {
        self.update_wheel_scroll_chars();
        self.update_wheel_scroll_lines();
    }

    fn update_wheel_scroll_chars(&self) {
        let mut value = c_uint::default();
        let result = unsafe {
            SystemParametersInfoW(
                SPI_GETWHEELSCROLLCHARS,
                0,
                Some((&mut value) as *mut c_uint as *mut c_void),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS::default(),
            )
        };

        let value = WheelScrollAmount::from_system_parameter(value);
        if result.log_err() != None && self.wheel_scroll_chars.get() != value {
            self.wheel_scroll_chars.set(value);
        }
    }

    fn update_wheel_scroll_lines(&self) {
        let mut value = c_uint::default();
        let result = unsafe {
            SystemParametersInfoW(
                SPI_GETWHEELSCROLLLINES,
                0,
                Some((&mut value) as *mut c_uint as *mut c_void),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS::default(),
            )
        };

        let value = WheelScrollAmount::from_system_parameter(value);
        if result.log_err() != None && self.wheel_scroll_lines.get() != value {
            self.wheel_scroll_lines.set(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::WheelScrollAmount;

    #[test]
    fn page_scroll_parameter_is_not_a_unit_count() {
        for (value, expected) in [
            (0, WheelScrollAmount::Units(0)),
            (3, WheelScrollAmount::Units(3)),
            (u32::MAX, WheelScrollAmount::Page),
        ] {
            assert_eq!(WheelScrollAmount::from_system_parameter(value), expected);
        }
    }
}
