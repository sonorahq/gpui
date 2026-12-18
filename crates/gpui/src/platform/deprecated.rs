//! Compatibility methods for applications that call platform-specific APIs
//! unconditionally. Remove after the 0.4 release.

use crate::{App, Window};

#[cfg(not(target_os = "macos"))]
#[doc(hidden)]
impl App {
    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn hide(&self) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn hide_other_apps(&self) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn unhide_other_apps(&self) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    #[expect(deprecated)]
    pub fn set_activation_policy(&mut self, _policy: crate::platform::ActivationPolicy) {}
}

#[cfg(not(target_os = "macos"))]
#[doc(hidden)]
impl Window {
    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn set_window_edited(&mut self, _edited: bool) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn set_document_path(&self, _path: Option<&std::path::Path>) {}

    #[deprecated(since = "0.4.0", note = "use Window::toggle_fullscreen instead")]
    pub fn toggle_simple_fullscreen(&self) {}

    #[deprecated(since = "0.4.0", note = "use Window::is_fullscreen instead")]
    pub fn is_simple_fullscreen(&self) -> bool {
        false
    }

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn show_character_palette(&self) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    #[expect(deprecated)]
    pub fn tabbed_windows(&self) -> Option<Vec<crate::app::SystemWindowTab>> {
        None
    }

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn tab_bar_visible(&self) -> bool {
        false
    }

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn merge_all_windows(&self) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn move_tab_to_new_window(&self) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn toggle_window_tab_overview(&self) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"macos\")] around this call instead"
    )]
    pub fn set_tabbing_identifier(&self, _identifier: Option<String>) {}
}

#[cfg(not(target_os = "windows"))]
#[doc(hidden)]
impl App {
    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"windows\")] around this call instead"
    )]
    pub fn perform_dock_menu_action(&self, _action: usize) {}

    #[deprecated(
        since = "0.4.0",
        note = "use #[cfg(target_os = \"windows\")] around this call instead"
    )]
    pub fn update_jump_list(
        &self,
        _menus: Vec<crate::MenuItem>,
        _entries: Vec<smallvec::SmallVec<[std::path::PathBuf; 2]>>,
    ) -> crate::Task<Vec<smallvec::SmallVec<[std::path::PathBuf; 2]>>> {
        crate::Task::ready(Vec::new())
    }
}

#[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
#[doc(hidden)]
impl Window {
    #[deprecated(
        since = "0.4.0",
        note = "use this method on Linux or FreeBSD only instead"
    )]
    pub fn request_decorations(&self, _decorations: crate::WindowDecorations) {}
}

#[cfg(not(all(any(target_os = "linux", target_os = "freebsd"), feature = "wayland")))]
#[doc(hidden)]
impl Window {
    #[deprecated(
        since = "0.4.0",
        note = "use this method only in Wayland builds instead"
    )]
    pub fn set_exclusive_zone(&self, _zone: crate::Pixels) {}

    #[deprecated(
        since = "0.4.0",
        note = "use this method only in Wayland builds instead"
    )]
    pub fn set_client_corner_radii(&mut self, _radii: crate::Corners<crate::Pixels>) {}
}
