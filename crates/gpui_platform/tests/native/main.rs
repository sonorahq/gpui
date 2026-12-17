//! Real desktop windows. Import `crate::test` instead of libtest's `#[test]`.
//! Cases can be sync or async and optionally take `&mut AsyncApp`.
//! On Linux and FreeBSD enable `x11` or `wayland` and provide a display.
//! `#[test(window_manager)]` cases require a managed desktop. Enable them
//! with `GPUI_TEST_WINDOW_MANAGER=1` on a dedicated test desktop.

cfg_select! {
    any(target_os = "macos", target_os = "windows",
        all(any(target_os = "linux", target_os = "freebsd"), not(target_env = "ohos"))) => {
        use gpui_macros::platform_test as test;
        use runner::NativeTest;

        #[path = "../desktop/mod.rs"]
        mod desktop;
        mod bounds;
        // The private AppKit pasteboard and Win32 format probes are test-only.
        #[cfg(any(feature = "test-support", target_os = "linux", target_os = "freebsd"))]
        mod clipboard;
        mod input;
        mod runner;
        mod state;
        mod transition;
        mod window;
        #[cfg(target_os = "macos")]
        mod macos;
        #[cfg(all(any(target_os = "linux", target_os = "freebsd"), feature = "x11"))]
        mod x11;

        fn main() {
            runner::run();
        }
    }
    _ => {
        fn main() {}
    }
}
