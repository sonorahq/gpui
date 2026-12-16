//! Real desktop windows. Import `crate::test` instead of libtest's `#[test]`.
//! Cases can be sync or async and optionally take `&mut AsyncApp`.
//! On Linux and FreeBSD enable `x11` or `wayland` and provide a display.

cfg_select! {
    any(target_os = "macos", target_os = "windows",
        all(any(target_os = "linux", target_os = "freebsd"), not(target_env = "ohos"))) => {
        use gpui_macros::platform_test as test;
        use runner::NativeTest;

        #[path = "../desktop/mod.rs"]
        mod desktop;
        mod bounds;
        mod runner;
        mod window;
        #[cfg(target_os = "macos")]
        mod macos;

        fn main() {
            runner::run();
        }
    }
    _ => {
        fn main() {}
    }
}
