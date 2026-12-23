//! [`gpui::VisualTestAppContext`] over the platform's real windows and renderer.
//! On Linux and FreeBSD enable `x11` or `wayland` and provide a display.

#![forbid(unsafe_code)]

cfg_select! {
    any(target_os = "macos", target_os = "windows",
        all(any(target_os = "linux", target_os = "freebsd"), not(target_env = "ohos"))) => {
        use gpui_platform::application;
        #[path = "../desktop/mod.rs"]
        #[allow(dead_code, unused_imports, reason = "shared with tests that run the native event loop")]
        mod desktop;
        mod capture;

        fn main() {
            use libtest_mimic::{Arguments, Trial};

            let mut args = Arguments::from_args();
            // Native windows belong to the main thread, where a single test thread runs its tests.
            args.test_threads = Some(1);
            let trial = Trial::test("captures_follow_input_and_virtual_time", || {
                capture::captures_follow_input_and_virtual_time();
                Ok(())
            })
            .with_ignored_flag(desktop::skip_without_display());
            libtest_mimic::run(&args, vec![trial]).exit();
        }
    }
    _ => {
        fn main() {}
    }
}
