//! Runs `gpui_platform`'s native window cases against `TestPlatform`, so the
//! simulated windows keep the guarantees the real backends are tested for.
//! Add cases to `gpui_platform/tests/native`, not here.

#![forbid(unsafe_code)]

cfg_select! {
    all(feature = "test-support", not(target_family = "wasm")) => {
        use gpui_macros::platform_test as test;
        use runner::NativeTest;

        #[path = "../../../gpui_platform/tests/native/bounds.rs"]
        mod bounds;
        #[path = "../../../gpui_platform/tests/desktop/window_options.rs"]
        mod desktop;
        mod runner;
        #[path = "../../../gpui_platform/tests/native/transition.rs"]
        mod transition;
        #[path = "../../../gpui_platform/tests/native/window.rs"]
        mod window;

        fn main() {
            runner::run();
        }
    }
    _ => {
        fn main() {}
    }
}
