//! Each scenario owns its event loop and can terminate its process, unlike
//! `tests/native`, where every case shares one application under `cargo test`.

#![forbid(unsafe_code)]

cfg_select! {
    any(target_os = "macos", target_os = "windows",
        all(any(target_os = "linux", target_os = "freebsd"), not(target_env = "ohos"))) => {
        use gpui_platform::application;
        #[path = "../desktop/mod.rs"]
        mod desktop;
        mod headless;
        mod shutdown;

        fn main() {
            shutdown::run();
        }
    }
    _ => {
        fn main() {}
    }
}
