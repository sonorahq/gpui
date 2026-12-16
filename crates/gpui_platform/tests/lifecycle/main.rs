//! Each scenario owns its event loop and can terminate its process, unlike
//! `tests/native`, where every case shares one application under `cargo test`.

cfg_select! {
    any(target_os = "macos", target_os = "windows",
        all(any(target_os = "linux", target_os = "freebsd"), not(target_env = "ohos"))) => {
        #[path = "../desktop/mod.rs"]
        mod desktop;
        mod shutdown;

        fn main() {
            shutdown::run();
        }
    }
    _ => {
        fn main() {}
    }
}
