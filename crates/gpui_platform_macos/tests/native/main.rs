cfg_select! {
    target_os = "macos" => {
        use gpui_macros::platform_test as test;
        use runner::NativeTest;
        mod driver;
        mod macos;
        mod input;
        #[path = "../../../gpui_platform/tests/native/runner.rs"]
        mod runner;
        #[path = "../../../gpui_platform/tests/desktop/mod.rs"]
        mod desktop;

        fn application() -> gpui::Application {
            let platform = gpui_platform_macos::MacPlatform::new(false);
            gpui::Application::with_platform(std::rc::Rc::new(platform))
        }

        fn main() {
            runner::run();
        }
    }
    _ => { fn main() {} }
}
