#![doc = include_str!("../README.md")]

pub use gpui::Platform;

use std::rc::Rc;

/// Returns a background executor for the current platform.
pub fn background_executor() -> gpui::BackgroundExecutor {
    current_platform(true)
        .foreground_executor()
        .background_executor()
}

pub fn application() -> gpui::Application {
    gpui::Application::with_platform(current_platform(false))
}

/// Returns an app that runs without a display server or GPU.
///
/// On Linux, macOS and Windows, its windows lay out, shape text and run frames on a timer, but
/// show nothing and receive no input from the system. Send them input with
/// [`gpui::Window::dispatch_event`]. iOS and the web have no headless mode and open real windows.
pub fn headless() -> gpui::Application {
    gpui::Application::with_platform(current_platform(true))
}

/// Returns a Linux app that may switch among `allowed_modes`.
///
/// It starts windowed in the process's own environment, or headless if that names no allowed
/// display server. Set another initial mode with [`gpui::Application::with_windowing`], and
/// switch later with [`gpui::App::request_windowing`].
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
pub fn linux(allowed_modes: gpui::WindowingModes) -> gpui::Application {
    gpui::Application::with_platform(gpui_platform_linux::linux_platform(allowed_modes))
}

/// Returns the default [`Platform`] for the current OS.
pub fn current_platform(headless: bool) -> Rc<dyn Platform> {
    #[cfg(not(any(
        target_os = "linux",
        target_os = "freebsd",
        target_os = "macos",
        target_os = "windows"
    )))]
    compile_error!("this fork carries no backend for this platform yet");

    #[cfg(target_os = "macos")]
    {
        Rc::new(gpui_platform_macos::MacPlatform::new(headless))
    }

    #[cfg(target_os = "windows")]
    {
        Rc::new(
            gpui_platform_windows::WindowsPlatform::new(headless)
                .expect("failed to initialize Windows platform"),
        )
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    {
        gpui_platform_linux::current_platform(headless)
    }
}

/// Returns a platform for `gpui::VisualTestAppContext`, which opens native windows without
/// running the platform's event loop.
///
/// # Panics
///
/// Panics if this process can't show windows, for example without a Wayland or X11 display on
/// Linux and FreeBSD.
#[cfg(all(feature = "test-support", not(target_family = "wasm")))]
pub fn visual_test_platform() -> Rc<dyn Platform> {
    cfg_select! {
        target_os = "windows" => Rc::new(
            gpui_platform_windows::WindowsPlatform::connected_for_visual_test()
                .expect("failed to initialize Windows platform"),
        ),
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(target_env = "ohos")
        ) => gpui_platform_linux::visual_test_platform(),
        // Apple platforms can open windows without connecting first.
        _ => current_platform(false),
    }
}

/// Returns the current platform's [`current_text_system`] for benchmark contexts, built once
/// per thread and shared by every context on it.
#[cfg(feature = "bench-support")]
pub fn bench_text_system() -> std::sync::Arc<dyn gpui::PlatformTextSystem> {
    thread_local! {
        static TEXT_SYSTEM: std::sync::Arc<dyn gpui::PlatformTextSystem> = current_text_system();
    }
    TEXT_SYSTEM.with(|text_system| text_system.clone())
}

/// Returns a new instance of the current platform's real text system, built without a
/// [`Platform`].
///
/// The macOS platform can only be created on the main thread, so tests and benchmarks that exercise text shaping use this instead of
/// `current_platform(true).text_system()`.
#[cfg(feature = "text-system")]
pub fn current_text_system() -> std::sync::Arc<dyn gpui::PlatformTextSystem> {
    cfg_select! {
        target_os = "linux" => {
            std::sync::Arc::new(gpui_renderer_wgpu::CosmicTextSystem::new("IBM Plex Sans"))
        }
        target_os = "windows" => {
            gpui_platform_windows::text_system().expect("failed to create DirectWriteTextSystem")
        }
        target_os = "macos" => std::sync::Arc::new(gpui_platform_macos::AppleTextSystem::new()),
        _ => current_platform(true).text_system(),
    }
}

/// Returns a new [`HeadlessRenderer`] for the current platform, if available.
#[cfg(feature = "headless-renderer")]
pub fn current_headless_renderer() -> anyhow::Result<Option<Box<dyn gpui::PlatformHeadlessRenderer>>>
{
    cfg_select! {
        target_os = "macos" => Ok(Some(Box::new(
            gpui_platform_macos::metal_renderer::MetalHeadlessRenderer::new()?,
        ))),
        target_os = "linux" => Ok(Some(Box::new(gpui_renderer_wgpu::WgpuHeadlessRenderer::new()?))),
        target_os = "windows" => Ok(Some(Box::new(
            gpui_platform_windows::D3D11HeadlessRenderer::new()?,
        ))),
        _ => Ok(None),
    }
}
