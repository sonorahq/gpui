#![cfg(target_os = "windows")]
#![doc = include_str!("../README.md")]

mod clipboard;
mod destination_list;
mod dialog;
mod direct_write;
mod dispatcher;
mod display;
mod graphics;
mod keyboard;
mod messages;
mod platform;
mod system_notifications;
mod system_settings;
mod util;
mod vsync;
mod vsync_worker;
mod wic;
mod window;
mod wrapper;

pub use platform::WindowsPlatform;

// `cfg(test)` here doesn't build `gpui_renderer_d3d11`'s headless renderer; only its features do.
#[cfg(all(feature = "d3d11", feature = "headless-renderer"))]
pub use gpui_renderer_d3d11::D3D11HeadlessRenderer;

/// Returns a new DirectWrite text system, without a [`WindowsPlatform`].
///
/// Code that needs only text shaping, such as tests and benchmarks, can use this without creating
/// a platform and its message window.
pub fn text_system() -> anyhow::Result<std::sync::Arc<dyn gpui::PlatformTextSystem>> {
    Ok(std::sync::Arc::new(
        direct_write::DirectWriteTextSystem::new()?,
    ))
}
