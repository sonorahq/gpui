#![doc = include_str!("../README.md")]

mod canvas;
mod colr;
mod cosmic_text_system;
mod frame_encoder;
mod globals;
mod hidden;
#[cfg(not(target_family = "wasm"))]
mod present_thread;
mod system_fonts;
mod wgpu_atlas;
mod wgpu_context;
mod wgpu_renderer;

use gpui::frame_cache::{backdrops as backdrop_cache, layer_clips as layer_clip};

pub use cosmic_text_system::*;
pub use wgpu;
pub use wgpu_atlas::*;
pub use wgpu_context::*;
#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
pub use wgpu_renderer::WgpuHeadlessRenderer;
pub use wgpu_renderer::{GpuContext, WgpuRenderer, WgpuSurfaceConfig};
