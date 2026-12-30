use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block2::RcBlock;
#[cfg(any(test, feature = "headless-renderer"))]
use gpui::BgraImage;
use gpui::frame_cache::{
    flat::{flat_part, split},
    kept_backdrops::{KeptBackdrops, blurred_area},
    kept_layers::KeptLayers,
    stacks::{Stack, StackedBlur, texel},
};
use gpui::{
    AtlasTextureId, BLUR_LEVELS, BlurPasses, Bounds, ContentMask, Corners, DEPTH_PREPASS,
    DevicePixels, GAUSSIAN_REACH, LayerEffect, PaintSurface, PaintedPath, PrimitiveBatch, Pyramid,
    ScaledPixels, Scene, ShaderId, Size, point, quad_depth, quad_depth_scale, size,
};
use gpui_util::collections::FxHashMap;
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFRetained, CGSize};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3};
use objc2_core_video::{
    CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBufferGetHeight,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    CVPixelBufferGetWidthOfPlane, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVReturnSuccess,
};
use objc2_foundation::{NSProcessInfo, NSRange, NSString};
#[cfg(any(test, feature = "bench-support"))]
use objc2_metal::MTLCommandBufferStatus;
#[cfg(target_os = "macos")]
use objc2_metal::MTLCopyAllDevices;
#[cfg(any(test, feature = "headless-renderer"))]
use objc2_metal::MTLRegion;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBlitCommandEncoder, MTLBuffer, MTLClearColor,
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction, MTLCompileOptions,
    MTLCreateSystemDefaultDevice, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice,
    MTLDrawable, MTLGPUFamily, MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResourceOptions, MTLScissorRect,
    MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage, MTLViewport,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use parking_lot::Mutex;

#[cfg(feature = "bench-support")]
use std::collections::VecDeque;
use std::{
    cell::Cell,
    mem,
    mem::MaybeUninit,
    ops::Range,
    ptr,
    rc::Rc,
    slice,
    sync::Arc,
    time::{Duration, Instant},
};

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;
const INITIAL_INSTANCE_BUFFER_SIZE: usize = 2 * 1024 * 1024;
/// How long the instance buffer pool watches its peak use before deciding whether to shrink.
const INSTANCE_BUFFER_SETTLE: Duration = Duration::from_secs(5);
/// How long an offscreen target may go unused before its memory is given back. A frame with a
/// blur, layer or path on screen touches its targets every time, so only targets that nothing
/// on screen draws through are released.
const IDLE_RELEASE: Duration = Duration::from_secs(2);
/// How deeply filtered layers can nest before the innermost ones stop being filtered. Each depth
/// keeps one offscreen target, made the first time a frame nests that deep.
const LAYER_DEPTH: usize = 8;
/// The sides of a blur target are rounded up to this many texels, so one outlives small changes of
/// what it holds.
const BLUR_STEP: usize = 64;

/// The widest and tallest the overscan may grow a frame drawn offscreen to, which every Metal GPU
/// can allocate. A window already larger keeps its size and gets no overscan.
const MAX_FRAME: i32 = 16384;
pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub fn new_renderer(
    context: self::Context,
    transparent: bool,
    use_display_p3: bool,
) -> Result<Renderer> {
    MetalRenderer::new(context, transparent, use_display_p3)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<InstanceBuffer>,
    /// The most any frame has written since `window` began.
    peak: usize,
    window: Instant,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: INITIAL_INSTANCE_BUFFER_SIZE,
            buffers: Vec::new(),
            peak: 0,
            window: Instant::now(),
        }
    }
}

struct InstanceBuffer {
    metal_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
}

// SAFETY: Each buffer has one CPU writer and returns to the mutex-protected pool only after GPU completion.
unsafe impl Send for InstanceBuffer {}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        unified_memory: bool,
    ) -> Result<InstanceBuffer> {
        if let Some(buffer) = self.buffers.pop() {
            return Ok(buffer);
        }
        let options = if unified_memory {
            MTLResourceOptions::StorageModeShared
                // Buffers are write only which can benefit from the combined cache
                // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                | MTLResourceOptions::CPUCacheModeWriteCombined
        } else {
            MTLResourceOptions::StorageModeManaged
        };
        let buffer = device
            .newBufferWithLength_options(self.buffer_size, options)
            .with_context(|| format!("allocating {}-byte instance buffer", self.buffer_size))?;
        Ok(InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        })
    }

    fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer)
        }
    }

    /// Shrinks the buffers once every frame over the last `INSTANCE_BUFFER_SETTLE` has needed
    /// under a quarter of one. `used` is what the frame just encoded wrote, and the new size keeps
    /// twice the peak so the next busy frame does not grow it straight back. Buffers still in
    /// flight are dropped when they come back, since their size no longer matches.
    pub(crate) fn settle(&mut self, used: usize) {
        self.peak = self.peak.max(used);
        let now = Instant::now();
        if now.duration_since(self.window) < INSTANCE_BUFFER_SETTLE {
            return;
        }
        let peak = mem::take(&mut self.peak);
        self.window = now;

        let buffer_size = (peak * 2)
            .next_power_of_two()
            .clamp(INITIAL_INSTANCE_BUFFER_SIZE, MAX_INSTANCE_BUFFER_SIZE);
        if peak * 4 > self.buffer_size || buffer_size >= self.buffer_size {
            return;
        }
        log::info!("decreased instance buffer size to {buffer_size}");
        self.reset(buffer_size);
    }
}

pub struct MetalRenderer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    layer: Option<Retained<CAMetalLayer>>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    /// Whether the last scene drawn to the layer let native views show through it.
    shows_native_views: bool,
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    path_tiles_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    shadows_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    opaque_quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    underlines_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    monochrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    polychrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    surfaces_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    native_views_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    backdrops_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Draws backdrops from a level of a blur that never grew back to full size.
    soft_backdrops_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    gaussian_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pyramid_down_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pyramid_up_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    blit_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Writes transparent black under a scissor, for wiping the part of a layer target in use.
    clear_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    composite_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    masked_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Draws the pixels of a composite that show one texel of the layer each.
    flat_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Draws every pixel of a composite through the mask, so tests can compare flat ones.
    #[cfg(test)]
    masks_all: bool,
    /// A pipeline per custom shader, built from its MSL translation the first time a frame draws
    /// it. A shader that failed to build is kept as `None`, so it is not built again every frame.
    custom_pipeline_states:
        FxHashMap<ShaderId, Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>>,
    depth_write_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_test_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Rc<MetalAtlas>,
    core_video_texture_cache: CFRetained<CVMetalTextureCache>,
    filter_targets: FilterTargets,
    /// The blurs earlier frames kept, with the size of the frame they belong to.
    kept_backdrops: KeptBackdrops<Retained<ProtocolObject<dyn MTLTexture>>>,
    /// The layers earlier frames kept, for the same size of the frame.
    kept_layers: KeptLayers<Retained<ProtocolObject<dyn MTLTexture>>>,
    kept_size: Size<DevicePixels>,
    /// When the frame being encoded started, which stamps every offscreen target it touches.
    frame_time: Instant,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "headless-renderer"))]
    headless_render_target: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, &device, transparent, use_display_p3);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a renderer for a CAMetalLayer owned by a platform view, such as
    /// the backing layer UIKit creates for a view whose `layerClass` is
    /// `CAMetalLayer`. The renderer retains the layer.
    pub fn from_layer(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        layer: &CAMetalLayer,
        transparent: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = layer.retain();
        Self::configure_layer(&layer, &device, transparent, false);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    fn configure_layer(
        layer: &CAMetalLayer,
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) {
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if use_display_p3 {
            // SAFETY: The constant is extern, from Core Graphics
            let display_p3_name = unsafe { kCGColorSpaceDisplayP3 };
            if let Some(display_p3_color_space) = CGColorSpace::with_name(Some(display_p3_name)) {
                layer.setColorspace(Some(&display_p3_color_space));
            } else {
                log::error!("unable to create the Display P3 color space");
            }
        }
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.setOpaque(!transparent);
        layer.setMaximumDrawableCount(3);
        layer.setNeedsDisplayOnBoundsChange(true);
        // UIKit sizes a view's backing layer itself; only AppKit-hosted
        // layers need to track their superlayer's bounds.
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(
            objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
        );
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Result<Self> {
        let device = Self::create_device()?;
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    #[cfg(target_os = "macos")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(device) = MTLCopyAllDevices()
            .iter()
            .min_by_key(|device| (device.isRemovable(), !device.isLowPower()))
        {
            Ok(device)
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            Self::system_default_device()
        }
    }

    #[cfg(target_os = "ios")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        Self::system_default_device()
    }

    fn system_default_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        MTLCreateSystemDefaultDevice().context("accessing a compatible Metal device")
    }

    fn new_internal(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        layer: Option<Retained<CAMetalLayer>>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Result<Self> {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(SHADERS_SOURCE_FILE),
                Some(&objc2_metal::MTLCompileOptions::new()),
            )
            .context("building Metal library")?;
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(
                SHADERS_METALLIB,
            ))
            .context("loading Metal library")?;

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        // iOS does not support managed resources. Its simulator may report a
        // non-unified host GPU even though resources must still use shared storage.
        let is_unified_memory = cfg!(target_os = "ios") || device.hasUnifiedMemory();
        // Only Apple GPUs can create shared-storage textures on macOS.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);

        let path_tiles_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "path_tiles",
            "path_tile_vertex",
            "path_tile_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let shadows_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let opaque_quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "opaque_quads",
            "opaque_quad_vertex",
            "opaque_quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;
        let underlines_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        // Blending is off so that the transparent output replaces what was drawn beneath it.
        let native_views_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "native_views",
            "native_view_vertex",
            "native_view_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;

        let backdrops_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "backdrops",
            "backdrop_vertex",
            "backdrop_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Mix,
        )?;
        let soft_backdrops_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "soft_backdrops",
            "backdrop_vertex",
            "backdrop_soft_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Mix,
        )?;
        let gaussian_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "gaussian",
            "filter_vertex",
            "gaussian_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Replace,
        )?;
        let pyramid_down_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "pyramid_down",
            "filter_vertex",
            "pyramid_down_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Replace,
        )?;
        let pyramid_up_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "pyramid_up",
            "filter_vertex",
            "pyramid_up_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Replace,
        )?;
        let blit_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "blit",
            "filter_vertex",
            "blit_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Replace,
        )?;
        let clear_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "clear",
            "filter_vertex",
            "clear_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Replace,
        )?;
        let composite_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "composite",
            "filter_vertex",
            "mask_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Over,
        )?;
        let masked_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "masked",
            "filter_vertex",
            "mask_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Over,
        )?;
        let flat_pipeline_state = build_filter_pipeline_state(
            &device,
            &library,
            "flat",
            "filter_vertex",
            "layer_fragment",
            MTLPixelFormat::BGRA8Unorm,
            FilterBlend::Over,
        )?;

        let depth_write_state = build_depth_stencil_state(&device, true)?;
        let depth_test_state = build_depth_stencil_state(&device, false)?;

        let command_queue = device.newCommandQueue().context("creating command queue")?;
        let supports_shared_storage = cfg!(target_os = "ios") || is_apple_gpu;
        let sprite_atlas = Rc::new(MetalAtlas::new(device.clone(), supports_shared_storage));
        let mut cache = ptr::null_mut();
        // SAFETY: The output pointer is writable and both optional attribute dictionaries are absent.
        let status = unsafe {
            CVMetalTextureCache::create(None, None, &device, None, ptr::NonNull::from(&mut cache))
        };
        anyhow::ensure!(
            status == kCVReturnSuccess,
            "creating CoreVideo Metal texture cache: status {status}"
        );
        let cache = ptr::NonNull::new(cache).context("retrieving CoreVideo Metal texture cache")?;
        // SAFETY: The successful create call transfers ownership of this non-null cache.
        let core_video_texture_cache = unsafe { CFRetained::from_raw(cache) };

        Ok(Self {
            device,
            layer,
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            shows_native_views: false,
            command_queue,
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            opaque_quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            backdrops_pipeline_state,
            soft_backdrops_pipeline_state,
            gaussian_pipeline_state,
            pyramid_down_pipeline_state,
            pyramid_up_pipeline_state,
            blit_pipeline_state,
            clear_pipeline_state,
            composite_pipeline_state,
            masked_pipeline_state,
            flat_pipeline_state,
            #[cfg(test)]
            masks_all: false,
            custom_pipeline_states: FxHashMap::default(),
            depth_write_state,
            depth_test_state,
            depth_texture: None,
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            filter_targets: FilterTargets::default(),
            kept_backdrops: KeptBackdrops::default(),
            kept_layers: KeptLayers::default(),
            kept_size: Size::default(),
            frame_time: Instant::now(),
            #[cfg(any(test, feature = "headless-renderer"))]
            headless_render_target: None,
        })
    }

    pub fn layer(&self) -> Option<&CAMetalLayer> {
        self.layer.as_deref()
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Rc<MetalAtlas> {
        &self.sprite_atlas
    }

    /// Reports the device selected for this renderer. Metal drivers ship with
    /// the OS, so the system version and build identify the driver release.
    pub fn gpu_specs(&self) -> gpui::GpuSpecs {
        gpui::GpuSpecs {
            is_software_emulated: false,
            device_name: self.device.name().to_string(),
            driver_name: "Metal".into(),
            driver_info: NSProcessInfo::processInfo()
                .operatingSystemVersionString()
                .to_string(),
        }
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.presents_with_transaction
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.setPresentsWithTransaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(layer) = &self.layer {
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
        // Targets made for the old size are freed now rather than held until the next frame
        // that draws a filter rebuilds them.
        if self.filter_targets.size != size {
            self.filter_targets = FilterTargets::default();
        }
    }

    /// One filter target that holds a whole frame of `viewport_size`, created if no frame has drawn
    /// through it at that size since it was last released.
    fn filter_texture(
        &mut self,
        target: FilterTarget,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        let whole = [usize::MAX; 2];
        self.filter_texture_holding(target, viewport_size, whole)
    }

    /// The blur target `target` as a canvas for the texels `region` of its level, given as left,
    /// top, width and height.
    fn blur_canvas(
        &mut self,
        target: FilterTarget,
        viewport_size: Size<DevicePixels>,
        region: [u32; 4],
    ) -> Result<Canvas> {
        let [left, top, width, height] = region;
        let least = [width, height].map(|side| (side as usize).next_multiple_of(BLUR_STEP));
        Ok(Canvas {
            texture: self.filter_texture_holding(target, viewport_size, least)?,
            origin: [left, top],
        })
    }

    /// One filter target for a frame of `viewport_size`, at least as large as `least` or the
    /// target's share of the whole frame, whichever is smaller. A target that is too small is
    /// replaced, and passes already encoded keep the one they draw into.
    fn filter_texture_holding(
        &mut self,
        target: FilterTarget,
        viewport_size: Size<DevicePixels>,
        least: [usize; 2],
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        if self.filter_targets.size != viewport_size {
            self.filter_targets = FilterTargets {
                size: viewport_size,
                ..FilterTargets::default()
            };
        }
        let shrink = target.shrink() as usize;
        // A level rounds up, so it covers the whole frame and its last texel can hang past it.
        let width = (i32::from(viewport_size.width).max(1) as usize).div_ceil(shrink);
        let height = (i32::from(viewport_size.height).max(1) as usize).div_ceil(shrink);
        let (width, height) = (least[0].clamp(1, width), least[1].clamp(1, height));
        let now = self.frame_time;
        let device = &self.device;
        let slot = self.filter_targets.slot(target);
        let held = slot
            .as_ref()
            .map_or([0; 2], |held| [held.texture.width(), held.texture.height()]);
        if held[0] < width || held[1] < height {
            let descriptor = MTLTextureDescriptor::new();
            descriptor.setTextureType(MTLTextureType::Type2D);
            descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
            // SAFETY: Both dimensions are at least one and this descriptor creates a 2D texture.
            unsafe {
                descriptor.setWidth(width.max(held[0]));
                descriptor.setHeight(height.max(held[1]));
            }
            descriptor.setStorageMode(MTLStorageMode::Private);
            descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
            let texture = device
                .newTextureWithDescriptor(&descriptor)
                .context("allocating filter target")?;
            *slot = Some(Scratch { texture, used: now });
        }
        let scratch = slot.as_mut().context("missing filter target")?;
        scratch.used = now;
        Ok(scratch.texture.clone())
    }

    /// Frees offscreen targets that no frame has drawn through for `IDLE_RELEASE`. Every frame
    /// checks this itself, so a caller only needs it for a window that has stopped drawing.
    pub fn release_idle_targets(&mut self) {
        self.release_targets_idle_at(Instant::now());
    }

    /// Drops every offscreen target that no frame has drawn through within `IDLE_RELEASE` of
    /// `now`. A command buffer retains what it encodes, so a target an earlier frame still uses
    /// on the GPU stays alive until that frame completes.
    fn release_targets_idle_at(&mut self, now: Instant) {
        let idle = |used: Instant| now.duration_since(used) >= IDLE_RELEASE;
        for slot in self.filter_targets.slots() {
            if slot.as_ref().is_some_and(|scratch| idle(scratch.used)) {
                *slot = None;
            }
        }
        self.kept_backdrops.release_idle(now, IDLE_RELEASE);
        self.kept_layers.release_idle(now, IDLE_RELEASE);
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        if self.opaque == transparent {
            // A kept blur holds the ground the frame was cleared to.
            self.kept_backdrops = KeptBackdrops::default();
        }
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.setOpaque(self.opaque && !self.shows_native_views);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        self.draw_with_drawable(scene, None);
    }

    /// Draw into a drawable acquired in advance from this renderer's layer,
    /// or acquire one synchronously when `None` is passed.
    pub fn draw_with_drawable(
        &mut self,
        scene: &Scene,
        acquired: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
    ) {
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        // Native views sit beneath the layer, so it can only be opaque, and
        // eligible for direct-to-display presentation, while none are showing.
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            layer.setOpaque(self.opaque && !shows_native_views);
        }
        // A frame presented with the window's resize transaction first waits for
        // the frames already committed, so none drawn at an older size is
        // presented after it.
        if self.presents_with_transaction
            && let Some(flush) = self.command_queue.commandBuffer()
        {
            flush.commit();
            flush.waitUntilCompleted();
        }
        debug_assert!(
            acquired
                .as_ref()
                .is_none_or(|drawable| std::ptr::eq(&*drawable.layer(), &*layer)),
            "drawable must come from this renderer's layer"
        );
        let Some(drawable) = acquired.or_else(|| layer.nextDrawable()) else {
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                layer.drawableSize()
            );
            return;
        };
        // The drawable was sized when the layer handed it out, which can be
        // before a resize the layer has since taken.
        let texture = drawable.texture();
        let viewport_size: Size<DevicePixels> = size(
            (texture.width() as i32).into(),
            (texture.height() as i32).into(),
        );

        let command_buffer = match self.render_frame(scene, &drawable.texture(), viewport_size) {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return;
            }
        };
        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.waitUntilScheduled();
            drawable.present();
        } else {
            command_buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
            command_buffer.commit();
        }
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        )?;
        let instance_bindings = write_instances(scene, &mut writer).with_context(|| {
            format!(
                "writing instance data: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
            )
        })?;
        let mut surface_textures = Vec::new();
        let drawn = self.draw_primitives_to_texture(
            scene,
            &instance_bindings,
            texture,
            viewport_size,
            &mut surface_textures,
        );
        if drawn.is_err() {
            // A failed frame is never sent to the GPU, so what it meant to keep holds nothing.
            self.kept_backdrops = KeptBackdrops::default();
            self.kept_layers = KeptLayers::default();
        }
        let command_buffer = drawn?;

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let used = writer.offset;
        let atlas_frame = self.sprite_atlas.begin_frame();
        let frame_resources = Cell::new(Some((writer.finish(), surface_textures, atlas_frame)));
        instance_buffer_pool.lock().settle(used);
        let block = RcBlock::new(
            move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if let Some((instance_buffer, _surface_textures, atlas_frame)) =
                    frame_resources.take()
                {
                    drop(atlas_frame);
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            },
        );
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        // Its captures own the frame resources and use the pool mutex when returning the buffer.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        Ok(command_buffer)
    }

    /// Renders the scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<BgraImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawableSize();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        // Taking a drawable would cost the window one of its few drawables,
        // so render into a texture we own.
        self.render_offscreen(scene, viewport_size)
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as a BGRA image.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<BgraImage> {
        // Headless callers do not have a Cocoa event-loop pool to release
        // autoreleased command buffers and render-pass descriptors.
        objc2::rc::autoreleasepool(|_| self.render_offscreen(scene, size))
    }

    /// Renders a scene into a new offscreen texture of `size` and reads it
    /// back, without presenting anything.
    #[cfg(any(test, feature = "headless-renderer"))]
    fn render_offscreen(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<BgraImage> {
        check_render_target_size(size)?;

        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and this descriptor creates a 2D texture.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        // Like the atlas, only Apple GPUs can create shared textures on macOS;
        // Intel Macs cannot, even with unified memory. iOS has no managed storage.
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        texture_descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = self
            .device
            .newTextureWithDescriptor(&texture_descriptor)
            .context("allocating offscreen render target")?;

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Managed textures require an explicit blit synchronize before the CPU
        // can read back the rendered data. Without this, get_bytes returns
        // stale zeros.
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .context("creating blit command encoder")?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }

        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        read_texture_to_image(&target_texture, self.opaque)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        check_render_target_size(size)?;

        objc2::rc::autoreleasepool(|_| {
            let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
                texture.width() != size.width.0 as usize
                    || texture.height() != size.height.0 as usize
            });
            if needs_new_target {
                let texture_descriptor = MTLTextureDescriptor::new();
                unsafe {
                    texture_descriptor.setWidth(size.width.0 as usize);
                    texture_descriptor.setHeight(size.height.0 as usize);
                }
                texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
                texture_descriptor
                    .setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                texture_descriptor.setStorageMode(MTLStorageMode::Private);
                self.headless_render_target = Some(
                    self.device
                        .newTextureWithDescriptor(&texture_descriptor)
                        .context("allocating headless render target")?,
                );
            }
            let target_texture = self
                .headless_render_target
                .clone()
                .context("retrieving headless render target")?;

            let command_buffer = self.render_frame(scene, &target_texture, size)?;

            // Commit without waiting, mirroring presentation to a real window where
            // the CPU doesn't block on the GPU.
            command_buffer.commit();
            Ok(command_buffer)
        })
    }

    fn draw_primitives_to_texture(
        &mut self,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.frame_time = Instant::now();
        let command_queue = self.command_queue.clone();
        let command_buffer = command_queue
            .commandBuffer()
            .context("creating command buffer")?;
        let alpha = if self.opaque { 1. } else { 0. };
        let filtered =
            filters_enabled() && (!scene.effects.is_empty() || !scene.backdrops.is_empty());
        // A backdrop near the right or bottom edge reads what the scene drew past it too, so the
        // frame is laid out larger by the overscan, which only a blur ever reads.
        let overscan = match filters_enabled() {
            true => scene.overscan,
            false => Size::default(),
        };
        let overscanned = overscan.width.0 > 0 || overscan.height.0 > 0;
        let grow = |side: DevicePixels, past: DevicePixels| {
            DevicePixels(side.0 + past.0.clamp(0, (MAX_FRAME - side.0).max(0)))
        };
        let window_size = viewport_size;
        let viewport_size = size(
            grow(viewport_size.width, overscan.width),
            grow(viewport_size.height, overscan.height),
        );
        let batches: Vec<PrimitiveBatch> = scene.batches().collect();
        self.plan_kept(scene, &batches, filtered, viewport_size)?;
        // Backdrops that blur read what the frame has drawn so far, which a drawable cannot be
        // sampled from, so a frame carrying them is drawn offscreen and blitted back at the end,
        // which leaves the overscan behind. Blurs kept from an earlier frame read nothing of this
        // one.
        let mirrored = self.kept_backdrops.blurs() || (DEPTH_PREPASS && overscanned);
        let (main_texture, main_size) = match mirrored {
            true => (
                self.filter_texture(FilterTarget::Frame, viewport_size)?,
                viewport_size,
            ),
            false => (texture.retain(), window_size),
        };
        let depth_texture = DEPTH_PREPASS
            .then(|| self.depth_texture_matching(&main_texture))
            .transpose()?;

        let mut command_encoder = new_command_encoder_for_texture(
            &command_buffer,
            &main_texture,
            depth_texture.as_deref(),
            viewport_size,
            Some(MTLClearColor {
                red: 0.,
                green: 0.,
                blue: 0.,
                alpha,
            }),
        )?;
        let depth_scale = quad_depth_scale(scene.quads.len());
        // SAFETY: Metal copies both values, which match every vertex shader's
        // `GlobalInputIndex_ViewportSize` and `GlobalInputIndex_DepthScale` arguments.
        unsafe {
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                GlobalInputIndex::ViewportSize as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&depth_scale).cast(),
                mem::size_of_val(&depth_scale),
                GlobalInputIndex::DepthScale as usize,
            );
        }

        if DEPTH_PREPASS {
            self.draw_opaque_quads(scene.quads.len(), instance_bindings, &command_encoder);
            command_encoder.setDepthStencilState(Some(&self.depth_test_state));
        }

        let mut stack: Vec<usize> = Vec::new();
        // What each open layer will be composited through: neighbours that ask for the same filter
        // share one target, so a list of separately blurred rows costs one pass, not one per row.
        let mut opened: Vec<OpenLayer> = Vec::new();
        let extent = whole_frame(viewport_size).size;
        let mut next_group = 0;
        // The depth of the kept layer whose contents the frame is passing over.
        let mut reused: Option<usize> = None;

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        // The stack of backdrops drawn last, whose upper runs were drawn ahead of their turn.
        let mut stacked: Option<Stack> = None;
        for (index, batch) in batches.iter().enumerate() {
            if let Some(stacked) = &stacked
                && stacked.batches.contains(&index)
            {
                continue;
            }
            let batch = batch.clone();
            let wanted = filtered
                .then(|| scene.filtered(scene.batch_order(&batch)))
                .flatten()
                .map(|index| scene.filter_chain(index))
                .unwrap_or_default();
            let shared = stack
                .iter()
                .zip(wanted.iter())
                .take_while(|(open, next)| open == next)
                .count();

            let mut merged = false;
            while stack.len() > shared {
                if stack.len() == shared + 1
                    && wanted.len() == stack.len()
                    && let Some(open) = stack.last_mut()
                    && let Some(held) = opened.last()
                {
                    let next = scene.effects[wanted[shared]];
                    let layer = scene.effects[*open];
                    // A neighbour shares the target only when its blur reads as far as the open
                    // layer's, since one blur runs for both. `plan_groups` merges by the same rule,
                    // so what the layer opened with already counts every neighbour in.
                    if layer.can_merge_with(&next) && held.reach == next.blur_reach(extent) {
                        *open = wanted[shared];
                        merged = true;
                        break;
                    }
                }

                let index = stack.pop().expect("the stack is not empty");
                let open = opened.pop().context("a layer is open")?;
                command_encoder = self.leave_layer(
                    &command_buffer,
                    command_encoder,
                    scene.effects[index],
                    open,
                    stack.len(),
                    &mut reused,
                    (&main_texture, main_size),
                    viewport_size,
                    depth_scale,
                )?;
            }

            for index in wanted.iter().skip(shared + usize::from(merged)) {
                if stack.len() >= LAYER_DEPTH {
                    break;
                }
                let layer = scene.effects[*index];
                let depth = stack.len();
                let group = next_group;
                next_group += 1;
                let members = self.kept_layers.group(group);
                let clip = members
                    .iter()
                    .map(|index| self.kept_layers.clip(*index))
                    .filter(|clip| !clip.is_empty())
                    .reduce(|span, clip| span.union(&clip))
                    .unwrap_or_default();
                let wiped = layer_wipe(scene, members, clip);
                if reused.is_none() {
                    if self.kept_layers.reuses(group) {
                        reused = Some(depth);
                    } else {
                        command_encoder.endEncoding();
                        let target =
                            self.filter_texture(FilterTarget::Layer(depth), viewport_size)?;
                        // Clearing the whole target writes every tile of a window-sized texture,
                        // which on a tiled GPU costs more than most layers draw. Only what the
                        // layer shows, and the margin a blur reads past it, is ever read back, so
                        // only that is wiped.
                        command_encoder = new_discarding_command_encoder(
                            &command_buffer,
                            &target,
                            viewport_size,
                        )?;
                        bind_viewport(&command_encoder, viewport_size, depth_scale);
                        self.clear_within(&command_encoder, wiped, viewport_size);
                    }
                }
                stack.push(*index);
                opened.push(OpenLayer {
                    group,
                    clip,
                    reach: layer.blur_reach(extent),
                    fade: layer.destination_clip(),
                    wiped,
                });
            }

            if reused.is_some() {
                match batch {
                    PrimitiveBatch::Quads(range) => quad_cursor += range.len() as u32,
                    PrimitiveBatch::Paths(range) => {
                        path_tile_cursor += scene.paths[range]
                            .iter()
                            .map(PaintedPath::tile_count)
                            .sum::<usize>()
                    }
                    _ => {}
                }
                continue;
            }

            // Quad shaders assign each quad its own depth.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            if DEPTH_PREPASS {
                let (znear, zfar) = if matches!(&batch, PrimitiveBatch::Quads(_)) {
                    (0.0, 1.0)
                } else {
                    let depth = quad_depth(quad_cursor, depth_scale) as f64;
                    (depth, depth)
                };
                command_encoder.setViewport(MTLViewport {
                    originX: 0.0,
                    originY: 0.0,
                    width: i32::from(viewport_size.width) as f64,
                    height: i32::from(viewport_size.height) as f64,
                    znear,
                    zfar,
                });
            }

            match batch {
                PrimitiveBatch::Shadows(range) => {
                    self.draw_shadows(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_quads(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::Shaders { shader, range } => {
                    if let Some(pipeline) = self.custom_pipeline_state(shader) {
                        self.draw_custom_shaders(
                            &pipeline,
                            range,
                            instance_bindings,
                            viewport_size,
                            depth_scale,
                            &command_encoder,
                        );
                    }
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_path_tiles(
                        tiles_start..path_tile_cursor,
                        instance_bindings,
                        &command_encoder,
                    )
                }
                PrimitiveBatch::Underlines(range) => {
                    self.draw_underlines(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::Backdrops(range) => {
                    if !filtered {
                        continue;
                    }
                    let first = range.start;
                    // A run of a stack that has to blur makes all of them blur, since each starts
                    // from the one under it, so a kept blur is only asked for outside of one.
                    let stack_here = self.kept_backdrops.take_stack(first);
                    if stack_here.is_none()
                        && let Some(kept) = self.kept_backdrops.kept(first, self.frame_time)
                    {
                        let (blurred, shown) = (
                            Blurred::new(kept.texture.clone(), kept.region, kept.level),
                            kept.shown,
                        );
                        self.draw_backdrops(
                            shown,
                            instance_bindings,
                            &blurred,
                            viewport_size,
                            &command_encoder,
                        );
                        continue;
                    }
                    // A backdrop samples the blur only within its own bounds, so the passes
                    // are scissored to the union of the batch's, grown by the kernel inside
                    // `blur_source`, rather than run over the whole frame.
                    let Some((clip, sigma)) = blurred_area(&scene.backdrops[range.clone()]) else {
                        continue;
                    };
                    if Self::scissor(clip, viewport_size, 1).is_none() {
                        continue;
                    }
                    let margin = match &stack_here {
                        Some(stacked) => ScaledPixels(stacked.blur.source_margin()),
                        None => BlurPasses::for_sigma(sigma).source_margin(),
                    };

                    command_encoder.endEncoding();
                    let root = stack
                        .iter()
                        .rposition(|index| scene.effects[*index].filter.dims());
                    let source = self.backdrop_source(
                        &command_buffer,
                        &main_texture,
                        &opened,
                        root,
                        viewport_size,
                        Some(clip.dilate(margin)),
                    )?;
                    let source = Canvas::whole(source);
                    let blurs = match &stack_here {
                        Some(stacked) => self.stacked_blur(
                            &command_buffer,
                            &source,
                            &stacked.blur,
                            stacked.clip,
                            viewport_size,
                        )?,
                        None => {
                            let Canvas { texture, origin } = self.blur_source(
                                &command_buffer,
                                &source,
                                false,
                                sigma,
                                clip,
                                whole_frame(viewport_size),
                                viewport_size,
                            )?;
                            let [width, height] =
                                [texture.width(), texture.height()].map(|side| side as u32);
                            let held = [origin[0], origin[1], width, height];
                            vec![Blurred::new(texture, held, 0)]
                        }
                    };
                    let runs = match &stack_here {
                        Some(stacked) => stacked.runs.as_slice(),
                        None => slice::from_ref(&range),
                    };
                    for (run, blurred) in runs.iter().zip(&blurs) {
                        self.kept_backdrops.record(
                            run.start,
                            self.frame_time,
                            |region, earlier| {
                                let [x, y] = blurred.place.origin.map(|at| at as u32);
                                let [left, top, width, height] = region;
                                copy_part(
                                    &self.device,
                                    &command_buffer,
                                    &blurred.texture,
                                    [left - x, top - y, width, height],
                                    earlier,
                                )
                            },
                        )?;
                    }
                    let target = match stack.len().checked_sub(1) {
                        Some(depth) => {
                            self.filter_texture(FilterTarget::Layer(depth), viewport_size)?
                        }
                        None => main_texture.clone(),
                    };
                    command_encoder = new_command_encoder_for_texture(
                        &command_buffer,
                        &target,
                        None,
                        viewport_size,
                        None,
                    )?;
                    bind_viewport(&command_encoder, viewport_size, depth_scale);
                    for (place, (run, blurred)) in runs.iter().zip(&blurs).enumerate() {
                        let shown = match &stack_here {
                            Some(stacked) => stacked.shown[place].as_slice(),
                            None => slice::from_ref(run),
                        };
                        self.draw_backdrops(
                            shown.iter().cloned(),
                            instance_bindings,
                            blurred,
                            viewport_size,
                            &command_encoder,
                        );
                    }
                    stacked = stack_here;
                }
                PrimitiveBatch::Surfaces(range) => {
                    if let Err(error) = self.draw_surfaces(
                        &scene.surfaces[range.clone()],
                        range.start,
                        instance_bindings,
                        &command_encoder,
                        surface_textures,
                    ) {
                        command_encoder.endEncoding();
                        return Err(error);
                    }
                }
                PrimitiveBatch::NativeViews(range) => {
                    self.draw_native_views(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }

        while let Some(index) = stack.pop() {
            let open = opened.pop().context("a layer is open")?;
            command_encoder = self.leave_layer(
                &command_buffer,
                command_encoder,
                scene.effects[index],
                open,
                stack.len(),
                &mut reused,
                (&main_texture, main_size),
                viewport_size,
                depth_scale,
            )?;
        }

        command_encoder.endEncoding();

        if mirrored {
            self.blit_frame(&command_buffer, &main_texture, texture)?;
        }

        self.kept_backdrops.finish();
        self.kept_layers.finish();
        self.release_targets_idle_at(self.frame_time);

        Ok(command_buffer)
    }

    /// Decides which filtered layers of the frame are drawn and which come from a kept copy, and
    /// which runs of backdrops blur and which draw from a blur an earlier frame kept.
    fn plan_kept(
        &mut self,
        scene: &Scene,
        batches: &[PrimitiveBatch],
        filtered: bool,
        viewport_size: Size<DevicePixels>,
    ) -> Result<()> {
        if self.kept_size != viewport_size {
            self.kept_backdrops = KeptBackdrops::default();
            self.kept_layers = KeptLayers::default();
            self.kept_size = viewport_size;
        }
        // With the filters off no batch may count as one that blurs.
        let batches = match filtered {
            true => batches,
            false => &[],
        };
        let visible = |bounds: Bounds<ScaledPixels>, shrink: u32| {
            Ok(Self::scissor(bounds, viewport_size, shrink).map(texels))
        };
        self.kept_layers.plan(
            scene,
            batches,
            LAYER_DEPTH,
            whole_frame(viewport_size).size,
            self.frame_time,
            |bounds| visible(bounds, 1),
            |id| self.sprite_atlas.generation(id),
        )?;
        self.kept_backdrops.plan(scene, batches, visible, |id| {
            self.sprite_atlas.generation(id)
        })
    }

    /// Ends the layer that was open at `depth` and returns the encoder its parent goes on with. A
    /// layer an earlier frame kept is composited from its copy into the encoder in hand, which is
    /// its parent's since the layer never opened, and one inside such a layer is left out.
    fn leave_layer(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        encoder: Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>,
        layer: LayerEffect,
        open: OpenLayer,
        depth: usize,
        reused: &mut Option<usize>,
        main: (&ProtocolObject<dyn MTLTexture>, Size<DevicePixels>),
        viewport_size: Size<DevicePixels>,
        depth_scale: f32,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
        let Some(kept) = *reused else {
            encoder.endEncoding();
            return self.close_layer(
                command_buffer,
                layer,
                open,
                depth,
                main,
                viewport_size,
                depth_scale,
            );
        };
        if depth > kept {
            return Ok(encoder);
        }
        *reused = None;
        let kept = self
            .kept_layers
            .kept(open.group)
            .context("the layer was not planned to be reused")?;
        let onto_size = match depth {
            0 => main.1,
            _ => viewport_size,
        };
        self.composite_layer(
            &encoder,
            (kept.texture, kept.region),
            layer,
            &open,
            viewport_size,
            onto_size,
        );
        Ok(encoder)
    }

    /// Blurs a filtered layer that has just closed, when its filter asks for a blur, and
    /// composites it as the first draw of a pass that resumes its parent. The caller carries on
    /// drawing through the encoder it returns. `depth` is the closed layer's own nesting depth.
    fn close_layer(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        layer: LayerEffect,
        open: OpenLayer,
        depth: usize,
        (main_texture, main_size): (&ProtocolObject<dyn MTLTexture>, Size<DevicePixels>),
        viewport_size: Size<DevicePixels>,
        depth_scale: f32,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
        let (onto, onto_size) = match depth.checked_sub(1) {
            Some(parent) => (
                self.filter_texture(FilterTarget::Layer(parent), viewport_size)?,
                viewport_size,
            ),
            None => (main_texture.retain(), main_size),
        };
        let resume = || {
            let encoder =
                new_command_encoder_for_texture(command_buffer, &onto, None, viewport_size, None)?;
            bind_viewport(&encoder, viewport_size, depth_scale);
            anyhow::Ok(encoder)
        };
        let shown = layer.destination_scissor_bounds(open.clip);
        if Self::scissor(shown, viewport_size, 1).is_none() {
            return resume();
        }
        let source = self.filter_texture(FilterTarget::Layer(depth), viewport_size)?;
        let blurred = match layer.filter.blurs() {
            true => {
                let source = Canvas::whole(source);
                let clip = layer.blur_bounds(open.clip);
                self.blur_source(
                    command_buffer,
                    &source,
                    true,
                    layer.filter.blur,
                    clip,
                    open.reach,
                    viewport_size,
                )?
                .texture
            }
            false => source,
        };
        self.kept_layers.record(open.group, |region| {
            copy_part(&self.device, command_buffer, &blurred, region, None)
        })?;
        let encoder = resume()?;
        let whole = texels(whole_scissor(viewport_size));
        self.composite_layer(
            &encoder,
            (&blurred, whole),
            layer,
            &open,
            viewport_size,
            onto_size,
        );
        Ok(encoder)
    }

    /// Writes transparent black over `bounds` of the encoder's target and lifts the scissor
    /// again, so the draws after it see the whole target.
    fn clear_within(
        &self,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        bounds: Bounds<ScaledPixels>,
        viewport_size: Size<DevicePixels>,
    ) {
        let Some(within) = Self::scissor(bounds, viewport_size, 1) else {
            return;
        };
        encoder.setRenderPipelineState(&self.clear_pipeline_state);
        encoder.setScissorRect(within);
        // SAFETY: `filter_vertex` builds the four strip vertices from their ids and reads no buffer.
        unsafe {
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::TriangleStrip, 0, 4);
        }
        encoder.setScissorRect(whole_scissor(viewport_size));
    }

    /// Clamps a region to the target it is drawn into, shrunk to the blur step it runs at.
    fn scissor(
        bounds: Bounds<ScaledPixels>,
        viewport_size: Size<DevicePixels>,
        shrink: u32,
    ) -> Option<MTLScissorRect> {
        let shrink = shrink as f32;
        let width = (i32::from(viewport_size.width) as f32 / shrink).ceil();
        let height = (i32::from(viewport_size.height) as f32 / shrink).ceil();
        let left = (bounds.origin.x.0 / shrink).floor().clamp(0., width);
        let top = (bounds.origin.y.0 / shrink).floor().clamp(0., height);
        let right = ((bounds.origin.x.0 + bounds.size.width.0) / shrink)
            .ceil()
            .clamp(left, width);
        let bottom = ((bounds.origin.y.0 + bounds.size.height.0) / shrink)
            .ceil()
            .clamp(top, height);
        if right <= left || bottom <= top {
            return None;
        }

        Some(MTLScissorRect {
            x: left as usize,
            y: top as usize,
            width: (right - left) as usize,
            height: (bottom - top) as usize,
        })
    }

    /// Copies the frame onto the drawable, which it covers.
    fn blit_frame(
        &self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &ProtocolObject<dyn MTLTexture>,
        onto: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<()> {
        let size = size(
            DevicePixels(onto.width() as i32),
            DevicePixels(onto.height() as i32),
        );
        let encoder = new_discarding_command_encoder(command_buffer, onto, size)?;
        encoder.setRenderPipelineState(&self.blit_pipeline_state);
        // SAFETY: The source texture matches the blit shader's slot, and Metal retains it until the
        // pass completes. `filter_vertex` builds the four strip vertices from their ids.
        unsafe {
            encoder.setFragmentTexture_atIndex(Some(frame), FilterInputIndex::Source as usize);
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::TriangleStrip, 0, 4);
        }
        encoder.endEncoding();
        Ok(())
    }

    /// Draws one pass of a blur from `source` into the texels `within` of `target`, given in texels
    /// of the target's level as left, top, width and height. What the target held is gone after it.
    fn filter_pass(
        &self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        pass: Pass,
        source: &Canvas,
        target: &Canvas,
        params: BlurParams,
        within: Option<[u32; 4]>,
    ) -> Result<()> {
        let Some([left, top, width, height]) = within else {
            return Ok(());
        };
        let size = size(
            DevicePixels(target.texture.width() as i32),
            DevicePixels(target.texture.height() as i32),
        );
        // A scissored pass leaves the rest of its target alone, and the passes after it read only
        // what the passes before them wrote. Clearing the whole target first is a full write of
        // it, which on a tiled GPU costs more than a narrow blur itself.
        let encoder = new_discarding_command_encoder(command_buffer, &target.texture, size)?;
        encoder.setRenderPipelineState(match pass {
            Pass::Gaussian => &self.gaussian_pipeline_state,
            Pass::Down => &self.pyramid_down_pipeline_state,
            Pass::Up => &self.pyramid_up_pipeline_state,
        });
        let params = params.between(pass, source, target);
        encoder.setScissorRect(MTLScissorRect {
            x: (left - target.origin[0]) as usize,
            y: (top - target.origin[1]) as usize,
            width: width as usize,
            height: height as usize,
        });
        // SAFETY: The source texture and the copied parameters match the filter shader's slots.
        // Metal retains the texture until the pass completes. `filter_vertex` builds the four strip
        // vertices from their ids and reads no buffer.
        unsafe {
            encoder.setFragmentTexture_atIndex(
                Some(&source.texture),
                FilterInputIndex::Source as usize,
            );
            encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&params).cast(),
                mem::size_of::<BlurParams>(),
                FilterInputIndex::Params as usize,
            );
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::TriangleStrip, 0, 4);
        }
        encoder.endEncoding();
        Ok(())
    }

    /// Blurs a source within `clip` and returns the canvas holding the result, at full size. A
    /// `spare` source is a layer nothing reads again, so the blur writes its result back into it
    /// rather than into a target of its own.
    fn blur_source(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        source: &Canvas,
        spare: bool,
        sigma: f32,
        clip: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Canvas> {
        match BlurPasses::for_sigma(sigma) {
            BlurPasses::Gaussian(sigma) => self.gaussian_blur(
                command_buffer,
                source,
                spare,
                sigma,
                clip,
                reach,
                viewport_size,
            ),
            BlurPasses::Pyramid(pyramid) => self.pyramid_blur(
                command_buffer,
                source,
                spare,
                pyramid,
                clip,
                reach,
                viewport_size,
            ),
        }
    }

    /// Blurs a source across into the scratch target and down into level zero, or back into a
    /// `spare` source, both at full size. The pass across covers the clip grown by the kernel,
    /// since the pass down reads that far above and below it.
    fn gaussian_blur(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        source: &Canvas,
        spare: bool,
        sigma: f32,
        clip: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Canvas> {
        let across = BlurParams::new([1., 0.], sigma, reach, 0, viewport_size);
        let down = BlurParams::new([0., 1.], sigma, reach, 0, viewport_size);
        let within = |margin: f32| {
            Self::scissor(clip.dilate(ScaledPixels(margin)), viewport_size, 1).map(texels)
        };
        let wide = within((sigma * GAUSSIAN_REACH).ceil() + 1.);
        let near = within(1.);
        let scratch = self.blur_canvas(
            FilterTarget::Scratch,
            viewport_size,
            wide.unwrap_or_default(),
        )?;
        let settled = match spare {
            true => source.clone(),
            false => self.blur_canvas(
                FilterTarget::Level(0),
                viewport_size,
                near.unwrap_or_default(),
            )?,
        };
        self.filter_pass(
            command_buffer,
            Pass::Gaussian,
            source,
            &scratch,
            across,
            wide,
        )?;
        self.filter_pass(
            command_buffer,
            Pass::Gaussian,
            &scratch,
            &settled,
            down,
            near,
        )?;
        Ok(settled)
    }

    /// Blurs a source with a [`Pyramid`]: down to the deepest level, a gaussian across and down
    /// there, and back up to full size. Returns the canvas holding the result: level zero, or a
    /// `spare` source.
    fn pyramid_blur(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        source: &Canvas,
        spare: bool,
        pyramid: Pyramid,
        clip: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Canvas> {
        let deepest = pyramid.levels;
        // A pass reads a level of its own, so each gets its own parameters, which carry how
        // much of that level it may read.
        let params = |level: usize, direction: [f32; 2], radius: f32| {
            BlurParams::new(direction, radius, reach, level, viewport_size)
        };
        // A pass leaves what lies past its scissor undefined, so each writes the clip grown by
        // everything the passes after it read.
        let within = |level: usize, margin: f32| {
            Self::scissor(clip.dilate(ScaledPixels(margin)), viewport_size, 1 << level).map(texels)
        };
        // The passes down write the most of every level but the finished one.
        let levels: Vec<Canvas> = (0..=deepest)
            .map(|level| match (level, spare) {
                (0, true) => Ok(source.clone()),
                (0, false) => self.blur_canvas(
                    FilterTarget::Level(0),
                    viewport_size,
                    within(0, pyramid.up_margin(0)).unwrap_or_default(),
                ),
                _ => self.blur_canvas(
                    FilterTarget::Level(level),
                    viewport_size,
                    within(level, pyramid.down_margin(level)).unwrap_or_default(),
                ),
            })
            .collect::<Result<_>>()?;
        let wide = within(deepest, pyramid.across_margin());
        let spread = self.blur_canvas(
            FilterTarget::Spread(deepest),
            viewport_size,
            wide.unwrap_or_default(),
        )?;

        for level in 1..=deepest {
            let from = match level {
                1 => source,
                _ => &levels[level - 1],
            };
            self.filter_pass(
                command_buffer,
                Pass::Down,
                from,
                &levels[level],
                params(level - 1, [0., 0.], 0.),
                within(level, pyramid.down_margin(level)),
            )?;
        }
        self.filter_pass(
            command_buffer,
            Pass::Gaussian,
            &levels[deepest],
            &spread,
            params(deepest, [1., 0.], pyramid.sigma),
            wide,
        )?;
        self.filter_pass(
            command_buffer,
            Pass::Gaussian,
            &spread,
            &levels[deepest],
            params(deepest, [0., 1.], pyramid.sigma),
            within(deepest, pyramid.along_margin()),
        )?;
        for level in (0..deepest).rev() {
            self.filter_pass(
                command_buffer,
                Pass::Up,
                &levels[level + 1],
                &levels[level],
                params(level + 1, [0., 0.], 0.),
                within(level, pyramid.up_margin(level)),
            )?;
        }
        Ok(levels[0].clone())
    }

    /// Halves a backdrop's source level by level for a [`StackedBlur`] and blurs the levels its
    /// runs sample. Returns the level each run samples, from the bottom run up.
    fn stacked_blur(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        source: &Canvas,
        stacked: &StackedBlur,
        clip: Bounds<ScaledPixels>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Vec<Blurred>> {
        let reach = whole_frame(viewport_size);
        let params = |level: usize, direction: [f32; 2], radius: f32| {
            BlurParams::new(direction, radius, reach, level, viewport_size)
        };
        // As in a pyramid, a pass leaves what lies past its scissor undefined, so each writes the
        // clip grown by everything the passes after it read.
        let within = |level: usize, margin: f32| {
            Self::scissor(clip.dilate(ScaledPixels(margin)), viewport_size, 1 << level).map(texels)
        };
        let mut from = source.clone();
        let mut blurs = Vec::with_capacity(stacked.runs.len());
        for level in 1..=stacked.deepest() {
            let region = within(level, stacked.down_margin(level));
            let held = region.unwrap_or_default();
            let target = self.blur_canvas(FilterTarget::Level(level), viewport_size, held)?;
            self.filter_pass(
                command_buffer,
                Pass::Down,
                &from,
                &target,
                params(level - 1, [0., 0.], 0.),
                region,
            )?;
            let sigma = stacked.gaussian(level);
            if sigma > 0. {
                let done = stacked.done_margin(level);
                let wide = within(level, done + stacked.spread(level));
                let spread = self.blur_canvas(
                    FilterTarget::Spread(level),
                    viewport_size,
                    wide.unwrap_or_default(),
                )?;
                self.filter_pass(
                    command_buffer,
                    Pass::Gaussian,
                    &target,
                    &spread,
                    params(level, [1., 0.], sigma),
                    wide,
                )?;
                self.filter_pass(
                    command_buffer,
                    Pass::Gaussian,
                    &spread,
                    &target,
                    params(level, [0., 1.], sigma),
                    within(level, done),
                )?;
            }
            if stacked.runs.iter().any(|(sampled, _)| *sampled == level) {
                blurs.push(Blurred::new(target.texture.clone(), held, level));
            }
            from = target;
        }
        Ok(blurs)
    }

    /// Draws a filtered layer back into its parent through `encoder`, clipped to the layer's bounds,
    /// and leaves the encoder open with the scissor lifted for the parent's own draws. `onto_size` is
    /// the size of the encoder's target, which is smaller than the frame when an overscanned one is
    /// drawn straight into the window. `source` comes with the pixels of the frame it stands for, as
    /// left, top, width and height.
    fn composite_layer(
        &self,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        (source, place): (&ProtocolObject<dyn MTLTexture>, [u32; 4]),
        layer: LayerEffect,
        open: &OpenLayer,
        viewport_size: Size<DevicePixels>,
        onto_size: Size<DevicePixels>,
    ) {
        let shown = layer.destination_scissor_bounds(open.clip);
        let Some(within) = Self::scissor(shown, onto_size, 1) else {
            return;
        };
        let params = mask_params(layer, open, place);
        // SAFETY: The layer texture and the copied viewport and mask parameters match the slots of
        // the mask and layer shaders. Metal retains the texture until the pass completes.
        unsafe {
            encoder.setFragmentTexture_atIndex(Some(source), FilterInputIndex::Source as usize);
            encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                FilterInputIndex::ViewportSize as usize,
            );
            encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&params).cast(),
                mem::size_of::<MaskParams>(),
                FilterInputIndex::Params as usize,
            );
        }
        let flat = match layer.filter.transforms() || layer.filter.rounds() {
            true => None,
            false => params.flat(),
        };
        #[cfg(test)]
        let flat = flat.filter(|_| !self.masks_all);
        let [left, top, width, height] = texels(within);
        let [flat, rest @ ..] = split([left, top, left + width, top + height], flat);
        let masks = match layer.filter.masks() {
            true => &self.masked_pipeline_state,
            false => &self.composite_pipeline_state,
        };
        let parts = std::iter::once((flat, &self.flat_pipeline_state))
            .chain(rest.into_iter().map(|part| (part, masks)));
        for ([left, top, right, bottom], pipeline) in parts {
            if right <= left || bottom <= top {
                continue;
            }
            encoder.setRenderPipelineState(pipeline);
            encoder.setScissorRect(MTLScissorRect {
                x: left as usize,
                y: top as usize,
                width: (right - left) as usize,
                height: (bottom - top) as usize,
            });
            // SAFETY: `filter_vertex` builds the four strip vertices from their ids and reads no
            // buffer.
            unsafe {
                encoder.drawPrimitives_vertexStart_vertexCount(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                );
            }
        }
        encoder.setScissorRect(whole_scissor(onto_size));
    }

    /// Flattens open layers in source coordinates without changing their eventual composites.
    /// `root` is the depth of the innermost open layer that dims, a backdrop root, and the
    /// flattening starts there instead of at the frame, so nothing under that layer reaches the
    /// blur.
    fn backdrop_source(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &ProtocolObject<dyn MTLTexture>,
        opened: &[OpenLayer],
        root: Option<usize>,
        viewport_size: Size<DevicePixels>,
        clip: Option<Bounds<ScaledPixels>>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        let depth = opened.len();
        if depth == 0 {
            return Ok(frame.retain());
        }
        let target = self.filter_texture(FilterTarget::Backdrop, viewport_size)?;
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(
                ScaledPixels(viewport_size.width.0 as f32),
                ScaledPixels(viewport_size.height.0 as f32),
            ),
        );
        let params = MaskParams {
            source_bounds: bounds,
            fade_bounds: bounds,
            scale: 1.,
            texture_size: [bounds.size.width.0, bounds.size.height.0],
            ..Default::default()
        };
        // Each open layer is read only where it was wiped when it opened, since the rest of its
        // target still holds whatever an earlier layer left there.
        let mut sources = Vec::with_capacity(depth + 1);
        if root.is_none() {
            sources.push((frame.retain(), clip));
        }
        sources.extend(
            (root.unwrap_or(0)..depth)
                .map(|level| {
                    let within = match clip {
                        Some(clip) => clip.intersect(&opened[level].wiped),
                        None => opened[level].wiped,
                    };
                    Ok((
                        self.filter_texture(FilterTarget::Layer(level), viewport_size)?,
                        Some(within),
                    ))
                })
                .collect::<Result<Vec<_>>>()?,
        );
        let encoder = new_command_encoder_for_texture(
            command_buffer,
            &target,
            None,
            viewport_size,
            Some(MTLClearColor {
                red: 0.,
                green: 0.,
                blue: 0.,
                alpha: 0.,
            }),
        )?;
        encoder.setRenderPipelineState(&self.composite_pipeline_state);
        // SAFETY: The viewport and mask parameters are copied from live values into the mask
        // shader's slots.
        unsafe {
            encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                FilterInputIndex::ViewportSize as usize,
            );
            encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&params).cast(),
                mem::size_of_val(&params),
                FilterInputIndex::Params as usize,
            );
        }
        for (source, within) in sources {
            let scissor = match within {
                Some(within) => match Self::scissor(within, viewport_size, 1) {
                    Some(scissor) => scissor,
                    None => continue,
                },
                None => whole_scissor(viewport_size),
            };
            encoder.setScissorRect(scissor);
            // SAFETY: The source texture matches the mask shader's slot and Metal retains it until
            // the pass completes. `filter_vertex` builds the four strip vertices from their ids.
            unsafe {
                encoder
                    .setFragmentTexture_atIndex(Some(&source), FilterInputIndex::Source as usize);
                encoder.drawPrimitives_vertexStart_vertexCount(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                );
            }
        }
        encoder.endEncoding();
        Ok(target)
    }

    /// Mixes ranges of the scene's backdrops into the encoder's target with a finished blur.
    fn draw_backdrops(
        &self,
        ranges: impl IntoIterator<Item = Range<usize>>,
        instance_bindings: &InstanceBindings,
        blurred: &Blurred,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        command_encoder.setRenderPipelineState(match blurred.place.shrink > 1. {
            true => &self.soft_backdrops_pipeline_state,
            false => &self.backdrops_pipeline_state,
        });
        // SAFETY: The bindings match the uploaded shader layouts and slots. Metal retains the
        // buffers and texture, writer.finish publishes their writes, and the viewport and the
        // blur's place are copied.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.backdrops.buffer),
                instance_bindings.backdrops.offset,
                FilterInputIndex::Backdrops as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.backdrops.buffer),
                instance_bindings.backdrops.offset,
                FilterInputIndex::Backdrops as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                FilterInputIndex::ViewportSize as usize,
            );
            command_encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&blurred.place).cast(),
                mem::size_of::<BlurPlace>(),
                FilterInputIndex::Params as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&blurred.texture),
                FilterInputIndex::Source as usize,
            );
        }
        for range in ranges.into_iter().filter(|range| !range.is_empty()) {
            // SAFETY: The range lies within the scene's backdrops, all of which were uploaded.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    range.len(),
                    range.start,
                );
            }
        }
    }

    fn depth_texture_matching(
        &mut self,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.width() == target.width()
            && depth_texture.height() == target.height()
        {
            return Ok(depth_texture.clone());
        }
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: The size is the size of an existing render target, which the device supports.
        unsafe {
            descriptor.setWidth(target.width());
            descriptor.setHeight(target.height());
        }
        descriptor.setPixelFormat(MTLPixelFormat::Depth32Float);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        // The depth buffer never leaves its render pass, so Apple GPUs can keep
        // it in tile memory without allocating any backing store.
        descriptor.setStorageMode(if self.is_apple_gpu {
            MTLStorageMode::Memoryless
        } else {
            MTLStorageMode::Private
        });
        let depth_texture = self
            .device
            .newTextureWithDescriptor(&descriptor)
            .context("allocating depth texture")?;
        self.depth_texture = Some(depth_texture.clone());
        Ok(depth_texture)
    }

    fn draw_opaque_quads(
        &self,
        quad_count: usize,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quad_count == 0 {
            return;
        }
        let quad_count_value = quad_count as u32;

        command_encoder.setRenderPipelineState(&self.opaque_quads_pipeline_state);
        command_encoder.setDepthStencilState(Some(&self.depth_write_state));
        // SAFETY: The scene's quads and the copied count match the shader layouts and slots.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&quad_count_value).cast(),
                mem::size_of_val(&quad_count_value),
                QuadInputIndex::QuadCount as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                quad_count,
                0,
            );
        }
    }

    fn draw_native_views(
        &self,
        native_views: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if native_views.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.native_views_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.native_views.buffer),
                instance_bindings.native_views.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                native_views.len(),
                native_views.start,
            );
        }
    }

    fn draw_path_tiles(
        &self,
        tiles: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if tiles.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.path_tiles_pipeline_state);
        // SAFETY: The scene's tile range and its curves and paints match the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_curves.buffer),
                instance_bindings.path_curves.offset,
                PathTileInputIndex::Curves as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                tiles.len(),
                tiles.start,
            );
        }
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.shadows_pipeline_state);
        // SAFETY: The scene's shadow range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                shadows.len(),
                shadows.start,
            );
        }
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.quads_pipeline_state);
        // SAFETY: The scene's quad range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                quads.len(),
                quads.start,
            );
        }
    }

    /// The pipeline of a custom shader, built the first time a frame draws it. `None` means it
    /// failed to build, which is logged once and leaves its instances undrawn.
    fn custom_pipeline_state(
        &mut self,
        shader: ShaderId,
    ) -> Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        if let Some(pipeline) = self.custom_pipeline_states.get(&shader) {
            return pipeline.clone();
        }
        let pipeline =
            build_custom_pipeline_state(&self.device, shader, MTLPixelFormat::BGRA8Unorm)
                .inspect_err(|error| log::error!("{error:#}"))
                .ok();
        self.custom_pipeline_states.insert(shader, pipeline.clone());
        pipeline
    }

    fn draw_custom_shaders(
        &self,
        pipeline: &ProtocolObject<dyn MTLRenderPipelineState>,
        shaders: Range<usize>,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        depth_scale: f32,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if shaders.is_empty() {
            return;
        }

        // Quads blend straight alpha on Metal, so the prelude leaves its colour unpremultiplied.
        let globals = CustomShaderGlobals {
            viewport_size: [
                i32::from(viewport_size.width) as f32,
                i32::from(viewport_size.height) as f32,
            ],
            premultiplied_alpha: 0,
            pad: 0,
        };
        let buffer = &instance_bindings.shaders;
        // naga reads the length of the instance buffer from here, though nothing it emits for
        // the prelude bounds checks against it.
        let length = buffer.buffer.length().saturating_sub(buffer.offset) as u32;

        command_encoder.setRenderPipelineState(pipeline);
        let globals_size = mem::size_of::<CustomShaderGlobals>();
        let globals_bytes = ptr::NonNull::from(&globals).cast();
        let length_size = mem::size_of::<u32>();
        let length_bytes = ptr::NonNull::from(&length).cast();
        // SAFETY: The globals and length are copied from live values, and the instance range lies
        // within the scene's shader instances at an aligned offset, all in the slots naga's MSL
        // reads. Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBytes_length_atIndex(
                globals_bytes,
                globals_size,
                gpui::MslShader::GLOBALS_BUFFER as usize,
            );
            command_encoder.setFragmentBytes_length_atIndex(
                globals_bytes,
                globals_size,
                gpui::MslShader::GLOBALS_BUFFER as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                length_bytes,
                length_size,
                gpui::MslShader::SIZES_BUFFER as usize,
            );
            command_encoder.setFragmentBytes_length_atIndex(
                length_bytes,
                length_size,
                gpui::MslShader::SIZES_BUFFER as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&buffer.buffer),
                buffer.offset,
                gpui::MslShader::INSTANCES_BUFFER as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&buffer.buffer),
                buffer.offset,
                gpui::MslShader::INSTANCES_BUFFER as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                shaders.len(),
                shaders.start,
            );
        }
        // The globals and instances took the slots of the viewport and depth scale.
        bind_viewport(command_encoder, viewport_size, depth_scale);
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.underlines_pipeline_state);
        // SAFETY: The scene's underline range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                underlines.len(),
                underlines.start,
            );
        }
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.monochrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.polychrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }

        command_encoder.setRenderPipelineState(&self.surfaces_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffers, and writer.finish publishes CPU writes before submission.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.surfaces.buffer),
                instance_bindings.surfaces.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
        }

        for (index, surface) in surfaces.iter().enumerate() {
            let image_buffer = &surface.image_buffer;
            let texture_size = size(
                DevicePixels::from(CVPixelBufferGetWidth(image_buffer) as i32),
                DevicePixels::from(CVPixelBufferGetHeight(image_buffer) as i32),
            );

            let pixel_format = CVPixelBufferGetPixelFormatType(image_buffer);
            anyhow::ensure!(
                pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                "unsupported surface pixel format: {pixel_format:#x}"
            );

            let plane_texture = |plane, format| -> Result<CFRetained<CVMetalTexture>> {
                let width = CVPixelBufferGetWidthOfPlane(image_buffer, plane);
                let height = CVPixelBufferGetHeightOfPlane(image_buffer, plane);
                let mut texture = ptr::null_mut();
                // SAFETY: The buffer has two planes matching these formats and dimensions, and the output pointer is writable.
                let status = unsafe {
                    CVMetalTextureCache::create_texture_from_image(
                        None,
                        &self.core_video_texture_cache,
                        image_buffer,
                        None,
                        format,
                        width,
                        height,
                        plane,
                        ptr::NonNull::from(&mut texture),
                    )
                };
                anyhow::ensure!(
                    status == kCVReturnSuccess,
                    "creating CoreVideo Metal texture for plane {plane}: status {status}"
                );
                let texture =
                    ptr::NonNull::new(texture).context("retrieving CoreVideo Metal texture")?;
                // SAFETY: The successful create call transfers ownership of this non-null texture.
                Ok(unsafe { CFRetained::from_raw(texture) })
            };
            let y_texture = plane_texture(0, MTLPixelFormat::R8Unorm)?;
            let cb_cr_texture = plane_texture(1, MTLPixelFormat::RG8Unorm)?;
            let y_metal_texture =
                CVMetalTextureGetTexture(&y_texture).context("retrieving luma Metal texture")?;
            let cb_cr_metal_texture = CVMetalTextureGetTexture(&cb_cr_texture)
                .context("retrieving chroma Metal texture")?;

            // SAFETY: The size is copied from a live value, and both planes match their shader texture slots.
            // The frame completion handler retains the CoreVideo wrappers until GPU reads finish.
            unsafe {
                command_encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&texture_size).cast(),
                    mem::size_of_val(&texture_size),
                    SurfaceInputIndex::TextureSize as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&y_metal_texture),
                    SurfaceInputIndex::YTexture as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&cb_cr_metal_texture),
                    SurfaceInputIndex::CbCrTexture as usize,
                );
            }
            surface_textures.extend([y_texture, cb_cr_texture]);

            // SAFETY: This draws one instance within the uploaded scene's surface range.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    1,
                    first_surface + index,
                );
            }
        }
        Ok(())
    }
}

/// Layer filters can be switched off from the environment to tell a rendering problem from a
/// compositing one.
fn filters_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GPUI_FILTERS").as_deref() != Ok("0"))
}

/// The part of a target that has to start transparent for the `group` of layers that share it: as
/// far around what they show, `clip`, as the blur reads, plus a pixel for the rounding of the
/// scissor. A layer that is moved, or that a backdrop inside it reads, may be read all over its
/// source area.
fn layer_wipe(scene: &Scene, group: &[usize], clip: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
    let (Some(first), Some(last)) = (group.first(), group.last()) else {
        return Bounds::default();
    };
    let (first, last) = (scene.effects[*first], scene.effects[*last]);
    let held = scene
        .backdrops
        .partition_point(|item| item.order < first.start);
    let read = scene.backdrops[held..]
        .first()
        .is_some_and(|item| item.order < last.end);
    let shown = match first.filter.transforms() || read {
        true => group
            .iter()
            .map(|index| scene.effects[*index].source_bounds)
            .fold(first.source_bounds, |span, bounds| span.union(&bounds)),
        false => clip,
    };
    let margin = match first.filter.blurs() {
        true => BlurPasses::for_sigma(first.filter.blur).source_margin(),
        false => ScaledPixels(0.),
    };
    shown.dilate(margin + ScaledPixels(1.))
}

/// Binds the viewport and quad depth scale the primitive shaders read at `GlobalInputIndex`. A
/// pass starts without them, and the custom shader globals and instances share their slots.
fn bind_viewport(
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    viewport_size: Size<DevicePixels>,
    depth_scale: f32,
) {
    // SAFETY: Metal copies both values, which match every vertex shader's
    // `GlobalInputIndex_ViewportSize` and `GlobalInputIndex_DepthScale` arguments.
    unsafe {
        encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(&viewport_size).cast(),
            mem::size_of_val(&viewport_size),
            GlobalInputIndex::ViewportSize as usize,
        );
        encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(&depth_scale).cast(),
            mem::size_of_val(&depth_scale),
            GlobalInputIndex::DepthScale as usize,
        );
    }
}

/// A scissor as its left, top, width and height.
fn texels(scissor: MTLScissorRect) -> [u32; 4] {
    [scissor.x, scissor.y, scissor.width, scissor.height].map(|side| side as u32)
}

/// Copies the pixels `region` of an offscreen target, given as left, top, width and height, into
/// `onto`, which has that size, or into a texture of its own. No other encoder of the command
/// buffer may be open.
fn copy_part(
    device: &ProtocolObject<dyn MTLDevice>,
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    from: &ProtocolObject<dyn MTLTexture>,
    region: [u32; 4],
    onto: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    let [left, top, width, height] = region.map(|side| side as usize);
    let copy = match onto {
        Some(copy) => copy,
        None => {
            let descriptor = MTLTextureDescriptor::new();
            descriptor.setTextureType(MTLTextureType::Type2D);
            descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
            // SAFETY: A region is kept only when both of its sides are at least one, and it is no
            // larger than the target it was cut out of.
            unsafe {
                descriptor.setWidth(width);
                descriptor.setHeight(height);
            }
            descriptor.setStorageMode(MTLStorageMode::Private);
            descriptor.setUsage(MTLTextureUsage::ShaderRead);
            device
                .newTextureWithDescriptor(&descriptor)
                .context("allocating a kept copy")?
        }
    };
    let blit = command_buffer
        .blitCommandEncoder()
        .context("creating blit command encoder")?;
    // SAFETY: Both textures share a format and have one slice and level, the region lies within the
    // target and the copy has its size. Metal retains both until the frame completes.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            from,
            0,
            0,
            MTLOrigin { x: left, y: top, z: 0 },
            MTLSize { width, height, depth: 1 },
            &copy,
            0,
            0,
            MTLOrigin { x: 0, y: 0, z: 0 },
        );
    }
    blit.endEncoding();
    Ok(copy)
}

/// A scissor over the whole target, for lifting one that was set for a single draw.
fn whole_scissor(viewport_size: Size<DevicePixels>) -> MTLScissorRect {
    MTLScissorRect {
        x: 0,
        y: 0,
        width: i32::from(viewport_size.width).max(0) as usize,
        height: i32::from(viewport_size.height).max(0) as usize,
    }
}

/// An encoder on `texture` that keeps nothing it held, for a pass that writes everything it later
/// reads.
fn new_discarding_command_encoder(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setLoadAction(MTLLoadAction::DontCare);
    color_attachment.setStoreAction(MTLStoreAction::Store);

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    command_encoder.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    Ok(command_encoder)
}

/// Starts a render pass into `texture`, with a depth attachment only when `depth_texture` is given.
/// The pass descriptor retains the textures, so they may be temporaries the caller drops before
/// the encoder ends.
fn new_command_encoder_for_texture(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    depth_texture: Option<&ProtocolObject<dyn MTLTexture>>,
    viewport_size: Size<DevicePixels>,
    clear_color: Option<MTLClearColor>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setStoreAction(MTLStoreAction::Store);
    if let Some(clear_color) = clear_color {
        color_attachment.setLoadAction(MTLLoadAction::Clear);
        color_attachment.setClearColor(clear_color);
    } else {
        color_attachment.setLoadAction(MTLLoadAction::Load);
    }

    if let Some(depth_texture) = depth_texture {
        let depth_attachment = render_pass_descriptor.depthAttachment();
        depth_attachment.setTexture(Some(depth_texture));
        depth_attachment.setLoadAction(MTLLoadAction::Clear);
        depth_attachment.setClearDepth(0.0);
        // The depth buffer is only needed within this pass.
        depth_attachment.setStoreAction(MTLStoreAction::DontCare);
    }

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    command_encoder.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    Ok(command_encoder)
}

#[cfg(any(test, feature = "headless-renderer"))]
fn read_texture_to_image(
    texture: &ProtocolObject<dyn MTLTexture>,
    opaque: bool,
) -> Result<BgraImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: width as usize,
            height: height as usize,
            depth: 1,
        },
    };
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            ptr::NonNull::from(pixels.as_mut_slice()).cast(),
            bytes_per_row,
            region,
            0,
        );
    }

    if opaque {
        BgraImage::from_bgra(width, height, pixels)
    } else {
        BgraImage::from_premultiplied_bgra(width, height, pixels)
    }
}

/// An offscreen target created the first time a frame needs it and released once it has gone
/// `IDLE_RELEASE` without use.
struct Scratch {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    used: Instant,
}

/// A texture that holds a part of the frame or of a blur level.
#[derive(Clone)]
struct Canvas {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    /// Where the texture starts, in texels of its level.
    origin: [u32; 2],
}

impl Canvas {
    /// A texture that starts where the frame does.
    fn whole(texture: Retained<ProtocolObject<dyn MTLTexture>>) -> Self {
        Self {
            texture,
            origin: [0; 2],
        }
    }
}

/// One pass of a blur.
#[derive(Clone, Copy)]
enum Pass {
    /// Blurs a level along one axis.
    Gaussian,
    /// Halves a level into the one below it.
    Down,
    /// Doubles a level into the one above it.
    Up,
}

/// One of the offscreen targets filters draw through.
#[derive(Clone, Copy)]
enum FilterTarget {
    /// The accumulated background of all open layers before a backdrop samples it.
    Backdrop,
    /// The frame itself, drawn offscreen so a backdrop can sample what lies under it.
    Frame,
    /// The target a filtered layer is drawn into, by nesting depth.
    Layer(usize),
    /// A part of one blur level, the frame's size halved as many times as its index and rounded up,
    /// so the last texel of a level can hang past the frame's edge. Level zero holds a finished
    /// blur.
    Level(usize),
    /// Where a gaussian keeps its pass across before the pass down.
    Scratch,
    /// Where the gaussian at the deepest level of a pyramid keeps its pass across, at that
    /// level's size.
    Spread(usize),
}

impl FilterTarget {
    /// How many times smaller than the frame the target is on each side.
    fn shrink(self) -> u32 {
        match self {
            Self::Level(level) | Self::Spread(level) => 1 << level,
            Self::Frame | Self::Layer(_) | Self::Scratch | Self::Backdrop => 1,
        }
    }
}

/// Offscreen targets a frame needs to blur and mask what it has drawn, all made for one
/// drawable size. Each one is allocated the first time a frame draws through it, so a frame
/// with one shallow blur pays for the targets it touches rather than for every depth and level.
#[derive(Default)]
struct FilterTargets {
    size: Size<DevicePixels>,
    frame: Option<Scratch>,
    backdrop: Option<Scratch>,
    layers: [Option<Scratch>; LAYER_DEPTH],
    levels: [Option<Scratch>; BLUR_LEVELS + 1],
    spreads: [Option<Scratch>; BLUR_LEVELS + 1],
    scratch: Option<Scratch>,
}

impl FilterTargets {
    fn slot(&mut self, target: FilterTarget) -> &mut Option<Scratch> {
        match target {
            FilterTarget::Backdrop => &mut self.backdrop,
            FilterTarget::Frame => &mut self.frame,
            FilterTarget::Layer(depth) => &mut self.layers[depth],
            FilterTarget::Level(level) => &mut self.levels[level],
            FilterTarget::Scratch => &mut self.scratch,
            FilterTarget::Spread(level) => &mut self.spreads[level],
        }
    }

    fn slots(&mut self) -> impl Iterator<Item = &mut Option<Scratch>> {
        std::iter::once(&mut self.frame)
            .chain(std::iter::once(&mut self.backdrop))
            .chain(self.layers.iter_mut())
            .chain(self.levels.iter_mut())
            .chain(self.spreads.iter_mut())
            .chain(std::iter::once(&mut self.scratch))
    }
}

/// A layer the frame is drawing, with the neighbours that merge into it.
struct OpenLayer {
    /// The layer's place among those the frame opens.
    group: usize,
    /// The area it is composited through, cut to what it holds.
    clip: Bounds<ScaledPixels>,
    /// The part of the frame its blur reads.
    reach: Bounds<ScaledPixels>,
    /// The area its edges fade in from.
    fade: Bounds<ScaledPixels>,
    /// The part of its target that was wiped when it opened, past which the target still holds
    /// whatever an earlier layer left there.
    wiped: Bounds<ScaledPixels>,
}

/// The whole frame, which a blur nothing clips reads.
fn whole_frame(viewport_size: Size<DevicePixels>) -> Bounds<ScaledPixels> {
    Bounds::new(
        point(ScaledPixels(0.), ScaledPixels(0.)),
        size(
            ScaledPixels(i32::from(viewport_size.width) as f32),
            ScaledPixels(i32::from(viewport_size.height) as f32),
        ),
    )
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BlurParams {
    pub direction: [f32; 2],
    /// The texels of the texture the pass reads that it may read, from `start` to `end`: the
    /// frame, or the part of it a clip leaves a layer, grown out to whole texels. A blur level
    /// rounds its size up, so its last texel can hang past the frame's edge.
    pub start: [f32; 2],
    pub end: [f32; 2],
    /// What takes a texel of the target, scaled to the level the pass reads, to its place in the
    /// texture it reads.
    pub offset: [f32; 2],
    pub radius: f32,
    pub pad: f32,
}

impl BlurParams {
    /// A pass along `direction` with `radius` as its standard deviation, reading `reach` of the
    /// frame from a texture halved `level` times. Past the frame's edges there is nothing to
    /// read either. A texel the reach only partly covers already holds what lies inside it, as
    /// a level is made from taps that stay inside, so it counts whole, and a reach narrower than
    /// a texel still keeps the texel it lies in.
    fn new(
        direction: [f32; 2],
        radius: f32,
        reach: Bounds<ScaledPixels>,
        level: usize,
        viewport_size: Size<DevicePixels>,
    ) -> Self {
        let shrink = (1u32 << level) as f32;
        let frame = [
            i32::from(viewport_size.width) as f32,
            i32::from(viewport_size.height) as f32,
        ];
        let start = [reach.left().0.max(0.), reach.top().0.max(0.)];
        let end = [
            reach.right().0.min(frame[0]).max(start[0]),
            reach.bottom().0.min(frame[1]).max(start[1]),
        ];
        let low = [(start[0] / shrink).floor(), (start[1] / shrink).floor()];
        Self {
            direction,
            start: low,
            end: [
                (end[0] / shrink).ceil().max(low[0] + 1.),
                (end[1] / shrink).ceil().max(low[1] + 1.),
            ],
            offset: [0.; 2],
            radius,
            pad: 0.,
        }
    }

    /// The parameters with `source` and `target` holding only parts of their levels.
    fn between(self, pass: Pass, source: &Canvas, target: &Canvas) -> Self {
        let scale = match pass {
            Pass::Gaussian => 1.,
            Pass::Down => 2.,
            Pass::Up => 0.5,
        };
        let place = |axis: usize| {
            let from = source.origin[axis] as f32;
            (from, target.origin[axis] as f32 * scale - from)
        };
        let ((x, across), (y, down)) = (place(0), place(1));
        Self {
            start: [self.start[0] - x, self.start[1] - y],
            end: [self.end[0] - x, self.end[1] - y],
            offset: [across, down],
            ..self
        }
    }
}

/// Where in the frame the texture a backdrop samples its blur from lies.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BlurPlace {
    /// Where the texture starts and how much of it holds the blur, in its texels.
    pub origin: [f32; 2],
    pub size: [f32; 2],
    /// How many pixels of the frame a texel is wide.
    pub shrink: f32,
    pub pad: f32,
}

/// A finished blur that backdrops sample.
struct Blurred {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    place: BlurPlace,
}

impl Blurred {
    /// A blur in a texture that holds the texels `region` of blur level `level`, given as left, top,
    /// width and height.
    fn new(
        texture: Retained<ProtocolObject<dyn MTLTexture>>,
        region: [u32; 4],
        level: usize,
    ) -> Self {
        let [left, top, width, height] = region.map(|side| side as f32);
        Self {
            texture,
            place: BlurPlace {
                origin: [left, top],
                size: [width, height],
                shrink: texel(level),
                pad: 0.,
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MaskParams {
    pub source_bounds: Bounds<ScaledPixels>,
    pub fade_bounds: Bounds<ScaledPixels>,
    pub transform_origin: [f32; 2],
    pub translation: [f32; 2],
    pub scale: f32,
    pub fade_top: f32,
    pub fade_bottom: f32,
    pub fade_left: f32,
    pub fade_right: f32,
    pub pad: f32,
    /// The bounds the layer is clipped to in source coordinates, rounded by `corners`.
    pub clip: Bounds<ScaledPixels>,
    /// The corner radii of `clip`. All zero leaves the layer unclipped.
    pub corners: Corners<ScaledPixels>,
    /// How far the corners of `clip` are smoothed towards a squircle.
    pub corner_smoothing: f32,
    /// How much of the layer its opacity takes away, so params left zeroed keep a layer whole.
    pub dim: f32,
    /// Where the sampled texture starts in the frame and how much of the frame it holds, in pixels.
    pub texture_origin: [f32; 2],
    pub texture_size: [f32; 2],
}

impl MaskParams {
    /// The pixels of a layer that is neither moved, scaled nor rounded which show one texel of it
    /// each, dimmed alike, as left, top, right and bottom in the frame. `None` when the layer has no
    /// such pixels.
    fn flat(&self) -> Option<[u32; 4]> {
        let edges = |bounds: Bounds<ScaledPixels>| {
            [
                bounds.left().0,
                bounds.top().0,
                bounds.right().0,
                bounds.bottom().0,
            ]
        };
        let ([left, top], [width, height]) = (self.texture_origin, self.texture_size);
        flat_part(
            [
                edges(self.source_bounds),
                [left, top, left + width, top + height],
            ],
            edges(self.fade_bounds),
            [
                self.fade_left,
                self.fade_top,
                self.fade_right,
                self.fade_bottom,
            ],
            None,
        )
    }
}

const _: () = {
    assert!(mem::size_of::<MaskParams>() == 32 * mem::size_of::<f32>());
    assert!(mem::offset_of!(MaskParams, source_bounds) == 0);
    assert!(mem::offset_of!(MaskParams, fade_bounds) == 16);
    assert!(mem::offset_of!(MaskParams, transform_origin) == 32);
    assert!(mem::offset_of!(MaskParams, translation) == 40);
    assert!(mem::offset_of!(MaskParams, scale) == 48);
    assert!(mem::offset_of!(MaskParams, fade_top) == 52);
    assert!(mem::offset_of!(MaskParams, fade_bottom) == 56);
    assert!(mem::offset_of!(MaskParams, fade_left) == 60);
    assert!(mem::offset_of!(MaskParams, fade_right) == 64);
    assert!(mem::offset_of!(MaskParams, pad) == 68);
    assert!(mem::offset_of!(MaskParams, clip) == 72);
    assert!(mem::offset_of!(MaskParams, corners) == 88);
    assert!(mem::offset_of!(MaskParams, corner_smoothing) == 104);
    assert!(mem::offset_of!(MaskParams, dim) == 108);
    assert!(mem::offset_of!(MaskParams, texture_origin) == 112);
    assert!(mem::offset_of!(MaskParams, texture_size) == 120);
};

#[repr(C)]
pub enum FilterInputIndex {
    Backdrops = 2,
    ViewportSize = 3,
    Params = 4,
    Source = 5,
}

/// The parameters of the composite of `layer` from a texture that stands for the pixels `place` of
/// the frame, given as left, top, width and height.
fn mask_params(layer: LayerEffect, open: &OpenLayer, place: [u32; 4]) -> MaskParams {
    let [left, top, width, height] = place.map(|side| side as f32);
    MaskParams {
        // An untransformed layer masks every pixel it crosses, as its scissor does.
        source_bounds: if layer.filter.transforms() {
            layer.source_bounds
        } else {
            open.clip.covered_pixels()
        },
        // Preserve the existing Metal fade clip for unscaled layers. A scaled layer must apply
        // the fade in source coordinates before the final transform.
        fade_bounds: if layer.filter.transforms() {
            layer.source_bounds
        } else {
            open.fade
        },
        transform_origin: [layer.transform_origin.x.0, layer.transform_origin.y.0],
        translation: [layer.filter.translate.x.0, layer.filter.translate.y.0],
        scale: layer.filter.scale,
        fade_top: layer.filter.fade_top,
        fade_bottom: layer.filter.fade_bottom,
        fade_left: layer.filter.fade_left,
        fade_right: layer.filter.fade_right,
        pad: 0.0,
        clip: layer.filter.clip,
        corners: layer.filter.corners,
        corner_smoothing: layer.filter.corner_smoothing,
        dim: 1. - layer.filter.opacity,
        texture_origin: [left, top],
        texture_size: [width, height],
    }
}

/// How a filter pipeline lands on what it covers.
#[derive(Clone, Copy, PartialEq)]
enum FilterBlend {
    /// Replaces the destination outright.
    Replace,
    /// Premultiplied source-over.
    Over,
    /// Dual-source `src0 + dst * (1 - src1.a)`, which mixes a backdrop into what it covers in
    /// one blend and so rounds to the 8-bit target once.
    Mix,
}

fn build_filter_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    blend: FilterBlend,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(blend != FilterBlend::Replace);
    if let Some((source, destination)) = match blend {
        FilterBlend::Replace => None,
        FilterBlend::Over => Some((MTLBlendFactor::One, MTLBlendFactor::OneMinusSourceAlpha)),
        FilterBlend::Mix => Some((MTLBlendFactor::One, MTLBlendFactor::OneMinusSource1Alpha)),
    } {
        color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
        color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
        color_attachment.setSourceRGBBlendFactor(source);
        color_attachment.setSourceAlphaBlendFactor(source);
        color_attachment.setDestinationRGBBlendFactor(destination);
        color_attachment.setDestinationAlphaBlendFactor(destination);
    }

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

fn build_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    blending: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(blending);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    if DEPTH_PREPASS {
        descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    }

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

/// The globals the custom shader prelude reads, laid out as its `GpuiShaderGlobals`.
#[repr(C)]
struct CustomShaderGlobals {
    viewport_size: [f32; 2],
    premultiplied_alpha: u32,
    pad: u32,
}

/// Translates a custom shader to MSL, compiles it and builds a pipeline that blends it the way
/// quads are blended.
fn build_custom_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    shader: ShaderId,
    pixel_format: MTLPixelFormat,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let program = gpui::shader_program(shader)
        .with_context(|| format!("custom shader {} was never registered", shader.0))?;
    let msl = program.to_msl()?;
    let library = device
        .newLibraryWithSource_options_error(
            &NSString::from_str(&msl.source),
            Some(&MTLCompileOptions::new()),
        )
        .map_err(|error| anyhow::anyhow!("custom shader `{}`: {error}", program.label))?;
    let function = |name: &str| {
        library
            .newFunctionWithName(&NSString::from_str(name))
            .with_context(|| {
                format!(
                    "custom shader `{}`: locating function {name}",
                    program.label
                )
            })
    };
    let vertex_fn = function(&msl.vertex_entry)?;
    let fragment_fn = function(&msl.fragment_entry)?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(&program.label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(true);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .map_err(|error| anyhow::anyhow!("custom shader `{}`: {error}", program.label))
}

fn build_depth_stencil_state(
    device: &ProtocolObject<dyn MTLDevice>,
    write_depth: bool,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(MTLCompareFunction::Greater);
    descriptor.setDepthWriteEnabled(write_depth);
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("creating depth stencil state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
}

struct InstanceBindings {
    backdrops: InstanceBinding,
    quads: InstanceBinding,
    shaders: InstanceBinding,
    path_tiles: InstanceBinding,
    path_curves: InstanceBinding,
    path_paints: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
    native_views: InstanceBinding,
}

fn write_instances(scene: &Scene, writer: &mut InstanceBufferWriter) -> Result<InstanceBindings> {
    let mut path_paints = Vec::with_capacity(scene.paths.len());
    let mut path_curves = Vec::new();
    let mut path_tiles = Vec::new();
    for path in &scene.paths {
        path.append_to(&mut path_paints, &mut path_curves, &mut path_tiles);
    }
    Ok(InstanceBindings {
        backdrops: writer.write(&scene.backdrops)?,
        quads: writer.write(&scene.quads)?,
        shaders: writer.write(&scene.shaders)?,
        path_tiles: writer.write(&path_tiles)?,
        path_curves: writer.write(&path_curves)?,
        path_paints: writer.write(&path_paints)?,
        shadows: writer.write(&scene.shadows)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
        native_views: writer.write_iter(scene.native_views.iter().map(|native_view| {
            SurfaceBounds {
                bounds: native_view.bounds,
                content_mask: native_view.content_mask,
            }
        }))?,
    })
}

struct InstanceBufferWriter {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Result<Self> {
        let current = pool.lock().acquire(device, unified_memory)?;
        Ok(Self {
            device: device.retain(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        })
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // SAFETY: The aligned reservation lies within this frame's exclusively owned buffer and does not overlap prior writes.
        let values = unsafe {
            let start = self
                .current
                .metal_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        // SAFETY: The disjoint source and destination hold the same number of T values, and the destination stays MaybeUninit.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory)?;
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: *written,
                });
            }
            if offset > 0 {
                current.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: offset,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

/// Vertex buffer slots bound once per render pass and shared by every
/// pipeline. Each primitive's own slots start after these.
#[repr(C)]
enum GlobalInputIndex {
    ViewportSize = 0,
    DepthScale = 1,
}

#[repr(C)]
enum ShadowInputIndex {
    Shadows = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Quads = 2,
    QuadCount = 3,
}

#[repr(C)]
enum UnderlineInputIndex {
    Underlines = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Sprites = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Surfaces = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum PathTileInputIndex {
    Tiles = 2,
    Curves = 3,
    Paints = 4,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "headless-renderer"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
    /// Frames submitted by `render_scene` whose GPU time hasn't been read yet,
    /// in submission order.
    #[cfg(feature = "bench-support")]
    pending_frames: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    #[cfg(feature = "bench-support")]
    gpu_frame_times: Vec<std::time::Duration>,
}

#[cfg(feature = "bench-support")]
impl MetalHeadlessRenderer {
    /// Reads the GPU time of each pending frame that has finished, so the
    /// pending queue doesn't keep growing across a long measurement.
    fn collect_completed_frames(&mut self) -> Result<()> {
        while let Some(command_buffer) = self.pending_frames.front() {
            match command_buffer.status() {
                MTLCommandBufferStatus::Completed => {
                    let start = command_buffer.GPUStartTime();
                    let end = command_buffer.GPUEndTime();
                    // Metal leaves GPUStartTime at 0.0 when GPU timing data is unavailable.
                    if start > 0.0 && end >= start {
                        self.gpu_frame_times
                            .push(std::time::Duration::from_secs_f64(end - start));
                    }
                }
                MTLCommandBufferStatus::Error => {
                    let error = command_buffer
                        .error()
                        .map(|error| error.to_string())
                        .unwrap_or_default();
                    self.pending_frames.pop_front();
                    anyhow::bail!("Metal command buffer failed: {error}");
                }
                _ => break,
            }
            self.pending_frames.pop_front();
        }
        Ok(())
    }
}

/// Fails unless Metal can create a render target of `size`.
#[cfg(any(test, feature = "headless-renderer"))]
fn check_render_target_size(size: Size<DevicePixels>) -> Result<()> {
    use crate::metal_atlas::MAX_TEXTURE_SIZE;

    let Size { width, height } = size;
    anyhow::ensure!(
        width.0 > 0
            && height.0 > 0
            && width <= MAX_TEXTURE_SIZE.width
            && height <= MAX_TEXTURE_SIZE.height,
        "can't render into a {width:?} by {height:?} target, the most is {MAX_TEXTURE_SIZE:?}"
    );
    Ok(())
}

#[cfg(any(test, feature = "headless-renderer"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Result<Self> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        Ok(Self {
            renderer,
            #[cfg(feature = "bench-support")]
            pending_frames: VecDeque::new(),
            #[cfg(feature = "bench-support")]
            gpu_frame_times: Vec::new(),
        })
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<BgraImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        let command_buffer = self.renderer.render_scene(scene, size)?;
        #[cfg(feature = "bench-support")]
        {
            self.pending_frames.push_back(command_buffer);
            self.collect_completed_frames()?;
        }
        #[cfg(not(feature = "bench-support"))]
        drop(command_buffer);
        Ok(())
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        for command_buffer in &self.pending_frames {
            command_buffer.waitUntilCompleted();
        }
        self.collect_completed_frames()?;
        Ok(gpui::GpuStats {
            frame_times: mem::take(&mut self.gpu_frame_times),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::Point;
    use objc2_core_foundation::{CFBoolean, CFDictionary, CFType};
    use objc2_core_video::{
        CVPixelBuffer, CVPixelBufferCreate, CVPixelBufferGetBaseAddressOfPlane,
        CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
        kCVPixelBufferMetalCompatibilityKey,
    };

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_times_each_rendered_frame_on_the_gpu() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.finish();

        let mut renderer = MetalHeadlessRenderer::new()?;
        for _ in 0..3 {
            renderer.render_scene(&scene, size(DevicePixels(32), DevicePixels(32)))?;
        }
        renderer.render_scene_to_image(&scene, size(DevicePixels(32), DevicePixels(32)))?;

        assert_eq!(renderer.take_gpu_stats()?.frame_times.len(), 3);
        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[test]
    fn render_to_image_rejects_zero_sized_layer() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        for (width, height) in [(0, 0), (0, 64), (64, 0)] {
            renderer.update_drawable_size(size(DevicePixels(width), DevicePixels(height)));
            assert!(renderer.render_to_image(&Scene::default()).is_err());
        }
        Ok(())
    }

    /// A video frame of 16 by 16 pixels whose every byte is `level`.
    pub(super) fn video_frame(level: u8) -> CFRetained<CVPixelBuffer> {
        video_frame_in(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, level)
    }

    /// `video_frame` in another pixel format with two planes.
    pub(super) fn video_frame_in(format: u32, level: u8) -> CFRetained<CVPixelBuffer> {
        // SAFETY: Both keys are immutable CoreVideo constants available on our deployment targets.
        let keys = unsafe {
            [
                kCVPixelBufferIOSurfacePropertiesKey,
                kCVPixelBufferMetalCompatibilityKey,
            ]
        };
        let attributes = CFDictionary::<_, CFType>::from_slices(
            &keys,
            &[
                &CFDictionary::<CFType, CFType>::empty(),
                CFBoolean::new(true),
            ],
        );
        let mut image_buffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    format,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            },
            kCVReturnSuccess
        );
        let image_buffer = ptr::NonNull::new(image_buffer).unwrap();
        let image_buffer = unsafe { CFRetained::from_raw(image_buffer) };
        unsafe {
            assert_eq!(
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
            for plane in 0..2 {
                let bytes = CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>();
                let length = CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                    * CVPixelBufferGetHeightOfPlane(&image_buffer, plane);
                slice::from_raw_parts_mut(bytes, length).fill(level);
            }
            assert_eq!(
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
        }
        image_buffer
    }

    #[test]
    fn render_core_video_surface() {
        let image_buffer = video_frame(128);
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.0), ScaledPixels(16.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            image_buffer: image_buffer.clone(),
        });
        drop(image_buffer);
        scene.finish();

        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))
            .unwrap();
        for [blue, green, red, alpha] in image.pixels() {
            assert!(red.abs_diff(128) <= 2);
            assert!(green.abs_diff(128) <= 2);
            assert!(blue.abs_diff(128) <= 2);
            assert_eq!(*alpha, 255);
        }

        let descriptor = MTLTextureDescriptor::new();
        unsafe {
            descriptor.setWidth(16);
            descriptor.setHeight(16);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
        descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap();
        let command_buffer = renderer
            .render_frame(
                &scene,
                &target_texture,
                size(DevicePixels(16), DevicePixels(16)),
            )
            .unwrap();
        if !uses_shared_storage {
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }
        drop(scene);
        let opaque = renderer.opaque;
        drop(renderer);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        assert_eq!(
            command_buffer.status(),
            MTLCommandBufferStatus::Completed,
            "Metal failed to render after dropping the scene and renderer: {:?}",
            command_buffer.error(),
        );
        assert_eq!(
            read_texture_to_image(&target_texture, opaque).unwrap(),
            image
        );
    }
}

#[cfg(test)]
#[path = "../../gpui/src/backdrop_test_fixture.rs"]
mod render_fixture;

#[cfg(test)]
#[path = "filter_tests.rs"]
mod filter_tests;

#[cfg(test)]
#[test]
fn render_fixture_cases() -> anyhow::Result<()> {
    use gpui::PlatformHeadlessRenderer as _;
    let mut renderer = MetalHeadlessRenderer::new()?;
    render_fixture::run("", &[], |scene, size| {
        let first = renderer.render_scene_to_image(scene, size)?;
        // The second frame keeps its blurs and the third draws from them.
        renderer.render_scene_to_image(scene, size)?;
        let kept = renderer.render_scene_to_image(scene, size)?;
        anyhow::ensure!(first == kept, "a frame drawn from kept blurs differs");
        Ok(kept)
    })
}
