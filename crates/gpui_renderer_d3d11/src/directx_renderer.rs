use std::{
    ops::Range,
    rc::Rc,
    slice,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use gpui::frame_cache::flat::{flat_part, split};
use gpui::frame_cache::kept_backdrops::{KeptBackdrops, KeptBlur, blurred_area};
use gpui::frame_cache::kept_layers::{KeptLayer, KeptLayers};
use gpui::frame_cache::stacks::{Shown, Stack, StackedBlur};
use gpui::*;
use gpui_util::ResultExt;
use gpui_util::collections::FxHashMap;
use smallvec::SmallVec;
#[cfg(any(test, feature = "headless-renderer"))]
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_USAGE_STAGING,
};
#[cfg(debug_assertions)]
use windows::Win32::Graphics::Direct3D11::{D3D11_RLDO_DETAIL, ID3D11Debug};
use windows::{
    Win32::{
        Foundation::{HWND, RECT},
        Graphics::{
            Direct3D::*,
            Direct3D11::*,
            DirectComposition::*,
            Dxgi::{Common::*, *},
        },
    },
    core::{HSTRING, Interface},
};

use crate::FontRenderingParams;
use crate::directx_atlas::DirectXAtlas;
use crate::directx_devices::{DirectXDevices, try_to_recover_from_device_lost};
use crate::directx_renderer::shader_resources::{ShaderModule, ShaderStage, shader_bytes};

const RENDER_TARGET_FORMAT: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;
/// How deeply filtered layers can nest before the innermost ones stop being filtered. Each depth
/// keeps one offscreen target, made the first time a frame nests that deep.
const LAYER_DEPTH: usize = 8;
/// How long an offscreen target may go unused before its memory is given back. A frame with a
/// blur or layer on screen touches its targets every time, so only targets that nothing on
/// screen draws through are released.
const IDLE_RELEASE: Duration = Duration::from_secs(2);
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;

/// Where a renderer's frames go.
#[derive(Clone, Copy)]
enum RenderTargetKind {
    /// A swap chain presented to a window, through DirectComposition unless
    /// `disable_direct_composition` is set. An `opaque` one ignores alpha, which lets Windows show
    /// it on the screen without composing it with the windows below first.
    Window {
        hwnd: HWND,
        disable_direct_composition: bool,
        opaque: bool,
    },
    /// A texture that is read back or discarded, never presented.
    #[cfg(any(test, feature = "headless-renderer"))]
    Offscreen,
}

impl RenderTargetKind {
    fn uses_direct_composition(&self) -> bool {
        matches!(
            self,
            RenderTargetKind::Window {
                disable_direct_composition: false,
                ..
            }
        )
    }
}

/// Renders GPUI scenes into a window using Direct3D 11.
pub struct D3D11Renderer {
    target: RenderTargetKind,
    atlas: Rc<DirectXAtlas>,
    resources: Option<DirectXResources>,
    globals: DirectXGlobalElements,
    pipelines: DirectXRenderPipelines,
    direct_composition: Option<DirectComposition>,
    font_rendering_params: FontRenderingParams,
    invalidate_devices: Arc<AtomicBool>,

    width: u32,
    height: u32,

    /// Whether we want to skip drwaing due to device lost events.
    ///
    /// In that case we want to discard the first frame that we draw as we got reset in the middle of a frame
    /// meaning we lost all the allocated gpu textures and scene resources.
    skip_draws: bool,

    /// Whether the window still shows the swap chain before the current one, which is handed over
    /// with the first frame it holds, however many frames fail until then.
    unattached: bool,

    /// When the frame being drawn started, which stamps every offscreen target it touches.
    frame_time: Instant,
    /// Declared last because dropping it flushes the context, which has to happen
    /// after the fields above release their resources.
    devices: Option<DirectXRendererDevices>,
}

/// Direct3D objects
pub(crate) struct DirectXRendererDevices {
    pub(crate) adapter: IDXGIAdapter1,
    pub(crate) dxgi_factory: IDXGIFactory6,
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
    device_context1: Option<ID3D11DeviceContext1>,
    dxgi_device: Option<IDXGIDevice>,
    annotation: Option<ID3DUserDefinedAnnotation>,
}

struct DirectXResources {
    // Direct3D rendering objects
    /// `None` for offscreen renderers, which draw into a plain texture.
    swap_chain: Option<IDXGISwapChain1>,
    render_target: Option<ID3D11Texture2D>,
    render_target_view: Option<ID3D11RenderTargetView>,
    depth_stencil_texture: Option<ID3D11Texture2D>,
    depth_stencil_view: Option<ID3D11DepthStencilView>,

    // Offscreen targets the frame blurs and masks through
    filters: FilterTargets,
    /// The blurs under backdrops kept from the frames before.
    backdrops: KeptBackdrops<ID3D11Texture2D>,
    /// The blurred layers kept from the frames before.
    layers: KeptLayers<ID3D11Texture2D>,

    // Cached viewport
    viewport: D3D11_VIEWPORT,
}

/// A texture the renderer can both draw into and sample from.
#[derive(Clone)]
struct RenderTexture {
    texture: ID3D11Texture2D,
    view: Option<ID3D11RenderTargetView>,
    source: Option<ID3D11ShaderResourceView>,
}

/// An offscreen target created the first time a frame needs it and released once it has gone
/// `IDLE_RELEASE` without use.
struct Scratch {
    texture: RenderTexture,
    used: Instant,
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
    /// One blur level, the frame's size halved as many times as its index and rounded up, so the
    /// last texel of a level can hang past the frame's edge. Level zero holds a finished blur.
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

/// Offscreen targets a frame needs to blur and mask what it has drawn, all made for one swap
/// chain size. Each one is allocated the first time a frame draws through it, so a frame with
/// one shallow blur pays for the targets it touches rather than for every depth and level.
struct FilterTargets {
    width: u32,
    height: u32,
    frame: Option<Scratch>,
    backdrop: Option<Scratch>,
    layers: [Option<Scratch>; LAYER_DEPTH],
    levels: [Option<Scratch>; BLUR_LEVELS + 1],
    spreads: [Option<Scratch>; BLUR_LEVELS + 1],
    scratch: Option<Scratch>,
}

impl FilterTargets {
    fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            frame: None,
            backdrop: None,
            layers: std::array::from_fn(|_| None),
            levels: std::array::from_fn(|_| None),
            spreads: std::array::from_fn(|_| None),
            scratch: None,
        }
    }

    fn slot(&mut self, target: FilterTarget) -> &mut Option<Scratch> {
        match target {
            FilterTarget::Backdrop => &mut self.backdrop,
            FilterTarget::Frame => &mut self.frame,
            FilterTarget::Layer(depth) => &mut self.layers[depth.min(LAYER_DEPTH - 1)],
            FilterTarget::Level(level) => &mut self.levels[level],
            FilterTarget::Scratch => &mut self.scratch,
            FilterTarget::Spread(level) => &mut self.spreads[level],
        }
    }

    /// A target this frame has already drawn through, which every target but the one being
    /// opened is by the time it is read.
    fn get(&self, target: FilterTarget) -> Result<&RenderTexture> {
        let slot = match target {
            FilterTarget::Backdrop => &self.backdrop,
            FilterTarget::Frame => &self.frame,
            FilterTarget::Layer(depth) => &self.layers[depth.min(LAYER_DEPTH - 1)],
            FilterTarget::Level(level) => &self.levels[level],
            FilterTarget::Scratch => &self.scratch,
            FilterTarget::Spread(level) => &self.spreads[level],
        };
        slot.as_ref()
            .map(|scratch| &scratch.texture)
            .context("missing filter target")
    }

    /// The target, created at the swap chain's size (shrunk for a blur level) if no frame has
    /// drawn through it since it was last released, and marked as used by the frame at `now`.
    fn touch(
        &mut self,
        device: &ID3D11Device,
        target: FilterTarget,
        now: Instant,
    ) -> Result<RenderTexture> {
        let shrink = target.shrink();
        let (width, height) = (self.width.div_ceil(shrink), self.height.div_ceil(shrink));
        let slot = self.slot(target);
        if slot.is_none() {
            *slot = Some(Scratch {
                texture: create_render_texture(device, width, height)?,
                used: now,
            });
        }
        let scratch = slot.as_mut().context("missing filter target")?;
        scratch.used = now;
        Ok(scratch.texture.clone())
    }

    /// Drops every target no frame has drawn through within `IDLE_RELEASE` of `now`.
    fn release_idle(&mut self, now: Instant) {
        let slots = std::iter::once(&mut self.frame)
            .chain(std::iter::once(&mut self.backdrop))
            .chain(self.layers.iter_mut())
            .chain(self.levels.iter_mut())
            .chain(self.spreads.iter_mut())
            .chain(std::iter::once(&mut self.scratch));
        for slot in slots {
            if slot
                .as_ref()
                .is_some_and(|scratch| now.duration_since(scratch.used) >= IDLE_RELEASE)
            {
                *slot = None;
            }
        }
    }
}

/// The area an open layer is composited through and the part of the frame its blur reads.
/// Neighbours merged into one composite share both.
#[derive(Clone, Copy)]
struct Span {
    /// What the layers show within `fade`.
    clip: Bounds<ScaledPixels>,
    reach: Bounds<ScaledPixels>,
    /// The bounds the layers' edges fade along, which hold however little the layers show.
    fade: Bounds<ScaledPixels>,
}

/// A filtered layer whose contents the frame is drawing, or passing over since a copy of its
/// result is kept.
struct OpenLayer {
    /// The place of its group among those the frame opens.
    group: usize,
    span: Span,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct FilterParams {
    source_bounds: Bounds<ScaledPixels>,
    fade_bounds: Bounds<ScaledPixels>,
    direction: [f32; 2],
    transform_origin: [f32; 2],
    radius: f32,
    scale: f32,
    fade_top: f32,
    fade_bottom: f32,
    fade_left: f32,
    fade_right: f32,
    translation: [f32; 2],
    /// The texel of the texture a blur pass reads where the part it may read ends: the frame's
    /// far corner, or a clip that cuts the layer short of it. A blur level rounds its size up,
    /// so its last texel can hang past the frame's edge.
    end: [f32; 2],
    /// The bounds a layer is clipped to in source coordinates, rounded by `corners`.
    clip: Bounds<ScaledPixels>,
    /// The corner radii of `clip`. All zero leaves the layer unclipped.
    corners: Corners<ScaledPixels>,
    /// How far the corners of `clip` are smoothed towards a squircle.
    corner_smoothing: f32,
    /// The texel of the texture a blur pass reads where the part it may read starts, as `end`
    /// ends it.
    start: [f32; 2],
    /// How much of a layer its opacity takes away, so params left zeroed keep a layer whole.
    dim: f32,
}

const _: () = {
    assert!(std::mem::size_of::<FilterParams>() == 34 * std::mem::size_of::<f32>());
    assert!(std::mem::offset_of!(FilterParams, source_bounds) == 0);
    assert!(std::mem::offset_of!(FilterParams, fade_bounds) == 16);
    assert!(std::mem::offset_of!(FilterParams, direction) == 32);
    assert!(std::mem::offset_of!(FilterParams, transform_origin) == 40);
    assert!(std::mem::offset_of!(FilterParams, radius) == 48);
    assert!(std::mem::offset_of!(FilterParams, scale) == 52);
    assert!(std::mem::offset_of!(FilterParams, fade_top) == 56);
    assert!(std::mem::offset_of!(FilterParams, fade_bottom) == 60);
    assert!(std::mem::offset_of!(FilterParams, fade_left) == 64);
    assert!(std::mem::offset_of!(FilterParams, fade_right) == 68);
    assert!(std::mem::offset_of!(FilterParams, translation) == 72);
    assert!(std::mem::offset_of!(FilterParams, end) == 80);
    assert!(std::mem::offset_of!(FilterParams, clip) == 88);
    assert!(std::mem::offset_of!(FilterParams, corners) == 104);
    assert!(std::mem::offset_of!(FilterParams, corner_smoothing) == 120);
    assert!(std::mem::offset_of!(FilterParams, start) == 124);
    assert!(std::mem::offset_of!(FilterParams, dim) == 132);
};

#[derive(Clone, Copy)]
enum Pass {
    Gaussian,
    PyramidDown,
    PyramidUp,
}

struct DirectXRenderPipelines {
    backdrop_pipeline: PipelineState<Backdrop>,
    /// Draws the instances of `backdrop_pipeline` over a level of a [`StackedBlur`].
    soft_backdrops: Shading,
    gaussian_pipeline: PipelineState<FilterParams>,
    pyramid_down_pipeline: PipelineState<FilterParams>,
    pyramid_up_pipeline: PipelineState<FilterParams>,
    blit_pipeline: PipelineState<FilterParams>,
    composite_pipeline: PipelineState<FilterParams>,
    mask_pipeline: PipelineState<FilterParams>,
    /// Draws the pixels of a composite that show one texel of the layer each.
    flat_layers: Shading,
    /// Draws every pixel of a composite through the mask, so tests can compare flat ones.
    #[cfg(test)]
    masked: bool,
    shadow_pipeline: PipelineState<Shadow>,
    quad_pipeline: PipelineState<Quad>,
    opaque_quad_pipeline: OpaqueQuadPipeline,
    path_tile_pipeline: PipelineState<PathTile>,
    path_curves: StructuredBuffer<PathCurve>,
    path_paints: StructuredBuffer<PathPaint>,
    underline_pipeline: PipelineState<Underline>,
    mono_sprites: PipelineState<MonochromeSprite>,
    subpixel_sprites: PipelineState<SubpixelSprite>,
    subpixel_sprites_layered: Shading,
    poly_sprites: PipelineState<PolychromeSprite>,
    custom_shaders: CustomShaders,
}

struct DirectXGlobalElements {
    rasterizer: ID3D11RasterizerState,
    global_params_buffer: Option<ID3D11Buffer>,
    batch_params_buffer: Option<ID3D11Buffer>,
    sampler: Option<ID3D11SamplerState>,
    /// Clamps to the edge, for filter and compositing passes. A blur tap past the bottom of a
    /// target would otherwise wrap to its top, and the transparent rows it reads there show the
    /// desktop through an edge the blurred element touches.
    filter_sampler: Option<ID3D11SamplerState>,
}

struct Annotation<'a>(&'a ID3DUserDefinedAnnotation);

impl<'a> Annotation<'a> {
    fn new(annotation: &'a ID3DUserDefinedAnnotation, label: HSTRING) -> Self {
        unsafe { annotation.BeginEvent(&label) };
        Self(annotation)
    }
}

impl Drop for Annotation<'_> {
    fn drop(&mut self) {
        unsafe { self.0.EndEvent() };
    }
}

struct DirectComposition {
    comp_device: IDCompositionDevice,
    comp_target: IDCompositionTarget,
    comp_visual: IDCompositionVisual,
}

impl DirectXRendererDevices {
    pub(crate) fn new(
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
    ) -> Result<Self> {
        let DirectXDevices {
            adapter,
            dxgi_factory,
            device,
            device_context,
        } = directx_devices;
        let dxgi_device = if disable_direct_composition {
            None
        } else {
            Some(device.cast().context("Creating DXGI device")?)
        };
        let annotation = device_context.cast().ok();
        let device_context1 = device_context.cast().ok();

        Ok(Self {
            adapter: adapter.clone(),
            dxgi_factory: dxgi_factory.clone(),
            device: device.clone(),
            device_context: device_context.clone(),
            device_context1,
            dxgi_device,
            annotation,
        })
    }
}

impl Drop for DirectXRendererDevices {
    /// Lets D3D11 destroy the renderer's resources. The context keeps whatever it
    /// has bound alive, and only destroys released objects at the next flush or
    /// present, which may never come if no other window draws.
    fn drop(&mut self) {
        // SAFETY: the immediate context is still alive and each renderer binds
        // its own pipeline state before drawing on this shared context.
        unsafe {
            self.device_context.ClearState();
            self.device_context.Flush();
        }
    }
}

impl D3D11Renderer {
    pub(crate) fn new(
        hwnd: HWND,
        directx_devices: &DirectXDevices,
        disable_direct_composition: bool,
        font_rendering_params: FontRenderingParams,
        invalidate_devices: Arc<AtomicBool>,
    ) -> Result<Self> {
        if disable_direct_composition {
            log::info!("Direct Composition is disabled.");
        }
        Self::with_target(
            RenderTargetKind::Window {
                hwnd,
                disable_direct_composition,
                opaque: true,
            },
            directx_devices,
            font_rendering_params,
            invalidate_devices,
        )
    }

    /// Creates a renderer that draws into an offscreen texture instead of a window.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn new_offscreen(
        directx_devices: &DirectXDevices,
        font_rendering_params: FontRenderingParams,
    ) -> Result<Self> {
        Self::with_target(
            RenderTargetKind::Offscreen,
            directx_devices,
            font_rendering_params,
            Arc::new(AtomicBool::new(false)),
        )
    }

    fn with_target(
        target: RenderTargetKind,
        directx_devices: &DirectXDevices,
        font_rendering_params: FontRenderingParams,
        invalidate_devices: Arc<AtomicBool>,
    ) -> Result<Self> {
        let devices =
            DirectXRendererDevices::new(directx_devices, !target.uses_direct_composition())
                .context("Creating DirectX devices")?;
        let atlas = Rc::new(DirectXAtlas::new(&devices.device, &devices.device_context));

        let resources =
            DirectXResources::new(&devices, 1, 1, target).context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectX global elements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectX render pipelines")?;
        let direct_composition = create_direct_composition(&devices, &resources, target)?;

        Ok(Self {
            target,
            atlas,
            devices: Some(devices),
            resources: Some(resources),
            globals,
            pipelines,
            direct_composition,
            font_rendering_params,
            invalidate_devices,
            width: 1,
            height: 1,
            skip_draws: false,
            unattached: false,
            frame_time: Instant::now(),
        })
    }

    /// Returns the atlas used to store sprites for this renderer.
    pub fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.atlas.clone()
    }

    #[cfg(feature = "bench-support")]
    pub(crate) fn device_context(&self) -> &ID3D11DeviceContext {
        &self
            .devices
            .as_ref()
            .expect("offscreen renderers keep their devices")
            .device_context
    }

    /// Submits recorded commands to the GPU without waiting for them.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn flush(&self) {
        if let Some(devices) = &self.devices {
            unsafe { devices.device_context.Flush() };
        }
    }

    /// Fails if the device was removed, which offscreen renderers don't recover from.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn check_device(&self) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe { devices.device.GetDeviceRemovedReason() }
            .context("DirectX device was lost during headless rendering")
    }

    #[cfg(test)]
    pub(crate) fn render_target(&self) -> Option<ID3D11Texture2D> {
        self.resources.as_ref()?.render_target.clone()
    }

    fn pre_draw(&self, clear_color: &[f32; 4], depth_scale: f32) -> Result<()> {
        let resources = self.resources.as_ref().expect("resources missing");
        let device_context = &self
            .devices
            .as_ref()
            .expect("devices missing")
            .device_context;
        let FontRenderingParams {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
            is_bgr,
        } = self.font_rendering_params;
        update_buffer(
            device_context,
            self.globals.global_params_buffer.as_ref().unwrap(),
            &[GlobalParams {
                gamma_ratios,
                viewport_size: [resources.viewport.Width, resources.viewport.Height],
                grayscale_enhanced_contrast,
                subpixel_enhanced_contrast,
                is_bgr: is_bgr as u32,
                depth_scale,
                _pad: [0; 2],
            }],
        )?;
        unsafe {
            device_context.ClearRenderTargetView(
                resources
                    .render_target_view
                    .as_ref()
                    .context("missing render target view")?,
                clear_color,
            );
            if DEPTH_PREPASS {
                device_context.ClearDepthStencilView(
                    resources
                        .depth_stencil_view
                        .as_ref()
                        .context("missing depth stencil view")?,
                    D3D11_CLEAR_DEPTH.0,
                    0.0,
                    0,
                );
            }
            device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
            device_context.RSSetState(&self.globals.rasterizer);
            device_context.RSSetViewports(Some(slice::from_ref(&resources.viewport)));
            device_context
                .VSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
            device_context
                .VSSetConstantBuffers(1, Some(slice::from_ref(&self.globals.batch_params_buffer)));
            device_context
                .PSSetConstantBuffers(0, Some(slice::from_ref(&self.globals.global_params_buffer)));
            device_context
                .PSSetConstantBuffers(1, Some(slice::from_ref(&self.globals.batch_params_buffer)));
        }
        // The rasterizer clips to the scissor rect, which starts every frame empty.
        self.reset_scissor()?;

        Ok(())
    }

    fn discard_depth_buffer(&self) -> Option<()> {
        let context1 = self.devices.as_ref()?.device_context1.as_ref()?;
        let depth_stencil_view = self.resources.as_ref()?.depth_stencil_view.as_ref()?;
        unsafe { context1.DiscardView(depth_stencil_view) };
        Some(())
    }

    #[inline]
    /// The handles a filter pass needs, cloned so the pipelines can be borrowed alongside them.
    fn pipeline_handles(
        &self,
    ) -> Result<(
        ID3D11Device,
        ID3D11DeviceContext,
        ID3D11SamplerState,
        ID3D11Buffer,
    )> {
        let devices = self.devices.as_ref().context("devices missing")?;

        Ok((
            devices.device.clone(),
            devices.device_context.clone(),
            self.globals
                .filter_sampler
                .as_ref()
                .context("missing filter sampler")?
                .clone(),
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("missing batch params")?
                .clone(),
        ))
    }

    /// Points the pipeline at one of the offscreen targets, or at the frame when `depth` is none.
    fn open_target(&self, depth: Option<usize>) -> Result<()> {
        let resources = self.resources.as_ref().context("resources missing")?;
        let devices = self.devices.as_ref().context("devices missing")?;
        let view = match depth {
            Some(depth) => &resources.filters.get(FilterTarget::Layer(depth))?.view,
            None => &resources.filters.get(FilterTarget::Frame)?.view,
        };
        unsafe {
            devices
                .device_context
                .OMSetRenderTargets(Some(slice::from_ref(view)), None);
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&resources.viewport)));
        }
        self.reset_scissor()?;

        Ok(())
    }

    /// Points the pipeline back at what the batch in hand is drawing into: the innermost open
    /// layer, or the frame when none is open. Anything that binds a target of its own has to come
    /// back through here, or the primitives after it land in the window while the rest of the
    /// frame is still being assembled somewhere else.
    fn resume_target(&self, stack: &[usize], mirrored: bool) -> Result<()> {
        match stack.len().checked_sub(1) {
            Some(depth) => self.open_target(Some(depth)),
            None => self.restore_frame(mirrored),
        }
    }

    /// Clears one of the offscreen layer targets, creating it if it was released, and points the
    /// pipeline at it.
    fn open_layer(&mut self, depth: usize) -> Result<()> {
        let target = self.filter_target(FilterTarget::Layer(depth))?;
        let devices = self.devices.as_ref().context("devices missing")?;
        let view = target.view.as_ref().context("missing layer target")?;
        unsafe {
            devices
                .device_context
                .ClearRenderTargetView(view, &[0.0f32; 4]);
        }

        self.open_target(Some(depth))
    }

    /// Draws a filtered layer back into its parent, clipped to the layer's bounds.
    fn close_layer(
        &mut self,
        stack: &[usize],
        layer: LayerEffect,
        open: OpenLayer,
        mirrored: bool,
    ) -> Result<()> {
        let depth = stack.len();
        let OpenLayer {
            group,
            span: Span { clip, reach, fade },
        } = open;
        let Some(within) = self.scissor(layer.destination_scissor_bounds(clip), 1)? else {
            return self.resume_target(stack, mirrored);
        };
        let source = {
            let resources = self.resources.as_ref().context("resources missing")?;
            resources
                .filters
                .get(FilterTarget::Layer(depth))?
                .source
                .clone()
        };
        let blurred = match layer.filter.blurs() {
            true => self.blur_source(
                source,
                Some(depth),
                layer.filter.blur,
                Some(layer.blur_bounds(clip)),
                Some(reach),
            )?,
            false => source,
        };
        self.keep_layer(group, depth)?;
        self.resume_target(stack, mirrored)?;
        self.composite_layer(blurred, layer, clip, fade, within)
    }

    /// Draws a layer's result from `blurred` into the target in hand, within the pixels `within`.
    fn composite_layer(
        &mut self,
        blurred: Option<ID3D11ShaderResourceView>,
        layer: LayerEffect,
        clip: Bounds<ScaledPixels>,
        fade: Bounds<ScaledPixels>,
        within: [u32; 4],
    ) -> Result<()> {
        let (device, device_context, sampler, batch_params) = self.pipeline_handles()?;
        let params = [FilterParams {
            // An untransformed layer masks every pixel it crosses, as its scissor does.
            source_bounds: if layer.filter.transforms() {
                layer.source_bounds
            } else {
                clip.covered_pixels()
            },
            // Preserve the existing DirectX fade clip for unscaled layers. A scaled layer applies
            // the fade in source coordinates before the final transform.
            fade_bounds: if layer.filter.transforms() {
                layer.source_bounds
            } else {
                fade
            },
            transform_origin: [layer.transform_origin.x.0, layer.transform_origin.y.0],
            translation: [layer.filter.translate.x.0, layer.filter.translate.y.0],
            scale: layer.filter.scale,
            fade_top: layer.filter.fade_top,
            fade_bottom: layer.filter.fade_bottom,
            fade_left: layer.filter.fade_left,
            fade_right: layer.filter.fade_right,
            clip: layer.filter.clip,
            corners: layer.filter.corners,
            corner_smoothing: layer.filter.corner_smoothing,
            dim: 1. - layer.filter.opacity,
            ..Default::default()
        }];

        let flat = self.flat_part(layer, &params[0])?;
        let [left, top, width, height] = within;
        let [flat, rest @ ..] = split([left, top, left + width, top + height], flat);
        let pipeline = match layer.filter.masks() {
            true => &mut self.pipelines.mask_pipeline,
            false => &mut self.pipelines.composite_pipeline,
        };
        pipeline.update_buffer(&device, &device_context, &params)?;
        let pipeline = match layer.filter.masks() {
            true => &self.pipelines.mask_pipeline,
            false => &self.pipelines.composite_pipeline,
        };
        let parts = std::iter::once((flat, Some(&self.pipelines.flat_layers)))
            .chain(rest.into_iter().map(|part| (part, None)));
        for ([left, top, right, bottom], shading) in parts {
            if right <= left || bottom <= top {
                continue;
            }
            self.set_scissor([left, top, right - left, bottom - top]);
            pipeline.draw_range_with_texture(
                &device_context,
                shading,
                slice::from_ref(&blurred),
                &batch_params,
                slice::from_ref(&Some(sampler.clone())),
                0,
                1,
            )?;
        }
        self.reset_scissor()?;

        Ok(())
    }

    /// The pixels of a layer's composite that show one texel of the layer each, dimmed alike, as
    /// left, top, right and bottom in the frame. `None` when the layer has no such pixels.
    fn flat_part(&self, layer: LayerEffect, params: &FilterParams) -> Result<Option<[u32; 4]>> {
        #[cfg(test)]
        if self.pipelines.masked {
            return Ok(None);
        }
        if layer.filter.transforms() || layer.filter.rounds() {
            return Ok(None);
        }
        let viewport = self
            .resources
            .as_ref()
            .context("resources missing")?
            .viewport;
        let edges = |bounds: Bounds<ScaledPixels>| {
            [
                bounds.left().0,
                bounds.top().0,
                bounds.right().0,
                bounds.bottom().0,
            ]
        };
        Ok(flat_part(
            [
                edges(params.source_bounds),
                [0., 0., viewport.Width, viewport.Height],
            ],
            edges(params.fade_bounds),
            [
                params.fade_left,
                params.fade_top,
                params.fade_right,
                params.fade_bottom,
            ],
            None,
        ))
    }

    /// Blurs a source and returns the target holding the result, at full size. A source that is
    /// the layer at depth `spare` is read by nothing else, so the blur writes its result back
    /// into it rather than into a full-size target of its own.
    fn blur_source(
        &mut self,
        source: Option<ID3D11ShaderResourceView>,
        spare: Option<usize>,
        sigma: f32,
        clip: Option<Bounds<ScaledPixels>>,
        reach: Option<Bounds<ScaledPixels>>,
    ) -> Result<Option<ID3D11ShaderResourceView>> {
        match BlurPasses::for_sigma(sigma) {
            BlurPasses::Gaussian(sigma) => self.gaussian_blur(source, spare, sigma, clip, reach),
            BlurPasses::Pyramid(pyramid) => self.pyramid_blur(source, spare, pyramid, clip, reach),
        }
    }

    /// The part of the frame a blur pass may read, from its start to its end in frame pixels:
    /// `reach` within the frame, or the whole frame without one.
    fn blur_span(&self, reach: Option<Bounds<ScaledPixels>>) -> Result<([f32; 2], [f32; 2])> {
        let resources = self.resources.as_ref().context("resources missing")?;
        let frame = [resources.viewport.Width, resources.viewport.Height];
        let (start, end) = match reach {
            Some(reach) => (
                [reach.left().0.max(0.), reach.top().0.max(0.)],
                [
                    reach.right().0.min(frame[0]),
                    reach.bottom().0.min(frame[1]),
                ],
            ),
            None => ([0., 0.], frame),
        };
        Ok((start, [end[0].max(start[0]), end[1].max(start[1])]))
    }

    /// The texels of a texture shrunk by `shrink` that a pass reading `start..end` of the frame
    /// may read, grown out to whole texels. A texel the span only partly covers already holds
    /// what lies inside it, as a level is made from taps that stay inside, so it counts whole,
    /// and a span narrower than a texel still keeps the texel it lies in.
    fn blur_texels(start: [f32; 2], end: [f32; 2], shrink: f32) -> ([f32; 2], [f32; 2]) {
        let low = [(start[0] / shrink).floor(), (start[1] / shrink).floor()];
        let high = [
            (end[0] / shrink).ceil().max(low[0] + 1.),
            (end[1] / shrink).ceil().max(low[1] + 1.),
        ];
        (low, high)
    }

    /// Blurs a source across into the scratch target and down into level zero, or back into the
    /// `spare` layer it came from, both at full size. The pass across covers the clip grown by
    /// the kernel, since the pass down reads that far above and below it.
    fn gaussian_blur(
        &mut self,
        source: Option<ID3D11ShaderResourceView>,
        spare: Option<usize>,
        sigma: f32,
        clip: Option<Bounds<ScaledPixels>>,
        reach: Option<Bounds<ScaledPixels>>,
    ) -> Result<Option<ID3D11ShaderResourceView>> {
        let (start, end) = self.blur_span(reach)?;
        let (start, end) = Self::blur_texels(start, end, 1.);
        let across = FilterParams {
            direction: [1., 0.],
            radius: sigma,
            start,
            end,
            ..Default::default()
        };
        let down = FilterParams {
            direction: [0., 1.],
            radius: sigma,
            start,
            end,
            ..Default::default()
        };
        let region = |renderer: &Self, margin: f32| match clip {
            Some(clip) => renderer.scissor(clip.dilate(ScaledPixels(margin)), 1),
            None => Ok(None),
        };
        let reach = (sigma * GAUSSIAN_REACH).ceil() + 1.;

        let within = region(self, reach)?;
        let scratch = self.filter_pass(
            Pass::Gaussian,
            source,
            FilterTarget::Scratch,
            Some(across),
            within,
        )?;
        let within = region(self, 1.)?;
        self.filter_pass(
            Pass::Gaussian,
            scratch,
            spare.map_or(FilterTarget::Level(0), FilterTarget::Layer),
            Some(down),
            within,
        )
    }

    /// Blurs a source with a [`Pyramid`]: down to the deepest level, a gaussian across and down
    /// there, and back up to full size. Returns what the last pass wrote: level zero, or the
    /// `spare` layer it came from.
    fn pyramid_blur(
        &mut self,
        source: Option<ID3D11ShaderResourceView>,
        spare: Option<usize>,
        pyramid: Pyramid,
        clip: Option<Bounds<ScaledPixels>>,
        reach: Option<Bounds<ScaledPixels>>,
    ) -> Result<Option<ID3D11ShaderResourceView>> {
        let deepest = pyramid.levels;
        let (start, end) = self.blur_span(reach)?;
        // A pass reads a level of its own, so each gets its own parameters, which carry how
        // much of that level it may read.
        let params = |level: usize, direction: [f32; 2], radius: f32| {
            let (start, end) = Self::blur_texels(start, end, (1u32 << level) as f32);
            FilterParams {
                direction,
                radius,
                start,
                end,
                ..Default::default()
            }
        };
        // The targets are never cleared, so a pass reads stale texels past what the one before
        // it wrote. Each pass writes the clip grown by everything the passes after it read, which
        // keeps those stale texels out of the clip.
        let region = |renderer: &Self, level: usize, margin: f32| match clip {
            Some(clip) => renderer.scissor(clip.dilate(ScaledPixels(margin)), 1 << level),
            None => Ok(None),
        };

        let mut from = source;
        for level in 1..=deepest {
            let within = region(self, level, pyramid.down_margin(level))?;
            from = self.filter_pass(
                Pass::PyramidDown,
                from,
                FilterTarget::Level(level),
                Some(params(level - 1, [0., 0.], 0.)),
                within,
            )?;
        }
        let within = region(self, deepest, pyramid.across_margin())?;
        from = self.filter_pass(
            Pass::Gaussian,
            from,
            FilterTarget::Spread(deepest),
            Some(params(deepest, [1., 0.], pyramid.sigma)),
            within,
        )?;
        let within = region(self, deepest, pyramid.along_margin())?;
        from = self.filter_pass(
            Pass::Gaussian,
            from,
            FilterTarget::Level(deepest),
            Some(params(deepest, [0., 1.], pyramid.sigma)),
            within,
        )?;
        for level in (0..deepest).rev() {
            let within = region(self, level, pyramid.up_margin(level))?;
            let target = match (level, spare) {
                (0, Some(depth)) => FilterTarget::Layer(depth),
                _ => FilterTarget::Level(level),
            };
            from = self.filter_pass(
                Pass::PyramidUp,
                from,
                target,
                Some(params(level + 1, [0., 0.], 0.)),
                within,
            )?;
        }
        Ok(from)
    }

    /// Halves a backdrop's source level by level for a [`StackedBlur`] and blurs the levels its
    /// runs sample, which stay in the level targets.
    fn stacked_blur(
        &mut self,
        source: Option<ID3D11ShaderResourceView>,
        stacked: &StackedBlur,
        clip: Bounds<ScaledPixels>,
    ) -> Result<()> {
        let (start, end) = self.blur_span(None)?;
        let params = |level: usize, direction: [f32; 2], radius: f32| {
            let (start, end) = Self::blur_texels(start, end, (1u32 << level) as f32);
            FilterParams {
                direction,
                radius,
                start,
                end,
                ..Default::default()
            }
        };
        // As in a pyramid, the targets are never cleared, so each pass writes the clip grown by
        // everything the passes after it read.
        let region = |renderer: &Self, level: usize, margin: f32| {
            renderer.scissor(clip.dilate(ScaledPixels(margin)), 1 << level)
        };
        let mut from = source;
        for level in 1..=stacked.deepest() {
            let within = region(self, level, stacked.down_margin(level))?;
            from = self.filter_pass(
                Pass::PyramidDown,
                from,
                FilterTarget::Level(level),
                Some(params(level - 1, [0., 0.], 0.)),
                within,
            )?;
            let sigma = stacked.gaussian(level);
            if sigma > 0. {
                let done = stacked.done_margin(level);
                let within = region(self, level, done + stacked.spread(level))?;
                from = self.filter_pass(
                    Pass::Gaussian,
                    from,
                    FilterTarget::Spread(level),
                    Some(params(level, [1., 0.], sigma)),
                    within,
                )?;
                let within = region(self, level, done)?;
                from = self.filter_pass(
                    Pass::Gaussian,
                    from,
                    FilterTarget::Level(level),
                    Some(params(level, [0., 1.], sigma)),
                    within,
                )?;
            }
        }
        Ok(())
    }

    /// Draws one full-screen pass of a filter into a blur target, returning what it wrote. The
    /// target is not cleared first, since the pass writes every texel it covers.
    fn filter_pass(
        &mut self,
        pass: Pass,
        source: Option<ID3D11ShaderResourceView>,
        target: FilterTarget,
        params: Option<FilterParams>,
        within: Option<[u32; 4]>,
    ) -> Result<Option<ID3D11ShaderResourceView>> {
        let shrink = target.shrink();
        let target = self.filter_target(target)?;
        let (view, held, viewport) = {
            let resources = self.resources.as_ref().context("resources missing")?;
            let (width, height) = level_size(&resources.viewport, shrink);
            (
                target.view,
                target.source,
                D3D11_VIEWPORT {
                    TopLeftX: 0.,
                    TopLeftY: 0.,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.,
                    MaxDepth: 1.,
                },
            )
        };
        let (device, device_context, sampler, batch_params) = self.pipeline_handles()?;

        unsafe {
            device_context.OMSetRenderTargets(Some(slice::from_ref(&view)), None);
            device_context.RSSetViewports(Some(slice::from_ref(&viewport)));
        }
        match within {
            Some(within) => self.set_scissor(within),
            None => self.set_scissor([0, 0, viewport.Width as u32, viewport.Height as u32]),
        }

        let pipeline = match pass {
            Pass::Gaussian => &mut self.pipelines.gaussian_pipeline,
            Pass::PyramidDown => &mut self.pipelines.pyramid_down_pipeline,
            Pass::PyramidUp => &mut self.pipelines.pyramid_up_pipeline,
        };
        pipeline.update_buffer(&device, &device_context, &[params.unwrap_or_default()])?;
        pipeline.draw_range_with_texture(
            &device_context,
            None,
            slice::from_ref(&source),
            &batch_params,
            slice::from_ref(&Some(sampler)),
            0,
            1,
        )?;

        Ok(held)
    }

    /// Flattens open layers in source coordinates without changing their eventual composites.
    /// `root` is the depth of the innermost open layer that dims, a backdrop root, and the
    /// flattening starts there instead of at the frame, so nothing under that layer reaches the
    /// blur.
    fn backdrop_source(
        &mut self,
        depth: usize,
        root: Option<usize>,
        clip: Option<Bounds<ScaledPixels>>,
    ) -> Result<Option<ID3D11ShaderResourceView>> {
        let frame = self.filter_target(FilterTarget::Frame)?;
        if depth == 0 {
            return Ok(frame.source);
        }
        let target = self.filter_target(FilterTarget::Backdrop)?;
        let mut sources = Vec::with_capacity(depth + 1);
        if root.is_none() {
            sources.push(frame.source);
        }
        for level in root.unwrap_or(0)..depth {
            sources.push(self.filter_target(FilterTarget::Layer(level))?.source);
        }
        let (device, context, sampler, batch_params) = self.pipeline_handles()?;
        let viewport = self
            .resources
            .as_ref()
            .context("resources missing")?
            .viewport;
        let bounds = Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            size(ScaledPixels(viewport.Width), ScaledPixels(viewport.Height)),
        );
        let params = [FilterParams {
            source_bounds: bounds,
            fade_bounds: bounds,
            scale: 1.,
            ..Default::default()
        }];
        unsafe {
            context.OMSetRenderTargets(Some(slice::from_ref(&target.view)), None);
            context.ClearRenderTargetView(
                target.view.as_ref().context("missing backdrop target")?,
                &[0.; 4],
            );
            context.RSSetViewports(Some(slice::from_ref(&viewport)));
        }
        match clip
            .map(|clip| self.scissor(clip, 1))
            .transpose()?
            .flatten()
        {
            Some(within) => self.set_scissor(within),
            None => self.reset_scissor()?,
        }
        self.pipelines
            .composite_pipeline
            .update_buffer(&device, &context, &params)?;
        for source in sources {
            self.pipelines.composite_pipeline.draw_range_with_texture(
                &context,
                None,
                slice::from_ref(&source),
                &batch_params,
                slice::from_ref(&Some(sampler.clone())),
                0,
                1,
            )?;
        }
        Ok(target.source)
    }

    /// Blurs the frame within `clip`, the union of what each backdrop's mask leaves visible,
    /// grown by the kernel inside `blur_source`, and mixes the batch into it. A backdrop samples
    /// only where it is drawn, so nothing outside the union is worth blurring, and a batch
    /// with nothing on screen draws nothing.
    fn draw_backdrops(
        &mut self,
        first: usize,
        count: usize,
        sigma: f32,
        clip: Bounds<ScaledPixels>,
        mirrored: bool,
        stack: &[usize],
        root: Option<usize>,
    ) -> Result<()> {
        if self.scissor(clip, 1)?.is_none() {
            return Ok(());
        }
        if let Some((blurred, level, shown)) = self.restore_backdrop(first)? {
            return self.draw_blurred(blurred, level, shown);
        }
        let reach = clip.dilate(BlurPasses::for_sigma(sigma).source_margin());
        let frame = self.backdrop_source(stack.len(), root, Some(reach))?;
        let blurred = self.blur_source(frame, None, sigma, Some(clip), None)?;
        self.keep_backdrop(first, 0)?;
        self.resume_target(stack, mirrored)?;
        self.draw_blurred(blurred, 0, [first..first + count])
    }

    /// Blurs the runs of a stack together and draws every one of them over the frame.
    fn draw_stack(
        &mut self,
        stacked: &Stack,
        mirrored: bool,
        stack: &[usize],
        root: Option<usize>,
    ) -> Result<()> {
        let reach = stacked
            .clip
            .dilate(ScaledPixels(stacked.blur.source_margin()));
        let frame = self.backdrop_source(stack.len(), root, Some(reach))?;
        self.stacked_blur(frame, &stacked.blur, stacked.clip)?;
        for (run, (level, _)) in stacked.runs.iter().zip(&stacked.blur.runs) {
            self.keep_backdrop(run.start, *level)?;
        }
        self.resume_target(stack, mirrored)?;
        for (shown, (level, _)) in stacked.shown.iter().zip(&stacked.blur.runs) {
            let blurred = self.filter_target(FilterTarget::Level(*level))?.source;
            self.draw_blurred(blurred, *level, shown.iter().cloned())?;
        }
        Ok(())
    }

    /// Mixes ranges of the scene's backdrops into the frame with a finished blur: the one at full
    /// size for level zero, or a level of a [`StackedBlur`].
    fn draw_blurred(
        &self,
        blurred: Option<ID3D11ShaderResourceView>,
        level: usize,
        ranges: impl IntoIterator<Item = Range<usize>>,
    ) -> Result<()> {
        let (_, device_context, sampler, batch_params) = self.pipeline_handles()?;
        let sampler = Some(sampler);
        let shading = (level > 0).then_some(&self.pipelines.soft_backdrops);
        for range in ranges {
            self.pipelines.backdrop_pipeline.draw_range_from_level(
                &device_context,
                shading,
                slice::from_ref(&blurred),
                level,
                &batch_params,
                slice::from_ref(&sampler),
                range.start as u32,
                range.len() as u32,
            )?;
        }
        Ok(())
    }

    /// Decides which filtered layers of the frame are drawn and which come from a kept copy.
    fn plan_layers(&mut self, scene: &Scene, batches: &[PrimitiveBatch]) -> Result<()> {
        let resources = self.resources.as_mut().context("resources missing")?;
        let mut layers = std::mem::take(&mut resources.layers);
        let extent = size(
            ScaledPixels(resources.viewport.Width),
            ScaledPixels(resources.viewport.Height),
        );
        let planned = layers.plan(
            scene,
            batches,
            LAYER_DEPTH,
            extent,
            self.frame_time,
            |bounds| self.scissor(bounds, 1),
            |id| self.atlas.generation(id),
        );
        self.resources.as_mut().context("resources missing")?.layers = layers;
        planned
    }

    /// Whether the frame composites the `group`th group of layers it opens from a kept copy.
    fn reuses_layer(&self, group: usize) -> bool {
        self.resources
            .as_ref()
            .is_some_and(|resources| resources.layers.reuses(group))
    }

    /// Composites a layer at `depth` from the copy kept of its result into the target in hand,
    /// which is its parent's since the layer never opened.
    fn composite_kept(&mut self, layer: LayerEffect, open: OpenLayer, depth: usize) -> Result<()> {
        let OpenLayer {
            group,
            span: Span { clip, fade, .. },
        } = open;
        let Some(within) = self.scissor(layer.destination_scissor_bounds(clip), 1)? else {
            return Ok(());
        };
        let target = self.filter_target(FilterTarget::Layer(depth))?;
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        let KeptLayer {
            texture,
            region: [left, top, ..],
        } = resources
            .layers
            .kept(group)
            .context("the layer was not planned to be reused")?;
        // SAFETY: Both textures belong to the device and share a format, and the pixels the copy
        // stands for were cut to the frame.
        unsafe {
            devices.device_context.CopySubresourceRegion(
                &target.texture,
                0,
                left,
                top,
                0,
                texture,
                0,
                None,
            )
        };
        self.composite_layer(target.source, layer, clip, fade, within)
    }

    /// Keeps the result of the `group`th group of layers, which stands in the target of `depth`,
    /// if the frame planned to.
    fn keep_layer(&mut self, group: usize, depth: usize) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_mut().context("resources missing")?;
        let result = resources.filters.get(FilterTarget::Layer(depth))?;
        resources.layers.record(group, |region| {
            copy_part(devices, &result.texture, region, None)
        })
    }

    /// Ends the layer on top of the frame's open ones, which `stack` no longer holds: composites
    /// its result, unless a kept layer around it leaves it out.
    fn leave_layer(
        &mut self,
        stack: &[usize],
        layer: LayerEffect,
        open: OpenLayer,
        reused: &mut Option<usize>,
        mirrored: bool,
    ) -> Result<()> {
        match *reused {
            Some(depth) if stack.len() > depth => Ok(()),
            Some(depth) => {
                *reused = None;
                self.composite_kept(layer, open, depth)
            }
            None => self.close_layer(stack, layer, open, mirrored),
        }
    }

    /// Decides which runs of backdrops of the frame blur and which use a kept blur.
    fn plan_backdrops(&mut self, scene: &Scene, batches: &[PrimitiveBatch]) -> Result<()> {
        let mut backdrops = std::mem::take(
            &mut self
                .resources
                .as_mut()
                .context("resources missing")?
                .backdrops,
        );
        let planned = backdrops.plan(
            scene,
            batches,
            |bounds, shrink| self.scissor(bounds, shrink),
            |id| self.atlas.generation(id),
        );
        self.resources
            .as_mut()
            .context("resources missing")?
            .backdrops = backdrops;
        planned
    }

    /// Puts the blur kept for the run of backdrops starting at `first` back where the frame that
    /// made it had it. Returns that target, its level and the backdrops of the run that show.
    /// `None` when the run has to blur.
    fn restore_backdrop(
        &mut self,
        first: usize,
    ) -> Result<Option<(Option<ID3D11ShaderResourceView>, usize, Shown)>> {
        let resources = self.resources.as_mut().context("resources missing")?;
        let Some(KeptBlur {
            texture,
            level,
            region: [left, top, ..],
            shown,
        }) = resources.backdrops.kept(first, self.frame_time)
        else {
            return Ok(None);
        };
        let kept = texture.clone();
        let blurred = self.filter_target(FilterTarget::Level(level))?;
        let devices = self.devices.as_ref().context("devices missing")?;
        // SAFETY: Both textures belong to the device and share a format. The copy was cut out of
        // the same place of a texture of this size.
        unsafe {
            devices.device_context.CopySubresourceRegion(
                &blurred.texture,
                0,
                left,
                top,
                0,
                &kept,
                0,
                None,
            )
        };
        Ok(Some((blurred.source, level, shown)))
    }

    /// Keeps the finished blur of the run of backdrops starting at `first`, which stands in the
    /// target of `level`, if the frame planned to.
    fn keep_backdrop(&mut self, first: usize, level: usize) -> Result<()> {
        let blurred = self.filter_target(FilterTarget::Level(level))?;
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_mut().context("resources missing")?;
        resources
            .backdrops
            .record(first, self.frame_time, |region, earlier| {
                copy_part(devices, &blurred.texture, region, earlier)
            })
    }

    /// Points the pipeline back at what the frame is drawn into, offscreen or not.
    fn restore_frame(&self, mirrored: bool) -> Result<()> {
        if mirrored {
            return self.open_target(None);
        }

        let resources = self.resources.as_ref().context("resources missing")?;
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe {
            devices
                .device_context
                .OMSetRenderTargets(Some(slice::from_ref(&resources.render_target_view)), None);
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&resources.viewport)));
        }
        self.reset_scissor()?;

        Ok(())
    }

    /// Copies the offscreen frame onto the swap chain.
    fn blit_frame(&mut self) -> Result<()> {
        let source = {
            let resources = self.resources.as_ref().context("resources missing")?;
            resources.filters.get(FilterTarget::Frame)?.source.clone()
        };
        self.restore_frame(false)?;

        let (device, device_context, sampler, batch_params) = self.pipeline_handles()?;

        self.pipelines.blit_pipeline.update_buffer(
            &device,
            &device_context,
            &[FilterParams::default()],
        )?;
        self.pipelines.blit_pipeline.draw_range_with_texture(
            &device_context,
            None,
            slice::from_ref(&source),
            &batch_params,
            slice::from_ref(&Some(sampler)),
            0,
            1,
        )
    }

    /// Clamps a region to the target it is drawn into, shrunk to the blur step it runs at. Every
    /// texel the region touches is covered, so a blur level is written out to the frame's edge
    /// even where the region starts part way into a texel.
    fn scissor(&self, bounds: Bounds<ScaledPixels>, shrink: u32) -> Result<Option<[u32; 4]>> {
        let resources = self.resources.as_ref().context("resources missing")?;
        let (width, height) = level_size(&resources.viewport, shrink);
        let shrink = shrink as f32;
        let edge = |at: f32, round: fn(f32) -> f32, limit: u32| {
            (round(at / shrink).max(0.) as u32).min(limit)
        };
        let left = edge(bounds.origin.x.0, f32::floor, width);
        let top = edge(bounds.origin.y.0, f32::floor, height);
        let right = edge(bounds.origin.x.0 + bounds.size.width.0, f32::ceil, width);
        let bottom = edge(bounds.origin.y.0 + bounds.size.height.0, f32::ceil, height);
        if right <= left || bottom <= top {
            return Ok(None);
        }

        Ok(Some([left, top, right - left, bottom - top]))
    }

    fn set_scissor(&self, within: [u32; 4]) {
        let Some(devices) = self.devices.as_ref() else {
            return;
        };
        let [left, top, width, height] = within;
        unsafe {
            devices.device_context.RSSetScissorRects(Some(&[RECT {
                left: left as i32,
                top: top as i32,
                right: (left + width) as i32,
                bottom: (top + height) as i32,
            }]));
        }
    }

    fn reset_scissor(&self) -> Result<()> {
        let resources = self.resources.as_ref().context("resources missing")?;
        self.set_scissor([
            0,
            0,
            resources.viewport.Width as u32,
            resources.viewport.Height as u32,
        ]);

        Ok(())
    }

    fn present(&mut self) -> Result<()> {
        let swap_chain = self
            .resources
            .as_ref()
            .context("resources missing")?
            .swap_chain
            .as_ref()
            .context("offscreen renderers have no swap chain to present")?;
        let result = unsafe { swap_chain.Present(0, DXGI_PRESENT(0)) };
        result.ok().context("Presenting swap chain failed")
    }

    pub(crate) fn handle_device_lost(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        try_to_recover_from_device_lost(|| {
            self.handle_device_lost_impl(directx_devices)
                .context("D3D11Renderer handling device lost")
        })
    }

    fn handle_device_lost_impl(&mut self, directx_devices: &DirectXDevices) -> Result<()> {
        let target = self.target;

        #[cfg(debug_assertions)]
        let old_device = self.devices.as_ref().map(|devices| devices.device.clone());
        #[cfg(debug_assertions)]
        if let Some(device) = &old_device {
            report_live_objects(device)
                .context("Failed to report live objects after device lost")
                .log_err();
        }

        self.resources.take();
        self.direct_composition.take();
        self.devices.take();

        #[cfg(debug_assertions)]
        if let Some(device) = old_device {
            report_live_objects(&device)
                .context("Failed to report live objects after device lost")
                .log_err();
        }

        let devices =
            DirectXRendererDevices::new(directx_devices, !target.uses_direct_composition())
                .context("Recreating DirectX devices")?;
        let resources = DirectXResources::new(&devices, self.width, self.height, target)
            .context("Creating DirectX resources")?;
        let globals = DirectXGlobalElements::new(&devices.device)
            .context("Creating DirectXGlobalElements")?;
        let pipelines = DirectXRenderPipelines::new(&devices.device)
            .context("Creating DirectXRenderPipelines")?;

        let direct_composition = create_direct_composition(&devices, &resources, target)?;

        self.atlas
            .handle_device_lost(&devices.device, &devices.device_context);

        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }
        self.devices = Some(devices);
        self.resources = Some(resources);
        self.globals = globals;
        self.pipelines = pipelines;
        self.direct_composition = direct_composition;
        self.unattached = false;
        self.skip_draws = true;
        Ok(())
    }

    /// Renders and presents a scene unless drawing is paused after device recovery.
    pub fn draw(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<()> {
        if self.skip_draws {
            // skip drawing this frame, we just recovered from a device lost event
            // and so likely do not have the textures anymore that are required for drawing
            return Ok(());
        }
        self.match_opacity(background_appearance == WindowBackgroundAppearance::Opaque)?;
        self.render(scene, clear_color(background_appearance))?;
        let presented = self.present();
        // The window keeps showing the old swap chain until the new one holds a frame.
        if self.unattached
            && let Some(composition) = &self.direct_composition
            && let Some(swap_chain) = self
                .resources
                .as_ref()
                .and_then(|resources| resources.swap_chain.as_ref())
        {
            composition.set_swap_chain(swap_chain)?;
            self.unattached = false;
        }
        self.release_targets_idle_at(self.frame_time);
        presented
    }

    /// Replaces the swap chain when the window starts or stops being see-through, since a swap
    /// chain keeps its alpha mode for life. The new one is `unattached` until it holds a frame.
    fn match_opacity(&mut self, opaque: bool) -> Result<()> {
        let RenderTargetKind::Window {
            hwnd,
            disable_direct_composition: false,
            opaque: was_opaque,
        } = self.target
        else {
            return Ok(());
        };
        if was_opaque == opaque {
            return Ok(());
        }
        let target = RenderTargetKind::Window {
            hwnd,
            disable_direct_composition: false,
            opaque,
        };
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = DirectXResources::new(devices, self.width, self.height, target)
            .context("Replacing the swap chain")?;
        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }
        self.resources = Some(resources);
        self.target = target;
        self.unattached = true;
        Ok(())
    }

    /// Clear the render target to `clear_color` and encode every
    /// primitive batch of `scene` into it, without presenting. Shared by
    /// [`draw`](Self::draw) (which then presents) and
    /// [`render_to_image`](Self::render_to_image) (which reads the target back
    /// instead), so the two cannot drift.
    pub(crate) fn render(&mut self, scene: &Scene, clear_color: [f32; 4]) -> Result<()> {
        self.frame_time = Instant::now();
        let depth_scale = quad_depth_scale(scene.quads.len());
        self.pre_draw(&clear_color, depth_scale)?;
        self.upload_scene_buffers(scene)?;

        // Backdrops read what the frame has drawn so far, which the swap chain cannot be sampled
        // from, so a frame carrying them is drawn offscreen and blitted back at the end.
        // Blurs kept from an earlier frame are drawn without reading this one.
        let batches: Vec<PrimitiveBatch> = scene.batches().collect();
        self.plan_backdrops(scene, &batches)?;
        let mirrored = self
            .resources
            .as_ref()
            .is_some_and(|resources| resources.backdrops.blurs());
        if mirrored {
            let cleared = self.filter_target(FilterTarget::Frame)?.view;
            let devices = self.devices.as_ref().context("devices missing")?;
            if let Some(cleared) = cleared.as_ref() {
                unsafe {
                    devices
                        .device_context
                        .ClearRenderTargetView(cleared, &[0.0f32; 4])
                };
            }
            self.open_target(None)?;
        }

        let mut stack: Vec<usize> = Vec::new();
        // What each open layer will be composited through: neighbours that ask for the same filter
        // share one target, so a list of separately blurred rows costs one pass, not one per row.
        let mut opened: Vec<OpenLayer> = Vec::new();
        let mut next_group = 0;
        // The depth of the kept layer whose contents the frame is passing over.
        let mut reused: Option<usize> = None;
        // The batches drawn ahead of their turn, with a stack of backdrops.
        let mut ahead = SmallVec::new();
        self.plan_layers(scene, &batches)?;
        let extent = {
            let resources = self.resources.as_ref().context("resources missing")?;
            size(
                ScaledPixels(resources.viewport.Width),
                ScaledPixels(resources.viewport.Height),
            )
        };

        let span = |renderer: &Self, index: usize| {
            let layer = scene.effects[index];
            Span {
                clip: renderer
                    .resources
                    .as_ref()
                    .map(|resources| resources.layers.clip(index))
                    .unwrap_or_default(),
                reach: layer.blur_reach(extent),
                fade: layer.destination_clip(),
            }
        };

        let annotation = self
            .devices
            .as_ref()
            .and_then(|devices| devices.annotation.clone())
            .filter(|annotation| unsafe { annotation.GetStatus().as_bool() });

        if DEPTH_PREPASS && !scene.quads.is_empty() {
            let _annotation = annotation.as_ref().map(|annotation| {
                Annotation::new(
                    annotation,
                    HSTRING::from(format!("opaque quads ({})", scene.quads.len())),
                )
            });
            self.draw_opaque_quads(scene.quads.len())?;
        }

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        for (index, batch) in batches.into_iter().enumerate() {
            if ahead.contains(&index) {
                continue;
            }
            let _annotation = annotation
                .as_ref()
                .map(|annotation| Annotation::new(annotation, HSTRING::from(batch.label())));

            let wanted = scene
                .filtered(scene.batch_order(&batch))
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
                    && let Some(OpenLayer { span: held, .. }) = opened.last_mut()
                {
                    let next = scene.effects[wanted[shared]];
                    let layer = scene.effects[*open];
                    // A neighbour shares the target only when its blur reads as far as the open
                    // layer's, since one blur runs for both.
                    if layer.can_merge_with(&next) && held.reach == next.blur_reach(extent) {
                        *open = wanted[shared];
                        let span = span(self, wanted[shared]);
                        *held = Span {
                            clip: union(held.clip, span.clip),
                            fade: held.fade.union(&span.fade),
                            ..*held
                        };
                        merged = true;
                        break;
                    }
                }

                let index = stack.pop().expect("the stack is not empty");
                let open = opened.pop().context("a layer is open")?;
                self.leave_layer(&stack, scene.effects[index], open, &mut reused, mirrored)?;
            }

            for index in wanted.iter().skip(shared + usize::from(merged)) {
                if stack.len() >= LAYER_DEPTH {
                    break;
                }
                let group = next_group;
                next_group += 1;
                if reused.is_none() {
                    match self.reuses_layer(group) {
                        true => reused = Some(stack.len()),
                        false => self.open_layer(stack.len())?,
                    }
                }
                stack.push(*index);
                opened.push(OpenLayer {
                    group,
                    span: span(self, *index),
                });
            }

            if reused.is_some() {
                match &batch {
                    PrimitiveBatch::Quads(range) => quad_cursor += range.len() as u32,
                    PrimitiveBatch::Paths(range) => {
                        path_tile_cursor += scene.paths[range.clone()]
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
                if matches!(&batch, PrimitiveBatch::Quads(_)) {
                    self.set_viewport_depth_range(0.0, 1.0)?;
                } else {
                    let depth = quad_depth(quad_cursor, depth_scale);
                    self.set_viewport_depth_range(depth, depth)?;
                }
            }

            match batch {
                PrimitiveBatch::Shadows(range) => self.draw_shadows(range.start, range.len()),
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_quads(range.start, range.len())
                }
                PrimitiveBatch::Shaders { shader, range } => {
                    self.draw_custom_shaders(shader, range.start, range.len())
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_paths(tiles_start..path_tile_cursor)
                }
                PrimitiveBatch::Underlines(range) => self.draw_underlines(range.start, range.len()),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                    self.draw_monochrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                    let into_layer = !stack.is_empty();
                    self.draw_subpixel_sprites(texture_id, range.start, range.len(), into_layer)
                }
                PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                    self.draw_polychrome_sprites(texture_id, range.start, range.len())
                }
                PrimitiveBatch::Backdrops(range) => {
                    let backdrops = &scene.backdrops[range.clone()];
                    let root = stack
                        .iter()
                        .rposition(|index| scene.effects[*index].filter.dims());
                    let stacked = self
                        .resources
                        .as_mut()
                        .and_then(|resources| resources.backdrops.take_stack(range.start));
                    if let Some(stacked) = stacked {
                        self.draw_stack(&stacked, mirrored, &stack, root)?;
                        ahead = stacked.batches;
                    } else if let Some((clip, sigma)) = blurred_area(backdrops) {
                        self.draw_backdrops(
                            range.start,
                            range.len(),
                            sigma,
                            clip,
                            mirrored,
                            &stack,
                            root,
                        )?;
                    }
                    Ok(())
                }
                PrimitiveBatch::Surfaces(range) => self.draw_surfaces(&scene.surfaces[range]),
                // Native views are only composited on macOS.
                PrimitiveBatch::NativeViews(_) => Ok(()),
            }
            .with_context(|| {
                format!(
                    "scene too large:\
                    {} paths, {} shadows, {} quads, {} underlines, {} mono, {} subpixel, {} poly, {} surfaces",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.surfaces.len(),
                )
            })?;
        }

        while let Some(index) = stack.pop() {
            let open = opened.pop().context("a layer is open")?;
            self.leave_layer(&stack, scene.effects[index], open, &mut reused, mirrored)?;
        }

        if mirrored {
            self.blit_frame()?;
        }
        if let Some(resources) = self.resources.as_mut() {
            resources.backdrops.finish();
            resources.layers.finish();
        }

        self.discard_depth_buffer();
        Ok(())
    }

    /// Frees offscreen targets that no frame has drawn through for `IDLE_RELEASE`. Every frame
    /// checks this itself, so a caller only needs it for a window that has stopped drawing.
    pub fn release_idle_targets(&mut self) {
        self.release_targets_idle_at(Instant::now());
        // Direct3D puts off destroying a texture until the next flush, and a window that has stopped
        // drawing sends no other.
        if let Some(devices) = &self.devices {
            // SAFETY: The context is used on this thread only.
            unsafe { devices.device_context.Flush() };
        }
    }

    /// Drops every offscreen target that no frame has drawn through within `IDLE_RELEASE` of
    /// `now`. The device context keeps a texture alive until the work that uses it is done, so
    /// this is safe while earlier frames are still in flight.
    fn release_targets_idle_at(&mut self, now: Instant) {
        let Some(resources) = self.resources.as_mut() else {
            return;
        };
        resources.filters.release_idle(now);
        resources.backdrops.release_idle(now, IDLE_RELEASE);
        resources.layers.release_idle(now, IDLE_RELEASE);
    }

    /// One filter target, created if no frame has drawn through it since it was last released.
    fn filter_target(&mut self, target: FilterTarget) -> Result<RenderTexture> {
        let now = self.frame_time;
        let device = &self.devices.as_ref().context("devices missing")?.device;
        self.resources
            .as_mut()
            .context("resources missing")?
            .filters
            .touch(device, target, now)
    }

    /// Render `scene` to an offscreen CPU image **without presenting** so
    /// the window need never be shown or visible (the macOS headless path
    /// goes through MetalRenderer; this is the Windows analogue). Draws into
    /// the existing render target, copies it into a `D3D11_USAGE_STAGING`
    /// texture, and reads back its BGRA pixels.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        background_appearance: WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        // A pending device-lost recovery (`skip_draws`) leaves the atlas holding
        // tile references from the previous device; drawing before the forced
        // re-render rebuilds them panics in `DirectXAtlasTextures::texture`.
        anyhow::ensure!(
            !self.skip_draws,
            "render_to_image unavailable while recovering from a lost device"
        );
        self.render(scene, clear_color(background_appearance))?;
        self.read_render_target(background_appearance)
    }

    /// Copies the render target into a CPU-readable texture and returns it as BGRA.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn read_render_target(
        &self,
        background: WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let device = &devices.device;
        let context = &devices.device_context;
        let resources = self.resources.as_ref().context("resources missing")?;
        let render_target = resources
            .render_target
            .as_ref()
            .context("render target missing")?;

        // A CPU-readable copy of the render target.
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { render_target.GetDesc(&mut desc) };
        let width = desc.Width;
        let height = desc.Height;
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            MipLevels: 1,
            ArraySize: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..desc
        };
        let mut staging: Option<ID3D11Texture2D> = None;
        unsafe { device.CreateTexture2D(&staging_desc, None, Some(&mut staging))? };
        let staging = staging.context("creating staging texture")?;
        unsafe { context.CopyResource(&staging, render_target) };

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe { context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))? };
        let row_bytes = (width as usize) * 4;
        let mut pixels = vec![0u8; row_bytes * height as usize];
        // SAFETY: `Map` succeeded, so `pData` points at `RowPitch * height`
        // readable bytes for as long as the mapping is held, and `RowPitch >=
        // row_bytes` (it only ever adds trailing padding). `pixels` is sized
        // `row_bytes * height`, so every copy stays in bounds on both sides,
        // and the regions cannot overlap (`pixels` is a fresh allocation).
        unsafe {
            let src = mapped.pData as *const u8;
            for row in 0..height as usize {
                let s = src.add(row * mapped.RowPitch as usize);
                let d = pixels.as_mut_ptr().add(row * row_bytes);
                std::ptr::copy_nonoverlapping(s, d, row_bytes);
            }
            context.Unmap(&staging, 0);
        }
        if background == WindowBackgroundAppearance::Opaque {
            gpui::BgraImage::from_bgra(width, height, pixels)
        } else {
            gpui::BgraImage::from_premultiplied_bgra(width, height, pixels)
        }
    }

    fn set_viewport_depth_range(&self, minimum_depth: f32, maximum_depth: f32) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let resources = self.resources.as_ref().context("resources missing")?;
        // Equal endpoints collapse every shader depth to the same value.
        let viewport = D3D11_VIEWPORT {
            MinDepth: minimum_depth,
            MaxDepth: maximum_depth,
            ..resources.viewport
        };
        unsafe {
            devices
                .device_context
                .RSSetViewports(Some(slice::from_ref(&viewport)))
        };
        Ok(())
    }

    fn draw_opaque_quads(&self, quad_count: usize) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.opaque_quad_pipeline.draw(
            &devices.device_context,
            &self.pipelines.quad_pipeline,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            quad_count as u32,
        )
    }

    /// Resizes the render target, requesting device recovery if the resize fails.
    pub fn resize(&mut self, new_size: Size<DevicePixels>) {
        if let Err(error) = self.try_resize(new_size) {
            log::error!("Failed to resize renderer, invalidating devices: {error}");
            // The vsync thread must recreate the devices because the window lost its render target.
            self.invalidate_devices.store(true, Ordering::Release);
        }
    }

    pub(crate) fn try_resize(&mut self, new_size: Size<DevicePixels>) -> Result<()> {
        let width = new_size.width.0.max(1) as u32;
        let height = new_size.height.0.max(1) as u32;
        if self.width == width && self.height == height {
            return Ok(());
        }
        self.width = width;
        self.height = height;

        // Clear the render target before resizing
        let devices = self.devices.as_ref().context("devices missing")?;
        unsafe { devices.device_context.OMSetRenderTargets(None, None) };
        let resources = self.resources.as_mut().context("resources missing")?;
        resources.render_target.take();
        resources.render_target_view.take();

        // Resizing the swap chain requires a call to the underlying DXGI adapter, which can return the device removed error.
        // The app might have moved to a monitor that's attached to a different graphics device.
        // When a graphics device is removed or reset, the desktop resolution often changes, resulting in a window size change.
        // But here we just return the error, because we are handling device lost scenarios elsewhere.
        if let Some(swap_chain) = &resources.swap_chain {
            unsafe {
                swap_chain
                    .ResizeBuffers(
                        BUFFER_COUNT as u32,
                        width,
                        height,
                        RENDER_TARGET_FORMAT,
                        DXGI_SWAP_CHAIN_FLAG(0),
                    )
                    .context("Failed to resize swap chain")?;
            }
        }

        resources.recreate_resources(devices, width, height)?;

        unsafe {
            devices.device_context.OMSetRenderTargets(
                Some(slice::from_ref(&resources.render_target_view)),
                resources.depth_stencil_view.as_ref(),
            );
        }

        Ok(())
    }

    fn upload_scene_buffers(&mut self, scene: &Scene) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;

        if !scene.shadows.is_empty() {
            self.pipelines.shadow_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.shadows,
            )?;
        }

        if !scene.backdrops.is_empty() {
            self.pipelines.backdrop_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.backdrops,
            )?;
        }

        if !scene.quads.is_empty() {
            self.pipelines.quad_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.quads,
            )?;
        }

        if !scene.shaders.is_empty() {
            self.pipelines.custom_shaders.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.shaders,
            )?;
        }

        if !scene.paths.is_empty() {
            let mut paints = Vec::with_capacity(scene.paths.len());
            let mut curves = Vec::new();
            let mut tiles = Vec::new();
            for path in &scene.paths {
                path.append_to(&mut paints, &mut curves, &mut tiles);
            }

            self.pipelines.path_tile_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &tiles,
            )?;
            self.pipelines
                .path_curves
                .write(&devices.device, &devices.device_context, &curves)?;
            self.pipelines
                .path_paints
                .write(&devices.device, &devices.device_context, &paints)?;
        }

        if !scene.underlines.is_empty() {
            self.pipelines.underline_pipeline.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.underlines,
            )?;
        }

        if !scene.monochrome_sprites.is_empty() {
            self.pipelines.mono_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.monochrome_sprites,
            )?;
        }

        if !scene.subpixel_sprites.is_empty() {
            self.pipelines.subpixel_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.subpixel_sprites,
            )?;
        }

        if !scene.polychrome_sprites.is_empty() {
            self.pipelines.poly_sprites.update_buffer(
                &devices.device,
                &devices.device_context,
                &scene.polychrome_sprites,
            )?;
        }

        Ok(())
    }

    fn draw_shadows(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.shadow_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_quads(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.quad_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_custom_shaders(&mut self, shader: ShaderId, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let viewport = self
            .resources
            .as_ref()
            .context("resources missing")?
            .viewport;
        self.pipelines.custom_shaders.draw(
            &devices.device,
            &devices.device_context,
            shader,
            [viewport.Width, viewport.Height],
            start as u32,
            len as u32,
        )
    }

    /// Draws a range of the frame's path tiles. The curves and paints are bound here for every
    /// draw rather than once per frame, since a custom shader takes register `t2` for its
    /// instances.
    fn draw_paths(&mut self, tile_range: Range<usize>) -> Result<()> {
        if tile_range.is_empty() {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let buffers = [
            self.pipelines.path_curves.view.clone(),
            self.pipelines.path_paints.view.clone(),
        ];
        unsafe {
            devices
                .device_context
                .VSSetShaderResources(2, Some(&buffers));
            devices
                .device_context
                .PSSetShaderResources(2, Some(&buffers));
        }
        self.pipelines.path_tile_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            tile_range.start as u32,
            tile_range.len() as u32,
        )
    }

    fn draw_underlines(&mut self, start: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        self.pipelines.underline_pipeline.draw_range(
            &devices.device_context,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            start as u32,
            len as u32,
        )
    }

    fn draw_monochrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.mono_sprites.draw_range_with_texture(
            &devices.device_context,
            None,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_subpixel_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
        into_layer: bool,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        let batch_params = self
            .globals
            .batch_params_buffer
            .as_ref()
            .context("batch params buffer missing")?;
        // See `subpixel_sprite_layered_fragment` for why a layer needs a different blend.
        let shading = match into_layer {
            true => Some(&self.pipelines.subpixel_sprites_layered),
            false => None,
        };
        self.pipelines.subpixel_sprites.draw_range_with_texture(
            &devices.device_context,
            shading,
            &texture_view,
            batch_params,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_polychrome_sprites(
        &mut self,
        texture_id: AtlasTextureId,
        start: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let devices = self.devices.as_ref().context("devices missing")?;
        let Some(texture_view) = self.atlas.get_texture_view(texture_id) else {
            return Ok(());
        };
        self.pipelines.poly_sprites.draw_range_with_texture(
            &devices.device_context,
            None,
            &texture_view,
            self.globals
                .batch_params_buffer
                .as_ref()
                .context("batch params buffer missing")?,
            slice::from_ref(&self.globals.sampler),
            start as u32,
            len as u32,
        )
    }

    fn draw_surfaces(&mut self, surfaces: &[PaintSurface]) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }
        Ok(())
    }

    /// Returns the specifications of the GPU used by this renderer.
    pub fn gpu_specs(&self) -> Result<GpuSpecs> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let desc = unsafe { devices.adapter.GetDesc1() }?;
        let is_software_emulated = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
        let device_name = String::from_utf16_lossy(&desc.Description)
            .trim_matches(char::from(0))
            .to_string();
        let driver_name = match desc.VendorId {
            0x10DE => "NVIDIA Corporation".to_string(),
            0x1002 => "AMD Corporation".to_string(),
            0x8086 => "Intel Corporation".to_string(),
            id => format!("Unknown Vendor (ID: {:#X})", id),
        };
        let driver_version = unsafe { devices.adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .map(|version| {
                format!(
                    "{}.{}.{}.{}",
                    version >> 48,
                    (version >> 32) & 0xFFFF,
                    (version >> 16) & 0xFFFF,
                    version & 0xFFFF
                )
            })
            .context("Failed to get gpu driver info")
            .log_err()
            .unwrap_or("Unknown Driver".to_string());
        Ok(GpuSpecs {
            is_software_emulated,
            device_name,
            driver_name,
            driver_info: driver_version,
        })
    }

    /// Resumes drawing after the scene has been rebuilt with the recovered device.
    pub fn mark_drawable(&mut self) {
        self.skip_draws = false;
    }
}

impl DirectXResources {
    fn new(
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
        target: RenderTargetKind,
    ) -> Result<Self> {
        let swap_chain = match target {
            RenderTargetKind::Window {
                hwnd,
                disable_direct_composition: true,
                ..
            } => Some(create_swap_chain(
                &devices.dxgi_factory,
                &devices.device,
                hwnd,
                width,
                height,
            )?),
            RenderTargetKind::Window {
                disable_direct_composition: false,
                opaque,
                ..
            } => Some(create_swap_chain_for_composition(
                &devices.dxgi_factory,
                &devices.device,
                width,
                height,
                opaque,
            )?),
            #[cfg(any(test, feature = "headless-renderer"))]
            RenderTargetKind::Offscreen => None,
        };

        let (
            render_target,
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            viewport,
        ) = create_resources(devices, swap_chain.as_ref(), width, height)?;

        Ok(Self {
            swap_chain,
            filters: FilterTargets::new(width, height),
            backdrops: KeptBackdrops::default(),
            layers: KeptLayers::default(),
            render_target: Some(render_target),
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            viewport,
        })
    }

    #[inline]
    fn recreate_resources(
        &mut self,
        devices: &DirectXRendererDevices,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let (
            render_target,
            render_target_view,
            depth_stencil_texture,
            depth_stencil_view,
            viewport,
        ) = create_resources(devices, self.swap_chain.as_ref(), width, height)?;
        // The offscreen targets are rebuilt at the new size by the first frame that needs them.
        self.filters = FilterTargets::new(width, height);
        self.backdrops = KeptBackdrops::default();
        self.layers = KeptLayers::default();
        self.render_target = Some(render_target);
        self.render_target_view = render_target_view;
        self.depth_stencil_texture = depth_stencil_texture;
        self.depth_stencil_view = depth_stencil_view;
        self.viewport = viewport;
        Ok(())
    }
}

impl DirectXRenderPipelines {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let backdrop_pipeline = PipelineState::new(
            device,
            "backdrop_pipeline",
            ShaderModule::Backdrop,
            16,
            create_blend_state_backdrop(device)?,
        )?;
        let soft_backdrops = Shading::new(
            device,
            ShaderModule::BackdropSoft,
            create_blend_state_backdrop(device)?,
        )?;
        let gaussian_pipeline = PipelineState::new(
            device,
            "gaussian_pipeline",
            ShaderModule::Gaussian,
            1,
            create_blend_state_opaque(device)?,
        )?;
        let pyramid_down_pipeline = PipelineState::new(
            device,
            "pyramid_down_pipeline",
            ShaderModule::PyramidDown,
            1,
            create_blend_state_opaque(device)?,
        )?;
        let pyramid_up_pipeline = PipelineState::new(
            device,
            "pyramid_up_pipeline",
            ShaderModule::PyramidUp,
            1,
            create_blend_state_opaque(device)?,
        )?;
        let blit_pipeline = PipelineState::new(
            device,
            "blit_pipeline",
            ShaderModule::Blit,
            1,
            create_blend_state_opaque(device)?,
        )?;
        let composite_pipeline = PipelineState::new(
            device,
            "composite_pipeline",
            ShaderModule::Mask,
            1,
            create_blend_state_premultiplied(device)?,
        )?;
        let mask_pipeline = PipelineState::new(
            device,
            "mask_pipeline",
            ShaderModule::Mask,
            1,
            create_blend_state_premultiplied(device)?,
        )?;
        let flat_layers = Shading::new(
            device,
            ShaderModule::Layer,
            create_blend_state_premultiplied(device)?,
        )?;
        let shadow_pipeline = PipelineState::new(
            device,
            "shadow_pipeline",
            ShaderModule::Shadow,
            4,
            create_blend_state(device)?,
        )?;
        let quad_pipeline = PipelineState::new(
            device,
            "quad_pipeline",
            ShaderModule::Quad,
            64,
            create_blend_state(device)?,
        )?;
        let path_tile_pipeline = PipelineState::new(
            device,
            "path_tile_pipeline",
            ShaderModule::PathTile,
            64,
            create_blend_state(device)?,
        )?;
        let path_curves = StructuredBuffer::new(device, "path_curves", 256)?;
        let path_paints = StructuredBuffer::new(device, "path_paints", 64)?;
        let underline_pipeline = PipelineState::new(
            device,
            "underline_pipeline",
            ShaderModule::Underline,
            4,
            create_blend_state(device)?,
        )?;
        let mono_sprites = PipelineState::new(
            device,
            "monochrome_sprite_pipeline",
            ShaderModule::MonochromeSprite,
            512,
            create_blend_state(device)?,
        )?;
        let subpixel_sprites = PipelineState::new(
            device,
            "subpixel_sprite_pipeline",
            ShaderModule::SubpixelSprite,
            512,
            create_blend_state_for_subpixel_rendering(device)?,
        )?;
        // The same glyphs, for when they land in an offscreen layer instead of the frame;
        // see `subpixel_sprite_layered_fragment`.
        let subpixel_sprites_layered = Shading::new(
            device,
            ShaderModule::SubpixelSpriteLayered,
            create_blend_state_premultiplied(device)?,
        )?;
        let poly_sprites = PipelineState::new(
            device,
            "polychrome_sprite_pipeline",
            ShaderModule::PolychromeSprite,
            16,
            create_blend_state(device)?,
        )?;
        let opaque_quad_pipeline = OpaqueQuadPipeline::new(device)?;

        Ok(Self {
            backdrop_pipeline,
            soft_backdrops,
            gaussian_pipeline,
            pyramid_down_pipeline,
            pyramid_up_pipeline,
            blit_pipeline,
            composite_pipeline,
            mask_pipeline,
            flat_layers,
            #[cfg(test)]
            masked: false,
            shadow_pipeline,
            quad_pipeline,
            opaque_quad_pipeline,
            path_tile_pipeline,
            path_curves,
            path_paints,
            underline_pipeline,
            mono_sprites,
            subpixel_sprites,
            subpixel_sprites_layered,
            poly_sprites,
            custom_shaders: CustomShaders::new(device)?,
        })
    }
}

impl DirectComposition {
    fn new(dxgi_device: &IDXGIDevice, hwnd: HWND) -> Result<Self> {
        let comp_device = get_comp_device(dxgi_device)?;
        let comp_target = unsafe { comp_device.CreateTargetForHwnd(hwnd, false) }?;
        let comp_visual = unsafe { comp_device.CreateVisual() }?;

        Ok(Self {
            comp_device,
            comp_target,
            comp_visual,
        })
    }

    fn set_swap_chain(&self, swap_chain: &IDXGISwapChain1) -> Result<()> {
        unsafe {
            self.comp_visual.SetContent(swap_chain)?;
            self.comp_target.SetRoot(&self.comp_visual)?;
            self.comp_device.Commit()?;
        }
        Ok(())
    }
}

impl DirectXGlobalElements {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let global_params_buffer = create_constant_buffer::<GlobalParams>(device)?;
        let batch_params_buffer = create_constant_buffer::<BatchParams>(device)?;

        let sampler = create_sampler(device, D3D11_TEXTURE_ADDRESS_CLAMP)?;
        let filter_sampler = create_sampler(device, D3D11_TEXTURE_ADDRESS_CLAMP)?;

        Ok(Self {
            rasterizer: create_rasterizer_state(device)?,
            global_params_buffer,
            batch_params_buffer,
            sampler,
            filter_sampler,
        })
    }
}

#[derive(Debug, Default)]
#[repr(C)]
struct GlobalParams {
    gamma_ratios: [f32; 4],
    viewport_size: [f32; 2],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    depth_scale: f32,
    _pad: [u32; 2],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct BatchParams {
    start_index: u32,
    /// How many frame pixels a texel of the blur level a soft backdrop samples is wide.
    shrink: f32,
    _padding: [u32; 2],
}

struct StructuredBuffer<T> {
    label: &'static str,
    buffer: ID3D11Buffer,
    capacity: usize,
    view: Option<ID3D11ShaderResourceView>,
    _marker: std::marker::PhantomData<T>,
}

/// A second way to shade a pipeline's instances: its own fragment stage and blend over the
/// vertex stage and the instance buffer of the pipeline it is handed to.
struct Shading {
    fragment: ID3D11PixelShader,
    blend_state: ID3D11BlendState,
}

impl Shading {
    /// Takes the fragment stage of `shader_module`. The module needs no vertex entry point of
    /// its own, since the draw keeps the pipeline's.
    fn new(
        device: &ID3D11Device,
        shader_module: ShaderModule,
        blend_state: ID3D11BlendState,
    ) -> Result<Self> {
        let fragment =
            create_fragment_shader(device, shader_bytes(shader_module, ShaderStage::Fragment)?)?;
        Ok(Shading {
            fragment,
            blend_state,
        })
    }
}

impl<T> StructuredBuffer<T> {
    fn new(device: &ID3D11Device, label: &'static str, capacity: usize) -> Result<Self> {
        let buffer = create_buffer(device, std::mem::size_of::<T>(), capacity)?;
        let view = create_buffer_view(device, &buffer)?;
        Ok(StructuredBuffer {
            label,
            buffer,
            capacity,
            view,
            _marker: std::marker::PhantomData,
        })
    }

    fn write(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<()> {
        self.ensure_capacity(device, data.len())?;
        update_buffer(device_context, &self.buffer, data)
    }

    fn ensure_capacity(&mut self, device: &ID3D11Device, len: usize) -> Result<()> {
        if self.capacity < len {
            let element_size = std::mem::size_of::<T>().max(1);
            let required_size = len.checked_mul(element_size);
            anyhow::ensure!(
                required_size.is_some_and(|size| size <= MAX_INSTANCE_BUFFER_SIZE),
                "{} buffer needs {len} elements of {element_size} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE} bytes",
                self.label
            );
            let new_capacity = len
                .next_power_of_two()
                .min(MAX_INSTANCE_BUFFER_SIZE / element_size);
            log::debug!(
                "Updating {} buffer size from {} to {}",
                self.label,
                self.capacity,
                new_capacity
            );
            let buffer = create_buffer(device, std::mem::size_of::<T>(), new_capacity)?;
            let view = create_buffer_view(device, &buffer)?;
            self.buffer = buffer;
            self.view = view;
            self.capacity = new_capacity;
        }
        Ok(())
    }
}

struct PipelineState<T> {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
    instances: StructuredBuffer<T>,
    blend_state: ID3D11BlendState,
    depth_stencil_state: ID3D11DepthStencilState,
}

impl<T> PipelineState<T> {
    fn new(
        device: &ID3D11Device,
        label: &'static str,
        shader_module: ShaderModule,
        buffer_size: usize,
        blend_state: ID3D11BlendState,
    ) -> Result<Self> {
        let vertex =
            create_vertex_shader(device, shader_bytes(shader_module, ShaderStage::Vertex)?)?;
        let fragment =
            create_fragment_shader(device, shader_bytes(shader_module, ShaderStage::Fragment)?)?;

        Ok(PipelineState {
            vertex,
            fragment,
            instances: StructuredBuffer::new(device, label, buffer_size)?,
            blend_state,
            depth_stencil_state: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ZERO)?,
        })
    }

    fn update_buffer(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[T],
    ) -> Result<()> {
        self.instances.write(device, device_context, data)
    }

    fn draw_range(
        &self,
        device_context: &ID3D11DeviceContext,
        batch_params_buffer: &ID3D11Buffer,
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        self.ensure_range(first_instance, instance_count)?;
        update_batch_start(device_context, batch_params_buffer, first_instance, 1.)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
            &self.depth_stencil_state,
        );
        unsafe {
            device_context.DrawInstanced(4, instance_count, 0, 0);
        }
        Ok(())
    }

    /// Draws a range of this pipeline's instances. `shading` replaces the fragment stage and
    /// the blend for this draw alone, which is how one batch of instances is drawn two ways
    /// without a second copy of it on the GPU.
    fn draw_range_with_texture(
        &self,
        device_context: &ID3D11DeviceContext,
        shading: Option<&Shading>,
        texture: &[Option<ID3D11ShaderResourceView>],
        batch_params_buffer: &ID3D11Buffer,
        sampler: &[Option<ID3D11SamplerState>],
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        self.draw_range_from_level(
            device_context,
            shading,
            texture,
            0,
            batch_params_buffer,
            sampler,
            first_instance,
            instance_count,
        )
    }

    /// [`Self::draw_range_with_texture`] for a texture that is the blur level `level`.
    fn draw_range_from_level(
        &self,
        device_context: &ID3D11DeviceContext,
        shading: Option<&Shading>,
        texture: &[Option<ID3D11ShaderResourceView>],
        level: usize,
        batch_params_buffer: &ID3D11Buffer,
        sampler: &[Option<ID3D11SamplerState>],
        first_instance: u32,
        instance_count: u32,
    ) -> Result<()> {
        self.ensure_range(first_instance, instance_count)?;
        let (fragment, blend_state) = match shading {
            Some(shading) => (&shading.fragment, &shading.blend_state),
            None => (&self.fragment, &self.blend_state),
        };
        let shrink = (1u32 << level) as f32;
        update_batch_start(device_context, batch_params_buffer, first_instance, shrink)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&self.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            fragment,
            blend_state,
            &self.depth_stencil_state,
        );
        unsafe {
            device_context.PSSetSamplers(0, Some(sampler));
            device_context.VSSetShaderResources(0, Some(texture));
            device_context.PSSetShaderResources(0, Some(texture));
            device_context.DrawInstanced(4, instance_count, 0, 0);
            let unbound = [None];
            device_context.VSSetShaderResources(0, Some(&unbound));
            device_context.PSSetShaderResources(0, Some(&unbound));
        }
        Ok(())
    }

    fn ensure_range(&self, first_instance: u32, instance_count: u32) -> Result<()> {
        anyhow::ensure!(
            first_instance as usize + instance_count as usize <= self.instances.capacity,
            "DirectX instance range exceeds the {} buffer",
            self.instances.label
        );
        Ok(())
    }
}

/// The globals the custom shader prelude reads, laid out as its `GpuiShaderGlobals`.
#[derive(Clone, Copy)]
#[repr(C)]
struct CustomShaderGlobals {
    viewport_size: [f32; 2],
    premultiplied_alpha: u32,
    pad: u32,
}

/// The constants naga adds to `SV_VertexID` and `SV_InstanceID`, which Direct3D 11 counts from
/// zero in every draw, so the shader indexes the instances of its batch.
#[derive(Clone, Copy)]
#[repr(C)]
struct NagaConstants {
    first_vertex: i32,
    first_instance: i32,
    other: u32,
    pad: u32,
}

/// The stages of one custom shader, compiled from its HLSL translation.
struct CustomPipeline {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
}

/// Everything custom shaders draw with: a raw buffer of the frame's instances, since naga reads
/// storage buffers as `ByteAddressBuffer`, the two constant buffers the prelude reads, and a
/// pipeline per shader, compiled the first time a frame draws it.
struct CustomShaders {
    buffer: Option<ID3D11Buffer>,
    view: Option<ID3D11ShaderResourceView>,
    /// How many instances the buffer holds.
    capacity: usize,
    globals: Option<ID3D11Buffer>,
    constants: Option<ID3D11Buffer>,
    blend_state: ID3D11BlendState,
    /// A shader that failed to compile is kept as `None`, so it is not compiled again every
    /// frame.
    pipelines: FxHashMap<ShaderId, Option<CustomPipeline>>,
}

impl CustomShaders {
    fn new(device: &ID3D11Device) -> Result<Self> {
        Ok(Self {
            buffer: None,
            view: None,
            capacity: 0,
            globals: create_constant_buffer::<CustomShaderGlobals>(device)?,
            constants: create_constant_buffer::<NagaConstants>(device)?,
            blend_state: create_blend_state(device)?,
            pipelines: FxHashMap::default(),
        })
    }

    fn update_buffer(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        data: &[ShaderQuad],
    ) -> Result<()> {
        if self.capacity < data.len() || self.buffer.is_none() {
            let element_size = std::mem::size_of::<ShaderQuad>();
            let required_size = std::mem::size_of_val(data);
            anyhow::ensure!(
                required_size <= MAX_INSTANCE_BUFFER_SIZE,
                "custom shader buffer needs {required_size} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
            );
            let capacity = data
                .len()
                .next_power_of_two()
                .max(16)
                .min(MAX_INSTANCE_BUFFER_SIZE / element_size);
            let buffer = create_raw_buffer(device, element_size * capacity)?;
            self.view = create_raw_buffer_view(device, &buffer, element_size * capacity)?;
            self.buffer = Some(buffer);
            self.capacity = capacity;
        }
        let buffer = self
            .buffer
            .as_ref()
            .context("custom shader buffer missing")?;
        update_buffer(device_context, buffer, data)
    }

    /// Draws `count` instances of `shader` from `first` on, or nothing when the shader does not
    /// compile on this device.
    fn draw(
        &mut self,
        device: &ID3D11Device,
        device_context: &ID3D11DeviceContext,
        shader: ShaderId,
        viewport_size: [f32; 2],
        first: u32,
        count: u32,
    ) -> Result<()> {
        anyhow::ensure!(
            (first + count) as usize <= self.capacity,
            "DirectX instance range exceeds the custom shader buffer"
        );
        let pipeline = self.pipelines.entry(shader).or_insert_with(|| {
            compile_custom_pipeline(device, shader)
                .inspect_err(|error| log::error!("{error:#}"))
                .ok()
        });
        let Some(pipeline) = pipeline else {
            return Ok(());
        };

        // Quads blend straight alpha here, so the prelude leaves its colour unpremultiplied.
        let globals = self
            .globals
            .as_ref()
            .context("custom shader globals missing")?;
        update_buffer(
            device_context,
            globals,
            &[CustomShaderGlobals {
                viewport_size,
                premultiplied_alpha: 0,
                pad: 0,
            }],
        )?;
        let constants = self
            .constants
            .as_ref()
            .context("custom shader constants missing")?;
        update_buffer(
            device_context,
            constants,
            &[NagaConstants {
                first_vertex: 0,
                first_instance: first as i32,
                other: 0,
                pad: 0,
            }],
        )?;

        let globals_slot = gpui::HlslShader::GLOBALS_REGISTER;
        let constants_slot = gpui::HlslShader::CONSTANTS_REGISTER;
        let instances_slot = gpui::HlslShader::INSTANCES_REGISTER;
        unsafe {
            device_context.VSSetConstantBuffers(globals_slot, Some(slice::from_ref(&self.globals)));
            device_context.PSSetConstantBuffers(globals_slot, Some(slice::from_ref(&self.globals)));
            device_context
                .VSSetConstantBuffers(constants_slot, Some(slice::from_ref(&self.constants)));
            device_context
                .PSSetConstantBuffers(constants_slot, Some(slice::from_ref(&self.constants)));
            device_context.VSSetShaderResources(instances_slot, Some(slice::from_ref(&self.view)));
            device_context.PSSetShaderResources(instances_slot, Some(slice::from_ref(&self.view)));
            device_context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            device_context.VSSetShader(&pipeline.vertex, None);
            device_context.PSSetShader(&pipeline.fragment, None);
            device_context.OMSetBlendState(&self.blend_state, None, 0xFFFFFFFF);
            device_context.DrawInstanced(4, count, 0, 0);
        }
        Ok(())
    }
}

/// Draws opaque rectangles ahead of everything else, writing depth so that
/// later passes skip the pixels they cover.
struct OpaqueQuadPipeline {
    vertex: ID3D11VertexShader,
    fragment: ID3D11PixelShader,
    blend_state: ID3D11BlendState,
    depth_stencil_state: ID3D11DepthStencilState,
}

impl OpaqueQuadPipeline {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let vertex = create_vertex_shader(
            device,
            shader_bytes(ShaderModule::OpaqueQuad, ShaderStage::Vertex)?,
        )?;
        let fragment = create_fragment_shader(
            device,
            shader_bytes(ShaderModule::OpaqueQuad, ShaderStage::Fragment)?,
        )?;
        Ok(OpaqueQuadPipeline {
            vertex,
            fragment,
            blend_state: create_opaque_blend_state(device)?,
            depth_stencil_state: create_depth_stencil_state(device, D3D11_DEPTH_WRITE_MASK_ALL)?,
        })
    }

    /// Draws every quad, last first. The vertex shader drops all but opaque
    /// rectangles.
    fn draw(
        &self,
        device_context: &ID3D11DeviceContext,
        quad_pipeline: &PipelineState<Quad>,
        batch_params_buffer: &ID3D11Buffer,
        quad_count: u32,
    ) -> Result<()> {
        if quad_count == 0 {
            return Ok(());
        }
        quad_pipeline.ensure_range(0, quad_count)?;
        // Drawing front to back lets the depth test skip pixels that a later
        // quad already covers.
        update_batch_start(device_context, batch_params_buffer, quad_count - 1, 1.)?;
        set_pipeline_state(
            device_context,
            slice::from_ref(&quad_pipeline.instances.view),
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            &self.vertex,
            &self.fragment,
            &self.blend_state,
            &self.depth_stencil_state,
        );
        unsafe { device_context.DrawInstanced(4, quad_count, 0, 0) };
        Ok(())
    }
}

/// Translates a custom shader to HLSL and compiles both of its stages for shader model 5.0,
/// which needs a device of feature level 11 or above.
fn compile_custom_pipeline(device: &ID3D11Device, shader: ShaderId) -> Result<CustomPipeline> {
    let program = gpui::shader_program(shader)
        .with_context(|| format!("custom shader {} was never registered", shader.0))?;
    anyhow::ensure!(
        unsafe { device.GetFeatureLevel() }.0 >= D3D_FEATURE_LEVEL_11_0.0,
        "custom shader `{}` needs Direct3D feature level 11",
        program.label
    );
    let hlsl = program.to_hlsl()?;
    let vertex = compile_hlsl(&hlsl.source, &hlsl.vertex_entry, "vs_5_0", &program.label)?;
    let fragment = compile_hlsl(&hlsl.source, &hlsl.fragment_entry, "ps_5_0", &program.label)?;
    Ok(CustomPipeline {
        vertex: create_vertex_shader(device, blob_bytes(&vertex))?,
        fragment: create_fragment_shader(device, blob_bytes(&fragment))?,
    })
}

/// Compiles one entry point of HLSL source with the system's `d3dcompiler_47.dll`.
fn compile_hlsl(
    source: &str,
    entry: &str,
    target: &str,
    label: &str,
) -> Result<windows::Win32::Graphics::Direct3D::ID3DBlob> {
    use windows::Win32::Graphics::Direct3D::{
        Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile},
        ID3DInclude,
    };
    use windows::core::PCSTR;

    let entry = std::ffi::CString::new(entry)?;
    let target = std::ffi::CString::new(target)?;
    let name = std::ffi::CString::new(label)?;
    let mut code = None;
    let mut errors = None;
    let result = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::from_raw(name.as_ptr().cast()),
            None,
            None::<&ID3DInclude>,
            PCSTR::from_raw(entry.as_ptr().cast()),
            PCSTR::from_raw(target.as_ptr().cast()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(error) = result {
        let message = errors
            .as_ref()
            .map(|errors| String::from_utf8_lossy(blob_bytes(errors)).into_owned())
            .unwrap_or_else(|| error.to_string());
        anyhow::bail!("custom shader `{label}` failed to compile: {message}");
    }
    code.context("the shader compiler returned no bytecode")
}

fn blob_bytes(blob: &windows::Win32::Graphics::Direct3D::ID3DBlob) -> &[u8] {
    unsafe { slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()) }
}

impl Drop for D3D11Renderer {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        if let Some(devices) = &self.devices {
            report_live_objects(&devices.device).ok();
        }
    }
}

/// Attaches a window's composition swap chain to the window, if it uses DirectComposition.
fn create_direct_composition(
    devices: &DirectXRendererDevices,
    resources: &DirectXResources,
    target: RenderTargetKind,
) -> Result<Option<DirectComposition>> {
    let RenderTargetKind::Window {
        hwnd,
        disable_direct_composition: false,
        ..
    } = target
    else {
        return Ok(None);
    };
    let dxgi_device = devices
        .dxgi_device
        .as_ref()
        .context("DirectComposition needs a DXGI device")?;
    let swap_chain = resources
        .swap_chain
        .as_ref()
        .context("DirectComposition needs a swap chain")?;
    let composition =
        DirectComposition::new(dxgi_device, hwnd).context("Creating DirectComposition")?;
    composition
        .set_swap_chain(swap_chain)
        .context("Setting swap chain for DirectComposition")?;
    Ok(Some(composition))
}

/// The color a window's frame starts from before the scene is drawn.
fn clear_color(background_appearance: WindowBackgroundAppearance) -> [f32; 4] {
    match background_appearance {
        WindowBackgroundAppearance::Opaque => [1.0f32; 4],
        _ => [0.0f32; 4],
    }
}

#[inline]
fn get_comp_device(dxgi_device: &IDXGIDevice) -> Result<IDCompositionDevice> {
    Ok(unsafe { DCompositionCreateDevice(dxgi_device)? })
}

fn create_swap_chain_for_composition(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    width: u32,
    height: u32,
    opaque: bool,
) -> Result<IDXGISwapChain1> {
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFER_COUNT as u32,
        // Composition SwapChains only support the DXGI_SCALING_STRETCH Scaling.
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: match opaque {
            true => DXGI_ALPHA_MODE_IGNORE,
            false => DXGI_ALPHA_MODE_PREMULTIPLIED,
        },
        Flags: 0,
    };
    Ok(unsafe { dxgi_factory.CreateSwapChainForComposition(device, &desc, None)? })
}

fn create_swap_chain(
    dxgi_factory: &IDXGIFactory6,
    device: &ID3D11Device,
    hwnd: HWND,
    width: u32,
    height: u32,
) -> Result<IDXGISwapChain1> {
    use windows::Win32::Graphics::Dxgi::DXGI_MWA_NO_ALT_ENTER;

    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: RENDER_TARGET_FORMAT,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: BUFFER_COUNT as u32,
        Scaling: DXGI_SCALING_NONE,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
        AlphaMode: DXGI_ALPHA_MODE_IGNORE,
        Flags: 0,
    };
    let swap_chain =
        unsafe { dxgi_factory.CreateSwapChainForHwnd(device, hwnd, &desc, None, None) }?;
    unsafe { dxgi_factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) }?;
    Ok(swap_chain)
}

#[inline]
fn create_resources(
    devices: &DirectXRendererDevices,
    swap_chain: Option<&IDXGISwapChain1>,
    width: u32,
    height: u32,
) -> Result<(
    ID3D11Texture2D,
    Option<ID3D11RenderTargetView>,
    Option<ID3D11Texture2D>,
    Option<ID3D11DepthStencilView>,
    D3D11_VIEWPORT,
)> {
    let (render_target, render_target_view) =
        create_render_target_and_its_view(swap_chain, &devices.device, width, height)?;
    let (depth_stencil_texture, depth_stencil_view) = match DEPTH_PREPASS {
        true => {
            let (texture, view) =
                create_depth_stencil_texture_and_view(&devices.device, width, height)?;
            (Some(texture), view)
        }
        false => (None, None),
    };
    let viewport = set_viewport(&devices.device_context, width as f32, height as f32);
    Ok((
        render_target,
        render_target_view,
        depth_stencil_texture,
        depth_stencil_view,
        viewport,
    ))
}

#[inline]
fn create_render_target_and_its_view(
    swap_chain: Option<&IDXGISwapChain1>,
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<(ID3D11Texture2D, Option<ID3D11RenderTargetView>)> {
    let render_target: ID3D11Texture2D = match swap_chain {
        Some(swap_chain) => unsafe { swap_chain.GetBuffer(0) }?,
        None => {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: RENDER_TARGET_FORMAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let mut texture = None;
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
            texture.context("creating offscreen render target")?
        }
    };
    let mut render_target_view = None;
    unsafe { device.CreateRenderTargetView(&render_target, None, Some(&mut render_target_view))? };
    Ok((render_target, render_target_view))
}

#[inline]
fn set_viewport(device_context: &ID3D11DeviceContext, width: f32, height: f32) -> D3D11_VIEWPORT {
    let viewport = [D3D11_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: width,
        Height: height,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    }];
    unsafe { device_context.RSSetViewports(Some(&viewport)) };
    viewport[0]
}

#[inline]
fn create_depth_stencil_texture_and_view(
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<(ID3D11Texture2D, Option<ID3D11DepthStencilView>)> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_D32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_DEPTH_STENCIL.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.unwrap()
    };
    let mut view = None;
    unsafe { device.CreateDepthStencilView(&texture, None, Some(&mut view))? };
    Ok((texture, view))
}

#[inline]
fn create_rasterizer_state(device: &ID3D11Device) -> Result<ID3D11RasterizerState> {
    let desc = D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: D3D11_CULL_NONE,
        FrontCounterClockwise: false.into(),
        DepthBias: 0,
        DepthBiasClamp: 0.0,
        SlopeScaledDepthBias: 0.0,
        DepthClipEnable: true.into(),
        ScissorEnable: true.into(),
        MultisampleEnable: true.into(),
        AntialiasedLineEnable: false.into(),
    };
    let mut state = None;
    // SAFETY: the descriptor and output slot are valid for the duration of the call.
    unsafe { device.CreateRasterizerState(&desc, Some(&mut state))? };
    state.context("Creating rasterizer state returned no state")
}

// https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ns-d3d11-d3d11_blend_desc
#[inline]
fn create_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

/// Layers arrive already multiplied by their own alpha, so their colour must not be scaled again.
#[inline]
fn create_blend_state_premultiplied(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

/// Mixes a backdrop into what it covers in one blend, `dst = src0 + dst * (1 - src1.a)`, with
/// `src0` the blurred copy already scaled by the mix amount and `src1.a` that amount. Colour and
/// alpha mix alike, so a see-through window stays as clear as it was. A punch draw and an
/// additive draw would each round to the 8-bit target and leave lines across a flat colour.
#[inline]
fn create_blend_state_backdrop(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC1_ALPHA;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC1_ALPHA;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

/// Blur and blit passes own every pixel they touch.
#[inline]
fn create_blend_state_opaque(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = false.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_render_texture(device: &ID3D11Device, width: u32, height: u32) -> Result<RenderTexture> {
    let texture = unsafe {
        let mut output = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width.max(1),
            Height: height.max(1),
            MipLevels: 1,
            ArraySize: 1,
            Format: RENDER_TARGET_FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        device.CreateTexture2D(&desc, None, Some(&mut output))?;
        output.unwrap()
    };
    let mut view = None;
    let mut source = None;
    unsafe {
        device.CreateRenderTargetView(&texture, None, Some(&mut view))?;
        device.CreateShaderResourceView(&texture, None, Some(&mut source))?;
    }

    Ok(RenderTexture {
        texture,
        view,
        source,
    })
}

/// Copies the pixels `region` of an offscreen target, given as left, top, width and height, into
/// `onto`, which has that size, or into a texture of its own.
fn copy_part(
    devices: &DirectXRendererDevices,
    from: &ID3D11Texture2D,
    [left, top, width, height]: [u32; 4],
    onto: Option<ID3D11Texture2D>,
) -> Result<ID3D11Texture2D> {
    let copy = match onto {
        Some(copy) => copy,
        None => create_copy(&devices.device, width, height, RENDER_TARGET_FORMAT)?,
    };
    let part = D3D11_BOX {
        left,
        top,
        front: 0,
        right: left + width,
        bottom: top + height,
        back: 1,
    };
    // SAFETY: Both textures belong to the device and share a format, the region lies within the
    // target and the copy has its size.
    unsafe {
        devices
            .device_context
            .CopySubresourceRegion(&copy, 0, 0, 0, 0, from, 0, Some(&part))
    };
    Ok(copy)
}

/// Makes a texture that only holds a copy of `width` by `height` pixels of an offscreen target.
fn create_copy(
    device: &ID3D11Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> Result<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let mut texture = None;
    // SAFETY: The description is valid and the texture is written to a live local.
    unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture)) }
        .context("Creating a kept copy")?;
    texture.context("missing kept copy")
}

/// The area two spans cover together, where one with nothing in it counts for nothing.
fn union(a: Bounds<ScaledPixels>, b: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
    match (a.is_empty(), b.is_empty()) {
        (true, _) => b,
        (_, true) => a,
        _ => a.union(&b),
    }
}

fn create_opaque_blend_state(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = false.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8;
    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_depth_stencil_state(
    device: &ID3D11Device,
    write_mask: D3D11_DEPTH_WRITE_MASK,
) -> Result<ID3D11DepthStencilState> {
    let stencil_op = D3D11_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D11_STENCIL_OP_KEEP,
        StencilDepthFailOp: D3D11_STENCIL_OP_KEEP,
        StencilPassOp: D3D11_STENCIL_OP_KEEP,
        StencilFunc: D3D11_COMPARISON_ALWAYS,
    };
    let desc = D3D11_DEPTH_STENCIL_DESC {
        DepthEnable: DEPTH_PREPASS.into(),
        DepthWriteMask: write_mask,
        DepthFunc: D3D11_COMPARISON_GREATER,
        StencilEnable: false.into(),
        StencilReadMask: D3D11_DEFAULT_STENCIL_READ_MASK as u8,
        StencilWriteMask: D3D11_DEFAULT_STENCIL_WRITE_MASK as u8,
        FrontFace: stencil_op,
        BackFace: stencil_op,
    };
    unsafe {
        let mut state = None;
        device.CreateDepthStencilState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_blend_state_for_subpixel_rendering(device: &ID3D11Device) -> Result<ID3D11BlendState> {
    let mut desc = D3D11_BLEND_DESC::default();
    desc.RenderTarget[0].BlendEnable = true.into();
    desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC1_COLOR;
    desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC1_COLOR;
    // It does not make sense to draw transparent subpixel-rendered text, since it cannot be meaningfully alpha-blended onto anything else.
    desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    desc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
    desc.RenderTarget[0].RenderTargetWriteMask =
        D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8 & !D3D11_COLOR_WRITE_ENABLE_ALPHA.0 as u8;

    unsafe {
        let mut state = None;
        device.CreateBlendState(&desc, Some(&mut state))?;
        Ok(state.unwrap())
    }
}

#[inline]
fn create_vertex_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11VertexShader> {
    unsafe {
        let mut shader = None;
        device.CreateVertexShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_fragment_shader(device: &ID3D11Device, bytes: &[u8]) -> Result<ID3D11PixelShader> {
    unsafe {
        let mut shader = None;
        device.CreatePixelShader(bytes, None, Some(&mut shader))?;
        Ok(shader.unwrap())
    }
}

#[inline]
fn create_constant_buffer<T>(device: &ID3D11Device) -> Result<Option<ID3D11Buffer>> {
    const { assert!(std::mem::size_of::<T>() != 0 && std::mem::size_of::<T>().is_multiple_of(16)) };
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: std::mem::size_of::<T>() as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer)
}

#[inline]
fn create_buffer(
    device: &ID3D11Device,
    element_size: usize,
    buffer_size: usize,
) -> Result<ID3D11Buffer> {
    let byte_width = element_size
        .checked_mul(buffer_size)
        .and_then(|size| u32::try_from(size).ok())
        .context("structured buffer size overflows u32")?;
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: u32::try_from(element_size)
            .context("structured buffer stride overflows u32")?,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    Ok(buffer.unwrap())
}

/// A buffer shaders read as a `ByteAddressBuffer`, written from the CPU every frame.
fn create_raw_buffer(device: &ID3D11Device, size: usize) -> Result<ID3D11Buffer> {
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: size as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
        StructureByteStride: 0,
    };
    let mut buffer = None;
    unsafe { device.CreateBuffer(&desc, None, Some(&mut buffer)) }?;
    buffer.context("the device returned no buffer")
}

fn create_raw_buffer_view(
    device: &ID3D11Device,
    buffer: &ID3D11Buffer,
    size: usize,
) -> Result<Option<ID3D11ShaderResourceView>> {
    let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D11_SRV_DIMENSION_BUFFEREX,
        Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
            BufferEx: D3D11_BUFFEREX_SRV {
                FirstElement: 0,
                NumElements: (size / 4) as u32,
                Flags: D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32,
            },
        },
    };
    let mut view = None;
    unsafe { device.CreateShaderResourceView(buffer, Some(&desc), Some(&mut view)) }?;
    Ok(view)
}

#[inline]
fn create_buffer_view(
    device: &ID3D11Device,
    buffer: &ID3D11Buffer,
) -> Result<Option<ID3D11ShaderResourceView>> {
    let mut view = None;
    unsafe { device.CreateShaderResourceView(buffer, None, Some(&mut view)) }?;
    Ok(view)
}

#[inline]
fn update_buffer<T>(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    data: &[T],
) -> Result<()> {
    unsafe {
        let mut dest = std::mem::zeroed();
        device_context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut dest))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), dest.pData as _, data.len());
        device_context.Unmap(buffer, 0);
    }
    Ok(())
}

#[inline]
fn update_batch_start(
    device_context: &ID3D11DeviceContext,
    buffer: &ID3D11Buffer,
    first_instance: u32,
    shrink: f32,
) -> Result<()> {
    update_buffer(
        device_context,
        buffer,
        &[BatchParams {
            start_index: first_instance,
            shrink,
            _padding: [0; 2],
        }],
    )
}

#[inline]
fn set_pipeline_state(
    device_context: &ID3D11DeviceContext,
    buffer_view: &[Option<ID3D11ShaderResourceView>],
    topology: D3D_PRIMITIVE_TOPOLOGY,
    vertex_shader: &ID3D11VertexShader,
    fragment_shader: &ID3D11PixelShader,
    blend_state: &ID3D11BlendState,
    depth_stencil_state: &ID3D11DepthStencilState,
) {
    unsafe {
        device_context.VSSetShaderResources(1, Some(buffer_view));
        device_context.PSSetShaderResources(1, Some(buffer_view));
        device_context.IASetPrimitiveTopology(topology);
        device_context.VSSetShader(vertex_shader, None);
        device_context.PSSetShader(fragment_shader, None);
        device_context.OMSetBlendState(blend_state, None, 0xFFFFFFFF);
        device_context.OMSetDepthStencilState(depth_stencil_state, 0);
    }
}

#[cfg(debug_assertions)]
fn report_live_objects(device: &ID3D11Device) -> Result<()> {
    let debug_device: ID3D11Debug = device.cast()?;
    unsafe {
        debug_device.ReportLiveDeviceObjects(D3D11_RLDO_DETAIL)?;
    }
    Ok(())
}

const BUFFER_COUNT: usize = 3;

pub(crate) mod shader_resources {
    use anyhow::Result;

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderModule {
        Backdrop,
        /// Fragment only. `vertex_source` sends it to `Backdrop` for a vertex stage.
        BackdropSoft,
        Gaussian,
        PyramidDown,
        /// Fragment only. `vertex_source` sends it to `PyramidDown` for a vertex stage.
        PyramidUp,
        Blit,
        Mask,
        /// Fragment only. `vertex_source` sends it to `Mask` for a vertex stage.
        Layer,
        Quad,
        OpaqueQuad,
        Shadow,
        Underline,
        PathTile,
        MonochromeSprite,
        SubpixelSprite,
        /// Fragment only. `vertex_source` sends it to `SubpixelSprite` for a vertex stage.
        SubpixelSpriteLayered,
        PolychromeSprite,
    }

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub(crate) enum ShaderStage {
        Vertex,
        Fragment,
    }

    impl ShaderModule {
        /// Where the vertex stage of this module comes from. A fragment-only module borrows
        /// another's, so asking it for a vertex shader answers with that one.
        fn vertex_source(self) -> ShaderModule {
            match self {
                ShaderModule::BackdropSoft => ShaderModule::Backdrop,
                ShaderModule::Layer => ShaderModule::Mask,
                ShaderModule::PyramidUp => ShaderModule::PyramidDown,
                ShaderModule::SubpixelSpriteLayered => ShaderModule::SubpixelSprite,
                module => module,
            }
        }
    }

    macro_rules! compiled_shader {
        ($name:literal) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".cso"))
        };
    }

    pub(crate) fn shader_bytes(module: ShaderModule, stage: ShaderStage) -> Result<&'static [u8]> {
        let module = match stage {
            ShaderStage::Vertex => module.vertex_source(),
            ShaderStage::Fragment => module,
        };
        let bytes: &'static [u8] = match (module, stage) {
            (ShaderModule::Backdrop, ShaderStage::Vertex) => compiled_shader!("backdrop_vs"),
            (ShaderModule::Backdrop, ShaderStage::Fragment) => compiled_shader!("backdrop_ps"),
            (ShaderModule::BackdropSoft, ShaderStage::Fragment) => {
                compiled_shader!("backdrop_soft_ps")
            }
            (ShaderModule::Gaussian, ShaderStage::Vertex) => compiled_shader!("gaussian_vs"),
            (ShaderModule::Gaussian, ShaderStage::Fragment) => compiled_shader!("gaussian_ps"),
            (ShaderModule::PyramidDown, ShaderStage::Vertex) => compiled_shader!("pyramid_down_vs"),
            (ShaderModule::PyramidDown, ShaderStage::Fragment) => {
                compiled_shader!("pyramid_down_ps")
            }
            (ShaderModule::PyramidUp, ShaderStage::Fragment) => compiled_shader!("pyramid_up_ps"),
            (ShaderModule::Blit, ShaderStage::Vertex) => compiled_shader!("blit_vs"),
            (ShaderModule::Blit, ShaderStage::Fragment) => compiled_shader!("blit_ps"),
            (ShaderModule::Mask, ShaderStage::Vertex) => compiled_shader!("mask_vs"),
            (ShaderModule::Mask, ShaderStage::Fragment) => compiled_shader!("mask_ps"),
            (ShaderModule::Layer, ShaderStage::Fragment) => compiled_shader!("layer_ps"),
            (ShaderModule::Quad, ShaderStage::Vertex) => compiled_shader!("quad_vs"),
            (ShaderModule::Quad, ShaderStage::Fragment) => compiled_shader!("quad_ps"),
            (ShaderModule::OpaqueQuad, ShaderStage::Vertex) => compiled_shader!("opaque_quad_vs"),
            (ShaderModule::OpaqueQuad, ShaderStage::Fragment) => compiled_shader!("opaque_quad_ps"),
            (ShaderModule::Shadow, ShaderStage::Vertex) => compiled_shader!("shadow_vs"),
            (ShaderModule::Shadow, ShaderStage::Fragment) => compiled_shader!("shadow_ps"),
            (ShaderModule::Underline, ShaderStage::Vertex) => compiled_shader!("underline_vs"),
            (ShaderModule::Underline, ShaderStage::Fragment) => compiled_shader!("underline_ps"),
            (ShaderModule::PathTile, ShaderStage::Vertex) => compiled_shader!("path_tile_vs"),
            (ShaderModule::PathTile, ShaderStage::Fragment) => compiled_shader!("path_tile_ps"),
            (ShaderModule::MonochromeSprite, ShaderStage::Vertex) => {
                compiled_shader!("monochrome_sprite_vs")
            }
            (ShaderModule::MonochromeSprite, ShaderStage::Fragment) => {
                compiled_shader!("monochrome_sprite_ps")
            }
            (ShaderModule::SubpixelSprite, ShaderStage::Vertex) => {
                compiled_shader!("subpixel_sprite_vs")
            }
            (ShaderModule::SubpixelSprite, ShaderStage::Fragment) => {
                compiled_shader!("subpixel_sprite_ps")
            }
            (ShaderModule::SubpixelSpriteLayered, ShaderStage::Fragment) => {
                compiled_shader!("subpixel_sprite_layered_ps")
            }
            (ShaderModule::PolychromeSprite, ShaderStage::Vertex) => {
                compiled_shader!("polychrome_sprite_vs")
            }
            (ShaderModule::PolychromeSprite, ShaderStage::Fragment) => {
                compiled_shader!("polychrome_sprite_ps")
            }
            (
                ShaderModule::BackdropSoft
                | ShaderModule::Layer
                | ShaderModule::PyramidUp
                | ShaderModule::SubpixelSpriteLayered,
                ShaderStage::Vertex,
            ) => unreachable!("vertex_source sends a fragment-only module to its vertex stage"),
        };
        // The build script emits empty placeholders when it cannot run fxc.exe.
        anyhow::ensure!(
            !bytes.is_empty(),
            "gpui_renderer_d3d11 was built without compiled shaders; see build.rs"
        );
        Ok(bytes)
    }
}

/// A linear sampler that treats coordinates outside a texture with `address`.
fn create_sampler(
    device: &ID3D11Device,
    address: D3D11_TEXTURE_ADDRESS_MODE,
) -> Result<Option<ID3D11SamplerState>> {
    let desc = D3D11_SAMPLER_DESC {
        Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: address,
        AddressV: address,
        AddressW: address,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D11_COMPARISON_ALWAYS,
        BorderColor: [0.0; 4],
        MinLOD: 0.0,
        MaxLOD: D3D11_FLOAT32_MAX,
    };
    let mut output = None;
    unsafe { device.CreateSamplerState(&desc, Some(&mut output))? };
    Ok(output)
}

/// The size in texels of a target `shrink` times smaller than the frame, rounded up so the level
/// covers the whole frame. Blur levels are made at exactly this size, so every pass draws over
/// the whole texture and no row or column is left unwritten at the frame's edge.
fn level_size(viewport: &D3D11_VIEWPORT, shrink: u32) -> (u32, u32) {
    (
        (viewport.Width as u32).div_ceil(shrink),
        (viewport.Height as u32).div_ceil(shrink),
    )
}

#[cfg(test)]
#[path = "../../gpui/src/backdrop_test_fixture.rs"]
mod render_fixture;

#[cfg(test)]
fn with_test_renderer<T>(f: impl FnOnce(&mut D3D11Renderer) -> Result<T>) -> Result<T> {
    use windows::Win32::UI::WindowsAndMessaging::*;
    use windows::core::w;
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE::default(),
            w!("STATIC"),
            w!("render fixture"),
            WS_POPUP,
            0,
            0,
            64,
            64,
            None,
            None,
            None,
            None,
        )?
    };
    let result = (|| {
        let devices = DirectXDevices::new()?;
        let font_rendering_params = FontRenderingParams {
            gamma_ratios: gpui::get_gamma_correction_ratios(1.8),
            grayscale_enhanced_contrast: 1.0,
            subpixel_enhanced_contrast: 0.5,
            is_bgr: false,
        };
        let mut renderer = D3D11Renderer::new(
            hwnd,
            &devices,
            true,
            font_rendering_params,
            Arc::new(AtomicBool::new(false)),
        )?;
        f(&mut renderer)
    })();
    unsafe {
        DestroyWindow(hwnd)?;
    }
    result
}

#[cfg(test)]
#[::core::prelude::v1::test]
fn render_fixture_cases() -> anyhow::Result<()> {
    with_test_renderer(|renderer| {
        // The DirectX renderer ignores `Scene::overscan`, so a backdrop at the right or bottom
        // edge blurs only what lies inside the window. Microsoft's own adapters (WARP and the
        // Basic Render Driver, vendor 0x1414) blend into an 8-bit target one rounded product at
        // a time, so even a single dual-source mix leaves a veil over a flat page a level off in
        // places there.
        let devices = renderer.devices.as_ref().context("devices missing")?;
        let adapter = unsafe { devices.adapter.GetDesc1() }?;
        eprintln!(
            "adapter {:#x}: {}",
            adapter.VendorId,
            String::from_utf16_lossy(&adapter.Description).trim_end_matches('\0')
        );
        let known_failures: &[&str] = match adapter.VendorId == 0x1414
            || adapter.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
        {
            true => &["overscan", "flat_veil_light", "flat_veil_clear"],
            false => &["overscan"],
        };
        render_fixture::run("", known_failures, |scene, size| {
            renderer.resize(size);
            let first = renderer.render_to_image(scene, WindowBackgroundAppearance::Opaque)?;
            // The second frame keeps its blurs and the third draws from them.
            renderer.render_to_image(scene, WindowBackgroundAppearance::Opaque)?;
            let kept = renderer.render_to_image(scene, WindowBackgroundAppearance::Opaque)?;
            anyhow::ensure!(first == kept, "a frame drawn from kept blurs differs");
            Ok(kept)
        })
    })
}

#[cfg(test)]
mod backdrop_mix {
    use super::*;

    fn rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(x), ScaledPixels(y)),
            size(ScaledPixels(width), ScaledPixels(height)),
        )
    }

    fn quad(bounds: Bounds<ScaledPixels>, color: Hsla) -> Quad {
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
            corner_smoothing: 0.,
            pad: 0,
        }
    }

    fn backdrop(
        bounds: Bounds<ScaledPixels>,
        blur: f32,
        opacity: f32,
        mask: Bounds<ScaledPixels>,
    ) -> Backdrop {
        Backdrop {
            blur,
            opacity,
            bounds,
            content_mask: ContentMask { bounds: mask },
            saturation: 1.,
            ..Backdrop::default()
        }
    }

    fn scene(
        under: impl IntoIterator<Item = Quad>,
        backdrops: impl IntoIterator<Item = Backdrop>,
    ) -> Scene {
        let mut scene = Scene::default();
        for quad in under {
            scene.insert_primitive(quad);
        }
        for backdrop in backdrops {
            scene.insert_primitive(backdrop);
        }
        scene.finish();
        scene
    }

    fn render(
        scenes: &[(Scene, Size<DevicePixels>, WindowBackgroundAppearance)],
    ) -> Result<Vec<image::RgbaImage>> {
        with_test_renderer(|renderer| {
            scenes
                .iter()
                .map(|(scene, size, appearance)| {
                    renderer.resize(*size);
                    renderer
                        .render_to_image(scene, *appearance)
                        .map(super::render_fixture::rgba)
                })
                .collect()
        })
    }

    #[::core::prelude::v1::test]
    fn partial_opacity_backdrop_mixes_blur_linearly() -> Result<()> {
        let full = rect(0., 0., 64., 64.);
        let frame = size(DevicePixels(64), DevicePixels(64));
        let split = |opacity: f32| {
            let under = [
                quad(rect(0., 0., 32., 64.), rgb(0x000000).into()),
                quad(rect(32., 0., 32., 64.), rgb(0xffffff).into()),
            ];
            let haze = (opacity > 0.).then(|| backdrop(rect(0., 16., 64., 32.), 3., opacity, full));
            (
                scene(under, haze),
                frame,
                WindowBackgroundAppearance::Opaque,
            )
        };
        let images = render(&[split(0.), split(1.), split(0.5)])?;
        let (plain, blurred, half) = (&images[0], &images[1], &images[2]);
        for y in 16..48 {
            for x in 0..64 {
                let (a, b, c) = (
                    plain.get_pixel(x, y).0,
                    blurred.get_pixel(x, y).0,
                    half.get_pixel(x, y).0,
                );
                for channel in 0..4 {
                    let mid = (f32::from(a[channel]) + f32::from(b[channel])) / 2.;
                    anyhow::ensure!(
                        (f32::from(c[channel]) - mid).abs() <= 1.,
                        "({x}, {y}): half {c:?} is not halfway between {a:?} and {b:?}"
                    );
                }
            }
        }
        let edge = blurred.get_pixel(31, 32).0[0];
        anyhow::ensure!(
            (40..216).contains(&edge),
            "full blur left edge unblurred at {edge}"
        );
        Ok(())
    }

    #[::core::prelude::v1::test]
    fn rounded_backdrop_preserves_outside_corners() -> Result<()> {
        let full = rect(0., 0., 64., 64.);
        let frame = size(DevicePixels(64), DevicePixels(64));
        let stripes = || {
            (0..8).map(|stripe| {
                let color = match stripe % 2 {
                    0 => rgb(0x202020),
                    _ => rgb(0xe0e0e0),
                };
                quad(rect(stripe as f32 * 8., 0., 8., 64.), color.into())
            })
        };
        let rounded = Backdrop {
            corner_radii: Corners::all(ScaledPixels(16.)),
            ..backdrop(rect(8., 8., 48., 48.), 4., 1., full)
        };
        let images = render(&[
            (
                scene(stripes(), []),
                frame,
                WindowBackgroundAppearance::Opaque,
            ),
            (
                scene(stripes(), [rounded]),
                frame,
                WindowBackgroundAppearance::Opaque,
            ),
        ])?;
        let (plain, hazy) = (&images[0], &images[1]);
        for (x, y) in [(9, 9), (54, 9), (9, 54), (54, 54)] {
            anyhow::ensure!(
                hazy.get_pixel(x, y) == plain.get_pixel(x, y),
                "({x}, {y}) outside corner changed from {:?} to {:?}",
                plain.get_pixel(x, y).0,
                hazy.get_pixel(x, y).0
            );
        }
        let inside = hazy.get_pixel(20, 32).0[0];
        anyhow::ensure!(
            plain.get_pixel(20, 32).0[0].abs_diff(inside) > 20,
            "inside corner curve was not blurred ({inside})"
        );
        Ok(())
    }

    #[::core::prelude::v1::test]
    fn clipped_backdrop_mixes_with_its_layer() -> Result<()> {
        let full = rect(0., 0., 64., 64.);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(full, rgb(0xff0000).into()));
        scene.push_filter(full, full.center(), full, Filter::default());
        scene.insert_primitive(quad(rect(0., 0., 32., 64.), rgb(0x0000ff).into()));
        scene.insert_primitive(Backdrop {
            corner_radii: Corners::all(ScaledPixels(8.)),
            ..backdrop(rect(-8., -8., 80., 80.), 12., 0.5, rect(-4., 16., 52., 32.))
        });
        scene.pop_filter();
        scene.finish();

        let frame = size(DevicePixels(64), DevicePixels(64));
        let images = render(&[(scene, frame, WindowBackgroundAppearance::Opaque)])?;
        let image = &images[0];
        assert_eq!(image.get_pixel(31, 8).0, [0, 0, 255, 255]);
        assert_eq!(image.get_pixel(32, 8).0, [255, 0, 0, 255]);
        // At the split, half the original blue remains and the blur supplies some red.
        let [red, _, blue, _] = image.get_pixel(31, 32).0;
        assert!(
            red > 10 && blue > 128,
            "expected blue mixed with red, got {red}, {blue}"
        );
        Ok(())
    }

    #[::core::prelude::v1::test]
    fn transparent_backdrop_preserves_earlier_tint_in_a_paint_layer() -> Result<()> {
        let full = rect(0., 0., 64., 64.);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(full, rgb(0x000000).into()));
        scene.push_layer();
        scene.insert_primitive(Backdrop {
            tint: rgb(0xff0000).into(),
            tint_amount: 1.,
            ..backdrop(full, 3., 1., full)
        });
        scene.insert_primitive(backdrop(full, 3., 0., full));
        scene.pop_layer();
        scene.finish();

        let frame = size(DevicePixels(64), DevicePixels(64));
        let images = render(&[(scene, frame, WindowBackgroundAppearance::Opaque)])?;
        assert_eq!(images[0].get_pixel(32, 32).0, [255, 0, 0, 255]);
        Ok(())
    }

    #[::core::prelude::v1::test]
    fn kept_blurs_draw_what_a_fresh_blur_would() -> Result<()> {
        let full = rect(0., 0., 64., 64.);
        let frame = size(DevicePixels(64), DevicePixels(64));
        // A narrow blur, a wide one stacked on it and a separate one, over a ground that moves.
        let stacked = |shift: f32| {
            let under = std::iter::once(quad(full, rgb(0x204060).into()))
                .chain(std::iter::once(quad(
                    rect(8. + shift, 10., 20., 12.),
                    rgb(0xffc040).into(),
                )))
                .chain(std::iter::once(quad(
                    rect(40., 44., 8., 12.),
                    rgb(0x40ff80).into(),
                )));
            let backdrops = [
                backdrop(rect(0., 0., 64., 30.), 2., 0.7, full),
                backdrop(rect(0., 0., 64., 20.), 9., 0.8, full),
                backdrop(rect(30., 40., 30., 20.), 4., 1., full),
            ];
            scene(under, backdrops)
        };
        let opaque = WindowBackgroundAppearance::Opaque;
        let shifts = [0., 0., 0., 0., 5., 5., 5.];
        let (kept, blurred) = with_test_renderer(|renderer| {
            renderer.resize(frame);
            let mut images = Vec::new();
            let mut blurred = Vec::new();
            for shift in shifts {
                images.push(super::render_fixture::rgba(
                    renderer.render_to_image(&stacked(shift), opaque)?,
                ));
                let resources = renderer.resources.as_ref().context("resources missing")?;
                blurred.push(resources.backdrops.blurs());
            }
            Ok((images, blurred))
        })?;
        assert_eq!(blurred, [true, true, false, false, true, true, false]);
        for (shift, image) in shifts.into_iter().zip(&kept) {
            let fresh = render(&[(stacked(shift), frame, opaque)])?;
            assert!(*image == fresh[0], "a kept blur differs at shift {shift}");
        }
        Ok(())
    }

    /// Runs of backdrops stacked into a band that blurs ever more look as they do when each run
    /// blurs the frame on its own, and as they did once the band stands still and is kept.
    #[::core::prelude::v1::test]
    fn stacked_backdrops_look_like_runs_blurred_apart() -> Result<()> {
        const STRIPS: usize = 40;
        let full = rect(0., 0., 480., 400.);
        let frame = size(DevicePixels(480), DevicePixels(400));
        let opaque = WindowBackgroundAppearance::Opaque;
        let step = |at: f32| at.clamp(0., 1.).powi(2) * (3. - 2. * at.clamp(0., 1.));
        let deepening = move |depth: usize, across: f32| step((across - 0.2 * depth as f32) / 0.4);
        let steep = |across: f32| 1. - (1. - across.clamp(0., 1.)).powf(2.5);
        // The band under a page's pinned head and the one under the fullscreen controls.
        let bands: [(&[f32], &dyn Fn(usize, f32) -> f32); 2] = [
            (&[3.125, 6.25, 12.5, 25.], &deepening),
            (&[5., 15.], &move |run, across| match run {
                0 => steep(across * 3.),
                _ => steep(across),
            }),
        ];
        for (sigmas, strength) in bands {
            let stripes = (0..480).step_by(30).enumerate().flat_map(|(index, x)| {
                let color = [rgb(0xff0000), rgb(0x0000ff), rgb(0x00ff00)][index % 3];
                [
                    quad(rect(x as f32, 60., 15., 280.), color.into()),
                    quad(rect(x as f32, 100., 26., 4.), rgb(0x000000).into()),
                ]
            });
            let quads = std::iter::once(quad(full, rgb(0xffffff).into())).chain(stripes);
            let mut strips = Vec::new();
            for (run, sigma) in sigmas.iter().enumerate() {
                for strip in 0..STRIPS {
                    let across = 1. - (strip as f32 + 0.5) / STRIPS as f32;
                    let opacity = strength(run, across);
                    if opacity > 0. {
                        let bounds = rect(0., 40. + 5. * strip as f32, 480., 5.);
                        strips.push(backdrop(bounds, *sigma, opacity, full));
                    }
                }
            }
            let scene = scene(quads, strips);
            let draw = |unstacked: bool, frames: usize| {
                with_test_renderer(|renderer| {
                    renderer.resize(frame);
                    let resources = renderer.resources.as_mut().context("resources missing")?;
                    resources.backdrops.unstacked = unstacked;
                    (0..frames)
                        .map(|_| {
                            let image = renderer.render_to_image(&scene, opaque)?;
                            let resources =
                                renderer.resources.as_ref().context("resources missing")?;
                            let blurred = resources.backdrops.blurs();
                            Ok((super::render_fixture::rgba(image), blurred))
                        })
                        .collect::<Result<Vec<_>>>()
                })
            };
            let apart = draw(true, 1)?.remove(0).0;
            let frames = draw(false, 4)?;
            let stacked = &frames[0].0;
            let runs = sigmas.len();
            super::render_fixture::save(&format!("band_{runs}_apart"), &apart)?;
            super::render_fixture::save(&format!("band_{runs}_stacked"), stacked)?;
            let widest = apart
                .as_raw()
                .iter()
                .zip(stacked.as_raw())
                .map(|(apart, stacked)| apart.abs_diff(*stacked))
                .max()
                .unwrap_or_default();
            println!("stacked {sigmas:?}: at most {widest}/255 apart");
            anyhow::ensure!(widest > 0, "the stack was blurred run by run");
            // Stripes of full contrast right at the sharp edge of the band are the worst case.
            anyhow::ensure!(widest <= 20, "stacked runs differ by {widest}/255");
            // The first frame draws into blur targets nothing has used yet, and on an AMD adapter a
            // pixel of it lands a step from where every later frame puts it.
            let settled = &frames[1].0;
            let first = stacked
                .as_raw()
                .iter()
                .zip(settled.as_raw())
                .map(|(first, later)| first.abs_diff(*later))
                .max();
            anyhow::ensure!(first <= Some(1), "a still stack moves by {first:?}");
            for (index, (image, _)) in frames.iter().enumerate().skip(1) {
                anyhow::ensure!(image == settled, "frame {index} of a still stack differs");
            }
            anyhow::ensure!(!frames[3].1, "a still stack is kept");
        }
        Ok(())
    }

    /// The pixels of a layer that skip the mask come out as the mask would draw them, up to its
    /// faded edges and rounded corners.
    #[::core::prelude::v1::test]
    fn flat_parts_of_layers_draw_what_the_mask_does() -> Result<()> {
        let frame = size(DevicePixels(160), DevicePixels(160));
        let full = rect(0., 0., 160., 160.);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(full, rgb(0x203040).into()));
        let fades = Filter {
            fade_top: 9.5,
            fade_bottom: 14.,
            fade_right: 6.,
            opacity: 0.7,
            ..Filter::default()
        };
        let blurs = Filter {
            blur: 3.,
            fade_left: 12.,
            ..Filter::default()
        };
        let rounds = Filter {
            clip: rect(20., 100., 60., 40.),
            corners: Corners::all(ScaledPixels(10.)),
            ..Filter::default()
        };
        for (bounds, filter) in [
            (rect(6.5, 6., 90., 70.25), fades),
            (rect(90., 60., 70., 60.), blurs),
            (rect(20., 100., 60., 40.), rounds),
        ] {
            scene.push_filter(bounds, bounds.center(), full, filter);
            for row in 0..10 {
                let color = [rgb(0xffffff), rgb(0xff8040), rgb(0x40c0ff)][row % 3];
                let top = bounds.top().0 + row as f32 * 7.;
                scene.insert_primitive(quad(rect(bounds.left().0, top, 88., 4.), color.into()));
            }
            scene.pop_filter();
        }
        scene.finish();
        let draw = |masked: bool| {
            with_test_renderer(|renderer| {
                renderer.resize(frame);
                renderer.pipelines.masked = masked;
                let opaque = WindowBackgroundAppearance::Opaque;
                let image = renderer.render_to_image(&scene, opaque)?;
                Ok(super::render_fixture::rgba(image))
            })
        };
        assert!(draw(true)? == draw(false)?, "a flat part differs");
        Ok(())
    }

    #[::core::prelude::v1::test]
    fn kept_layers_draw_what_a_fresh_blur_would() -> Result<()> {
        let frame = size(DevicePixels(160), DevicePixels(160));
        let full = rect(0., 0., 160., 160.);
        // Two rows that share a blur, a wider blur, and a layer that only fades and never blurs.
        let rows = |shift: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(full, rgb(0x203040).into()));
            let mut row = |bounds, color, filter| {
                scene.push_filter(full, full.center(), full, filter);
                scene.insert_primitive(quad(bounds, color));
                scene.pop_filter();
            };
            let blurred = |blur| Filter {
                blur,
                ..Filter::default()
            };
            row(
                rect(6., 20. + shift, 24., 6.),
                rgb(0xffffff).into(),
                blurred(2.),
            );
            row(
                rect(6., 30. + shift, 30., 6.),
                rgb(0xff8040).into(),
                blurred(2.),
            );
            row(rect(40., 24., 16., 16.), rgb(0x40c0ff).into(), blurred(7.));
            row(
                rect(4., 50., 40., 10.),
                rgb(0xc0ff40).into(),
                Filter {
                    fade_top: 6.,
                    ..Filter::default()
                },
            );
            scene.finish();
            scene
        };
        let opaque = WindowBackgroundAppearance::Opaque;
        let shifts = [0., 0., 0., 1., 3., 3., 3.5, 3.5, 3.5];
        let (kept, reused) = with_test_renderer(|renderer| {
            renderer.resize(frame);
            let mut images = Vec::new();
            let mut reused = Vec::new();
            for shift in shifts {
                images.push(super::render_fixture::rgba(
                    renderer.render_to_image(&rows(shift), opaque)?,
                ));
                reused.push((0..4).filter(|group| renderer.reuses_layer(*group)).count());
            }
            Ok((images, reused))
        })?;
        assert_eq!(reused[..2], [0, 0], "nothing is kept before it stood still");
        assert_eq!(reused[2], 2, "both blurs are kept once they stood still");
        for (shift, image) in shifts.into_iter().zip(&kept) {
            let fresh = render(&[(rows(shift), frame, opaque)])?;
            let worst = image
                .as_raw()
                .iter()
                .zip(fresh[0].as_raw())
                .map(|(kept, fresh)| kept.abs_diff(*fresh))
                .max();
            assert_eq!(worst, Some(0), "a kept layer differs at shift {shift}");
        }
        Ok(())
    }

    #[::core::prelude::v1::test]
    fn overlapping_backdrops_blur_prior_batch() -> Result<()> {
        let full = rect(0., 0., 64., 64.);
        let frame = size(DevicePixels(64), DevicePixels(64));
        let opaque = WindowBackgroundAppearance::Opaque;
        let stripes = || {
            (0..16).map(|stripe| {
                let color = match stripe % 2 {
                    0 => rgb(0x000000),
                    _ => rgb(0xffffff),
                };
                quad(rect(stripe as f32 * 4., 0., 4., 64.), color.into())
            })
        };
        let rounded = |bounds, opacity| Backdrop {
            corner_radii: Corners::all(ScaledPixels(12.)),
            ..backdrop(bounds, 3., opacity, full)
        };
        let under = rounded(rect(4., 4., 36., 36.), 0.6);
        let over = rounded(rect(22., 22., 38., 38.), 0.75);
        let (both, expected, alone) = with_test_renderer(|renderer| {
            renderer.resize(frame);
            let mut draw = |scene| {
                renderer
                    .render_to_image(&scene, opaque)
                    .map(super::render_fixture::rgba)
            };
            let first = draw(scene(stripes(), [under]))?;
            let painted = first.enumerate_pixels().map(|(x, y, pixel)| {
                let [r, g, b, a] = pixel.0.map(|channel| channel as f32 / 255.);
                quad(rect(x as f32, y as f32, 1., 1.), Rgba { r, g, b, a }.into())
            });
            Ok((
                draw(scene(stripes(), [under, over]))?,
                draw(scene(painted, [over]))?,
                draw(scene(stripes(), [over]))?,
            ))
        })?;
        let worst = both
            .enumerate_pixels()
            .flat_map(|(x, y, pixel)| {
                let want = expected.get_pixel(x, y).0;
                (0..4).map(move |channel| (pixel.0[channel].abs_diff(want[channel]), x, y))
            })
            .max()
            .unwrap_or_default();
        anyhow::ensure!(
            worst.0 <= 1,
            "({}, {}) is {:?}, expected {:?}",
            worst.1,
            worst.2,
            both.get_pixel(worst.1, worst.2).0,
            expected.get_pixel(worst.1, worst.2).0
        );
        let apart = (26..36)
            .flat_map(|y| (26..36).map(move |x| (x, y)))
            .filter(|&(x, y)| both.get_pixel(x, y).0[0].abs_diff(alone.get_pixel(x, y).0[0]) > 8)
            .count();
        anyhow::ensure!(
            apart > 50,
            "only {apart} of 100 overlapping pixels differed from the top backdrop alone"
        );
        Ok(())
    }
}
