use crate::backdrop_cache::{self, BackdropCache, KeyScratch};
use crate::canvas::{self, Canvas, CanvasPass, Ground, MOST_DRAWN};
use crate::frame_encoder::FrameEncoder;
use crate::globals::{FrameGlobals, GammaParams, GlobalParams, Globals, ShaderGlobals, Window};
use crate::hidden::{self, Covered};
use crate::layer_clip;
#[cfg(not(target_family = "wasm"))]
use crate::present_thread::PresentThread;
use crate::{CompositorGpuHint, DeviceErrorState, WgpuAtlas, WgpuContext};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use gpui::frame_cache::layers::{self as layer_cache, Group, LayerCache, Plan};
use gpui::frame_cache::{Innermost, push};
use gpui::{
    AtlasTextureId, BLUR_LEVELS, Backdrop, BlurPasses, Bounds, DEPTH_PREPASS, DOWN_VARIANCE,
    DevicePixels, DrawOrder, GAUSSIAN_REACH, GpuSpecs, LayerEffect, PaintedPath, PathCurve,
    PathPaint, PathTile, PrimitiveBatch, Pyramid, Quad, ScaledPixels, Scene, ShaderId, Size,
    TransformationMatrix, get_gamma_correction_ratios, point, quad_depth, quad_depth_scale, size,
};
use gpui_util::collections::FxHashMap;
use log::warn;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use smallvec::{SmallVec, smallvec};
use std::cell::{OnceCell, RefCell};
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;
use web_time::Instant;

const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;

const INITIAL_INSTANCE_DATA_SIZE: u64 = 2 * 1024 * 1024;

/// How long the instance data watches its peak use before deciding whether to shrink.
const INSTANCE_DATA_SETTLE: Duration = Duration::from_secs(5);

/// How long an offscreen target may go unused before its memory is given back. A frame with a
/// blur, layer or path on screen touches its targets every time, so only targets that nothing
/// on screen draws through are released.
const IDLE_RELEASE: Duration = Duration::from_secs(2);

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;

/// The room one parameter block of a filter or composite pass takes in [`ParamSlots`]: the
/// largest storage offset alignment an adapter may ask for, and more than any block needs.
const PARAM_SLOT: u64 = 256;

/// How many parameter blocks [`ParamSlots`] holds before a frame first needs more.
const INITIAL_PARAM_SLOTS: u64 = 64;

/// Shader variant for backends with storage buffer support.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for adapters without storage buffers (WebGL2 and some OpenGL ES drivers).
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

/// Subpixel text and the one-draw backdrop mix require dual-source blending, so they get their
/// own variants.
const SUBPIXEL_STORAGE_BUFFER_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
    include_str!("shaders_backdrop_mix.wgsl"),
);

/// How custom shaders read their instances on WebGL2, in place of the storage buffer transport.
const CUSTOM_SHADER_WEBGL_TRANSPORT: &str = include_str!("custom_shader_webgl.wgsl");

const SUBPIXEL_WEBGL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
    include_str!("shaders_backdrop_mix.wgsl"),
);

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

struct DepthTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PodBounds {
    origin: [f32; 2],
    size: [f32; 2],
}

impl From<Bounds<ScaledPixels>> for PodBounds {
    fn from(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            origin: [bounds.origin.x.0, bounds.origin.y.0],
            size: [bounds.size.width.0, bounds.size.height.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfaceParams {
    bounds: PodBounds,
    content_mask: PodBounds,
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

struct WgpuPipelines {
    backdrops: wgpu::RenderPipeline,
    /// The first half of a backdrop's mix on an adapter without dual-source blending, which
    /// `backdrops` then completes additively. With dual-source blending `backdrops` mixes in one
    /// draw and this is `None`.
    backdrop_punch: Option<wgpu::RenderPipeline>,
    gaussian: wgpu::RenderPipeline,
    pyramid_down: wgpu::RenderPipeline,
    pyramid_up: wgpu::RenderPipeline,
    /// The backdrop draw over a [`SoftBlur`]. It reads instances from a storage buffer, so an
    /// adapter that takes them from a texture has none and always blurs through the pyramid.
    soft_backdrops: Option<wgpu::RenderPipeline>,
    /// `backdrops` and `soft_backdrops` for the ones that replace what they cover whole, see
    /// [`replaces`]. They write the blurred copy without a blend.
    solid_backdrops: wgpu::RenderPipeline,
    solid_soft_backdrops: Option<wgpu::RenderPipeline>,
    blit: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    /// `composite` onto a ground nothing has been drawn over, clear and black, which writes what
    /// the blend would come to.
    composite_clear: wgpu::RenderPipeline,
    composite_black: wgpu::RenderPipeline,
    /// `composite` and `composite_clear` for a layer that is scaled or moved.
    stretch: wgpu::RenderPipeline,
    stretch_clear: wgpu::RenderPipeline,
    masked: wgpu::RenderPipeline,
    /// Composites a layer blurred across only, running the gaussian down on the way.
    blurred: wgpu::RenderPipeline,
    quads: wgpu::RenderPipeline,
    opaque_quads: wgpu::RenderPipeline,
    /// The pixels an opaque quad fills with its colour alone, see [`Covered::filled`].
    fills: wgpu::RenderPipeline,
    shadows: wgpu::RenderPipeline,
    path_tiles: wgpu::RenderPipeline,
    underlines: wgpu::RenderPipeline,
    mono_sprites: wgpu::RenderPipeline,
    subpixel_sprites: Option<wgpu::RenderPipeline>,
    /// The same glyphs for when they land in an offscreen layer rather than the frame; see
    /// `fs_subpixel_sprite_layered`.
    subpixel_sprites_layered: Option<wgpu::RenderPipeline>,
    poly_sprites: wgpu::RenderPipeline,
    #[allow(dead_code)]
    surfaces: wgpu::RenderPipeline,
    /// The colour target custom shader pipelines are created against, the same as quads draw to.
    custom_target: wgpu::ColorTargetState,
    /// A pipeline per custom shader, created the first time a frame draws it. A shader that
    /// failed to compile is kept as `None`, so it is not compiled again every frame.
    custom: FxHashMap<ShaderId, Option<wgpu::RenderPipeline>>,
    premultiplied_alpha: bool,
}

/// One frame allocation of instance data, ready to bind.
#[derive(Clone)]
struct InstanceBinding {
    bind_group: wgpu::BindGroup,
    /// Index of the allocation's first instance within the bound data. Always
    /// zero on the storage-buffer path, where the binding offset already
    /// positions the array; on the texture path the shader indexes the
    /// shared instance texture absolutely, so draws must offset their
    /// instance (or vertex) ranges by this value.
    first_instance: u32,
}

struct PathTileBinding {
    tiles: InstanceBinding,
    paint_base: u32,
    curve_base: u32,
}

/// Where one array of instance data was written this frame.
struct InstanceAllocation {
    offset: u64,
    size: u64,
    first_instance: u32,
}

struct InstanceBindings {
    backdrops: InstanceBinding,
    quads: InstanceBinding,
    shaders: InstanceBinding,
    shadows: InstanceBinding,
    path_tiles: PathTileBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    subpixel_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
}

struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    shader_globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    path_tiles: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
    surfaces: wgpu::BindGroupLayout,
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage(wgpu::Buffer),
    // Used when storage buffers are unavailable. A uint texture keeps the records available to
    // both shader stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    },
}

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: WgpuPipelines,
    bind_group_layouts: WgpuBindGroupLayouts,
    atlas_sampler: wgpu::Sampler,
    atlas_texture_bind_groups: FxHashMap<AtlasTextureId, CachedTextureBindGroup>,
    globals: FrameGlobals,
    instance_data: InstanceData,
    /// The bind group over the whole instance buffer, which a draw of any primitive kind indexes
    /// from where its instances start. Made the first time a frame binds the buffer and dropped
    /// with it, so a frame creates no bind group for its instances.
    instance_bind_group: Option<wgpu::BindGroup>,
    filter_targets: FilterTargets,
    /// The blurred results of filtered layers kept from the frames before, each held by the bind
    /// group that samples it.
    layer_cache: LayerCache<wgpu::BindGroup>,
    /// The blurs backdrops sampled in the frames before, held in the `Kept` targets.
    backdrop_cache: BackdropCache,
    /// Where filter and composite passes keep their parameters, `None` on the texture transport,
    /// which writes them with the instance data.
    params: Option<ParamSlots>,
}

/// The parameters of filter and composite passes, one block to each `PARAM_SLOT` of a storage
/// buffer of their own. A frame fills the slots in order from the first, so a scene that keeps
/// its filters writes every block into the slot it took last frame and binds it through the bind
/// group made then, rather than making one per pass.
struct ParamSlots {
    buffer: wgpu::Buffer,
    /// The bind group of each slot bound so far. Each binds its whole slot, so it serves a block
    /// of any size and is made once rather than whenever the slot's block changes size.
    bind_groups: Vec<Option<wgpu::BindGroup>>,
    /// How many slots the frame being recorded has filled.
    used: u64,
    /// What the frame wrote into the slots since they were last uploaded.
    staged: Vec<u8>,
}

struct CachedTextureBindGroup {
    texture_generation: u64,
    bind_group: wgpu::BindGroup,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
struct MaskParams {
    source_bounds: [f32; 4],
    fade_bounds: [f32; 4],
    transform_origin: [f32; 2],
    translation: [f32; 2],
    scale: f32,
    fade_top: f32,
    fade_bottom: f32,
    fade_left: f32,
    fade_right: f32,
    pad: f32,
    /// The bounds the layer is clipped to in source coordinates, rounded by `corners`.
    clip: [f32; 4],
    /// The corner radii of `clip` from the top left clockwise. All zero leaves the layer
    /// unclipped.
    corners: [f32; 4],
    /// How far the corners of `clip` are smoothed towards a squircle.
    corner_smoothing: f32,
    /// How much of the layer its opacity takes away, so params left zeroed keep a layer whole.
    /// It also puts `texture_origin` on the eight byte boundary the shader reads it at.
    dim: f32,
    /// Where the sampled texture starts in the frame, in device pixels.
    texture_origin: [f32; 2],
    /// The size of the sampled texture in texels: the frame's for a layer's own target, the
    /// region's for a kept copy of a blurred layer.
    texture_size: [f32; 2],
}

impl MaskParams {
    /// The parameters with the composite sampling `source`.
    fn sampling(self, source: &Canvas) -> Self {
        Self {
            texture_origin: source.origin.map(|at| at as f32),
            texture_size: [source.size.0 as f32, source.size.1 as f32],
            ..self
        }
    }

    /// Whether the layer is drawn elsewhere or larger or smaller than it was made.
    fn moved(&self) -> bool {
        self.scale != 1. || self.translation != [0.; 2]
    }

    /// The pixels that show the layer dimmed alike, as left, top, right and bottom in the frame.
    /// Nothing fades or rounds them, so `fs_layer` draws them as `fs_mask` would, or `fs_stretch`
    /// for a layer that is [`Self::moved`]. `None` when the layer has no such pixels.
    fn flat(&self) -> Option<[u32; 4]> {
        let moved = self.moved();
        let rounded = self.corners.iter().any(|radius| *radius > 0.);
        // Below half its size a layer takes more than one tap a pixel.
        if rounded
            || self.scale < 0.5
            || (!moved && self.texture_origin.iter().any(|at| at.fract() != 0.))
        {
            return None;
        }
        // Where an edge of the source lands, kept clear of the texels a tap past it would read.
        let land = |axis: usize, edge: f32, inward: f32| match moved {
            true => {
                let origin = self.transform_origin[axis];
                let landed =
                    origin + (edge + inward - origin) * self.scale + self.translation[axis];
                landed + inward
            }
            false => edge,
        };
        let edges = |[left, top, width, height]: [f32; 4]| [left, top, left + width, top + height];
        let bounds = edges(self.source_bounds);
        let [x, y] = self.texture_origin;
        let [width, height] = self.texture_size;
        let texture = edges([x, y, width, height]);
        let fade = edges(self.fade_bounds);
        let start = |axis: usize, faded: f32| {
            let clear = match faded > 0. {
                true => fade[axis] + faded,
                false => 0.,
            };
            let start = bounds[axis].max(texture[axis]).max(clear);
            land(axis, start, 1.).ceil().max(0.) as u32
        };
        let end = |axis: usize, faded: f32| {
            let clear = match faded > 0. {
                true => fade[axis] - faded,
                false => f32::INFINITY,
            };
            let edge = axis % 2;
            let end = bounds[axis].min(texture[axis]).min(clear);
            land(edge, end, -1.).floor().max(0.) as u32
        };
        let flat = [
            start(0, self.fade_left),
            start(1, self.fade_top),
            end(2, self.fade_right),
            end(3, self.fade_bottom),
        ];
        (flat[0] < flat[2] && flat[1] < flat[3]).then_some(flat)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BlurParams {
    direction: [f32; 2],
    radius: f32,
    /// How many times the texture the pass reads is halved, which tells it how much of that
    /// texture holds the frame.
    level: u32,
    /// The part of the frame the pass reads, as left, top, right and bottom in frame pixels.
    /// Taps past it drop out, as they do past the frame's edges.
    reach: [f32; 4],
}

/// The area an open layer is composited through and the part of the frame its blur reads.
/// Neighbours merged into one composite share both.
#[derive(Clone, Copy)]
struct Span {
    clip: Bounds<ScaledPixels>,
    reach: Bounds<ScaledPixels>,
}

/// Marks a filtered layer that no lifted group holds.
const NOT_LIFTED: u32 = u32::MAX;

/// How many sets of lift targets a frame may draw lifted groups into. A group that overlaps one
/// lifted into the first set goes into the second, which a frame pays for in targets and passes
/// only when it has such a group.
const LIFT_SLOTS: usize = 2;

/// How deeply filtered layers can nest before the innermost ones stop being filtered. Each depth
/// keeps one offscreen target, made the first time a frame nests that deep.
const LAYER_DEPTH: usize = 8;

/// An offscreen render target that is created the first time a frame needs it and released
/// once it has gone `IDLE_RELEASE` without use. It holds the whole frame or, when it was handed
/// out by [`WgpuRendererCore::filter_part`], the part of it a filter needs.
struct Scratch {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    used: Instant,
    /// The texel of the frame the target's first texel holds this time.
    origin: [i32; 2],
    /// How many times the frame is halved in the target.
    level: usize,
    packed: bool,
    /// The most room any frame needed since `watched`, which decides whether the target shrinks.
    peak: (u32, u32),
    watched: Instant,
    /// The bind group a pass samples the target through, made the first time one does and kept
    /// for as long as the target, so a filter costs no bind group per frame.
    bind_group: OnceCell<wgpu::BindGroup>,
}

impl Scratch {
    fn new(
        device: &wgpu::Device,
        label: &str,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        sample_count: u32,
        usage: wgpu::TextureUsages,
        now: Instant,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            used: now,
            origin: [0, 0],
            level: 0,
            packed: false,
            peak: (0, 0),
            watched: now,
            bind_group: OnceCell::new(),
        }
    }

    fn size(&self) -> (u32, u32) {
        (self.texture.width(), self.texture.height())
    }

    /// Hands out the target and marks it as in use for the frame drawn at `now`, whose size at
    /// the target's level is `frame`.
    fn touch(&mut self, now: Instant, frame: (u32, u32)) -> Canvas {
        self.used = now;
        Canvas {
            view: self.view.clone(),
            origin: self.origin,
            size: self.size(),
            frame,
            level: self.level,
            packed: self.packed,
        }
    }

    /// The size a target needs in place of this one to hold a part of `need` texels, if this one
    /// will not do: it is too small, or no frame has used half of it for `IDLE_RELEASE`.
    fn resized(&mut self, need: (u32, u32), now: Instant) -> Option<(u32, u32)> {
        let area = |size: (u32, u32)| u64::from(size.0) * u64::from(size.1);
        let size = self.size();
        self.peak = (self.peak.0.max(need.0), self.peak.1.max(need.1));
        if now.duration_since(self.watched) >= IDLE_RELEASE {
            let peak = std::mem::replace(&mut self.peak, need);
            self.watched = now;
            if area(peak) * 2 <= area(size) {
                return Some(peak);
            }
        }
        let fits = need.0 <= size.0 && need.1 <= size.1;
        (!fits).then_some((size.0.max(need.0), size.1.max(need.1)))
    }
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
    /// Holds the blur the run of backdrops with the first index sampled in an earlier frame, at the
    /// blur level given second. See [`BackdropCache`].
    Kept(usize, usize),
    /// Where the frame draws the contents of its lifted layers before its other passes, each
    /// layer in a part of its own, by lift slot. See [`Lift`].
    Lift(usize),
    /// Where the lifted layers that blur narrowly keep their pass across, by lift slot.
    LiftAcross(usize),
}

impl FilterTarget {
    /// How many times the frame is halved in the target.
    fn level(self) -> usize {
        match self {
            Self::Level(level) | Self::Spread(level) | Self::Kept(_, level) => level,
            Self::Frame
            | Self::Layer(_)
            | Self::Scratch
            | Self::Backdrop
            | Self::Lift(_)
            | Self::LiftAcross(_) => 0,
        }
    }

    fn label(self) -> String {
        match self {
            Self::Backdrop => "backdrop_source".into(),
            Self::Frame => "backdrop_frame".into(),
            Self::Layer(depth) => format!("filter_layer_{depth}"),
            Self::Level(level) => format!("blur_{level}"),
            Self::Scratch => "blur_scratch".into(),
            Self::Spread(level) => format!("blur_spread_{level}"),
            Self::Kept(run, level) => format!("backdrop_kept_{run}_{level}"),
            Self::Lift(slot) => format!("filter_lift_{slot}"),
            Self::LiftAcross(slot) => format!("filter_lift_across_{slot}"),
        }
    }
}

/// The widest gaussian a [`SoftBlur`] runs at its deepest level, in that level's texels, the same
/// cap a pyramid keeps for a radius past its deepest level.
const SOFT_SIGMA_MOST: f32 = 4.;

/// How a software adapter blurs a backdrop too wide for a plain gaussian: a [`Pyramid`]'s passes
/// down and its gaussian at the deepest level, but none of its passes back up. The backdrop draw
/// samples the deepest level through a cubic B-spline instead. A software rasteriser shades
/// texel by texel and splits a pass among its threads by tiles of the target, so the passes up,
/// which write the most texels into the largest targets, cost it most of the blur, where the
/// B-spline reads the level only under the backdrop itself. A bilinear sample of that level
/// draws a tent between its texels and shows them as a grid of soft squares; the B-spline runs
/// smoothly across them.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SoftBlur {
    /// How many times the frame is halved, as many as a pyramid for the radius.
    levels: usize,
    /// The standard deviation of the gaussian at the deepest level, in its texels.
    sigma: f32,
}

impl SoftBlur {
    /// The blur that spreads a point as far as a gaussian of standard deviation `sigma`, in
    /// scaled pixels, or `None` for one narrow enough to run as a gaussian at full size.
    fn for_sigma(sigma: f32) -> Option<Self> {
        let BlurPasses::Pyramid(pyramid) = BlurPasses::for_sigma(sigma) else {
            return None;
        };
        let levels = pyramid.levels;
        // Every pass down adds its variance, scaled by the size of the texels it reads, and the
        // B-spline a third of a texel of the deepest level squared. What they add the gaussian
        // does not have to spread itself.
        let down: f32 = (1..=levels)
            .map(|level| DOWN_VARIANCE * texel(level - 1).powi(2))
            .sum();
        let sampled = texel(levels).powi(2) / 3.;
        let rest = (sigma * sigma - down - sampled).max(0.);
        Some(Self {
            levels,
            sigma: (rest.sqrt() / texel(levels)).min(SOFT_SIGMA_MOST),
        })
    }

    /// A blur one level shallower than [`Self::for_sigma`], for a frame whose backdrops cover
    /// content that moves. The gaussian at the deepest level runs up to twice as wide to keep
    /// the same spread. `None` when that leaves no level to blur at.
    fn coarse(sigma: f32) -> Option<Self> {
        let BlurPasses::Pyramid(pyramid) = BlurPasses::for_sigma(sigma) else {
            return None;
        };
        let levels = pyramid.levels.checked_sub(1).filter(|levels| *levels > 0)?;
        let down: f32 = (1..=levels)
            .map(|level| DOWN_VARIANCE * texel(level - 1).powi(2))
            .sum();
        let sampled = texel(levels).powi(2) / 3.;
        let rest = (sigma * sigma - down - sampled).max(0.);
        Some(Self {
            levels,
            sigma: (rest.sqrt() / texel(levels)).min(SOFT_SIGMA_MOST * 2.),
        })
    }

    /// How far the gaussian reads past a texel, in texels of the deepest level.
    fn spread(self) -> f32 {
        (self.sigma * GAUSSIAN_REACH).ceil() + 1.
    }

    /// How far around the clip, in scaled pixels of the frame, the pass down the deepest level,
    /// the second half of the gaussian, has to write: the B-spline reads two texels past the one
    /// a pixel falls in, and a third covers the rounding.
    fn along_margin(self) -> f32 {
        3. * texel(self.levels)
    }

    /// How far around the clip the pass across the deepest level, the first half of the
    /// gaussian, has to write.
    fn across_margin(self) -> f32 {
        self.along_margin() + self.spread() * texel(self.levels)
    }

    /// How far around the clip the pass down into `level` has to write. The deepest level feeds
    /// the gaussian, and every shallower one the pass down below it, which reads two of its
    /// texels past the corner it writes.
    fn down_margin(self, level: usize) -> f32 {
        let below: f32 = (level + 1..=self.levels).map(texel).sum();
        self.across_margin() + self.spread() * texel(self.levels) + below
    }

    /// How far around the clip the source has to hold what lies under it, which is what the
    /// first pass down reads.
    fn source_margin(self) -> f32 {
        self.down_margin(0)
    }
}

/// The blurs of runs of backdrops drawn straight over one another, as the bands that blur ever
/// more towards an edge are. Each run blurs what the runs under it left, so its blur starts from
/// theirs: the frame is halved level by level, and every run samples the level that is as blurred
/// as it and all under it together. One chain of passes serves every run, and the runs are drawn
/// in one pass.
#[derive(Clone, Debug, PartialEq)]
struct StackedBlur {
    /// The level each run samples and the standard deviation of the gaussian that level still
    /// needs, in its texels. Zero runs no gaussian. Every run samples a deeper level than the
    /// one under it.
    runs: SmallVec<[(usize, f32); 4]>,
}

impl StackedBlur {
    /// The narrowest gaussian worth its two passes, in texels of the level it blurs.
    const LEAST: f32 = 0.3;
    /// How much more a level may spread than a run asks for and still serve it without a gaussian,
    /// as a share of the variance.
    const SPARE: f32 = 1.2;

    /// The levels for runs of these standard deviations, in scaled pixels, from the bottom one
    /// up. `None` when a run is too narrow for a level or two runs would share one.
    fn for_sigmas(sigmas: impl IntoIterator<Item = f32>) -> Option<Self> {
        let mut runs = SmallVec::new();
        // The variance the runs so far add up to, and the one the deepest level holds.
        let (mut wanted, mut held) = (0., 0.);
        let mut deepest = 0;
        for sigma in sigmas {
            wanted += sigma * sigma;
            let sampled = |level: usize| texel(level).powi(2) / 3.;
            let down = |from: usize, to: usize| -> f32 {
                (from..to)
                    .map(|level| DOWN_VARIANCE * texel(level).powi(2))
                    .sum()
            };
            let level = (deepest + 1..=BLUR_LEVELS)
                .take_while(|level| {
                    held + down(deepest, *level) + sampled(*level) <= wanted * Self::SPARE
                })
                .last()?;
            held += down(deepest, level);
            let rest = (wanted - held - sampled(level)).max(0.).sqrt() / texel(level);
            let gaussian = match rest > Self::LEAST {
                true => rest,
                false => 0.,
            };
            held += (gaussian * texel(level)).powi(2);
            deepest = level;
            runs.push((level, gaussian));
        }
        (!runs.is_empty()).then_some(Self { runs })
    }

    fn deepest(&self) -> usize {
        self.runs.last().map_or(0, |(level, _)| *level)
    }

    /// The gaussian that `level` still needs, or zero.
    fn gaussian(&self, level: usize) -> f32 {
        self.runs
            .iter()
            .find(|(at, _)| *at == level)
            .map_or(0., |(_, gaussian)| *gaussian)
    }

    /// How far the gaussian of `level` reads, in scaled pixels.
    fn spread(&self, level: usize) -> f32 {
        match self.gaussian(level) {
            sigma if sigma > 0. => ((sigma * GAUSSIAN_REACH).ceil() + 1.) * texel(level),
            _ => 0.,
        }
    }

    /// How far around the clip `level` has to be right once it is done, for the B-spline that
    /// samples it and for the levels made from it.
    fn done_margin(&self, level: usize) -> f32 {
        let deeper = match level < self.deepest() {
            // a pass down reads two texels past the corner it writes
            true => self.down_margin(level + 1) + texel(level + 1),
            false => 0.,
        };
        deeper.max(3. * texel(level))
    }

    /// How far around the clip the pass down into `level` has to write.
    fn down_margin(&self, level: usize) -> f32 {
        self.done_margin(level) + 2. * self.spread(level)
    }

    /// How far around the clip the source has to hold what lies under it.
    fn source_margin(&self) -> f32 {
        self.down_margin(1) + texel(1)
    }
}

/// How a run of backdrops blurs what lies under it.
#[derive(Clone, Copy)]
struct BackdropBlur {
    /// The widest blur of the run.
    sigma: f32,
    /// The union of the run's bounds, which the blur covers. `None` for an empty run.
    clip: Option<Bounds<ScaledPixels>>,
    /// The blur without passes back up, on a software adapter or in a frame that asks for
    /// coarse backdrops, when the run needs one.
    soft: Option<SoftBlur>,
    /// How far around `clip` the blur reads what lies under it.
    margin: ScaledPixels,
}

/// How a lifted group of layers is drawn. A frame draws the contents of every group it lifts
/// before its other passes, into the lift target of the group's slot, each group in a part of it
/// that no other group of the slot reads or writes, and runs the blur passes of a slot's groups
/// together, a draw for each group in one pass for each step of the blur. A lifted layer then no longer breaks the pass it is
/// composited into, and its composite samples what the lift left. Only groups that hold no other
/// layer and no backdrop are lifted.
#[derive(Clone, Copy, Debug)]
enum Lift {
    /// A layer that does not blur, composited from the lift target.
    Plain,
    /// A narrow gaussian with this standard deviation, whose pass across lands in the lift
    /// across target and whose composite runs the pass down.
    Folded(f32),
    /// A narrow gaussian a clip cuts, which reads short of the frame's edges, so the composite
    /// cannot run its pass down. Its pass across lands in the lift across target and its pass
    /// down back in the lift target, where it is composited from.
    Gaussian(f32),
    /// A wide blur, which runs down the blur levels and back up into the lift target, where it
    /// is composited from.
    Pyramid(Pyramid),
}

/// One group the frame lifts.
struct Lifted {
    /// The group's index among the frame's groups.
    group: usize,
    lift: Lift,
    /// The set of lift targets the group is drawn into.
    slot: usize,
    /// The area the group's blur covers.
    blurred: Bounds<ScaledPixels>,
    /// The part of the frame the group's blur reads, which a clip that cuts its layers stops
    /// short of the frame's edges.
    reach: Bounds<ScaledPixels>,
    /// The part of the frame the group draws its contents in, which holds everything its blur or its composite reads there.
    content: [u32; 4],
    /// The part of the frame the pass across of a narrow gaussian covers.
    across: [u32; 4],
    /// Where the frame starts for the group in its slot's targets, which hold every group close
    /// to the others wherever it lies in the frame.
    origin: [i32; 2],
}

/// One lifted group's part in a step of the blurs of its slot.
struct LiftDraw {
    params: InstanceBinding,
    /// The part of the frame the step covers, in texels of the target's level.
    scissor: [u32; 4],
    /// See [`Lifted::origin`].
    origin: [i32; 2],
}

/// What the frame being recorded does with one run of backdrops.
struct BackdropPlan {
    /// The index of the run's first backdrop in the scene.
    first: usize,
    plan: backdrop_cache::Plan,
    /// The `Kept` target the run's blur is kept in, by its level.
    level: usize,
    /// The texels of the blur the run samples, in that target.
    region: [u32; 4],
    /// Whether the run samples its blur from a level through the B-spline.
    soft: bool,
    /// The backdrops of the run that show when it draws from a kept blur.
    shown: Shown,
}

/// The ranges of a run's backdrops that no run over it in its stack replaces.
type Shown = SmallVec<[Range<usize>; 2]>;

/// Runs of backdrops the frame blurs together.
struct Stack {
    /// The ranges of the runs' backdrops in the scene, from the bottom one up.
    runs: SmallVec<[Range<usize>; 4]>,
    /// The batches of the runs, by their index in the frame.
    batches: SmallVec<[usize; 4]>,
    /// The backdrops of each run that show, without those a run over it replaces. Empty until the
    /// frame's plan fills it in from [`ShownRuns`].
    shown: SmallVec<[Shown; 4]>,
    blur: StackedBlur,
    /// The bounds of the bottom run, which hold those of every run over it.
    clip: Bounds<ScaledPixels>,
}

/// Offscreen targets used to blur and mask what has already been drawn. Each one is allocated
/// the first time a frame draws through it, so a frame with one shallow blur pays for the
/// targets it touches rather than for every depth and level.
#[derive(Default)]
struct FilterTargets {
    frame: Option<Scratch>,
    backdrop: Option<Scratch>,
    layers: [Option<Scratch>; LAYER_DEPTH],
    levels: [Option<Scratch>; BLUR_LEVELS + 1],
    spreads: [Option<Scratch>; BLUR_LEVELS + 1],
    scratch: Option<Scratch>,
    /// By the place of the run of backdrops in the frame.
    kept: Vec<Option<Scratch>>,
    lift: [Option<Scratch>; LIFT_SLOTS],
    lift_across: [Option<Scratch>; LIFT_SLOTS],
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
            FilterTarget::Kept(run, _) => {
                if self.kept.len() <= run {
                    self.kept.resize_with(run + 1, || None);
                }
                &mut self.kept[run]
            }
            FilterTarget::Lift(slot) => &mut self.lift[slot],
            FilterTarget::LiftAcross(slot) => &mut self.lift_across[slot],
        }
    }

    /// The target whose view is `view`, if it is one of these.
    fn holding(&self, view: &wgpu::TextureView) -> Option<&Scratch> {
        std::iter::once(&self.frame)
            .chain(std::iter::once(&self.backdrop))
            .chain(self.layers.iter())
            .chain(self.levels.iter())
            .chain(self.spreads.iter())
            .chain(std::iter::once(&self.scratch))
            .chain(self.kept.iter())
            .chain(self.lift.iter())
            .chain(self.lift_across.iter())
            .flatten()
            .find(|scratch| scratch.view == *view)
    }

    fn slots(&mut self) -> impl Iterator<Item = &mut Option<Scratch>> {
        std::iter::once(&mut self.frame)
            .chain(std::iter::once(&mut self.backdrop))
            .chain(self.layers.iter_mut())
            .chain(self.levels.iter_mut())
            .chain(self.spreads.iter_mut())
            .chain(std::iter::once(&mut self.scratch))
            .chain(self.kept.iter_mut())
            .chain(self.lift.iter_mut())
            .chain(self.lift_across.iter_mut())
    }
}

impl ParamSlots {
    fn new(device: &wgpu::Device, slots: u64) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("param_buffer"),
                size: slots * PARAM_SLOT,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bind_groups: Vec::new(),
            used: 0,
            staged: Vec::new(),
        }
    }

    fn capacity(&self) -> u64 {
        self.buffer.size() / PARAM_SLOT
    }

    /// Uploads what the frame wrote since the last upload, in one write.
    fn upload(&mut self, queue: &wgpu::Queue) {
        if !self.staged.is_empty() {
            queue.write_buffer(&self.buffer, 0, &self.staged);
            self.staged.clear();
        }
    }

    /// Writes `data` into the next free slot and binds it as `layout` describes, growing the
    /// buffer when the frame has filled it. The passes recorded before a grow keep the old buffer
    /// alive through their bind groups, so what they read stays where it was written.
    fn write(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        data: &[u8],
    ) -> wgpu::BindGroup {
        debug_assert!(data.len() as u64 <= PARAM_SLOT);
        if self.used == self.capacity() {
            self.upload(queue);
            let used = self.used;
            *self = Self::new(device, self.capacity() * 2);
            self.used = used;
        }
        let slot = self.used;
        self.used += 1;
        let offset = (slot * PARAM_SLOT) as usize;
        write_at(&mut self.staged, offset, data);

        let slot = slot as usize;
        if self.bind_groups.len() <= slot {
            self.bind_groups.resize(slot + 1, None);
        }
        if let Some(bind_group) = &self.bind_groups[slot] {
            return bind_group.clone();
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.buffer,
                    offset: offset as u64,
                    size: NonZeroU64::new(PARAM_SLOT),
                }),
            }],
        });
        self.bind_groups[slot] = Some(bind_group.clone());
        bind_group
    }
}

impl WgpuResources {
    fn invalidate_intermediate_textures(&mut self) {
        for slot in self.filter_targets.slots() {
            if let Some(scratch) = slot.take() {
                scratch.texture.destroy();
            }
        }
        self.layer_cache.clear();
        self.backdrop_cache.clear();
    }

    /// Drops every offscreen target that no frame has drawn through within `IDLE_RELEASE` of
    /// `now`. Called after the frame is submitted, so a target the frame used is never idle.
    fn release_targets_idle_at(&mut self, now: Instant) {
        let idle = |slot: &Option<Scratch>| {
            slot.as_ref()
                .is_some_and(|scratch| now.duration_since(scratch.used) >= IDLE_RELEASE)
        };
        // A kept blur goes with the target that holds it.
        for (run, slot) in self.filter_targets.kept.iter().enumerate() {
            if idle(slot) {
                self.backdrop_cache.forget(run);
            }
        }
        for slot in self.filter_targets.slots() {
            if idle(slot) {
                *slot = None;
            }
        }
    }
}

struct WgpuRendererCore {
    resources: WgpuResources,
    atlas: Rc<WgpuAtlas>,
    instance_data_capacity: u64,
    max_instance_data_size: u64,
    instance_data_alignment: u64,
    /// The most instance data any frame has written since `instance_data_window` began.
    instance_data_peak: u64,
    /// The instance data written since the last upload, from the start of the instance buffer.
    /// wgpu stages every `write_buffer` through a buffer it creates and destroys with the frame,
    /// so the frame's data goes up in one write, before the buffer is replaced or the frame is
    /// submitted.
    staged: Vec<u8>,
    instance_data_window: Instant,
    uses_texture_instance_data: bool,
    /// When the frame being recorded started, which stamps every offscreen target it touches.
    frame_time: Instant,
    /// The size of the target the frame being recorded draws into. Offscreen targets match it,
    /// so they are dropped whenever it changes.
    frame_size: (u32, u32),
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    transient_attachments: bool,
    adapter_info: wgpu::AdapterInfo,
    /// Whether the adapter rasterises on the CPU. Such an adapter blurs wide backdrops through
    /// [`SoftBlur`] and copies a frame drawn offscreen into the window rather than drawing it
    /// there texel by texel, which cost it as much as the blur.
    software: bool,
    depth_texture: Option<DepthTexture>,
    /// The format of the frame, which the offscreen filter targets share.
    target_format: wgpu::TextureFormat,
    max_texture_size: u32,
    /// The paints, curves and tiles of the frame's paths, kept for their allocations.
    path_data: (Vec<PathPaint>, Vec<PathCurve>, Vec<PathTile>),
    /// The groups of filtered layers the frame being recorded opens, in order, and what it does
    /// with each. Kept between frames for their allocations.
    layer_groups: Vec<Group>,
    layer_plans: Vec<Plan>,
    /// The key of the group being planned, kept for its allocation.
    layer_key: Vec<u8>,
    /// How the frame being recorded lifts each group of layers, in the order of its groups, and
    /// the groups it lifts. Kept between frames for their allocations.
    lifts: Vec<Option<(Lift, usize, [i32; 2])>>,
    lifted: Vec<Lifted>,
    /// The part of the frame each filtered layer lands in, by its index in the scene.
    layer_clips: Vec<Bounds<ScaledPixels>>,
    /// How much room each slot's targets need for the groups lifted into them.
    lift_sizes: [(u32, u32); LIFT_SLOTS],
    /// The part of the frame each group of layers needs of its target, in the order of the
    /// frame's groups, for the groups drawn in place.
    layer_parts: Vec<[u32; 4]>,
    /// The lifted group each filtered layer belongs to, as an index into `lifted`, or `NOT_LIFTED`.
    lift_of_effect: Vec<u32>,
    /// Draws every layer in place, so tests can compare lifted layers with drawn ones.
    #[cfg(test)]
    unlifted: bool,
    /// What the frame being recorded does with each run of backdrops, by the index of its
    /// first backdrop. Kept between frames for its allocation.
    backdrop_plans: Vec<BackdropPlan>,
    /// The runs of backdrops the frame being recorded blurs together, in the order it draws them.
    backdrop_stacks: Vec<Stack>,
    /// What showed of each stack the last time it was planned, by its place in the frame.
    shown_runs: Vec<ShownRuns>,
    /// The key of the run of backdrops being planned and its scratch space, kept for their
    /// allocations.
    backdrop_key: Vec<u8>,
    backdrop_scratch: KeyScratch,
    /// The batches of the frame being recorded, kept between frames for their allocation.
    batches: Vec<PrimitiveBatch>,
    /// The large quads of the frame being recorded that others cover, kept for its allocation.
    covered: Vec<Covered>,
    /// Draws every quad whole, so tests can compare frames that leave hidden parts out.
    #[cfg(test)]
    uncut: bool,
    /// Blurs every run of backdrops on its own, so tests can compare stacked ones.
    #[cfg(test)]
    unstacked: bool,
    /// Makes every filter target hold the whole frame, to compare against.
    #[cfg(test)]
    whole: bool,
}

/// GPU resources of a windowed renderer. A surface is only ever configured against the
/// device that owns `core`, so it cannot outlive it: there is no surface-only state.
enum RendererState {
    /// Frames can be drawn.
    Ready {
        surface: wgpu::Surface<'static>,
        core: WgpuRendererCore,
    },
    /// The native surface is gone (Android `TerminateWindow`, browser context loss) but
    /// the device, pipelines, and atlas remain so `replace_surface` can resume without
    /// re-uploading cached textures.
    Unconfigured { core: WgpuRendererCore },
    /// Released by `destroy`, or dropped for a device recovery that has not succeeded yet.
    Released,
}

pub struct WgpuRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    /// Presents frames off the calling thread on a software adapter. It is declared before
    /// `state` so it finishes the frame in flight before the surface goes.
    #[cfg(not(target_family = "wasm"))]
    present_thread: Option<PresentThread>,
    /// A frame that `draw_held` rendered and submitted but has not presented. It is declared
    /// before `state` so it drops before the surface it came from.
    held_frame: Option<wgpu::SurfaceTexture>,
    state: RendererState,
    surface_config: wgpu::SurfaceConfiguration,
    atlas: Rc<WgpuAtlas>,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    max_texture_size: u32,
    is_bgr: bool,
    failed_frame_count: u32,
    device_errors: Arc<DeviceErrorState>,
    observed_error_generation: u64,
    last_surface_error: Option<String>,
    needs_redraw: bool,
}

/// The format of a surface's textures, and the format GPUI draws into them with.
///
/// The shaders write sRGB-encoded colors, so they draw through a non-sRGB view, which stores
/// them unchanged. An sRGB view would encode them a second time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SurfaceFormats {
    texture: wgpu::TextureFormat,
    view: wgpu::TextureFormat,
}

impl SurfaceFormats {
    /// Picks the formats for a surface that supports `available` texture formats, preferring
    /// 8-bit non-sRGB formats. When the surface supports only sRGB formats, the view is their
    /// non-sRGB counterpart, if `view_formats_supported`.
    fn choose(available: &[wgpu::TextureFormat], view_formats_supported: bool) -> Option<Self> {
        let preferred = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let non_srgb = preferred
            .into_iter()
            .find(|format| available.contains(format))
            .or_else(|| {
                available
                    .iter()
                    .copied()
                    .find(|format| !format.has_srgb_suffix())
            });
        if let Some(format) = non_srgb {
            return Some(Self {
                texture: format,
                view: format,
            });
        }
        let texture = *available.first()?;
        let view = if view_formats_supported {
            texture.remove_srgb_suffix()
        } else {
            texture
        };
        Some(Self { texture, view })
    }

    fn of(config: &wgpu::SurfaceConfiguration) -> Self {
        Self {
            texture: config.format,
            view: config
                .view_formats
                .first()
                .copied()
                .unwrap_or(config.format),
        }
    }

    fn view_formats(self) -> Vec<wgpu::TextureFormat> {
        if self.view == self.texture {
            Vec::new()
        } else {
            vec![self.view]
        }
    }
}

impl WgpuRenderer {
    fn core(&self) -> Option<&WgpuRendererCore> {
        match &self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    fn core_mut(&mut self) -> Option<&mut WgpuRendererCore> {
        match &mut self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let raw_window_handle = window_handle.as_raw();

        // An existing context's instance must create the surface, since the surface has to come
        // from the instance that selects the adapter, or wgpu panics. Without a context, the
        // first window's surface and the context come out of one call: which instance they
        // come from is decided there.
        let existing_instance = gpu_context
            .borrow()
            .as_ref()
            .map(|ctx| ctx.instance.clone());
        let (surface, new_context) = match existing_instance {
            Some(instance) => (create_surface(&instance, raw_window_handle)?, None),
            None => {
                let (surface, context) = WgpuContext::new_with_surface(
                    window,
                    |instance| create_surface(instance, raw_window_handle),
                    &config,
                    compositor_gpu,
                    false,
                )?;
                (surface, Some(context))
            }
        };

        let mut ctx_ref = gpu_context.borrow_mut();
        let surface_configured = new_context.is_some();
        let context = match new_context {
            Some(new_context) => ctx_ref.insert(new_context),
            None => {
                let context = ctx_ref.as_mut().expect("the context existed above");
                context.check_compatible_with_surface(&surface)?;
                context
            }
        };

        let atlas = Rc::new(WgpuAtlas::from_context(context));

        Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            surface,
            config,
            surface_configured,
            compositor_gpu,
            atlas,
        )
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Rc::new(WgpuAtlas::from_context(context));
        Self::new_internal(None, context, surface, config, false, None, atlas)
    }

    /// Returns the surface configuration for `config`, along with the transparent and
    /// opaque alpha modes that the surface supports.
    pub(crate) fn surface_configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(
        wgpu::SurfaceConfiguration,
        wgpu::CompositeAlphaMode,
        wgpu::CompositeAlphaMode,
    )> {
        let surface_caps = surface.get_capabilities(adapter);
        let view_formats_supported = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::SURFACE_VIEW_FORMATS);
        let formats = SurfaceFormats::choose(&surface_caps.formats, view_formats_supported)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    adapter.get_info().name
                )
            })?;
        if formats.view.has_srgb_suffix() {
            warn!(
                "Surface only supports sRGB formats and can't be drawn through a non-sRGB view; \
                 colors will be too light"
            );
        }

        let pick_alpha_mode =
            |preferences: &[wgpu::CompositeAlphaMode]| -> anyhow::Result<wgpu::CompositeAlphaMode> {
                preferences
                    .iter()
                    .find(|p| surface_caps.alpha_modes.contains(p))
                    .copied()
                    .or_else(|| surface_caps.alpha_modes.first().copied())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Surface reports no supported alpha modes for adapter {:?}",
                            adapter.get_info().name
                        )
                    })
            };

        let transparent_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let opaque_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = config.size.width.0 as u32;
        let requested_height = config.size.height.0 as u32;
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        // A software adapter copies a frame it drew offscreen into the window; see
        // `WgpuRendererCore::software`.
        let copied = adapter.get_info().device_type == wgpu::DeviceType::Cpu
            && surface_caps.usages.contains(wgpu::TextureUsages::COPY_DST);
        let surface_config = wgpu::SurfaceConfiguration {
            usage: match copied {
                true => wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
                false => wgpu::TextureUsages::RENDER_ATTACHMENT,
            },
            format: formats.texture,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: config
                .preferred_present_mode
                .filter(|mode| surface_caps.present_modes.contains(mode))
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: formats.view_formats(),
        };

        Ok((surface_config, transparent_alpha_mode, opaque_alpha_mode))
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
        surface_configured: bool,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Rc<WgpuAtlas>,
    ) -> anyhow::Result<Self> {
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;
        // Adapter selection configures the surface with this same configuration when it
        // creates the context, so only configure it here when that did not happen.
        if !surface_configured {
            surface.configure(&context.device, &surface_config);
        }

        let surface_format = SurfaceFormats::of(&surface_config).view;
        let alpha_mode = surface_config.alpha_mode;
        let max_texture_size = context.device.limits().max_texture_dimension_2d;
        let core = WgpuRendererCore::new(context, atlas.clone(), surface_format, alpha_mode);

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            #[cfg(not(target_family = "wasm"))]
            present_thread: PresentThread::for_adapter(&context.adapter.get_info()),
            held_frame: None,
            state: RendererState::Ready { surface, core },
            surface_config,
            atlas,
            transparent_alpha_mode,
            opaque_alpha_mode,
            max_texture_size,
            is_bgr: false,
            failed_frame_count: 0,
            device_errors: Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            needs_redraw: false,
        })
    }
}

impl WgpuRendererCore {
    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_texture_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });
        let shader_globals = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shader_globals_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<ShaderGlobals>() as u64),
                },
                count: None,
            }],
        });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_texture_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        // Path tiles read their curves and paints too. The texture transport
        // reads all three from the one instance texture.
        let path_tiles = if uses_texture_instance_data {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[instance_data_entry],
            })
        } else {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[
                    instance_data_entry,
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        ..instance_data_entry
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        ..instance_data_entry
                    },
                ],
            })
        };

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let surfaces = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surfaces_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<SurfaceParams>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        WgpuBindGroupLayouts {
            globals,
            shader_globals,
            instances,
            path_tiles,
            texture,
            surfaces,
        }
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (
            InstanceData::Texture {
                texture,
                view,
                width,
                height,
            },
            capacity,
        )
    }

    fn create_pipelines(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
        dual_source_blending: bool,
        uses_texture_instance_data: bool,
    ) -> WgpuPipelines {
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/gpui/issues",
                device.features(),
            );
        }
        let dual_source_blending = dual_source_blending && device_has_feature;

        let (shader_source, subpixel_shader_source) = if uses_texture_instance_data {
            (WEBGL_SHADERS, SUBPIXEL_WEBGL_SHADERS)
        } else {
            (STORAGE_BUFFER_SHADERS, SUBPIXEL_STORAGE_BUFFER_SHADERS)
        };
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpui_shaders"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        let subpixel_shader_module = if dual_source_blending {
            Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpui_subpixel_shaders"),
                source: wgpu::ShaderSource::Wgsl(subpixel_shader_source.into()),
            }))
        } else {
            None
        };

        let premultiplied_alpha = alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        let blend_mode = if premultiplied_alpha {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState::ALPHA_BLENDING
        };

        let color_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(blend_mode),
            write_mask: wgpu::ColorWrites::ALL,
        };

        // Offscreen layers and the frame itself are drawn onto a transparent clear, so what they
        // hold is already premultiplied however the surface wants its colours.
        let premultiplied_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let create_pipeline = |name: &str,
                               vs_entry: &str,
                               fs_entry: &str,
                               globals_layout: &wgpu::BindGroupLayout,
                               data_layout: &wgpu::BindGroupLayout,
                               texture_layout: Option<&wgpu::BindGroupLayout>,
                               topology: wgpu::PrimitiveTopology,
                               color_targets: &[Option<wgpu::ColorTargetState>],
                               depth_write_enabled: bool,
                               module: &wgpu::ShaderModule| {
            let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
            bind_group_layouts.extend(texture_layout.map(Some));
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{name}_layout")),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs_entry),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs_entry),
                    targets: color_targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: DEPTH_PREPASS.then(|| wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write_enabled),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        // A backdrop mixes the blurred copy into what it covers instead of laying it over, since
        // a copy of alpha `a` over the same `a` leaves `a + a(1 - a)` in a see-through window.
        // With dual-source blending the mix is one draw, `dst = src0 + dst * (1 - src1.a)`,
        // which the target rounds once. Without it the punch pass scales the destination by
        // `1 - k` and the draw over it adds `blurred * k`, rounding twice, which can leave lines
        // a level off across a flat colour.
        let blend_both = |src_factor, dst_factor| wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor,
                    dst_factor,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor,
                    dst_factor,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let (backdrop_module, backdrop_entries, backdrop_target) = match &subpixel_shader_module {
            Some(module) => (
                module,
                ("fs_backdrop_mix", "fs_backdrop_soft_mix"),
                blend_both(wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrc1Alpha),
            ),
            None => (
                &shader_module,
                ("fs_backdrop", "fs_backdrop_soft"),
                blend_both(wgpu::BlendFactor::One, wgpu::BlendFactor::One),
            ),
        };

        let backdrop_punch = subpixel_shader_module.is_none().then(|| {
            create_pipeline(
                "backdrop_punch",
                "vs_backdrop",
                "fs_backdrop_punch",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(blend_both(
                    wgpu::BlendFactor::Zero,
                    wgpu::BlendFactor::OneMinusSrcAlpha,
                ))],
                false,
                &shader_module,
            )
        });

        let backdrops = create_pipeline(
            "backdrops",
            "vs_backdrop",
            backdrop_entries.0,
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(backdrop_target.clone())],
            false,
            backdrop_module,
        );

        let opaque_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        };

        let gaussian = create_pipeline(
            "gaussian",
            "vs_blur",
            "fs_gaussian",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let pyramid_down = create_pipeline(
            "pyramid_down",
            "vs_blur",
            "fs_pyramid_down",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let pyramid_up = create_pipeline(
            "pyramid_up",
            "vs_blur",
            "fs_pyramid_up",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let soft_backdrops = (!uses_texture_instance_data).then(|| {
            create_pipeline(
                "backdrops_soft",
                "vs_backdrop",
                backdrop_entries.1,
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(backdrop_target)],
                false,
                backdrop_module,
            )
        });

        let solid_backdrops = create_pipeline(
            "backdrops_solid",
            "vs_backdrop",
            "fs_backdrop",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let solid_soft_backdrops = (!uses_texture_instance_data).then(|| {
            create_pipeline(
                "backdrops_solid_soft",
                "vs_backdrop",
                "fs_backdrop_soft",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(opaque_target.clone())],
                false,
                &shader_module,
            )
        });

        let blit = create_pipeline(
            "blit",
            "vs_blur",
            "fs_blit",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let composite = create_pipeline(
            "composite",
            "vs_layer",
            "fs_layer",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(premultiplied_target.clone())],
            false,
            &shader_module,
        );

        let composite_black = create_pipeline(
            "composite_black",
            "vs_layer",
            "fs_layer_on_black",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let composite_clear = create_pipeline(
            "composite_clear",
            "vs_layer",
            "fs_layer",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target.clone())],
            false,
            &shader_module,
        );

        let stretch = create_pipeline(
            "stretch",
            "vs_stretch",
            "fs_stretch",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(premultiplied_target.clone())],
            false,
            &shader_module,
        );

        let stretch_clear = create_pipeline(
            "stretch_clear",
            "vs_stretch",
            "fs_stretch",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(opaque_target)],
            false,
            &shader_module,
        );

        let masked = create_pipeline(
            "masked",
            "vs_blur",
            "fs_mask",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(premultiplied_target.clone())],
            false,
            &shader_module,
        );

        let blurred = create_pipeline(
            "blurred",
            "vs_blur",
            "fs_mask_gaussian",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(premultiplied_target)],
            false,
            &shader_module,
        );

        let quads = create_pipeline(
            "quads",
            "vs_quad",
            "fs_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let opaque_quads = create_pipeline(
            "opaque_quads",
            "vs_opaque_quad",
            "fs_opaque_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            true,
            &shader_module,
        );

        let fills = create_pipeline(
            "fills",
            "vs_fill",
            "fs_opaque_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            false,
            &shader_module,
        );

        let shadows = create_pipeline(
            "shadows",
            "vs_shadow",
            "fs_shadow",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let path_tiles = create_pipeline(
            "path_tiles",
            "vs_path_tile",
            "fs_path_tile",
            &layouts.globals,
            &layouts.path_tiles,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let underlines = create_pipeline(
            "underlines",
            "vs_underline",
            "fs_underline",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let mono_sprites = create_pipeline(
            "mono_sprites",
            "vs_mono_sprite",
            "fs_mono_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let subpixel_sprites = if let Some(subpixel_module) = &subpixel_shader_module {
            let subpixel_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };

            Some(create_pipeline(
                "subpixel_sprites",
                "vs_mono_sprite",
                "fs_subpixel_sprite",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(subpixel_blend),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                false,
                subpixel_module,
            ))
        } else {
            None
        };

        let subpixel_sprites_layered = subpixel_shader_module.as_ref().map(|subpixel_module| {
            create_pipeline(
                "subpixel_sprites_layered",
                "vs_mono_sprite",
                "fs_subpixel_sprite_layered",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                &[Some(color_target.clone())],
                false,
                subpixel_module,
            )
        });

        let poly_sprites = create_pipeline(
            "poly_sprites",
            "vs_poly_sprite",
            "fs_poly_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        let surfaces = create_pipeline(
            "surfaces",
            "vs_surface",
            "fs_surface",
            &layouts.globals,
            &layouts.surfaces,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            &[Some(color_target.clone())],
            false,
            &shader_module,
        );

        WgpuPipelines {
            backdrops,
            backdrop_punch,
            gaussian,
            pyramid_down,
            pyramid_up,
            soft_backdrops,
            solid_backdrops,
            solid_soft_backdrops,
            blit,
            composite,
            composite_clear,
            composite_black,
            stretch,
            stretch_clear,
            masked,
            blurred,
            quads,
            opaque_quads,
            fills,
            shadows,
            path_tiles,
            underlines,
            mono_sprites,
            subpixel_sprites,
            subpixel_sprites_layered,
            poly_sprites,
            surfaces,
            custom_target: color_target,
            custom: FxHashMap::default(),
            premultiplied_alpha,
        }
    }

    /// Begins a pass into `view` with `globals` bound, since draws inside a pass leave the
    /// globals to it.
    fn resume_pass<'a>(
        &mut self,
        encoder: &'a mut FrameEncoder,
        label: &str,
        target: &Canvas,
        load: wgpu::LoadOp<wgpu::Color>,
    ) -> CanvasPass<'a> {
        self.begin_pass(encoder, label, target, load, target.window())
    }

    /// Begins a pass into `target` whose draws go through `window`.
    fn begin_pass<'a>(
        &mut self,
        encoder: &'a mut FrameEncoder,
        label: &str,
        target: &Canvas,
        load: wgpu::LoadOp<wgpu::Color>,
        window: Window,
    ) -> CanvasPass<'a> {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        let globals = self.globals_for(window);
        CanvasPass::new(pass, target, globals, Ground::of(load))
    }

    /// The globals of draws through `window`.
    fn globals_for(&mut self, window: Window) -> Globals {
        let resources = &mut self.resources;
        resources
            .globals
            .bind(&resources.device, &resources.queue, window)
    }

    /// The whole frame, which a blur nothing clips reads.
    fn whole_frame(&self) -> Bounds<ScaledPixels> {
        Bounds::new(
            point(ScaledPixels(0.), ScaledPixels(0.)),
            self.frame_extent(),
        )
    }

    /// The frame's size in scaled pixels.
    fn frame_extent(&self) -> Size<ScaledPixels> {
        size(
            ScaledPixels(self.frame_size.0 as f32),
            ScaledPixels(self.frame_size.1 as f32),
        )
    }

    /// A scissor grown by `across` texels left and right and `down` texels up and down, within
    /// the target `level` times halved.
    fn grown(&self, rect: [u32; 4], across: u32, down: u32, level: usize) -> [u32; 4] {
        let (width, height) = shrunk(self.frame_size, 1 << level);
        let [left, top, w, h] = rect;
        let (x0, y0) = (left.saturating_sub(across), top.saturating_sub(down));
        let (x1, y1) = ((left + w + across).min(width), (top + h + down).min(height));
        [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
    }

    /// A bounds rectangle as a scissor for a target shrunk by the given factor.
    fn scissor(&self, bounds: Bounds<ScaledPixels>, shrink: u32) -> [u32; 4] {
        scissor_within(self.frame_size, bounds, shrink)
    }

    /// Draws a filtered layer back into its parent, clipped to the layer's bounds.
    fn composite_layer(
        &self,
        source: &Canvas,
        bounds: Bounds<ScaledPixels>,
        composite: Composite,
        instances: &InstanceBinding,
        pass: &mut CanvasPass<'_>,
    ) {
        let texture = self.sampled_bind_group("layer_bind_group", &source.view);
        self.composite_from(&texture, bounds, composite, instances, pass);
    }

    /// Draws a filtered layer back into its parent from the texture `texture` binds, clipped to
    /// the layer's bounds.
    fn composite_from(
        &self,
        texture: &wgpu::BindGroup,
        bounds: Bounds<ScaledPixels>,
        composite: Composite,
        instances: &InstanceBinding,
        pass: &mut CanvasPass<'_>,
    ) {
        let width = self.frame_size.0 as f32;
        let height = self.frame_size.1 as f32;
        // A layer whose edges fall between pixels covers the pixels they cross, so its scissor
        // takes them whole rather than cutting the edge it antialiases.
        let left = bounds.origin.x.0.floor().max(0.).min(width);
        let top = bounds.origin.y.0.floor().max(0.).min(height);
        let right = (bounds.origin.x.0 + bounds.size.width.0)
            .ceil()
            .max(0.)
            .min(width);
        let bottom = (bounds.origin.y.0 + bounds.size.height.0)
            .ceil()
            .max(0.)
            .min(height);
        if right <= left || bottom <= top {
            return;
        }
        let pipelines = &self.resources().pipelines;
        let whole = [left, top, right, bottom].map(|edge| edge as u32);
        let part = [whole[0], whole[1], whole[2] - whole[0], whole[3] - whole[1]];
        let ground = pass.bare(part);
        let mut draw = |pipeline: &wgpu::RenderPipeline, [left, top, right, bottom]: [u32; 4]| {
            if right <= left || bottom <= top {
                return;
            }
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &instances.bind_group, &[]);
            pass.set_bind_group(2, texture, &[]);
            pass.scissor([left, top, right - left, bottom - top]);
            // The whole composite is marked as drawn at the end, so its parts mark nothing.
            pass.draw_within(
                [],
                0..4,
                instances.first_instance..instances.first_instance + 1,
            );
        };
        #[cfg(test)]
        let composite = match composite {
            Composite::Masked { moved, .. } if self.whole => {
                Composite::Masked { flat: None, moved }
            }
            other => other,
        };
        match composite {
            Composite::Masked { flat, moved } => {
                let [flat, rest @ ..] = split(whole, flat);
                let onto = match (moved, ground) {
                    (true, Some(Ground::Clear)) => &pipelines.stretch_clear,
                    (true, _) => &pipelines.stretch,
                    (false, Some(Ground::Clear)) => &pipelines.composite_clear,
                    (false, Some(Ground::Black)) => &pipelines.composite_black,
                    (false, None) => &pipelines.composite,
                };
                draw(onto, flat);
                for part in rest {
                    draw(&pipelines.masked, part);
                }
            }
            Composite::Blurred => draw(&pipelines.blurred, whole),
        }
        pass.cover(Some(part));
        pass.unscissor();
    }

    /// Flattens open layers in source coordinates so nested backdrops can sample their ancestors.
    /// The original targets stay unchanged for their eventual filtered composites. `root` is the
    /// depth of the innermost open layer that dims, a backdrop root, and the flattening starts
    /// there instead of at the frame, so nothing under that layer reaches the blur.
    fn backdrop_source(
        &mut self,
        encoder: &mut FrameEncoder,
        frame: &Canvas,
        depth: usize,
        root: Option<usize>,
        clip: Option<Bounds<ScaledPixels>>,
        instance_offset: &mut u64,
    ) -> Result<Canvas> {
        if depth == 0 {
            return Ok(frame.clone());
        }
        let clip = clip.unwrap_or_else(|| self.whole_frame());
        // The blur may read a texel past the clip, which holds nothing.
        let part = self.scissor(clip.dilate(ScaledPixels(2.)), 1);
        let target = self.filter_part(FilterTarget::Backdrop, part);
        let mut sources = Vec::with_capacity(depth + 1);
        if root.is_none() {
            sources.push(frame.clone());
        }
        let from = root.unwrap_or(0);
        sources.extend((from..depth).map(|level| self.filter_view(FilterTarget::Layer(level))));
        let bounds = [0., 0., self.frame_size.0 as f32, self.frame_size.1 as f32];
        let sources = sources
            .into_iter()
            .map(|source| {
                let mask = MaskParams {
                    source_bounds: bounds,
                    fade_bounds: bounds,
                    scale: 1.,
                    ..Default::default()
                }
                .sampling(&source);
                let params = self.write_params("backdrop_source_params", instance_offset, &mask)?;
                Ok((source, Composite::of(&mask), params))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut pass = self.resume_pass(
            encoder,
            "backdrop_source",
            &target,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        );
        for (source, composite, params) in &sources {
            self.composite_layer(source, clip, *composite, params, &mut pass);
        }
        drop(pass);
        Ok(target)
    }

    /// Blurs a source and returns the target holding the result, at full size. A `spare` source
    /// is a layer nothing reads again, so the blur writes its result back into it rather than
    /// into a full-size target of its own.
    fn blur_source(
        &mut self,
        encoder: &mut FrameEncoder,
        source: &Canvas,
        spare: bool,
        sigma: f32,
        clip: Option<Bounds<ScaledPixels>>,
        reach: Bounds<ScaledPixels>,
        instance_offset: &mut u64,
    ) -> Result<Canvas> {
        match BlurPasses::for_sigma(sigma) {
            BlurPasses::Gaussian(sigma) => {
                self.gaussian_blur(encoder, source, spare, sigma, clip, reach, instance_offset)
            }
            BlurPasses::Pyramid(pyramid) => self.pyramid_blur(
                encoder,
                source,
                spare,
                pyramid,
                clip,
                reach,
                instance_offset,
            ),
        }
    }

    /// Blurs a source across into the scratch target and down into level zero, or back into a
    /// `spare` source, both at full size. The pass across covers the clip grown by the kernel,
    /// since the pass down reads that far above and below it.
    fn gaussian_blur(
        &mut self,
        encoder: &mut FrameEncoder,
        source: &Canvas,
        spare: bool,
        sigma: f32,
        clip: Option<Bounds<ScaledPixels>>,
        reach: Bounds<ScaledPixels>,
        instance_offset: &mut u64,
    ) -> Result<Canvas> {
        let scratch = self.gaussian_across(encoder, source, sigma, clip, reach, instance_offset)?;
        let down = self.write_params(
            "gaussian_down_bind_group",
            instance_offset,
            &BlurParams {
                direction: [0., 1.],
                radius: sigma,
                level: 0,
                reach: corners_of(reach),
            },
        )?;
        let settled = match spare {
            true => source.clone(),
            false => self.blurred_part(clip, 1.),
        };
        let gaussian = self.resources().pipelines.gaussian.clone();
        let within = clip.map(|clip| self.scissor(clip.dilate(ScaledPixels(1.)), 1));
        self.fullscreen_pass(
            encoder,
            "gaussian_down",
            &gaussian,
            &scratch,
            &settled,
            &down,
            within,
        );
        Ok(settled)
    }

    /// Blurs a source across into the scratch target and returns it. The pass covers the clip
    /// grown by the kernel, since the pass down reads that far above and below it.
    fn gaussian_across(
        &mut self,
        encoder: &mut FrameEncoder,
        source: &Canvas,
        sigma: f32,
        clip: Option<Bounds<ScaledPixels>>,
        reach: Bounds<ScaledPixels>,
        instance_offset: &mut u64,
    ) -> Result<Canvas> {
        let across = self.write_params(
            "gaussian_across_bind_group",
            instance_offset,
            &BlurParams {
                direction: [1., 0.],
                radius: sigma,
                level: 0,
                reach: corners_of(reach),
            },
        )?;
        let gaussian = self.resources().pipelines.gaussian.clone();
        let reach = (sigma * GAUSSIAN_REACH).ceil() + 1.;
        let within = clip.map(|clip| self.scissor(clip.dilate(ScaledPixels(reach)), 1));
        // The pass down reads a texel past what the pass across writes.
        let part = clip.unwrap_or_else(|| self.whole_frame());
        let part = self.scissor(part.dilate(ScaledPixels(reach + 2.)), 1);
        let scratch = self.filter_part(FilterTarget::Scratch, part);
        self.fullscreen_pass(
            encoder,
            "gaussian_across",
            &gaussian,
            source,
            &scratch,
            &across,
            within,
        );
        Ok(scratch)
    }

    /// The full-size target a backdrop's blur ends in, which holds what its last pass writes,
    /// `margin` past `clip`, and what a kept copy takes of it.
    fn blurred_part(&mut self, clip: Option<Bounds<ScaledPixels>>, margin: f32) -> Canvas {
        let clip = clip.unwrap_or_else(|| self.whole_frame());
        let part = self.scissor(clip.dilate(ScaledPixels(margin.max(2.) + 1.)), 1);
        self.filter_part(FilterTarget::Level(0), part)
    }

    /// The target of a blur level, which holds what its widest pass writes, `margin` past `clip`.
    fn level_part(
        &mut self,
        target: FilterTarget,
        clip: Option<Bounds<ScaledPixels>>,
        margin: f32,
    ) -> Canvas {
        let clip = clip.unwrap_or_else(|| self.whole_frame());
        let margin = margin + texel(target.level());
        let part = self.scissor(clip.dilate(ScaledPixels(margin)), 1 << target.level());
        self.filter_part(target, part)
    }

    /// Blurs a source with a [`Pyramid`]: down to the deepest level, a gaussian across and down
    /// there, and back up to full size. Returns the target holding the result: level zero, or a
    /// `spare` source.
    fn pyramid_blur(
        &mut self,
        encoder: &mut FrameEncoder,
        source: &Canvas,
        spare: bool,
        pyramid: Pyramid,
        clip: Option<Bounds<ScaledPixels>>,
        reach: Bounds<ScaledPixels>,
        instance_offset: &mut u64,
    ) -> Result<Canvas> {
        let deepest = pyramid.levels;
        let reach = corners_of(reach);
        // A pass reads a level of its own, so each gets its own parameters, which name it.
        let mut params = |label: &str, level: usize, direction: [f32; 2], radius: f32| {
            self.write_params(
                label,
                instance_offset,
                &BlurParams {
                    direction,
                    radius,
                    level: level as u32,
                    reach,
                },
            )
        };
        let reads = (0..=deepest)
            .map(|level| params("pyramid_bind_group", level, [0., 0.], 0.))
            .collect::<Result<Vec<_>>>()?;
        let across = params("pyramid_across", deepest, [1., 0.], pyramid.sigma)?;
        let along = params("pyramid_along", deepest, [0., 1.], pyramid.sigma)?;
        let levels: Vec<Canvas> = (0..=deepest)
            .map(|level| match (level, spare) {
                (0, true) => source.clone(),
                (0, false) => self.blurred_part(clip, pyramid.up_margin(0)),
                _ => self.level_part(FilterTarget::Level(level), clip, pyramid.down_margin(level)),
            })
            .collect();
        let spread = self.level_part(FilterTarget::Spread(deepest), clip, pyramid.across_margin());
        let resources = self.resources();
        let down = resources.pipelines.pyramid_down.clone();
        let up = resources.pipelines.pyramid_up.clone();
        let gaussian = resources.pipelines.gaussian.clone();

        // The targets are never cleared, so a pass reads stale texels past what the one before
        // it wrote. Each pass writes the clip grown by everything the passes after it read, which
        // keeps those stale texels out of the clip.
        let frame = self.frame_size;
        let within = |level: usize, margin: f32| {
            clip.map(|clip| scissor_within(frame, clip.dilate(ScaledPixels(margin)), 1 << level))
        };

        for level in 1..=deepest {
            let from = match level {
                1 => source,
                _ => &levels[level - 1],
            };
            self.fullscreen_pass(
                encoder,
                "pyramid_down",
                &down,
                from,
                &levels[level],
                &reads[level - 1],
                within(level, pyramid.down_margin(level)),
            );
        }
        self.fullscreen_pass(
            encoder,
            "pyramid_across",
            &gaussian,
            &levels[deepest],
            &spread,
            &across,
            within(deepest, pyramid.across_margin()),
        );
        self.fullscreen_pass(
            encoder,
            "pyramid_along",
            &gaussian,
            &spread,
            &levels[deepest],
            &along,
            within(deepest, pyramid.along_margin()),
        );
        for level in (0..deepest).rev() {
            self.fullscreen_pass(
                encoder,
                "pyramid_up",
                &up,
                &levels[level + 1],
                &levels[level],
                &reads[level + 1],
                within(level, pyramid.up_margin(level)),
            );
        }
        Ok(levels[0].clone())
    }

    /// Blurs a backdrop's source with a [`SoftBlur`] and returns its deepest level, which the soft
    /// backdrop pipeline samples.
    fn soft_blur(
        &mut self,
        encoder: &mut FrameEncoder,
        source: &Canvas,
        soft: SoftBlur,
        clip: Option<Bounds<ScaledPixels>>,
        instance_offset: &mut u64,
    ) -> Result<Canvas> {
        let deepest = soft.levels;
        let reach = corners_of(self.whole_frame());
        let mut params = |label: &str, level: usize, direction: [f32; 2], radius: f32| {
            self.write_params(
                label,
                instance_offset,
                &BlurParams {
                    direction,
                    radius,
                    level: level as u32,
                    reach,
                },
            )
        };
        // A pass down names the level it reads.
        let reads = (0..deepest)
            .map(|level| params("soft_down", level, [0., 0.], 0.))
            .collect::<Result<Vec<_>>>()?;
        let across = params("soft_across", deepest, [1., 0.], soft.sigma)?;
        let along = params("soft_along", deepest, [0., 1.], soft.sigma)?;
        let levels: Vec<Canvas> = (1..=deepest)
            .map(|level| self.level_part(FilterTarget::Level(level), clip, soft.down_margin(level)))
            .collect();
        let spread = self.level_part(FilterTarget::Spread(deepest), clip, soft.across_margin());
        let resources = self.resources();
        let down = resources.pipelines.pyramid_down.clone();
        let gaussian = resources.pipelines.gaussian.clone();
        let blurred = levels.last().context("a pyramid halves at least once")?;

        // As in a pyramid, the targets are never cleared, so each pass writes the clip grown by
        // everything the passes after it read.
        let frame = self.frame_size;
        let within = |level: usize, margin: f32| {
            clip.map(|clip| scissor_within(frame, clip.dilate(ScaledPixels(margin)), 1 << level))
        };
        let mut from = source;
        for ((level, read), target) in (1..=deepest).zip(&reads).zip(&levels) {
            self.fullscreen_pass(
                encoder,
                "soft_down",
                &down,
                from,
                target,
                read,
                within(level, soft.down_margin(level)),
            );
            from = target;
        }
        self.fullscreen_pass(
            encoder,
            "soft_across",
            &gaussian,
            blurred,
            &spread,
            &across,
            within(deepest, soft.across_margin()),
        );
        self.fullscreen_pass(
            encoder,
            "soft_along",
            &gaussian,
            &spread,
            blurred,
            &along,
            within(deepest, soft.along_margin()),
        );
        Ok(blurred.clone())
    }

    /// Halves a backdrop's source level by level for a [`StackedBlur`] and blurs the levels its
    /// runs sample, which stay in the level targets.
    fn stacked_blur(
        &mut self,
        encoder: &mut FrameEncoder,
        source: &Canvas,
        stacked: &StackedBlur,
        clip: Bounds<ScaledPixels>,
        instance_offset: &mut u64,
    ) -> Result<()> {
        let reach = corners_of(self.whole_frame());
        let mut from = source.clone();
        for level in 1..=stacked.deepest() {
            let mut params = |label: &str, level: usize, direction: [f32; 2], radius: f32| {
                self.write_params(
                    label,
                    instance_offset,
                    &BlurParams {
                        direction,
                        radius,
                        level: level as u32,
                        reach,
                    },
                )
            };
            let sigma = stacked.gaussian(level);
            // A pass down names the level it reads.
            let read = params("stacked_down", level - 1, [0., 0.], 0.)?;
            let gaussian = match sigma > 0. {
                true => Some((
                    params("stacked_across", level, [1., 0.], sigma)?,
                    params("stacked_along", level, [0., 1.], sigma)?,
                )),
                false => None,
            };
            let target = self.level_part(
                FilterTarget::Level(level),
                Some(clip),
                stacked.down_margin(level),
            );
            // As in a pyramid, the targets are never cleared, so each pass writes the clip grown
            // by everything the passes after it read.
            let frame = self.frame_size;
            let within = |margin: f32| {
                let grown = clip.dilate(ScaledPixels(margin));
                Some(scissor_within(frame, grown, 1 << level))
            };
            let down = self.resources().pipelines.pyramid_down.clone();
            self.fullscreen_pass(
                encoder,
                "stacked_down",
                &down,
                &from,
                &target,
                &read,
                within(stacked.down_margin(level)),
            );
            if let Some((across, along)) = gaussian {
                let done = stacked.done_margin(level);
                let (sideways, whole) = (within(done + stacked.spread(level)), within(done));
                let spread = self.level_part(
                    FilterTarget::Spread(level),
                    Some(clip),
                    done + stacked.spread(level),
                );
                let gaussian = self.resources().pipelines.gaussian.clone();
                self.fullscreen_pass(
                    encoder,
                    "stacked_across",
                    &gaussian,
                    &target,
                    &spread,
                    &across,
                    sideways,
                );
                self.fullscreen_pass(
                    encoder,
                    "stacked_along",
                    &gaussian,
                    &spread,
                    &target,
                    &along,
                    whole,
                );
            }
            from = target;
        }
        Ok(())
    }

    /// The runs of backdrops from the batch at `index` on that a [`StackedBlur`] can blur
    /// together: those drawn after one another, each within the bounds of the one under it, with at
    /// most a few things between them that lie beside the runs over them, as a scrollbar's thumb does.
    /// `None` for a run nothing is stacked on, and on an adapter that cannot sample a level.
    fn stack_at(&self, scene: &Scene, batches: &[PrimitiveBatch], index: usize) -> Option<Stack> {
        if self.software || self.resources().pipelines.soft_backdrops.is_none() {
            return None;
        }
        #[cfg(test)]
        if self.unstacked {
            return None;
        }
        let layer = |batch: &PrimitiveBatch| scene.filtered(scene.batch_order(batch));
        let first = layer(batches.get(index)?);
        let mut runs = SmallVec::new();
        let mut places = SmallVec::new();
        let mut sigmas: SmallVec<[f32; 4]> = SmallVec::new();
        let mut clips: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
        // What is drawn between two runs and will be drawn after them instead.
        let mut between: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
        for (place, batch) in batches.iter().enumerate().skip(index) {
            let PrimitiveBatch::Backdrops(range) = batch else {
                match small_batch(scene, batch) {
                    Some(items) if layer(batch) == first => between.extend(items),
                    _ => break,
                }
                continue;
            };
            let blur = self.backdrop_blur(&scene.backdrops[range.clone()], false);
            let clip = blur.clip?;
            let within = clips
                .last()
                .is_none_or(|under| under.intersect(&clip) == clip);
            let clear = between.iter().all(|item| !item.intersects(&clip));
            if !within || !clear || layer(batch) != first {
                break;
            }
            runs.push(range.clone());
            places.push(place);
            sigmas.push(blur.sigma);
            clips.push(clip);
        }
        if runs.len() < 2 {
            return None;
        }
        Some(Stack {
            shown: SmallVec::new(),
            runs,
            batches: places,
            blur: StackedBlur::for_sigmas(sigmas)?,
            clip: clips[0],
        })
    }

    /// Draws one full-screen pass from `source` into `target`, within `within` when it is given.
    /// The target is loaded rather than cleared, since the pass writes every texel it covers.
    fn fullscreen_pass(
        &mut self,
        encoder: &mut FrameEncoder,
        label: &str,
        pipeline: &wgpu::RenderPipeline,
        source: &Canvas,
        target: &Canvas,
        instances: &InstanceBinding,
        within: Option<[u32; 4]>,
    ) {
        let texture = self.sampled_bind_group("backdrop_texture_bind_group", &source.view);
        let window = target.sampling(source);
        let mut pass = self.begin_pass(encoder, label, target, wgpu::LoadOp::Load, window);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.set_bind_group(2, &texture, &[]);
        if let Some(within) = within {
            pass.scissor(within);
        }
        pass.draw(0..4, instances.first_instance..instances.first_instance + 1);
    }

    /// Draws a run of backdrops over what they cover with `blurred`: the blur at full size, or
    /// with `soft` the level a [`SoftBlur`] stopped at.
    fn draw_backdrops(
        &mut self,
        backdrops: &[Backdrop],
        binding: &InstanceBinding,
        blurred: &Canvas,
        soft: bool,
        ranges: impl IntoIterator<Item = Range<u32>>,
        pass: &mut CanvasPass<'_>,
    ) {
        let globals = self.globals_for(pass.sampling(blurred));
        let texture = self.sampled_bind_group("backdrop_blurred_bind_group", &blurred.view);
        let pipelines = &self.resources().pipelines;
        let (copy, solid) = match (
            soft,
            &pipelines.soft_backdrops,
            &pipelines.solid_soft_backdrops,
        ) {
            (true, Some(soft), Some(solid)) => (soft, solid),
            _ => (&pipelines.backdrops, &pipelines.solid_backdrops),
        };
        pass.set_bind_group(0, &globals.renderer, &[]);
        pass.set_bind_group(1, &binding.bind_group, &[]);
        pass.set_bind_group(2, &texture, &[]);
        #[cfg(test)]
        let blended = self.whole;
        #[cfg(not(test))]
        let blended = false;
        let replaces = |backdrop: &Backdrop| !blended && replaces(backdrop);
        for range in ranges {
            let mut start = range.start;
            for alike in backdrops[range.start as usize..range.end as usize]
                .chunk_by(|a, b| replaces(a) == replaces(b))
            {
                let first = binding.first_instance + start;
                let instances = first..first + alike.len() as u32;
                start += alike.len() as u32;
                if replaces(&alike[0]) {
                    pass.set_pipeline(solid);
                    pass.draw(0..4, instances);
                    continue;
                }
                // Without dual-source blending the hole goes first and the blurred copy into it
                // second, together `dst = mix(dst, blurred, k)`.
                if let Some(punch) = &pipelines.backdrop_punch {
                    pass.set_pipeline(punch);
                    pass.draw(0..4, instances.clone());
                }
                pass.set_pipeline(copy);
                pass.draw(0..4, instances);
            }
        }
    }

    /// What one filter target holds for this frame: the part [`Self::filter_part`] was last asked
    /// for, or the whole frame (shrunk for a blur level) in a target created for it if no frame
    /// has drawn through it since it was last released.
    fn filter_view(&mut self, target: FilterTarget) -> Canvas {
        let frame = self.frame_at(target);
        let now = self.frame_time;
        if self.resources.filter_targets.slot(target).is_none() {
            let created = self.create_target(target, frame);
            *self.resources.filter_targets.slot(target) = Some(created);
        }
        let slot = self.resources.filter_targets.slot(target);
        slot.as_mut()
            .expect("the target was just created")
            .touch(now, frame)
    }

    /// One filter target, made to hold `part` of the frame, given in texels of the target's
    /// level. The target has room to spare, so a part that moves or grows a little does not
    /// replace it. What the target held before is lost.
    fn filter_part(&mut self, target: FilterTarget, part: [u32; 4]) -> Canvas {
        let frame = self.frame_at(target);
        #[cfg(test)]
        let part = match self.whole {
            true => [0, 0, frame.0, frame.1],
            false => part,
        };
        let now = self.frame_time;
        let need = canvas::roomy((part[2], part[3]), frame);
        let replacement = match self.resources.filter_targets.slot(target) {
            Some(held) if held.level == target.level() => held.resized(need, now),
            _ => Some(need),
        };
        if let Some(size) = replacement {
            let mut created = self.create_target(target, size);
            created.peak = need;
            *self.resources.filter_targets.slot(target) = Some(created);
        }
        let slot = self.resources.filter_targets.slot(target);
        let held = slot.as_mut().expect("the target was just created");
        // A target that reaches past the frame's edge starts earlier instead.
        let size = held.size();
        held.origin = [
            part[0].min(frame.0.saturating_sub(size.0)) as i32,
            part[1].min(frame.1.saturating_sub(size.1)) as i32,
        ];
        held.touch(now, frame)
    }

    /// The size of the frame in texels of a filter target's level.
    fn frame_at(&self, target: FilterTarget) -> (u32, u32) {
        shrunk(
            (self.frame_size.0.max(1), self.frame_size.1.max(1)),
            1 << target.level(),
        )
    }

    fn create_target(&self, target: FilterTarget, size: (u32, u32)) -> Scratch {
        let usage = match (target, self.software) {
            // A software adapter copies the frame into the window; see `software`.
            (FilterTarget::Frame, true) => {
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
            }
            // The layer and backdrop caches copy blurred results out of these.
            (
                FilterTarget::Layer(_)
                | FilterTarget::Scratch
                | FilterTarget::Level(_)
                | FilterTarget::Lift(_)
                | FilterTarget::LiftAcross(_),
                _,
            ) => {
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
            }
            (FilterTarget::Kept(..), _) => {
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
            }
            _ => wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        };
        let mut created = Scratch::new(
            &self.resources.device,
            &target.label(),
            self.target_format,
            size,
            1,
            usage,
            self.frame_time,
        );
        created.level = target.level();
        created.packed = matches!(target, FilterTarget::Lift(_) | FilterTarget::LiftAcross(_));
        created
    }
}

impl WgpuRenderer {
    /// Records the new drawable size and reconfigures the surface when one is present.
    /// The size is kept even without GPU resources so that recovery restores it.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;

        if width == self.surface_config.width && height == self.surface_config.height {
            return;
        }

        let clamped_width = width.min(self.max_texture_size);
        let clamped_height = height.min(self.max_texture_size);
        if clamped_width != width || clamped_height != height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                width, height, self.max_texture_size, clamped_width, clamped_height
            );
        }
        self.surface_config.width = clamped_width.max(1);
        self.surface_config.height = clamped_height.max(1);
        self.discard_held_frame();

        let Some(core) = self.core_mut() else {
            return;
        };
        let resources = &mut core.resources;

        // Wait for any in-flight GPU work to complete before destroying textures
        if let Err(e) = resources.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        }) {
            warn!("Failed to poll device during resize: {e:?}");
        }

        // Destroy the old targets before configuring the surface to avoid GPU memory spikes.
        // The next frame that needs them recreates them at the new size.
        resources.invalidate_intermediate_textures();

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
        if let Some(core) = self.core_mut() {
            // Kept layers hold text drawn for the old layout.
            if core.is_bgr != is_bgr {
                core.resources.layer_cache.clear();
                core.resources.backdrop_cache.clear();
            }
            core.is_bgr = is_bgr;
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        if new_alpha_mode == self.surface_config.alpha_mode {
            return;
        }
        self.surface_config.alpha_mode = new_alpha_mode;
        let format = SurfaceFormats::of(&self.surface_config).view;
        self.discard_held_frame();

        let Some(core) = self.core_mut() else {
            return;
        };
        core.rebuild_pipelines(format, new_alpha_mode);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        }
    }

    pub fn sprite_atlas(&self) -> &Rc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.core().is_some_and(|core| core.dual_source_blending)
    }

    /// Returns `None` once GPU resources have been released by `destroy` or a pending
    /// device recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        let adapter_info = &self.core()?.adapter_info;
        Some(GpuSpecs {
            is_software_emulated: adapter_info.device_type == wgpu::DeviceType::Cpu,
            device_name: adapter_info.name.clone(),
            driver_name: adapter_info.driver.clone(),
            driver_info: adapter_info.driver_info.clone(),
        })
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    /// Renders `scene` at the window's drawable size into an offscreen texture and reads it
    /// back, without presenting anything.
    #[cfg(all(not(target_family = "wasm"), any(test, feature = "test-support")))]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        background: gpui::WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        anyhow::ensure!(
            !self.device_lost(),
            "render_to_image unavailable while recovering from a lost device"
        );
        let opaque = background == gpui::WindowBackgroundAppearance::Opaque;
        let clear_color = if opaque {
            wgpu::Color::BLACK
        } else {
            wgpu::Color::TRANSPARENT
        };
        let size = self.viewport_size();
        let core = self
            .core_mut()
            .context("render_to_image unavailable without GPU resources")?;
        let target = core.create_render_target(size);
        let pixels = core
            .render_frame(
                scene,
                &target.texture,
                &target.view,
                size,
                clear_color,
                None,
            )
            .and_then(|()| core.read_render_target(&target));
        // A GPU error explains a failed readback, so report it first.
        if let Some(error) = self
            .device_errors
            .observe_error(&mut self.observed_error_generation)
        {
            anyhow::bail!("GPU error while rendering to an image: {error}");
        }
        let pixels = pixels?;
        if opaque {
            gpui::BgraImage::from_bgra(pixels.width, pixels.height, pixels.bytes)
        } else {
            gpui::BgraImage::from_premultiplied_bgra(pixels.width, pixels.height, pixels.bytes)
        }
    }

    /// Renders the scene and presents it at once. Returns false when no frame reached the
    /// surface, in which case the caller should try again later.
    ///
    /// On a software adapter the present may still be running on the present thread when this
    /// returns. See [`Self::finish_present`].
    pub fn draw(&mut self, scene: &Scene) -> bool {
        self.held_frame = None;
        let Some(frame) = self.render(scene) else {
            return false;
        };
        self.present(frame);
        true
    }

    /// Renders the scene and submits its GPU work but keeps the frame back until
    /// [`Self::present_held`]. Drawing ahead like this gives a frame the whole interval up to
    /// its present, rather than whatever the compositor leaves after it asks for one.
    pub fn draw_held(&mut self, scene: &Scene) -> bool {
        self.held_frame = None;
        let Some(frame) = self.render(scene) else {
            return false;
        };
        self.held_frame = Some(frame);
        true
    }

    /// Whether a frame from [`Self::draw_held`] is waiting to be presented.
    pub fn has_held_frame(&self) -> bool {
        self.held_frame.is_some()
    }

    /// Presents the frame that [`Self::draw_held`] kept back. Returns false when there was none.
    /// Like [`Self::draw`], it may return before the present is done.
    pub fn present_held(&mut self) -> bool {
        let Some(frame) = self.held_frame.take() else {
            return false;
        };
        self.present(frame);
        true
    }

    /// Drops a held frame unpresented, because the surface is about to change under it. The
    /// next [`Self::needs_redraw`] then asks for a new one. A frame already handed to the present
    /// thread cannot be taken back, so this waits for it instead.
    fn discard_held_frame(&mut self) {
        self.finish_present();
        if self.held_frame.take().is_some() {
            self.needs_redraw = true;
        }
    }

    /// Waits until the frame handed to the present thread, if any, has reached the compositor.
    /// The renderer does this itself before it takes the next swapchain image or changes the
    /// surface. A platform calls it before changing state that the compositor applies together
    /// with a frame, such as a Wayland surface's double-buffered state, so the change cannot
    /// ride along with the frame still being presented.
    pub fn finish_present(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(present_thread) = &mut self.present_thread {
            present_thread.finish();
        }
    }

    fn present(&mut self, frame: wgpu::SurfaceTexture) {
        let RendererState::Ready { core, .. } = &self.state else {
            return;
        };
        #[cfg(not(target_family = "wasm"))]
        let frame = match &mut self.present_thread {
            Some(present_thread) => match present_thread.present(&core.resources.queue, frame) {
                Ok(()) => {
                    gpui::frame_stats::mark_presented();
                    return;
                }
                Err(frame) => frame,
            },
            None => frame,
        };
        let present_start = gpui::frame_stats::start();
        core.resources.queue.present(frame);
        gpui::frame_stats::record(gpui::frame_stats::Phase::QueuePresent, present_start);
        gpui::frame_stats::mark_presented();
    }

    /// Acquires a surface texture, renders the scene into it and submits the work. Returns
    /// None when the surface could not give a texture or the frame failed.
    fn render(&mut self, scene: &Scene) -> Option<wgpu::SurfaceTexture> {
        // The surface hands out one image at a time, and the frame in flight still holds it.
        // Waiting first also lets this frame see an error that present ran into.
        let wait_start = gpui::frame_stats::start();
        self.finish_present();
        gpui::frame_stats::record(gpui::frame_stats::Phase::PresentWaitInPresent, wait_start);

        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if matches!(self.state, RendererState::Ready { .. }) {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.unconfigure_surface();
            }
            return None;
        }

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        let RendererState::Ready { surface, core } = &mut self.state else {
            return None;
        };

        if let Some(error) = self.last_surface_error.take().or_else(|| {
            self.device_errors
                .observe_error(&mut self.observed_error_generation)
        }) {
            self.failed_frame_count += 1;
            log::error!(
                "GPU error during frame (failure {} of 10): {error}",
                self.failed_frame_count
            );

            // TBD. Does retrying more actually help?
            if self.failed_frame_count > 10 {
                panic!("Too many consecutive GPU errors. Last error: {error}");
            } else if self.failed_frame_count > 5 {
                self.atlas.clear();
                self.needs_redraw = true;
                self.failed_frame_count = 0;
                return None;
            }
        } else {
            self.failed_frame_count = 0;
        }

        let acquire_start = gpui::frame_stats::start();
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Textures must be destroyed before the surface can be reconfigured.
                drop(frame);
                surface.configure(&core.resources.device, &self.surface_config);
                return None;
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(&core.resources.device, &self.surface_config);
                return None;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return None;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.last_surface_error = Some("Surface texture validation error".to_string());
                return None;
            }
        };

        gpui::frame_stats::record(gpui::frame_stats::Phase::Acquire, acquire_start);
        // The acquired texture is the authority on frame dimensions; the surface
        // configuration is only a request.
        let size = Size {
            width: DevicePixels(frame.texture.width() as i32),
            height: DevicePixels(frame.texture.height() as i32),
        };
        let frame_view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(SurfaceFormats::of(&self.surface_config).view),
            ..Default::default()
        });
        let encode_start = gpui::frame_stats::start();
        if let Err(error) = core.render_frame(
            scene,
            &frame.texture,
            &frame_view,
            size,
            wgpu::Color::TRANSPARENT,
            None,
        ) {
            log::error!("{error:#}");
            return None;
        }

        gpui::frame_stats::record(gpui::frame_stats::Phase::Encode, encode_start);
        #[cfg(not(target_family = "wasm"))]
        if core.atlas.take_dropped_textures() {
            core.atlas.schedule_reclaim_poll();
        }
        Some(frame)
    }
}

impl WgpuRendererCore {
    fn new(
        context: &WgpuContext,
        atlas: Rc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        let device = Arc::clone(&context.device);
        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new();
        let uses_texture_instance_data = context.uses_texture_instance_data();
        let dual_source_blending = context.supports_dual_source_blending();
        let adapter_info = context.adapter.get_info();
        let software = adapter_info.device_type == wgpu::DeviceType::Cpu;
        let bind_group_layouts =
            Self::create_bind_group_layouts(&device, uses_texture_instance_data);
        let pipelines = Self::create_pipelines(
            &device,
            &bind_group_layouts,
            target_format,
            alpha_mode,
            dual_source_blending,
            uses_texture_instance_data,
        );
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (
            instance_data,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
        ) = if uses_texture_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = INITIAL_INSTANCE_DATA_SIZE.min(max_instance_data_size);
            let (instance_data, capacity) =
                Self::create_instance_texture(&device, initial_capacity, max_texture_dimension);
            (
                instance_data,
                capacity,
                max_instance_data_size,
                INSTANCE_TEXTURE_TEXEL_SIZE,
            )
        } else {
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            let initial_capacity = INITIAL_INSTANCE_DATA_SIZE.min(max_buffer_size);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance_buffer"),
                size: initial_capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (
                InstanceData::Storage(buffer),
                initial_capacity,
                max_buffer_size,
                device.limits().min_storage_buffer_offset_alignment as u64,
            )
        };
        let globals = FrameGlobals::new(
            &device,
            bind_group_layouts.globals.clone(),
            bind_group_layouts.shader_globals.clone(),
        );
        let max_texture_size = device.limits().max_texture_dimension_2d;
        let params =
            (!uses_texture_instance_data).then(|| ParamSlots::new(&device, INITIAL_PARAM_SLOTS));

        Self {
            resources: WgpuResources {
                device,
                queue,
                pipelines,
                bind_group_layouts,
                atlas_sampler,
                atlas_texture_bind_groups: FxHashMap::default(),
                globals,
                instance_data,
                instance_bind_group: None,
                // Offscreen targets are created by the first frame that draws through them,
                // once the target is known to be healthy, and released again when they go unused.
                filter_targets: FilterTargets::default(),
                layer_cache: LayerCache::default(),
                backdrop_cache: BackdropCache::default(),
                params,
            },
            atlas,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
            instance_data_peak: 0,
            staged: Vec::new(),
            instance_data_window: Instant::now(),
            uses_texture_instance_data,
            frame_time: Instant::now(),
            frame_size: (0, 0),
            rendering_params,
            is_bgr: false,
            dual_source_blending,
            transient_attachments: context.supports_transient_attachments(),
            adapter_info,
            software,
            depth_texture: None,
            target_format,
            max_texture_size,
            path_data: Default::default(),
            layer_groups: Vec::new(),
            layer_plans: Vec::new(),
            layer_key: Vec::new(),
            lifts: Vec::new(),
            lifted: Vec::new(),
            layer_clips: Vec::new(),
            lift_sizes: [(0, 0); LIFT_SLOTS],
            layer_parts: Vec::new(),
            lift_of_effect: Vec::new(),
            #[cfg(test)]
            unlifted: false,
            backdrop_plans: Vec::new(),
            backdrop_stacks: Vec::new(),
            shown_runs: Vec::new(),
            backdrop_key: Vec::new(),
            backdrop_scratch: KeyScratch::default(),
            batches: Vec::new(),
            covered: Vec::new(),
            #[cfg(test)]
            uncut: false,
            #[cfg(test)]
            unstacked: false,
            #[cfg(test)]
            whole: false,
        }
    }

    fn resources(&self) -> &WgpuResources {
        &self.resources
    }

    fn rebuild_pipelines(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) {
        #[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
        {
            self.target_format = surface_format;
        }
        self.resources.pipelines = Self::create_pipelines(
            &self.resources.device,
            &self.resources.bind_group_layouts,
            surface_format,
            alpha_mode,
            self.dual_source_blending,
            self.uses_texture_instance_data,
        );
        // Kept layers and backdrops were drawn and blended by the old pipelines.
        self.resources.layer_cache.clear();
        self.resources.backdrop_cache.clear();
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        &mut self.resources
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        target: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.max_texture_size
                && size.height.0 as u32 <= self.max_texture_size,
            "render target size {size:?} exceeds maximum texture dimension {}",
            self.max_texture_size
        );

        // A backdrop near the right or bottom edge reads what the scene drew past it, so the
        // frame is drawn that much larger and only the window's part of it is shown. A frame
        // drawn straight into the window has nowhere to put it.
        let overscan = match self.uses_texture_instance_data {
            true => (0, 0),
            false => (
                (scene.overscan.width.0.max(0) as u32)
                    .min(self.max_texture_size - size.width.0 as u32),
                (scene.overscan.height.0.max(0) as u32)
                    .min(self.max_texture_size - size.height.0 as u32),
            ),
        };
        let frame_size = (
            size.width.0 as u32 + overscan.0,
            size.height.0 as u32 + overscan.1,
        );
        if frame_size != self.frame_size {
            self.resources.invalidate_intermediate_textures();
            self.frame_size = frame_size;
        }
        self.frame_time = Instant::now();

        let overscanned = overscan != (0, 0);
        self.record_frame(
            scene,
            target,
            target_view,
            clear_color,
            overscanned,
            queries,
        )
        .inspect_err(|_| {
            // Queue writes are staged before encoding; flush them even if the frame fails.
            self.upload_staged();
            self.resources.queue.submit(std::iter::empty());
        })
    }

    fn record_frame(
        &mut self,
        scene: &Scene,
        frame: &wgpu::Texture,
        frame_view: &wgpu::TextureView,
        clear_color: wgpu::Color,
        overscanned: bool,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        let mut instance_offset = 0;
        if let Some(params) = self.resources.params.as_mut() {
            params.used = 0;
        }
        let filtered = !(scene.backdrops.is_empty() && scene.effects.is_empty())
            && !self.uses_texture_instance_data;
        // GPU queries time one pass from start to end, so only a frame drawn in a single pass is
        // measured.
        let mut queries = queries.filter(|_| !filtered);
        let instance_bindings = self
            .write_instances(scene, &mut instance_offset)
            .with_context(|| {
                format!(
                    "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} monochrome sprites, {} subpixel sprites, {} polychrome sprites",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                )
            })?;
        let depth_scale = quad_depth_scale(scene.quads.len());
        let viewport_size = [self.frame_size.0 as f32, self.frame_size.1 as f32];
        let premultiplied_alpha = self.resources().pipelines.premultiplied_alpha as u32;
        self.resources.globals.begin(
            GlobalParams {
                viewport_size,
                path_paint_base: instance_bindings.path_tiles.paint_base,
                path_curve_base: instance_bindings.path_tiles.curve_base,
                depth_scale,
                quad_count: scene.quads.len() as u32,
                premultiplied_alpha,
                ..GlobalParams::default()
            },
            ShaderGlobals {
                viewport_size,
                premultiplied_alpha,
                ..ShaderGlobals::default()
            },
            GammaParams {
                gamma_ratios: self.rendering_params.gamma_ratios,
                grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
                subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
                is_bgr: self.is_bgr as u32,
                _pad: 0,
            },
        );
        // Every step below walks the frame's batches, which are worked out once.
        let mut batches = std::mem::take(&mut self.batches);
        batches.clear();
        batches.extend(scene.batches());
        self.prepare_texture_bind_groups(&batches);
        let mut covered = std::mem::take(&mut self.covered);
        hidden::find(scene, &batches, self.frame_size, &mut covered);
        #[cfg(test)]
        if self.uncut {
            covered.clear();
        }
        let mut groups = std::mem::take(&mut self.layer_groups);
        let mut plans = std::mem::take(&mut self.layer_plans);
        plans.clear();
        groups.clear();
        if filtered {
            layer_clip::find(scene, &mut self.layer_clips);
            self.plan_layers(scene, &batches, &mut groups, &mut plans);
        }
        self.plan_lifts(scene, &groups, &plans);
        self.plan_backdrops(scene, &batches, filtered);
        // Without the depth pre-pass the frame takes no depth attachment, as no fork pass does.
        let depth_view = match DEPTH_PREPASS {
            true => {
                let (width, height) = self.frame_size;
                self.ensure_depth_texture(size(
                    DevicePixels(width as i32),
                    DevicePixels(height as i32),
                ));
                let depth_texture = self.depth_texture.as_ref();
                Some(depth_texture.context("depth texture missing")?.view.clone())
            }
            false => None,
        };
        // Quad depths rely on a quad's instance index being its index in `scene.quads`.
        debug_assert!(!DEPTH_PREPASS || instance_bindings.quads.first_instance == 0);

        // Encoders of frames the GPU is done with come back on a poll, and this frame then takes
        // those instead of opening new ones.
        if let Err(error) = self.resources.device.poll(wgpu::PollType::Poll) {
            warn!("polling the device before a frame failed: {error:?}");
        }
        let mut encoder = FrameEncoder::new(&self.resources.device);

        self.draw_lifted(
            &mut encoder,
            scene,
            &batches,
            &instance_bindings,
            &mut plans,
            &mut instance_offset,
        )?;

        // Layers composite into whatever they are drawn over, so only a backdrop that blurs the
        // frame this time, rather than drawing from a blur kept from an earlier frame, is worth
        // routing the whole frame through a texture for.
        let mirrored = self
            .backdrop_plans
            .iter()
            .any(|planned| !matches!(planned.plan, backdrop_cache::Plan::Reuse))
            || (DEPTH_PREPASS && overscanned);
        let main_view = match mirrored {
            true => self.filter_view(FilterTarget::Frame),
            // Only a blur reads the overscan, so the window's part of the frame is all there is
            // to draw.
            false => Canvas {
                size: (frame.width(), frame.height()),
                ..Canvas::whole(frame_view.clone(), self.frame_size)
            },
        };
        let main_globals = self.globals_for(main_view.window());

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pass"),
                timestamp_writes: queries
                    .as_deref_mut()
                    .and_then(|queries| queries.timestamp_writes()),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &main_view.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }
                }),
                ..Default::default()
            });
            let ground = Ground::of(wgpu::LoadOp::Clear(clear_color));
            let mut pass = CanvasPass::new(pass, &main_view, main_globals, ground);
            if let Some(queries) = queries.as_deref_mut() {
                queries.pass_began(&mut pass);
            }

            if DEPTH_PREPASS {
                self.draw_instances(
                    &instance_bindings.quads,
                    &self.resources().pipelines.opaque_quads,
                    instance_range(0..scene.quads.len()),
                    &mut pass,
                );
            }

            // Where the pass in hand is drawing: the frame, or the layer being filled when one
            // is open. Anything that has to break the pass and resume it has to resume it here,
            // or its primitives land in the window while the rest of the frame is still being
            // assembled somewhere else.
            let mut target = main_view.clone();
            let mut stack: Vec<usize> = Vec::new();
            // What each open layer will be composited through: neighbours that ask for the same
            // filter share one target, so a list of separately blurred rows costs one pass, not one
            // per row.
            let mut spans: Vec<Span> = Vec::new();
            let extent = self.frame_extent();
            // The layers the batch in hand is drawn inside, outermost first.
            let mut wanted: SmallVec<[usize; 8]> = SmallVec::new();
            // The group of layers each open entry of `stack` belongs to, as an index into `plans`.
            let mut opened: Vec<usize> = Vec::new();
            let mut next_group = 0;
            // The depth of the open group that is composited from the copy an earlier frame kept.
            // Nothing inside it is drawn.
            let mut reused: Option<usize> = None;
            let mut quad_cursor: u32 = 0;
            let mut path_tile_cursor = 0;
            // The batches drawn ahead of their turn, with a stack of backdrops.
            let mut stacked: SmallVec<[usize; 4]> = SmallVec::new();
            for (index, batch) in batches.iter().cloned().enumerate() {
                if stacked.contains(&index) {
                    continue;
                }
                wanted.clear();
                if filtered && let Some(index) = scene.filtered(scene.batch_order(&batch)) {
                    layer_cache::filter_chain(scene, index, &mut wanted);
                }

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
                        && let Some(span) = spans.last_mut()
                    {
                        let next = scene.effects[wanted[shared]];
                        let held = scene.effects[*open];
                        // A neighbour shares the target only when its blur reads as far as the
                        // open layer's, since one blur runs for both.
                        if held.can_merge_with(&next) && span.reach == next.blur_reach(extent) {
                            *open = wanted[shared];
                            *span = Span {
                                clip: union(span.clip, self.layer_clips[wanted[shared]]),
                                ..*span
                            };
                            merged = true;
                            break;
                        }
                    }

                    let index = stack.pop().expect("the stack is not empty");
                    let group = opened.pop();
                    let layer = scene.effects[index];
                    let Span { clip, reach } = spans.pop().unwrap_or_else(|| Span {
                        clip: self.layer_clips[index],
                        reach: layer.blur_reach(extent),
                    });
                    if reused.is_some_and(|depth| stack.len() > depth) {
                        continue;
                    }
                    if reused == Some(stack.len()) {
                        reused = None;
                        if let Some((lift, slot, origin)) =
                            group.and_then(|group| self.lifts.get(group).copied().flatten())
                        {
                            self.composite_lifted(
                                lift,
                                slot,
                                origin,
                                layer,
                                clip,
                                &mut pass,
                                &mut instance_offset,
                            )?;
                            continue;
                        }
                        if let Some(Plan::Reuse { hash, origin }) =
                            group.and_then(|group| plans.get(group))
                        {
                            self.composite_kept(
                                *hash,
                                *origin,
                                layer,
                                clip,
                                reach,
                                &mut pass,
                                &mut instance_offset,
                            )?;
                            continue;
                        }
                    }

                    drop(pass);
                    let (onto, blurred, params, composite) = self.finish_layer(
                        &mut encoder,
                        layer,
                        clip,
                        reach,
                        stack.len(),
                        &main_view,
                        group.and_then(|group| plans.get_mut(group)),
                        &mut instance_offset,
                    )?;
                    target = onto;
                    pass = self.resume_pass(
                        &mut encoder,
                        "layer_composite_pass",
                        &target,
                        wgpu::LoadOp::Load,
                    );
                    self.composite_layer(
                        &blurred,
                        layer.destination_scissor_bounds(clip),
                        composite,
                        &params,
                        &mut pass,
                    );
                }

                for index in wanted.iter().skip(shared + usize::from(merged)) {
                    if stack.len() >= LAYER_DEPTH {
                        break;
                    }
                    let layer = scene.effects[*index];
                    let depth = stack.len();
                    let group = next_group;
                    next_group += 1;
                    stack.push(*index);
                    spans.push(Span {
                        clip: self.layer_clips[*index],
                        reach: layer.blur_reach(extent),
                    });
                    opened.push(group);
                    if reused.is_some() {
                        continue;
                    }
                    if let Some(Plan::Reuse { .. }) = plans.get(group) {
                        reused = Some(depth);
                        continue;
                    }
                    if self.lifts.get(group).is_some_and(Option::is_some) {
                        reused = Some(depth);
                        continue;
                    }
                    let load = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);

                    drop(pass);
                    let part = self.layer_parts.get(group).copied();
                    let part = part.unwrap_or([0, 0, self.frame_size.0, self.frame_size.1]);
                    target = self.filter_part(FilterTarget::Layer(depth), part);
                    pass = self.resume_pass(&mut encoder, "layer_pass", &target, load);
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
                    let (minimum_depth, maximum_depth) =
                        if matches!(&batch, PrimitiveBatch::Quads(_)) {
                            (0.0, 1.0)
                        } else {
                            let depth = quad_depth(quad_cursor, depth_scale);
                            (depth, depth)
                        };
                    pass.depth_range(minimum_depth, maximum_depth);
                }

                match batch {
                    PrimitiveBatch::Backdrops(range) => {
                        if !filtered {
                            continue;
                        }
                        let reused = |plans: &[BackdropPlan], run: &Range<usize>| {
                            plans.iter().any(|planned| {
                                planned.first == run.start
                                    && matches!(planned.plan, backdrop_cache::Plan::Reuse)
                            })
                        };
                        // A stack is blurred as one when any of its runs has to be, since each
                        // starts from the one under it.
                        let blurs = self.backdrop_stacks.iter().position(|stack| {
                            stack.runs[0] == range
                                && !stack
                                    .runs
                                    .iter()
                                    .all(|run| reused(&self.backdrop_plans, run))
                        });
                        if let Some(at) = blurs {
                            let Stack {
                                runs,
                                batches: places,
                                shown,
                                blur,
                                clip,
                            } = self.backdrop_stacks.remove(at);
                            drop(pass);
                            let root = stack
                                .iter()
                                .rposition(|index| scene.effects[*index].filter.dims());
                            let source = self.backdrop_source(
                                &mut encoder,
                                &main_view,
                                stack.len(),
                                root,
                                Some(clip.dilate(ScaledPixels(blur.source_margin()))),
                                &mut instance_offset,
                            )?;
                            self.stacked_blur(
                                &mut encoder,
                                &source,
                                &blur,
                                clip,
                                &mut instance_offset,
                            )?;
                            for (range, (level, _)) in runs.iter().zip(&blur.runs) {
                                let planned = self
                                    .backdrop_plans
                                    .iter_mut()
                                    .enumerate()
                                    .find(|(_, planned)| planned.first == range.start);
                                let Some((run, planned)) = planned else {
                                    continue;
                                };
                                let region = planned.region;
                                let plan = std::mem::replace(
                                    &mut planned.plan,
                                    backdrop_cache::Plan::Draw,
                                );
                                if let backdrop_cache::Plan::Record { hash, key } = plan {
                                    let blurred = self.filter_view(FilterTarget::Level(*level));
                                    self.keep_backdrop(
                                        &mut encoder,
                                        &blurred,
                                        run,
                                        hash,
                                        key,
                                        *level,
                                        region,
                                    );
                                }
                            }
                            pass = self.resume_pass(
                                &mut encoder,
                                "main_pass_continued",
                                &target,
                                wgpu::LoadOp::Load,
                            );
                            stacked = places;
                            for (run, (level, _)) in shown.into_iter().zip(&blur.runs) {
                                let blurred = self.filter_view(FilterTarget::Level(*level));
                                self.draw_backdrops(
                                    &scene.backdrops,
                                    &instance_bindings.backdrops,
                                    &blurred,
                                    true,
                                    run.into_iter().map(instance_range),
                                    &mut pass,
                                );
                            }
                            continue;
                        }
                        let BackdropBlur {
                            sigma,
                            clip,
                            soft,
                            margin,
                        } = self
                            .backdrop_blur(&scene.backdrops[range.clone()], scene.coarse_backdrops);
                        let planned = self
                            .backdrop_plans
                            .iter_mut()
                            .enumerate()
                            .find(|(_, planned)| planned.first == range.start)
                            .map(|(run, planned)| {
                                let plan = std::mem::replace(
                                    &mut planned.plan,
                                    backdrop_cache::Plan::Draw,
                                );
                                let shown = std::mem::take(&mut planned.shown);
                                (
                                    plan,
                                    run,
                                    planned.level,
                                    planned.region,
                                    planned.soft,
                                    shown,
                                )
                            });
                        let (plan, run, level, region, sampled, shown) = planned.unwrap_or((
                            backdrop_cache::Plan::Draw,
                            0,
                            0,
                            [0; 4],
                            false,
                            Shown::new(),
                        ));
                        if let backdrop_cache::Plan::Reuse = plan {
                            let kept = self.filter_view(FilterTarget::Kept(run, level));
                            self.draw_backdrops(
                                &scene.backdrops,
                                &instance_bindings.backdrops,
                                &kept,
                                sampled,
                                shown.into_iter().map(instance_range),
                                &mut pass,
                            );
                            continue;
                        }
                        drop(pass);
                        let root = stack
                            .iter()
                            .rposition(|index| scene.effects[*index].filter.dims());
                        let source = self.backdrop_source(
                            &mut encoder,
                            &main_view,
                            stack.len(),
                            root,
                            clip.map(|clip| clip.dilate(margin)),
                            &mut instance_offset,
                        )?;
                        let blurred = match soft {
                            Some(soft) => self.soft_blur(
                                &mut encoder,
                                &source,
                                soft,
                                clip,
                                &mut instance_offset,
                            )?,
                            None => self.blur_source(
                                &mut encoder,
                                &source,
                                false,
                                sigma,
                                clip,
                                self.whole_frame(),
                                &mut instance_offset,
                            )?,
                        };
                        if let backdrop_cache::Plan::Record { hash, key } = plan {
                            self.keep_backdrop(
                                &mut encoder,
                                &blurred,
                                run,
                                hash,
                                key,
                                level,
                                region,
                            );
                        }
                        pass = self.resume_pass(
                            &mut encoder,
                            "main_pass_continued",
                            &target,
                            wgpu::LoadOp::Load,
                        );

                        self.draw_backdrops(
                            &scene.backdrops,
                            &instance_bindings.backdrops,
                            &blurred,
                            soft.is_some(),
                            [instance_range(range)],
                            &mut pass,
                        );
                    }
                    batch => {
                        let tiles_start = path_tile_cursor;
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
                        if let PrimitiveBatch::Quads(range) = &batch
                            && stack.is_empty()
                        {
                            self.draw_uncovered(
                                &scene.quads,
                                &instance_bindings.quads,
                                range.clone(),
                                &covered,
                                &mut pass,
                            );
                            continue;
                        }
                        self.draw_batch(
                            batch,
                            &instance_bindings,
                            !stack.is_empty(),
                            tiles_start..path_tile_cursor,
                            &mut pass,
                        )?;
                    }
                }
            }

            while let Some(index) = stack.pop() {
                let group = opened.pop();
                let layer = scene.effects[index];
                let Span { clip, reach } = spans.pop().unwrap_or_else(|| Span {
                    clip: self.layer_clips[index],
                    reach: layer.blur_reach(extent),
                });
                if reused.is_some_and(|depth| stack.len() > depth) {
                    continue;
                }
                if reused == Some(stack.len()) {
                    reused = None;
                    if let Some((lift, slot, origin)) =
                        group.and_then(|group| self.lifts.get(group).copied().flatten())
                    {
                        self.composite_lifted(
                            lift,
                            slot,
                            origin,
                            layer,
                            clip,
                            &mut pass,
                            &mut instance_offset,
                        )?;
                        continue;
                    }
                    if let Some(Plan::Reuse { hash, origin }) =
                        group.and_then(|group| plans.get(group))
                    {
                        self.composite_kept(
                            *hash,
                            *origin,
                            layer,
                            clip,
                            reach,
                            &mut pass,
                            &mut instance_offset,
                        )?;
                        continue;
                    }
                }

                drop(pass);
                let (onto, blurred, params, composite) = self.finish_layer(
                    &mut encoder,
                    layer,
                    clip,
                    reach,
                    stack.len(),
                    &main_view,
                    group.and_then(|group| plans.get_mut(group)),
                    &mut instance_offset,
                )?;
                target = onto;
                pass = self.resume_pass(
                    &mut encoder,
                    "layer_composite_pass",
                    &target,
                    wgpu::LoadOp::Load,
                );
                self.composite_layer(
                    &blurred,
                    layer.destination_scissor_bounds(clip),
                    composite,
                    &params,
                    &mut pass,
                );
            }
            if let Some(queries) = queries {
                queries.pass_ending(&mut pass);
            }
        }

        // A software adapter shades a pass texel by texel on its threads, which over the whole
        // window cost it about as much as the blur that mirrored the frame, where a copy is a
        // plain memcpy. Only the window's part goes over, as with the blit.
        let copied = match (
            mirrored && self.software,
            &self.resources.filter_targets.frame,
        ) {
            (true, Some(mirror)) if frame.usage().contains(wgpu::TextureUsages::COPY_DST) => {
                encoder.copy_texture_to_texture(
                    mirror.texture.as_image_copy(),
                    frame.as_image_copy(),
                    frame.size(),
                );
                true
            }
            _ => false,
        };
        if mirrored && !copied {
            let plain = self.write_params(
                "frame_blit_bind_group",
                &mut instance_offset,
                &BlurParams::default(),
            )?;
            let blit = self.resources().pipelines.blit.clone();
            let window = Canvas::whole(frame_view.clone(), (frame.width(), frame.height()));
            self.fullscreen_pass(
                &mut encoder,
                "frame_blit",
                &blit,
                &main_view,
                &window,
                &plain,
                None,
            );
        }

        self.upload_staged();
        self.resources.globals.upload(&self.resources.queue);
        self.resources().queue.submit(encoder.finish());

        let now = self.frame_time;
        self.resources_mut().release_targets_idle_at(now);
        self.resources.layer_cache.finish();
        self.resources.backdrop_cache.finish();
        self.layer_groups = groups;
        self.layer_plans = plans;
        self.batches = batches;
        self.covered = covered;
        self.settle_instance_data(instance_offset, now);

        Ok(())
    }

    /// Blurs a filtered layer that has just closed, when its filter asks for a blur, and
    /// returns the target it composites onto, the view it composites from and the parameters
    /// of the composite. `depth` is the layer's own nesting depth.
    fn close_layer(
        &mut self,
        encoder: &mut FrameEncoder,
        layer: LayerEffect,
        clip: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
        depth: usize,
        main_view: &Canvas,
        instance_offset: &mut u64,
    ) -> Result<(Canvas, Canvas, InstanceBinding, Composite)> {
        let source = self.filter_view(FilterTarget::Layer(depth.min(LAYER_DEPTH - 1)));
        let onto = match depth.checked_sub(1) {
            Some(parent) => self.filter_view(FilterTarget::Layer(parent.min(LAYER_DEPTH - 1))),
            None => main_view.clone(),
        };
        let mut mask = mask_params(layer, clip);
        let folded = folded_sigma(layer, reach, self.whole_frame());
        let (blurred, folded) = match (folded, layer.filter.blurs()) {
            (Some(sigma), _) => {
                mask.pad = sigma;
                let across = self.gaussian_across(
                    encoder,
                    &source,
                    sigma,
                    Some(layer.blur_bounds(clip)),
                    reach,
                    instance_offset,
                )?;
                (across, true)
            }
            (None, true) => (
                self.blur_source(
                    encoder,
                    &source,
                    true,
                    layer.filter.blur,
                    Some(layer.blur_bounds(clip)),
                    reach,
                    instance_offset,
                )?,
                false,
            ),
            (None, false) => (source, false),
        };
        let mask = mask.sampling(&blurred);
        let composite = match folded {
            true => Composite::Blurred,
            false => Composite::of(&mask),
        };
        let params = self.write_params("layer_composite_bind_group", instance_offset, &mask)?;
        Ok((onto, blurred, params, composite))
    }

    /// Closes a filtered layer, blurring it and keeping a copy of the result when its plan asks
    /// for one. Returns what [`Self::close_layer`] returns.
    fn finish_layer(
        &mut self,
        encoder: &mut FrameEncoder,
        layer: LayerEffect,
        clip: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
        depth: usize,
        main_view: &Canvas,
        plan: Option<&mut Plan>,
        instance_offset: &mut u64,
    ) -> Result<(Canvas, Canvas, InstanceBinding, Composite)> {
        let plan = plan.map_or(Plan::Draw, |plan| std::mem::replace(plan, Plan::Draw));
        let closed = self.close_layer(
            encoder,
            layer,
            clip,
            reach,
            depth,
            main_view,
            instance_offset,
        )?;
        if let Plan::Record { hash, key, region } = plan {
            self.keep_layer(encoder, &closed.1, hash, key, region);
        }
        Ok(closed)
    }

    /// Copies `region` of a layer's blurred result into a texture of its own and keeps it in the
    /// layer cache under `hash`.
    fn keep_layer(
        &mut self,
        encoder: &mut FrameEncoder,
        blurred: &Canvas,
        hash: u64,
        key: Vec<u8>,
        region: [u32; 4],
    ) {
        let Some(source) = self
            .resources
            .filter_targets
            .holding(&blurred.view)
            .map(|target| target.texture.clone())
        else {
            return;
        };
        let [left, top, width, height] = region;
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("layer_cache"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: blurred.texel(left, top),
                aspect: wgpu::TextureAspect::All,
            },
            texture.as_image_copy(),
            extent,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.create_texture_bind_group("layer_cache_bind_group", &view);
        self.resources
            .layer_cache
            .insert(hash, key, bind_group, region);
    }

    /// Composites the copy of a layer's blurred result kept under `hash` into the pass in hand,
    /// which draws into the layer's parent, in place of drawing, blurring and compositing the
    /// layer. The copy holds only part of the frame, so the composite samples it offset by
    /// `origin`, where that part starts in this frame.
    fn composite_kept(
        &mut self,
        hash: u64,
        origin: [u32; 2],
        layer: LayerEffect,
        clip: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
        pass: &mut CanvasPass<'_>,
        instance_offset: &mut u64,
    ) -> Result<()> {
        let (texture, region) = self
            .resources
            .layer_cache
            .entry(hash)
            .context("a reused layer is in the cache")?;
        let texture = texture.clone();
        let [left, top] = origin;
        let [width, height] = region;
        let mut mask = mask_params(layer, clip);
        mask.texture_origin = [left as f32, top as f32];
        mask.texture_size = [width as f32, height as f32];
        let composite = match folded_sigma(layer, reach, self.whole_frame()) {
            Some(sigma) => {
                mask.pad = sigma;
                Composite::Blurred
            }
            None => Composite::of(&mask),
        };
        let params = self.write_params("layer_composite_bind_group", instance_offset, &mask)?;
        self.composite_from(
            &texture,
            layer.destination_scissor_bounds(clip),
            composite,
            &params,
            pass,
        );
        Ok(())
    }

    /// Decides for every group of filtered layers the frame opens whether it is drawn, drawn
    /// and kept, or composited from the copy an earlier frame kept, into `plans` in the order
    /// of `groups`.
    fn plan_layers(
        &mut self,
        scene: &Scene,
        batches: &[PrimitiveBatch],
        groups: &mut Vec<Group>,
        plans: &mut Vec<Plan>,
    ) {
        let extent = self.frame_extent();
        layer_cache::plan_groups(scene, batches, LAYER_DEPTH, extent, groups);
        self.resources.layer_cache.begin();
        // The copies together hold at most a frame's worth of pixels.
        let budget = self.frame_size.0 as u64 * self.frame_size.1 as u64;
        let mut key = std::mem::take(&mut self.layer_key);
        let mut textures = SmallVec::new();
        for group in groups.iter() {
            let (Some(first), Some(last)) = (group.first(), group.last()) else {
                plans.push(Plan::Draw);
                continue;
            };
            let layer = scene.effects[*last];
            let blurred = layer.blur_bounds(layer_cache::group_clip(&self.layer_clips, group));
            // Merged layers share the reach of the first, which decides how far the blur reads.
            let reach = scene.effects[*first].blur_reach(extent);
            let region = self.cache_region(layer, blurred, reach);
            let grid = self
                .rise_grid(layer, blurred, reach)
                .filter(|_| layer_cache::rises(scene, group));
            let rises = grid.is_some();
            // The key holds vertical places from the grid line at or above the region, so two
            // frames share a key only when the group moved by whole steps of the grid.
            let rise = grid.map_or(0., |grid| (region[1] - region[1] % grid) as f32);
            let lingers = grid.is_some_and(|grid| grid > 1);
            if !layer_cache::write_key(scene, group, blurred, rise, &mut textures, &mut key) {
                plans.push(Plan::Draw);
                continue;
            }
            push(&mut key, &u32::from(rises));
            // A group that rises on a grid reads nowhere near the top and bottom of its reach, so
            // only the sides of its reach decide its result. One that follows every pixel blurs
            // within the whole frame, so its reach never moves with it.
            let sides = [reach.left().0, reach.right().0];
            let reach = [
                reach.left().0,
                reach.top().0,
                reach.right().0,
                reach.bottom().0,
            ];
            match lingers {
                true => push(&mut key, &sides),
                false => push(&mut key, &reach),
            }
            let generations = textures
                .iter()
                .map(|id| self.atlas.get_texture_info(*id).map(|info| info.generation))
                .collect::<Option<SmallVec<[u64; 4]>>>();
            let Some(generations) = generations else {
                plans.push(Plan::Draw);
                continue;
            };
            for generation in &generations {
                push(&mut key, generation);
            }
            let index = plans.len();
            plans.push(
                self.resources
                    .layer_cache
                    .plan(index, &key, region, rises, lingers, budget),
            );
        }
        self.layer_key = key;
    }

    /// The steps, in device pixels, by which a layer's blurred result follows its contents when they
    /// move up or down, or `None` when it does not. A gaussian the composite finishes follows every
    /// whole pixel, since its pass across runs along the rows. A pyramid follows whole texels of
    /// its deepest level, since its passes halve on a grid fixed to the frame, as long as none of
    /// its passes reads as far up or down as the edges of its reach, where reads are clamped. A
    /// move up or down leaves every clamp at the left and right edges as it was.
    fn rise_grid(
        &self,
        layer: LayerEffect,
        blurred: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
    ) -> Option<u32> {
        let whole = self.whole_frame();
        if folded_sigma(layer, reach, whole).is_some() {
            return Some(1);
        }
        let BlurPasses::Pyramid(pyramid) = BlurPasses::for_sigma(layer.filter.blur) else {
            return None;
        };
        if !layer.filter.blurs() {
            return None;
        }
        let reads = blurred.dilate(ScaledPixels(
            pyramid.source_margin() + 2. + 2. * texel(pyramid.levels),
        ));
        let inside = reads.top() >= reach.top() && reads.bottom() <= reach.bottom();
        inside.then_some(1 << pyramid.levels)
    }

    /// Decides which groups of layers the frame lifts, into `lifts` in the order of `groups`,
    /// with the lifted ones in `lifted`. A group is lifted when it holds no other layer and no
    /// backdrop, is drawn this frame rather than composited from a kept copy, and lies inside no
    /// group that is, and when everything its passes read and write keeps clear of the groups
    /// lifted before it.
    fn plan_lifts(&mut self, scene: &Scene, groups: &[Group], plans: &[Plan]) {
        let mut lifts = std::mem::take(&mut self.lifts);
        let mut lifted = std::mem::take(&mut self.lifted);
        let mut lift_of = std::mem::take(&mut self.lift_of_effect);
        lifts.clear();
        lifted.clear();
        lift_of.clear();
        lift_of.resize(scene.effects.len(), NOT_LIFTED);
        // The group each layer belongs to, borrowed from `lift_of` until the groups are known.
        for (index, group) in groups.iter().enumerate() {
            for member in group {
                lift_of[*member] = index as u32;
            }
        }
        let reused = |group: u32| matches!(plans.get(group as usize), Some(Plan::Reuse { .. }));
        let extent = self.frame_extent();
        let whole = self.whole_frame();
        // Parts of each slot's lift target taken by lifted groups.
        let mut contents: [SmallVec<[[u32; 4]; 16]>; LIFT_SLOTS] = Default::default();
        // Parts of each slot's lift across target and of the blur levels taken by its lifted
        // groups, by the target's level. Groups of pyramids with different depths share the passes
        // over a level, so they have to keep clear of each other on it too.
        let mut shared: [SmallVec<[(usize, [u32; 4]); 16]>; LIFT_SLOTS] = Default::default();
        let everything = [0, 0, self.frame_size.0, self.frame_size.1];
        self.layer_parts.clear();
        self.layer_parts.resize(groups.len(), everything);
        for (index, group) in groups.iter().enumerate() {
            lifts.push(None);
            let (Some(&first), Some(&last)) = (group.first(), group.last()) else {
                continue;
            };
            if reused(index as u32) {
                continue;
            }
            let mut parent = scene.effects[first].parent;
            let mut under_reused = false;
            while let Some(layer) = parent {
                under_reused |= lift_of.get(layer).is_some_and(|group| reused(*group));
                parent = scene.effects[layer].parent;
            }
            let layer = scene.effects[last];
            let (start, end) = (scene.effects[first].start, layer.end);
            let after = scene.effects.partition_point(|layer| layer.start < start);
            let holds_layer = scene.effects[after..]
                .iter()
                .enumerate()
                .take_while(|(_, layer)| layer.start < end)
                .any(|(offset, _)| !group.contains(&(after + offset)));
            let first_backdrop = scene.backdrops.partition_point(|item| item.order < start);
            let holds_backdrop = scene
                .backdrops
                .get(first_backdrop)
                .is_some_and(|item| item.order < end);
            // Merged layers share the reach of the first, as `record_frame` blurs them.
            let reach = scene.effects[first].blur_reach(extent);
            let lift = match (
                folded_sigma(layer, reach, whole),
                BlurPasses::for_sigma(layer.filter.blur),
            ) {
                (Some(sigma), _) => Lift::Folded(sigma),
                (None, _) if !layer.filter.blurs() => Lift::Plain,
                (None, BlurPasses::Pyramid(pyramid)) => Lift::Pyramid(pyramid),
                (None, BlurPasses::Gaussian(sigma)) => Lift::Gaussian(sigma),
            };
            let blurred = layer.blur_bounds(layer_cache::group_clip(&self.layer_clips, group));
            // What the group's passes write and read in the targets it shares with the other
            // lifted groups, by the target's level: 0 for the lift and lift across targets.
            let (content, across, claims) = match lift {
                Lift::Plain => (
                    self.scissor(blurred.dilate(ScaledPixels(2.)), 1),
                    [0; 4],
                    SmallVec::<[(usize, [u32; 4]); 8]>::new(),
                ),
                Lift::Folded(sigma) | Lift::Gaussian(sigma) => {
                    // As in `gaussian_across`: the pass covers what the pass down in the
                    // composite reads, and reads its kernel's reach along its rows.
                    let reach = (sigma * GAUSSIAN_REACH).ceil() + 1.;
                    let across = self.scissor(blurred.dilate(ScaledPixels(reach)), 1);
                    (
                        self.grown(across, reach as u32 + 2, 1, 0),
                        across,
                        [(0, self.grown(across, 1, 1, 0))].into_iter().collect(),
                    )
                }
                Lift::Pyramid(pyramid) => {
                    let margin = pyramid.source_margin() + 2.;
                    (
                        self.scissor(blurred.dilate(ScaledPixels(margin)), 1),
                        [0; 4],
                        (1..=pyramid.levels)
                            .map(|level| {
                                let reach = margin + 2. * texel(level);
                                (
                                    level,
                                    self.scissor(blurred.dilate(ScaledPixels(reach)), 1 << level),
                                )
                            })
                            .collect(),
                    )
                }
            };
            // A backdrop inside a layer blurs whatever the layer drew around it, so its target
            // holds everything.
            if !holds_backdrop {
                self.layer_parts[index] = content;
            }
            if under_reused || holds_layer || holds_backdrop {
                continue;
            }
            let clashes = |slot: usize| {
                contents[slot]
                    .iter()
                    .any(|other| backdrop_cache::overlaps(*other, content))
                    || claims.iter().any(|(level, claim)| {
                        shared[slot].iter().any(|(other, taken)| {
                            other == level && backdrop_cache::overlaps(*taken, *claim)
                        })
                    })
            };
            let Some(slot) = (0..LIFT_SLOTS).find(|slot| !clashes(*slot)) else {
                continue;
            };
            contents[slot].push(content);
            shared[slot].extend(claims);
            lifts[index] = Some((lift, slot, [0, 0]));
            lifted.push(Lifted {
                group: index,
                lift,
                slot,
                blurred,
                reach,
                content,
                across,
                origin: [0, 0],
            });
        }
        #[cfg(test)]
        if self.unlifted {
            lifted.clear();
            lifts.iter_mut().for_each(|lift| *lift = None);
        }
        for slot in 0..LIFT_SLOTS {
            let of_slot = |lifted: &&mut Lifted| lifted.slot == slot;
            let contents = lifted
                .iter_mut()
                .filter(of_slot)
                .map(|lifted| lifted.content);
            let (size, origins) = canvas::pack(&contents.collect::<Vec<_>>(), self.frame_size);
            self.lift_sizes[slot] = size;
            for (lifted, origin) in lifted.iter_mut().filter(of_slot).zip(origins) {
                lifted.origin = origin;
                lifts[lifted.group] = Some((lifted.lift, slot, origin));
            }
        }
        lift_of.fill(NOT_LIFTED);
        for (index, lifted) in lifted.iter().enumerate() {
            for member in &groups[lifted.group] {
                lift_of[*member] = index as u32;
            }
        }
        self.lifts = lifts;
        self.lifted = lifted;
        self.lift_of_effect = lift_of;
    }

    /// Draws the contents of every lifted group into its slot's lift target and runs their blurs,
    /// before the frame's own passes. Keeps the blurred result of a group whose plan records it,
    /// and leaves its plan drawn.
    fn draw_lifted(
        &mut self,
        encoder: &mut FrameEncoder,
        scene: &Scene,
        batches: &[PrimitiveBatch],
        bindings: &InstanceBindings,
        plans: &mut [Plan],
        instance_offset: &mut u64,
    ) -> Result<()> {
        if self.lifted.is_empty() {
            return Ok(());
        }
        let lifted = std::mem::take(&mut self.lifted);
        for slot in 0..LIFT_SLOTS {
            if lifted.iter().any(|lifted| lifted.slot == slot) {
                self.draw_lift_slot(
                    encoder,
                    scene,
                    batches,
                    bindings,
                    plans,
                    &lifted,
                    slot,
                    instance_offset,
                )?;
            }
        }
        self.lifted = lifted;
        Ok(())
    }

    /// Draws the lifted groups of one slot: their contents into its lift target, then their
    /// blurs.
    fn draw_lift_slot(
        &mut self,
        encoder: &mut FrameEncoder,
        scene: &Scene,
        batches: &[PrimitiveBatch],
        bindings: &InstanceBindings,
        plans: &mut [Plan],
        lifted: &[Lifted],
        slot: usize,
        instance_offset: &mut u64,
    ) -> Result<()> {
        let (width, height) = self.lift_sizes[slot];
        let room = [0, 0, width, height];
        let target = self.filter_part(FilterTarget::Lift(slot), room);
        let mut pass = self.resume_pass(
            encoder,
            "lift_pass",
            &target,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        );
        let mut path_tile_cursor = 0;
        let mut scissor = None;
        let mut origin = None;
        let mut innermost = Innermost::default();
        for batch in batches.iter().cloned() {
            let tiles_start = path_tile_cursor;
            if let PrimitiveBatch::Paths(range) = &batch {
                path_tile_cursor += scene.paths[range.clone()]
                    .iter()
                    .map(PaintedPath::tile_count)
                    .sum::<usize>();
            }
            let Some(lifted) = innermost
                .at(scene, scene.batch_order(&batch))
                .and_then(|layer| self.lift_of_effect.get(layer).copied())
                .filter(|lift| *lift != NOT_LIFTED)
                .map(|lift| &lifted[lift as usize])
                .filter(|lifted| lifted.slot == slot)
            else {
                continue;
            };
            let content = lifted.content;
            if content[2] == 0 || content[3] == 0 {
                continue;
            }
            if origin != Some(lifted.origin) {
                let globals = self.globals_for(target.at(lifted.origin).window());
                pass.place(lifted.origin, globals);
                origin = Some(lifted.origin);
                scissor = None;
            }
            if scissor != Some(content) {
                pass.scissor(content);
                scissor = Some(content);
            }
            self.draw_batch(
                batch,
                bindings,
                true,
                tiles_start..path_tile_cursor,
                &mut pass,
            )?;
        }
        drop(pass);

        let mut acrosses: SmallVec<[LiftDraw; 8]> = SmallVec::new();
        let mut downs: SmallVec<[LiftDraw; 8]> = SmallVec::new();
        for lifted in lifted.iter().filter(|lifted| lifted.slot == slot) {
            if let Lift::Folded(sigma) | Lift::Gaussian(sigma) = lifted.lift {
                let reach = corners_of(lifted.reach);
                let params = self.write_params(
                    "gaussian_across_bind_group",
                    instance_offset,
                    &BlurParams {
                        direction: [1., 0.],
                        radius: sigma,
                        level: 0,
                        reach,
                    },
                )?;
                acrosses.push(LiftDraw {
                    params,
                    scissor: lifted.across,
                    origin: lifted.origin,
                });
                if let Lift::Gaussian(_) = lifted.lift {
                    // As in `gaussian_blur`: the pass down covers the blurred area and a pixel.
                    let params = self.write_params(
                        "gaussian_down_bind_group",
                        instance_offset,
                        &BlurParams {
                            direction: [0., 1.],
                            radius: sigma,
                            level: 0,
                            reach,
                        },
                    )?;
                    downs.push(LiftDraw {
                        params,
                        scissor: self.scissor(lifted.blurred.dilate(ScaledPixels(1.)), 1),
                        origin: lifted.origin,
                    });
                }
            }
        }
        let across = match acrosses.is_empty() {
            true => None,
            false => Some(self.filter_part(FilterTarget::LiftAcross(slot), room)),
        };
        if let Some(across) = &across {
            let gaussian = self.resources().pipelines.gaussian.clone();
            self.lift_pass(
                encoder,
                "lift_across",
                &gaussian,
                &target,
                across,
                &acrosses,
            );
            if !downs.is_empty() {
                self.lift_pass(encoder, "lift_down", &gaussian, across, &target, &downs);
            }
        }

        self.lift_pyramids(encoder, lifted, slot, &target, instance_offset)?;

        for lifted in lifted.iter().filter(|lifted| lifted.slot == slot) {
            let plan = plans
                .get_mut(lifted.group)
                .map(|plan| std::mem::replace(plan, Plan::Draw));
            let Some(Plan::Record { hash, key, region }) = plan else {
                continue;
            };
            match (lifted.lift, &across) {
                (Lift::Folded(_), Some(across)) => {
                    self.keep_layer(encoder, &across.at(lifted.origin), hash, key, region)
                }
                (Lift::Plain | Lift::Gaussian(_) | Lift::Pyramid(_), _) => {
                    self.keep_layer(encoder, &target.at(lifted.origin), hash, key, region)
                }
                (Lift::Folded(_), None) => {}
            }
        }
        Ok(())
    }

    /// Runs one step of the lifted groups' blurs: a pass over `target` that draws `pipeline` from
    /// `source` once for each of `draws`, with its parameters and within its scissor.
    fn lift_pass(
        &mut self,
        encoder: &mut FrameEncoder,
        label: &str,
        pipeline: &wgpu::RenderPipeline,
        source: &Canvas,
        target: &Canvas,
        draws: &[LiftDraw],
    ) {
        let texture = self.sampled_bind_group("lift_bind_group", &source.view);
        let mut pass = self.resume_pass(encoder, label, target, wgpu::LoadOp::Load);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(2, &texture, &[]);
        let mut origin = None;
        for draw in draws {
            if draw.scissor[2] == 0 || draw.scissor[3] == 0 {
                continue;
            }
            if origin != Some(draw.origin) {
                let target = target.at(draw.origin);
                let globals = self.globals_for(target.sampling(&source.at(draw.origin)));
                pass.place(target.origin, globals);
                origin = Some(draw.origin);
            }
            let first = draw.params.first_instance;
            pass.set_bind_group(1, &draw.params.bind_group, &[]);
            pass.scissor(draw.scissor);
            pass.draw(0..4, first..first + 1);
        }
    }

    /// Runs the pyramids of the lifted groups in `slot`, as [`Self::pyramid_blur`] runs each over a
    /// spare source: down to its deepest level, a gaussian across and along there, and back up into
    /// the lift target. Each step is one pass with a draw for every group that takes it, whatever
    /// depth its pyramid has, which `plan_lifts` allows by keeping the groups apart on every level.
    fn lift_pyramids(
        &mut self,
        encoder: &mut FrameEncoder,
        lifted: &[Lifted],
        slot: usize,
        lift: &Canvas,
        instance_offset: &mut u64,
    ) -> Result<()> {
        struct Lifting {
            pyramid: Pyramid,
            blurred: Bounds<ScaledPixels>,
            origin: [i32; 2],
            /// The parameters each level is read with, on the way down and back up.
            reads: SmallVec<[InstanceBinding; 8]>,
            across: InstanceBinding,
            along: InstanceBinding,
        }

        let mut pyramids: SmallVec<[Lifting; 4]> = SmallVec::new();
        for lifted in lifted.iter().filter(|lifted| lifted.slot == slot) {
            let Lift::Pyramid(pyramid) = lifted.lift else {
                continue;
            };
            // Each group's passes stop at its own reach, so each reads the levels with parameters
            // of its own.
            let reach = corners_of(lifted.reach);
            let mut params = |label: &str, level: usize, direction: [f32; 2], radius: f32| {
                self.write_params(
                    label,
                    instance_offset,
                    &BlurParams {
                        direction,
                        radius,
                        level: level as u32,
                        reach,
                    },
                )
            };
            let deepest = pyramid.levels;
            pyramids.push(Lifting {
                pyramid,
                blurred: lifted.blurred,
                origin: lifted.origin,
                reads: (0..=deepest)
                    .map(|level| params("pyramid_bind_group", level, [0., 0.], 0.))
                    .collect::<Result<_>>()?,
                across: params("pyramid_across", deepest, [1., 0.], pyramid.sigma)?,
                along: params("pyramid_along", deepest, [0., 1.], pyramid.sigma)?,
            });
        }
        let Some(deepest) = pyramids.iter().map(|lifting| lifting.pyramid.levels).max() else {
            return Ok(());
        };

        // A level holds every group that reaches it where the frame has it.
        let span = |reaches: &dyn Fn(&Pyramid) -> bool, margin: &dyn Fn(&Pyramid) -> f32| {
            let those = || pyramids.iter().filter(|lifting| reaches(&lifting.pyramid));
            let span = those()
                .map(|lifting| lifting.blurred)
                .reduce(|span, blurred| span.union(&blurred));
            let widest = those().map(|lifting| margin(&lifting.pyramid));
            (span, widest.fold(0., f32::max))
        };
        let levels: SmallVec<[Canvas; 8]> = (0..=deepest)
            .map(|level| match level {
                0 => lift.clone(),
                _ => {
                    let (span, margin) = span(&|pyramid| pyramid.levels >= level, &|pyramid| {
                        pyramid.down_margin(level)
                    });
                    self.level_part(FilterTarget::Level(level), span, margin)
                }
            })
            .collect();
        let spreads: SmallVec<[Option<Canvas>; 8]> = (0..=deepest)
            .map(|level| {
                let (span, margin) =
                    span(&|pyramid| pyramid.levels == level, &Pyramid::across_margin);
                span.map(|span| self.level_part(FilterTarget::Spread(level), Some(span), margin))
            })
            .collect();
        let pipelines = &self.resources().pipelines;
        let down = pipelines.pyramid_down.clone();
        let up = pipelines.pyramid_up.clone();
        let gaussian = pipelines.gaussian.clone();
        // The scissor `pyramid_blur` gives a pass over `level`, for every group that takes it.
        let frame = self.frame_size;
        let draws = |level: usize,
                     takes: &dyn Fn(&Pyramid) -> bool,
                     margin: &dyn Fn(&Pyramid) -> f32,
                     params: &dyn Fn(&Lifting) -> InstanceBinding| {
            pyramids
                .iter()
                .filter(|lifting| takes(&lifting.pyramid))
                .map(|lifting| {
                    let grown = lifting
                        .blurred
                        .dilate(ScaledPixels(margin(&lifting.pyramid)));
                    LiftDraw {
                        params: params(lifting),
                        scissor: scissor_within(frame, grown, 1 << level),
                        origin: lifting.origin,
                    }
                })
                .collect::<SmallVec<[LiftDraw; 4]>>()
        };
        for level in 1..=deepest {
            self.lift_pass(
                encoder,
                "lift_pyramid_down",
                &down,
                &levels[level - 1],
                &levels[level],
                &draws(
                    level,
                    &|pyramid| pyramid.levels >= level,
                    &|pyramid| pyramid.down_margin(level),
                    &|lifting| lifting.reads[level - 1].clone(),
                ),
            );
        }
        for (level, spread) in spreads.iter().enumerate() {
            let Some(spread) = spread else {
                continue;
            };
            self.lift_pass(
                encoder,
                "lift_pyramid_across",
                &gaussian,
                &levels[level],
                spread,
                &draws(
                    level,
                    &|pyramid| pyramid.levels == level,
                    &Pyramid::across_margin,
                    &|lifting| lifting.across.clone(),
                ),
            );
            self.lift_pass(
                encoder,
                "lift_pyramid_along",
                &gaussian,
                spread,
                &levels[level],
                &draws(
                    level,
                    &|pyramid| pyramid.levels == level,
                    &Pyramid::along_margin,
                    &|lifting| lifting.along.clone(),
                ),
            );
        }
        for level in (0..deepest).rev() {
            self.lift_pass(
                encoder,
                "lift_pyramid_up",
                &up,
                &levels[level + 1],
                &levels[level],
                &draws(
                    level,
                    &|pyramid| pyramid.levels > level,
                    &|pyramid| pyramid.up_margin(level),
                    &|lifting| lifting.reads[level + 1].clone(),
                ),
            );
        }
        Ok(())
    }

    /// Composites a lifted group from what [`Self::draw_lifted`] left for it, into the pass in
    /// hand, as [`Self::close_layer`] and [`Self::composite_layer`] would have from its own
    /// target.
    fn composite_lifted(
        &mut self,
        lift: Lift,
        slot: usize,
        origin: [i32; 2],
        layer: LayerEffect,
        clip: Bounds<ScaledPixels>,
        pass: &mut CanvasPass<'_>,
        instance_offset: &mut u64,
    ) -> Result<()> {
        let mut mask = mask_params(layer, clip);
        let target = match lift {
            Lift::Plain | Lift::Gaussian(_) | Lift::Pyramid(_) => FilterTarget::Lift(slot),
            Lift::Folded(sigma) => {
                mask.pad = sigma;
                FilterTarget::LiftAcross(slot)
            }
        };
        let view = self.filter_view(target).at(origin);
        let mask = mask.sampling(&view);
        let composite = match lift {
            Lift::Folded(_) => Composite::Blurred,
            Lift::Plain | Lift::Gaussian(_) | Lift::Pyramid(_) => Composite::of(&mask),
        };
        let params = self.write_params("layer_composite_bind_group", instance_offset, &mask)?;
        self.composite_layer(
            &view,
            layer.destination_scissor_bounds(clip),
            composite,
            &params,
            pass,
        );
        Ok(())
    }

    /// How a run of backdrops blurs what lies under it. A `coarse` frame blurs a level
    /// shallower where the adapter can, see [`Scene::coarse_backdrops`].
    fn backdrop_blur(&self, backdrops: &[Backdrop], coarse: bool) -> BackdropBlur {
        let sigma = backdrops
            .iter()
            .fold(0., |widest: f32, backdrop| widest.max(backdrop.blur));
        // A backdrop samples the blur only within its own bounds, so the passes are scissored to
        // the union of the run's, grown by the kernel inside `blur_source`. Blurring the whole
        // frame for a strip of it made every frame with a backdrop on it cost the full screen.
        let clip = backdrops
            .iter()
            .map(|backdrop| backdrop.bounds)
            .reduce(|union, bounds| union.union(&bounds));
        let soft = match (self.software, coarse) {
            (true, _) => SoftBlur::for_sigma(sigma),
            (false, true) if self.resources().pipelines.soft_backdrops.is_some() => {
                SoftBlur::coarse(sigma)
            }
            (false, _) => None,
        };
        let margin = match soft {
            Some(soft) => ScaledPixels(soft.source_margin()),
            None => BlurPasses::for_sigma(sigma).source_margin(),
        };
        BackdropBlur {
            sigma,
            clip,
            soft,
            margin,
        }
    }

    /// Decides for every run of backdrops whether it blurs what lies under it, blurs it and keeps
    /// the result, or samples the blur an earlier frame kept of the same content, into
    /// `backdrop_plans`. A run that samples a kept blur leaves the frame's pass unbroken, and a
    /// frame whose every run does so is drawn straight into the window unless it is overscanned.
    fn plan_backdrops(&mut self, scene: &Scene, batches: &[PrimitiveBatch], filtered: bool) {
        let mut plans = std::mem::take(&mut self.backdrop_plans);
        plans.clear();
        self.backdrop_stacks.clear();
        self.resources.backdrop_cache.begin();
        if !filtered || scene.backdrops.is_empty() {
            self.backdrop_plans = plans;
            return;
        }
        let mut key = std::mem::take(&mut self.backdrop_key);
        let mut scratch = std::mem::take(&mut self.backdrop_scratch);
        let mut earlier: SmallVec<[(DrawOrder, Option<u64>); 4]> = SmallVec::new();
        for (index, batch) in batches.iter().enumerate() {
            let PrimitiveBatch::Backdrops(range) = batch else {
                continue;
            };
            let range = range.clone();
            let mut blur =
                self.backdrop_blur(&scene.backdrops[range.clone()], scene.coarse_backdrops);
            let place = |stack: &Stack| stack.runs.iter().position(|run| *run == range);
            if self.backdrop_stacks.last().and_then(place).is_none()
                && let Some(mut stack) = self.stack_at(scene, batches, index)
            {
                let place = self.backdrop_stacks.len();
                if self.shown_runs.len() <= place {
                    self.shown_runs.push(ShownRuns::default());
                }
                stack.shown = self.shown_runs[place].of(&scene.backdrops, &stack.runs);
                self.backdrop_stacks.push(stack);
            }
            let stacked = self
                .backdrop_stacks
                .last()
                .and_then(|stack| Some((stack, place(stack)?)));
            // The run's place in a stack decides its blur along with its own radius.
            let mut stack_key: SmallVec<[(u32, u32); 4]> = SmallVec::new();
            if let Some((stack, place)) = stacked {
                blur.soft = None;
                blur.margin = ScaledPixels(stack.blur.source_margin());
                stack_key.extend(
                    stack.blur.runs[..=place]
                        .iter()
                        .map(|(level, gaussian)| (*level as u32, gaussian.to_bits())),
                );
            }
            let soft = blur.soft.is_some() || stacked.is_some();
            let shown = match stacked {
                Some((stack, place)) => stack.shown[place].clone(),
                None => smallvec![range.clone()],
            };
            let sampled = stacked.map(|(stack, place)| stack.blur.runs[place].0);
            let (level, region) = match blur.soft {
                None if let Some(level) = sampled => (
                    level,
                    self.scissor(
                        blur.clip
                            .unwrap_or_default()
                            .dilate(ScaledPixels(3. * texel(level))),
                        1 << level,
                    ),
                ),
                // The B-spline reads two texels of the deepest level past the one a pixel falls
                // in, as far as the blur's last pass writes.
                Some(soft) => (
                    soft.levels,
                    self.scissor(
                        blur.clip
                            .unwrap_or_default()
                            .dilate(ScaledPixels(soft.along_margin())),
                        1 << soft.levels,
                    ),
                ),
                None => (
                    0,
                    self.scissor(blur.clip.unwrap_or_default().dilate(ScaledPixels(2.)), 1),
                ),
            };
            let order = scene.backdrops[range.start].order;
            let run = plans.len();
            if !self.resources.backdrop_cache.keys(run) {
                self.resources.backdrop_cache.skip(run);
                earlier.push((order, None));
                plans.push(BackdropPlan {
                    first: range.start,
                    plan: backdrop_cache::Plan::Draw,
                    level,
                    region,
                    soft,
                    shown,
                });
                continue;
            }
            let keyed = blur.clip.is_some_and(|clip| {
                backdrop_cache::write_key(
                    scene,
                    order,
                    clip.dilate(ScaledPixels(blur.margin.0 + 2.)),
                    &earlier,
                    &mut scratch,
                    &mut key,
                )
            }) && scratch.textures.iter().all(|id| {
                self.atlas
                    .get_texture_info(*id)
                    .map(|info| push(&mut key, &info.generation))
                    .is_some()
            });
            let plan = match keyed {
                true => {
                    push(&mut key, &blur.sigma.to_bits());
                    push(&mut key, &blur.soft.map_or(0, |soft| soft.sigma.to_bits()));
                    push(&mut key, &(level as u32));
                    push(&mut key, &region);
                    for (level, gaussian) in &stack_key {
                        push(&mut key, level);
                        push(&mut key, gaussian);
                    }
                    let (plan, hash) = self.resources.backdrop_cache.plan(run, &key, level, region);
                    earlier.push((order, Some(hash)));
                    plan
                }
                false => {
                    self.resources.backdrop_cache.skip(run);
                    earlier.push((order, None));
                    backdrop_cache::Plan::Draw
                }
            };
            plans.push(BackdropPlan {
                first: range.start,
                plan,
                level,
                region,
                soft,
                shown,
            });
        }
        self.backdrop_key = key;
        self.backdrop_scratch = scratch;
        self.backdrop_plans = plans;
    }

    /// Copies `region` of the `run`th run's blur into its `Kept` target and keeps it under
    /// `hash`.
    fn keep_backdrop(
        &mut self,
        encoder: &mut FrameEncoder,
        blurred: &Canvas,
        run: usize,
        hash: u64,
        key: Vec<u8>,
        level: usize,
        region: [u32; 4],
    ) {
        let Some(source) = self
            .resources
            .filter_targets
            .holding(&blurred.view)
            .map(|target| target.texture.clone())
        else {
            return;
        };
        let kept = self.filter_part(FilterTarget::Kept(run, level), region);
        let Some(target) = self
            .resources
            .filter_targets
            .holding(&kept.view)
            .map(|target| target.texture.clone())
        else {
            return;
        };
        let [left, top, width, height] = region;
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: blurred.texel(left, top),
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: kept.texel(left, top),
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.resources
            .backdrop_cache
            .insert(run, hash, key, level, region);
    }

    /// The part of the frame a layer's composite reads of its blurred result, which lies within
    /// `blurred`, the area its blur covers, with a texel to spare on every side. `reach` is the
    /// part of the frame its blur reads.
    fn cache_region(
        &self,
        layer: LayerEffect,
        blurred: Bounds<ScaledPixels>,
        reach: Bounds<ScaledPixels>,
    ) -> [u32; 4] {
        // The composite of a narrow blur runs its pass down, which reads that far up and down.
        let down = folded_sigma(layer, reach, self.whole_frame())
            .map_or(0., |sigma| (sigma * GAUSSIAN_REACH).ceil());
        self.scissor(blurred.dilate(ScaledPixels(down + 2.)), 1)
    }

    fn ensure_depth_texture(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.texture.width() == width
            && depth_texture.texture.height() == height
        {
            return;
        }
        let usage = if self.transient_attachments {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let texture = self
            .resources()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth_texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.depth_texture = Some(DepthTexture { texture, view });
    }

    fn write_instances(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        Ok(InstanceBindings {
            backdrops: self.write_instance_binding(
                "backdrops_bind_group",
                instance_offset,
                &scene.backdrops,
            )?,
            quads: self.write_instance_binding(
                "quads_bind_group",
                instance_offset,
                &scene.quads,
            )?,
            shaders: self.write_instance_binding(
                "shaders_bind_group",
                instance_offset,
                &scene.shaders,
            )?,
            shadows: self.write_instance_binding(
                "shadows_bind_group",
                instance_offset,
                &scene.shadows,
            )?,
            path_tiles: self.write_path_tiles(scene, instance_offset)?,
            underlines: self.write_instance_binding(
                "underlines_bind_group",
                instance_offset,
                &scene.underlines,
            )?,
            monochrome_sprites: self.write_instance_binding(
                "monochrome_sprites_bind_group",
                instance_offset,
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_instance_binding(
                "subpixel_sprites_bind_group",
                instance_offset,
                &scene.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_instance_binding(
                "polychrome_sprites_bind_group",
                instance_offset,
                &scene.polychrome_sprites,
            )?,
        })
    }

    /// The bind group a pass samples `view` through: the one an offscreen target keeps, or a
    /// new one for any other view.
    fn sampled_bind_group(&self, label: &str, view: &wgpu::TextureView) -> wgpu::BindGroup {
        match self.resources().filter_targets.holding(view) {
            Some(target) => target
                .bind_group
                .get_or_init(|| self.create_texture_bind_group(label, view))
                .clone(),
            None => self.create_texture_bind_group(label, view),
        }
    }

    fn create_texture_bind_group(
        &self,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resources = self.resources();
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    fn prepare_texture_bind_groups(&mut self, batches: &[PrimitiveBatch]) {
        let mut texture_ids = SmallVec::<[AtlasTextureId; 8]>::new();
        for batch in batches {
            let texture_id = match batch {
                PrimitiveBatch::MonochromeSprites { texture_id, .. }
                | PrimitiveBatch::SubpixelSprites { texture_id, .. }
                | PrimitiveBatch::PolychromeSprites { texture_id, .. } => *texture_id,
                _ => continue,
            };
            if !texture_ids.contains(&texture_id) {
                texture_ids.push(texture_id);
            }
        }

        self.resources_mut()
            .atlas_texture_bind_groups
            .retain(|texture_id, _| texture_ids.contains(texture_id));

        for texture_id in texture_ids {
            let Some(texture_info) = self.atlas.get_texture_info(texture_id) else {
                self.resources_mut()
                    .atlas_texture_bind_groups
                    .remove(&texture_id);
                continue;
            };
            let is_current = self
                .resources()
                .atlas_texture_bind_groups
                .get(&texture_id)
                .is_some_and(|cached| cached.texture_generation == texture_info.generation);
            if is_current {
                continue;
            }

            let bind_group =
                self.create_texture_bind_group("atlas_texture_bind_group", &texture_info.view);
            self.resources_mut().atlas_texture_bind_groups.insert(
                texture_id,
                CachedTextureBindGroup {
                    texture_generation: texture_info.generation,
                    bind_group,
                },
            );
        }
    }

    /// Draws one batch of anything but backdrops, which the frame's walk blurs itself. `layered`
    /// says whether the pass draws into a layer, and `tiles` are the path tiles of a batch of
    /// paths.
    fn draw_batch(
        &mut self,
        batch: PrimitiveBatch,
        bindings: &InstanceBindings,
        layered: bool,
        tiles: Range<usize>,
        pass: &mut CanvasPass<'_>,
    ) -> Result<()> {
        match batch {
            PrimitiveBatch::Quads(range) => self.draw_instances(
                &bindings.quads,
                &self.resources().pipelines.quads,
                instance_range(range),
                pass,
            ),
            PrimitiveBatch::Shaders { shader, range } => {
                if let Some(pipeline) = self.custom_pipeline(shader) {
                    // A custom shader reads globals of its own, so the renderer's go back once
                    // it has drawn.
                    pass.shader_globals();
                    self.draw_instances(&bindings.shaders, &pipeline, instance_range(range), pass);
                    pass.renderer_globals();
                }
            }
            PrimitiveBatch::Shadows(range) => self.draw_instances(
                &bindings.shadows,
                &self.resources().pipelines.shadows,
                instance_range(range),
                pass,
            ),
            PrimitiveBatch::Paths(_) => self.draw_instances(
                &bindings.path_tiles.tiles,
                &self.resources().pipelines.path_tiles,
                instance_range(tiles),
                pass,
            ),
            PrimitiveBatch::Underlines(range) => self.draw_instances(
                &bindings.underlines,
                &self.resources().pipelines.underlines,
                instance_range(range),
                pass,
            ),
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                self.draw_sprites(
                    &bindings.monochrome_sprites,
                    texture_id,
                    &self.resources().pipelines.mono_sprites,
                    instance_range(range),
                    pass,
                )?;
            }
            PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                let resources = self.resources();
                // See `fs_subpixel_sprite_layered` for why a layer needs a different blend than
                // the frame.
                let pipeline = match layered {
                    false => resources.pipelines.subpixel_sprites.as_ref(),
                    true => resources.pipelines.subpixel_sprites_layered.as_ref(),
                };
                self.draw_sprites(
                    &bindings.subpixel_sprites,
                    texture_id,
                    pipeline.unwrap_or(&resources.pipelines.mono_sprites),
                    instance_range(range),
                    pass,
                )?;
            }
            PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                self.draw_sprites(
                    &bindings.polychrome_sprites,
                    texture_id,
                    &self.resources().pipelines.poly_sprites,
                    instance_range(range),
                    pass,
                )?;
            }
            // Backdrops blur the frame, which only the frame's walk can do.
            PrimitiveBatch::Backdrops(_) => {}
            // Surfaces are macOS-only for video playback and are not implemented by the WGPU
            // renderer.
            PrimitiveBatch::Surfaces(_) => {}
            // Native views are only composited by the Metal renderer.
            PrimitiveBatch::NativeViews(_) => {}
        }
        Ok(())
    }

    fn draw_instances(
        &self,
        instances: &InstanceBinding,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut CanvasPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.draw(
            0..4,
            instances.first_instance + range.start..instances.first_instance + range.end,
        );
    }

    /// Draws a run of quads into the frame, the `covered` ones in their parts.
    fn draw_uncovered(
        &self,
        quads: &[Quad],
        binding: &InstanceBinding,
        range: Range<usize>,
        covered: &[Covered],
        pass: &mut CanvasPass<'_>,
    ) {
        let pipelines = &self.resources().pipelines;
        let pipeline = &pipelines.quads;
        let first = covered.partition_point(|covered| covered.quad < range.start);
        let mut from = range.start;
        for Covered {
            quad,
            filled,
            parts,
        } in covered[first..]
            .iter()
            .take_while(|covered| covered.quad < range.end)
        {
            self.draw_quads(quads, binding, from..*quad, pass);
            let one = instance_range(*quad..*quad + 1);
            for (pipeline, parts) in [(&pipelines.fills, filled), (pipeline, parts)] {
                for part in parts {
                    pass.scissor(*part);
                    self.draw_instances(binding, pipeline, one.clone(), pass);
                }
            }
            pass.unscissor();
            from = *quad + 1;
        }
        self.draw_quads(quads, binding, from..range.end, pass);
    }

    /// Draws a run of quads whole, telling the pass where when they are few.
    fn draw_quads(
        &self,
        quads: &[Quad],
        binding: &InstanceBinding,
        range: Range<usize>,
        pass: &mut CanvasPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        let first = binding.first_instance + range.start as u32;
        let instances = first..first + range.len() as u32;
        pass.set_pipeline(&self.resources().pipelines.quads);
        pass.set_bind_group(1, &binding.bind_group, &[]);
        match range.len() <= MOST_DRAWN {
            true => {
                let parts = quads[range].iter().map(|quad| crossed(quad.bounds));
                pass.draw_within(parts, 0..4, instances);
            }
            false => pass.draw(0..4, instances),
        }
    }

    /// The pipeline of a custom shader, compiled the first time a frame draws it. `None` means
    /// it failed to compile, which is logged once and leaves its instances undrawn.
    fn custom_pipeline(&mut self, shader: ShaderId) -> Option<wgpu::RenderPipeline> {
        if let Some(pipeline) = self.resources.pipelines.custom.get(&shader) {
            return pipeline.clone();
        }
        let pipeline = self.create_custom_pipeline(shader);
        self.resources
            .pipelines
            .custom
            .insert(shader, pipeline.clone());
        pipeline
    }

    fn create_custom_pipeline(&self, shader: ShaderId) -> Option<wgpu::RenderPipeline> {
        let Some(program) = gpui::shader_program(shader) else {
            log::error!("custom shader {} was never registered", shader.0);
            return None;
        };
        let transport = match self.uses_texture_instance_data {
            true => CUSTOM_SHADER_WEBGL_TRANSPORT,
            false => gpui::SHADER_STORAGE_TRANSPORT,
        };
        let resources = self.resources();
        let device = &resources.device;

        // The source was validated when it was registered, by the naga wgpu runs, so this
        // only catches what the device itself rejects.
        #[cfg(not(target_family = "wasm"))]
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&program.label),
            source: wgpu::ShaderSource::Wgsl(program.compose(transport).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&program.label),
            bind_group_layouts: &[
                Some(&resources.bind_group_layouts.shader_globals),
                Some(&resources.bind_group_layouts.instances),
            ],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&program.label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(gpui::SHADER_VERTEX_ENTRY),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(gpui::SHADER_FRAGMENT_ENTRY),
                targets: &[Some(resources.pipelines.custom_target.clone())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        #[cfg(not(target_family = "wasm"))]
        if let Some(error) = gpui::block_on(scope.pop()) {
            log::error!(
                "custom shader `{}` failed to compile: {error}",
                program.label
            );
            return None;
        }
        Some(pipeline)
    }

    fn draw_sprites(
        &self,
        sprite_instances: &InstanceBinding,
        texture_id: AtlasTextureId,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut CanvasPass<'_>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let resources = self.resources();
        // The atlas has released this texture; the batch belongs to a stale
        // paint that will be replaced once its view re-renders.
        let Some(texture) = resources.atlas_texture_bind_groups.get(&texture_id) else {
            return Ok(());
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &sprite_instances.bind_group, &[]);
        pass.set_bind_group(2, &texture.bind_group, &[]);
        pass.draw(
            0..4,
            sprite_instances.first_instance + range.start
                ..sprite_instances.first_instance + range.end,
        );
        Ok(())
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    /// The alignment of an allocation of `byte_len` bytes of `stride`-sized
    /// records, and the bytes it takes up from that aligned offset.
    fn instance_allocation_layout(&self, stride: u64, byte_len: u64) -> (u64, u64) {
        // wgpu rejects zero-sized bindings, so empty primitive arrays still
        // reserve the 16-byte minimum.
        let size = byte_len.max(16);
        if self.uses_texture_instance_data {
            // The texture transport has no binding offset: the shader indexes
            // the instance texture absolutely, so each allocation must start on
            // a whole instance (a stride multiple) and a whole texel, and must
            // end on a texel boundary so the zero padding of its final partial
            // texel cannot overlap the next allocation.
            (
                least_common_multiple(self.instance_data_alignment, stride),
                size.next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE),
            )
        } else {
            // A primitive kind's draws index the whole buffer from where its instances start,
            // so an allocation starts on a whole instance too.
            (
                least_common_multiple(self.instance_data_alignment.max(1), stride),
                size,
            )
        }
    }

    /// The most space `instances` can take up, including alignment padding.
    fn instance_allocation_bound<T>(&self, instances: &[T]) -> u64 {
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, std::mem::size_of_val(instances) as u64);
        alignment + allocation_size
    }

    /// Grows the instance data up front if `size` more bytes won't fit, so the
    /// allocations that follow land in the same buffer or texture.
    fn reserve_instance_data(&mut self, instance_offset: &mut u64, size: u64) -> Result<()> {
        if *instance_offset + size > self.instance_data_capacity {
            self.grow_instance_data(size)?;
            *instance_offset = 0;
        }
        Ok(())
    }

    fn write_instance_data<T>(
        &mut self,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceAllocation> {
        let data = unsafe { Self::instance_bytes(instances) };
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, data.len() as u64);
        let mut offset = (*instance_offset).next_multiple_of(alignment);
        if offset + allocation_size > self.instance_data_capacity {
            self.grow_instance_data(allocation_size)?;
            offset = 0;
        }
        *instance_offset = offset + allocation_size;

        let first_instance = if self.uses_texture_instance_data {
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?
        } else {
            0
        };

        if !data.is_empty() {
            match &self.resources.instance_data {
                InstanceData::Storage(_) => {
                    let start = offset as usize;
                    write_at(&mut self.staged, start, data);
                }
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(self.resources(), offset, data)
                }
            }
        }
        Ok(InstanceAllocation {
            offset,
            size: (data.len() as u64).max(16),
            first_instance,
        })
    }

    fn instance_binding_resource(
        &self,
        allocation: &InstanceAllocation,
    ) -> wgpu::BindingResource<'_> {
        match &self.resources().instance_data {
            InstanceData::Storage(buffer) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: allocation.offset,
                size: NonZeroU64::new(allocation.size),
            }),
            InstanceData::Texture { view, .. } => wgpu::BindingResource::TextureView(view),
        }
    }

    fn write_instance_binding<T>(
        &mut self,
        label: &str,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        let allocation = self.write_instance_data(instance_offset, instances)?;
        let resources = &mut self.resources;
        if let InstanceData::Storage(buffer) = &resources.instance_data {
            let stride = (std::mem::size_of::<T>() as u64).max(1);
            let bind_group = resources
                .instance_bind_group
                .get_or_insert_with(|| {
                    resources
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("instances_bind_group"),
                            layout: &resources.bind_group_layouts.instances,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: buffer.as_entire_binding(),
                            }],
                        })
                })
                .clone();
            return Ok(InstanceBinding {
                bind_group,
                first_instance: u32::try_from(allocation.offset / stride)
                    .context("instance index exceeds u32 range")?,
            });
        }
        let resources = self.resources();
        let bind_group = resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.bind_group_layouts.instances,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.instance_binding_resource(&allocation),
                }],
            });
        Ok(InstanceBinding {
            bind_group,
            first_instance: allocation.first_instance,
        })
    }

    fn write_path_tiles(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<PathTileBinding> {
        let (mut paint_data, mut curve_data, mut tile_data) = std::mem::take(&mut self.path_data);
        paint_data.clear();
        curve_data.clear();
        tile_data.clear();
        for path in &scene.paths {
            path.append_to(&mut paint_data, &mut curve_data, &mut tile_data);
        }
        let written = self.write_path_data(instance_offset, &paint_data, &curve_data, &tile_data);
        self.path_data = (paint_data, curve_data, tile_data);
        written
    }

    /// Writes the paints, curves and tiles of the frame's paths and binds them together.
    fn write_path_data(
        &mut self,
        instance_offset: &mut u64,
        paint_data: &[PathPaint],
        curve_data: &[PathCurve],
        tile_data: &[PathTile],
    ) -> Result<PathTileBinding> {
        // All three arrays are bound together, so they must not be split by a
        // grow partway through.
        let reserved = self.instance_allocation_bound(paint_data)
            + self.instance_allocation_bound(curve_data)
            + self.instance_allocation_bound(tile_data);
        self.reserve_instance_data(instance_offset, reserved)?;

        let paints = self.write_instance_data(instance_offset, paint_data)?;
        let curves = self.write_instance_data(instance_offset, curve_data)?;
        let tiles = self.write_instance_data(instance_offset, tile_data)?;

        let resources = self.resources();
        let bind_group = if self.uses_texture_instance_data {
            resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("path_tiles_bind_group"),
                    layout: &resources.bind_group_layouts.path_tiles,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.instance_binding_resource(&tiles),
                    }],
                })
        } else {
            resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("path_tiles_bind_group"),
                    layout: &resources.bind_group_layouts.path_tiles,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.instance_binding_resource(&tiles),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.instance_binding_resource(&curves),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.instance_binding_resource(&paints),
                        },
                    ],
                })
        };
        Ok(PathTileBinding {
            tiles: InstanceBinding {
                bind_group,
                first_instance: tiles.first_instance,
            },
            paint_base: paints.first_instance,
            curve_base: curves.first_instance,
        })
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        let mut texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE;
        while byte_offset < data.len() {
            let x = (texel_offset % u64::from(*width)) as u32;
            let y = (texel_offset / u64::from(*width)) as u32;
            if y >= *height {
                // The capacity check in write_instance_binding should make this
                // unreachable. Truncating silently would leave stale bytes in the
                // texture and draw garbage for the remaining instances.
                debug_assert!(
                    false,
                    "instance texture write out of bounds: row {y} >= height {}",
                    *height
                );
                log::error!(
                    "instance texture write out of bounds; dropping {} bytes of instance data",
                    data.len() - byte_offset
                );
                return;
            }
            let available_texels = u64::from(*width - x);
            let remaining_bytes = data.len() - byte_offset;
            let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let texels = complete_texels.min(available_texels);
            if texels > 0 {
                let byte_count = (texels * INSTANCE_TEXTURE_TEXEL_SIZE) as usize;
                resources.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data[byte_offset..byte_offset + byte_count],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(byte_count as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: texels as u32,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                byte_offset += byte_count;
                texel_offset += texels;
                continue;
            }

            let mut final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
            final_texel[..remaining_bytes].copy_from_slice(&data[byte_offset..]);
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &final_texel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            break;
        }
    }

    fn grow_instance_data(&mut self, required: u64) -> Result<()> {
        let capacity = (self.instance_data_capacity * 2)
            .max(required.next_power_of_two())
            .min(self.max_instance_data_size);
        anyhow::ensure!(
            capacity >= required,
            "instance data needs {required} bytes, above the maximum of {}",
            self.max_instance_data_size
        );
        anyhow::ensure!(
            capacity > self.instance_data_capacity,
            "frame instance data exceeds the {}-byte maximum",
            self.max_instance_data_size
        );
        log::debug!(
            "instance data grown from {} to {capacity}",
            self.instance_data_capacity
        );
        // Bind groups created earlier in the frame keep the previous buffer or
        // texture alive, so allocations written before the grow remain valid;
        // only subsequent writes land in the new allocation.
        self.replace_instance_data(capacity);
        Ok(())
    }

    /// Shrinks the instance data once every frame over the last `INSTANCE_DATA_SETTLE` has
    /// needed under a quarter of it. `used` is what the frame just submitted wrote, and the
    /// new capacity keeps twice the peak so the next busy frame does not grow it straight back.
    fn settle_instance_data(&mut self, used: u64, now: Instant) {
        self.instance_data_peak = self.instance_data_peak.max(used);
        if now.duration_since(self.instance_data_window) < INSTANCE_DATA_SETTLE {
            return;
        }
        let peak = std::mem::take(&mut self.instance_data_peak);
        self.instance_data_window = now;

        let capacity = (peak * 2)
            .next_power_of_two()
            .max(INITIAL_INSTANCE_DATA_SIZE)
            .min(self.max_instance_data_size);
        if peak * 4 > self.instance_data_capacity || capacity >= self.instance_data_capacity {
            return;
        }
        log::debug!(
            "instance data shrunk from {} to {capacity}",
            self.instance_data_capacity
        );
        self.replace_instance_data(capacity);
    }

    /// Uploads the instance data and the parameters the frame wrote since the last upload.
    fn upload_staged(&mut self) {
        let resources = &mut self.resources;
        if !self.staged.is_empty() {
            if let InstanceData::Storage(buffer) = &resources.instance_data {
                resources.queue.write_buffer(buffer, 0, &self.staged);
            }
            self.staged.clear();
        }
        if let Some(params) = resources.params.as_mut() {
            params.upload(&resources.queue);
        }
    }

    /// Writes the one parameter block of a filter or composite pass and returns its binding.
    fn write_params<T>(
        &mut self,
        label: &str,
        instance_offset: &mut u64,
        params: &T,
    ) -> Result<InstanceBinding> {
        let block = std::slice::from_ref(params);
        let resources = &mut self.resources;
        let Some(slots) = resources.params.as_mut() else {
            return self.write_instance_binding(label, instance_offset, block);
        };
        let data = unsafe { Self::instance_bytes(block) };
        let bind_group = slots.write(
            &resources.device,
            &resources.queue,
            &resources.bind_group_layouts.instances,
            label,
            data,
        );
        Ok(InstanceBinding {
            bind_group,
            first_instance: 0,
        })
    }

    /// Swaps the instance data for a fresh allocation of at least `capacity` bytes.
    fn replace_instance_data(&mut self, capacity: u64) {
        // What the frame wrote so far belongs in the allocation its bind groups hold.
        self.upload_staged();
        let uses_texture_instance_data = self.uses_texture_instance_data;
        let resources = self.resources_mut();
        if uses_texture_instance_data {
            let max_texture_dimension = resources.device.limits().max_texture_dimension_2d;
            let (instance_data, actual_capacity) =
                Self::create_instance_texture(&resources.device, capacity, max_texture_dimension);
            resources.instance_data = instance_data;
            self.instance_data_capacity = actual_capacity;
        } else {
            resources.instance_bind_group = None;
            resources.instance_data =
                InstanceData::Storage(resources.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instance_buffer"),
                    size: capacity,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.instance_data_capacity = capacity;
        }
    }
}

impl WgpuRenderer {
    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        self.discard_held_frame();
        self.state = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready { core, surface } => {
                drop(surface);
                RendererState::Unconfigured { core }
            }
            state @ (RendererState::Unconfigured { .. } | RendererState::Released) => state,
        };
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window).  Keeps the device, queue, atlas, and
    /// all pipelines intact so cached `AtlasTextureId`s remain valid.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        // The frame in flight was taken from the surface this replaces.
        self.finish_present();
        let surface = create_surface(instance, window_handle.as_raw())?;
        self.discard_held_frame();

        let width = (config.size.width.0 as u32).max(1);
        let height = (config.size.height.0 as u32).max(1);

        let alpha_mode = if config.transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        let alpha_mode_changed = alpha_mode != self.surface_config.alpha_mode;

        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface_config.alpha_mode = alpha_mode;
        if let Some(mode) = config.preferred_present_mode {
            self.surface_config.present_mode = mode;
        }

        let mut core = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready {
                core,
                surface: old_surface,
            } => {
                drop(old_surface);
                core
            }
            RendererState::Unconfigured { core } => core,
            RendererState::Released => {
                anyhow::bail!("Cannot replace the surface: GPU resources have been released")
            }
        };
        if alpha_mode_changed {
            core.rebuild_pipelines(SurfaceFormats::of(&self.surface_config).view, alpha_mode);
        }
        surface.configure(&core.resources.device, &self.surface_config);
        self.state = RendererState::Ready { surface, core };

        Ok(())
    }

    /// Frees offscreen targets that no frame has drawn through for `IDLE_RELEASE`. Every frame
    /// checks this itself, so a caller only needs it for a window that has stopped drawing.
    pub fn release_idle_targets(&mut self) {
        self.finish_present();
        let Some(core) = self.core_mut() else {
            return;
        };
        let resources = &mut core.resources;
        resources.release_targets_idle_at(Instant::now());
        resources.layer_cache.clear();
        resources.backdrop_cache.clear();
        // A dropped texture is only freed when the device is next maintained, which a frame
        // does on submit. With no frame coming, the device is polled here instead, which also
        // frees whatever the last frame released.
        if let Err(error) = resources.device.poll(wgpu::PollType::Poll) {
            warn!("Failed to poll device after releasing idle targets: {error:?}");
        }
    }

    pub fn destroy(&mut self) {
        self.finish_present();
        self.held_frame = None;
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.state = RendererState::Released;
    }

    /// Returns true if the GPU device was lost and recovery is needed.
    pub fn device_lost(&self) -> bool {
        self.device_errors.device_lost()
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context.
    ///
    /// Call this after detecting `device_lost()` returns true.
    ///
    /// This method coordinates recovery across multiple windows:
    /// - The first window to call this will recreate the shared context
    /// - Subsequent windows will adopt the already-recovered context
    #[cfg(not(target_family = "wasm"))]
    pub fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        self.finish_present();
        self.held_frame = None;
        let gpu_context = self.context.as_ref().expect("recover requires gpu_context");

        // Check if another window already recovered the context
        let needs_new_context = gpu_context
            .borrow()
            .as_ref()
            .is_none_or(|ctx| ctx.device_lost());

        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let config = WgpuSurfaceConfig {
            size: gpui::Size {
                width: gpui::DevicePixels(self.surface_config.width as i32),
                height: gpui::DevicePixels(self.surface_config.height as i32),
            },
            transparent: self.surface_config.alpha_mode != wgpu::CompositeAlphaMode::Opaque,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };

        let surface = if needs_new_context {
            log::warn!("GPU device lost, recreating context...");

            // Drop old resources to release Arc<Device>/Arc<Queue> and GPU resources
            self.state = RendererState::Released;
            *gpu_context.borrow_mut() = None;

            // Wait briefly for the GPU driver to stabilize, then try to
            // recreate the context without software renderers. If this fails
            // the caller should request another frame and retry — the real GPU
            // may need more time to come back (e.g. after suspend/resume).
            std::thread::sleep(std::time::Duration::from_millis(350));

            let (surface, new_context) = WgpuContext::new_with_surface(
                window,
                |instance| create_surface(instance, window_handle.as_raw()),
                &config,
                self.compositor_gpu,
                true,
            )?;
            *gpu_context.borrow_mut() = Some(new_context);
            surface
        } else {
            let ctx_ref = gpu_context.borrow();
            let instance = &ctx_ref.as_ref().unwrap().instance;
            create_surface(instance, window_handle.as_raw())?
        };

        let gpu_context = Rc::clone(gpu_context);
        let ctx_ref = gpu_context.borrow();
        let context = ctx_ref.as_ref().expect("context should exist");

        self.state = RendererState::Released;
        self.atlas.handle_device_lost(context);

        let is_bgr = self.is_bgr;
        *self = Self::new_internal(
            Some(gpu_context.clone()),
            context,
            surface,
            config,
            needs_new_context,
            self.compositor_gpu,
            self.atlas.clone(),
        )?;
        self.set_subpixel_layout(is_bgr);

        log::info!("GPU recovery complete");
        Ok(())
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
struct OffscreenRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl OffscreenRenderTarget {
    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.texture.width() as i32),
            height: DevicePixels(self.texture.height() as i32),
        }
    }
}

/// Pixels copied out of an [`OffscreenRenderTarget`], in BGRA order without row padding.
#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
struct BgraPixels {
    width: u32,
    height: u32,
    bytes: Vec<u8>,
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl WgpuRendererCore {
    /// Creates a texture that this renderer's pipelines can draw into and
    /// [`Self::read_render_target`] can read.
    fn create_render_target(&self, size: Size<DevicePixels>) -> OffscreenRenderTarget {
        let texture = self
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen_render_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        OffscreenRenderTarget { texture, view }
    }

    /// Copies `target` back to the CPU, blocking until the GPU has drawn it. Dimensions come
    /// from the texture itself, so the copy can never disagree with what was rendered.
    fn read_render_target(&self, target: &OffscreenRenderTarget) -> anyhow::Result<BgraPixels> {
        let swap_red_and_blue = match target.texture.format() {
            wgpu::TextureFormat::Bgra8Unorm => false,
            wgpu::TextureFormat::Rgba8Unorm => true,
            format => anyhow::bail!("reading back {format:?} render targets is not supported"),
        };
        let device = &self.resources.device;
        let width = target.texture.width();
        let height = target.texture.height();
        let bytes_per_row = width
            .checked_mul(4)
            .context("render target row size overflowed")?;
        let padded_bytes_per_row = bytes_per_row
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .context("padded render target row size overflowed")?;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(height))
            .context("readback buffer size overflowed")?;
        anyhow::ensure!(
            buffer_size <= device.limits().max_buffer_size,
            "readback buffer size {buffer_size} exceeds maximum buffer size {}",
            device.limits().max_buffer_size
        );
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buffer"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = self
            .resources
            .queue
            .submit(std::iter::once(encoder.finish()))
            .context("readback submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if sender.send(result).is_err() {
                    log::error!("Readback receiver was dropped before mapping completed");
                }
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .context("waiting for offscreen rendering")?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .context("receiving the readback mapping result")?
            .context("mapping the readback buffer")?;

        let mapped_data = readback_buffer.slice(..).get_mapped_range()?;
        let pixel_capacity = usize::try_from(u64::from(bytes_per_row) * u64::from(height))
            .context("image size exceeds addressable memory")?;
        let mut bytes = Vec::with_capacity(pixel_capacity);
        for row in mapped_data
            .chunks_exact(padded_bytes_per_row as usize)
            .take(height as usize)
        {
            bytes.extend_from_slice(&row[..bytes_per_row as usize]);
        }
        drop(mapped_data);
        readback_buffer.unmap();

        if swap_red_and_blue {
            for pixel in bytes.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        Ok(BgraPixels {
            width,
            height,
            bytes,
        })
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
pub struct WgpuHeadlessRenderer {
    context: WgpuContext,
    core: WgpuRendererCore,
    render_target: Option<OffscreenRenderTarget>,
    observed_error_generation: u64,
    /// `None` when the device supports neither timestamp nor pipeline statistics queries.
    #[cfg(feature = "bench-support")]
    gpu_frame_profiler: Option<GpuFrameProfiler>,
}

/// Measures frames submitted by `render_scene` with GPU queries: a start and end
/// timestamp and the vertex and fragment shader invocations of each render pass,
/// summed per frame.
///
/// Query sets are added as frames are submitted, so rendering never waits on the
/// GPU; all pending queries are resolved and read back when stats are taken.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct GpuFrameProfiler {
    device: wgpu::Device,
    nanoseconds_per_tick: f64,
    /// `None` when the device doesn't support timestamp queries.
    timestamps: Option<QueryPool>,
    /// `None` when the device doesn't support pipeline statistics queries.
    pass_statistics: Option<QueryPool>,
    /// How many render passes each pending frame recorded.
    passes_per_frame: Vec<u32>,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl GpuFrameProfiler {
    /// Results are written in flag declaration order: vertex, then fragment.
    const PASS_STATISTICS: wgpu::PipelineStatisticsTypes =
        wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
            .union(wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS);

    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let features = device.features();
        let nanoseconds_per_tick = f64::from(queue.get_timestamp_period());
        let timestamps = (features.contains(wgpu::Features::TIMESTAMP_QUERY)
            && nanoseconds_per_tick > 0.0
            && nanoseconds_per_tick.is_finite())
        .then(|| QueryPool::new(wgpu::QueryType::Timestamp));
        let pass_statistics = features
            .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
            .then(|| QueryPool::new(wgpu::QueryType::PipelineStatistics(Self::PASS_STATISTICS)));
        if timestamps.is_none() && pass_statistics.is_none() {
            return None;
        }
        Some(Self {
            device: device.clone(),
            nanoseconds_per_tick,
            timestamps,
            pass_statistics,
            passes_per_frame: Vec::new(),
        })
    }

    fn take_stats(&mut self, queue: &wgpu::Queue) -> anyhow::Result<gpui::GpuStats> {
        let mut stats = gpui::GpuStats::default();
        let passes_per_frame = std::mem::take(&mut self.passes_per_frame);
        if let Some(timestamps) = &mut self.timestamps {
            let values = timestamps.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let ticks: u64 = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .map(|pass| pass[1].saturating_sub(pass[0]))
                    .sum();
                stats.frame_times.push(std::time::Duration::from_nanos(
                    (ticks as f64 * self.nanoseconds_per_tick) as u64,
                ));
            }
        }
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let values = pass_statistics.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let (vertex, fragment) = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .fold((0, 0), |(vertex, fragment), pass| {
                        (vertex + pass[0], fragment + pass[1])
                    });
                stats.vertex_shader_invocations.push(vertex);
                stats.fragment_shader_invocations.push(fragment);
            }
        }
        Ok(stats)
    }
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl FrameQueries for GpuFrameProfiler {
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if let Some(passes) = self.passes_per_frame.last_mut() {
            *passes += 1;
        }
        let timestamps = self.timestamps.as_mut()?;
        let (query_set, start_index) = timestamps.reserve(&self.device, 2);
        Some(wgpu::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(start_index),
            end_of_pass_write_index: Some(start_index + 1),
        })
    }

    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let (query_set, query_index) = pass_statistics.reserve(&self.device, 1);
            pass.begin_pipeline_statistics_query(query_set, query_index);
        }
    }

    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if self.pass_statistics.is_some() {
            pass.end_pipeline_statistics_query();
        }
    }
}

/// Query sets of one type, filled in order and read back all at once.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct QueryPool {
    ty: wgpu::QueryType,
    sets: Vec<wgpu::QuerySet>,
    reserved: u32,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl QueryPool {
    const QUERIES_PER_SET: u32 = wgpu::QUERY_SET_MAX_QUERIES;

    fn new(ty: wgpu::QueryType) -> Self {
        Self {
            ty,
            sets: Vec::new(),
            reserved: 0,
        }
    }

    /// Reserves `count` consecutive queries in one query set, returning the set and
    /// the first query's index. `count` must divide `QUERIES_PER_SET`.
    fn reserve(&mut self, device: &wgpu::Device, count: u32) -> (&wgpu::QuerySet, u32) {
        debug_assert_eq!(Self::QUERIES_PER_SET % count, 0);
        let set_index = (self.reserved / Self::QUERIES_PER_SET) as usize;
        if set_index == self.sets.len() {
            self.sets
                .push(device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("gpu_frame_profiler_queries"),
                    ty: self.ty,
                    count: Self::QUERIES_PER_SET,
                }));
        }
        let query_index = self.reserved % Self::QUERIES_PER_SET;
        self.reserved += count;
        (&self.sets[set_index], query_index)
    }

    /// Waits for every query reserved since the last call and returns their
    /// values in reservation order.
    fn read(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> anyhow::Result<Vec<u64>> {
        let reserved = std::mem::take(&mut self.reserved);
        if reserved == 0 {
            return Ok(Vec::new());
        }
        let values_per_query = match self.ty {
            wgpu::QueryType::PipelineStatistics(types) => types.bits().count_ones(),
            _ => 1,
        };
        let bytes_per_query = u64::from(values_per_query) * std::mem::size_of::<u64>() as u64;
        let size = u64::from(reserved) * bytes_per_query;
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_frame_profiler_encoder"),
        });
        let mut remaining = reserved;
        for (index, query_set) in self.sets.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let queries = remaining.min(Self::QUERIES_PER_SET);
            let offset = index as u64 * u64::from(Self::QUERIES_PER_SET) * bytes_per_query;
            encoder.resolve_query_set(query_set, 0..queries, &resolve_buffer, offset);
            remaining -= queries;
        }
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, size);
        let submission = queue
            .submit(std::iter::once(encoder.finish()))
            .context("GPU frame query submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .context("waiting for GPU frame queries")?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .context("receiving GPU frame queries")?
            .context("mapping GPU frame queries")?;
        let mapped = readback_buffer.slice(..).get_mapped_range()?;
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl WgpuHeadlessRenderer {
    pub fn new() -> anyhow::Result<Self> {
        Self::with_alpha_mode(wgpu::CompositeAlphaMode::Opaque)
    }

    /// A renderer that draws as it would for a surface compositing premultiplied colours, the
    /// mode a transparent window takes, so tests can cover both of the shaders' alpha paths.
    #[cfg(all(test, target_os = "linux"))]
    fn new_premultiplied() -> anyhow::Result<Self> {
        Self::with_alpha_mode(wgpu::CompositeAlphaMode::PreMultiplied)
    }

    /// A renderer that takes a software adapter's paths, or a hardware one's, whichever adapter
    /// the tests run on, so both stay covered.
    #[cfg(all(test, target_os = "linux"))]
    fn with_software(alpha_mode: wgpu::CompositeAlphaMode, software: bool) -> anyhow::Result<Self> {
        let mut renderer = Self::with_alpha_mode(alpha_mode)?;
        renderer.core.software = software;
        renderer
            .core
            .rebuild_pipelines(renderer.core.target_format, alpha_mode);
        Ok(renderer)
    }

    fn with_alpha_mode(alpha_mode: wgpu::CompositeAlphaMode) -> anyhow::Result<Self> {
        let (context, target_format) = WgpuContext::new_headless()?;
        // The device may be shared with earlier renderers; observe only errors raised from
        // here on, including any while this renderer builds its pipelines.
        let observed_error_generation = context.errors().current_generation();
        #[cfg(feature = "bench-support")]
        let gpu_frame_profiler = GpuFrameProfiler::new(&context.device, &context.queue);
        let atlas = Rc::new(WgpuAtlas::from_context(&context));
        let core = WgpuRendererCore::new(&context, atlas, target_format, alpha_mode);

        Ok(Self {
            context,
            core,
            render_target: None,
            observed_error_generation,
            #[cfg(feature = "bench-support")]
            gpu_frame_profiler,
        })
    }

    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> anyhow::Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid headless render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.core.max_texture_size
                && size.height.0 as u32 <= self.core.max_texture_size,
            "headless render target size {size:?} exceeds maximum texture dimension {}",
            self.core.max_texture_size
        );
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }

        self.render_target = Some(self.core.create_render_target(size));
        Ok(())
    }

    fn check_gpu_errors(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "GPU device was lost during headless rendering"
        );
        if let Some(error) = self
            .context
            .errors()
            .observe_error(&mut self.observed_error_generation)
        {
            anyhow::bail!("GPU error during headless rendering: {error}");
        }
        Ok(())
    }

    fn render(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        time_on_gpu: bool,
    ) -> anyhow::Result<()> {
        self.check_gpu_errors()?;
        self.ensure_render_target(size)?;
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let (texture, view) = (target.texture.clone(), target.view.clone());
        #[cfg(feature = "bench-support")]
        let recorded_frame = self.gpu_frame_profiler.is_some() && time_on_gpu;
        #[cfg(feature = "bench-support")]
        let queries = self
            .gpu_frame_profiler
            .as_mut()
            .filter(|_| time_on_gpu)
            .map(|profiler| {
                profiler.passes_per_frame.push(0);
                profiler as &mut (dyn FrameQueries + 'static)
            });
        #[cfg(not(feature = "bench-support"))]
        let queries = {
            _ = time_on_gpu;
            None
        };
        let result =
            self.core
                .render_frame(scene, &texture, &view, size, wgpu::Color::BLACK, queries);
        #[cfg(feature = "bench-support")]
        if result.is_err() && recorded_frame {
            if let Some(profiler) = &mut self.gpu_frame_profiler {
                profiler.passes_per_frame.pop();
            }
        }
        result?;
        Ok(())
    }

    fn read_image(&mut self) -> anyhow::Result<gpui::BgraImage> {
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let pixels = self.core.read_render_target(target);
        // A GPU error explains a failed readback, so report it first.
        self.check_gpu_errors()?;
        let pixels = pixels?;
        gpui::BgraImage::from_bgra(pixels.width, pixels.height, pixels.bytes)
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl gpui::PlatformHeadlessRenderer for WgpuHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<gpui::BgraImage> {
        self.render(scene, size, false)?;
        self.read_image()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.render(scene, size, true)
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.core.atlas.clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> anyhow::Result<gpui::GpuStats> {
        let Some(profiler) = &mut self.gpu_frame_profiler else {
            return Err(gpui::GpuStatsUnsupported.into());
        };
        let stats = profiler.take_stats(&self.context.queue)?;
        self.check_gpu_errors()?;
        Ok(stats)
    }
}

/// GPU queries a benchmark records around each render pass of a frame.
trait FrameQueries {
    /// Called before each render pass begins, for the pass's timestamp writes.
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>>;

    /// Called right after each of the frame's render passes begins.
    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>);

    /// Called right before each of the frame's render passes ends.
    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>);
}

/// Which pipeline draws a closed layer back into what it was opened over.
#[derive(Clone, Copy)]
enum Composite {
    /// The layer is drawn through its mask, all but the pixels of `flat`, which need none. See
    /// [`MaskParams::flat`].
    Masked { flat: Option<[u32; 4]>, moved: bool },
    /// The layer has been blurred across only, and the composite blurs it down.
    Blurred,
}

impl Composite {
    /// The composite of a layer drawn with `mask`, which has to name the texture it samples.
    fn of(mask: &MaskParams) -> Self {
        Self::Masked {
            flat: mask.flat(),
            moved: mask.moved(),
        }
    }
}

/// The part of `whole` inside `inner` followed by the four strips around it, some of which can be
/// empty. All are given by their left, top, right and bottom edges.
fn split(whole: [u32; 4], inner: Option<[u32; 4]>) -> [[u32; 4]; 5] {
    let [left, top, right, bottom] = whole;
    let inner = inner.map_or([left, top, left, top], |[x0, y0, x1, y1]| {
        let (x0, y0) = (x0.clamp(left, right), y0.clamp(top, bottom));
        [x0, y0, x1.clamp(x0, right), y1.clamp(y0, bottom)]
    });
    let [x0, y0, x1, y1] = match inner[0] < inner[2] && inner[1] < inner[3] {
        true => inner,
        false => return [[left, top, left, top], whole, [0; 4], [0; 4], [0; 4]],
    };
    [
        [x0, y0, x1, y1],
        [left, top, right, y0],
        [left, y1, right, bottom],
        [left, y0, x0, y1],
        [x1, y0, right, y1],
    ]
}

/// The standard deviation of a blur narrow enough that the composite runs its pass down, which
/// saves a pass of its own, or `None` for a layer that does not blur or blurs wider. The
/// composite reads the whole frame, so a blur a clip cuts, whose `reach` is less than the
/// `whole` frame, runs its pass down itself.
fn folded_sigma(
    layer: LayerEffect,
    reach: Bounds<ScaledPixels>,
    whole: Bounds<ScaledPixels>,
) -> Option<f32> {
    match BlurPasses::for_sigma(layer.filter.blur) {
        BlurPasses::Gaussian(sigma) if layer.filter.blurs() && reach == whole => Some(sigma),
        _ => None,
    }
}

/// The pixels `bounds` cover or cross, as left, top, width and height.
fn crossed(bounds: Bounds<ScaledPixels>) -> [u32; 4] {
    let start = [bounds.origin.x.0, bounds.origin.y.0];
    let end = [
        start[0] + bounds.size.width.0,
        start[1] + bounds.size.height.0,
    ];
    let [left, top] = start.map(|edge| edge.floor().max(0.) as u32);
    let [right, bottom] = end.map(|edge| edge.ceil().max(0.) as u32);
    [
        left,
        top,
        right.saturating_sub(left),
        bottom.saturating_sub(top),
    ]
}

/// Whether every pixel a backdrop draws is the blurred copy alone: it is at full strength, has
/// square corners and lies on whole pixels.
fn replaces(backdrop: &Backdrop) -> bool {
    let Bounds { origin, size } = backdrop.bounds;
    let corners = backdrop.corner_radii;
    let square = [
        corners.top_left,
        corners.top_right,
        corners.bottom_right,
        corners.bottom_left,
    ]
    .iter()
    .all(|radius| radius.0 == 0.);
    let whole = [origin.x, origin.y, size.width, size.height]
        .iter()
        .all(|edge| edge.0.fract() == 0.);
    backdrop.opacity >= 1. && square && whole
}

/// The parameters of a layer's composite through `destination_span`, all but the target it
/// samples.
fn mask_params(layer: LayerEffect, destination_span: Bounds<ScaledPixels>) -> MaskParams {
    // An untransformed layer masks every pixel it crosses, as its scissor does.
    let source_bounds = if layer.filter.transforms() {
        layer.source_bounds
    } else {
        destination_span.covered_pixels()
    };
    MaskParams {
        source_bounds: [
            source_bounds.origin.x.0,
            source_bounds.origin.y.0,
            source_bounds.size.width.0,
            source_bounds.size.height.0,
        ],
        // WGPU has historically based fade_edges on the blur-expanded layer bounds.
        fade_bounds: [
            layer.source_bounds.origin.x.0,
            layer.source_bounds.origin.y.0,
            layer.source_bounds.size.width.0,
            layer.source_bounds.size.height.0,
        ],
        transform_origin: [layer.transform_origin.x.0, layer.transform_origin.y.0],
        translation: [layer.filter.translate.x.0, layer.filter.translate.y.0],
        scale: layer.filter.scale,
        fade_top: layer.filter.fade_top,
        fade_bottom: layer.filter.fade_bottom,
        fade_left: layer.filter.fade_left,
        fade_right: layer.filter.fade_right,
        pad: 0.0,
        clip: [
            layer.filter.clip.origin.x.0,
            layer.filter.clip.origin.y.0,
            layer.filter.clip.size.width.0,
            layer.filter.clip.size.height.0,
        ],
        corners: [
            layer.filter.corners.top_left.0,
            layer.filter.corners.top_right.0,
            layer.filter.corners.bottom_right.0,
            layer.filter.corners.bottom_left.0,
        ],
        corner_smoothing: layer.filter.corner_smoothing,
        dim: 1. - layer.filter.opacity,
        ..MaskParams::default()
    }
}

/// The smallest bounds that hold both, leaving out one that is empty.
fn union(a: Bounds<ScaledPixels>, b: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
    match (a.is_empty(), b.is_empty()) {
        (true, _) => b,
        (_, true) => a,
        _ => a.union(&b),
    }
}

/// The side of a texel of a blur level, in pixels of the frame.
fn texel(level: usize) -> f32 {
    (1u32 << level) as f32
}

/// A bounds rectangle as a scissor for a target that holds a frame of `frame` pixels shrunk by
/// the given factor.
fn scissor_within(frame: (u32, u32), bounds: Bounds<ScaledPixels>, shrink: u32) -> [u32; 4] {
    let (width, height) = shrunk(frame, shrink);
    let (width, height) = (width as f32, height as f32);
    let shrink = shrink as f32;
    let left = (bounds.origin.x.0 / shrink).floor().clamp(0., width);
    let top = (bounds.origin.y.0 / shrink).floor().clamp(0., height);
    let right = ((bounds.origin.x.0 + bounds.size.width.0) / shrink)
        .ceil()
        .clamp(left, width);
    let bottom = ((bounds.origin.y.0 + bounds.size.height.0) / shrink)
        .ceil()
        .clamp(top, height);

    [
        left as u32,
        top as u32,
        (right - left) as u32,
        (bottom - top) as u32,
    ]
}

/// What [`shown_runs`] last found for one stack, kept because a band's strips stand still while
/// what lies under them scrolls.
#[derive(Default)]
struct ShownRuns {
    runs: SmallVec<[Range<usize>; 4]>,
    /// The backdrops of the runs, from the first run's start to the last one's end.
    backdrops: Vec<Backdrop>,
    shown: SmallVec<[Shown; 4]>,
}

impl ShownRuns {
    /// The backdrops of each of `runs` that show, worked out again only when the runs changed.
    fn of(&mut self, backdrops: &[Backdrop], runs: &[Range<usize>]) -> SmallVec<[Shown; 4]> {
        let (Some(first), Some(last)) = (runs.first(), runs.last()) else {
            return SmallVec::new();
        };
        let held = &backdrops[first.start..last.end];
        let same = |(a, b): (&Backdrop, &Backdrop)| {
            a.bounds == b.bounds
                && a.content_mask.bounds == b.content_mask.bounds
                && a.corner_radii == b.corner_radii
                && a.opacity == b.opacity
        };
        if self.runs[..] != *runs
            || self.backdrops.len() != held.len()
            || !self.backdrops.iter().zip(held).all(same)
        {
            self.runs = runs.iter().cloned().collect();
            self.backdrops.clear();
            self.backdrops.extend_from_slice(held);
            self.shown = shown_runs(backdrops, runs);
        }
        self.shown.clone()
    }
}

/// The backdrops of each run of a stack that show. A backdrop at full opacity replaces what is
/// under it, so those of the runs below that lie within the whole ones of a run above are left out.
fn shown_runs(backdrops: &[Backdrop], runs: &[Range<usize>]) -> SmallVec<[Shown; 4]> {
    let area = |item: &Backdrop| item.bounds.intersect(&item.content_mask.bounds);
    // What each of the runs over the one in hand replaces entirely.
    let mut replaced: SmallVec<[Bounds<ScaledPixels>; 4]> = SmallVec::new();
    let mut shown: SmallVec<[Shown; 4]> = SmallVec::new();
    for run in runs.iter().rev() {
        let mut ranges = Shown::new();
        let mut whole: Option<Bounds<ScaledPixels>> = None;
        for index in run.clone() {
            let item = &backdrops[index];
            let area = area(item);
            if replaced.iter().all(|over| over.intersect(&area) != area) {
                match ranges.last_mut() {
                    Some(last) if last.end == index => last.end += 1,
                    _ => ranges.push(index..index + 1),
                }
            }
            let square = item.corner_radii == gpui::Corners::default();
            if item.opacity < 1. || !square || !on_grid(area) {
                continue;
            }
            // Strips laid edge to edge make up one area.
            whole = match whole {
                Some(held) if beside(held, area) => Some(held.union(&area)),
                Some(held) if held.size.height >= area.size.height => Some(held),
                _ => Some(area),
            };
        }
        replaced.extend(whole);
        shown.push(ranges);
    }
    shown.reverse();
    shown
}

/// Whether two areas are as wide as each other and share an edge, one above the other.
fn beside(a: Bounds<ScaledPixels>, b: Bounds<ScaledPixels>) -> bool {
    a.left() == b.left()
        && a.right() == b.right()
        && (a.bottom() == b.top() || b.bottom() == a.top())
}

/// Whether every edge of an area lies between two pixels, so it covers no pixel in part.
fn on_grid(area: Bounds<ScaledPixels>) -> bool {
    let edges = [area.left(), area.top(), area.right(), area.bottom()];
    edges.iter().all(|edge| edge.0.fract() == 0.)
}

/// The bounds of what a batch of a few quads or sprites draws, or `None` for any other batch.
fn small_batch(
    scene: &Scene,
    batch: &PrimitiveBatch,
) -> Option<SmallVec<[Bounds<ScaledPixels>; 4]>> {
    const MOST: usize = 16;
    macro_rules! drawn {
        ($items:expr, $range:expr) => {
            ($range.len() <= MOST).then(|| {
                let items = $items[$range.clone()].iter();
                items
                    .map(|item| item.bounds.intersect(&item.content_mask.bounds))
                    .collect()
            })
        };
    }
    match batch {
        PrimitiveBatch::Quads(range) => drawn!(scene.quads, range),
        PrimitiveBatch::PolychromeSprites { range, .. } => {
            drawn!(scene.polychrome_sprites, range)
        }
        // A turned or scaled sprite reaches past its bounds.
        PrimitiveBatch::MonochromeSprites { range, .. }
            if scene.monochrome_sprites[range.clone()]
                .iter()
                .all(|sprite| sprite.transformation == TransformationMatrix::unit()) =>
        {
            drawn!(scene.monochrome_sprites, range)
        }
        PrimitiveBatch::SubpixelSprites { range, .. }
            if scene.subpixel_sprites[range.clone()]
                .iter()
                .all(|sprite| sprite.transformation == TransformationMatrix::unit()) =>
        {
            drawn!(scene.subpixel_sprites, range)
        }
        _ => None,
    }
}

/// Writes `data` at `start` of what is staged for upload, with zeros in any gap before it.
fn write_at(staged: &mut Vec<u8>, start: usize, data: &[u8]) {
    let over = staged.len().saturating_sub(start).min(data.len());
    staged.resize(staged.len().max(start), 0);
    let (written, rest) = data.split_at(over);
    staged[start..start + over].copy_from_slice(written);
    staged.extend_from_slice(rest);
}

/// A frame size divided by `shrink` and rounded up, so a blur level covers the whole frame.
fn shrunk(size: (u32, u32), shrink: u32) -> (u32, u32) {
    (size.0.div_ceil(shrink), size.1.div_ceil(shrink))
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

#[cfg(not(target_family = "wasm"))]
fn create_surface(
    instance: &wgpu::Instance,
    raw_window_handle: raw_window_handle::RawWindowHandle,
) -> anyhow::Result<wgpu::Surface<'static>> {
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle already provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle,
            })
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))
    }
}

struct RenderingParameters {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new() -> Self {
        use std::env;

        let gamma = env::var("GPUI_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("GPUI_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("GPUI_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

/// A bounds rectangle as its left, top, right and bottom edges, the way a blur pass reads it.
fn corners_of(bounds: Bounds<ScaledPixels>) -> [f32; 4] {
    [
        bounds.left().0,
        bounds.top().0,
        bounds.right().0,
        bounds.bottom().0,
    ]
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use super::render_fixture::rgba;
    use super::*;
    use gpui::{
        BorderStyle, ColorSpace, ContentMask, Corners, Edges, Hsla, MonochromeSprite, PathCurve,
        PathPaint, PathTile, Point, PolychromeSprite, Quad, Shadow, Size, SubpixelSprite,
        Underline, linear_color_stop, linear_gradient,
    };
    #[cfg(target_os = "linux")]
    use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene};

    #[cfg(target_os = "linux")]
    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[cfg(target_os = "linux")]
    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
            corner_smoothing: 0.0,
            pad: 0,
        }
    }

    /// Channels are compared with a small tolerance so the assertions hold across
    /// drivers without pinning exact rasterizer output.
    #[cfg(target_os = "linux")]
    fn assert_pixel(image: &image::RgbaImage, x: u32, y: u32, expected: [u8; 4]) {
        let actual = image.get_pixel(x, y).0;
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(actual, expected)| actual.abs_diff(expected) <= 3),
            "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
        );
    }

    #[cfg(target_os = "linux")]
    const RED: [u8; 4] = [255, 0, 0, 255];
    #[cfg(target_os = "linux")]
    const BLUE: [u8; 4] = [0, 0, 255, 255];

    #[cfg(all(target_os = "linux", feature = "bench-support"))]
    #[test]
    fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let Some(profiler) = &renderer.gpu_frame_profiler else {
            assert!(renderer.take_gpu_stats().is_err());
            return Ok(());
        };
        let has_timestamps = profiler.timestamps.is_some();
        let has_pass_statistics = profiler.pass_statistics.is_some();

        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        quad_scene.finish();

        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(0.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(16.)));
        builder.close();
        let path = builder.build()?;
        let content_mask = ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                size: gpui::size(gpui::px(32.), gpui::px(32.)),
            },
        };
        let mut path_scene = Scene::default();
        path_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        path_scene.insert_primitive(PaintedPath::new(
            path,
            1.,
            content_mask,
            gpui::blue().into(),
        ));
        path_scene.finish();

        // More frames than one query set holds, to cover adding query sets.
        let frame_count = QueryPool::QUERIES_PER_SET as usize + 3;
        for frame in 0..frame_count {
            let scene = if frame % 2 == 0 {
                &quad_scene
            } else {
                &path_scene
            };
            renderer.render_scene(scene, device_size(32, 32))?;
        }
        renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

        let stats = renderer.take_gpu_stats()?;
        let expected_frames = |supported: bool| if supported { frame_count } else { 0 };
        assert_eq!(stats.frame_times.len(), expected_frames(has_timestamps));
        assert_eq!(
            stats.fragment_shader_invocations.len(),
            expected_frames(has_pass_statistics)
        );
        // Invocations are deterministic, and adding a path draws more fragments.
        for (frame, invocations) in stats.fragment_shader_invocations.iter().enumerate() {
            assert_eq!(invocations, &stats.fragment_shader_invocations[frame % 2]);
        }
        if let [quad_frame, path_frame, ..] = stats.fragment_shader_invocations.as_slice() {
            assert!(path_frame > quad_frame && *quad_frame > 0);
        }

        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_draws_custom_shaders_between_quads() -> anyhow::Result<()> {
        let shader = gpui::Shader::new(gpui::ShaderSource::new(
            "flat",
            "fn shade(input: ShaderInput) -> vec4<f32> { return input.colors[1]; }",
        ))?;
        let bounds = Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 32.0.into(),
                height: 32.0.into(),
            },
        };
        let instance = |shader: gpui::ShaderId| gpui::ShaderQuad {
            order: 0,
            shader,
            opacity: 1.0,
            time: 0.0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::all(16.0.into()),
            scale_factor: 1.0,
            pad: [0; 3],
            params: [0.0; 16],
            colors: [[0.0; 4], [0.0, 0.0, 1.0, 1.0], [0.0; 4], [0.0; 4]],
        };

        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 32.0, gpui::red()));
        scene.insert_primitive(instance(shader.id()));
        scene.insert_primitive(solid_quad(24.0, 0.0, 40.0, 32.0, gpui::red()));
        let mut unknown = instance(gpui::ShaderId(u32::MAX));
        unknown.bounds.origin.x = 40.0.into();
        unknown.content_mask.bounds.origin.x = 40.0.into();
        scene.insert_primitive(unknown);
        scene.finish();

        let image = rgba(renderer.render_scene_to_image(&scene, device_size(64, 32))?);
        assert_pixel(&image, 12, 16, BLUE);
        assert_pixel(&image, 1, 1, RED);
        assert_pixel(&image, 28, 16, RED);
        assert_pixel(&image, 56, 16, RED);
        Ok(())
    }

    /// A scaled layer that holds a custom shader is kept while the shader's time stands still,
    /// drawn again once it moves, and looks the same either way.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_keeps_layers_of_still_shaders() -> anyhow::Result<()> {
        let shader = gpui::Shader::new(gpui::ShaderSource::new(
            "still",
            "fn shade(input: ShaderInput) -> vec4<f32> {
                 return vec4<f32>(input.uv, fract(input.time), 1.0);
             }",
        ))?;
        let area = |x: f32, y: f32, width: f32, height: f32| Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        };
        let frame = area(0., 0., 240., 200.);
        let scene = |time: f32| {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 240., 200., gpui::white()));
            for (bounds, scale) in [
                (area(20., 10., 40., 30.), 3.),
                (area(180., 150., 30., 30.), 1.),
            ] {
                let filter = gpui::Filter {
                    scale,
                    fade_top: 4.,
                    ..Default::default()
                };
                scene.push_filter(bounds, bounds.center(), frame, filter);
                scene.insert_primitive(gpui::ShaderQuad {
                    order: 0,
                    shader: shader.id(),
                    opacity: 1.,
                    time,
                    bounds,
                    content_mask: ContentMask { bounds },
                    corner_radii: Corners::all(ScaledPixels(6.)),
                    scale_factor: 1.,
                    pad: [0; 3],
                    params: [0.; 16],
                    colors: [[0.; 4]; 4],
                });
                scene.pop_filter();
            }
            scene.finish();
            scene
        };
        let size = device_size(240, 200);
        let reused = |renderer: &WgpuHeadlessRenderer| {
            let plans = renderer.core.layer_plans.iter();
            plans
                .filter(|plan| matches!(plan, Plan::Reuse { .. }))
                .count()
        };
        for unlifted in [false, true] {
            let mut renderer = WgpuHeadlessRenderer::new()?;
            renderer.core.unlifted = unlifted;
            for (time, kept) in [(0.2, 0), (0.2, 0), (0.2, 2), (0.6, 0)] {
                let image = renderer.render_scene_to_image(&scene(time), size)?;
                let fresh =
                    WgpuHeadlessRenderer::new()?.render_scene_to_image(&scene(time), size)?;
                assert_eq!(reused(&renderer), kept, "unlifted {unlifted}, time {time}");
                assert!(
                    image == fresh,
                    "unlifted {unlifted}, time {time}: looks the same"
                );
            }
        }
        Ok(())
    }

    /// A custom shader reads its own globals, so a translucent one blends the same in either
    /// alpha mode with a path in the frame moving the renderer's own globals.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_blends_translucent_custom_shaders_in_both_alpha_modes()
    -> anyhow::Result<()> {
        let shader = gpui::Shader::new(gpui::ShaderSource::new(
            "veil",
            "fn shade(input: ShaderInput) -> vec4<f32> { return input.colors[1]; }",
        ))?;
        let bounds = Bounds {
            origin: Point {
                x: 0.0.into(),
                y: 0.0.into(),
            },
            size: Size {
                width: 32.0.into(),
                height: 32.0.into(),
            },
        };
        let mut path = gpui::PathBuilder::fill();
        path.move_to(gpui::point(gpui::px(40.), gpui::px(0.)));
        path.line_to(gpui::point(gpui::px(64.), gpui::px(0.)));
        path.line_to(gpui::point(gpui::px(64.), gpui::px(32.)));
        path.close();
        let path = path.build()?;
        let mask = ContentMask {
            bounds: gpui::Bounds::new(
                gpui::point(gpui::px(0.), gpui::px(0.)),
                gpui::size(gpui::px(64.), gpui::px(32.)),
            ),
        };

        for mut renderer in [
            WgpuHeadlessRenderer::new()?,
            WgpuHeadlessRenderer::new_premultiplied()?,
        ] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 32.0, gpui::blue()));
            scene.insert_primitive(gpui::PaintedPath::new(
                path.clone(),
                1.0,
                mask,
                gpui::red().into(),
            ));
            scene.insert_primitive(gpui::ShaderQuad {
                order: 0,
                shader: shader.id(),
                opacity: 1.0,
                time: 0.0,
                bounds,
                content_mask: ContentMask { bounds },
                corner_radii: Corners::default(),
                scale_factor: 1.0,
                pad: [0; 3],
                params: [0.0; 16],
                colors: [[0.0; 4], [1.0, 1.0, 1.0, 0.5], [0.0; 4], [0.0; 4]],
            });
            scene.finish();

            let image = rgba(renderer.render_scene_to_image(&scene, device_size(64, 32))?);
            assert_pixel(&image, 16, 16, [128, 128, 255, 255]);
            assert_pixel(&image, 60, 4, RED);
        }
        Ok(())
    }

    /// A scene of a white frame with a red square in a layer the composite finishes blurring, at
    /// `red` and translated by `drift`, and a blue one in a layer wide enough for a pyramid, at
    /// `blue`.
    #[cfg(target_os = "linux")]
    fn blurred_squares(red: Point<f32>, drift: Point<f32>, blue: Point<f32>) -> Scene {
        let frame = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: gpui::size(ScaledPixels(96.), ScaledPixels(64.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 96.0, 64.0, gpui::white()));
        for (at, translate, blur, color) in [
            (red, drift, 2.0, gpui::red()),
            (blue, Point::default(), 9.0, gpui::blue()),
        ] {
            let square = Bounds {
                origin: point(ScaledPixels(at.x), ScaledPixels(at.y)),
                size: gpui::size(ScaledPixels(24.), ScaledPixels(24.)),
            };
            let source = square.dilate(ScaledPixels(blur * 3.));
            let filter = gpui::Filter {
                blur,
                translate: point(ScaledPixels(translate.x), ScaledPixels(translate.y)),
                ..Default::default()
            };
            scene.push_filter(source, source.center(), frame, filter);
            scene.insert_primitive(solid_quad(at.x, at.y, 24.0, 24.0, color));
            scene.pop_filter();
        }
        scene.finish();
        scene
    }

    /// A frame that composites blurred layers from the copies earlier frames kept matches the
    /// frame that drew and blurred them, and a layer whose contents moved is drawn again next to
    /// one still reused.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_unchanged_blurred_layers() -> anyhow::Result<()> {
        let size = device_size(96, 64);
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let still = blurred_squares(point(12., 20.), Point::default(), point(52., 20.));
        let drawn = renderer.render_scene_to_image(&still, size)?;
        let kept = renderer.render_scene_to_image(&still, size)?;
        assert_eq!(renderer.core.resources.layer_cache.len(), 2);
        let reused = renderer.render_scene_to_image(&still, size)?;
        assert!(
            kept == drawn,
            "a frame that keeps its layers draws them as before"
        );
        assert!(
            reused == drawn,
            "a frame that reuses its layers draws them as before"
        );

        let moved = blurred_squares(point(12., 20.), Point::default(), point(52., 23.));
        let drawn = renderer.render_scene_to_image(&moved, size)?;
        let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&moved, size)?;
        assert!(
            drawn == fresh,
            "a moved layer is drawn again beside a reused one"
        );
        assert_eq!(renderer.core.resources.layer_cache.len(), 1);
        Ok(())
    }

    /// A blurred layer a clip cuts, whose blur stops at the clip, is drawn the same when a frame
    /// composites it from the copy an earlier frame kept.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_a_blurred_layer_a_clip_cuts() -> anyhow::Result<()> {
        let size = device_size(96, 64);
        let clip = Bounds {
            origin: point(ScaledPixels(8.), ScaledPixels(10.)),
            size: gpui::size(ScaledPixels(40.), ScaledPixels(30.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 96.0, 64.0, gpui::white()));
        let square = Bounds {
            origin: point(ScaledPixels(12.), ScaledPixels(14.)),
            size: gpui::size(ScaledPixels(30.), ScaledPixels(30.)),
        };
        let source = square.dilate(ScaledPixels(18.));
        let filter = gpui::Filter {
            blur: 6.0,
            ..Default::default()
        };
        scene.push_filter(source, source.center(), clip, filter);
        scene.insert_primitive(solid_quad(12.0, 14.0, 30.0, 30.0, gpui::red()));
        scene.pop_filter();
        scene.finish();

        let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&scene, size)?;
        let mut renderer = WgpuHeadlessRenderer::new()?;
        for frame in 0..3 {
            let drawn = renderer.render_scene_to_image(&scene, size)?;
            assert!(
                drawn == fresh,
                "frame {frame} draws the cut blur as a fresh one"
            );
        }
        assert_eq!(renderer.core.resources.layer_cache.len(), 1);
        Ok(())
    }

    /// A layer the composite finishes blurring, moved up or down by whole pixels or translated by
    /// a fraction of one, is composited from the copy kept where it stood, exactly as a renderer
    /// that never saw it draws it.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_blurred_layers_that_rise() -> anyhow::Result<()> {
        let size = device_size(96, 64);
        let blue = point(52., 20.);
        let mut renderer = WgpuHeadlessRenderer::new()?;
        for scene in [
            blurred_squares(point(12., 20.), point(0., 0.4), blue),
            blurred_squares(point(12., 20.), point(0., 0.7), blue),
        ] {
            renderer.render_scene_to_image(&scene, size)?;
        }
        assert_eq!(renderer.core.resources.layer_cache.len(), 2);
        for (red, drift) in [
            (point(12., 20.), point(0., -0.3)),
            (point(12., 23.), point(0., 0.25)),
            (point(12., 17.), point(0., 0.5)),
        ] {
            let scene = blurred_squares(red, drift, blue);
            let reused = renderer.render_scene_to_image(&scene, size)?;
            let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&scene, size)?;
            assert_eq!(renderer.core.resources.layer_cache.len(), 2);
            assert!(
                reused == fresh,
                "a layer at {red:?} translated by {drift:?} is composited from the kept copy as drawn"
            );
        }
        Ok(())
    }

    /// A scene of a white frame with a red square at height `top` in a layer blurred by a
    /// pyramid that halves twice, clipped at `left`.
    #[cfg(target_os = "linux")]
    fn pyramid_square(top: f32, left: f32) -> Scene {
        let clip = Bounds {
            origin: point(ScaledPixels(left), ScaledPixels(0.)),
            size: gpui::size(ScaledPixels(320. - left), ScaledPixels(320.)),
        };
        let square = Bounds {
            origin: point(ScaledPixels(140.), ScaledPixels(top)),
            size: gpui::size(ScaledPixels(40.), ScaledPixels(24.)),
        };
        let source = square.dilate(ScaledPixels(27.));
        let filter = gpui::Filter {
            blur: 9.0,
            ..Default::default()
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 320.0, 320.0, gpui::white()));
        scene.push_filter(source, source.center(), clip, filter);
        scene.insert_primitive(solid_quad(140.0, top, 40.0, 24.0, gpui::red()));
        scene.pop_filter();
        scene.finish();
        scene
    }

    /// A layer blurred by a pyramid is composited from a kept copy once it moves by whole texels
    /// of the pyramid's deepest level, and each place it takes on that grid keeps a copy for a
    /// few frames, exactly as a renderer that never saw it draws it. A clip that stops the blur
    /// at a side changes nothing about that.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_pyramid_blurred_layers_moved_by_whole_texels() -> anyhow::Result<()>
    {
        let size = device_size(320, 320);
        let reused = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .core
                .layer_plans
                .iter()
                .any(|plan| matches!(plan, Plan::Reuse { .. }))
        };
        for left in [0., 150.] {
            let mut renderer = WgpuHeadlessRenderer::new()?;
            // Two places half a texel of the deepest level apart, visited in turn.
            for top in [148., 150., 152., 154.] {
                renderer.render_scene_to_image(&pyramid_square(top, left), size)?;
            }
            assert_eq!(renderer.core.resources.layer_cache.len(), 2);
            for (top, kept) in [(156., true), (162., true), (165., false), (140., true)] {
                let scene = pyramid_square(top, left);
                let drawn = renderer.render_scene_to_image(&scene, size)?;
                let fresh = WgpuHeadlessRenderer::new()?.render_scene_to_image(&scene, size)?;
                assert_eq!(
                    reused(&renderer),
                    kept,
                    "a layer at {top} clipped at {left} reuses a copy only on its grid"
                );
                assert!(
                    drawn == fresh,
                    "a layer at {top} clipped at {left} is drawn as a fresh renderer draws it"
                );
            }
        }
        Ok(())
    }

    /// A scene of coloured squares under a frosted bar along the bottom and a frosted panel at
    /// the left, with a faded layer reaching under the bar, and a square at `far` well away from
    /// both. `inside` moves a square under the bar.
    #[cfg(target_os = "linux")]
    fn frosted(far: Point<f32>, inside: f32, extra: bool) -> Scene {
        let frame = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: gpui::size(ScaledPixels(240.), ScaledPixels(200.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 240.0, 200.0, gpui::white()));
        if extra {
            scene.insert_primitive(solid_quad(230.0, 0.0, 4.0, 4.0, gpui::black()));
        }
        scene.insert_primitive(solid_quad(inside, 172.0, 24.0, 20.0, gpui::red()));
        scene.insert_primitive(solid_quad(4.0, 10.0, 20.0, 60.0, gpui::blue()));
        let source = Bounds {
            origin: point(ScaledPixels(60.), ScaledPixels(110.)),
            size: gpui::size(ScaledPixels(60.), ScaledPixels(80.)),
        };
        let fade = gpui::Filter {
            fade_bottom: 20.,
            ..Default::default()
        };
        scene.push_filter(source, source.center(), frame, fade);
        scene.insert_primitive(solid_quad(64.0, 114.0, 40.0, 70.0, gpui::green()));
        scene.pop_filter();
        scene.insert_primitive(solid_quad(far.x, far.y, 16.0, 16.0, gpui::blue()));
        for (bounds, blur) in [
            (
                Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(0.)),
                    size: gpui::size(ScaledPixels(40.), ScaledPixels(84.)),
                },
                3.,
            ),
            (
                Bounds {
                    origin: point(ScaledPixels(0.), ScaledPixels(168.)),
                    size: gpui::size(ScaledPixels(240.), ScaledPixels(32.)),
                },
                7.,
            ),
        ] {
            scene.insert_primitive(gpui::Backdrop {
                blur,
                opacity: 1.,
                bounds,
                content_mask: ContentMask { bounds: frame },
                saturation: 1.,
                ..Default::default()
            });
            scene.insert_primitive(solid_quad(
                bounds.origin.x.0 + 4.,
                bounds.origin.y.0 + 4.,
                8.,
                8.,
                gpui::black(),
            ));
        }
        scene.finish();
        scene
    }

    /// A frame that asks for coarse backdrops blurs a wide backdrop a level shallower on a hardware
    /// adapter's path, and the glass still looks like the full blur.
    #[cfg(target_os = "linux")]
    #[test]
    fn coarse_backdrops_blur_a_level_shallower_and_look_alike() -> anyhow::Result<()> {
        const SIGMA: f32 = 24.;
        // High-contrast stripes under the glass differ by 7/255 at most, where Sonora's glass
        // over real rows differs by 2/255.
        let size = device_size(240, 200);
        let bar = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(120.)),
            size: gpui::size(ScaledPixels(240.), ScaledPixels(80.)),
        };
        let scene = |coarse: bool| {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0.0, 0.0, 240.0, 200.0, gpui::white()));
            for (index, x) in (0..240).step_by(30).enumerate() {
                let color = match index % 3 {
                    0 => gpui::red(),
                    1 => gpui::blue(),
                    _ => gpui::green(),
                };
                scene.insert_primitive(solid_quad(x as f32, 100.0, 15.0, 100.0, color));
            }
            scene.insert_primitive(gpui::Backdrop {
                blur: SIGMA,
                opacity: 1.,
                bounds: bar,
                content_mask: ContentMask { bounds: bar },
                saturation: 1.,
                ..Default::default()
            });
            scene.coarse_backdrops = coarse;
            scene.finish();
            scene
        };
        let draw = |coarse: bool| -> anyhow::Result<(image::RgbaImage, usize)> {
            let mut renderer =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, false)?;
            let image = rgba(renderer.render_scene_to_image(&scene(coarse), size)?);
            let level = renderer
                .core
                .backdrop_plans
                .first()
                .map_or(0, |plan| plan.level);
            Ok((image, level))
        };
        let (exact, exact_level) = draw(false)?;
        let (coarse, coarse_level) = draw(true)?;
        let shallower = SoftBlur::coarse(SIGMA).context("a wide blur has a coarse form")?;
        assert_eq!(exact_level, 0, "the full blur passes back up to the frame");
        assert_eq!(
            coarse_level, shallower.levels,
            "the coarse blur samples its deepest level"
        );
        let widest = (0..240)
            .flat_map(|x| (124..196).map(move |y| (x, y)))
            .map(|(x, y)| {
                let (a, b) = (exact.get_pixel(x, y).0, coarse.get_pixel(x, y).0);
                a.iter()
                    .zip(b)
                    .map(|(a, b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        assert!(
            widest <= 10,
            "coarse glass differs from the full blur by {widest}/255"
        );
        Ok(())
    }

    /// Every run of a stack samples a deeper level than the one under it, and the levels under a
    /// band that doubles its blur from run to run need no gaussian of their own.
    #[test]
    fn stacked_blurs_sample_ever_deeper_levels() {
        let doubling = StackedBlur::for_sigmas([3.125, 6.25, 12.5, 25.]).unwrap();
        assert_eq!(doubling.runs[..], [(2, 0.), (3, 0.), (4, 0.), (5, 0.)]);
        let veil = StackedBlur::for_sigmas([5., 15.]).unwrap();
        assert!(veil.runs[0].0 < veil.runs[1].0);
        assert_eq!(StackedBlur::for_sigmas([0.5, 1.25]), None);
        assert_eq!(StackedBlur::for_sigmas([12., 1.]), None);
    }

    /// Leaving out what opaque quads cover changes no pixel, beside their smoothed corners, their
    /// edges off the grid and a backdrop that reads what they cover afterwards.
    #[cfg(target_os = "linux")]
    #[test]
    fn hidden_parts_of_quads_leave_no_trace() -> anyhow::Result<()> {
        let size = device_size(400, 300);
        for backdrop in [false, true] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 400., 300., gpui::red()));
            scene.insert_primitive(solid_quad(0., 30., 400., 270., gpui::blue()));
            if backdrop {
                let bounds = solid_quad(0., 100., 400., 60., gpui::red()).bounds;
                scene.insert_primitive(gpui::Backdrop {
                    blur: 6.,
                    opacity: 0.5,
                    bounds,
                    content_mask: ContentMask { bounds },
                    saturation: 1.,
                    ..Default::default()
                });
            }
            let mut page = solid_quad(60.5, 30.25, 339.5, 269.75, gpui::green());
            page.corner_radii = Corners::all(ScaledPixels(18.));
            page.corner_smoothing = 1.;
            scene.insert_primitive(page);
            scene.insert_primitive(solid_quad(0., 40., 60.5, 260., gpui::white().opacity(0.5)));
            scene.finish();
            let mut uncut = WgpuHeadlessRenderer::new()?;
            uncut.core.uncut = true;
            let mut cut = WgpuHeadlessRenderer::new()?;
            let expected = uncut.render_scene_to_image(&scene, size)?;
            let actual = cut.render_scene_to_image(&scene, size)?;
            assert!(!cut.core.covered.is_empty(), "the ground is covered");
            assert!(
                actual == expected,
                "backdrop {backdrop}: a hidden part showed"
            );
        }
        Ok(())
    }

    /// Runs of backdrops stacked into a band that blurs ever more look as they do when each run
    /// blurs the frame on its own.
    #[cfg(target_os = "linux")]
    #[test]
    fn stacked_backdrops_look_like_runs_blurred_apart() -> anyhow::Result<()> {
        const STRIPS: usize = 40;
        let size = device_size(480, 400);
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
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 480., 400., gpui::white()));
            for (index, x) in (0..480).step_by(30).enumerate() {
                let color = [gpui::red(), gpui::blue(), gpui::green()][index % 3];
                scene.insert_primitive(solid_quad(x as f32, 60., 15., 280., color));
                scene.insert_primitive(solid_quad(x as f32, 100., 26., 4., gpui::black()));
            }
            for (run, sigma) in sigmas.iter().enumerate() {
                for strip in 0..STRIPS {
                    let bounds = Bounds {
                        origin: point(ScaledPixels(0.), ScaledPixels(40. + 5. * strip as f32)),
                        size: gpui::size(ScaledPixels(480.), ScaledPixels(5.)),
                    };
                    let across = 1. - (strip as f32 + 0.5) / STRIPS as f32;
                    let opacity = strength(run, across);
                    if opacity > 0. {
                        scene.insert_primitive(gpui::Backdrop {
                            blur: *sigma,
                            opacity,
                            bounds,
                            content_mask: ContentMask { bounds },
                            saturation: 1.,
                            ..Default::default()
                        });
                    }
                }
            }
            scene.finish();
            let draw = |unstacked: bool| -> anyhow::Result<image::RgbaImage> {
                let mut renderer =
                    WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, false)?;
                renderer.core.unstacked = unstacked;
                Ok(rgba(renderer.render_scene_to_image(&scene, size)?))
            };
            let (apart, stacked) = (draw(true)?, draw(false)?);
            let (mut widest, mut total) = (0, 0_u64);
            for (a, b) in apart.pixels().zip(stacked.pixels()) {
                for (a, b) in a.0.iter().zip(b.0) {
                    widest = widest.max(a.abs_diff(b));
                    total += u64::from(a.abs_diff(b));
                }
            }
            println!(
                "stacked {sigmas:?}: at most {widest}/255 apart, {:.3} on average",
                total as f64 / (480. * 400. * 4.)
            );
            if let Ok(folder) = std::env::var("STACK_SHOTS") {
                apart.save(format!("{folder}/apart-{}.png", sigmas.len()))?;
                stacked.save(format!("{folder}/stacked-{}.png", sigmas.len()))?;
            }
            assert!(apart != stacked, "the stack was blurred run by run");
            // Stripes of full contrast right at the sharp edge of the band are the worst case.
            assert!(widest <= 20, "stacked runs differ by {widest}/255");

            // A still band is kept from its levels, so nothing moves as it comes to rest.
            let mut renderer =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, false)?;
            for frame in 0..4 {
                let image = rgba(renderer.render_scene_to_image(&scene, size)?);
                assert!(
                    image == stacked,
                    "frame {frame}: a kept stack looks the same"
                );
            }
            assert_eq!(renderer.core.resources.backdrop_cache.len(), sigmas.len());
        }
        Ok(())
    }

    /// A run is left out where a run over it is whole, but not under rounded corners or an edge
    /// off the grid, which let it through.
    #[test]
    fn runs_show_only_beside_the_whole_ones_over_them() {
        let strip = |index: usize, opacity: f32| {
            let bounds = Bounds {
                origin: point(ScaledPixels(0.), ScaledPixels(10. * index as f32)),
                size: gpui::size(ScaledPixels(100.), ScaledPixels(10.)),
            };
            Backdrop {
                opacity,
                bounds,
                content_mask: ContentMask { bounds },
                ..Default::default()
            }
        };
        let light = [1., 1., 1., 0.5].into_iter().enumerate();
        let full = [1., 1., 0.5].into_iter().enumerate();
        let mut backdrops: Vec<_> = light
            .chain(full)
            .map(|(index, opacity)| strip(index, opacity))
            .collect();
        let shown = |backdrops: &[Backdrop]| {
            let mut runs = shown_runs(backdrops, &[0..4, 4..7]);
            assert_eq!(runs.pop().unwrap()[..], [4..7]);
            runs.pop().unwrap().to_vec()
        };
        assert_eq!(shown(&backdrops), [2..4]);
        backdrops[4].corner_radii = Corners::all(ScaledPixels(4.));
        assert_eq!(shown(&backdrops), [0..1, 2..4]);
        backdrops[4].corner_radii = Corners::default();
        backdrops[5].bounds.size.height = ScaledPixels(9.5);
        assert_eq!(shown(&backdrops), [1..4]);
    }

    /// A scrollbar's thumb that touches only the lightest strips of a band is drawn between its
    /// runs, and the band is still blurred as one stack with the thumb whole on top of it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_quad_beside_the_upper_runs_leaves_a_stack_whole() -> anyhow::Result<()> {
        let area = |x: f32, y: f32, width: f32, height: f32| Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        };
        // One is beside every run but the lightest, the other lies over all of them.
        for thumb in [100., 40.] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 240., 200., gpui::white()));
            scene.insert_primitive(solid_quad(0., 0., 120., 200., gpui::blue()));
            for (height, blur) in [(120., 3.125), (80., 6.25), (60., 12.5)] {
                let bounds = area(0., 0., 240., height);
                scene.insert_primitive(gpui::Backdrop {
                    blur,
                    opacity: 1.,
                    bounds,
                    content_mask: ContentMask { bounds },
                    saturation: 1.,
                    ..Default::default()
                });
            }
            scene.insert_primitive(solid_quad(220., thumb, 8., 60., gpui::red()));
            scene.finish();
            let mut renderer =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, false)?;
            let image = rgba(renderer.render_scene_to_image(&scene, device_size(240, 200))?);
            let batches: Vec<_> = scene.batches().collect();
            let run = |batch: &PrimitiveBatch| matches!(batch, PrimitiveBatch::Backdrops(_));
            let first = batches.iter().position(run).context("the band is there")?;
            let stack = renderer.core.stack_at(&scene, &batches, first);
            let runs = stack.map_or(0, |stack| stack.runs.len());
            assert_eq!(runs, 3, "the thumb at {thumb} split the stack");
            for y in [thumb as u32 + 1, thumb as u32 + 58] {
                assert_pixel(&image, 224, y, RED);
            }
        }
        Ok(())
    }

    /// Targets that hold only the part of the frame their filters need draw what targets of the
    /// whole frame draw, for layers that are lifted, drawn in place or scaled, and for backdrops
    /// blurred alone, coarsely and in a stack.
    #[cfg(target_os = "linux")]
    #[test]
    fn small_targets_draw_what_whole_ones_do() -> anyhow::Result<()> {
        let veiled = |coarse: bool, scale: f32| {
            let mut scene = Scene::default();
            let area = |x: f32, y: f32, width: f32, height: f32| Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
            };
            let frame = area(0., 0., 520., 400.);
            scene.insert_primitive(solid_quad(0., 0., 520., 400., gpui::white()));
            for x in (0..520).step_by(40) {
                scene.insert_primitive(solid_quad(x as f32, 30., 17., 360., gpui::blue()));
            }
            let layer = area(301., 211., 120., 90.);
            let filter = gpui::Filter {
                scale,
                blur: 2.,
                ..Default::default()
            };
            scene.push_filter(layer, layer.center(), frame, filter);
            scene.insert_primitive(solid_quad(311., 221., 60., 50., gpui::red()));
            scene.pop_filter();
            for (bounds, blur, opacity) in [
                (area(200., 100., 260., 120.), 5., 1.),
                (area(230., 110., 200., 60.), 15., 0.9),
                (area(20., 300., 90., 70.), 24., 1.),
                (area(20.5, 240., 90., 40.), 24., 1.),
                (area(130., 300., 90., 70.), 3., 1.),
            ] {
                scene.insert_primitive(gpui::Backdrop {
                    blur,
                    opacity,
                    bounds,
                    content_mask: ContentMask { bounds },
                    saturation: 1.2,
                    ..Default::default()
                });
            }
            scene.coarse_backdrops = coarse;
            scene.finish();
            scene
        };
        // Without a ground the layers are the first thing drawn, in the frame or, when `nested`, in
        // the target of a layer around them.
        let edged = |scale: f32, ground: bool, nested: bool| {
            let mut scene = Scene::default();
            let area = |x: f32, y: f32, width: f32, height: f32| Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(y)),
                size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
            };
            if ground {
                scene.insert_primitive(solid_quad(0., 0., 520., 400., gpui::white()));
            }
            let frame = area(0., 0., 520., 400.);
            if nested {
                let filter = gpui::Filter {
                    opacity: 0.8,
                    ..Default::default()
                };
                scene.push_filter(frame, frame.center(), frame, filter);
            }
            let faded = gpui::Filter {
                scale,
                opacity: 0.7,
                fade_top: 23.5,
                fade_bottom: 11.,
                fade_right: 40.,
                ..Default::default()
            };
            let rounded = gpui::Filter {
                scale,
                opacity: 0.9,
                clip: area(300., 40., 150., 120.),
                corners: gpui::Corners::all(ScaledPixels(30.)),
                ..Default::default()
            };
            let dimmed = gpui::Filter {
                scale,
                opacity: 0.35,
                ..Default::default()
            };
            for (bounds, clip, filter) in [
                (area(20., 30., 200., 220.), area(0., 0., 520., 400.), faded),
                (
                    area(300., 40., 150., 120.),
                    area(0., 0., 520., 400.),
                    rounded,
                ),
                (
                    area(240., 200., 400., 300.),
                    area(250.4, 190.3, 201.3, 150.9),
                    dimmed,
                ),
            ] {
                scene.push_filter(bounds, bounds.center(), clip, filter);
                for x in (0..520).step_by(24) {
                    scene.insert_primitive(solid_quad(x as f32, 0., 13., 400., gpui::blue()));
                    scene.insert_primitive(solid_quad(0., x as f32, 520., 5., gpui::red()));
                }
                scene.pop_filter();
            }
            if nested {
                scene.pop_filter();
            }
            scene.finish();
            scene
        };
        let size = device_size(520, 400);
        let scenes = [
            edged(1., true, false),
            edged(0.9, true, false),
            edged(1., false, false),
            edged(1., false, true),
            edged(2.5, false, false),
            edged(0.6, true, true),
            liftable(),
            veiled(false, 1.),
            veiled(false, 1.3),
            veiled(true, 0.8),
            frosted(point(200., 8.), 48., false),
        ];
        for software in [false, true] {
            for unlifted in [false, true] {
                let renderer = || {
                    WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)
                };
                let (mut whole, mut small) = (renderer()?, renderer()?);
                whole.core.whole = true;
                whole.core.unlifted = true;
                small.core.unlifted = unlifted;
                for (index, scene) in scenes.iter().enumerate() {
                    // The third time a scene is drawn, its layers and backdrops are kept ones.
                    for frame in 0..3 {
                        let expected = rgba(whole.render_scene_to_image(scene, size)?);
                        let actual = rgba(small.render_scene_to_image(scene, size)?);
                        let apart = expected.iter().zip(actual.iter());
                        let widest = apart.map(|(a, b)| a.abs_diff(*b)).max();
                        assert!(
                            widest == Some(0),
                            "software {software}, unlifted {unlifted}, scene {index}, \
                             frame {frame}: {widest:?}/255 apart"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// An image drawn scaled at a fractional offset keeps its edge, where the linear sampler
    /// would otherwise blend in the image the atlas packed next to it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_moving_image_never_samples_its_neighbour() -> anyhow::Result<()> {
        use gpui::{AtlasKey, AtlasTile, ImageId, RenderImageParams};
        use std::borrow::Cow;

        const SIDE: i32 = 16;
        let mut renderer = WgpuHeadlessRenderer::with_alpha_mode(wgpu::CompositeAlphaMode::Opaque)?;
        let atlas = renderer.sprite_atlas();
        let insert = |id: usize, texel: u8| -> anyhow::Result<AtlasTile> {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(id),
                frame_index: 0,
            });
            let bytes = vec![texel; (SIDE * SIDE * 4) as usize];
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((device_size(SIDE, SIDE), Cow::Owned(bytes.clone()))))
                })?
                .context("the image gets a tile")
        };
        // The atlas packs the white image first, so the black one lies right beside it.
        insert(1, 0xff)?;
        let black = insert(2, 0x00)?;

        let bounds = Bounds {
            origin: point(ScaledPixels(10.4), ScaledPixels(10.6)),
            size: gpui::size(ScaledPixels(40.), ScaledPixels(40.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 64.0, 64.0, gpui::black()));
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            corner_smoothing: 0.,
            tile: black,
            grayscale: false.into(),
            opacity: 1.,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::default(),
        });
        scene.finish();
        let image = rgba(renderer.render_scene_to_image(&scene, device_size(64, 64))?);

        let brightest = image
            .pixels()
            .map(|pixel| pixel.0[..3].iter().copied().max().unwrap_or(0))
            .max()
            .unwrap_or(0);
        assert!(
            brightest <= 2,
            "the black image's edge picked up {brightest}/255 from its neighbour"
        );
        Ok(())
    }

    /// Backdrops over content that did not change sample the blur an earlier frame kept, and
    /// match a renderer that blurs it, on the software adapter's blur and the pyramid alike. A
    /// change elsewhere keeps the kept blurs, and a change under a backdrop blurs again.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_backdrop_blurs() -> anyhow::Result<()> {
        let size = device_size(240, 200);
        for software in [false, true] {
            let fresh = |scene: &Scene| -> anyhow::Result<gpui::BgraImage> {
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?
                    .render_scene_to_image(scene, size)
            };
            let mut renderer =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
            let still = frosted(point(200., 8.), 48., false);
            let drawn = renderer.render_scene_to_image(&still, size)?;
            let kept = renderer.render_scene_to_image(&still, size)?;
            assert_eq!(renderer.core.resources.backdrop_cache.len(), 2);
            let reused = renderer.render_scene_to_image(&still, size)?;
            assert!(
                renderer
                    .core
                    .backdrop_plans
                    .iter()
                    .all(|planned| matches!(planned.plan, backdrop_cache::Plan::Draw)),
                "the plans of a frame are used up as it draws"
            );
            assert!(drawn == fresh(&still)?, "software {software}: drawn");
            assert!(kept == drawn, "software {software}: kept");
            assert!(reused == drawn, "software {software}: reused");

            let elsewhere = frosted(point(204., 10.), 48., true);
            let reused = renderer.render_scene_to_image(&elsewhere, size)?;
            assert_eq!(renderer.core.resources.backdrop_cache.len(), 2);
            assert!(
                reused == fresh(&elsewhere)?,
                "software {software}: a change away from the backdrops keeps their blurs"
            );

            let under = frosted(point(204., 10.), 52., true);
            let drawn = renderer.render_scene_to_image(&under, size)?;
            assert_eq!(
                renderer.core.resources.backdrop_cache.len(),
                1,
                "software {software}: only the panel away from the change keeps its blur"
            );
            assert!(
                drawn == fresh(&under)?,
                "software {software}: a change under the bar blurs it again"
            );
        }
        Ok(())
    }

    /// A scene of layers that can be lifted: faded and narrowly blurred layers side by side,
    /// siblings that merge, a translated blur, and a faded layer holding a blurred and a faded
    /// one, with a wide blur that is never lifted beside them.
    #[cfg(target_os = "linux")]
    fn liftable() -> Scene {
        let frame = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: gpui::size(ScaledPixels(520.), ScaledPixels(200.)),
        };
        let square = |x: f32, y: f32| Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(20.), ScaledPixels(20.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 520.0, 200.0, gpui::white()));
        let layer = |scene: &mut Scene, at: Bounds<ScaledPixels>, filter: gpui::Filter, color| {
            let source = at.dilate(ScaledPixels(filter.blur * 3. + 1.));
            scene.push_filter(source, source.center(), frame, filter);
            scene.insert_primitive(solid_quad(
                at.origin.x.0,
                at.origin.y.0,
                at.size.width.0,
                at.size.height.0,
                color,
            ));
            scene.pop_filter();
        };
        let blur = |blur: f32| gpui::Filter {
            blur,
            ..Default::default()
        };
        let fade = gpui::Filter {
            fade_top: 6.,
            fade_right: 5.,
            ..Default::default()
        };
        layer(&mut scene, square(8., 8.), fade, gpui::red());
        layer(&mut scene, square(70., 8.), blur(2.), gpui::blue());
        layer(&mut scene, square(140., 8.), blur(1.5), gpui::green());
        layer(&mut scene, square(175., 8.), blur(1.5), gpui::red());
        layer(
            &mut scene,
            square(250., 8.),
            gpui::Filter {
                blur: 2.5,
                translate: point(ScaledPixels(0.), ScaledPixels(0.4)),
                ..Default::default()
            },
            gpui::black(),
        );
        layer(&mut scene, square(440., 8.), blur(9.), gpui::blue());
        let outer = Bounds {
            origin: point(ScaledPixels(10.), ScaledPixels(90.)),
            size: gpui::size(ScaledPixels(140.), ScaledPixels(100.)),
        };
        scene.push_filter(outer, outer.center(), frame, fade);
        scene.insert_primitive(solid_quad(12.0, 92.0, 100.0, 10.0, gpui::green()));
        layer(&mut scene, square(20., 110.), blur(3.), gpui::red());
        layer(&mut scene, square(100., 110.), fade, gpui::blue());
        layer(&mut scene, square(106., 116.), blur(2.), gpui::black());
        scene.insert_primitive(solid_quad(90.0, 150.0, 20.0, 20.0, gpui::red()));
        scene.pop_filter();
        scene.finish();
        scene
    }

    /// Layers drawn ahead of the frame's passes into the lift target composite exactly as layers
    /// drawn in place, both the first time and once the layer cache keeps them.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_lifts_layers_exactly() -> anyhow::Result<()> {
        let size = device_size(520, 200);
        let scene = liftable();
        for software in [false, true] {
            let mut drawn =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
            drawn.core.unlifted = true;
            let mut lifted =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
            for frame in 0..3 {
                let expected = drawn.render_scene_to_image(&scene, size)?;
                let actual = lifted.render_scene_to_image(&scene, size)?;
                // Once the layer cache keeps the blurred groups, only the plain ones are lifted.
                // The blur over the faded square in the second row goes into the second slot.
                let count = lifted.core.lifts.iter().flatten().count();
                let second = lifted
                    .core
                    .lifts
                    .iter()
                    .flatten()
                    .filter(|(_, slot, _)| *slot == 1);
                assert!(
                    frame > 0 || (count == 8 && second.count() == 1),
                    "software {software}: the leaf layers are lifted, {count} of them"
                );
                assert!(
                    actual == expected,
                    "software {software}, frame {frame}: lifted layers draw as drawn ones"
                );
            }
        }
        Ok(())
    }

    /// Wide blurs lifted together each stop at their own reach, so one a clip cuts and one it
    /// does not draw as they do in place.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_lifts_blurs_a_clip_cuts() -> anyhow::Result<()> {
        let size = device_size(360, 120);
        let frame = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: gpui::size(ScaledPixels(360.), ScaledPixels(120.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 360.0, 120.0, gpui::white()));
        // Two wide blurs, one cut, and a narrow one cut, which cannot fold its pass down.
        for (x, cut, blur) in [(30.0, true, 12.0), (150.0, false, 12.0), (290.0, true, 2.0)] {
            let square = Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(40.)),
                size: gpui::size(ScaledPixels(40.), ScaledPixels(40.)),
            };
            let source = square.dilate(ScaledPixels(blur * 3.));
            let mask = match cut {
                true => square.dilate(ScaledPixels(blur / 2.)),
                false => frame,
            };
            let filter = gpui::Filter {
                blur,
                ..Default::default()
            };
            scene.push_filter(source, source.center(), mask, filter);
            scene.insert_primitive(solid_quad(x, 40.0, 40.0, 40.0, gpui::blue()));
            scene.pop_filter();
        }
        scene.finish();
        for software in [false, true] {
            let mut drawn =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
            drawn.core.unlifted = true;
            let mut lifted =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
            let expected = drawn.render_scene_to_image(&scene, size)?;
            let actual = lifted.render_scene_to_image(&scene, size)?;
            assert_eq!(lifted.core.lifts.iter().flatten().count(), 3);
            assert!(
                actual == expected,
                "software {software}: lifted blurs stop where drawn ones do"
            );
        }
        Ok(())
    }

    /// Wide blurs of different depths share their passes over the blur levels and still draw as
    /// each does alone.
    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_lifts_blurs_of_every_depth() -> anyhow::Result<()> {
        let size = device_size(1600, 400);
        let frame = Bounds {
            origin: point(ScaledPixels(0.), ScaledPixels(0.)),
            size: gpui::size(ScaledPixels(1600.), ScaledPixels(400.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0.0, 0.0, 1600.0, 400.0, gpui::white()));
        for (x, blur) in [(80.0, 5.0), (400.0, 10.0), (1000.0, 17.0)] {
            let square = Bounds {
                origin: point(ScaledPixels(x), ScaledPixels(180.)),
                size: gpui::size(ScaledPixels(40.), ScaledPixels(40.)),
            };
            let source = square.dilate(ScaledPixels(blur * 3.));
            let filter = gpui::Filter {
                blur,
                ..Default::default()
            };
            scene.push_filter(source, source.center(), frame, filter);
            scene.insert_primitive(solid_quad(x, 180.0, 40.0, 40.0, gpui::blue()));
            scene.pop_filter();
        }
        scene.finish();
        for software in [false, true] {
            let mut drawn =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
            drawn.core.unlifted = true;
            let mut lifted =
                WgpuHeadlessRenderer::with_software(wgpu::CompositeAlphaMode::Opaque, software)?;
            let expected = drawn.render_scene_to_image(&scene, size)?;
            let actual = lifted.render_scene_to_image(&scene, size)?;
            let mut depths: Vec<usize> = lifted
                .core
                .lifts
                .iter()
                .flatten()
                .filter_map(|(lift, slot, _)| match lift {
                    Lift::Pyramid(pyramid) if *slot == 0 => Some(pyramid.levels),
                    _ => None,
                })
                .collect();
            depths.sort_unstable();
            depths.dedup();
            assert!(
                depths.len() > 1,
                "software {software}: blurs of different depths share a slot, {depths:?}"
            );
            assert!(
                actual == expected,
                "software {software}: lifted blurs draw as drawn ones"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let target_texture = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .render_target
                .as_ref()
                .map(|target| target.texture.clone())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_texture(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_texture(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_texture(&renderer), first);
        Ok(())
    }

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn custom_shader_webgl_transport_is_valid_wgsl() {
        let source = format!(
            "{}\n{}\nfn shade(input: ShaderInput) -> vec4<f32> {{ return input.colors[0]; }}",
            gpui::SHADER_PRELUDE,
            CUSTOM_SHADER_WEBGL_TRANSPORT,
        );
        assert!(!source.contains("var<storage"));
        validate_wgsl(&source, naga::valid::Capabilities::empty());
        assert_eq!(std::mem::size_of::<gpui::ShaderQuad>(), 13 * 16);
    }

    #[test]
    fn subpixel_storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(
            SUBPIXEL_STORAGE_BUFFER_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn subpixel_webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!SUBPIXEL_WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(
            SUBPIXEL_WEBGL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 42 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 36 * 4);
        assert_eq!(std::mem::size_of::<PathTile>(), 14 * 4);
        assert_eq!(std::mem::size_of::<PathCurve>(), 10 * 4);
        assert_eq!(std::mem::size_of::<PathPaint>(), 28 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
        assert_eq!(std::mem::size_of::<MaskParams>(), 32 * 4);
        assert_eq!(std::mem::align_of::<MaskParams>(), 8);
        assert_eq!(std::mem::offset_of!(MaskParams, source_bounds), 0);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_bounds), 16);
        assert_eq!(std::mem::offset_of!(MaskParams, transform_origin), 32);
        assert_eq!(std::mem::offset_of!(MaskParams, translation), 40);
        assert_eq!(std::mem::offset_of!(MaskParams, scale), 48);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_top), 52);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_bottom), 56);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_left), 60);
        assert_eq!(std::mem::offset_of!(MaskParams, fade_right), 64);
        assert_eq!(std::mem::offset_of!(MaskParams, pad), 68);
        assert_eq!(std::mem::offset_of!(MaskParams, clip), 72);
        assert_eq!(std::mem::offset_of!(MaskParams, corners), 88);
        assert_eq!(std::mem::offset_of!(MaskParams, corner_smoothing), 104);
        assert_eq!(std::mem::offset_of!(MaskParams, dim), 108);
        assert_eq!(std::mem::offset_of!(MaskParams, texture_origin), 112);
        assert_eq!(std::mem::offset_of!(MaskParams, texture_size), 120);
    }

    #[test]
    fn webgl_quad_layout_matches_fixed_decoder() {
        let quad = Quad {
            order: 41,
            border_style: BorderStyle::Dashed,
            bounds: Bounds {
                origin: Point {
                    x: 1.0.into(),
                    y: 2.0.into(),
                },
                size: Size {
                    width: 3.0.into(),
                    height: 4.0.into(),
                },
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point {
                        x: 5.0.into(),
                        y: 6.0.into(),
                    },
                    size: Size {
                        width: 7.0.into(),
                        height: 8.0.into(),
                    },
                },
            },
            background: linear_gradient(
                11.0,
                linear_color_stop(
                    Hsla {
                        h: 12.0,
                        s: 13.0,
                        l: 14.0,
                        a: 15.0,
                    },
                    16.0,
                ),
                linear_color_stop(
                    Hsla {
                        h: 17.0,
                        s: 18.0,
                        l: 19.0,
                        a: 20.0,
                    },
                    21.0,
                ),
            )
            .color_space(ColorSpace::Oklab),
            border_color: Hsla {
                h: 22.0,
                s: 23.0,
                l: 24.0,
                a: 25.0,
            },
            corner_radii: Corners {
                top_left: 26.0.into(),
                top_right: 27.0.into(),
                bottom_right: 28.0.into(),
                bottom_left: 29.0.into(),
            },
            border_widths: Edges {
                top: 30.0.into(),
                right: 31.0.into(),
                bottom: 32.0.into(),
                left: 33.0.into(),
            },
            corner_smoothing: 34.0,
            pad: 0,
        };

        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        assert_eq!(
            words,
            &[
                41,
                1,
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                7.0_f32.to_bits(),
                8.0_f32.to_bits(),
                1,
                1,
                0,
                0,
                0,
                0,
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                14.0_f32.to_bits(),
                15.0_f32.to_bits(),
                16.0_f32.to_bits(),
                17.0_f32.to_bits(),
                18.0_f32.to_bits(),
                19.0_f32.to_bits(),
                20.0_f32.to_bits(),
                21.0_f32.to_bits(),
                0,
                22.0_f32.to_bits(),
                23.0_f32.to_bits(),
                24.0_f32.to_bits(),
                25.0_f32.to_bits(),
                26.0_f32.to_bits(),
                27.0_f32.to_bits(),
                28.0_f32.to_bits(),
                29.0_f32.to_bits(),
                30.0_f32.to_bits(),
                31.0_f32.to_bits(),
                32.0_f32.to_bits(),
                33.0_f32.to_bits(),
                34.0_f32.to_bits(),
                0,
            ]
        );
    }

    #[test]
    fn surface_formats_prefer_8_bit_non_srgb_formats() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm};

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm], true);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Rgba8Unorm,
                view: Rgba8Unorm,
            })
        );
        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm], true);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Rgb10a2Unorm,
                view: Rgb10a2Unorm,
            })
        );
        let chosen = SurfaceFormats::choose(&[Bgra8Unorm], false);
        assert_eq!(chosen.map(SurfaceFormats::view_formats), Some(Vec::new()));
        assert_eq!(SurfaceFormats::choose(&[], true), None);
    }

    #[test]
    fn surface_formats_draw_to_srgb_only_surfaces_through_a_non_srgb_view() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba8UnormSrgb};

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgba8UnormSrgb], true);
        let expected = SurfaceFormats {
            texture: Bgra8UnormSrgb,
            view: Bgra8Unorm,
        };
        assert_eq!(chosen, Some(expected));

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: expected.texture,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 1,
            height: 1,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: expected.view_formats(),
        };
        assert_eq!(SurfaceFormats::of(&config), expected);

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb], false);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Bgra8UnormSrgb,
                view: Bgra8UnormSrgb,
            })
        );
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "../../gpui/src/backdrop_test_fixture.rs"]
mod render_fixture;

#[cfg(all(test, target_os = "linux"))]
#[test]
fn render_fixture_cases() -> anyhow::Result<()> {
    use gpui::PlatformHeadlessRenderer as _;
    // A software adapter blurs wide backdrops and shows a mirrored frame its own way, so each
    // case runs both ways whichever adapter the tests get.
    for (alpha_mode, suffix) in [
        (wgpu::CompositeAlphaMode::Opaque, ""),
        (wgpu::CompositeAlphaMode::PreMultiplied, ".premultiplied"),
    ] {
        for (software, variant) in [(false, ""), (true, ".software")] {
            let mut renderer = crate::WgpuHeadlessRenderer::with_software(alpha_mode, software)?;
            // llvmpipe blends into an 8-bit target one rounded product at a time, so even a
            // single dual-source mix leaves a veil over a light page a level off in places.
            let adapter = renderer.context.adapter.get_info();
            let known_failures: &[&str] = match adapter.name.contains("llvmpipe") {
                true => &["flat_veil_light"],
                false => &[],
            };
            render_fixture::run(
                &format!("{suffix}{variant}"),
                known_failures,
                |scene, size| renderer.render_scene_to_image(scene, size),
            )?;
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn collapsed_inset_shadow_hole_fills_element() -> anyhow::Result<()> {
    use gpui::{
        Bounds, ContentMask, Corners, DevicePixels, Hsla, PlatformHeadlessRenderer as _,
        ScaledPixels, Scene, Shadow, Size, point, size,
    };

    let mut renderer = crate::WgpuHeadlessRenderer::new()?;
    let viewport = Size::new(DevicePixels(64), DevicePixels(64));
    let full = Bounds::new(
        point(ScaledPixels(0.0), ScaledPixels(0.0)),
        size(ScaledPixels(64.0), ScaledPixels(64.0)),
    );
    let element = Bounds::new(
        point(ScaledPixels(8.0), ScaledPixels(8.0)),
        size(ScaledPixels(48.0), ScaledPixels(48.0)),
    );
    let collapsed_hole = Bounds::new(
        point(ScaledPixels(32.5), ScaledPixels(32.5)),
        size(ScaledPixels(0.0), ScaledPixels(0.0)),
    );
    for blur_radius in [8.0, 0.0] {
        let mut scene = Scene::default();
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(blur_radius),
            bounds: element,
            content_mask: ContentMask { bounds: full },
            corner_radii: Corners::default(),
            color: Hsla {
                h: 0.0,
                s: 1.0,
                l: 0.5,
                a: 1.0,
            },
            shape_bounds: collapsed_hole,
            shape_corner_radii: Corners::default(),
            inset: true.into(),
            element_corner_smoothing: 0.0,
            element_bounds: element,
            element_corner_radii: Corners::default(),
        });
        scene.finish();
        let image = render_fixture::rgba(renderer.render_scene_to_image(&scene, viewport)?);
        for (x, y) in [(32, 32), (20, 20), (44, 44)] {
            let pixel = image.get_pixel(x, y).0;
            assert_eq!(
                pixel,
                [255, 0, 0, 255],
                "collapsed inset shadow (blur={blur_radius}) at ({x},{y}) must fill element"
            );
        }
    }
    Ok(())
}
