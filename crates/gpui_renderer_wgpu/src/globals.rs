//! The uniforms every pipeline of the renderer reads, one set for each part of the frame a pass
//! draws or samples.

use bytemuck::{Pod, Zeroable};
use std::num::NonZeroU64;

/// How many sets of globals the buffer starts with room for.
const INITIAL_SLOTS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct GlobalParams {
    pub(crate) viewport_size: [f32; 2],
    pub(crate) path_paint_base: u32,
    pub(crate) path_curve_base: u32,
    pub(crate) depth_scale: f32,
    pub(crate) quad_count: u32,
    pub(crate) premultiplied_alpha: u32,
    /// How many times smaller than the frame the sampled texture is.
    pub(crate) source_shrink: f32,
    /// The texel of the frame the target's first texel holds.
    pub(crate) origin: [f32; 2],
    /// The texel of the frame the sampled texture's first texel holds, in its own texels.
    pub(crate) source_origin: [f32; 2],
}

/// The globals a custom shader's prelude reads, as its `GpuiShaderGlobals` declares them. They
/// live apart from [`GlobalParams`], so a change to the renderer's own globals cannot shift what
/// a custom shader reads.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct ShaderGlobals {
    pub(crate) viewport_size: [f32; 2],
    pub(crate) premultiplied_alpha: u32,
    /// The left and top of [`GlobalParams::origin`], sixteen signed bits each from the lowest.
    pub(crate) origin: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct GammaParams {
    pub(crate) gamma_ratios: [f32; 4],
    pub(crate) grayscale_enhanced_contrast: f32,
    pub(crate) subpixel_enhanced_contrast: f32,
    pub(crate) is_bgr: u32,
    pub(crate) _pad: u32,
}

/// Which part of the frame a draw writes and which part the texture it samples holds. Origins
/// are in texels of the texture they belong to.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Window {
    pub(crate) origin: [i32; 2],
    pub(crate) source_origin: [i32; 2],
    /// How many times the frame is halved in the sampled texture.
    pub(crate) source_level: usize,
}

/// The bind groups that hold one [`Window`]'s globals.
#[derive(Clone)]
pub(crate) struct Globals {
    /// For the renderer's own pipelines.
    pub(crate) renderer: wgpu::BindGroup,
    /// For custom shaders.
    pub(crate) shader: wgpu::BindGroup,
}

/// The globals of the frame being recorded, one slot of a uniform buffer for each window its
/// draws ask for. The slots go up in one write, and only when they changed since the last frame.
pub(crate) struct FrameGlobals {
    layout: wgpu::BindGroupLayout,
    shader_layout: wgpu::BindGroupLayout,
    buffer: wgpu::Buffer,
    alignment: u64,
    params: GlobalParams,
    shader: ShaderGlobals,
    windows: Vec<Window>,
    /// The bind groups of each slot, made the first time a frame uses it.
    slots: Vec<Option<Globals>>,
    staged: Vec<u8>,
    uploaded: Vec<u8>,
}

impl FrameGlobals {
    pub(crate) fn new(
        device: &wgpu::Device,
        layout: wgpu::BindGroupLayout,
        shader_layout: wgpu::BindGroupLayout,
    ) -> Self {
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment);
        Self {
            layout,
            shader_layout,
            buffer: Self::create_buffer(device, alignment, INITIAL_SLOTS),
            alignment,
            params: GlobalParams::default(),
            shader: ShaderGlobals::default(),
            windows: Vec::new(),
            slots: vec![None; INITIAL_SLOTS],
            staged: Vec::new(),
            uploaded: Vec::new(),
        }
    }

    fn create_buffer(device: &wgpu::Device, alignment: u64, slots: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: Self::slot_offset(alignment, slots),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Where the custom shader globals of a slot start within it.
    fn shader_offset(alignment: u64) -> u64 {
        (size_of::<GlobalParams>() as u64).next_multiple_of(alignment)
    }

    /// Where a slot starts. The gamma parameters every slot shares come first.
    fn slot_offset(alignment: u64, slot: usize) -> u64 {
        let stride = Self::shader_offset(alignment)
            + (size_of::<ShaderGlobals>() as u64).next_multiple_of(alignment);
        (size_of::<GammaParams>() as u64).next_multiple_of(alignment) + stride * slot as u64
    }

    /// Starts a frame, whose windows share everything but where they lie.
    pub(crate) fn begin(
        &mut self,
        params: GlobalParams,
        shader: ShaderGlobals,
        gamma: GammaParams,
    ) {
        self.params = params;
        self.shader = shader;
        self.windows.clear();
        self.staged.clear();
        self.staged.extend_from_slice(bytemuck::bytes_of(&gamma));
    }

    /// The globals of a window, written into the next free slot the first time the frame asks
    /// for it. Bind groups handed out before the buffer grew keep the old buffer, which has
    /// everything they read.
    pub(crate) fn bind(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        window: Window,
    ) -> Globals {
        let slot = match self.windows.iter().position(|used| *used == window) {
            Some(slot) => slot,
            None => {
                if self.windows.len() == self.slots.len() {
                    self.upload(queue);
                    let slots = self.slots.len() * 2;
                    self.buffer = Self::create_buffer(device, self.alignment, slots);
                    self.slots.clear();
                    self.slots.resize(slots, None);
                    self.uploaded.clear();
                }
                self.windows.push(window);
                self.stage(self.windows.len() - 1, window);
                self.windows.len() - 1
            }
        };
        let (layout, shader_layout, buffer) = (&self.layout, &self.shader_layout, &self.buffer);
        let alignment = self.alignment;
        self.slots[slot]
            .get_or_insert_with(|| {
                let at = Self::slot_offset(alignment, slot);
                let part = |offset: u64, size: usize| {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset,
                        size: NonZeroU64::new(size as u64),
                    })
                };
                Globals {
                    renderer: device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("globals_bind_group"),
                        layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: part(at, size_of::<GlobalParams>()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: part(0, size_of::<GammaParams>()),
                            },
                        ],
                    }),
                    shader: device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("shader_globals_bind_group"),
                        layout: shader_layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: part(
                                at + Self::shader_offset(alignment),
                                size_of::<ShaderGlobals>(),
                            ),
                        }],
                    }),
                }
            })
            .clone()
    }

    fn stage(&mut self, slot: usize, window: Window) {
        let at = Self::slot_offset(self.alignment, slot) as usize;
        let shader_at = at + Self::shader_offset(self.alignment) as usize;
        let [left, top] = window.origin;
        let params = GlobalParams {
            origin: window.origin.map(|at| at as f32),
            source_origin: window.source_origin.map(|at| at as f32),
            source_shrink: (1u32 << window.source_level) as f32,
            ..self.params
        };
        let shader = ShaderGlobals {
            origin: (left as u32 & 0xffff) | ((top as u32 & 0xffff) << 16),
            ..self.shader
        };
        self.staged
            .resize(shader_at + size_of::<ShaderGlobals>(), 0);
        self.staged[at..at + size_of::<GlobalParams>()]
            .copy_from_slice(bytemuck::bytes_of(&params));
        self.staged[shader_at..].copy_from_slice(bytemuck::bytes_of(&shader));
    }

    /// Uploads what the frame's draws read, unless the buffer already holds it.
    pub(crate) fn upload(&mut self, queue: &wgpu::Queue) {
        if self.uploaded.starts_with(&self.staged) {
            return;
        }
        queue.write_buffer(&self.buffer, 0, &self.staged);
        self.uploaded.clone_from(&self.staged);
    }
}
