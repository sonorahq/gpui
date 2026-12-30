use wgpu::{CommandBuffer, CommandEncoder, Device, RenderPass, RenderPassDescriptor};

/// The passes one command encoder records. wgpu takes two command buffers for a pass and one more
/// for the barriers in front of an encoder, and its Vulkan backend allocates them sixteen at a time.
const PASSES_PER_ENCODER: usize = 7;

/// Records a frame through a row of short command encoders, which are submitted together and run
/// in order.
///
/// wgpu hands finished encoders to later frames and uploads with every command buffer they ever
/// held, 80 KiB of VRAM each on RADV. Short encoders keep that at what the frames in flight use,
/// where one encoder per frame left each of them the size of the busiest frame.
pub(crate) struct FrameEncoder {
    device: Device,
    current: CommandEncoder,
    passes: usize,
    finished: Vec<CommandBuffer>,
}

impl FrameEncoder {
    pub(crate) fn new(device: &Device) -> Self {
        Self {
            current: Self::open(device),
            device: device.clone(),
            passes: 0,
            finished: Vec::new(),
        }
    }

    pub(crate) fn begin_render_pass<'a>(
        &'a mut self,
        descriptor: &RenderPassDescriptor<'_>,
    ) -> RenderPass<'a> {
        self.next().begin_render_pass(descriptor)
    }

    pub(crate) fn copy_texture_to_texture(
        &mut self,
        source: wgpu::TexelCopyTextureInfo<'_>,
        destination: wgpu::TexelCopyTextureInfo<'_>,
        size: wgpu::Extent3d,
    ) {
        self.next()
            .copy_texture_to_texture(source, destination, size);
    }

    /// The recorded command buffers in the order they have to run.
    pub(crate) fn finish(mut self) -> Vec<CommandBuffer> {
        self.finished.push(self.current.finish());
        self.finished
    }

    /// The encoder for one more pass or copy.
    fn next(&mut self) -> &mut CommandEncoder {
        if self.passes == PASSES_PER_ENCODER {
            let full = std::mem::replace(&mut self.current, Self::open(&self.device));
            self.finished.push(full.finish());
            self.passes = 0;
        }
        self.passes += 1;
        &mut self.current
    }

    fn open(device: &Device) -> CommandEncoder {
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame_encoder"),
        })
    }
}
