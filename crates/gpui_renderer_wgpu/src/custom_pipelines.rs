//! The pipelines of custom shaders, compiled by the first frame that draws one or ahead of it on
//! a background thread.

use anyhow::{Context as _, Result};
use gpui::{ShaderId, ShaderPipelines};

/// How custom shaders read their instances on WebGL2, in place of the storage buffer transport.
const WEBGL_TRANSPORT: &str = include_str!("custom_shader_webgl.wgsl");

/// Everything a custom shader's pipeline is created from, and the pipelines created so far.
pub(crate) struct CustomPipelines {
    builder: Builder,
    built: ShaderPipelines<wgpu::RenderPipeline>,
}

impl CustomPipelines {
    /// `layouts` are the shader globals and the instances, in that order, and `target` is the
    /// colour target quads draw to.
    pub(crate) fn new(
        device: &wgpu::Device,
        layouts: [&wgpu::BindGroupLayout; 2],
        target: wgpu::ColorTargetState,
        uses_texture_instance_data: bool,
    ) -> Self {
        let transport = match uses_texture_instance_data {
            true => WEBGL_TRANSPORT,
            false => gpui::SHADER_STORAGE_TRANSPORT,
        };
        Self {
            builder: Builder {
                device: device.clone(),
                layouts: layouts.map(Clone::clone),
                target,
                transport,
            },
            built: ShaderPipelines::default(),
        }
    }

    /// The pipeline of `shader`, compiled now if nothing has compiled it yet. `None` means it
    /// failed to compile, which is logged once and leaves its instances undrawn.
    pub(crate) fn get(&mut self, shader: ShaderId) -> Option<wgpu::RenderPipeline> {
        self.built.get(shader, || self.builder.build(shader))
    }

    /// The work that compiles `shader` before a frame needs it, on any thread. `None` when it
    /// was already asked for.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn prepare(&mut self, shader: ShaderId) -> Option<gpui::ShaderPreparation> {
        let builder = self.builder.clone();
        self.built.prepare(shader, move || builder.build(shader))
    }
}

#[derive(Clone)]
struct Builder {
    device: wgpu::Device,
    layouts: [wgpu::BindGroupLayout; 2],
    target: wgpu::ColorTargetState,
    transport: &'static str,
}

impl Builder {
    fn build(&self, shader: ShaderId) -> Result<wgpu::RenderPipeline> {
        let program = gpui::shader_program(shader)
            .with_context(|| format!("custom shader {} was never registered", shader.0))?;
        let device = &self.device;

        // The source was validated when it was registered, by the naga wgpu runs, so this
        // only catches what the device itself rejects.
        #[cfg(not(target_family = "wasm"))]
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&program.label),
            source: wgpu::ShaderSource::Wgsl(program.compose(self.transport).into()),
        });
        let [globals, instances] = &self.layouts;
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&program.label),
            bind_group_layouts: &[Some(globals), Some(instances)],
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
                targets: &[Some(self.target.clone())],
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
            anyhow::bail!(
                "custom shader `{}` failed to compile: {error}",
                program.label
            );
        }
        Ok(pipeline)
    }
}
