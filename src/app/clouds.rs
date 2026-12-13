use wgpu::{
    BindGroup, CommandEncoder, ComputePipeline, Device, RenderPipeline, SurfaceConfiguration,
    Texture, TextureView,
};

const CLOUD_RESOLUTION_DIVISOR: u32 = 2;

pub(super) struct CloudRenderer {
    march_pipeline: ComputePipeline,
    march_bind_group: BindGroup,
    composite_pipeline: RenderPipeline,
    composite_bind_group: BindGroup,
    _cloud_texture: Texture,
    cloud_view: TextureView,
    size: [u32; 2],
}

impl CloudRenderer {
    pub(super) fn new(
        device: &Device,
        config: &SurfaceConfiguration,
        uniform_buffer: &wgpu::Buffer,
        resolved_depth: &TextureView,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Volumetric Clouds Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/clouds.wgsl").into()),
        });
        let march_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Volumetric Clouds March Pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("march"),
            compilation_options: Default::default(),
            cache: None,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Volumetric Clouds Composite Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_composite"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_composite"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });

        let (cloud_texture, cloud_view, size) = Self::create_target(device, config);
        let march_bind_group = Self::create_march_bind_group(
            device,
            &march_pipeline,
            uniform_buffer,
            resolved_depth,
            &cloud_view,
        );
        let composite_bind_group = Self::create_composite_bind_group(
            device,
            &composite_pipeline,
            &cloud_view,
            resolved_depth,
        );

        Self {
            march_pipeline,
            march_bind_group,
            composite_pipeline,
            composite_bind_group,
            _cloud_texture: cloud_texture,
            cloud_view,
            size,
        }
    }

    pub(super) fn resize(
        &mut self,
        device: &Device,
        config: &SurfaceConfiguration,
        uniform_buffer: &wgpu::Buffer,
        resolved_depth: &TextureView,
    ) {
        let new_size = Self::target_size(config);
        if new_size != self.size {
            let (texture, view, size) = Self::create_target(device, config);
            self._cloud_texture = texture;
            self.cloud_view = view;
            self.size = size;
        }
        self.march_bind_group = Self::create_march_bind_group(
            device,
            &self.march_pipeline,
            uniform_buffer,
            resolved_depth,
            &self.cloud_view,
        );
        self.composite_bind_group = Self::create_composite_bind_group(
            device,
            &self.composite_pipeline,
            &self.cloud_view,
            resolved_depth,
        );
    }

    pub(super) fn encode_march(
        &self,
        encoder: &mut CommandEncoder,
        timestamp_query_set: Option<&wgpu::QuerySet>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Volumetric Clouds Ray March"),
            timestamp_writes: timestamp_query_set.map(|query_set| {
                wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(16),
                    end_of_pass_write_index: Some(17),
                }
            }),
        });
        pass.set_pipeline(&self.march_pipeline);
        pass.set_bind_group(0, &self.march_bind_group, &[]);
        pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
    }

    pub(super) fn encode_composite(
        &self,
        encoder: &mut CommandEncoder,
        color_target: &TextureView,
        resolve_target: Option<&TextureView>,
        timestamp_query_set: Option<&wgpu::QuerySet>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Volumetric Clouds Composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_target,
                resolve_target,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: timestamp_query_set.map(|query_set| {
                wgpu::RenderPassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(18),
                    end_of_pass_write_index: Some(19),
                }
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.composite_pipeline);
        pass.set_bind_group(0, &self.composite_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn create_target(
        device: &Device,
        config: &SurfaceConfiguration,
    ) -> (Texture, TextureView, [u32; 2]) {
        let size = Self::target_size(config);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Half Resolution Volumetric Clouds"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view, size)
    }

    fn target_size(config: &SurfaceConfiguration) -> [u32; 2] {
        [
            config.width.div_ceil(CLOUD_RESOLUTION_DIVISOR).max(1),
            config.height.div_ceil(CLOUD_RESOLUTION_DIVISOR).max(1),
        ]
    }

    fn create_march_bind_group(
        device: &Device,
        pipeline: &ComputePipeline,
        uniform_buffer: &wgpu::Buffer,
        resolved_depth: &TextureView,
        output: &TextureView,
    ) -> BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Volumetric Clouds March Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(resolved_depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(output),
                },
            ],
        })
    }

    fn create_composite_bind_group(
        device: &Device,
        pipeline: &RenderPipeline,
        clouds: &TextureView,
        resolved_depth: &TextureView,
    ) -> BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Volumetric Clouds Upsample Bind Group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(clouds),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(resolved_depth),
                },
            ],
        })
    }
}
