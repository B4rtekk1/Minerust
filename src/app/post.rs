//! Post-processing between the scene passes and the composite pass:
//! temporal anti-aliasing (`taa.wgsl`), physically based bloom
//! (`bloom.wgsl`) and automatic exposure (`exposure.wgsl`).
//!
//! Frame order: [`PostFx::next_jitter`] before the camera matrices are
//! built, then [`PostFx::encode`] after the transparent pass. The composite
//! pass reads [`PostFx::output_index`]'s scene view (the TAA history written
//! this frame, or the plain scene colour without TAA), the bloom chain's
//! first level and the exposure buffer.

use glam::{Mat4, Vec2, Vec3};
use wgpu::{
    BindGroup, BindGroupLayout, Buffer, ComputePipeline, Device, Queue, RenderPipeline, Sampler,
    Texture, TextureView,
};

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Length of the Halton(2, 3) jitter cycle.
const JITTER_PHASES: u32 = 16;
/// A camera jump longer than this (blocks, in one frame) is a teleport: the
/// history shows a different place and is discarded.
const TELEPORT_DISTANCE: f32 = 16.0;

/// Number of bloom levels, the first at half resolution.
const BLOOM_LEVELS: u32 = 6;

/// Sharpening after TAA (see `sharpen` in composite.wgsl): restores the
/// contrast the history resampling and the reconstruction filter take away.
/// Kept moderate: it also amplifies what little flicker TAA leaves on
/// high-contrast sub-pixel detail (leaves against the sky).
const TAA_SHARPEN: f32 = 0.25;

/// Auto-exposure tuning (see `ExposureParams` in exposure.wgsl).
const MIN_LOG_LUM: f32 = -12.0;
const LOG_LUM_RANGE: f32 = 16.0;
pub const EXPOSURE_KEY: f32 = 0.34;
const MIN_EXPOSURE: f32 = 0.35;
const MAX_EXPOSURE: f32 = 3.0;
const ADAPT_BRIGHTEN: f32 = 1.1;
const ADAPT_DARKEN: f32 = 2.6;
const LOW_PERCENTILE: f32 = 0.45;
const HIGH_PERCENTILE: f32 = 0.95;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TaaParams {
    view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    prev_camera_pos: [f32; 4],
    jitter: [f32; 4],
    /// Normalised reconstruction weights of the 3×3 neighbourhood
    /// (row-major, offsets -1..=1), see [`taa_filter_weights`].
    filter_weights: [[f32; 4]; 3],
}

/// Weights of the TAA's 3×3 reconstruction filter (a Gaussian fit of the
/// Blackman-Harris window): pixel `p + offset` shows what lies at its
/// centre minus the jitter. The jitter is the same for every pixel, so the
/// weights are computed once per frame here rather than per pixel.
fn taa_filter_weights(jitter: Vec2) -> [[f32; 4]; 3] {
    let mut weights = [0.0f32; 12];
    let mut total = 0.0;
    for y in -1..=1 {
        for x in -1..=1 {
            let d = Vec2::new(x as f32, y as f32) - jitter;
            let w = (-2.29 * d.dot(d)).exp();
            weights[((y + 1) * 3 + x + 1) as usize] = w;
            total += w;
        }
    }
    for w in &mut weights[..9] {
        *w /= total;
    }
    [
        [weights[0], weights[1], weights[2], weights[3]],
        [weights[4], weights[5], weights[6], weights[7]],
        [weights[8], 0.0, 0.0, 0.0],
    ]
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ExposureParams {
    delta_time: f32,
    reset: u32,
    min_log_lum: f32,
    log_lum_range: f32,
    key: f32,
    min_exposure: f32,
    max_exposure: f32,
    speed_brighten: f32,
    speed_darken: f32,
    low_percentile: f32,
    high_percentile: f32,
    /// Strength of the composite pass's sharpening (TAA only).
    sharpen: f32,
}

/// What [`PostFx::encode`] needs from the frame.
pub(super) struct PostFrame {
    /// Unjittered view-projection of this frame.
    pub view_proj: Mat4,
    /// Inverse of the jittered view-projection the scene was drawn with.
    pub inv_view_proj_jittered: Mat4,
    pub camera_pos: Vec3,
    pub delta_time: f32,
}

struct Taa {
    pipeline: ComputePipeline,
    params: Buffer,
    _history: [Texture; 2],
    history_views: [TextureView; 2],
    /// `[i]` writes history `i` and reads the other one.
    bind_groups: [BindGroup; 2],
    prev_view_proj: Mat4,
    prev_camera_pos: Vec3,
    reset: bool,
}

struct Bloom {
    layout: BindGroupLayout,
    first_pipeline: RenderPipeline,
    down_pipeline: RenderPipeline,
    up_pipeline: RenderPipeline,
    _texture: Texture,
    /// One view per level.
    levels: Vec<TextureView>,
    /// The first level, as sampled by the composite pass.
    view: TextureView,
    /// Scene → level 0, one per scene source (TAA parity).
    first_groups: [BindGroup; 2],
    /// Level i → level i + 1.
    down_groups: Vec<BindGroup>,
    /// Level i + 1 → level i.
    up_groups: Vec<BindGroup>,
}

struct Exposure {
    histogram_pipeline: ComputePipeline,
    average_pipeline: ComputePipeline,
    params: Buffer,
    _histogram: Buffer,
    state: Buffer,
    histogram_group: BindGroup,
    average_group: BindGroup,
    reset: bool,
}

pub(super) struct PostFx {
    taa: Option<Taa>,
    bloom: Bloom,
    exposure: Exposure,
    sampler: Sampler,
    frame: u64,
    /// History written this frame (0 without TAA).
    output: usize,
    /// Jitter of the frame being drawn, in pixels (image space, y down).
    jitter_px: Vec2,
    /// Holds the current exposure (benchmark image comparisons).
    pub(super) exposure_frozen: bool,
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut fraction = 1.0;
    let mut result = 0.0;
    while index > 0 {
        fraction /= base as f32;
        result += fraction * (index % base) as f32;
        index /= base;
    }
    result
}

fn bloom_size(config: &wgpu::SurfaceConfiguration) -> [u32; 2] {
    [config.width.div_ceil(2).max(1), config.height.div_ceil(2).max(1)]
}

fn bloom_level_count(size: [u32; 2]) -> u32 {
    let smallest = size[0].min(size[1]).max(1);
    BLOOM_LEVELS.min(smallest.ilog2().max(1))
}

impl PostFx {
    pub(super) fn new(
        device: &Device,
        config: &wgpu::SurfaceConfiguration,
        scene_color: &TextureView,
        taa_inputs: &TaaInputs,
        taa: bool,
    ) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Post Linear Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let taa = taa.then(|| Taa::new(device, config, scene_color, taa_inputs, &sampler));
        let bloom = Bloom::new(device, config, &sampler, [scene_color, scene_color]);
        let exposure = Exposure::new(device, &bloom.levels[0]);
        let mut post = Self {
            taa,
            bloom,
            exposure,
            sampler,
            frame: 0,
            output: 0,
            jitter_px: Vec2::ZERO,
            exposure_frozen: false,
        };
        post.rebuild_bloom_sources(device, scene_color);
        post
    }

    pub(super) fn taa_enabled(&self) -> bool {
        self.taa.is_some()
    }

    /// Rebuilds the size-dependent targets; history and exposure restart.
    pub(super) fn resize(
        &mut self,
        device: &Device,
        config: &wgpu::SurfaceConfiguration,
        scene_color: &TextureView,
        taa_inputs: &TaaInputs,
    ) {
        if self.taa.is_some() {
            self.taa = Some(Taa::new(device, config, scene_color, taa_inputs, &self.sampler));
        }
        self.bloom = Bloom::new(device, config, &self.sampler, [scene_color, scene_color]);
        self.exposure = Exposure::new(device, &self.bloom.levels[0]);
        self.rebuild_bloom_sources(device, scene_color);
    }

    fn rebuild_bloom_sources(&mut self, device: &Device, scene_color: &TextureView) {
        let sources = match &self.taa {
            Some(taa) => [&taa.history_views[0], &taa.history_views[1]],
            None => [scene_color, scene_color],
        };
        self.bloom.first_groups = sources.map(|source| {
            Bloom::source_group(device, &self.bloom.layout, source, &self.sampler)
        });
    }

    /// Discards the TAA history (and snaps the exposure), e.g. after loading
    /// another world.
    pub(super) fn reset_history(&mut self) {
        if let Some(taa) = &mut self.taa {
            taa.reset = true;
        }
        self.exposure.reset = true;
    }

    /// Advances the jitter sequence and returns the clip-space offset matrix
    /// to apply after the projection (identity without TAA).
    pub(super) fn next_jitter(&mut self, width: u32, height: u32) -> Mat4 {
        if self.taa.is_none() {
            self.jitter_px = Vec2::ZERO;
            return Mat4::IDENTITY;
        }
        let phase = (self.frame % JITTER_PHASES as u64) as u32 + 1;
        self.jitter_px = Vec2::new(halton(phase, 2) - 0.5, halton(phase, 3) - 0.5);
        // Content moves by the jitter: +x right, +y down in pixels.
        let ndc = Vec2::new(
            2.0 * self.jitter_px.x / width.max(1) as f32,
            -2.0 * self.jitter_px.y / height.max(1) as f32,
        );
        Mat4::from_translation(Vec3::new(ndc.x, ndc.y, 0.0))
    }

    /// Index of the scene view the composite pass must read this frame.
    pub(super) fn output_index(&self) -> usize {
        self.output
    }

    /// Scene views the composite pass reads, by [`Self::output_index`].
    pub(super) fn scene_views<'a>(&'a self, scene_color: &'a TextureView) -> [&'a TextureView; 2] {
        match &self.taa {
            Some(taa) => [&taa.history_views[0], &taa.history_views[1]],
            None => [scene_color, scene_color],
        }
    }

    /// The bloom result (first level), sampled by the composite pass.
    pub(super) fn bloom_view(&self) -> &TextureView {
        &self.bloom.view
    }

    /// `ExposureState` (exposure.wgsl), read by the composite pass.
    pub(super) fn exposure_buffer(&self) -> &Buffer {
        &self.exposure.state
    }

    /// Records TAA, bloom and exposure. `timestamps` 16/17 bracket TAA and
    /// 18/19 bloom plus exposure.
    pub(super) fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &Queue,
        frame: &PostFrame,
        timestamps: Option<&wgpu::QuerySet>,
    ) {
        self.frame = self.frame.wrapping_add(1);
        self.output = 0;
        if let Some(taa) = &mut self.taa {
            let index = (self.frame & 1) as usize;
            let teleported =
                taa.prev_camera_pos.distance(frame.camera_pos) > TELEPORT_DISTANCE;
            let reset = std::mem::take(&mut taa.reset) || teleported;
            let params = TaaParams {
                view_proj: frame.view_proj.to_cols_array_2d(),
                prev_view_proj: taa.prev_view_proj.to_cols_array_2d(),
                inv_view_proj: frame.inv_view_proj_jittered.to_cols_array_2d(),
                camera_pos: frame.camera_pos.extend(if reset { 1.0 } else { 0.0 }).to_array(),
                prev_camera_pos: taa.prev_camera_pos.extend(0.0).to_array(),
                jitter: [self.jitter_px.x, self.jitter_px.y, 0.0, 0.0],
                filter_weights: taa_filter_weights(self.jitter_px),
            };
            queue.write_buffer(&taa.params, 0, bytemuck::bytes_of(&params));
            taa.prev_view_proj = frame.view_proj;
            taa.prev_camera_pos = frame.camera_pos;

            let size = taa.history_views[index].texture().size();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("TAA Resolve"),
                timestamp_writes: timestamps.map(|query_set| wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(16),
                    end_of_pass_write_index: Some(17),
                }),
            });
            pass.set_pipeline(&taa.pipeline);
            pass.set_bind_group(0, &taa.bind_groups[index], &[]);
            pass.dispatch_workgroups(size.width.div_ceil(16), size.height.div_ceil(16), 1);
            drop(pass);
            self.output = index;
        } else if let Some(query_set) = timestamps {
            empty_interval(encoder, query_set, 16, 17);
        }

        self.encode_bloom_and_exposure(encoder, queue, frame.delta_time, timestamps);
    }

    fn encode_bloom_and_exposure(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &Queue,
        delta_time: f32,
        timestamps: Option<&wgpu::QuerySet>,
    ) {
        let bloom = &self.bloom;
        let levels = bloom.levels.len();
        let fullscreen = |encoder: &mut wgpu::CommandEncoder,
                          label: &str,
                          target: &TextureView,
                          load: wgpu::LoadOp<wgpu::Color>,
                          pipeline: &RenderPipeline,
                          group: &BindGroup,
                          timestamp: Option<wgpu::RenderPassTimestampWrites<'_>>| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                timestamp_writes: timestamp,
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };

        // Downsample chain.
        let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
        fullscreen(
            encoder,
            "Bloom Downsample",
            &bloom.levels[0],
            clear,
            &bloom.first_pipeline,
            &bloom.first_groups[self.output],
            timestamps.map(|query_set| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(18),
                end_of_pass_write_index: None,
            }),
        );
        for level in 1..levels {
            fullscreen(
                encoder,
                "Bloom Downsample",
                &bloom.levels[level],
                clear,
                &bloom.down_pipeline,
                &bloom.down_groups[level - 1],
                None,
            );
        }

        // Exposure from the pure half-resolution scene (before upsampling
        // adds the blur onto level 0).
        let exposure = &mut self.exposure;
        let params = ExposureParams {
            delta_time: delta_time.clamp(0.0, 0.25),
            reset: u32::from(std::mem::take(&mut exposure.reset)),
            min_log_lum: MIN_LOG_LUM,
            log_lum_range: LOG_LUM_RANGE,
            key: EXPOSURE_KEY,
            min_exposure: MIN_EXPOSURE,
            max_exposure: MAX_EXPOSURE,
            speed_brighten: if self.exposure_frozen { 0.0 } else { ADAPT_BRIGHTEN },
            speed_darken: if self.exposure_frozen { 0.0 } else { ADAPT_DARKEN },
            low_percentile: LOW_PERCENTILE,
            high_percentile: HIGH_PERCENTILE,
            sharpen: if self.taa.is_some() { TAA_SHARPEN } else { 0.0 },
        };
        queue.write_buffer(&exposure.params, 0, bytemuck::bytes_of(&params));
        let size = bloom.levels[0].texture().size();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Exposure Histogram"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&exposure.histogram_pipeline);
            pass.set_bind_group(0, &exposure.histogram_group, &[]);
            pass.dispatch_workgroups(size.width.div_ceil(16), size.height.div_ceil(16), 1);
            pass.set_pipeline(&exposure.average_pipeline);
            pass.set_bind_group(0, &exposure.average_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // Upsample chain, each level added onto the next larger one.
        for level in (0..levels - 1).rev() {
            let last = level == 0;
            fullscreen(
                encoder,
                "Bloom Upsample",
                &bloom.levels[level],
                wgpu::LoadOp::Load,
                &bloom.up_pipeline,
                &bloom.up_groups[level],
                (last && timestamps.is_some()).then(|| wgpu::RenderPassTimestampWrites {
                    query_set: timestamps.unwrap(),
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(19),
                }),
            );
        }
        if levels < 2
            && let Some(query_set) = timestamps
        {
            empty_interval(encoder, query_set, 18, 19);
        }
    }
}

fn empty_interval(encoder: &mut wgpu::CommandEncoder, query_set: &wgpu::QuerySet, start: u32, end: u32) {
    let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("Inactive GPU Stage Timestamps"),
        timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        }),
    });
}

/// `taa.wgsl` with the shared light-shaft upsampling appended.
pub(super) fn taa_source() -> String {
    format!(
        "{}\n{}",
        include_str!("../shaders/taa.wgsl"),
        include_str!("../shaders/god_rays_apply.wgsl")
    )
}

/// `composite.wgsl` with the shared light-shaft upsampling appended.
pub(super) fn composite_source() -> String {
    format!(
        "{}\n{}",
        include_str!("../shaders/composite.wgsl"),
        include_str!("../shaders/god_rays_apply.wgsl")
    )
}

/// What the TAA resolve reads besides the scene and its history.
pub(super) struct TaaInputs<'a> {
    pub resolved_depth: &'a TextureView,
    /// The scene uniforms and the light shafts, added before the resolve.
    pub uniform_buffer: &'a wgpu::Buffer,
    pub god_rays: &'a TextureView,
}

impl Taa {
    fn new(
        device: &Device,
        config: &wgpu::SurfaceConfiguration,
        scene_color: &TextureView,
        inputs: &TaaInputs,
        sampler: &Sampler,
    ) -> Self {
        let resolved_depth = inputs.resolved_depth;
        let shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("TAA Shader"),
            source: wgpu::ShaderSource::Wgsl(taa_source().into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("TAA Resolve Pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("resolve"),
            // Every shared tile entry is written before the barrier, so the
            // default zero fill of workgroup memory is wasted work.
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TAA Parameters"),
            size: std::mem::size_of::<TaaParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let history = [0, 1].map(|i| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(if i == 0 { "TAA History A" } else { "TAA History B" }),
                size: wgpu::Extent3d {
                    width: config.width.max(1),
                    height: config.height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        });
        let history_views =
            [0, 1].map(|i| history[i].create_view(&wgpu::TextureViewDescriptor::default()));
        let layout = pipeline.get_bind_group_layout(0);
        let bind_groups = [0usize, 1].map(|write| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("TAA Bind Group"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(scene_color),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(resolved_depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&history_views[1 - write]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&history_views[write]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: inputs.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(inputs.god_rays),
                    },
                ],
            })
        });
        Self {
            pipeline,
            params,
            _history: history,
            history_views,
            bind_groups,
            prev_view_proj: Mat4::IDENTITY,
            prev_camera_pos: Vec3::ZERO,
            reset: true,
        }
    }
}

impl Bloom {
    fn new(
        device: &Device,
        config: &wgpu::SurfaceConfiguration,
        sampler: &Sampler,
        sources: [&TextureView; 2],
    ) -> Self {
        let shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Bloom Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/bloom.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Bloom Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Bloom Pipeline Layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let first_pipeline = pipeline("fs_downsample_first", None);
        let down_pipeline = pipeline("fs_downsample", None);
        let up_pipeline = pipeline("fs_upsample", Some(additive));

        let size = bloom_size(config);
        let level_count = bloom_level_count(size);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Bloom Chain"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let levels: Vec<TextureView> = (0..level_count)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("Bloom Level"),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("Bloom Result"),
            base_mip_level: 0,
            mip_level_count: Some(1),
            ..Default::default()
        });
        let down_groups = (0..levels.len() - 1)
            .map(|level| Self::source_group(device, &layout, &levels[level], sampler))
            .collect();
        let up_groups = (0..levels.len() - 1)
            .map(|level| Self::source_group(device, &layout, &levels[level + 1], sampler))
            .collect();
        let first_groups = sources.map(|source| Self::source_group(device, &layout, source, sampler));
        Self {
            layout,
            first_pipeline,
            down_pipeline,
            up_pipeline,
            _texture: texture,
            levels,
            view,
            first_groups,
            down_groups,
            up_groups,
        }
    }

    fn source_group(
        device: &Device,
        layout: &BindGroupLayout,
        source: &TextureView,
        sampler: &Sampler,
    ) -> BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bloom Source"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    }
}

impl Exposure {
    fn new(device: &Device, half_scene: &TextureView) -> Self {
        let shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Auto Exposure Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/exposure.wgsl").into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let histogram_pipeline = pipeline("build_histogram");
        let average_pipeline = pipeline("average");
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Exposure Parameters"),
            size: std::mem::size_of::<ExposureParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let histogram = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Luminance Histogram"),
            size: 256 * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let state = device.create_buffer_init_zeroed("Exposure State", 16);
        let histogram_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Exposure Histogram Bind Group"),
            layout: &histogram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(half_scene),
                },
                wgpu::BindGroupEntry { binding: 2, resource: histogram.as_entire_binding() },
            ],
        });
        let average_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Exposure Average Bind Group"),
            layout: &average_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: histogram.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: state.as_entire_binding() },
            ],
        });
        Self {
            histogram_pipeline,
            average_pipeline,
            params,
            _histogram: histogram,
            state,
            histogram_group,
            average_group,
            reset: true,
        }
    }
}

trait ZeroedBuffer {
    fn create_buffer_init_zeroed(&self, label: &str, size: u64) -> Buffer;
}

impl ZeroedBuffer for Device {
    /// A storage buffer starting at zero (wgpu zero-initialises buffers).
    fn create_buffer_init_zeroed(&self, label: &str, size: u64) -> Buffer {
        self.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_jitter_stays_inside_the_pixel_and_averages_to_its_centre() {
        let mut sum = Vec2::ZERO;
        for phase in 1..=JITTER_PHASES {
            let j = Vec2::new(halton(phase, 2) - 0.5, halton(phase, 3) - 0.5);
            assert!(j.x.abs() < 0.5 && j.y.abs() < 0.5);
            sum += j;
        }
        let mean = sum / JITTER_PHASES as f32;
        assert!(mean.length() < 0.05, "mean jitter {mean}");
    }

    #[test]
    fn post_shaders_parse_and_validate() {
        for source in [
            taa_source(),
            include_str!("../shaders/bloom.wgsl").to_string(),
            include_str!("../shaders/exposure.wgsl").to_string(),
        ] {
            let source = source.as_str();
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
        }
    }
}
