//! Deferred, denoised voxel GI with a dynamic world-space irradiance cache
//! (see `src/shaders/gi.wgsl`).
//!
//! After the depth resolve, at half resolution: `trace` (1 noisy ray per
//! sample, half of the samples per frame in a checkerboard, plus ReSTIR
//! initial candidates and temporal reuse for emitter light on every
//! sample), two ReSTIR spatial reuse passes that also shade the emitter
//! light, `temporal`
//! (material/depth-validated reprojection with variance clipping), three
//! variance-guided `atrous` passes, and a camera-following irradiance cache
//! update, then the terrain's environment reflections (`reflect_trace`:
//! one ray per sample around the face's mirror direction, and
//! `reflect_temporal`). The terrain shading pass reads the result and cache through
//! [`Gi::terrain_bind_group`] (group 3 of the terrain pipelines).
//!
//! Memory at 1080p (960×540 samples): about 38 MB of half-resolution targets
//! plus a 2×2×2-block world-space cache.

use bytemuck::{Pod, Zeroable};
use minerust::render::shadow_grid::{ShadowGrid, gi_source};

const WORKGROUP: u32 = 8;
/// Face plane, depth and material layer per sample (`pack_geometry`).
const GEOMETRY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// ReSTIR reservoir: emitter point and contribution weight W.
const RESERVOIR_POINT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// ReSTIR reservoir: emitter colour and sample count M, packed.
const RESERVOIR_META_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const CACHE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const CACHE_SIZE: [u32; 3] = [96, 32, 96];
const CACHE_SPACING: f32 = 2.0;
const CACHE_WORKGROUP: u32 = 4;
/// À-trous steps (half-resolution pixels), one pass each.
const ATROUS_STEPS: [i32; 3] = [1, 2, 4];

/// First of the five timestamp slots ending the GI parts after the trace:
/// ReSTIR, temporal, à-trous, reflections, cache (`GpuTimestampProfiler`).
const TIMESTAMP_PARTS: u32 = 28;

/// `GiParams` in gi.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GiParams {
    prev_view_proj: [[f32; 4]; 4],
    prev_camera_pos: [f32; 3],
    frame: u32,
    cache_origin: [f32; 3],
    cache_spacing: f32,
    prev_cache_origin: [f32; 3],
    reset: u32,
    step: i32,
    _pad: [u32; 3],
}

/// Bind groups for one frame parity. Geometry and history are ping-pong
/// pairs: parity `p` writes set `p` and reads last frame's set `1 - p`, so
/// no texture is copied between frames.
struct ParityGroups {
    trace: wgpu::BindGroup,
    restir_spatial: wgpu::BindGroup,
    restir_final: wgpu::BindGroup,
    temporal: wgpu::BindGroup,
    atrous: Vec<wgpu::BindGroup>,
    cache_update: wgpu::BindGroup,
    reflect_trace: wgpu::BindGroup,
    reflect_temporal: wgpu::BindGroup,
    terrain: wgpu::BindGroup,
}

struct Targets {
    /// Indexed by frame parity.
    groups: [ParityGroups; 2],
    size: [u32; 2],
}

pub struct Gi {
    trace_pipeline: wgpu::ComputePipeline,
    restir_spatial_pipeline: wgpu::ComputePipeline,
    restir_final_pipeline: wgpu::ComputePipeline,
    temporal_pipeline: wgpu::ComputePipeline,
    atrous_pipeline: wgpu::ComputePipeline,
    /// The last à-trous pass, which also fills samples without an estimate
    /// from the irradiance cache.
    atrous_final_pipeline: wgpu::ComputePipeline,
    cache_pipeline: wgpu::ComputePipeline,
    reflect_trace_pipeline: wgpu::ComputePipeline,
    reflect_temporal_pipeline: wgpu::ComputePipeline,
    terrain_layout: wgpu::BindGroupLayout,
    /// One parameter buffer per pass that needs its own `step`: index 0 for
    /// trace/temporal, 1.. for the à-trous passes.
    params: Vec<wgpu::Buffer>,
    targets: Targets,
    prev_view_proj: glam::Mat4,
    prev_camera_pos: glam::Vec3,
    prev_cache_origin: glam::Vec3,
    frame: u32,
    /// History is invalid (first frame, after a resize).
    reset: bool,
}

fn half_size(config: &wgpu::SurfaceConfiguration) -> [u32; 2] {
    [
        config.width.div_ceil(2).max(1),
        config.height.div_ceil(2).max(1),
    ]
}

fn create_texture(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_cache_texture(device: &wgpu::Device, label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: CACHE_SIZE[0],
            height: CACHE_SIZE[1],
            depth_or_array_layers: CACHE_SIZE[2],
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: CACHE_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn cache_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    })
}

fn unfilterable_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// Inputs every GI pass shares.
pub struct GiInputs<'a> {
    pub uniform_buffer: &'a wgpu::Buffer,
    pub resolved_depth: &'a wgpu::TextureView,
    pub shadow_grid: &'a ShadowGrid,
    pub texture_atlas: &'a wgpu::TextureView,
    pub texture_sampler: &'a wgpu::Sampler,
}

impl Gi {
    pub fn new(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        inputs: &GiInputs,
    ) -> Self {
        let module = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("GI Shader"),
            source: wgpu::ShaderSource::Wgsl(gi_source().into()),
        });
        let pipeline = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                cache: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
            })
        };
        let trace_pipeline = pipeline("GI Trace Pipeline", "trace");
        let restir_spatial_pipeline = pipeline("GI ReSTIR Spatial Pipeline", "restir_spatial");
        let restir_final_pipeline = pipeline("GI ReSTIR Final Pipeline", "restir_final");
        let temporal_pipeline = pipeline("GI Temporal Pipeline", "temporal");
        let atrous_pipeline = pipeline("GI A-Trous Pipeline", "atrous");
        let atrous_final_pipeline = pipeline("GI A-Trous Final Pipeline", "atrous_final");
        let cache_pipeline = pipeline("GI Irradiance Cache Pipeline", "update_cache");
        let reflect_trace_pipeline = pipeline("Reflection Trace Pipeline", "reflect_trace");
        let reflect_temporal_pipeline = pipeline("Reflection Temporal Pipeline", "reflect_temporal");
        let terrain_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Terrain GI Layout"),
            entries: &[
                unfilterable_texture(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                unfilterable_texture(5),
            ],
        });
        let params = (0..=ATROUS_STEPS.len())
            .map(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("GI Params {i}")),
                    size: size_of::<GiParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect::<Vec<_>>();
        let targets = Self::create_targets(
            device,
            half_size(config),
            inputs,
            &params,
            [
                &trace_pipeline,
                &restir_spatial_pipeline,
                &restir_final_pipeline,
                &temporal_pipeline,
                &atrous_pipeline,
                &atrous_final_pipeline,
                &cache_pipeline,
                &reflect_trace_pipeline,
                &reflect_temporal_pipeline,
            ],
            &terrain_layout,
        );
        Self {
            trace_pipeline,
            restir_spatial_pipeline,
            restir_final_pipeline,
            temporal_pipeline,
            atrous_pipeline,
            atrous_final_pipeline,
            cache_pipeline,
            reflect_trace_pipeline,
            reflect_temporal_pipeline,
            terrain_layout,
            params,
            targets,
            prev_view_proj: glam::Mat4::IDENTITY,
            prev_camera_pos: glam::Vec3::ZERO,
            prev_cache_origin: glam::Vec3::ZERO,
            frame: 0,
            reset: true,
        }
    }

    fn create_targets(
        device: &wgpu::Device,
        size: [u32; 2],
        inputs: &GiInputs,
        params: &[wgpu::Buffer],
        [trace, restir_spatial, restir_final, temporal, atrous, atrous_final, cache_update, reflect_trace, reflect_temporal]: [&wgpu::ComputePipeline; 9],
        terrain_layout: &wgpu::BindGroupLayout,
    ) -> Targets {
        let geometry = [0, 1].map(|i| {
            view(&create_texture(
                device,
                &format!("GI Geometry {i}"),
                size,
                GEOMETRY_FORMAT,
            ))
        });
        let history = [0, 1].map(|i| {
            view(&create_texture(
                device,
                &format!("GI History {i}"),
                size,
                COLOR_FORMAT,
            ))
        });
        let variance = [0, 1].map(|i| {
            view(&create_texture(
                device,
                &format!("GI Variance {i}"),
                size,
                COLOR_FORMAT,
            ))
        });
        let cache = [0, 1].map(|i| {
            cache_view(&create_cache_texture(
                device,
                &format!("GI Irradiance Cache {i}"),
            ))
        });
        let cache_direction = [0, 1].map(|i| {
            cache_view(&create_cache_texture(
                device,
                &format!("GI Cache Direction {i}"),
            ))
        });
        let raw_v = view(&create_texture(device, "GI Raw", size, COLOR_FORMAT));
        // Reservoirs: [0, 1] persist between frames (ping-pong), 2 and 3
        // carry the result between the reuse passes of one frame.
        let reservoir_point = [0, 1, 2, 3].map(|i| {
            view(&create_texture(device, &format!("GI Reservoir Point {i}"), size, RESERVOIR_POINT_FORMAT))
        });
        let reservoir_meta = [0, 1, 2, 3].map(|i| {
            view(&create_texture(device, &format!("GI Reservoir Meta {i}"), size, RESERVOIR_META_FORMAT))
        });
        let direct_v = view(&create_texture(device, "GI ReSTIR Direct", size, COLOR_FORMAT));
        let filter_a_v = view(&create_texture(device, "GI Filter A", size, COLOR_FORMAT));
        let filter_b_v = view(&create_texture(device, "GI Filter B", size, COLOR_FORMAT));
        let reflection_raw_v = view(&create_texture(device, "Reflection Raw", size, COLOR_FORMAT));
        let reflection = [0, 1].map(|i| {
            view(&create_texture(device, &format!("Reflection History {i}"), size, COLOR_FORMAT))
        });

        // Bindings every pass may use; each pipeline's auto layout keeps only
        // the ones its entry point references.
        fn shared<'a>(
            inputs: &GiInputs<'a>,
            params: &'a wgpu::Buffer,
        ) -> Vec<(u32, wgpu::BindingResource<'a>)> {
            vec![
                (0, inputs.uniform_buffer.as_entire_binding()),
                (1, wgpu::BindingResource::TextureView(inputs.resolved_depth)),
                (2, inputs.shadow_grid.bits_buffer().as_entire_binding()),
                (3, inputs.shadow_grid.header_buffer().as_entire_binding()),
                (4, wgpu::BindingResource::TextureView(inputs.texture_atlas)),
                (5, wgpu::BindingResource::Sampler(inputs.texture_sampler)),
                (6, params.as_entire_binding()),
            ]
        }
        let bind = |label: &str,
                    pipeline: &wgpu::ComputePipeline,
                    used: &[u32],
                    extra: Vec<(u32, wgpu::BindingResource)>,
                    params: &wgpu::Buffer| {
            let entries: Vec<_> = shared(inputs, params)
                .into_iter()
                .chain(extra)
                .filter(|(binding, _)| used.contains(binding))
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let tv = wgpu::BindingResource::TextureView;
        let groups = [0usize, 1].map(|p| {
            let (geometry_v, geometry_prev_v) = (&geometry[p], &geometry[1 - p]);
            let (history_v, history_prev_v) = (&history[p], &history[1 - p]);
            let trace_group = bind(
                "GI Trace Bind Group",
                trace,
                &[0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 18, 20, 25, 26, 27, 28],
                vec![
                    (7, tv(geometry_v)),
                    (9, tv(geometry_prev_v)),
                    (10, tv(&raw_v)),
                    (18, tv(&cache[1 - p])),
                    (20, tv(&cache_direction[1 - p])),
                    (25, tv(&reservoir_point[1 - p])),
                    (26, tv(&reservoir_meta[1 - p])),
                    (27, tv(&reservoir_point[2])),
                    (28, tv(&reservoir_meta[2])),
                ],
                &params[0],
            );
            let restir_spatial_group = bind(
                "GI ReSTIR Spatial Bind Group",
                restir_spatial,
                &[0, 1, 6, 8, 27, 28, 29, 30],
                vec![
                    (8, tv(geometry_v)),
                    (27, tv(&reservoir_point[3])),
                    (28, tv(&reservoir_meta[3])),
                    (29, tv(&reservoir_point[2])),
                    (30, tv(&reservoir_meta[2])),
                ],
                &params[0],
            );
            let restir_final_group = bind(
                "GI ReSTIR Final Bind Group",
                restir_final,
                &[0, 1, 2, 3, 6, 8, 27, 28, 29, 30, 31],
                vec![
                    (8, tv(geometry_v)),
                    (27, tv(&reservoir_point[p])),
                    (28, tv(&reservoir_meta[p])),
                    (29, tv(&reservoir_point[3])),
                    (30, tv(&reservoir_meta[3])),
                    (31, tv(&direct_v)),
                ],
                &params[0],
            );
            let temporal_group = bind(
                "GI Temporal Bind Group",
                temporal,
                &[0, 1, 6, 8, 9, 11, 12, 13, 16, 17, 32],
                vec![
                    (8, tv(geometry_v)),
                    (32, tv(&direct_v)),
                    (9, tv(geometry_prev_v)),
                    (11, tv(&raw_v)),
                    (12, tv(history_prev_v)),
                    (13, tv(history_v)),
                    (16, tv(&variance[1 - p])),
                    (17, tv(&variance[p])),
                ],
                &params[0],
            );
            // history → A → B → A.
            let chain = [
                (history_v, &filter_a_v),
                (&filter_a_v, &filter_b_v),
                (&filter_b_v, &filter_a_v),
            ];
            let atrous_groups = chain
                .iter()
                .enumerate()
                .map(|(i, (input, output))| {
                    // Both entry points share one filter function, so both
                    // layouts include last frame's cache, which only the
                    // final pass reads (samples without an estimate).
                    let last = i + 1 == chain.len();
                    bind(
                        if last { "GI A-Trous Final Bind Group" } else { "GI A-Trous Bind Group" },
                        if last { atrous_final } else { atrous },
                        &[0, 1, 2, 3, 6, 8, 14, 15, 16, 18, 20],
                        vec![
                            (8, tv(geometry_v)),
                            (14, tv(input)),
                            (15, tv(output)),
                            (16, tv(&variance[p])),
                            (18, tv(&cache[1 - p])),
                            (20, tv(&cache_direction[1 - p])),
                        ],
                        &params[i + 1],
                    )
                })
                .collect();
            let cache_update_group = bind(
                "GI Irradiance Cache Update Bind Group",
                cache_update,
                &[0, 1, 2, 3, 4, 5, 6, 8, 18, 19, 20, 21, 22, 23, 24],
                vec![
                    (8, tv(geometry_v)),
                    (18, tv(&cache[1 - p])),
                    (19, tv(&cache[p])),
                    (20, tv(&cache_direction[1 - p])),
                    (21, tv(&filter_a_v)),
                    (22, tv(&variance[p])),
                    (23, tv(&cache_direction[p])),
                ],
                &params[0],
            );
            let reflect_trace_group = bind(
                "Reflection Trace Bind Group",
                reflect_trace,
                &[0, 1, 2, 3, 4, 5, 6, 8, 33],
                vec![(8, tv(geometry_v)), (33, tv(&reflection_raw_v))],
                &params[0],
            );
            let reflect_temporal_group = bind(
                "Reflection Temporal Bind Group",
                reflect_temporal,
                &[0, 1, 6, 8, 9, 34, 35, 36],
                vec![
                    (8, tv(geometry_v)),
                    (9, tv(geometry_prev_v)),
                    (34, tv(&reflection_raw_v)),
                    (35, tv(&reflection[1 - p])),
                    (36, tv(&reflection[p])),
                ],
                &params[0],
            );
            let terrain = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Terrain GI Bind Group"),
                layout: terrain_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tv(&filter_a_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tv(geometry_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tv(&cache[p]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params[0].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: tv(&cache_direction[p]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tv(&reflection[p]),
                    },
                ],
            });
            ParityGroups {
                trace: trace_group,
                restir_spatial: restir_spatial_group,
                restir_final: restir_final_group,
                temporal: temporal_group,
                atrous: atrous_groups,
                cache_update: cache_update_group,
                reflect_trace: reflect_trace_group,
                reflect_temporal: reflect_temporal_group,
                terrain,
            }
        });
        Targets { groups, size }
    }

    /// Rebuilds the size-dependent targets; `inputs.resolved_depth` must
    /// already have the new surface size. History restarts.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        inputs: &GiInputs,
    ) {
        self.targets = Self::create_targets(
            device,
            half_size(config),
            inputs,
            &self.params,
            [
                &self.trace_pipeline,
                &self.restir_spatial_pipeline,
                &self.restir_final_pipeline,
                &self.temporal_pipeline,
                &self.atrous_pipeline,
                &self.atrous_final_pipeline,
                &self.cache_pipeline,
                &self.reflect_trace_pipeline,
                &self.reflect_temporal_pipeline,
            ],
            &self.terrain_layout,
        );
        self.reset = true;
    }

    /// Layout of group 3 of the terrain shading pipelines.
    pub fn terrain_layout(&self) -> &wgpu::BindGroupLayout {
        &self.terrain_layout
    }

    /// Group 3 of the terrain shading pipelines.
    pub fn terrain_bind_group(&self) -> &wgpu::BindGroup {
        &self.targets.groups[self.parity()].terrain
    }

    /// Ping-pong set written this frame (`frame` was advanced by `encode`).
    fn parity(&self) -> usize {
        (self.frame.wrapping_sub(1) & 1) as usize
    }

    /// Uploads this frame's parameters and records the GI passes. Must run
    /// after the depth resolve and before the terrain shading pass.
    /// `timestamps` are the slots for the start and end of the ray trace;
    /// the later parts end at `TIMESTAMP_PARTS`.
    pub fn encode(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: glam::Mat4,
        camera_pos: glam::Vec3,
        timestamps: Option<(&wgpu::QuerySet, u32, u32)>,
    ) {
        let base = GiParams {
            prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
            prev_camera_pos: self.prev_camera_pos.to_array(),
            frame: self.frame,
            cache_origin: Self::cache_origin(camera_pos).to_array(),
            cache_spacing: CACHE_SPACING,
            prev_cache_origin: self.prev_cache_origin.to_array(),
            reset: u32::from(self.reset),
            step: 1,
            _pad: [0; 3],
        };
        queue.write_buffer(&self.params[0], 0, bytemuck::bytes_of(&base));
        for (i, step) in ATROUS_STEPS.iter().enumerate() {
            queue.write_buffer(
                &self.params[i + 1],
                0,
                bytemuck::bytes_of(&GiParams {
                    step: *step,
                    ..base
                }),
            );
        }
        self.prev_view_proj = view_proj;
        self.prev_camera_pos = camera_pos;
        self.prev_cache_origin = glam::Vec3::from_array(base.cache_origin);
        self.frame = self.frame.wrapping_add(1);
        self.reset = false;

        let groups = [
            self.targets.size[0].div_ceil(WORKGROUP),
            self.targets.size[1].div_ceil(WORKGROUP),
        ];
        let set = &self.targets.groups[self.parity()];
        // The first pass starts the GI interval; the last pass of each part
        // ends that part's (`GpuFrameProfile::gi_parts_ms`).
        let mut begin = timestamps.map(|(_, begin, _)| begin);
        let mut run = |encoder: &mut wgpu::CommandEncoder,
                       label: &str,
                       pipeline: &wgpu::ComputePipeline,
                       bind_group: &wgpu::BindGroup,
                       groups: [u32; 2],
                       end: Option<u32>| {
            let begin = std::mem::take(&mut begin);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: timestamps
                    .filter(|_| begin.is_some() || end.is_some())
                    .map(|(query_set, _, _)| wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: begin,
                        end_of_pass_write_index: end,
                    }),
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
        };
        // Checkerboard: one trace invocation per pair of samples.
        let trace_groups = [
            self.targets.size[0].div_ceil(2).div_ceil(WORKGROUP),
            groups[1],
        ];
        run(
            encoder,
            "GI Trace",
            &self.trace_pipeline,
            &set.trace,
            trace_groups,
            timestamps.map(|(_, _, end)| end),
        );
        run(
            encoder,
            "GI ReSTIR Spatial",
            &self.restir_spatial_pipeline,
            &set.restir_spatial,
            groups,
            None,
        );
        run(
            encoder,
            "GI ReSTIR Final",
            &self.restir_final_pipeline,
            &set.restir_final,
            groups,
            Some(TIMESTAMP_PARTS),
        );
        run(
            encoder,
            "GI Temporal",
            &self.temporal_pipeline,
            &set.temporal,
            groups,
            Some(TIMESTAMP_PARTS + 1),
        );
        for (i, bind_group) in set.atrous.iter().enumerate() {
            let last = i + 1 == set.atrous.len();
            run(
                encoder,
                "GI A-Trous",
                if last { &self.atrous_final_pipeline } else { &self.atrous_pipeline },
                bind_group,
                groups,
                last.then_some(TIMESTAMP_PARTS + 2),
            );
        }
        run(
            encoder,
            "Reflection Trace",
            &self.reflect_trace_pipeline,
            &set.reflect_trace,
            groups,
            None,
        );
        run(
            encoder,
            "Reflection Temporal",
            &self.reflect_temporal_pipeline,
            &set.reflect_temporal,
            groups,
            Some(TIMESTAMP_PARTS + 3),
        );
        let cache_groups = [
            CACHE_SIZE[0].div_ceil(CACHE_WORKGROUP),
            CACHE_SIZE[1].div_ceil(CACHE_WORKGROUP),
            CACHE_SIZE[2].div_ceil(CACHE_WORKGROUP),
        ];
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GI Irradiance Cache Update"),
            timestamp_writes: timestamps.map(|(query_set, _, _)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(TIMESTAMP_PARTS + 4),
            }),
        });
        pass.set_pipeline(&self.cache_pipeline);
        pass.set_bind_group(0, &set.cache_update, &[]);
        pass.dispatch_workgroups(cache_groups[0], cache_groups[1], cache_groups[2]);
    }

    fn cache_origin(camera_pos: glam::Vec3) -> glam::Vec3 {
        let spacing = CACHE_SPACING;
        let snapped = (camera_pos / spacing).floor() * spacing;
        snapped
            - glam::Vec3::new(
                CACHE_SIZE[0] as f32 * spacing * 0.5,
                CACHE_SIZE[1] as f32 * spacing * 0.5,
                CACHE_SIZE[2] as f32 * spacing * 0.5,
            )
            + glam::Vec3::splat(spacing * 0.5)
    }
}
