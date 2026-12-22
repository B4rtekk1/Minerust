//! Deferred voxel sun shadows (see `src/shaders/shadow_mask.wgsl`).
//!
//! After the terrain depth prepass and the depth resolve, three compute passes
//! trace sun rays at half resolution (`trace`) and fill in full resolution,
//! tracing only where the coarse samples disagree (`refine` lists those
//! pixels, `rays` traces them in an indirect dispatch). The terrain
//! shading pass reads the result through [`ShadowMask::terrain_bind_group`]
//! (group 2 of the terrain pipelines).
//!
//! Cost: a full-resolution `R32Float` mask, a half-resolution `Rg32Float`
//! coarse target and the ray list (8 + 4 + 2 MB at 1080p).

use minerust::render::shadow_grid::{ShadowGrid, shadow_mask_source};
use wgpu::util::DeviceExt;

/// Timestamp slots ending the refine and rays passes
/// (`GpuTimestampProfiler`).
const TIMESTAMP_PARTS: u32 = 35;
const WORKGROUP: u32 = 8;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// Coarse samples: visibility and source depth.
const COARSE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

pub struct ShadowMask {
    trace_pipeline: wgpu::ComputePipeline,
    refine_pipeline: wgpu::ComputePipeline,
    rays_pipeline: wgpu::ComputePipeline,
    rays_bind_group: wgpu::BindGroup,
    /// Indirect dispatch arguments of the `rays` pass: [x, 1, 1].
    ray_args: wgpu::Buffer,
    /// Number of pixels in the ray list.
    ray_count: wgpu::Buffer,
    terrain_layout: wgpu::BindGroupLayout,
    trace_bind_group: wgpu::BindGroup,
    refine_bind_group: wgpu::BindGroup,
    terrain_bind_group: wgpu::BindGroup,
    size: [u32; 2],
}

struct Targets {
    trace: wgpu::BindGroup,
    refine: wgpu::BindGroup,
    rays: wgpu::BindGroup,
    terrain: wgpu::BindGroup,
}

struct Pipelines<'a> {
    trace: &'a wgpu::ComputePipeline,
    refine: &'a wgpu::ComputePipeline,
    rays: &'a wgpu::ComputePipeline,
    terrain_layout: &'a wgpu::BindGroupLayout,
    ray_args: &'a wgpu::Buffer,
    ray_count: &'a wgpu::Buffer,
}

/// Pixels the compacted ray list can hold: a quarter of the screen. Views
/// with more disagreeing pixels trace the rest inline in `refine`.
fn ray_list_capacity(size: [u32; 2]) -> u64 {
    (u64::from(size[0]) * u64::from(size[1])).div_ceil(4).max(64)
}

fn create_target(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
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
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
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

/// Bindings shared by both compute passes plus their own `textures`.
fn compute_entries<'a>(
    uniform_buffer: &'a wgpu::Buffer,
    resolved_depth: &'a wgpu::TextureView,
    shadow_grid: &'a ShadowGrid,
    textures: &[(u32, &'a wgpu::TextureView)],
) -> Vec<wgpu::BindGroupEntry<'a>> {
    let mut entries = vec![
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
            resource: shadow_grid.bits_buffer().as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 3,
            resource: shadow_grid.header_buffer().as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 10,
            resource: shadow_grid.far_buffer().as_entire_binding(),
        },
    ];
    entries.extend(textures.iter().map(|&(binding, view)| wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }));
    entries
}

impl ShadowMask {
    pub fn new(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        uniform_buffer: &wgpu::Buffer,
        resolved_depth: &wgpu::TextureView,
        shadow_grid: &ShadowGrid,
        supersample_edges: bool,
    ) -> Self {
        let module = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Shadow Mask Shader"),
            source: wgpu::ShaderSource::Wgsl(shadow_mask_source().into()),
        });
        let constants = [("SUPERSAMPLE_EDGES", f64::from(u8::from(supersample_edges)))];
        let pipeline = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                cache: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
            })
        };
        let trace_pipeline = pipeline("Shadow Mask Trace Pipeline", "trace");
        let refine_pipeline = pipeline("Shadow Mask Refine Pipeline", "refine");
        let rays_pipeline = pipeline("Shadow Mask Rays Pipeline", "rays");
        let ray_args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Shadow Mask Ray Dispatch"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        });
        let ray_count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow Mask Ray Count"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let terrain_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Terrain Shadow Mask Layout"),
            entries: &[unfilterable_texture(0), unfilterable_texture(1)],
        });
        let size = [config.width, config.height];
        let targets = Self::create_targets(
            device,
            &Pipelines {
                trace: &trace_pipeline,
                refine: &refine_pipeline,
                rays: &rays_pipeline,
                terrain_layout: &terrain_layout,
                ray_args: &ray_args,
                ray_count: &ray_count,
            },
            size,
            uniform_buffer,
            resolved_depth,
            shadow_grid,
        );
        Self {
            trace_pipeline,
            refine_pipeline,
            rays_pipeline,
            rays_bind_group: targets.rays,
            ray_args,
            ray_count,
            terrain_layout,
            trace_bind_group: targets.trace,
            refine_bind_group: targets.refine,
            terrain_bind_group: targets.terrain,
            size,
        }
    }

    fn create_targets(
        device: &wgpu::Device,
        pipelines: &Pipelines,
        size: [u32; 2],
        uniform_buffer: &wgpu::Buffer,
        resolved_depth: &wgpu::TextureView,
        shadow_grid: &ShadowGrid,
    ) -> Targets {
        // Coarse trace target: one sample per 2×2 pixels.
        let raw = create_target(
            device,
            "Shadow Mask Coarse",
            [size[0].div_ceil(2), size[1].div_ceil(2)],
            COARSE_FORMAT,
        );
        let mask = create_target(device, "Shadow Mask", size, FORMAT);
        let trace = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow Mask Trace Bind Group"),
            layout: &pipelines.trace.get_bind_group_layout(0),
            entries: &compute_entries(uniform_buffer, resolved_depth, shadow_grid, &[(4, &raw)]),
        });
        let ray_list = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow Mask Ray List"),
            size: ray_list_capacity(size) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut refine_entries =
            compute_entries(uniform_buffer, resolved_depth, shadow_grid, &[(5, &raw), (6, &mask)]);
        refine_entries.extend([
            wgpu::BindGroupEntry { binding: 7, resource: ray_list.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: pipelines.ray_count.as_entire_binding() },
        ]);
        // `rays` binds everything except the dispatch arguments it reads as
        // its indirect buffer.
        let rays = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow Mask Rays Bind Group"),
            layout: &pipelines.rays.get_bind_group_layout(0),
            entries: &refine_entries,
        });
        // `refine` traces nothing, so it has neither the occupancy bits
        // (binding 2) nor the far height field (binding 10),
        // but it writes the dispatch arguments.
        refine_entries.retain(|entry| entry.binding != 2 && entry.binding != 10);
        refine_entries.push(wgpu::BindGroupEntry {
            binding: 8,
            resource: pipelines.ray_args.as_entire_binding(),
        });
        let refine = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow Mask Refine Bind Group"),
            layout: &pipelines.refine.get_bind_group_layout(0),
            entries: &refine_entries,
        });
        let terrain = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Terrain Shadow Mask Bind Group"),
            layout: pipelines.terrain_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&mask),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(resolved_depth),
                },
            ],
        });
        Targets {
            trace,
            refine,
            rays,
            terrain,
        }
    }

    /// Rebuilds the size-dependent targets; `resolved_depth` must already
    /// have the new surface size.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        uniform_buffer: &wgpu::Buffer,
        resolved_depth: &wgpu::TextureView,
        shadow_grid: &ShadowGrid,
    ) {
        self.size = [config.width, config.height];
        let targets = Self::create_targets(
            device,
            &Pipelines {
                trace: &self.trace_pipeline,
                refine: &self.refine_pipeline,
                rays: &self.rays_pipeline,
                terrain_layout: &self.terrain_layout,
                ray_args: &self.ray_args,
                ray_count: &self.ray_count,
            },
            self.size,
            uniform_buffer,
            resolved_depth,
            shadow_grid,
        );
        self.trace_bind_group = targets.trace;
        self.refine_bind_group = targets.refine;
        self.rays_bind_group = targets.rays;
        self.terrain_bind_group = targets.terrain;
    }

    /// Layout of group 2 of the terrain shading pipelines.
    pub fn terrain_layout(&self) -> &wgpu::BindGroupLayout {
        &self.terrain_layout
    }

    /// Group 2 of the terrain shading pipelines.
    pub fn terrain_bind_group(&self) -> &wgpu::BindGroup {
        &self.terrain_bind_group
    }

    /// Records the trace and edge-refine passes. Must run after the depth
    /// resolve and before the terrain shading pass.
    /// `timestamps` are the query slots for the start and end of the coarse
    /// trace; the later passes end at `TIMESTAMP_PARTS` (GPU profiler).
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: Option<(&wgpu::QuerySet, u32, u32)>,
    ) {
        // Empty ray list: workgroup count x and the pixel count back to 0.
        encoder.clear_buffer(&self.ray_args, 0, Some(4));
        encoder.clear_buffer(&self.ray_count, 0, None);
        let coarse = [self.size[0].div_ceil(2), self.size[1].div_ceil(2)];
        for (i, (label, pipeline, bind_group, size)) in [
            ("Shadow Mask Trace", &self.trace_pipeline, &self.trace_bind_group, coarse),
            ("Shadow Mask Refine", &self.refine_pipeline, &self.refine_bind_group, self.size),
        ]
        .into_iter()
        .enumerate()
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: timestamps.map(|(query_set, start, end)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: (i == 0).then_some(start),
                        end_of_pass_write_index: Some(if i == 0 { end } else { TIMESTAMP_PARTS }),
                    }
                }),
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(WORKGROUP), size[1].div_ceil(WORKGROUP), 1);
        }
        // Only the pixels `refine` listed, packed densely (64 per group).
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Shadow Mask Rays"),
            timestamp_writes: timestamps.map(|(query_set, _, _)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(TIMESTAMP_PARTS + 1),
            }),
        });
        pass.set_pipeline(&self.rays_pipeline);
        pass.set_bind_group(0, &self.rays_bind_group, &[]);
        pass.dispatch_workgroups_indirect(&self.ray_args, 0);
    }

}
