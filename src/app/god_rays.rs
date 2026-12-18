//! Volumetric light shafts ("god rays"), `src/shaders/god_rays.wgsl`.
//!
//! A sun-space occluder map, then three compute passes at a reduced
//! resolution ([`GodRaysResolution`]):
//!
//! 0. `sun_map_main` builds an orthographic "shadow map" seen from the sun
//!    (or moon) out of the voxel shadow grid: one ray per texel falls from
//!    above the highest caster to the first shadow-casting cell
//!    ([`SUN_MAP_SIZE`]² rays, a fraction of a millisecond).
//! 1. `main` marches every view ray through the air and reads that map at
//!    each sample (bilinear PCF, four texel reads instead of a voxel trace).
//!    It writes the in-scattered light and the march distance into the raw
//!    target.
//! 2. `temporal` reprojects last frame's accumulation through the stored march
//!    distance, clips it to the current neighbourhood and blends it with the
//!    new samples, so the few jittered steps per texel converge instead of
//!    crawling with the noise pattern while the camera moves.
//! 3. `denoise` filters the accumulated result spatially (depth-aware) into
//!    the output that the composite pass upsamples and adds to the scene.

use bytemuck::{Pod, Zeroable};

use super::graphics::GodRaysResolution;

/// Camera jumps longer than this (blocks per frame) drop the history.
const TELEPORT_DISTANCE: f32 = 16.0;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Side of the sun-space occluder map in texels (`SUN_MAP_SIZE` in WGSL).
const SUN_MAP_SIZE: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TemporalParams {
    prev_view_proj: [[f32; 4]; 4],
    prev_camera_pos: [f32; 3],
    history_valid: f32,
    /// Frame counter for the march's per-frame jitter.
    frame: f32,
    _pad: [f32; 3],
}

/// Inputs shared by every bind group of the passes.
pub struct GodRaysInputs<'a> {
    pub uniform_buffer: &'a wgpu::Buffer,
    /// Full-resolution, single-sampled scene depth.
    pub depth_view: &'a wgpu::TextureView,
    pub shadow_grid: &'a minerust::render::shadow_grid::ShadowGrid,
}

struct Targets {
    size: [u32; 2],
    history: wgpu::Texture,
    accum: wgpu::Texture,
    output_view: wgpu::TextureView,
    march_bind_group: wgpu::BindGroup,
    temporal_bind_group: wgpu::BindGroup,
    denoise_bind_group: wgpu::BindGroup,
}

struct Pipelines {
    sun_map: wgpu::ComputePipeline,
    sun_map_bind_group: wgpu::BindGroup,
    sun_map_view: wgpu::TextureView,
    march: wgpu::ComputePipeline,
    temporal: wgpu::ComputePipeline,
    denoise: wgpu::ComputePipeline,
    params: wgpu::Buffer,
}

pub struct GodRays {
    pipelines: Pipelines,
    targets: Targets,
    resolution: GodRaysResolution,
    prev_view_proj: glam::Mat4,
    prev_camera_pos: glam::Vec3,
    history_valid: bool,
    frame: u32,
}

impl GodRays {
    pub fn new(
        device: &wgpu::Device,
        inputs: &GodRaysInputs,
        surface_size: [u32; 2],
        resolution: GodRaysResolution,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("God Rays Shader"),
            source: wgpu::ShaderSource::Wgsl(
                minerust::render::shadow_grid::god_rays_source().into(),
            ),
        });
        let pipeline = |label, entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                cache: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
            })
        };
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("God Rays Params"),
            size: std::mem::size_of::<TemporalParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sun_map = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("God Rays Sun Map"),
            size: wgpu::Extent3d {
                width: SUN_MAP_SIZE,
                height: SUN_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sun_map_view = sun_map.create_view(&wgpu::TextureViewDescriptor::default());
        let sun_map_pipeline = pipeline("God Rays Sun Map Pipeline", "sun_map_main");
        let sun_map_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("God Rays Sun Map Bind Group"),
            layout: &sun_map_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: inputs.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: inputs.shadow_grid.bits_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: inputs.shadow_grid.header_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&sun_map_view),
                },
            ],
        });
        let pipelines = Pipelines {
            sun_map: sun_map_pipeline,
            sun_map_bind_group,
            sun_map_view,
            march: pipeline("God Rays March Pipeline", "main"),
            temporal: pipeline("God Rays Temporal Pipeline", "temporal"),
            denoise: pipeline("God Rays Denoise Pipeline", "denoise"),
            params,
        };
        Self {
            targets: pipelines.create_targets(device, inputs, surface_size, resolution),
            pipelines,
            resolution,
            prev_view_proj: glam::Mat4::IDENTITY,
            prev_camera_pos: glam::Vec3::ZERO,
            history_valid: false,
            frame: 0,
        }
    }

    pub fn resolution(&self) -> GodRaysResolution {
        self.resolution
    }

    /// Recreates the targets for a new surface size and drops the history.
    pub fn resize(&mut self, device: &wgpu::Device, inputs: &GodRaysInputs, surface_size: [u32; 2]) {
        self.targets = self.pipelines.create_targets(device, inputs, surface_size, self.resolution);
        self.history_valid = false;
    }

    /// Filtered shafts, read by the composite pass.
    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.targets.output_view
    }

    /// Records the three passes and the history copy. `timestamps` are the
    /// query indices written at the start of the march and the end of the
    /// denoise pass.
    pub fn encode(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: glam::Mat4,
        camera_pos: glam::Vec3,
        timestamps: Option<(&wgpu::QuerySet, u32, u32)>,
    ) {
        let teleported = self.prev_camera_pos.distance(camera_pos) > TELEPORT_DISTANCE;
        let params = TemporalParams {
            prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
            prev_camera_pos: self.prev_camera_pos.to_array(),
            history_valid: if self.history_valid && !teleported { 1.0 } else { 0.0 },
            frame: (self.frame % 4096) as f32,
            _pad: [0.0; 3],
        };
        queue.write_buffer(&self.pipelines.params, 0, bytemuck::bytes_of(&params));
        self.prev_view_proj = view_proj;
        self.prev_camera_pos = camera_pos;
        self.history_valid = true;
        self.frame = self.frame.wrapping_add(1);

        let [width, height] = self.targets.size;
        let groups = (width.div_ceil(8), height.div_ceil(8));
        let run = |encoder: &mut wgpu::CommandEncoder,
                   label,
                   pipeline,
                   bind_group,
                   begin: Option<u32>,
                   end: Option<u32>| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: timestamps.and_then(|(query_set, _, _)| {
                    (begin.is_some() || end.is_some()).then_some(wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: begin,
                        end_of_pass_write_index: end,
                    })
                }),
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        };
        let (begin, end) = timestamps.map_or((None, None), |(_, b, e)| (Some(b), Some(e)));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("God Rays Sun Map Pass"),
                timestamp_writes: timestamps.map(|(query_set, _, _)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: begin,
                        end_of_pass_write_index: None,
                    }
                }),
            });
            pass.set_pipeline(&self.pipelines.sun_map);
            pass.set_bind_group(0, &self.pipelines.sun_map_bind_group, &[]);
            let groups = SUN_MAP_SIZE.div_ceil(8);
            pass.dispatch_workgroups(groups, groups, 1);
        }
        run(
            encoder,
            "God Rays March Pass",
            &self.pipelines.march,
            &self.targets.march_bind_group,
            None,
            None,
        );
        run(
            encoder,
            "God Rays Temporal Pass",
            &self.pipelines.temporal,
            &self.targets.temporal_bind_group,
            None,
            None,
        );
        encoder.copy_texture_to_texture(
            self.targets.accum.as_image_copy(),
            self.targets.history.as_image_copy(),
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        run(
            encoder,
            "God Rays Denoise Pass",
            &self.pipelines.denoise,
            &self.targets.denoise_bind_group,
            None,
            end,
        );
    }
}

impl Pipelines {
    fn create_targets(
        &self,
        device: &wgpu::Device,
        inputs: &GodRaysInputs,
        surface_size: [u32; 2],
        resolution: GodRaysResolution,
    ) -> Targets {
        let divisor = resolution.divisor();
        let size = [
            surface_size[0].div_ceil(divisor).max(1),
            surface_size[1].div_ceil(divisor).max(1),
        ];
        let texture = |label| {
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
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let raw = texture("God Rays Raw");
        let history = texture("God Rays History");
        let accum = texture("God Rays Accumulated");
        let output = texture("God Rays Output");
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let (raw_view, history_view, accum_view, output_view) =
            (view(&raw), view(&history), view(&accum), view(&output));

        let texture_entry = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let uniforms = wgpu::BindGroupEntry {
            binding: 0,
            resource: inputs.uniform_buffer.as_entire_binding(),
        };
        let params = wgpu::BindGroupEntry {
            binding: 9,
            resource: self.params.as_entire_binding(),
        };
        let march_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("God Rays March Bind Group"),
            layout: &self.march.get_bind_group_layout(0),
            entries: &[
                uniforms.clone(),
                texture_entry(1, inputs.depth_view),
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: inputs.shadow_grid.bits_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: inputs.shadow_grid.header_buffer().as_entire_binding(),
                },
                texture_entry(4, &raw_view),
                texture_entry(11, &self.sun_map_view),
                params.clone(),
            ],
        });
        let temporal_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("God Rays Temporal Bind Group"),
            layout: &self.temporal.get_bind_group_layout(0),
            entries: &[
                uniforms,
                texture_entry(5, &raw_view),
                texture_entry(7, &history_view),
                texture_entry(8, &accum_view),
                params,
            ],
        });
        let denoise_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("God Rays Denoise Bind Group"),
            layout: &self.denoise.get_bind_group_layout(0),
            entries: &[texture_entry(5, &accum_view), texture_entry(6, &output_view)],
        });
        Targets {
            size,
            history,
            accum,
            output_view,
            march_bind_group,
            temporal_bind_group,
            denoise_bind_group,
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sun_map_size_matches_shader() {
        let shader = include_str!("../shaders/god_rays.wgsl");
        assert!(shader.contains(&format!("const SUN_MAP_SIZE: u32 = {}u;", super::SUN_MAP_SIZE)));
    }
}
