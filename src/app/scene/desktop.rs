//! The full renderer: depth prepass, ray-marched sun shadows, deferred GI,
//! voxel reflections, god rays, TAA, bloom and auto exposure.

use minerust::{OutlineVertex, Vertex};

use super::{SceneFrame, SceneInit, SceneSetup, create_menu_background_texture};
use crate::app::graphics::{self, WaterQuality};
use crate::app::{gi, god_rays, post, shadow_mask};
use crate::app::state::{State, depth_resolve_source};
use crate::logger::{LogLevel, log};

pub(super) fn create_ssr_targets(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let size = wgpu::Extent3d {
        width: config.width,
        height: config.height,
        depth_or_array_layers: 1,
    };

    let color_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("SSR Color Texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

    (color_texture, color_view)
}

pub(super) fn create_ssr_hiz_targets(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
) -> (wgpu::Texture, wgpu::TextureView, Vec<wgpu::TextureView>, [u32; 2]) {
    let size = [config.width, config.height];
    // Water reflections only read the resolved full-resolution depth.
    // r: nearest depth, g: that sample's face normal code (see
    // depth_resolve.wgsl), read by the shadow mask and the GI.
    let mip_level_count = 1;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("SSR Hi-Z Texture"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg32Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let mips = (0..mip_level_count)
        .map(|level| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&format!("SSR Hi-Z Mip View {level}")),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    (texture, view, mips, size)
}

/// GPU resources of the full renderer.
pub struct Scene {
    /// Main opaque terrain render pipeline.
    pub render_pipeline: wgpu::RenderPipeline,
    /// Terrain pipeline for alpha-tested blocks (leaves, dead bushes).
    pub cutout_pipeline: wgpu::RenderPipeline,
    /// Depth-only prepass of opaque terrain (no fragment shader).
    pub terrain_depth_pipeline: wgpu::RenderPipeline,
    /// Depth prepass of alpha-tested terrain (alpha test only).
    pub terrain_depth_cutout_pipeline: wgpu::RenderPipeline,
    /// Deferred sun-shadow mask traced between the prepass and shading.
    pub shadow_mask: shadow_mask::ShadowMask,
    /// Deferred, denoised one-bounce GI (group 3 of the terrain pipelines).
    pub gi: gi::Gi,
    /// Legacy vertex-input pipeline used only by dynamic player models.
    pub player_model_pipeline: wgpu::RenderPipeline,
    /// Water-only translucent pipeline (writes depth; glass is discarded).
    pub water_pipeline: wgpu::RenderPipeline,
    /// Glass-only translucent pipeline (read-only depth, drawn after water).
    pub glass_pipeline: wgpu::RenderPipeline,
    /// 3-D block outline overlay pipeline.
    pub outline_pipeline: wgpu::RenderPipeline,
    /// Sun disc render pipeline.
    pub sun_pipeline: wgpu::RenderPipeline,
    /// Sky background render pipeline.
    pub sky_pipeline: wgpu::RenderPipeline,
    /// Full-screen composite pipeline that resolves MSAA and applies post-FX.
    pub composite_pipeline: wgpu::RenderPipeline,
    /// Compute pipeline that resolves the MSAA depth buffer in one pass into
    /// the full-resolution nearest depth (`ssr_hiz`) and the half-resolution
    /// Hi-Z seed.
    pub depth_resolve_pipeline: wgpu::ComputePipeline,
    /// Bind group for the water pass (opaque scene color + sampler).
    pub water_bind_group: wgpu::BindGroup,
    /// Layout of `water_bind_group`; kept alive so the bind group can be rebuilt
    /// when the window resizes.
    pub water_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group for the composite pass (scene color + SSR resources).
    /// One per TAA history parity (`PostFx::output_index`).
    pub composite_bind_groups: [wgpu::BindGroup; 2],
    /// TAA, bloom and auto exposure.
    pub post: post::PostFx,
    /// Bind group for the main-menu background image composite pass.
    pub menu_composite_bind_group: wgpu::BindGroup,
    /// Bind group for the depth-resolve compute pass.
    pub depth_resolve_bind_group: wgpu::BindGroup,
    /// Non-linear (sRGB) depth buffer view used by the main render pass.
    pub depth_texture: wgpu::TextureView,
    /// Prepass face normals (`State::create_normal_target`).
    pub normal_target: wgpu::TextureView,
    /// MSAA resolve target view (matches the surface format).
    pub msaa_texture_view: wgpu::TextureView,
    /// Samples per pixel of the main color/depth targets, fixed at startup
    /// from the anti-aliasing option (1 = anti-aliasing off).
    pub msaa_samples: u32,
    /// Intermediate scene color texture rendered into before compositing.
    pub scene_color_view: wgpu::TextureView,
    /// Static menu background image texture loaded from `assets/menu.png`.
    #[allow(dead_code)]
    pub menu_background_texture: wgpu::Texture,
    /// View of `menu_background_texture`.
    pub menu_background_view: wgpu::TextureView,
    /// Color texture used as the SSR source (previous-frame or resolved).
    pub ssr_color_texture: wgpu::Texture,
    /// View of `ssr_color_texture`.
    pub ssr_color_view: wgpu::TextureView,
    /// Full-resolution minimum-depth pyramid used by realistic water SSR.
    pub ssr_hiz_texture: wgpu::Texture,
    /// Full-mip view sampled by the water fragment shader.
    pub ssr_hiz_view: wgpu::TextureView,
    /// Single-mip views used as compute storage outputs and inputs.
    pub ssr_hiz_mips: Vec<wgpu::TextureView>,
    /// Full-resolution dimensions of the SSR Hi-Z base level.
    pub ssr_hiz_size: [u32; 2],
    /// Volumetric light shafts, added by the composite pass.
    pub god_rays: god_rays::GodRays,
    /// Sampler used when reading SSR textures in the water and composite passes.
    pub ssr_sampler: wgpu::Sampler,
    /// Full Hi-Z mip-chain texture (R32Float, one mip per halving).
    pub hiz_texture: wgpu::Texture,
    /// View of the full Hi-Z mip chain (used by the culling shader).
    pub hiz_view: wgpu::TextureView,
    /// One view per mip level of `hiz_texture` (used as compute shader outputs).
    pub hiz_mips: Vec<wgpu::TextureView>,
    /// Compute pipeline that downsamples the depth buffer into the Hi-Z pyramid.
    pub hiz_pipeline: wgpu::ComputePipeline,
    /// One bind group per mip-to-mip downsampling step.
    pub hiz_bind_groups: Vec<wgpu::BindGroup>,
    /// Layout shared by all `hiz_bind_groups`.
    pub hiz_bind_group_layout: wgpu::BindGroupLayout,
    /// Half-resolution pixel dimensions of the Hi-Z base level.
    pub hiz_size: [u32; 2],
    /// Whether the pyramid has been produced for the current world and surface.
    pub hiz_valid: bool,
    /// Voxel occupancy window used to ray-march sun shadows.
    pub shadow_grid: minerust::render::shadow_grid::ShadowGrid,
    /// Whether the GPU supports `multi_draw_indirect_count`; falls back to a
    /// fixed draw-count path when `false`.
    pub supports_indirect_count: bool,
}

/// The HUD has passes of its own, without a depth buffer.
pub fn hud_depth_stencil() -> Option<wgpu::DepthStencilState> {
    None
}

impl Scene {
    /// Creates every render target, pipeline and bind group of the renderer
    /// and wires the Hi-Z pyramid to the culling pass of `init`'s terrain.
    pub fn new(init: SceneInit<'_>) -> SceneSetup {
        let SceneInit {
            adapter,
            device,
            queue,
            config,
            graphics,
            uniform_buffer,
            texture_view,
            texture_sampler,
            quad_bind_group_layout,
            indirect_manager,
            water_indirect_manager,
        } = init;
        let surface_format = config.format;
        // The scene is rendered in linear half-float HDR and tone-mapped to
        // the surface by the composite pass.
        let hdr_format = wgpu::TextureFormat::Rgba16Float;
        let supports_indirect_count =
            device.features().contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
        let requested_samples = graphics.anti_aliasing.sample_count();
        let samples_supported = |format: wgpu::TextureFormat| {
            adapter
                .get_texture_format_features(format)
                .flags
                .sample_count_supported(requested_samples)
        };
        // 1 and 4 are always available; other counts depend on the adapter
        // (and on TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES being enabled).
        let msaa_sample_count = if matches!(requested_samples, 1 | 4)
            || (device
                .features()
                .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
                && samples_supported(hdr_format)
                && samples_supported(wgpu::TextureFormat::Depth32Float))
        {
            requested_samples
        } else {
            log(
                LogLevel::Warning,
                &format!("{requested_samples}x MSAA is not supported here; using 4x"),
            );
            4
        };

        // A multisampled Depth32Float texture is used for all geometry passes
        // (terrain, water, sun, sky).  A separate single-sampled depth texture
        // is used for SSR so that the water shader can sample the opaque scene
        // depth at full precision.
        let depth_texture = Self::create_depth_texture(device, config, msaa_sample_count);
        let normal_target = Self::create_normal_target(device, config, msaa_sample_count);
        let msaa_texture_view =
            Self::create_msaa_texture(device, config, hdr_format, msaa_sample_count);

        // ------------------------------------------------------------------ //
        // Shader compilation
        // ------------------------------------------------------------------ //

        // All shaders are embedded at compile time via `include_str!` so no
        // file-system access is required at runtime.

        let hiz_shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Hi-Z Shader"),
            // Downsamples the depth buffer into a mip chain for GPU occlusion culling.
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/hiz.wgsl").into()),
        });
        let terrain_shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Terrain Shader"),
            // Main opaque geometry pass: texture atlas lookup and lighting.
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/terrain.wgsl").into()),
        });
        let water_shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Water Shader"),
            // Translucent water pass: SSR, refraction and Fresnel blend.
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/water.wgsl").into()),
        });
        let outline_shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Outline Shader"),
            // Draws the targeted block outline in world space.
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/outline.wgsl").into()),
        });
        let sun_shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Sun Shader"),
            // Renders the sun / moon disc billboard oriented toward the camera.
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/sun.wgsl").into()),
        });
        let sky_shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Sky Shader"),
            // Procedural sky dome rendered at the far plane; uses
            // `LessEqual` depth compare so it appears behind all geometry.
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/sky.wgsl").into()),
        });

        // Bilinear at every level: material layers (normals, roughness,
        // emission, details) must not snap between texels like the albedo.
        // One filtered fetch replaces four `textureLoad`s and a manual lerp.
        let material_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Material Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 1,
            ..Default::default()
        });

        // ------------------------------------------------------------------ //
        // Bind group layouts
        // ------------------------------------------------------------------ //

        // Layout shared by the terrain, sky, and sun pipelines.
        // Bindings:
        //   0 – Uniforms (vertex + fragment)
        //   1 – Texture atlas array (fragment)
        //   2 – Atlas sampler (fragment)
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("uniform_bind_group_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX
                            | wgpu::ShaderStages::FRAGMENT
                            | wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // 3 – Voxel sun-shadow occupancy bits (fragment)
                    // 4 – Shadow grid header and slot table (fragment; the
                    //     vertex stage reads baked model quads from it)
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 5 – Bilinear material sampler (fragment)
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let shadow_grid = minerust::render::shadow_grid::ShadowGrid::new(device);

        // ------------------------------------------------------------------ //
        // SSR (Screen-Space Reflections) targets
        // ------------------------------------------------------------------ //

        // Resolve opaque color for water refraction/reflection and create the
        // full-resolution depth pyramid used by realistic screen-space reflections.
        let (ssr_color_texture, ssr_color_view) =
            create_ssr_targets(device, config, hdr_format);
        let (ssr_hiz_texture, ssr_hiz_view, ssr_hiz_mips, ssr_hiz_size) =
            create_ssr_hiz_targets(device, config);
        // Deferred sun shadows, traced from the resolved depth above.
        let shadow_mask = shadow_mask::ShadowMask::new(
            device,
            config,
            uniform_buffer,
            &ssr_hiz_view,
            &shadow_grid,
            graphics.anti_aliasing != graphics::AntiAliasing::Taa,
        );
        // Deferred GI, traced from the same resolved depth.
        let gi = gi::Gi::new(
            device,
            config,
            &gi::GiInputs {
                uniform_buffer,
                resolved_depth: &ssr_hiz_view,
                shadow_grid: &shadow_grid,
                texture_atlas: texture_view,
                texture_sampler,
            },
        );

        // Keep the existing nearest-neighbor sampling of opaque scene color.
        let ssr_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("SSR Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // ------------------------------------------------------------------ //
        // Water bind group layout & bind group
        // ------------------------------------------------------------------ //

        // Extends the base uniform/atlas layout with SSR bindings:
        //   8 – SSR color texture (fragment)
        //   10 – SSR sampler       (fragment)
        //   13 – full-resolution non-filterable scene depth (fragment)
        //   14 – voxel occupancy bits for reflection rays (fragment)
        //   15 – voxel grid header / slot table (fragment)
        //   16 – full-range far height field (fragment)
        //   17 – far-column top/wall materials (fragment)
        let water_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("water_bind_group_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // SSR color – the opaque scene rendered before the water pass.
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // SSR sampler – nearest neighbor for correct texel fetches.
                    wgpu::BindGroupLayoutEntry {
                        binding: 10,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 13,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 14,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 15,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 16,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 17,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let water_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &water_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(texture_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&ssr_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&ssr_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&ssr_hiz_view),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: shadow_grid.bits_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: shadow_grid.header_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: shadow_grid.far_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: shadow_grid.far_material_buffer().as_entire_binding(),
                },
            ],
            label: Some("water_bind_group"),
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &uniform_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(texture_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: shadow_grid.bits_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: shadow_grid.header_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&material_sampler),
                },
            ],
            label: Some("uniform_bind_group"),
        });

        // ------------------------------------------------------------------ //
        // Pipeline layouts
        // ------------------------------------------------------------------ //

        // Terrain / sky / sun / crosshair all share the same uniform layout.
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Render Pipeline Layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
        });

        let terrain_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Terrain Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&uniform_bind_group_layout),
                    Some(quad_bind_group_layout),
                    Some(shadow_mask.terrain_layout()),
                    Some(gi.terrain_layout()),
                ],
                immediate_size: 0,
            });

        let terrain_depth_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Terrain Depth Prepass Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&uniform_bind_group_layout),
                    Some(quad_bind_group_layout),
                ],
                immediate_size: 0,
            });

        let water_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Water Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&water_bind_group_layout),
                    Some(quad_bind_group_layout),
                ],
                immediate_size: 0,
            });

        // ------------------------------------------------------------------ //
        // Render pipelines
        // ------------------------------------------------------------------ //

        // --- Terrain depth prepass ---
        // Depth and face normal, so the shadow mask and GI can be traced for
        // exactly the visible pixels before shading. Opaque blocks only write
        // their normal; alpha-tested blocks also run the alpha test.
        let make_terrain_depth_pipeline = |label: &str, fragment_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&terrain_depth_pipeline_layout),
                cache: None,
                vertex: wgpu::VertexState {
                    module: &terrain_shader,
                    entry_point: Some("vs_depth"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &terrain_shader,
                    entry_point: Some(fragment_entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R16Uint,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
            })
        };
        let terrain_depth_pipeline =
            make_terrain_depth_pipeline("Terrain Depth Prepass Pipeline", "fs_depth_normal");
        let terrain_depth_cutout_pipeline =
            make_terrain_depth_pipeline("Terrain Cutout Depth Prepass Pipeline", "fs_depth_cutout");

        // --- Terrain shading ---
        // Runs after the depth prepass with an `Equal` test and no depth
        // writes: every terrain sample is shaded exactly once, early-Z stays
        // on, and alpha-tested blocks need no `discard` (their cut-out
        // texels never reached the depth buffer). Both pipelines use
        // `fs_opaque`; they stay separate because they draw separate lists.
        // Back-face culled, 4× MSAA.
        let make_terrain_pipeline = |label: &str, fragment_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&terrain_pipeline_layout),
                cache: None,
                vertex: wgpu::VertexState {
                    module: &terrain_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &terrain_shader,
                    entry_point: Some(fragment_entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Equal),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
            })
        };
        let render_pipeline = make_terrain_pipeline("Terrain Opaque Pipeline", "fs_opaque");
        let cutout_pipeline = make_terrain_pipeline("Terrain Cutout Pipeline", "fs_opaque");

        let player_model_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Player Model Pipeline"),
                layout: Some(&pipeline_layout),
                cache: None,
                vertex: wgpu::VertexState {
                    module: &terrain_shader,
                    entry_point: Some("vs_legacy"),
                    compilation_options: Default::default(),
                    buffers: &[Some(Vertex::desc())],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &terrain_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: hdr_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: msaa_sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
            });

        // --- Water then glass (translucent) ---
        // Same geometry is drawn twice: water first (writes depth so later
        // draws cannot punch through it), then glass (read-only depth, back
        // faces culled). Mixing them in one unsorted pass caused far water to
        // overwrite near glass and double-sided glass to flicker.
        let make_translucent_pipeline =
            |label: &str, entry: &str, cull: Option<wgpu::Face>, depth_write: bool| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&water_pipeline_layout),
                    cache: None,
                    vertex: wgpu::VertexState {
                        module: &water_shader,
                        entry_point: Some("vs_water"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &water_shader,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: hdr_format,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: cull,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(depth_write),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: msaa_sample_count,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    multiview_mask: None,
                })
            };
        // No back-face culling: the underside of the water surface must stay
        // visible when the camera is submerged.
        let water_pipeline =
            make_translucent_pipeline("Water Pipeline", "fs_water", None, true);
        let glass_pipeline = make_translucent_pipeline(
            "Glass Pipeline",
            "fs_glass",
            Some(wgpu::Face::Back),
            false,
        );

        // --- Block outline overlay ---
        // Alpha-blended line list drawn on top of the scene for the block
        // currently under the crosshair.
        let outline_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Outline Pipeline"),
            layout: Some(&pipeline_layout),
            cache: None,
            vertex: wgpu::VertexState {
                module: &outline_shader,
                entry_point: Some("vs_outline"),
                compilation_options: Default::default(),
                buffers: &[Some(OutlineVertex::desc())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &outline_shader,
                entry_point: Some("fs_outline"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                // Pull the outline slightly toward the camera so coplanar
                // block edges do not z-fight with glass/terrain faces.
                bias: wgpu::DepthBiasState {
                    constant: -1,
                    slope_scale: -1.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
        });

        // --- Sun / Moon billboard ---
        // Two instanced quads in world space (sun, moon); premultiplied alpha
        // (opaque disc, additive corona) and depth-tested without depth write
        // so the disc clips correctly behind terrain.
        let sun_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Sun Pipeline"),
            layout: Some(&pipeline_layout),
            cache: None,
            vertex: wgpu::VertexState {
                module: &sun_shader,
                entry_point: Some("vs_sun"),
                compilation_options: Default::default(),
                buffers: &[Some(Vertex::desc())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sun_shader,
                entry_point: Some("fs_sun"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
        });

        // --- Sky dome ---
        // Uses `LessEqual` so it renders at depth = 1.0 (the far plane) and
        // appears behind every piece of geometry.  No depth writes so it does
        // not occlude anything.
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Sky Pipeline"),
            layout: Some(&pipeline_layout),
            cache: None,
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[Some(Vertex::desc())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                // `LessEqual` rather than `Less` because the sky sits at
                // exactly depth 1.0 and we want it to pass rather than fail.
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
        });

        // ------------------------------------------------------------------ //
        // Depth-resolve compute pipeline
        // ------------------------------------------------------------------ //

        // After the MSAA opaque pass we resolve the multisampled depth buffer
        // directly into the half-resolution conservative Hi-Z seed.
        // The water shader reads opaque color and needs no depth copy.
        let depth_resolve_shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Depth Resolve Shader"),
            source: wgpu::ShaderSource::Wgsl(depth_resolve_source(msaa_sample_count).into()),
        });
        let depth_resolve_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Depth Resolve Bind Group Layout"),
                entries: &[
                    // 2 – full-resolution nearest depth and its face normal
                    //     (`ssr_hiz` texture)
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: msaa_sample_count > 1,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rg32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: msaa_sample_count > 1,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let depth_resolve_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Depth Resolve Pipeline Layout"),
                bind_group_layouts: &[Some(&depth_resolve_bind_group_layout)],
                immediate_size: 0,
            });
        let depth_resolve_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Depth Resolve Pipeline"),
                layout: Some(&depth_resolve_pipeline_layout),
                cache: None,
                module: &depth_resolve_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
            });

        // ------------------------------------------------------------------ //
        // God rays: volumetric light shafts (march, temporal, denoise)
        // ------------------------------------------------------------------ //
        let god_rays = god_rays::GodRays::new(
            device,
            &god_rays::GodRaysInputs {
                uniform_buffer,
                depth_view: &ssr_hiz_view,
                shadow_grid: &shadow_grid,
            },
            [config.width, config.height],
            graphics.god_rays,
        );

        // ------------------------------------------------------------------ //
        // Composite pipeline (post-processing blit)
        // ------------------------------------------------------------------ //

        // After all scene passes have written to `scene_color_view`, the
        // composite pass applies any post-processing (e.g., underwater fog,
        // vignette) and blits the result to the swap-chain surface.
        let composite_shader = minerust::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Composite Shader"),
            source: wgpu::ShaderSource::Wgsl(post::composite_source().into()),
        });

        // Intermediate single-sampled color target.  All MSAA-resolved
        // geometry ends up here before the final composite blit.
        let scene_color_view = create_scene_color(device, config, &msaa_texture_view);
        let (menu_background_texture, menu_background_view) =
            create_menu_background_texture(device, queue);

        let composite_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Composite Bind Group Layout"),
                entries: &[
                    // Uniforms for the composite shader (camera, time, underwater flag, etc.)
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // The resolved scene color to be composited onto the swap-chain.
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
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // Reduced-resolution ray-marched god rays (bilateral upsampled).
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // Full-resolution depth for bilateral god-rays upsampling.
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // Bloom result (post.rs).
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // Auto exposure state (post.rs).
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let post = post::PostFx::new(
            device,
            config,
            &scene_color_view,
            &post::TaaInputs {
                resolved_depth: &ssr_hiz_view,
                uniform_buffer,
                god_rays: god_rays.output_view(),
            },
            graphics.anti_aliasing == graphics::AntiAliasing::Taa,
        );
        let composite_inputs = CompositeInputs {
            uniform_buffer,
            god_rays: god_rays.output_view(),
            resolved_depth: &ssr_hiz_view,
            post: &post,
        };
        let [scene_a, scene_b] = post.scene_views(&scene_color_view);
        let composite_bind_groups = [scene_a, scene_b].map(|scene| {
            create_composite_bind_group(
                device,
                &composite_bind_group_layout,
                scene,
                &composite_inputs,
            )
        });
        let menu_composite_bind_group = create_composite_bind_group(
            device,
            &composite_bind_group_layout,
            &menu_background_view,
            &composite_inputs,
        );
        let composite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Composite Pipeline Layout"),
                bind_group_layouts: &[Some(&composite_bind_group_layout)],
                immediate_size: 0,
            });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Composite Pipeline"),
            layout: Some(&composite_pipeline_layout),
            cache: None,
            vertex: wgpu::VertexState {
                module: &composite_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[], // full-screen triangle from vertex index
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[(
                        "GOD_RAYS_IN_TAA",
                        if post.taa_enabled() { 1.0 } else { 0.0 },
                    )],
                    ..Default::default()
                },
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None, // opaque blit – no blending needed
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None, // no depth test for the final blit
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
        });

        // ------------------------------------------------------------------ //
        // Hierarchical-Z (Hi-Z) occlusion buffer
        // ------------------------------------------------------------------ //

        // The Hi-Z buffer is a half-resolution mip-chain of R32Float textures that
        // approximates the scene depth at progressively coarser resolutions.
        // The occlusion-cull compute shader compares each chunk's AABB against
        // the nearest (finest) mip level that covers the AABB's projected
        // screen extent, rejecting chunks whose farthest depth sample is
        // shallower than the depth at that mip level.

        let hiz_size = minerust::render::depth::hiz_base_size([config.width, config.height]);
        let hiz_max_dim = hiz_size[0].max(hiz_size[1]);
        // Number of mip levels needed to downsample to 1×1.
        let hiz_mips_count = hiz_max_dim.ilog2() + 1;

        let hiz_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Hi-Z Texture"),
            size: wgpu::Extent3d {
                width: hiz_size[0],
                height: hiz_size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: hiz_mips_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING   // written by compute
                | wgpu::TextureUsages::TEXTURE_BINDING, // read by compute & cull
            view_formats: &[],
        });

        // Full-mip view used when the cull shader needs to sample any level.
        let hiz_view = hiz_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Individual single-mip views used as the source/destination pair in
        // each Hi-Z downsampling dispatch.
        let hiz_mips = (0..hiz_mips_count)
            .map(|i| {
                hiz_texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(&format!("Hi-Z Mip View {}", i)),
                    base_mip_level: i,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect::<Vec<_>>();

        // Hi-Z compute bind group layout.
        // Binding 0 – read from mip N (Texture2D<f32>, non-filterable)
        // Binding 1 – write to mip N+1 (StorageTexture WriteOnly R32Float)
        let hiz_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Hi-Z Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            // Non-filterable because we take the maximum of a 2×2
                            // region manually in the shader (conservative depth).
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        let hiz_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Hi-Z Pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Hi-Z Pipeline Layout"),
                    bind_group_layouts: &[Some(&hiz_bind_group_layout)],
                    immediate_size: 0,
                }),
            ),
            module: &hiz_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // One bind group per adjacent mip pair (N → N+1).  At runtime we
        // dispatch the Hi-Z pipeline once per bind group in descending-resolution
        // order to build the full mip chain.
        let hiz_bind_groups = (0..hiz_mips_count - 1)
            .map(|i| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("Hi-Z Bind Group {}", i)),
                    layout: &hiz_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&hiz_mips[i as usize]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &hiz_mips[(i + 1) as usize],
                            ),
                        },
                    ],
                })
            })
            .collect::<Vec<_>>();

        let depth_resolve_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Depth Resolve Bind Group"),
            layout: &depth_resolve_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&depth_texture),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hiz_mips[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&ssr_hiz_mips[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&normal_target),
                },
            ],
        });

        // One cull bind group reads shared metadata and writes both command
        // streams, so the AABB/Hi-Z test runs once per subchunk.
        indirect_manager.update_bind_group(device, &hiz_view, water_indirect_manager);
        let scene = Self {
            render_pipeline, cutout_pipeline, terrain_depth_pipeline, terrain_depth_cutout_pipeline, shadow_mask, gi, player_model_pipeline, water_pipeline, glass_pipeline, outline_pipeline, sun_pipeline, sky_pipeline, composite_pipeline, depth_resolve_pipeline, water_bind_group, water_bind_group_layout, composite_bind_groups, post, menu_composite_bind_group, depth_resolve_bind_group, depth_texture, normal_target, msaa_texture_view, msaa_samples: msaa_sample_count, scene_color_view, menu_background_texture, menu_background_view, ssr_color_texture, ssr_color_view, ssr_hiz_texture, ssr_hiz_view, ssr_hiz_mips, ssr_hiz_size, god_rays, ssr_sampler, hiz_texture, hiz_view, hiz_mips, hiz_pipeline, hiz_bind_groups, hiz_bind_group_layout, hiz_size, hiz_valid: false, shadow_grid, supports_indirect_count,
        };
        SceneSetup { scene, uniform_bind_group_layout, uniform_bind_group }
    }

    /// Sub-pixel camera offset of this frame (identity without TAA).
    pub fn next_jitter(&mut self, config: &wgpu::SurfaceConfiguration) -> glam::Mat4 {
        self.post.next_jitter(config.width, config.height)
    }

    /// Whether temporal anti-aliasing is running (fixed at startup).
    pub fn taa_enabled(&self) -> bool {
        self.post.taa_enabled()
    }

    /// Samples per pixel of the scene targets.
    pub fn sample_count(&self) -> u32 {
        self.msaa_samples
    }

    /// Resolution setting of the light shafts, for the debug overlay.
    pub fn god_rays_label(&self) -> &'static str {
        self.god_rays.resolution().key()
    }

    /// Pixel size the world is rendered at.
    pub fn render_size(&self, config: &wgpu::SurfaceConfiguration) -> [u32; 2] {
        [config.width, config.height]
    }

    /// Forgets everything remembered from earlier frames (the world changed).
    pub fn reset_history(&mut self) {
        self.post.reset_history();
        self.hiz_valid = false;
    }

    /// Holds the current exposure (benchmarks).
    pub fn freeze_exposure(&mut self, frozen: bool) {
        self.post.exposure_frozen = frozen;
    }

    /// Creates a (possibly multisampled) depth texture and returns a view into it.
    ///
    /// The texture uses `Depth32Float` for maximum precision, which is
    /// required for the Hi-Z chain (which stores raw floating-point depth
    /// values rather than normalized integers).
    ///
    /// # Parameters
    /// - `device`       – Active wgpu logical device.
    /// - `config`       – Current surface configuration; width/height are read
    ///                    from here so the depth texture always matches the
    ///                    swap-chain resolution.
    /// - `sample_count` – Number of MSAA samples.  Pass `1` for a
    ///                    single-sampled texture (e.g., SSR targets) or `4`
    ///                    for the main multisampled depth buffer.
    ///
    /// # Returns
    /// A `TextureView` wrapping the newly created depth texture.
    pub fn create_depth_texture(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        sample_count: u32,
    ) -> wgpu::TextureView {
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            // `TEXTURE_BINDING` is needed so the depth-resolve shader can read
            // the multisampled depth as a texture.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        depth_texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Prepass code of the depth prepass (`prepass_code` in terrain.wgsl:
    /// 1 + index into NORMALS in bits 0..3, the atlas layer above, 0 where
    /// no terrain was drawn), at the scene's
    /// sample count. The depth resolve copies the nearest sample's code next
    /// to the resolved depth, so the shadow mask and GI use exact normals
    /// instead of reconstructing them from depth differences (which fails
    /// on distant blocks only a pixel or two wide).
    pub fn create_normal_target(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        sample_count: u32,
    ) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Prepass Normal Target"),
                size: wgpu::Extent3d {
                    width: config.width,
                    height: config.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R16Uint,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Creates a multisampled color texture used as the MSAA render target.
    ///
    /// All geometry passes render into this texture.  At the end of each frame
    /// it is resolved to the single-sampled `scene_color_view` (and
    /// ultimately to the swap-chain surface) by the wgpu resolve attachment
    /// mechanism.
    ///
    /// # Parameters
    /// - `device`       – Active wgpu logical device.
    /// - `config`       – Current surface configuration.
    /// - `format`       – Surface pixel format (sRGB if available).
    /// - `sample_count` – Number of MSAA samples (typically 4).
    ///
    /// # Returns
    /// A `TextureView` wrapping the newly created MSAA color texture.
    pub fn create_msaa_texture(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> wgpu::TextureView {
        let msaa_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MSAA Texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            // A render attachment; with a single sample it is copied instead
            // of resolved after the opaque pass and read directly by the
            // post passes (`create_scene_color`).
            usage: if sample_count == 1 {
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            },
            view_formats: &[],
        });
        msaa_texture.create_view(&wgpu::TextureViewDescriptor::default())
    }
}

/// The finished HDR scene (opaque and water) the post passes read: the
/// resolve target of the transparent pass with MSAA, otherwise the
/// single-sampled color target itself, which saves a full-screen copy.
fn create_scene_color(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
    color_target: &wgpu::TextureView,
) -> wgpu::TextureView {
    if color_target.texture().sample_count() == 1 {
        return color_target.clone();
    }
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("Scene Color Texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

// Keep all HUD query slots current even when a GPU stage is disabled.
fn write_empty_gpu_interval(
    encoder: &mut wgpu::CommandEncoder,
    query_set: Option<&wgpu::QuerySet>,
    start: u32,
    end: u32,
) {
    if let Some(query_set) = query_set {
        let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Inactive GPU Stage Timestamps"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(start),
                end_of_pass_write_index: Some(end),
            }),
        });
    }
}

impl State {
    /// Streams changed chunk columns into the sun-shadow voxel grid (a few
    /// per frame, nearest first).
    pub(in crate::app) fn prepare_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        render_world_scene: bool,
        player_cx: i32,
        player_cz: i32,
    ) {
        // ── Sun-shadow voxel grid ─────────────────────────────────────────── //
        // Streams changed chunk columns into the occupancy window (a few
        // per frame, nearest first).
        if render_world_scene {
            let world = self.world.read();
            self.scene.shadow_grid.update(
                &self.queue,
                &world,
                player_cx,
                player_cz,
                self.graphics.shadows,
                self.graphics.water == WaterQuality::Realistic,
            );
            drop(world);
            self.scene.shadow_grid
                .encode_distance_field(&self.queue, encoder);
        }
    }

    /// Culls and draws the world, then composites it (or the menu picture)
    /// onto `view`, the swap-chain image.
    pub(in crate::app) fn encode_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        timestamp_query_set: Option<&wgpu::QuerySet>,
        frame: &SceneFrame,
    ) -> Option<wgpu::RenderPass<'static>> {
        let SceneFrame {
            view_proj,
            view_proj_unjittered,
            inv_view_proj,
            eye_pos,
            sun_dir,
            is_underwater,
            frustum_planes,
            render_world_scene,
            menu_visible,
            menu_uses_world_background,
            outline_index_count,
        } = *frame;

        // ── Sky color interpolation ──────────────────────────────────────── //
        // Three anchor colors (day, sunset, night) are blended based on the
        // sun's Y component so the sky transitions smoothly through the day.
        let day_factor = sun_dir.y.max(0.0).min(1.0); // 1 at noon
        let night_factor = (-sun_dir.y).max(0.0).min(1.0); // 1 at midnight
        let sunset_factor = 1.0 - sun_dir.y.abs(); // 1 at horizon

        let day_sky = (0.53, 0.81, 0.98); // light blue
        let sunset_sky = (1.0, 0.5, 0.2); // orange
        let night_sky = (0.001, 0.001, 0.005); // near-black

        let sky_r: f32 = (day_sky.0 * day_factor
            + sunset_sky.0 * sunset_factor * 0.5
            + night_sky.0 * night_factor)
            .min(1.0);
        let sky_g: f32 = (day_sky.1 * day_factor
            + sunset_sky.1 * sunset_factor * 0.5
            + night_sky.1 * night_factor)
            .min(1.0);
        let sky_b: f32 = (day_sky.2 * day_factor
            + sunset_sky.2 * sunset_factor * 0.5
            + night_sky.2 * night_factor)
            .min(1.0);

        // ── Main camera GPU cull dispatch ─────────────────────────────────── //
        // The indirect manager's compute shader reads the Hi-Z texture and
        // frustum planes to populate per-chunk indirect draw arguments.
        // A zero Hi-Z size makes the compute shader accept every
        // frustum-visible subchunk. F4 uses this to distinguish temporal
        // occlusion artifacts from a meshing-streaming backlog.
        let hiz_size_f = if self.occlusion_culling_enabled && self.scene.hiz_valid {
            [self.scene.hiz_size[0] as f32, self.scene.hiz_size[1] as f32]
        } else {
            [0.0, 0.0]
        };

        self.indirect_manager.flush_slot_clears(&self.queue);
        self.indirect_manager.dispatch_culling(
            encoder,
            &self.queue,
            timestamp_query_set,
            0,
            1,
            &self.water_indirect_manager,
            &view_proj,
            &frustum_planes,
            // The eye, not the feet: back-facing direction culling must use
            // the point the image is actually rendered from.
            eye_pos.into(),
            hiz_size_f,
            [self.config.width as f32, self.config.height as f32],
            // Underwater, terrain beyond this range is already fully fogged.
            if is_underwater > 0.5 {
                minerust::UNDERWATER_RANGE
            } else {
                0.0
            },
        );

        // ── Terrain depth prepass ─────────────────────────────────────────── //
        // Depth only. The resolved depth lets the shadow mask trace one sun
        // ray per visible pixel before any terrain is shaded, and the
        // shading pass then runs with an `Equal` depth test (no overdraw).
        {
            let mut depth_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Terrain Depth Prepass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene.normal_target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.scene.depth_texture,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                // The "opaque" GPU interval spans prepass, depth resolve,
                // shadow mask and shading, i.e. all opaque terrain work.
                timestamp_writes: timestamp_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(22),
                    }
                }),
                ..Default::default()
            });
            depth_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            depth_pass.set_bind_group(1, &self.terrain_quad_bind_group, &[]);
            depth_pass.set_index_buffer(
                self.indirect_manager.quad_index_buffer().slice(..),
                wgpu::IndexFormat::Uint32,
            );
            self.draw_terrain_lists(
                &mut depth_pass,
                &self.scene.terrain_depth_pipeline,
                &self.scene.terrain_depth_cutout_pipeline,
            );
        }

        // ── Depth resolve + Hi-Z + shadow mask ────────────────────────────── //
        // One pass reads every depth sample once and writes both the
        // full-resolution nearest depth (shadow mask, god rays, water,
        // composite) and the Hi-Z seed. Culling at the start of this frame
        // read the previous pyramid; this one is consumed next frame.
        if render_world_scene {
            let mut depth_resolve_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Depth Resolve Compute Pass"),
                timestamp_writes: timestamp_query_set.map(|query_set| {
                    wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(4),
                        end_of_pass_write_index: Some(5),
                    }
                }),
            });
            depth_resolve_pass.set_pipeline(&self.scene.depth_resolve_pipeline);
            depth_resolve_pass.set_bind_group(0, &self.scene.depth_resolve_bind_group, &[]);
            depth_resolve_pass.dispatch_workgroups(
                self.scene.hiz_size[0].div_ceil(16),
                self.scene.hiz_size[1].div_ceil(16),
                1,
            );
            drop(depth_resolve_pass);

            if self.occlusion_culling_enabled {
                for i in 0..self.scene.hiz_bind_groups.len() {
                    let mut hiz_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Hi-Z Generation Pass Level"),
                        timestamp_writes: timestamp_query_set.and_then(|query_set| {
                            if i == 0 || i + 1 == self.scene.hiz_bind_groups.len() {
                                Some(wgpu::ComputePassTimestampWrites {
                                    query_set,
                                    beginning_of_pass_write_index: (i == 0).then_some(6),
                                    end_of_pass_write_index: (i + 1 == self.scene.hiz_bind_groups.len())
                                        .then_some(7),
                                })
                            } else {
                                None
                            }
                        }),
                    });
                    hiz_pass.set_pipeline(&self.scene.hiz_pipeline);
                    hiz_pass.set_bind_group(0, &self.scene.hiz_bind_groups[i], &[]);
                    let div = 1 << (i + 1);
                    let mip_width = (self.scene.hiz_size[0] / div).max(1);
                    let mip_height = (self.scene.hiz_size[1] / div).max(1);
                    hiz_pass.dispatch_workgroups((mip_width + 15) / 16, (mip_height + 15) / 16, 1);
                }
                // A 1x1 base has no downsampling passes but still needs fresh
                // timestamps; otherwise the HUD would reuse queries from old frames.
                if self.scene.hiz_bind_groups.is_empty() {
                    write_empty_gpu_interval(encoder, timestamp_query_set, 6, 7);
                }
                self.scene.hiz_valid = true;
            } else {
                self.scene.hiz_valid = false;
                write_empty_gpu_interval(encoder, timestamp_query_set, 6, 7);
            }

            self.scene.shadow_mask.encode(
                encoder,
                timestamp_query_set.map(|query_set| (query_set, 23, 24)),
            );
            self.scene.gi.encode(
                &self.queue,
                encoder,
                view_proj,
                eye_pos,
                timestamp_query_set.map(|query_set| (query_set, 25, 26)),
            );
        } else {
            self.scene.hiz_valid = false;
            write_empty_gpu_interval(encoder, timestamp_query_set, 4, 5);
            write_empty_gpu_interval(encoder, timestamp_query_set, 6, 7);
            write_empty_gpu_interval(encoder, timestamp_query_set, 23, 24);
            write_empty_gpu_interval(encoder, timestamp_query_set, 25, 26);
        }

        // ── Opaque shading pass ───────────────────────────────────────────── //
        // Renders: terrain (depth `Equal`, prepass depth) → remote player
        // models → sky dome → sun/moon. Writes to the 4× MSAA color target
        // which is resolved simultaneously into `ssr_color_view` (used by
        // the water pass for reflections).
        {
            let mut opaque_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Opaque Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene.msaa_texture_view,
                    // Resolve MSAA into the SSR color target so the water
                    // shader can sample the opaque scene for reflections
                    // (copied below instead when anti-aliasing is off).
                    resolve_target: (self.scene.msaa_samples > 1).then_some(&self.scene.ssr_color_view),
                    depth_slice: None,
                    ops: wgpu::Operations {
                        // Clear to the sky color computed above.
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: sky_r as f64,
                            g: sky_g as f64,
                            b: sky_b as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.scene.depth_texture,
                    depth_ops: Some(wgpu::Operations {
                        // Terrain depth from the prepass; player models and
                        // the sky still depth-test against it.
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timestamp_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(27),
                        end_of_pass_write_index: Some(3),
                    }
                }),
                ..Default::default()
            });

            // --- Terrain chunks (indirect) ---
            // The GPU cull pass emits one draw per visible subchunk face
            // direction (back-facing directions are skipped).
            opaque_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            opaque_pass.set_bind_group(1, &self.terrain_quad_bind_group, &[]);
            opaque_pass.set_bind_group(2, self.scene.shadow_mask.terrain_bind_group(), &[]);
            opaque_pass.set_bind_group(3, self.scene.gi.terrain_bind_group(), &[]);
            // Indexed: 4 pulled vertices per quad via a shared index pattern.
            opaque_pass.set_index_buffer(
                self.indirect_manager.quad_index_buffer().slice(..),
                wgpu::IndexFormat::Uint32,
            );
            self.draw_terrain_lists(
                &mut opaque_pass,
                &self.scene.render_pipeline,
                &self.scene.cutout_pipeline,
            );

            // --- Remote player models ---
            // Drawn with the terrain pipeline so lighting and fog stay
            // consistent with the surrounding world geometry.
            if self.player_model_num_indices > 0 {
                if let (Some(vb), Some(ib)) = (
                    &self.player_model_vertex_buffer,
                    &self.player_model_index_buffer,
                ) {
                    opaque_pass.set_pipeline(&self.scene.player_model_pipeline);
                    opaque_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                    opaque_pass.set_vertex_buffer(0, vb.slice(..));
                    opaque_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    opaque_pass.draw_indexed(0..self.player_model_num_indices, 0, 0..1);
                }
            }

            // --- Sky dome ---
            // Drawn after all opaque geometry at depth 1.0 with LessEqual and
            // no depth write: early-Z skips every pixel already covered by
            // terrain, so the expensive sky shader only runs where sky shows.
            opaque_pass.set_pipeline(&self.scene.sky_pipeline);
            opaque_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            opaque_pass.set_vertex_buffer(0, self.sun_vertex_buffer.slice(..));
            opaque_pass
                .set_index_buffer(self.sun_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            opaque_pass.draw_indexed(0..6, 0, 0..1);

            // --- Sun / moon billboard ---
            // No depth write; depth test enabled so the disc is occluded by
            // terrain on the horizon.
            // Instance 0 is the sun, instance 1 the moon (sun.wgsl).
            opaque_pass.set_pipeline(&self.scene.sun_pipeline);
            opaque_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            opaque_pass.set_vertex_buffer(0, self.sun_vertex_buffer.slice(..));
            opaque_pass
                .set_index_buffer(self.sun_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            opaque_pass.draw_indexed(0..6, 0, 0..2);
        }

        self.copy_opaque_color(encoder);

        if render_world_scene {
            // Volumetric light shafts at the chosen resolution, accumulated
            // over frames and denoised there, then upsampled and added by
            // the composite pass.
            self.scene.god_rays.encode(
                &self.queue,
                encoder,
                view_proj,
                eye_pos,
                timestamp_query_set.map(|query_set| (query_set, 20, 21)),
            );
        }

        // ── Transparent (water) pass ──────────────────────────────────────── //
        // Loads (does not clear) the existing MSAA color and depth buffers so
        // water is composited on top of the opaque scene.  Resolves into
        // `scene_color_view` for the composite pass.
        {
            let mut transparent_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Transparent Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene.msaa_texture_view,
                    resolve_target: (self.scene.msaa_samples > 1).then_some(&self.scene.scene_color_view),
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load, // keep opaque scene color
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.scene.depth_texture,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load, // keep opaque depth for z-test
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timestamp_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(8),
                        end_of_pass_write_index: Some(9),
                    }
                }),
                ..Default::default()
            });

            // Water first (depth write), then glass (read-only depth) so far
            // water cannot overwrite nearer panes as draw order changes.
            for pipeline in [&self.scene.water_pipeline, &self.scene.glass_pipeline] {
                transparent_pass.set_pipeline(pipeline);
                transparent_pass.set_bind_group(0, &self.scene.water_bind_group, &[]);
                transparent_pass.set_bind_group(1, &self.water_quad_bind_group, &[]);
                if self.scene.supports_indirect_count {
                    transparent_pass.multi_draw_indirect_count(
                        self.water_indirect_manager.draw_commands(),
                        0,
                        self.water_indirect_manager.visible_count_buffer(),
                        0,
                        self.water_indirect_manager.active_count(),
                    );
                } else {
                    transparent_pass.multi_draw_indirect(
                        self.water_indirect_manager.draw_commands(),
                        0,
                        self.water_indirect_manager.active_count(),
                    );
                }
            }

            // --- Targeted block outline ---
            // Depth-tested against the scene (no depth write), so hidden
            // edges are rejected.
            if outline_index_count > 0
                && let Some((_, vb, ib, _)) = &self.outline_mesh
            {
                transparent_pass.set_pipeline(&self.scene.outline_pipeline);
                transparent_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
                transparent_pass.set_vertex_buffer(0, vb.slice(..));
                transparent_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                transparent_pass.draw_indexed(0..outline_index_count, 0, 0..1);
            }
        }

        // ── TAA, bloom and auto exposure ───────────────────────────────── //
        if render_world_scene {
            self.scene.post.encode(
                encoder,
                &self.queue,
                &post::PostFrame {
                    view_proj: view_proj_unjittered,
                    inv_view_proj_jittered: inv_view_proj,
                    camera_pos: eye_pos,
                    delta_time: self.frame_time_ms / 1000.0,
                },
                timestamp_query_set,
            );
        } else {
            write_empty_gpu_interval(encoder, timestamp_query_set, 16, 17);
            write_empty_gpu_interval(encoder, timestamp_query_set, 18, 19);
        }

        // ── Composite pass (post-processing blit) ─────────────────────────── //
        // Reads from `scene_color_view` (the fully composited opaque + water
        // scene) and writes the post-processed result directly to the
        // swap-chain surface.  The composite shader handles underwater fog
        // color grading, vignette, and similar full-screen effects.
        {
            let mut composite_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Composite Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view, // write directly to the swap-chain image
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None, // no depth test for a full-screen blit
                timestamp_writes: timestamp_query_set.map(|query_set| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(10),
                        end_of_pass_write_index: Some(11),
                    }
                }),
                ..Default::default()
            });

            composite_pass.set_pipeline(&self.scene.composite_pipeline);
            let composite_bind_group = if menu_visible && !menu_uses_world_background {
                &self.scene.menu_composite_bind_group
            } else {
                &self.scene.composite_bind_groups[self.scene.post.output_index()]
            };
            composite_pass.set_bind_group(0, composite_bind_group, &[]);
            composite_pass.draw(0..3, 0..1); // full-screen triangle
        }
        None
    }

    /// Draws the GPU-culled terrain lists: fully opaque blocks with
    /// `opaque`, then alpha-tested ones with `cutout`. Bind groups and the
    /// quad index buffer must already be set.
    fn draw_terrain_lists(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        opaque: &wgpu::RenderPipeline,
        cutout: &wgpu::RenderPipeline,
    ) {
        for (pipeline, commands, count, max_count) in [
            (
                opaque,
                self.indirect_manager.draw_commands(),
                self.indirect_manager.visible_count_buffer(),
                self.indirect_manager.max_terrain_draws(),
            ),
            (
                cutout,
                self.indirect_manager.cutout_draw_commands(),
                self.indirect_manager.cutout_count_buffer(),
                self.indirect_manager.max_cutout_draws(),
            ),
        ] {
            if max_count == 0 {
                continue;
            }
            pass.set_pipeline(pipeline);
            if self.scene.supports_indirect_count {
                pass.multi_draw_indexed_indirect_count(commands, 0, count, 0, max_count);
            } else {
                // Unused entries were cleared to zero-index draws.
                pass.multi_draw_indexed_indirect(commands, 0, max_count);
            }
        }
    }

    /// Without MSAA (TAA or no anti-aliasing) the main color target has a
    /// single sample and cannot be resolved; copy the opaque scene to where a
    /// resolve would have written it, for the water's reflections and
    /// refraction. The finished scene needs no copy, see
    /// [`create_scene_color`].
    fn copy_opaque_color(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.scene.msaa_samples > 1 {
            return;
        }
        encoder.copy_texture_to_texture(
            self.scene.msaa_texture_view.texture().as_image_copy(),
            self.scene.ssr_color_view.texture().as_image_copy(),
            wgpu::Extent3d {
                width: self.config.width,
                height: self.config.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Rebuilds everything tied to the surface size.
    pub(in crate::app) fn resize_scene(&mut self) {
        self.recreate_size_dependent_targets();
        self.recreate_ssr_hiz_targets();
        self.scene.post.resize(
            &self.device,
            &self.config,
            &self.scene.scene_color_view,
            &post::TaaInputs {
                resolved_depth: &self.scene.ssr_hiz_view,
                uniform_buffer: &self.uniform_buffer,
                god_rays: self.scene.god_rays.output_view(),
            },
        );
        self.rebuild_water_bind_group();
        self.rebuild_composite_bind_groups();
        self.scene.hiz_valid = false;
        self.recreate_hiz_targets();
        self.rebuild_depth_resolve_bind_group();
    }

    fn recreate_size_dependent_targets(&mut self) {
        self.scene.depth_texture =
            Scene::create_depth_texture(&self.device, &self.config, self.scene.msaa_samples);
        self.scene.normal_target =
            Scene::create_normal_target(&self.device, &self.config, self.scene.msaa_samples);
        self.scene.msaa_texture_view = Scene::create_msaa_texture(
            &self.device,
            &self.config,
            wgpu::TextureFormat::Rgba16Float,
            self.scene.msaa_samples,
        );

        self.scene.scene_color_view =
            create_scene_color(&self.device, &self.config, &self.scene.msaa_texture_view);

        let (color_texture, color_view) =
            create_ssr_targets(&self.device, &self.config, wgpu::TextureFormat::Rgba16Float);
        self.scene.ssr_color_texture = color_texture;
        self.scene.ssr_color_view = color_view;
    }

    fn rebuild_water_bind_group(&mut self) {
        self.scene.water_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water_bind_group"),
            layout: &self.scene.water_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.texture_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.scene.ssr_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&self.scene.ssr_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&self.scene.ssr_hiz_view),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: self.scene.shadow_grid.bits_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: self.scene.shadow_grid.header_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: self.scene.shadow_grid.far_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: self.scene.shadow_grid.far_material_buffer().as_entire_binding(),
                },
            ],
        });
    }

    fn recreate_ssr_hiz_targets(&mut self) {
        let (texture, view, mips, size) = create_ssr_hiz_targets(&self.device, &self.config);
        self.scene.ssr_hiz_texture = texture;
        self.scene.ssr_hiz_view = view;
        self.scene.ssr_hiz_mips = mips;
        self.scene.ssr_hiz_size = size;
        self.scene.shadow_mask.resize(
            &self.device,
            &self.config,
            &self.uniform_buffer,
            &self.scene.ssr_hiz_view,
            &self.scene.shadow_grid,
        );
        self.scene.gi.resize(
            &self.device,
            &self.config,
            &gi::GiInputs {
                uniform_buffer: &self.uniform_buffer,
                resolved_depth: &self.scene.ssr_hiz_view,
                shadow_grid: &self.scene.shadow_grid,
                texture_atlas: &self.texture_view,
                texture_sampler: &self.texture_sampler,
            },
        );

        self.scene.god_rays.resize(
            &self.device,
            &god_rays::GodRaysInputs {
                uniform_buffer: &self.uniform_buffer,
                depth_view: &self.scene.ssr_hiz_view,
                shadow_grid: &self.scene.shadow_grid,
            },
            [self.config.width, self.config.height],
        );
    }

    pub(super) fn rebuild_composite_bind_groups(&mut self) {
        let layout = self.scene.composite_pipeline.get_bind_group_layout(0);
        let inputs = CompositeInputs {
            uniform_buffer: &self.uniform_buffer,
            god_rays: self.scene.god_rays.output_view(),
            resolved_depth: &self.scene.ssr_hiz_view,
            post: &self.scene.post,
        };
        let [a, b] = self.scene.post.scene_views(&self.scene.scene_color_view);
        self.scene.composite_bind_groups = [
            create_composite_bind_group(&self.device, &layout, a, &inputs),
            create_composite_bind_group(&self.device, &layout, b, &inputs),
        ];
        self.scene.menu_composite_bind_group =
            create_composite_bind_group(&self.device, &layout, &self.scene.menu_background_view, &inputs);
    }

    fn recreate_hiz_targets(&mut self) {
        let new_hiz_size = minerust::render::depth::hiz_base_size([self.config.width, self.config.height]);
        if new_hiz_size == self.scene.hiz_size {
            return;
        }

        let hiz_max_dim = new_hiz_size[0].max(new_hiz_size[1]);
        let hiz_mips_count = hiz_max_dim.ilog2() + 1;

        let hiz_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Hi-Z Texture"),
            size: wgpu::Extent3d {
                width: new_hiz_size[0],
                height: new_hiz_size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: hiz_mips_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hiz_view = hiz_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let hiz_mips: Vec<_> = (0..hiz_mips_count)
            .map(|i| {
                hiz_texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some(&format!("Hi-Z Mip View {i}")),
                    base_mip_level: i,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let hiz_bind_groups: Vec<_> = (0..hiz_mips_count - 1)
            .map(|i| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("Hi-Z Bind Group {i}")),
                    layout: &self.scene.hiz_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&hiz_mips[i as usize]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &hiz_mips[(i + 1) as usize],
                            ),
                        },
                    ],
                })
            })
            .collect();

        self.indirect_manager.update_bind_group(
            &self.device,
            &hiz_view,
            &self.water_indirect_manager,
        );
        self.scene.hiz_valid = false;
        self.scene.hiz_size = new_hiz_size;
        self.scene.hiz_texture = hiz_texture;
        self.scene.hiz_view = hiz_view;
        self.scene.hiz_mips = hiz_mips;
        self.scene.hiz_bind_groups = hiz_bind_groups;
    }

    fn rebuild_depth_resolve_bind_group(&mut self) {
        self.scene.depth_resolve_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Depth Resolve Bind Group"),
            layout: &self.scene.depth_resolve_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.scene.depth_texture),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.scene.hiz_mips[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.scene.ssr_hiz_mips[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.scene.normal_target),
                },
            ],
        });
    }
}

/// Everything the composite pass reads besides the scene image.
pub(super) struct CompositeInputs<'a> {
    pub uniform_buffer: &'a wgpu::Buffer,
    pub god_rays: &'a wgpu::TextureView,
    pub resolved_depth: &'a wgpu::TextureView,
    pub post: &'a post::PostFx,
}

/// Composite bind group reading `scene` (see composite.wgsl for bindings).
pub(super) fn create_composite_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene: &wgpu::TextureView,
    inputs: &CompositeInputs<'_>,
) -> wgpu::BindGroup {
    // Nearest keeps the 1:1 scene blit sharp; the bloom chain (half
    // resolution and below) is upsampled bilinearly.
    let nearest = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Composite Sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });
    let linear = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("Composite Bloom Sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Composite Bind Group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: inputs.uniform_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(scene) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&nearest) },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(inputs.god_rays),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(inputs.resolved_depth),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(inputs.post.bloom_view()),
            },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&linear) },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: inputs.post.exposure_buffer().as_entire_binding(),
            },
        ],
    })
}
