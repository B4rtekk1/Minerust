//! The light renderer for phones (`mobile` feature).
//!
//! One forward pass over the scene: opaque blocks near to far, cutouts,
//! models, sky, water, glass. No depth prepass, compute work, shadow map,
//! screen-space effect or HDR target. While playing at the screen's own
//! resolution, that pass draws straight to the screen and the HUD continues
//! it, so a tile-based GPU writes every pixel to memory exactly once. Behind
//! menus (blur) and on screens above [`MAX_SCENE_HEIGHT`] the world goes to a
//! texture first, and the HUD continues the pass that copies it.
//! Culling runs on the CPU (`IndirectManager::cull_on_cpu`), and whatever is
//! constant for a frame is evaluated here once ([`FrameLight`]) instead of
//! per vertex or pixel.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use minerust::render::{QuadDraw, VisibleDraws};
use minerust::render::shader::create_shader_module;
use minerust::render::shadow_grid::{MODEL_QUAD_WORDS, model_quad_table};
use minerust::{OutlineVertex, Vertex};
use wgpu::util::DeviceExt;

use super::{SceneFrame, SceneInit, SceneSetup, create_menu_background_texture};
use crate::app::state::State;

/// The world is drawn at most this many pixels high and scaled up to the
/// screen. Phones have small, very dense displays, and shading cost grows
/// with the pixel count.
const MAX_SCENE_HEIGHT: u32 = 900;

/// Makes up for the bounced light the full renderer traces: without it, faces
/// turned away from the sun are nearly black.
const AMBIENT_BOOST: f32 = 1.9;

/// Format the world is drawn in: the screen's, so that it can be drawn there
/// directly, unless that would not encode sRGB.
fn color_format(screen: wgpu::TextureFormat) -> wgpu::TextureFormat {
    if screen.is_srgb() {
        screen
    } else {
        wgpu::TextureFormat::Rgba8UnormSrgb
    }
}

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

const WORLD_SHADER: &str = concat!(
    include_str!("../../shaders/mobile/common.wgsl"),
    include_str!("../../shaders/mobile/world.wgsl")
);
const SKY_SHADER: &str = concat!(
    include_str!("../../shaders/mobile/common.wgsl"),
    include_str!("../../shaders/mobile/sky.wgsl")
);
const COMPOSITE_SHADER: &str = include_str!("../../shaders/mobile/composite.wgsl");

/// Depth state of everything drawn on the screen without a depth test (HUD,
/// text, scaled copy): it shares a pass with the world.
pub fn hud_depth_stencil() -> Option<wgpu::DepthStencilState> {
    Some(wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Always),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    })
}

/// Sky and light of one frame; `FrameLight` in shaders/mobile/common.wgsl.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FrameLight {
    zenith: [f32; 4],
    horizon: [f32; 4],
    glow: [f32; 4],
    sun_flat: [f32; 4],
    sun_color: [f32; 4],
    ambient_dark: [[f32; 4]; 6],
    ambient_sky: [[f32; 4]; 6],
    sun: [[f32; 4]; 6],
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Mixes towards each keyframe colour in turn.
fn keyframes(first: Vec3, rest: [(f32, Vec3); 4]) -> Vec3 {
    rest.into_iter()
        .fold(first, |color, (t, next)| color.lerp(next, t))
}

impl FrameLight {
    /// Evaluates the full renderer's sky palette (`sky_palette` in sky.wgsl)
    /// and vertex light (`vertex_lighting` in terrain.wgsl) for this frame.
    /// `sky_visibility` (0..1) is how open the camera's surroundings are.
    fn new(sun_dir: Vec3, sky_visibility: f32) -> Self {
        let sun_y = sun_dir.y;
        let steps = [
            smoothstep(-0.32, -0.12, sun_y),
            smoothstep(-0.12, 0.00, sun_y),
            smoothstep(0.00, 0.16, sun_y),
            smoothstep(0.16, 0.45, sun_y),
        ];
        // Night, blue hour, sunrise, golden hour, full day.
        let zenith = keyframes(
            Vec3::new(0.0035, 0.0055, 0.0150),
            [
                (steps[0], Vec3::new(0.020, 0.030, 0.085)),
                (steps[1], Vec3::new(0.060, 0.100, 0.260)),
                (steps[2], Vec3::new(0.090, 0.200, 0.520)),
                (steps[3], Vec3::new(0.100, 0.240, 0.620)),
            ],
        );
        let horizon = keyframes(
            Vec3::new(0.0110, 0.0160, 0.0360),
            [
                (steps[0], Vec3::new(0.085, 0.080, 0.150)),
                (steps[1], Vec3::new(0.420, 0.360, 0.420)),
                (steps[2], Vec3::new(0.560, 0.580, 0.660)),
                (steps[3], Vec3::new(0.480, 0.620, 0.840)),
            ],
        );
        let glow_amount = smoothstep(-0.24, -0.03, sun_y) * (1.0 - smoothstep(0.03, 0.30, sun_y));
        let glow = Vec3::new(0.85, 0.22, 0.08)
            .lerp(Vec3::new(1.10, 0.55, 0.22), smoothstep(-0.14, 0.10, sun_y));
        let daylight = smoothstep(-0.10, 0.25, sun_y);
        // Stands in for auto exposure: night and caves open up.
        let exposure = (1.65 + (1.12 - 1.65) * daylight) * (1.0 + 0.8 * (1.0 - sky_visibility));
        let air_mass = (1.0 / (sun_y + 0.12).max(0.12)).clamp(1.0, 8.5);
        let sun_color = (Vec3::new(-0.025, -0.070, -0.170) * air_mass).exp();
        let sun_flat = Vec2::new(sun_dir.x, sun_dir.z).normalize_or_zero();

        let day = sun_y.clamp(0.0, 1.0);
        let twilight = smoothstep(-0.1, 0.15, sun_y) * (1.0 - smoothstep(0.0, 0.4, sun_y));
        let mut light = Self {
            zenith: zenith.extend(exposure).to_array(),
            horizon: horizon.extend(daylight).to_array(),
            glow: glow.extend(glow_amount).to_array(),
            sun_flat: [sun_flat.x, sun_flat.y, 0.0, 0.0],
            sun_color: sun_color.extend(0.0).to_array(),
            ambient_dark: Zeroable::zeroed(),
            ambient_sky: Zeroable::zeroed(),
            sun: Zeroable::zeroed(),
        };
        // In the order of NORMALS in world.wgsl.
        let faces = [
            Vec3::NEG_X,
            Vec3::X,
            Vec3::NEG_Y,
            Vec3::Y,
            Vec3::NEG_Z,
            Vec3::Z,
        ];
        for (i, normal) in faces.into_iter().enumerate() {
            let [dark, open] =
                [0.0, 1.0].map(|exposure| ambient_light(normal, sun_dir, day, twilight, exposure));
            let contrast = 0.82
                + 0.18
                    * match normal.abs() {
                        n if n.y > 0.5 => {
                            if normal.y > 0.0 {
                                1.0
                            } else {
                                0.5
                            }
                        }
                        n if n.x > 0.5 => 0.7,
                        _ => 0.8,
                    };
            let grade = if 1.0 - sun_y.abs() > 0.3 && sun_y > -0.2 {
                Vec3::ONE.lerp(Vec3::new(1.0, 0.85, 0.7), (1.0 - sun_y.abs()) * 0.5)
            } else {
                Vec3::ONE
            };
            let sun = Vec3::new(1.0, 0.78, 0.52).lerp(Vec3::new(1.0, 0.96, 0.86), day)
                * normal.dot(sun_dir).max(0.0)
                * 0.62
                * day;
            let scale = grade * contrast;
            let ambient = scale * AMBIENT_BOOST;
            light.ambient_dark[i] = (dark * ambient).extend(0.0).to_array();
            light.ambient_sky[i] = ((open - dark) * ambient).extend(0.0).to_array();
            light.sun[i] = (sun * scale).extend(0.0).to_array();
        }
        light
    }
}

/// Sky, ground and bounced sunlight on a face (`fast_global_illumination` in
/// terrain.wgsl). Linear in `sky_exposure`, so two samples describe it.
fn ambient_light(normal: Vec3, sun_dir: Vec3, day: f32, twilight: f32, sky_exposure: f32) -> Vec3 {
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let up = (normal.y * 0.5 + 0.5).clamp(0.0, 1.0);
    let side = 1.0 - normal.y.abs();
    let sky_color = Vec3::new(0.030, 0.030, 0.034)
        .lerp(Vec3::new(0.50, 0.62, 0.78), day)
        .lerp(Vec3::new(0.96, 0.48, 0.24), twilight * 0.45);
    let ground_color = Vec3::new(0.020, 0.018, 0.020).lerp(Vec3::new(0.26, 0.24, 0.19), day)
        + Vec3::new(0.08, 0.13, 0.06) * day;
    let sky = sky_color
        * (lerp(0.035, 0.27, day) + twilight * 0.08)
        * (0.35 + 0.65 * up)
        * lerp(0.06, 1.0, sky_exposure);
    let ground = ground_color
        * (lerp(0.010, 0.070, day) + twilight * 0.020)
        * (1.0 - up + side * 0.35)
        * lerp(0.35, 1.0, sky_exposure);
    let bounce_dir = Vec3::new(-sun_dir.x, 0.32, -sun_dir.z).normalize();
    let wrap = (normal.dot(bounce_dir) * 0.5 + 0.5).clamp(0.0, 1.0).powi(2);
    let bounce = Vec3::new(1.0, 0.78, 0.48) * wrap * side * day * sky_exposure * 0.045;
    let ambient = sky + ground + bounce;
    let luma = ambient.dot(Vec3::new(0.299, 0.587, 0.114));
    ambient.lerp(Vec3::splat(luma), (1.0 - day) * (1.0 - twilight) * 0.72)
}

/// `Params` in shaders/mobile/composite.wgsl.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CompositeParams {
    cover: [f32; 2],
    blur: f32,
    _pad: f32,
}

/// Images the world is drawn to when it does not go straight to the screen,
/// and the depth buffers.
struct Targets {
    size: [u32; 2],
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    /// Depth buffer in the screen's size, if that differs from `size`.
    screen_depth: Option<wgpu::TextureView>,
    /// The world can be drawn directly to the screen.
    direct: bool,
}

impl Targets {
    fn new(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) -> Self {
        let size = render_size(config.width, config.height);
        let screen = [config.width.max(1), config.height.max(1)];
        let format = color_format(config.format);
        let texture = |label, size: [u32; 2], format, usage| {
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
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        // Never leaves the GPU's tile memory.
        let depth = |label, size| {
            texture(
                label,
                size,
                DEPTH_FORMAT,
                wgpu::TextureUsages::TRANSIENT_ATTACHMENT,
            )
        };
        Self {
            size,
            color: texture(
                "Scene Color",
                size,
                format,
                wgpu::TextureUsages::TEXTURE_BINDING,
            ),
            depth: depth("Scene Depth", size),
            screen_depth: (size != screen).then(|| depth("Screen Depth", screen)),
            direct: size == screen && format == config.format,
        }
    }
}

/// Scene resolution for a surface: the same shape, at most
/// [`MAX_SCENE_HEIGHT`] pixels on the short side.
fn render_size(width: u32, height: u32) -> [u32; 2] {
    let short = width.min(height).max(1);
    let scale = (MAX_SCENE_HEIGHT as f32 / short as f32).min(1.0);
    [width, height].map(|v| ((v as f32 * scale).round() as u32).max(1))
}

/// GPU resources of the light renderer.
pub struct Scene {
    opaque_pipeline: wgpu::RenderPipeline,
    cutout_pipeline: wgpu::RenderPipeline,
    model_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    disc_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    glass_pipeline: wgpu::RenderPipeline,
    outline_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    light_buffer: wgpu::Buffer,
    targets: Targets,
    linear_sampler: wgpu::Sampler,
    composite_params: wgpu::Buffer,
    composite_bind_group: wgpu::BindGroup,
    menu_params: wgpu::Buffer,
    menu_bind_group: wgpu::BindGroup,
    /// Width over height of the menu picture.
    menu_aspect: f32,
    /// This frame's draws; kept to reuse the allocations.
    visible: VisibleDraws,
}

/// What differs between the scene pipelines.
struct PipelineSpec<'a> {
    label: &'a str,
    format: wgpu::TextureFormat,
    layout: &'a wgpu::PipelineLayout,
    module: &'a wgpu::ShaderModule,
    entries: [&'a str; 2],
    buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    blend: wgpu::BlendState,
    cull: Option<wgpu::Face>,
    depth_write: bool,
    compare: wgpu::CompareFunction,
    bias: wgpu::DepthBiasState,
}

fn scene_pipeline(device: &wgpu::Device, spec: PipelineSpec<'_>) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(spec.label),
        layout: Some(spec.layout),
        cache: None,
        vertex: wgpu::VertexState {
            module: spec.module,
            entry_point: Some(spec.entries[0]),
            compilation_options: Default::default(),
            buffers: spec.buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: spec.module,
            entry_point: Some(spec.entries[1]),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: spec.format,
                blend: Some(spec.blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: spec.cull,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(spec.depth_write),
            depth_compare: Some(spec.compare),
            stencil: wgpu::StencilState::default(),
            bias: spec.bias,
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
    })
}

impl Scene {
    /// Creates every render target, pipeline and bind group of the renderer.
    pub fn new(init: SceneInit<'_>) -> SceneSetup {
        let SceneInit {
            device,
            queue,
            config,
            uniform_buffer,
            texture_view,
            quad_bind_group_layout,
            ..
        } = init;

        let shader = |label, source: &'static str| {
            create_shader_module(
                device,
                wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                },
            )
        };
        let world_shader = shader("Mobile World Shader", WORLD_SHADER);
        let sky_shader = shader("Mobile Sky Shader", SKY_SHADER);
        let outline_shader = shader("Outline Shader", include_str!("../../shaders/outline.wgsl"));
        let composite_shader = shader("Mobile Composite Shader", COMPOSITE_SHADER);

        // ── Frame-wide bind group ─────────────────────────────────────────── //
        // Repeats, so merged quads tile their texture; close-up texels stay
        // crisp and distant ones are filtered.
        let block_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Block Texture Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let mut model_quads = model_quad_table();
        model_quads.resize(model_quads.len().max(MODEL_QUAD_WORDS), 0);
        let model_quad_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Model Quads"),
            contents: bytemuck::cast_slice(&model_quads),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Frame Light"),
            contents: bytemuck::bytes_of(&FrameLight::new(Vec3::Y, 1.0)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let texture = |view_dimension| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension,
            multisampled: false,
        };
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Frame Bind Group Layout"),
                entries: &[
                    entry(0, both, uniform),
                    entry(
                        1,
                        wgpu::ShaderStages::FRAGMENT,
                        texture(wgpu::TextureViewDimension::D2Array),
                    ),
                    entry(2, wgpu::ShaderStages::FRAGMENT, sampler),
                    entry(
                        3,
                        wgpu::ShaderStages::VERTEX,
                        wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                    ),
                    entry(4, both, uniform),
                ],
            });
        let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Frame Bind Group"),
            layout: &uniform_bind_group_layout,
            entries: &[
                bind(0, uniform_buffer.as_entire_binding()),
                bind(1, wgpu::BindingResource::TextureView(texture_view)),
                bind(2, wgpu::BindingResource::Sampler(&block_sampler)),
                bind(3, model_quad_buffer.as_entire_binding()),
                bind(4, light_buffer.as_entire_binding()),
            ],
        });

        // ── Scene pipelines ───────────────────────────────────────────────── //
        let frame_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Frame Pipeline Layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
        });
        let quad_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Quad Pipeline Layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(quad_bind_group_layout),
            ],
            immediate_size: 0,
        });
        let vertex_buffers = [Some(Vertex::desc())];
        let outline_buffers = [Some(OutlineVertex::desc())];
        let opaque = |label, entries| PipelineSpec {
            label,
            format: color_format(config.format),
            layout: &quad_layout,
            module: &world_shader,
            entries,
            buffers: &[],
            blend: wgpu::BlendState::REPLACE,
            cull: Some(wgpu::Face::Back),
            depth_write: true,
            compare: wgpu::CompareFunction::Less,
            bias: wgpu::DepthBiasState::default(),
        };
        // Drawn after all opaque geometry, testing depth.
        let overlay = |label, module, entries, blend| PipelineSpec {
            layout: &frame_layout,
            module,
            buffers: &vertex_buffers,
            blend,
            cull: None,
            depth_write: false,
            compare: wgpu::CompareFunction::LessEqual,
            ..opaque(label, entries)
        };
        let pipeline = |spec| scene_pipeline(device, spec);
        let opaque_pipeline = pipeline(opaque("Opaque Pipeline", ["vs_terrain", "fs_opaque"]));
        let cutout_pipeline = pipeline(opaque("Cutout Pipeline", ["vs_terrain", "fs_cutout"]));
        let model_pipeline = pipeline(PipelineSpec {
            layout: &frame_layout,
            buffers: &vertex_buffers,
            ..opaque("Model Pipeline", ["vs_model", "fs_cutout"])
        });
        let sky_pipeline = pipeline(overlay(
            "Sky Pipeline",
            &sky_shader,
            ["vs_sky", "fs_sky"],
            wgpu::BlendState::REPLACE,
        ));
        let disc_pipeline = pipeline(overlay(
            "Sun and Moon Pipeline",
            &sky_shader,
            ["vs_disc", "fs_disc"],
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        ));
        // Water writes depth: overlapping surfaces do not add up, and glass
        // drawn afterwards is hidden behind it where it should be.
        let water_pipeline = pipeline(PipelineSpec {
            blend: wgpu::BlendState::ALPHA_BLENDING,
            cull: None,
            compare: wgpu::CompareFunction::LessEqual,
            ..opaque("Water Pipeline", ["vs_water", "fs_water"])
        });
        let glass_pipeline = pipeline(PipelineSpec {
            blend: wgpu::BlendState::ALPHA_BLENDING,
            depth_write: false,
            compare: wgpu::CompareFunction::LessEqual,
            ..opaque("Glass Pipeline", ["vs_water", "fs_glass"])
        });
        let outline_pipeline = pipeline(PipelineSpec {
            buffers: &outline_buffers,
            // Slightly towards the camera, against z-fighting with the block.
            bias: wgpu::DepthBiasState {
                constant: -1,
                slope_scale: -1.0,
                clamp: 0.0,
            },
            ..overlay(
                "Outline Pipeline",
                &outline_shader,
                ["vs_outline", "fs_outline"],
                wgpu::BlendState::ALPHA_BLENDING,
            )
        });

        // ── Copy to the screen ────────────────────────────────────────────── //
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Composite Bind Group Layout"),
            entries: &[
                entry(
                    0,
                    wgpu::ShaderStages::FRAGMENT,
                    texture(wgpu::TextureViewDimension::D2),
                ),
                entry(1, wgpu::ShaderStages::FRAGMENT, sampler),
                entry(2, both, uniform),
            ],
        });
        let composite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Composite Pipeline Layout"),
                bind_group_layouts: &[Some(&composite_layout)],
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
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(config.format.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: hud_depth_stencil(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Linear Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let params_buffer = |label| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&CompositeParams {
                    cover: [1.0, 1.0],
                    blur: 0.0,
                    _pad: 0.0,
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let composite_params = params_buffer("Composite Parameters");
        let menu_params = params_buffer("Menu Composite Parameters");

        let targets = Targets::new(device, config);
        let (menu_texture, menu_view) = create_menu_background_texture(device, queue);
        let composite_bind_group = composite_bind_group(
            device,
            &composite_pipeline,
            &targets.color,
            &linear_sampler,
            &composite_params,
        );
        let menu_bind_group = self::composite_bind_group(
            device,
            &composite_pipeline,
            &menu_view,
            &linear_sampler,
            &menu_params,
        );

        SceneSetup {
            scene: Self {
                opaque_pipeline,
                cutout_pipeline,
                model_pipeline,
                sky_pipeline,
                disc_pipeline,
                water_pipeline,
                glass_pipeline,
                outline_pipeline,
                composite_pipeline,
                light_buffer,
                targets,
                linear_sampler,
                composite_params,
                composite_bind_group,
                menu_params,
                menu_bind_group,
                menu_aspect: menu_texture.width() as f32 / menu_texture.height().max(1) as f32,
                visible: VisibleDraws::default(),
            },
            uniform_bind_group_layout,
            uniform_bind_group,
        }
    }

    /// No temporal anti-aliasing here, so the camera is never offset.
    pub fn next_jitter(&mut self, _config: &wgpu::SurfaceConfiguration) -> Mat4 {
        Mat4::IDENTITY
    }

    pub fn taa_enabled(&self) -> bool {
        false
    }

    /// Samples per pixel of the scene targets.
    pub fn sample_count(&self) -> u32 {
        1
    }

    pub fn god_rays_label(&self) -> &'static str {
        "off"
    }

    /// Pixel size the world is rendered at.
    pub fn render_size(&self, _config: &wgpu::SurfaceConfiguration) -> [u32; 2] {
        self.targets.size
    }

    /// Every frame is drawn from scratch: nothing to forget.
    pub fn reset_history(&mut self) {}

    pub fn freeze_exposure(&mut self, _frozen: bool) {}
}

/// Starts a pass that clears `color`, with a depth buffer it throws away.
fn begin_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
) -> wgpu::RenderPass<'static> {
    encoder
        .begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        })
        .forget_lifetime()
}

/// Draws ranges of packed quads through the shared quad index pattern.
fn draw_quads(pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline, draws: &[QuadDraw]) {
    if draws.is_empty() {
        return;
    }
    pass.set_pipeline(pipeline);
    for draw in draws {
        pass.draw_indexed(
            0..draw.quads * 6,
            (draw.first_quad * 4) as i32,
            draw.slot..draw.slot + 1,
        );
    }
}

fn composite_bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::RenderPipeline,
    source: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Composite Bind Group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(source),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params.as_entire_binding(),
            },
        ],
    })
}

impl State {
    /// Drops the list of changed chunk columns, which only the full
    /// renderer's shadow grid consumes, so that it cannot grow forever.
    pub(in crate::app) fn prepare_scene(
        &mut self,
        _encoder: &mut wgpu::CommandEncoder,
        render_world_scene: bool,
        _player_cx: i32,
        _player_cz: i32,
    ) {
        if render_world_scene {
            self.world.read().take_dirty_columns();
        }
    }

    /// Culls and draws the world (or the menu picture) onto `view`, the
    /// swap-chain image. The returned pass is still open for the HUD: ending
    /// it would write the screen to memory only to read it back.
    pub(in crate::app) fn encode_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        _timestamp_query_set: Option<&wgpu::QuerySet>,
        frame: &SceneFrame,
    ) -> Option<wgpu::RenderPass<'static>> {
        let direct = frame.render_world_scene && !frame.menu_visible && self.scene.targets.direct;
        let menu_picture = frame.menu_visible && !frame.menu_uses_world_background;
        if frame.render_world_scene {
            self.queue.write_buffer(
                &self.scene.light_buffer,
                0,
                bytemuck::bytes_of(&FrameLight::new(
                    frame.sun_dir,
                    self.sky_visibility.clamp(0.0, 1.0),
                )),
            );
            self.indirect_manager.flush_slot_clears(&self.queue);
            self.indirect_manager.cull_on_cpu(
                &self.water_indirect_manager,
                &frame.frustum_planes,
                frame.eye_pos.to_array(),
                if frame.is_underwater > 0.5 {
                    minerust::UNDERWATER_RANGE
                } else {
                    0.0
                },
                &mut self.scene.visible,
            );
            let scene = &self.scene;
            let target = if direct { view } else { &scene.targets.color };
            let mut pass = begin_pass(encoder, "World Pass", target, &scene.targets.depth);
            self.draw_world(&mut pass, frame.outline_index_count);
            if direct {
                return Some(pass);
            }
        }

        let blur = if frame.menu_visible { 1.0 } else { 0.0 };
        let (params_buffer, bind_group, cover) = if menu_picture {
            // Fill the screen, cropping the longer side of the picture.
            let screen = self.config.width as f32 / self.config.height.max(1) as f32;
            let ratio = screen / self.scene.menu_aspect;
            (
                &self.scene.menu_params,
                &self.scene.menu_bind_group,
                [ratio.min(1.0), (1.0 / ratio).min(1.0)],
            )
        } else {
            (
                &self.scene.composite_params,
                &self.scene.composite_bind_group,
                [1.0, 1.0],
            )
        };
        self.queue.write_buffer(
            params_buffer,
            0,
            bytemuck::bytes_of(&CompositeParams {
                cover,
                blur,
                _pad: 0.0,
            }),
        );
        let targets = &self.scene.targets;
        let depth = targets.screen_depth.as_ref().unwrap_or(&targets.depth);
        let mut pass = begin_pass(encoder, "Screen Pass", view, depth);
        pass.set_pipeline(&self.scene.composite_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
        Some(pass)
    }

    /// Everything in the world, in one go.
    fn draw_world(&self, pass: &mut wgpu::RenderPass<'_>, outline_index_count: u32) {
        let scene = &self.scene;
        pass.set_bind_group(0, &self.uniform_bind_group, &[]);

        // ── Terrain ───────────────────────────────────────────────────────── //
        pass.set_bind_group(1, &self.terrain_quad_bind_group, &[]);
        let quad_indices = self.indirect_manager.quad_index_buffer();
        pass.set_index_buffer(quad_indices.slice(..), wgpu::IndexFormat::Uint32);
        draw_quads(pass, &scene.opaque_pipeline, &scene.visible.opaque);
        draw_quads(pass, &scene.cutout_pipeline, &scene.visible.cutout);

        // ── Remote players and dropped items ──────────────────────────────── //
        if self.player_model_num_indices > 0
            && let (Some(vertices), Some(indices)) = (
                &self.player_model_vertex_buffer,
                &self.player_model_index_buffer,
            )
        {
            pass.set_pipeline(&scene.model_pipeline);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.player_model_num_indices, 0, 0..1);
        }

        // ── Sky, sun and moon ─────────────────────────────────────────────── //
        pass.set_vertex_buffer(0, self.sun_vertex_buffer.slice(..));
        pass.set_index_buffer(self.sun_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.set_pipeline(&scene.sky_pipeline);
        pass.draw_indexed(0..6, 0, 0..1);
        pass.set_pipeline(&scene.disc_pipeline);
        pass.draw_indexed(0..6, 0, 0..2);

        // ── Water, then glass ─────────────────────────────────────────────── //
        pass.set_bind_group(1, &self.water_quad_bind_group, &[]);
        pass.set_index_buffer(quad_indices.slice(..), wgpu::IndexFormat::Uint32);
        draw_quads(pass, &scene.water_pipeline, &scene.visible.water);
        draw_quads(pass, &scene.glass_pipeline, &scene.visible.glass);

        // ── Targeted block outline ────────────────────────────────────────── //
        if outline_index_count > 0
            && let Some((_, vertices, indices, _)) = &self.outline_mesh
        {
            pass.set_pipeline(&scene.outline_pipeline);
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..outline_index_count, 0, 0..1);
        }
    }

    /// Rebuilds everything tied to the surface size.
    pub(in crate::app) fn resize_scene(&mut self) {
        self.scene.targets = Targets::new(&self.device, &self.config);
        self.scene.composite_bind_group = composite_bind_group(
            &self.device,
            &self.scene.composite_pipeline,
            &self.scene.targets.color,
            &self.scene.linear_sampler,
            &self.scene.composite_params,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mobile_shaders_are_valid() {
        for (name, source) in [
            ("world", WORLD_SHADER),
            ("sky", SKY_SHADER),
            ("composite", COMPOSITE_SHADER),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        }
    }

    #[test]
    fn scene_resolution_is_capped_and_keeps_its_shape() {
        assert_eq!(render_size(1280, 720), [1280, 720]);
        assert_eq!(render_size(2400, 1080), [2000, 900]);
        assert_eq!(render_size(1440, 3200), [900, 2000]);
    }

    #[test]
    fn noon_is_brighter_than_night_and_nothing_is_negative() {
        let noon = FrameLight::new(Vec3::Y, 1.0);
        let night = FrameLight::new(Vec3::NEG_Y, 1.0);
        for face in 0..6 {
            let total = |l: &FrameLight| {
                (Vec4::from(l.ambient_dark[face]) + Vec4::from(l.ambient_sky[face])).element_sum()
            };
            assert!(total(&noon) > total(&night));
            for light in [&noon, &night] {
                for part in [&light.ambient_dark, &light.ambient_sky, &light.sun] {
                    assert!(part[face].iter().all(|v| *v >= 0.0));
                }
            }
        }
    }
}
