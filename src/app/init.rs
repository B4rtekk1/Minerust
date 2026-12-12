use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytemuck;
use glam::{Mat4, Vec4};
use glyphon::{
    Cache, FontSystem, Metrics, Resolution, SwashCache, TextAtlas, TextRenderer, Viewport,
};
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::app::texture_cache;
use crate::logger::{LogLevel, log};
use crate::ui::menu::{GameState, MenuState};
use minerust::chunk_loader::ChunkLoader;
use minerust::{
    Camera, DiggingState, IndirectBufferBudget, IndirectManager, InputState, OutlineVertex,
    SEA_LEVEL, Uniforms, Vertex, WORLD_HEIGHT, World, build_crosshair,
};

use super::state::{State, depth_resolve_source};

fn create_menu_background_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    let image = image::load_from_memory(include_bytes!("../../assets/menu.png"))
        .expect("Failed to decode assets/menu.png")
        .to_rgba8();
    let (width, height) = image.dimensions();

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Menu Background Texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        image.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// Converts an array of six frustum planes from `glam::Vec4` into
/// a plain `[[f32; 4]; 6]` that can be sent directly to a GPU buffer.
///
/// # Safety
/// `glam::Vec4` has the same memory layout as `[f32; 4]`
/// (four tightly-packed 32-bit floats), so the `transmute` is sound.
///
/// # Parameters
/// - `planes` – Six frustum planes (left, right, top, bottom, near, far) in
///   world space, each encoded as `(nx, ny, nz, d)` where `nx·x + ny·y + nz·z + d = 0`.
///
/// # Returns
/// The same data as a raw `[[f32; 4]; 6]` array ready for `bytemuck::cast_slice`.
#[inline(always)]
pub fn frustum_planes_to_array(planes: &[Vec4; 6]) -> [[f32; 4]; 6] {
    unsafe { std::mem::transmute(*planes) }
}

impl State {
    /// Initializes the complete rendering state for the application.
    ///
    /// This is a large, one-shot async constructor that performs every wgpu
    /// setup step in sequence:
    ///
    /// 1. **Surface & adapter selection** – creates the OS window surface,
    ///    picks the highest-performance GPU adapter, and logs its name and backend.
    /// 2. **Device & queue** – requests a logical device, enabling
    ///    `MULTI_DRAW_INDIRECT_COUNT` when the adapter supports it so the
    ///    indirect draw manager can cull invisible chunks on the GPU.
    /// 3. **Swap-chain configuration** – prefers an sRGB surface format and
    ///    `PresentMode::AutoNoVsync` (preferring uncapped frame rate) with 4× MSAA.
    /// 4. **Shader compilation** – compiles all WGSL shaders (terrain, water,
    ///    sky, sun, UI, Hi-Z, depth-resolve, composite).
    /// 5. **Buffers & textures** – allocates the uniform buffer,
    ///    Opaque scene color, MSAA resolve targets, and the
    ///    hierarchical-Z (Hi-Z) mip chain.
    /// 6. **Bind group layouts & bind groups** – wires textures, samplers, and
    ///    buffers to the correct shader bindings for each pipeline.
    /// 7. **Render pipelines** – builds one `RenderPipeline` per pass:
    ///    terrain, water (alpha-blended), crosshair UI, sun billboard,
    ///    sky dome, depth-resolve, and the final composite blit.
    /// 8. **Compute pipelines** – builds the Hi-Z downsampling compute pipeline
    ///    with one bind group per adjacent mip level pair.
    /// 9. **World & camera** – constructs the voxel `World`, finds a safe spawn
    ///    point, and positions the `Camera` there.
    /// 10. **Text rendering** – initialises `glyphon` with a bundled Google Sans
    ///     font and pre-allocates `Buffer` objects for every piece of on-screen
    ///     text (FPS counter, menu labels, hotbar slot name, etc.).
    /// 11. **Indirect draw managers** – creates `IndirectManager` instances for
    ///     opaque terrain and water, and wires them to the Hi-Z texture so GPU
    ///     occlusion culling works correctly.
    ///
    /// # Panics
    /// Panics if:
    /// - No compatible GPU adapter is found.
    /// - The logical device cannot be created.
    /// - The window surface cannot be created.
    /// - The Tokio runtime for networking cannot be created.
    pub async fn new(window: Window) -> Self {
        let window = Arc::new(window);
        let size = window.inner_size();

        // ------------------------------------------------------------------ //
        // Instance & surface
        // ------------------------------------------------------------------ //

        // Use all available backends; on Windows, wgpu will prefer DX12 over
        // Vulkan because DX12 typically yields better frame times there.
        let backend = wgpu::Backends::all();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: backend,
            // `with_env` lets profiling runs set WGPU_DEBUG=1 so pass labels
            // show up as markers in Nsight, without a debug build.
            flags: wgpu::InstanceFlags::default().with_env(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });

        // The surface must be created before adapter selection so that wgpu
        // can guarantee the chosen adapter can present to this window.
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create surface");

        // ------------------------------------------------------------------ //
        // Adapter selection
        // ------------------------------------------------------------------ //

        // Request the highest-performance (discrete) GPU.  If two adapters are
        // equally capable, wgpu falls back to its own scoring heuristic.
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("Failed to find a suitable GPU adapter");

        let info = adapter.get_info();
        log(
            LogLevel::Info,
            &format!(
                "Selected adapter: {} on {:?} backend",
                info.name, info.backend
            ),
        );

        // ------------------------------------------------------------------ //
        // Feature negotiation
        // ------------------------------------------------------------------ //

        // `MULTI_DRAW_INDIRECT_COUNT` allows the GPU to determine at draw time
        // how many indirect draw calls to execute (i.e. the count itself lives
        // in a GPU buffer rather than being supplied by the CPU).  This enables
        // fully GPU-side occlusion culling: chunks that fail the Hi-Z test are
        // simply never emitted into the draw list.
        let adapter_features = adapter.features();
        let mut requested_features = wgpu::Features::empty();
        let supports_indirect_count =
            adapter_features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
        if supports_indirect_count {
            requested_features |= wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
            log(LogLevel::Info, "Adapter supports MULTI_DRAW_INDIRECT_COUNT");
        }

        // Vertex pulling uses the metadata slot as `first_instance`; without
        // this feature wgpu may legally ignore the non-zero value.
        if adapter_features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) {
            requested_features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
            log(LogLevel::Info, "Adapter supports INDIRECT_FIRST_INSTANCE");
        } else {
            panic!("Packed terrain vertex pulling requires INDIRECT_FIRST_INSTANCE");
        }

        let supports_shader_f16 = adapter_features.contains(wgpu::Features::SHADER_F16);
        if supports_shader_f16 {
            requested_features |= wgpu::Features::SHADER_F16;
            log(LogLevel::Info, "Adapter supports SHADER_F16");
        }

        // Timestamp queries provide actual GPU execution durations.  Keep the
        // profiler optional so adapters which lack the feature still run the
        // renderer normally.
        // Needed for sample counts beyond the WebGPU-guaranteed 1 and 4
        // (2× anti-aliasing).
        if adapter_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
            requested_features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        }
        let supports_timestamp_queries = adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        if supports_timestamp_queries {
            requested_features |= wgpu::Features::TIMESTAMP_QUERY;
            log(LogLevel::Info, "Adapter supports TIMESTAMP_QUERY");
        } else {
            log(
                LogLevel::Info,
                "Adapter lacks TIMESTAMP_QUERY; GPU timings disabled",
            );
        }

        // ------------------------------------------------------------------ //
        // Logical device & queue
        // ------------------------------------------------------------------ //

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: requested_features,
                // Inherit adapter limits so we can use maximum buffer sizes,
                // bind group counts, etc. that the hardware exposes.
                required_limits: adapter.limits(),
                memory_hints: Default::default(),
                experimental_features: Default::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("Failed to create GPU device");

        // ------------------------------------------------------------------ //
        // Swap-chain (surface) configuration
        // ------------------------------------------------------------------ //

        let surface_caps = surface.get_capabilities(&adapter);
        // Prefer sRGB so that texture colors appear physically correct;
        // fall back to whatever the surface offers if sRGB is unavailable.
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        // The scene is rendered in linear half-float HDR and tone-mapped to
        // the surface by the composite pass.
        let hdr_format = wgpu::TextureFormat::Rgba16Float;

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, // TEMP-CAPTURE
            format: surface_format,
            width: size.width,
            height: size.height,
            // Prefer Immediate, then Mailbox, then Fifo according to support.
            // In particular, Wayland surfaces may not support Immediate.
            present_mode: minerust::DEFAULT_PRESENT_MODE,
            // A game window must never expose the desktop through its
            // swap-chain. Prefer an opaque compositor surface; premultiplied
            // alpha occasionally makes the whole window translucent on Windows.
            alpha_mode: surface_caps
                .alpha_modes
                .iter()
                .copied()
                .find(|mode| matches!(mode, wgpu::CompositeAlphaMode::Opaque))
                .unwrap_or(surface_caps.alpha_modes[0]),
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Srgb,
        };
        surface.configure(&device, &config);

        // ------------------------------------------------------------------ //
        // MSAA & depth textures
        // ------------------------------------------------------------------ //

        // 4× MSAA reduces aliasing on geometry edges with a reasonable
        // memory/bandwidth cost.  All color render passes write to the MSAA
        // texture; it is resolved to the swap-chain image at the end of each
        // frame.
        // Player settings (`settings.toml`). The render distance must be set
        // before the world and chunk loader are created below.
        let settings = super::settings::Settings::load();
        let graphics = settings.graphics;
        let game_options = settings.game;
        minerust::set_render_distance(game_options.render_distance);
        let keybinds = super::keybinds::Keybinds::load();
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
        let depth_texture = Self::create_depth_texture(&device, &config, msaa_sample_count);
        let msaa_texture_view =
            Self::create_msaa_texture(&device, &config, hdr_format, msaa_sample_count);

        // ------------------------------------------------------------------ //
        // Shader compilation
        // ------------------------------------------------------------------ //

        // All shaders are embedded at compile time via `include_str!` so no
        // file-system access is required at runtime.

        /// Compiles a WGSL shader from a string literal embedded in the binary.
        // (macro-like helper used only inside this function for brevity)
        let hiz_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Hi-Z Shader"),
            // Downsamples the depth buffer into a mip chain for GPU occlusion culling.
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/hiz.wgsl").into()),
        });
        let terrain_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Terrain Shader"),
            // Main opaque geometry pass: texture atlas lookup and lighting.
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/terrain.wgsl").into()),
        });
        let water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Water Shader"),
            // Translucent water pass: SSR reflection, refraction, foam edge
            // detection, Fresnel blend.
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/water.wgsl").into()),
        });
        let ui_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("UI Shader"),
            // Renders flat UI geometry (crosshair, hotbar) in screen space with
            // alpha blending; no depth test.
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/ui.wgsl").into()),
        });
        let outline_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Outline Shader"),
            // Draws the targeted block outline in world space.
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/outline.wgsl").into()),
        });
        let sun_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Sun Shader"),
            // Renders the sun / moon disc billboard oriented toward the camera.
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/sun.wgsl").into()),
        });
        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Sky Shader"),
            // Procedural sky dome rendered at the far plane; uses
            // `LessEqual` depth compare so it appears behind all geometry.
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/sky.wgsl").into()),
        });

        // ------------------------------------------------------------------ //
        // Uniform buffer
        // ------------------------------------------------------------------ //

        // A single `Uniforms` struct is uploaded once per frame and shared by
        // all shader stages.  The initial values are placeholder identity/zero
        // matrices; they are overwritten before the first draw call.
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Uniform Buffer"),
            contents: bytemuck::cast_slice(&[Uniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                camera_pos: [0.0, 0.0, 0.0],
                time: 0.0,
                sun_position: [0.4, -0.2, 0.3],
                is_underwater: 0.0,
                screen_size: [1920.0, 1080.0],
                // Y coordinate (in world blocks) of the water surface.
                water_level: SEA_LEVEL as f32 - 1.0,
                // 1.0 = SSSR enabled, 0.0 = flat reflection fallback.
                water_quality: 0.0,
                moon_position: [-0.4, 0.2, -0.3],
                _pad1_moon: 0.0,
                moon_intensity: 0.0,
                wind_dir: [0.8, 0.6],
                wind_speed: 1.0,
                rain_factor: 0.0,
                sky_visibility: 1.0,
                menu_blur: 1.0,
                fog_far: if game_options.fog { (minerust::render_distance() * minerust::CHUNK_SIZE) as f32 } else { 0.0 },
                reflection_distance: (minerust::render_distance() * minerust::CHUNK_SIZE) as f32 * 0.5,
                _reflection_padding: [0.0; 3],
            }]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // ------------------------------------------------------------------ //
        // Texture atlas
        // ------------------------------------------------------------------ //

        // The texture atlas packs all block textures into a single 2D array
        // texture.  It is either loaded from a disk cache or generated from the
        // raw asset images on first run.
        let (texture_atlas, texture_view, _atlas_width, _atlas_height) =
            texture_cache::load_or_generate_atlas(&device, &queue);

        // Nearest mag keeps close-up voxels crisp. Linear min/mip stops the
        // distant shimmer that pure nearest mipmaps cause when the camera
        // moves. Anisotropy needs every filter to be Linear, so it stays at 1.
        let texture_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Texture Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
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
                    // 4 – Shadow grid header and slot table (fragment)
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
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
                ],
            });
        let shadow_grid = minerust::render::shadow_grid::ShadowGrid::new(&device);

        // ------------------------------------------------------------------ //
        // SSR (Screen-Space Reflections) targets
        // ------------------------------------------------------------------ //

        // Resolve opaque color for water refraction/reflection and create the
        // full-resolution depth pyramid used by realistic screen-space reflections.
        let (ssr_color_texture, ssr_color_view) =
            super::resize::create_ssr_targets(&device, &config, hdr_format);
        let (ssr_hiz_texture, ssr_hiz_view, ssr_hiz_mips, ssr_hiz_size) =
            super::resize::create_ssr_hiz_targets(&device, &config);
        // Deferred sun shadows, traced from the resolved depth above.
        let shadow_mask = super::shadow_mask::ShadowMask::new(
            &device,
            &config,
            &uniform_buffer,
            &ssr_hiz_view,
            &shadow_grid,
        );
        // Deferred GI, traced from the same resolved depth.
        let gi = super::gi::Gi::new(
            &device,
            &config,
            &super::gi::GiInputs {
                uniform_buffer: &uniform_buffer,
                resolved_depth: &ssr_hiz_view,
                shadow_grid: &shadow_grid,
                texture_atlas: &texture_view,
                texture_sampler: &texture_sampler,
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

        // Baked, tiling wave layers for the realistic water shader (see
        // `minerust::render::water_waves`). Uploaded once with full mips.
        let wave_mips = minerust::render::water_waves::bake_wave_textures(0x77a7e5);
        let wave_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Water Wave Textures"),
            size: wgpu::Extent3d {
                width: minerust::render::water_waves::WAVE_TEXTURE_SIZE,
                height: minerust::render::water_waves::WAVE_TEXTURE_SIZE,
                depth_or_array_layers: minerust::render::water_waves::WAVE_LAYER_COUNT,
            },
            mip_level_count: wave_mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, mip) in wave_mips.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &wave_texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &minerust::render::water_waves::to_rgba16f_bytes(&mip.texels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mip.size * 8),
                    rows_per_image: Some(mip.size),
                },
                wgpu::Extent3d {
                    width: mip.size,
                    height: mip.size,
                    depth_or_array_layers: minerust::render::water_waves::WAVE_LAYER_COUNT,
                },
            );
        }
        let wave_view = wave_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let wave_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Water Wave Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // ------------------------------------------------------------------ //
        // Water bind group layout & bind group
        // ------------------------------------------------------------------ //

        // Extends the base uniform/atlas layout with SSR and flow-map bindings:
        //   8 – SSR color texture (fragment)
        //   10 – SSR sampler       (fragment)
        //   11 – baked wave layers (vertex + fragment)
        //   12 – wave sampler, repeating with mips (vertex + fragment)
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
                        binding: 11,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 12,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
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
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&texture_sampler),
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
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&wave_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::Sampler(&wave_sampler),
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
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&texture_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: shadow_grid.bits_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: shadow_grid.header_buffer().as_entire_binding(),
                },
            ],
            label: Some("uniform_bind_group"),
        });

        let quad_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Quad Vertex Pulling Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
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
                    Some(&quad_bind_group_layout),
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
                    Some(&quad_bind_group_layout),
                ],
                immediate_size: 0,
            });

        let water_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Water Pipeline Layout"),
                bind_group_layouts: &[
                    Some(&water_bind_group_layout),
                    Some(&quad_bind_group_layout),
                ],
                immediate_size: 0,
            });

        // ------------------------------------------------------------------ //
        // Render pipelines
        // ------------------------------------------------------------------ //

        // --- Terrain depth prepass ---
        // Depth only, so the shadow mask can be traced for exactly the visible
        // pixels before shading. Opaque blocks need no fragment shader at
        // all; alpha-tested blocks run only the alpha test.
        let make_terrain_depth_pipeline = |label: &str, fragment_entry: Option<&str>| {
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
                fragment: fragment_entry.map(|entry| wgpu::FragmentState {
                    module: &terrain_shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[],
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
        let terrain_depth_pipeline = make_terrain_depth_pipeline("Terrain Depth Prepass Pipeline", None);
        let terrain_depth_cutout_pipeline =
            make_terrain_depth_pipeline("Terrain Cutout Depth Prepass Pipeline", Some("fs_depth_cutout"));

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

        // --- Crosshair / UI ---
        // No depth test at all so the crosshair always draws on top.
        // Sample count is 1 because the crosshair is drawn after MSAA resolve
        // (directly onto the swap-chain image).
        let crosshair_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("UI Pipeline"),
            layout: Some(&pipeline_layout),
            cache: None,
            vertex: wgpu::VertexState {
                module: &ui_shader,
                entry_point: Some("vs_ui"),
                compilation_options: Default::default(),
                buffers: &[Some(Vertex::desc())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ui_shader,
                entry_point: Some("fs_ui"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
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
            depth_stencil: None, // no depth test for UI
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
        });

        // --- Sun / Moon billboard ---
        // Rendered as a quad in world space; alpha-blended and depth-tested
        // (but no depth write) so the disc clips correctly behind terrain.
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
        // Sun billboard geometry
        // ------------------------------------------------------------------ //

        // A single unit quad in local space; the vertex shader billboards it
        // toward the camera and translates it to the sun/moon direction.
        let sun_normal = Vertex::pack_normal([0.0, 0.0, 1.0]);

        let sun_vertices = vec![
            Vertex {
                position: [-1.0, -1.0, 0.0],
                packed: Vertex::pack(sun_normal, [1.0, 1.0, 1.0], 0, 0, 1, 1),
            },
            Vertex {
                position: [1.0, -1.0, 0.0],
                packed: Vertex::pack(sun_normal, [1.0, 1.0, 1.0], 0, 1, 1, 1),
            },
            Vertex {
                position: [1.0, 1.0, 0.0],
                packed: Vertex::pack(sun_normal, [1.0, 1.0, 1.0], 0, 2, 1, 1),
            },
            Vertex {
                position: [-1.0, 1.0, 0.0],
                packed: Vertex::pack(sun_normal, [1.0, 1.0, 1.0], 0, 3, 1, 1),
            },
        ];
        let sun_indices: Vec<u32> = vec![0, 1, 2, 0, 2, 3];

        let sun_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sun Vertex Buffer"),
            contents: bytemuck::cast_slice(&sun_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sun_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sun Index Buffer"),
            contents: bytemuck::cast_slice(&sun_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // ------------------------------------------------------------------ //
        // World, camera, chunk loader
        // ------------------------------------------------------------------ //
        let world = Arc::new(parking_lot::RwLock::new(World::new()));
        let camera = Camera::new((0.0, WORLD_HEIGHT as f32 - 1.0, 0.0));
        log(
            LogLevel::Info,
            "World generation deferred until New World is clicked.",
        );

        let (seed, generator_version, generation) = {
            let world = world.read();
            (world.seed, world.generator_version, world.generation)
        };
        // `ChunkLoader` generates chunk data (terrain noise, biomes, structures)
        // on background threads.  It is seeded from the world so that chunk
        // generation is deterministic and seamlessly continuous across sessions.
        let chunk_loader = ChunkLoader::with_worker_count_and_version_and_config(
            minerust::get_chunk_worker_count(),
            seed,
            generator_version,
            generation,
        );

        // `MeshLoader` converts raw chunk block data into GPU vertex/index
        // buffers.  It runs on a pool of worker threads whose count is chosen
        // by `get_mesh_worker_count` (typically `num_cpus - 1`).
        let mesh_loader =
            minerust::MeshLoader::new(Arc::clone(&world), minerust::get_mesh_worker_count());

        // ------------------------------------------------------------------ //
        // Crosshair geometry
        // ------------------------------------------------------------------ //

        // `build_crosshair` returns a pre-built vertex/index list for a small
        // plus-sign rendered at the screen center in NDC coordinates.
        let (crosshair_vertices, crosshair_indices) = build_crosshair();
        let num_crosshair_indices = crosshair_indices.len() as u32;
        let crosshair_vertex_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Crosshair Vertex Buffer"),
                contents: bytemuck::cast_slice(&crosshair_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let crosshair_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Crosshair Index Buffer"),
            contents: bytemuck::cast_slice(&crosshair_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // ------------------------------------------------------------------ //
        // Text rendering (glyphon)
        // ------------------------------------------------------------------ //

        // `glyphon` is a GPU text renderer built on top of `cosmic-text` for
        // shaping and `swash` for rasterization.  Each `glyphon::Buffer` holds
        // shaped text for one UI element and is re-set whenever the displayed
        // string changes.

        let mut font_system = FontSystem::new();
        let ui_font = crate::ui::font::Font::load(&mut font_system);
        // Load the bundled Google Sans font so that text looks consistent
        // across all platforms regardless of system fonts installed.
        font_system.db_mut().load_font_data(
            include_bytes!("../../assets/fonts/GoogleSans_17pt-Regular.ttf").to_vec(),
        );

        let swash_cache = SwashCache::new();
        let cache = Cache::new(&device);
        let mut text_atlas = TextAtlas::new(&device, &queue, &cache, surface_format);
        let text_renderer = TextRenderer::new(
            &mut text_atlas,
            &device,
            wgpu::MultisampleState::default(),
            None,
        );
        let mut viewport = Viewport::new(&device, &cache);
        viewport.update(
            &queue,
            Resolution {
                width: config.width,
                height: config.height,
            },
        );

        // Pre-allocate one `glyphon::Buffer` per on-screen text element.
        // The `Metrics` (font size, line height) are set here and do not change
        // at runtime; only the text content is updated each frame.

        /// FPS counter displayed in the top-left corner.
        let fps_buffer = glyphon::Buffer::new(&mut font_system, Metrics::new(40.0, 48.0));

        // --- Menu text buffers ---
        let menu_title_buffer = glyphon::Buffer::new(&mut font_system, Metrics::new(42.0, 50.0));
        let menu_text_buffers = (0..10)
            .map(|_| glyphon::Buffer::new(&mut font_system, Metrics::new(24.0, 32.0)))
            .collect();

        // Hotbar slot name (e.g., "Stone Sword") displayed above the hotbar.
        let hotbar_label_buffer = glyphon::Buffer::new(&mut font_system, Metrics::new(22.0, 28.0));

        // ------------------------------------------------------------------ //
        // Depth-resolve compute pipeline
        // ------------------------------------------------------------------ //

        // After the MSAA opaque pass we resolve the multisampled depth buffer
        // directly into the half-resolution conservative Hi-Z seed.
        // The water shader reads opaque color and needs no depth copy.
        let depth_resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Depth Resolve Shader"),
            source: wgpu::ShaderSource::Wgsl(depth_resolve_source(msaa_sample_count).into()),
        });
        let depth_resolve_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Depth Resolve Bind Group Layout"),
                entries: &[
                    // 2 – full-resolution nearest depth (`ssr_hiz` texture)
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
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
        // God rays: quarter-resolution volumetric light ray march
        // ------------------------------------------------------------------ //
        let god_rays_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("God Rays Shader"),
            source: wgpu::ShaderSource::Wgsl(
                minerust::render::shadow_grid::god_rays_source().into(),
            ),
        });
        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let god_rays_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("God Rays Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    storage_entry(2),
                    storage_entry(3),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let god_rays_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("God Rays Pipeline Layout"),
                bind_group_layouts: &[Some(&god_rays_bind_group_layout)],
                immediate_size: 0,
            });
        let god_rays_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("God Rays Pipeline"),
            layout: Some(&god_rays_pipeline_layout),
            cache: None,
            module: &god_rays_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
        });
        // The march writes the raw (jittered) result; `denoise` filters it
        // into `god_rays_view`, which the composite pass upsamples.
        let god_rays_denoise_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("God Rays Denoise Pipeline"),
                layout: None,
                cache: None,
                module: &god_rays_shader,
                entry_point: Some("denoise"),
                compilation_options: Default::default(),
            });
        let (god_rays_texture, god_rays_view, god_rays_size) =
            super::resize::create_god_rays_target(&device, &config);
        let (god_rays_raw_texture, god_rays_raw_view, _) =
            super::resize::create_god_rays_target(&device, &config);
        let god_rays_bind_group = super::resize::create_god_rays_bind_group(
            &device,
            &god_rays_bind_group_layout,
            &uniform_buffer,
            &ssr_hiz_view,
            &shadow_grid,
            &god_rays_raw_view,
        );
        let god_rays_denoise_bind_group = super::resize::create_god_rays_denoise_bind_group(
            &device,
            &god_rays_denoise_pipeline,
            &god_rays_raw_view,
            &god_rays_view,
        );

        let cloud_renderer = super::clouds::CloudRenderer::new(
            &device,
            &config,
            &uniform_buffer,
            &ssr_hiz_view,
            hdr_format,
            msaa_sample_count,
        );

        // ------------------------------------------------------------------ //
        // Composite pipeline (post-processing blit)
        // ------------------------------------------------------------------ //

        // After all scene passes have written to `scene_color_texture`, the
        // composite pass applies any post-processing (e.g., underwater fog,
        // vignette) and blits the result to the swap-chain surface.
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Composite Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/composite.wgsl").into()),
        });

        // Intermediate single-sampled color target.  All MSAA-resolved
        // geometry ends up here before the final composite blit.
        let scene_color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Scene Color Texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: hdr_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let scene_color_view =
            scene_color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (menu_background_texture, menu_background_view) =
            create_menu_background_texture(&device, &queue);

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
                    // Quarter-resolution ray-marched god rays (bilateral upsampled).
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
                ],
            });
        // Nearest keeps the 1:1 scene blit sharp; bloom offsets still read
        // adjacent texels explicitly in the shader.
        let composite_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Composite Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let composite_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Composite Bind Group"),
            layout: &composite_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&scene_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&composite_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&god_rays_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&ssr_hiz_view),
                },
            ],
        });
        let menu_composite_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Menu Composite Bind Group"),
            layout: &composite_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&menu_background_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&composite_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&god_rays_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&ssr_hiz_view),
                },
            ],
        });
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
                compilation_options: Default::default(),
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
        // Indirect draw managers
        // ------------------------------------------------------------------ //

        // `IndirectManager` maintains GPU-side indirect draw argument buffers
        // and a compute shader that populates them after the Hi-Z occlusion
        // cull step.  One manager for opaque terrain, one for water.
        let mut indirect_manager = IndirectManager::new(&device);
        let water_indirect_manager =
            IndirectManager::with_budget(&device, IndirectBufferBudget::WATER);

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
            ],
        });

        // One cull bind group reads shared metadata and writes both command
        // streams, so the AABB/Hi-Z test runs once per subchunk.
        indirect_manager.update_bind_group(&device, &hiz_view, &water_indirect_manager);
        let terrain_quad_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Terrain Quad Vertex Pulling Bind Group"),
            layout: &quad_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: indirect_manager.quad_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: indirect_manager.subchunk_meta_buffer().as_entire_binding(),
                },
            ],
        });
        let water_quad_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Water Quad Vertex Pulling Bind Group"),
            layout: &quad_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: water_indirect_manager.quad_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: indirect_manager.subchunk_meta_buffer().as_entire_binding(),
                },
            ],
        });

        // ------------------------------------------------------------------ //
        // GPU timestamp profiler
        // ------------------------------------------------------------------ //
        let gpu_timestamp_profiler = supports_timestamp_queries.then(|| {
            super::state::GpuTimestampProfiler::new(&device, queue.get_timestamp_period())
        });

        // ------------------------------------------------------------------ //
        // Assemble and return State
        // ------------------------------------------------------------------ //

        Self {
            surface,
            device,
            queue,
            config,
            render_pipeline,
            cutout_pipeline,
            terrain_depth_pipeline,
            terrain_depth_cutout_pipeline,
            shadow_mask,
            gi,
            cloud_renderer,
            player_model_pipeline,
            water_pipeline,
            glass_pipeline,
            outline_pipeline,
            sun_pipeline,
            sky_pipeline,
            crosshair_pipeline,
            sun_vertex_buffer,
            sun_index_buffer,
            crosshair_vertex_buffer,
            crosshair_index_buffer,
            num_crosshair_indices,
            show_crosshair: true,
            inventory_vertex_buffer: None,
            inventory_index_buffer: None,
            inventory_num_indices: 0,
            last_inventory_revision: u64::MAX,
            inventory_buffer_size: [0, 0],
            inventory_cursor_vertex_buffer: None,
            inventory_cursor_index_buffer: None,
            outline_mesh: None,
            uniform_buffer,
            uniform_bind_group,
            terrain_quad_bind_group,
            water_quad_bind_group,
            depth_texture,
            msaa_texture_view,
            msaa_samples: msaa_sample_count,
            world,
            mesh_loader,
            dirty_mesh_queue: std::collections::VecDeque::new(),
            dirty_mesh_queued: rustc_hash::FxHashSet::default(),
            chunk_commit_allowance: minerust::MAX_CHUNK_COMMITS_PER_FRAME,
            camera,
            highlighted_block: None,
            input: InputState::default(),
            digging: DiggingState::default(),
            placement: super::state::BlockPlacementState::default(),
            inventory_open: false,
            inventory: {
                let mut inventory = minerust::Inventory::default();
                super::state::ensure_start_inventory(&mut inventory);
                inventory
            },
            item_entities: Vec::new(),
            next_entity_id: 1,
            window,
            frame_count: 0,
            last_fps_update: Instant::now(),
            current_fps: 0.0,
            frame_time_ms: 0.0,
            cpu_update_ms: 0.0,
            frame_profile: super::state::FrameProfile::default(),
            gpu_frame_profile: None,
            gpu_profile_log: Default::default(),
            gpu_timestamp_profiler,
            // Make the debug overlay populate on the first rendered frame.
            last_debug_text_update: Instant::now() - Duration::from_millis(100),
            cpu_time_sample_start: None,
            cpu_time_sample_frames: 0,
            last_redraw: Instant::now(),
            last_frame: Instant::now(),
            mouse_captured: false,
            chunks_rendered: 0,
            subchunks_rendered: 0,
            game_start_time: Instant::now(), // - std::time::Duration::from_secs_f32(3.14 / 0.005),
            coords_vertex_buffer: None,
            coords_index_buffer: None,
            coords_num_indices: 0,
            last_coords_position: (i32::MIN, i32::MIN, i32::MIN),
            progress_bar_vertex_buffer: None,
            progress_bar_index_buffer: None,
            texture_atlas,
            texture_view,
            texture_sampler,
            game_state: GameState::Menu,
            has_entered_world: false,
            menu_state: MenuState::default(),
            graphics,
            game_options,
            keybinds,
            shadow_grid,
            bench: super::bench::Bench::from_env(),
            sun_angle: minerust::SUN_START_ANGLE,
            sun_scrub: 0.0,
            is_underwater: 0.0,
            fluid_tick_accum: 0.0,
            sky_visibility: 1.0,
            remote_players: HashMap::new(),
            my_player_id: 0,
            last_position_send: Instant::now(),
            network_runtime: Some(
                tokio::runtime::Runtime::new().expect("Failed to create tokio runtime"),
            ),
            network_rx: None,
            network_tx: None,
            last_input_time: Instant::now(),
            player_model_vertex_buffer: None,
            player_model_index_buffer: None,
            player_model_num_indices: 0,
            player_model_vertex_capacity: 0,
            player_model_index_capacity: 0,
            chunk_loader,
            visible_chunk_columns: Vec::new(),
            visible_chunk_cache_center: (i32::MIN, i32::MIN),
            visible_chunk_columns_dirty: true,
            ssr_color_texture,
            ssr_color_view,
            ssr_hiz_texture,
            ssr_hiz_view,
            ssr_hiz_mips,
            ssr_hiz_size,
            ssr_sampler,
            wave_texture,
            wave_view,
            wave_sampler,
            water_bind_group,
            water_bind_group_layout,
            surface_format,
            font_system,
            ui_font,
            swash_cache,
            text_atlas,
            text_renderer,
            viewport,
            fps_buffer,
            show_debug_overlay: false,
            occlusion_culling_enabled: true,
            menu_title_buffer,
            menu_text_buffers,
            hotbar_label_buffer,
            hotbar_label_width: 0.0,
            inventory_count_buffers: Vec::new(),
            hotbar_count_buffers: Vec::new(),
            inventory_count_texts: Vec::new(),
            hotbar_count_texts: Vec::new(),
            player_label_buffers: Vec::new(),
            composite_pipeline,
            composite_bind_group,
            menu_composite_bind_group,
            scene_color_texture,
            scene_color_view,
            menu_background_texture,
            menu_background_view,
            indirect_manager,
            water_indirect_manager,
            hiz_texture,
            hiz_view,
            hiz_mips,
            hiz_pipeline,
            hiz_bind_groups,
            hiz_bind_group_layout,
            hiz_size,
            hiz_valid: false,
            depth_resolve_pipeline,
            depth_resolve_bind_group,
            god_rays_texture,
            god_rays_raw_texture,
            god_rays_raw_view,
            god_rays_denoise_pipeline,
            god_rays_denoise_bind_group,
            god_rays_view,
            god_rays_size,
            god_rays_pipeline,
            god_rays_bind_group,
            supports_indirect_count,
            inventory_ui: Default::default(),
            hotbar_vertex_buffer: None,
            hotbar_index_buffer: None,
            hotbar_num_indices: 0,
            hotbar_dirty: true,
            last_hotbar_slot: usize::MAX,
            last_hotbar_inventory_revision: u64::MAX,
            cursor_position: None,
            modifiers: Default::default(),
        }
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

    /// Creates a multisampled color texture used as the MSAA render target.
    ///
    /// All geometry passes render into this texture.  At the end of each frame
    /// it is resolved to the single-sampled `scene_color_texture` (and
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
            // A render attachment; with anti-aliasing off (one sample) it is
            // copied instead of resolved, hence `COPY_SRC`.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        msaa_texture.create_view(&wgpu::TextureViewDescriptor::default())
    }
}
