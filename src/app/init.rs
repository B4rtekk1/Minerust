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
    Camera, DiggingState, IndirectBufferBudget, IndirectManager, InputState, SEA_LEVEL,
    Uniforms, Vertex, WORLD_HEIGHT, World, build_crosshair,
};

use super::state::State;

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

        // Platform-native default backend: DX12 on Windows, Metal on macOS,
        // everything else (Linux, ...) uses all available backends.
        // `WGPU_BACKEND` (e.g. `dx12`, `vulkan`) overrides the choice, for
        // drivers that crash on one of them.
        #[cfg(target_os = "windows")]
        let default_backends = wgpu::Backends::DX12;
        #[cfg(target_os = "macos")]
        let default_backends = wgpu::Backends::METAL;
        // Vertex shaders read storage buffers, which many phones' OpenGL
        // drivers do not allow.
        #[cfg(target_os = "android")]
        let default_backends = wgpu::Backends::VULKAN;
        #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "android")))]
        let default_backends = wgpu::Backends::all();
        let backend = default_backends.with_env();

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
        } else if !minerust::MOBILE {
            // The light renderer issues direct draws, which always allow it.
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
        // (The light renderer has no passes worth timing separately.)
        let supports_timestamp_queries =
            !minerust::MOBILE && adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY);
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

        // wgpu's default handler panics with the error text on stderr only;
        // log it first so crash reports carry the validation message.
        device.on_uncaptured_error(Arc::new(|error| {
            log(LogLevel::Error, &format!("wgpu error: {error}"));
            panic!("wgpu error: {error}");
        }));
        device.set_device_lost_callback(|reason, message| {
            // `Destroyed` is the normal drop at exit.
            if reason == wgpu::DeviceLostReason::Destroyed {
                return;
            }
            log(
                LogLevel::Error,
                &format!("GPU device lost ({reason:?}): {message}"),
            );
        });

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

        let config = wgpu::SurfaceConfiguration {
            // TEMP-CAPTURE: COPY_SRC, where the surface allows it.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | (surface_caps.usages & wgpu::TextureUsages::COPY_SRC),
            format: surface_format,
            width: size.width,
            height: size.height,
            // Prefer Immediate, then Mailbox, then Fifo according to support.
            // In particular, Wayland surfaces may not support Immediate.
            // Benchmarks can lift the display's frame rate limit.
            present_mode: if std::env::var("MINERUST_PRESENT").is_ok_and(|v| v == "novsync") {
                wgpu::PresentMode::AutoNoVsync
            } else {
                minerust::DEFAULT_PRESENT_MODE
            },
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
        // Settings
        // ------------------------------------------------------------------ //

        // Player settings (`settings.toml`). The render distance must be set
        // before the world and chunk loader are created below.
        let settings = super::settings::Settings::load();
        let mut graphics = settings.graphics;
        if let Some(resolution) = super::graphics::GodRaysResolution::from_env() {
            graphics.god_rays = resolution;
        }
        if let Some(aa) = super::graphics::AntiAliasing::from_env() {
            graphics.anti_aliasing = aa;
        }
        let game_options = settings.game;
        minerust::set_render_distance(game_options.render_distance);
        let keybinds = super::keybinds::Keybinds::load();

        let ui_shader = minerust::render::shader::create_shader_module(&device, wgpu::ShaderModuleDescriptor {
            label: Some("UI Shader"),
            // Renders flat UI geometry (crosshair, hotbar) in screen space with
            // alpha blending; no depth test.
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/ui.wgsl").into()),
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
                fog_far: game_options.fog_far(),
                reflection_distance: (minerust::render_distance() * minerust::CHUNK_SIZE) as f32 * 0.5,
                render_radius: minerust::render_distance() as f32,
                _reflection_padding: [0.0; 2],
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
        // Indirect draw managers
        // ------------------------------------------------------------------ //

        // `IndirectManager` maintains GPU-side indirect draw argument buffers
        // and a compute shader that populates them after the Hi-Z occlusion
        // cull step.  One manager for opaque terrain, one for water.
        let mut indirect_manager = IndirectManager::new(&device);
        let water_indirect_manager =
            IndirectManager::with_budget(&device, IndirectBufferBudget::WATER);

        // ------------------------------------------------------------------ //
        // World renderer
        // ------------------------------------------------------------------ //
        let super::scene::SceneSetup {
            scene,
            uniform_bind_group_layout,
            uniform_bind_group,
        } = super::scene::Scene::new(super::scene::SceneInit {
            adapter: &adapter,
            device: &device,
            queue: &queue,
            config: &config,
            graphics,
            uniform_buffer: &uniform_buffer,
            texture_view: &texture_view,
            texture_sampler: &texture_sampler,
            quad_bind_group_layout: &quad_bind_group_layout,
            indirect_manager: &mut indirect_manager,
            water_indirect_manager: &water_indirect_manager,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("UI Pipeline Layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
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
            depth_stencil: super::scene::hud_depth_stencil(), // no depth test for UI
            multisample: wgpu::MultisampleState {
                count: 1,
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
            super::scene::hud_depth_stencil(),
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

        let terrain_quad_bind_group = Self::create_quad_bind_group(
            &device,
            &quad_bind_group_layout,
            &indirect_manager,
            &indirect_manager,
        );
        let water_quad_bind_group = Self::create_quad_bind_group(
            &device,
            &quad_bind_group_layout,
            &water_indirect_manager,
            &indirect_manager,
        );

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
            surface: Some(surface),
            #[cfg(target_os = "android")]
            instance,
            device,
            queue,
            config,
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
            scene,
            quad_bind_group_layout,
            uniform_buffer,
            uniform_bind_group,
            terrain_quad_bind_group,
            water_quad_bind_group,
            world,
            mesh_loader,
            dirty_mesh_queue: std::collections::VecDeque::new(),
            dirty_mesh_queued: rustc_hash::FxHashSet::default(),
            deferred_mesh_results: std::collections::VecDeque::new(),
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
            #[cfg(feature = "mobile")]
            touch: Default::default(),
            chunks_rendered: 0,
            subchunks_rendered: 0,
            game_start_time: Instant::now(), // - std::time::Duration::from_secs_f32(3.14 / 0.005),
            coords_vertex_buffer: None,
            coords_index_buffer: None,
            coords_vertex_capacity: 0,
            coords_index_capacity: 0,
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
            bench: super::bench::Bench::from_env(),
            // `MINERUST_SUN_ANGLE` (radians, 0 = sunrise) pins the start time
            // of day for screenshots and benchmarks.
            sun_angle: std::env::var("MINERUST_SUN_ANGLE")
                .ok()
                .and_then(|angle| angle.parse().ok())
                .unwrap_or(minerust::SUN_START_ANGLE),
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
            menu_geometry_cache: None,
            menu_text_signature: None,
            save_available: std::path::Path::new(minerust::DEFAULT_WORLD_FILE).exists(),
            hotbar_label_buffer,
            hotbar_label_width: 0.0,
            inventory_count_buffers: Vec::new(),
            hotbar_count_buffers: Vec::new(),
            hotbar_count_values: Vec::new(),
            inventory_count_values: Vec::new(),
            inventory_count_slots: Vec::with_capacity(36),
            inventory_count_counts: Vec::with_capacity(36),
            player_label_buffers: Vec::new(),
            indirect_manager,
            water_indirect_manager,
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

    /// Binds a manager's quads and the metadata of all subchunks (owned by
    /// the terrain manager) for vertex pulling.
    pub(super) fn create_quad_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        quads: &IndirectManager,
        terrain: &IndirectManager,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Quad Vertex Pulling Bind Group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: quads.quad_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: terrain.subchunk_meta_buffer().as_entire_binding(),
                },
            ],
        })
    }
}
