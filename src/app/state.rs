use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use glyphon::{FontSystem, SwashCache, TextAtlas, TextRenderer, Viewport};
use wgpu;
use winit::{keyboard::ModifiersState, window::Window};

use super::graphics::{AntiAliasing, WaterQuality};
use crate::multiplayer::player::RemotePlayer;
use crate::multiplayer::protocol::Packet;
use crate::ui::font::Font;
use crate::ui::menu::{GameState, MenuAction, MenuField, MenuScreen, MenuState};
use minerust::SubchunkKey;
use minerust::chunk_loader::ChunkLoader;
use minerust::{Camera, DiggingState, IndirectManager, InputState, World};
use rustc_hash::FxHashSet;

/// Gives the player every stack of the `start_inventory` list in
/// `assets/items.json` that they do not already carry.
pub(super) fn ensure_start_inventory(inventory: &mut minerust::Inventory) {
    let registry = minerust::item_registry();
    for &(item, count) in registry.start_inventory() {
        let owned = (0..minerust::player::inventory::INVENTORY_SLOT_COUNT)
            .filter_map(|index| inventory.get_flat(index))
            .any(|stack| stack.item == item);
        if !owned {
            let _ = inventory.insert_hotbar_first(registry.new_stack(item, count), registry);
        }
    }
}

/// Depth-resolve shader source specialised for `samples` per pixel.
pub(super) fn depth_resolve_source(samples: u32) -> String {
    let source = include_str!("../shaders/depth_resolve.wgsl").replace(
        "const SAMPLE_COUNT: i32 = 4;",
        &format!("const SAMPLE_COUNT: i32 = {samples};"),
    );
    if samples > 1 {
        source
    } else {
        source
            .replace("texture_depth_multisampled_2d", "texture_depth_2d")
            .replace("texture_multisampled_2d<u32>", "texture_2d<u32>")
    }
}

/// Tracks block placement while RMB is held so repeat placement stays in one line.
#[derive(Default)]
pub struct BlockPlacementState {
    pub anchor: Option<(i32, i32, i32)>,
    pub last: Option<(i32, i32, i32)>,
    pub axis: Option<usize>,
    pub cooldown: f32,
}

impl BlockPlacementState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Raw wall-clock timings from one frame.  Unlike the process CPU-time
/// average, every field here is sampled in the same frame, so child sums are
/// meaningful when diagnosing overlaps or gaps in instrumentation.
#[derive(Debug, Default, Clone, Copy)]
pub struct FrameProfile {
    pub update_ms: f32,
    pub network_ms: f32,
    pub chunk_poll_ms: f32,
    pub physics_snapshot_ms: f32,
    pub chunk_requests_ms: f32,
    pub chunk_commit_ms: f32,
    pub mesh_commit_ms: f32,
    pub frame_preparation_ms: f32,
    pub camera_matrices_ms: f32,
    pub visible_cache_ms: f32,
    pub uniform_upload_ms: f32,
    pub render_chunk_scan_ms: f32,
    pub mesh_request_submit_ms: f32,
    pub remote_players_ms: f32,
    /// Waiting for the swap-chain image (GPU/display back-pressure).
    pub acquire_ms: f32,
    /// Sun-shadow grid streaming.
    pub shadow_grid_ms: f32,
    /// Recording every render pass between preparation and the text pass.
    pub encode_ms: f32,
    /// Text shaping, glyph atlas preparation and the text pass.
    pub text_ms: f32,
    /// `queue.submit` plus `present`.
    pub submit_ms: f32,
    /// Whole `render()` call.
    pub render_ms: f32,
}

/// GPU durations from the most recently completed timestamp-query readback.
/// Values are deliberately a few frames behind: waiting for the current frame
/// would turn this diagnostic overlay into a GPU synchronization point.
#[derive(Debug, Default, Clone, Copy)]
pub struct GpuFrameProfile {
    pub frame_ms: f32,
    pub cull_ms: f32,
    /// Prepass through shading: the sub-intervals below plus depth resolve
    /// and Hi-Z.
    pub opaque_ms: f32,
    pub prepass_ms: f32,
    pub shadow_mask_ms: f32,
    pub gi_ms: f32,
    /// Terrain shading pass (plus player models, sky and sun).
    pub shading_ms: f32,
    pub depth_resolve_ms: f32,
    pub hiz_ms: f32,
    pub water_ms: f32,
    /// Temporal anti-aliasing resolve.
    pub taa_ms: f32,
    /// Bloom chain and auto exposure.
    pub bloom_ms: f32,
    pub composite_ms: f32,
    pub ui_ms: f32,
    pub text_ms: f32,
    /// Volumetric light shafts: march, temporal accumulation and denoise.
    pub god_rays_ms: f32,
}

/// Optional periodic log of averaged GPU pass times, enabled with the
/// `MINERUST_GPU_LOG=1` environment variable. Useful for before/after
/// comparisons of rendering changes without a profiler.
pub struct GpuProfileLog {
    enabled: bool,
    started: std::time::Instant,
    frames: u32,
    sum: GpuFrameProfile,
}

impl Default for GpuProfileLog {
    fn default() -> Self {
        Self {
            enabled: std::env::var("MINERUST_GPU_LOG").is_ok_and(|v| v == "1"),
            started: std::time::Instant::now(),
            frames: 0,
            sum: GpuFrameProfile::default(),
        }
    }
}

impl GpuProfileLog {
    pub fn record(&mut self, p: &GpuFrameProfile) {
        if !self.enabled {
            return;
        }
        let s = &mut self.sum;
        s.frame_ms += p.frame_ms;
        s.cull_ms += p.cull_ms;
        s.opaque_ms += p.opaque_ms;
        s.prepass_ms += p.prepass_ms;
        s.shadow_mask_ms += p.shadow_mask_ms;
        s.gi_ms += p.gi_ms;
        s.shading_ms += p.shading_ms;
        s.depth_resolve_ms += p.depth_resolve_ms;
        s.hiz_ms += p.hiz_ms;
        s.water_ms += p.water_ms;
        s.taa_ms += p.taa_ms;
        s.bloom_ms += p.bloom_ms;
        s.composite_ms += p.composite_ms;
        s.god_rays_ms += p.god_rays_ms;
        s.ui_ms += p.ui_ms;
        s.text_ms += p.text_ms;
        self.frames += 1;
        if self.started.elapsed().as_secs_f32() < 5.0 {
            return;
        }
        let n = self.frames.max(1) as f32;
        crate::logger::log(
            crate::logger::LogLevel::Info,
            &format!(
                "GPU avg over {} frames: frame {:.3} ms, opaque {:.3} (prepass {:.3}, shadow mask {:.3}, gi {:.3}, shading {:.3}), water {:.3}, taa {:.3}, bloom+exposure {:.3}, composite {:.3}, god rays {:.3}, cull {:.3}, hiz {:.3}",
                self.frames,
                s.frame_ms / n,
                s.opaque_ms / n,
                s.prepass_ms / n,
                s.shadow_mask_ms / n,
                s.gi_ms / n,
                s.shading_ms / n,
                s.water_ms / n,
                s.taa_ms / n,
                s.bloom_ms / n,
                s.composite_ms / n,
                s.god_rays_ms / n,
                s.cull_ms / n,
                s.hiz_ms / n,
            ),
        );
        *self = Self {
            enabled: true,
            ..Self::default()
        };
    }
}

const GPU_TIMESTAMP_COUNT: u32 = 28;
const GPU_TIMESTAMP_READBACKS: usize = 4;

struct GpuTimestampReadback {
    buffer: wgpu::Buffer,
    map_requested: bool,
    map_status: Arc<AtomicU8>,
}

/// Timestamp query resources plus a small readback ring.  Each frame resolves
/// its queries into a different buffer, so mapping a prior frame never stalls
/// command recording for the next one.
pub struct GpuTimestampProfiler {
    pub query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    readbacks: Vec<GpuTimestampReadback>,
    timestamp_period_ns: f32,
}

impl GpuTimestampProfiler {
    pub fn new(device: &wgpu::Device, timestamp_period_ns: f32) -> Self {
        let byte_len = GPU_TIMESTAMP_COUNT as u64 * std::mem::size_of::<u64>() as u64;
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("GPU Frame Timestamp Queries"),
            ty: wgpu::QueryType::Timestamp,
            count: GPU_TIMESTAMP_COUNT,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU Timestamp Resolve Buffer"),
            size: byte_len,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readbacks = (0..GPU_TIMESTAMP_READBACKS)
            .map(|index| GpuTimestampReadback {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("GPU Timestamp Readback {index}")),
                    size: byte_len,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                map_requested: false,
                map_status: Arc::new(AtomicU8::new(0)),
            })
            .collect();
        Self {
            query_set,
            resolve_buffer,
            readbacks,
            timestamp_period_ns,
        }
    }

    pub fn acquire_readback(&self) -> Option<usize> {
        self.readbacks.iter().position(|slot| !slot.map_requested)
    }

    pub fn encode_resolve(&self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
        let byte_len = GPU_TIMESTAMP_COUNT as u64 * std::mem::size_of::<u64>() as u64;
        encoder.resolve_query_set(
            &self.query_set,
            0..GPU_TIMESTAMP_COUNT,
            &self.resolve_buffer,
            0,
        );
        encoder.copy_buffer_to_buffer(
            &self.resolve_buffer,
            0,
            &self.readbacks[slot].buffer,
            0,
            byte_len,
        );
    }

    pub fn request_readback(&mut self, slot: usize) {
        let readback = &mut self.readbacks[slot];
        readback.map_requested = true;
        readback.map_status.store(0, Ordering::Release);
        let status = Arc::clone(&readback.map_status);
        readback
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                status.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
            });
    }

    pub fn poll(&mut self) -> Option<GpuFrameProfile> {
        for readback in &mut self.readbacks {
            if !readback.map_requested {
                continue;
            }
            match readback.map_status.load(Ordering::Acquire) {
                0 => continue,
                2 => {
                    readback.map_requested = false;
                    readback.map_status.store(0, Ordering::Release);
                }
                _ => {
                    let bytes = readback.buffer.slice(..).get_mapped_range().ok()?;
                    let timestamps: Vec<u64> = bytes
                        .chunks_exact(std::mem::size_of::<u64>())
                        .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("u64 timestamp")))
                        .collect();
                    drop(bytes);
                    readback.buffer.unmap();
                    readback.map_requested = false;
                    readback.map_status.store(0, Ordering::Release);
                    let ms = |start: usize, end: usize| {
                        timestamps[end].saturating_sub(timestamps[start]) as f64
                            * self.timestamp_period_ns as f64
                            / 1_000_000.0
                    };
                    return Some(GpuFrameProfile {
                        frame_ms: ms(0, 15) as f32,
                        cull_ms: ms(0, 1) as f32,
                        opaque_ms: ms(2, 3) as f32,
                        prepass_ms: ms(2, 22) as f32,
                        shadow_mask_ms: ms(23, 24) as f32,
                        gi_ms: ms(25, 26) as f32,
                        shading_ms: ms(27, 3) as f32,
                        depth_resolve_ms: ms(4, 5) as f32,
                        hiz_ms: ms(6, 7) as f32,
                        water_ms: ms(8, 9) as f32,
                        taa_ms: ms(16, 17) as f32,
                        bloom_ms: ms(18, 19) as f32,
                        composite_ms: ms(10, 11) as f32,
                        ui_ms: ms(12, 13) as f32,
                        text_ms: ms(14, 15) as f32,
                        god_rays_ms: ms(20, 21) as f32,
                    });
                }
            }
        }
        None
    }
}

impl FrameProfile {
    pub fn update_children_ms(&self) -> f32 {
        self.network_ms
            + self.chunk_poll_ms
            + self.physics_snapshot_ms
            + self.chunk_requests_ms
            + self.chunk_commit_ms
            + self.mesh_commit_ms
    }
}

/// Cache key for the menu background/button geometry.  The buffers are
/// rewritten only when one of these inputs changes instead of being allocated
/// on every frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MenuGeometryKey {
    pub width: u32,
    pub height: u32,
    pub screen: MenuScreen,
    pub has_world: bool,
    pub save_available: bool,
    pub active: Option<MenuAction>,
    pub focused: MenuField,
    pub render_distance: i32,
}

/// Cached GPU buffers holding the current menu geometry.
pub struct MenuGeometryCache {
    pub key: MenuGeometryKey,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub vertex_capacity: usize,
    pub index_capacity: usize,
    pub num_indices: u32,
}

/// Inputs that determine the shaped menu text buffers.  Comparing this
/// signature avoids re-shaping every label on every menu frame.
#[derive(Debug, Clone, PartialEq)]
pub struct MenuTextSignature {
    pub width: u32,
    pub height: u32,
    pub screen: MenuScreen,
    pub has_world: bool,
    pub save_available: bool,
    pub server_address: String,
    pub username: String,
    pub selected_field: MenuField,
    pub selected_all: bool,
    pub error_message: Option<String>,
    pub status_message: Option<String>,
    pub present_mode: wgpu::PresentMode,
    pub water: WaterQuality,
    pub anti_aliasing: AntiAliasing,
    pub aa_active: bool,
    pub msaa_samples: u32,
    pub shadows: bool,
    pub fog: bool,
    pub full_reflection_distance: bool,
    pub render_distance: i32,
}

/// Central application state owned by the main thread.
///
/// `State` is the single source of truth for all GPU resources, world data,
/// camera, input, UI, and multiplayer state.  It is created once during
/// initialization and lives for the duration of the process.
///
/// # Field groupings
/// The fields are logically organized as follows (in declaration order):
///
/// - **wgpu surface & device** – `surface`, `device`, `queue`, `config`,
///   `surface_format`.
/// - **Render pipelines** – one pipeline per render pass
///   (`render_pipeline`, `water_pipeline`, `sun_pipeline`, etc.).
/// - **Static geometry buffers** – sun quad, crosshair.
/// - **Uniforms & bind groups** – shared uniform buffer and per-pass bind groups.
/// - **Render targets** – depth, MSAA, SSR, scene color, Hi-Z pyramid.
/// - **World & camera** – the shared `World` behind an `RwLock`, camera, and
///   input state.
/// - **Frame timing & stats** – FPS counter, frame time, CPU update time.
/// - **UI buffers** – HUD vertex/index buffers (coordinates, progress bar,
///   hotbar) and all `glyphon` text buffers.
/// - **Multiplayer** – remote player map, player ID, network channels, and the
///   async Tokio runtime.
/// - **Streaming** – `ChunkLoader` for background generation and `MeshLoader`
///   for background meshing.
/// - **Indirect rendering** – `IndirectManager` for terrain and water, Hi-Z
///   pipeline and bind groups.
/// - **Post-processing** – composite pipeline and SSR resources.
pub struct State {
    // -------------------------------------------------------------------------
    // wgpu core
    // -------------------------------------------------------------------------
    /// The wgpu rendering surface backed by the OS window.
    pub surface: wgpu::Surface<'static>,
    /// Logical GPU device; used to create all GPU resources.
    pub device: wgpu::Device,
    /// Command queue for submitting work to the GPU.
    pub queue: wgpu::Queue,
    /// Surface configuration (size, format, present mode).
    pub config: wgpu::SurfaceConfiguration,
    /// Pixel format of the swap-chain surface (cached to avoid repeated lookups).
    pub surface_format: wgpu::TextureFormat,

    // -------------------------------------------------------------------------
    // Render pipelines
    // -------------------------------------------------------------------------
    /// Main opaque terrain render pipeline.
    pub render_pipeline: wgpu::RenderPipeline,
    /// Terrain pipeline for alpha-tested blocks (leaves, dead bushes).
    pub cutout_pipeline: wgpu::RenderPipeline,
    /// Depth-only prepass of opaque terrain (no fragment shader).
    pub terrain_depth_pipeline: wgpu::RenderPipeline,
    /// Depth prepass of alpha-tested terrain (alpha test only).
    pub terrain_depth_cutout_pipeline: wgpu::RenderPipeline,
    /// Deferred sun-shadow mask traced between the prepass and shading.
    pub shadow_mask: super::shadow_mask::ShadowMask,
    /// Deferred, denoised one-bounce GI (group 3 of the terrain pipelines).
    pub gi: super::gi::Gi,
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
    /// Screen-space crosshair render pipeline.
    pub crosshair_pipeline: wgpu::RenderPipeline,
    /// Full-screen composite pipeline that resolves MSAA and applies post-FX.
    pub composite_pipeline: wgpu::RenderPipeline,
    /// Compute pipeline that resolves the MSAA depth buffer in one pass into
    /// the full-resolution nearest depth (`ssr_hiz`) and the half-resolution
    /// Hi-Z seed.
    pub depth_resolve_pipeline: wgpu::ComputePipeline,

    // -------------------------------------------------------------------------
    // Static geometry buffers
    // -------------------------------------------------------------------------
    /// Vertex buffer for the sun disc quad.
    pub sun_vertex_buffer: wgpu::Buffer,
    /// Index buffer for the sun disc quad.
    pub sun_index_buffer: wgpu::Buffer,
    /// Vertex buffer for the screen-space crosshair geometry.
    pub crosshair_vertex_buffer: wgpu::Buffer,
    /// Index buffer for the screen-space crosshair geometry.
    pub crosshair_index_buffer: wgpu::Buffer,
    /// Number of indices in the crosshair index buffer.
    pub num_crosshair_indices: u32,
    /// Whether the in-game crosshair and hotbar are rendered.
    pub show_crosshair: bool,
    /// Cached full-inventory geometry; rebuilt only after storage/layout changes.
    pub inventory_vertex_buffer: Option<wgpu::Buffer>,
    pub inventory_index_buffer: Option<wgpu::Buffer>,
    pub inventory_num_indices: u32,
    pub last_inventory_revision: u64,
    pub inventory_buffer_size: [u32; 2],
    /// Reused dynamic cursor buffers; contents are updated, never recreated per frame.
    pub inventory_cursor_vertex_buffer: Option<wgpu::Buffer>,
    pub inventory_cursor_index_buffer: Option<wgpu::Buffer>,
    /// Targeted-block outline geometry, rebuilt only when the block or its
    /// neighbours change: (block position and type, neighbour types), vertex
    /// buffer, index buffer, index count.
    pub outline_mesh: Option<(
        (i32, i32, i32, minerust::BlockType, [minerust::BlockType; 6]),
        wgpu::Buffer,
        wgpu::Buffer,
        u32,
    )>,

    // -------------------------------------------------------------------------
    // Uniforms and bind groups
    // -------------------------------------------------------------------------
    /// Uniform buffer containing per-frame data (view-proj, sun direction, etc.).
    pub uniform_buffer: wgpu::Buffer,
    /// Bind group that exposes `uniform_buffer` and the texture atlas to shaders.
    pub uniform_bind_group: wgpu::BindGroup,
    /// Descriptor and subchunk metadata buffers for opaque terrain vertex pulling.
    pub terrain_quad_bind_group: wgpu::BindGroup,
    /// Descriptor and subchunk metadata buffers for water vertex pulling.
    pub water_quad_bind_group: wgpu::BindGroup,
    /// Bind group for the water pass (opaque scene color + sampler).
    pub water_bind_group: wgpu::BindGroup,
    /// Layout of `water_bind_group`; kept alive so the bind group can be rebuilt
    /// when the window resizes.
    pub water_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group for the composite pass (scene color + SSR resources).
    /// One per TAA history parity (`PostFx::output_index`).
    pub composite_bind_groups: [wgpu::BindGroup; 2],
    /// TAA, bloom and auto exposure.
    pub post: super::post::PostFx,
    /// Bind group for the main-menu background image composite pass.
    pub menu_composite_bind_group: wgpu::BindGroup,
    /// Bind group for the depth-resolve compute pass.
    pub depth_resolve_bind_group: wgpu::BindGroup,

    // -------------------------------------------------------------------------
    // Render targets and textures
    // -------------------------------------------------------------------------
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
    pub scene_color_texture: wgpu::Texture,
    /// View of `scene_color_texture`.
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
    pub god_rays: super::god_rays::GodRays,
    /// Sampler used when reading SSR textures in the water and composite passes.
    pub ssr_sampler: wgpu::Sampler,
    /// The 16-layer `Texture2DArray` holding all block textures.
    /// Kept alive by the bind group; annotated `#[allow(dead_code)]`.
    #[allow(dead_code)]
    pub texture_atlas: wgpu::Texture,
    /// View of `texture_atlas` as a `D2Array`.
    /// Kept alive by the bind group; annotated `#[allow(dead_code)]`.
    #[allow(dead_code)]
    pub texture_view: wgpu::TextureView,
    /// Sampler used when reading the texture atlas in terrain/water shaders.
    /// Kept alive by the bind group; annotated `#[allow(dead_code)]`.
    #[allow(dead_code)]
    pub texture_sampler: wgpu::Sampler,
    // -------------------------------------------------------------------------
    // Hi-Z (hierarchical depth) occlusion culling
    // -------------------------------------------------------------------------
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

    // -------------------------------------------------------------------------
    // World, camera, and input
    // -------------------------------------------------------------------------
    /// Shared voxel world, protected by a reader-writer lock so background
    /// generation and meshing threads can read concurrently.
    pub world: Arc<parking_lot::RwLock<World>>,
    /// First-person camera (position, yaw, pitch, velocity).
    pub camera: Camera,
    /// Block currently under the crosshair and within reach, if any.
    pub highlighted_block: Option<(i32, i32, i32)>,
    /// Snapshot of keyboard and mouse button state updated each event.
    pub input: InputState,
    /// Block-breaking progress tracker for the currently targeted block.
    pub digging: DiggingState,
    /// Repeat-placement tracker used while the right mouse button is held.
    pub placement: BlockPlacementState,
    /// True while the mouse-driven inventory overlay is open.
    pub inventory_open: bool,
    /// Player-owned item stacks. World drops are inserted here only on pickup.
    pub inventory: minerust::Inventory,
    /// UI-only cursor stack; it is not player-owned storage.
    pub inventory_ui: minerust::InventoryUiState,
    /// Dropped item stacks currently simulated in the world.
    pub item_entities: Vec<minerust::ItemEntity>,
    /// Monotonic ID source for locally spawned item entities.
    pub next_entity_id: minerust::EntityId,
    /// The OS window; shared with the event loop and network thread.
    pub window: Arc<Window>,
    /// Whether the cursor is captured (hidden and locked to the window center).
    pub mouse_captured: bool,
    /// Last known cursor position in logical pixels (used for menu interaction).
    pub cursor_position: Option<(f32, f32)>,
    /// Current keyboard modifier state, updated from winit modifier events.
    pub modifiers: ModifiersState,

    // -------------------------------------------------------------------------
    // Frame timing and performance stats
    // -------------------------------------------------------------------------
    /// Total number of frames rendered since startup.
    pub frame_count: u32,
    /// `Instant` of the last FPS counter refresh.
    pub last_fps_update: Instant,
    /// Smoothed frames-per-second value displayed in the HUD.
    pub current_fps: f32,
    /// Last frame's total wall-clock time in milliseconds.
    pub frame_time_ms: f32,
    /// CPU time used by the last complete frame, in milliseconds. On Windows
    /// this is user + kernel time for the whole process.
    pub cpu_update_ms: f32,
    /// Per-section raw wall-clock timings from the most recently completed frame.
    pub frame_profile: FrameProfile,
    /// Timestamp-query results from a previously completed GPU frame.
    pub gpu_frame_profile: Option<GpuFrameProfile>,
    pub gpu_profile_log: GpuProfileLog,
    /// `None` if the selected adapter does not expose timestamp queries.
    pub gpu_timestamp_profiler: Option<GpuTimestampProfiler>,
    /// Time at which the dynamic debug text was last shaped.  The overlay is
    /// still drawn every frame, but its text need not be rebuilt at render rate.
    pub last_debug_text_update: Instant,
    /// Start of the CPU-time sampling window used to average short frames.
    pub cpu_time_sample_start: Option<(f64, Instant)>,
    /// Completed frames collected in the current CPU-time sample window.
    pub cpu_time_sample_frames: u32,
    /// `Instant` of the last `request_redraw` call (used to throttle redraws).
    pub last_redraw: Instant,
    /// `Instant` at the start of the previous frame (used to compute `dt`).
    pub last_frame: Instant,
    /// `Instant` when the game session started (used for elapsed-time uniforms).
    pub game_start_time: Instant,
    /// Number of chunk columns that produced at least one draw call last frame.
    pub chunks_rendered: u32,
    /// Number of individual subchunks drawn last frame (post-culling).
    pub subchunks_rendered: u32,
    /// `Instant` of the last keyboard/mouse event (used for input timeout).
    pub last_input_time: Instant,
    /// Whether the GPU supports `multi_draw_indirect_count`; falls back to a
    /// fixed draw-count path when `false`.
    pub supports_indirect_count: bool,

    // -------------------------------------------------------------------------
    // Streaming: chunk generation and mesh building
    // -------------------------------------------------------------------------
    /// Submits chunk generation requests to background threads and collects results.
    pub chunk_loader: ChunkLoader,
    /// Submits subchunk mesh-build requests to background threads and collects results.
    pub mesh_loader: minerust::MeshLoader,
    /// Dirty subchunks awaiting a mesh-worker request.  This is populated at
    /// the point where a mesh becomes stale, avoiding a world-wide scan in
    /// `render()`.
    pub dirty_mesh_queue: VecDeque<SubchunkKey>,
    /// Keys already present in `dirty_mesh_queue`, used to coalesce repeated
    /// edits to the same subchunk while it awaits processing.
    pub dirty_mesh_queued: FxHashSet<SubchunkKey>,
    /// Finished meshes whose commit was deferred because the world write
    /// lock was busy; committed first on the next frame.
    pub deferred_mesh_results: VecDeque<minerust::mesh_loader::MeshResult>,
    /// Adaptive number of finished chunk columns the next update may commit.
    /// Grows while the commit window is cheap and shrinks when it gets
    /// expensive (see `State::adapt_chunk_commit_allowance`).
    pub chunk_commit_allowance: usize,
    /// Cached list of currently loaded chunk columns inside the render radius.
    pub visible_chunk_columns: Vec<(i32, i32)>,
    /// Player chunk coordinate at which `visible_chunk_columns` was last rebuilt.
    pub visible_chunk_cache_center: (i32, i32),
    /// Forces `visible_chunk_columns` to be rebuilt before the next render.
    pub visible_chunk_columns_dirty: bool,

    // -------------------------------------------------------------------------
    // Indirect rendering managers
    // -------------------------------------------------------------------------
    /// Manages the unified vertex/index buffers and GPU culling for terrain.
    pub indirect_manager: IndirectManager,
    /// Manages the unified vertex/index buffers and GPU culling for water.
    pub water_indirect_manager: IndirectManager,

    // -------------------------------------------------------------------------
    /// Graphics options chosen in the main menu (persisted).
    pub graphics: super::graphics::GraphicsOptions,
    /// Render distance, FOV and mouse sensitivity (`settings.toml`).
    pub game_options: super::settings::GameOptions,
    /// In-game key bindings (`keybinds.toml`).
    pub keybinds: super::keybinds::Keybinds,
    /// Automated CPU benchmark (`MINERUST_BENCH`), if running.
    pub bench: Option<super::bench::Bench>,
    /// Voxel occupancy window used to ray-march sun shadows.
    pub shadow_grid: minerust::render::shadow_grid::ShadowGrid,
    /// Sun position along its daily arc (radians, π/2 = noon).
    pub sun_angle: f32,
    /// -1/0/+1 while the player holds the time-of-day keys.
    pub sun_scrub: f32,

    // -------------------------------------------------------------------------
    // HUD: coordinate display
    // -------------------------------------------------------------------------
    /// Vertex buffer for the coordinate HUD quad (updated when position changes).
    pub coords_vertex_buffer: Option<wgpu::Buffer>,
    /// Index buffer for the coordinate HUD quad.
    pub coords_index_buffer: Option<wgpu::Buffer>,
    /// Allocated capacities of the coordinate HUD buffers, in elements.
    pub coords_vertex_capacity: u32,
    pub coords_index_capacity: u32,
    /// Number of indices in `coords_index_buffer`.
    pub coords_num_indices: u32,
    /// Block coordinates the coordinate HUD was last built for; used to skip
    /// rebuilds when the player has not moved to a new block.
    pub last_coords_position: (i32, i32, i32),

    // -------------------------------------------------------------------------
    // HUD: block-break progress bar
    // -------------------------------------------------------------------------
    /// Vertex buffer for the block-break progress bar quad.
    pub progress_bar_vertex_buffer: Option<wgpu::Buffer>,
    /// Index buffer for the block-break progress bar quad.
    pub progress_bar_index_buffer: Option<wgpu::Buffer>,

    // -------------------------------------------------------------------------
    // HUD: hotbar
    // -------------------------------------------------------------------------
    /// Vertex buffer for the hotbar background/selection quads.
    pub hotbar_vertex_buffer: Option<wgpu::Buffer>,
    /// Index buffer for the hotbar background/selection quads.
    pub hotbar_index_buffer: Option<wgpu::Buffer>,
    /// Number of indices in `hotbar_index_buffer`.
    pub hotbar_num_indices: u32,
    /// When `true` the hotbar geometry needs to be rebuilt before the next frame.
    pub hotbar_dirty: bool,
    /// Last selected inventory hotbar slot used only for HUD-label caching.
    pub last_hotbar_slot: usize,
    /// Last inventory mutation revision rendered into the HUD hotbar buffers.
    pub last_hotbar_inventory_revision: u64,

    // -------------------------------------------------------------------------
    // glyphon text rendering
    // -------------------------------------------------------------------------
    /// Manages font data and shaping for all text rendered via glyphon.
    pub font_system: FontSystem,
    /// Shared Windows-backed typeface used by every glyphon UI element.
    pub ui_font: Font,
    /// Rasterises glyph outlines into the `text_atlas`.
    pub swash_cache: SwashCache,
    /// GPU glyph cache texture used by `text_renderer`.
    pub text_atlas: TextAtlas,
    /// Issues draw calls to render glyphon text into the current pass.
    pub text_renderer: TextRenderer,
    /// Tracks the logical viewport size for text layout.
    pub viewport: Viewport,

    /// FPS / performance stats overlay buffer.
    pub fps_buffer: glyphon::Buffer,
    /// Whether the opt-in CPU-profiler overlay is rendered (toggled with C).
    pub show_debug_overlay: bool,
    /// Enables the Hi-Z test in GPU culling; F4 toggles this for diagnostics.
    pub occlusion_culling_enabled: bool,

    // Menu title and one text buffer per visible menu item.
    pub menu_title_buffer: glyphon::Buffer,
    pub menu_text_buffers: Vec<glyphon::Buffer>,
    /// Cached menu geometry/key; buffers are rewritten only when the key changes.
    pub menu_geometry_cache: Option<MenuGeometryCache>,
    /// Signature of the inputs currently shaped into the menu text buffers.
    pub menu_text_signature: Option<MenuTextSignature>,
    /// Cached result of checking whether a world save file exists.
    pub save_available: bool,

    // In-game HUD text buffers.
    /// Item name label shown above the hotbar when the slot changes.
    pub hotbar_label_buffer: glyphon::Buffer,
    /// Pre-measured pixel width of `hotbar_label_buffer` for centering.
    pub hotbar_label_width: f32,
    /// Reusable Glyphon buffers for inventory stack quantities.
    pub inventory_count_buffers: Vec<glyphon::Buffer>,
    /// Fixed per-slot quantity labels for the HUD hotbar.
    pub hotbar_count_buffers: Vec<glyphon::Buffer>,
    /// Last numeric counts shaped into the count buffers; formatting and
    /// shaping are skipped while a count is unchanged.
    pub hotbar_count_values: Vec<Option<u16>>,
    pub inventory_count_values: Vec<Option<u16>>,
    /// Reusable slot/count lists for the inventory label pass.
    pub inventory_count_slots: Vec<usize>,
    pub inventory_count_counts: Vec<u16>,
    /// One name-tag buffer per currently visible remote player.
    pub player_label_buffers: Vec<glyphon::Buffer>,

    // -------------------------------------------------------------------------
    // UI / game state
    // -------------------------------------------------------------------------
    /// Tracks whether the player is in the main menu, lobby, or in-game.
    pub game_state: GameState,
    /// `true` after the player has entered a world at least once.
    ///
    /// The initial main menu uses the static menu background. Menus opened
    /// after gameplay has started use the current world render as their
    /// background instead.
    pub has_entered_world: bool,
    /// Tracks focus / edit state of individual menu widgets.
    pub menu_state: MenuState,
    /// `1.0` when the camera eye is inside a water block; `0.0` otherwise.
    /// Passed to the composite shader to apply the underwater color tint.
    pub is_underwater: f32,
    /// Time accumulated towards the next dynamic-water tick.
    pub fluid_tick_accum: f32,
    /// Smoothed open-sky visibility at the camera position.
    pub sky_visibility: f32,

    // -------------------------------------------------------------------------
    // Multiplayer
    // -------------------------------------------------------------------------
    /// Map from player ID to the last-known state of each remote player.
    pub remote_players: HashMap<u32, RemotePlayer>,
    /// This client's own player ID assigned by the server (0 = not connected).
    pub my_player_id: u32,
    /// `Instant` of the last position packet sent to the server.
    pub last_position_send: Instant,
    /// Tokio async runtime used by the network thread (kept alive here).
    pub network_runtime: Option<tokio::runtime::Runtime>,
    /// Receives decoded packets forwarded from the network thread.
    pub network_rx: Option<tokio::sync::mpsc::UnboundedReceiver<Packet>>,
    /// Sends packets from the game thread to the network thread for transmission.
    pub network_tx: Option<tokio::sync::mpsc::UnboundedSender<Packet>>,

    // -------------------------------------------------------------------------
    // Remote player model geometry
    // -------------------------------------------------------------------------
    /// Vertex buffer containing the combined geometry for all remote player models.
    pub player_model_vertex_buffer: Option<wgpu::Buffer>,
    /// Index buffer for the combined remote player model geometry.
    pub player_model_index_buffer: Option<wgpu::Buffer>,
    /// Number of indices in `player_model_index_buffer`.
    pub player_model_num_indices: u32,
    /// Allocated capacity of `player_model_vertex_buffer` in vertices.
    /// Used to detect when the buffer needs to be reallocated.
    pub player_model_vertex_capacity: u32,
    /// Allocated capacity of `player_model_index_buffer` in indices.
    pub player_model_index_capacity: u32,
}

/// A lightweight, read-only snapshot of world state collected under the read lock.
///
/// Gathering all read queries in one pass minimizes the time the lock is held
/// and avoids repeated acquisitions across the `update` method.
pub struct WorldSnapshot {
    /// Result of the block raycast, or `None` if the ray missed.
    pub raycast_result: Option<minerust::RaycastHit>,
    /// Block type at the raycasted position, or `None` if the ray missed.
    pub target_block: Option<minerust::BlockType>,
    /// Block type at the camera eye position (used for the underwater effect).
    pub eye_block: minerust::BlockType,
    /// Approximate open-sky visibility above the camera eye.
    pub sky_visibility: f32,
}

/// Batches all world mutations that must occur under the write lock in one frame.
///
/// Collecting mutations during the read-locked snapshot phase and applying them
/// all at once in a single write-lock window minimizes contention with
/// background generation and mesh-building threads.
pub struct WorldWriteOps {
    /// Newly generated chunks ready to be inserted into the world map.
    /// Each entry is `(chunk_x, chunk_z, chunk_data)`.
    pub completed_chunks: Vec<(i32, i32, minerust::Chunk)>,
    /// Block coordinates to replace with `Air` this frame (player broke a block).
    pub block_break: Option<(i32, i32, i32)>,
    /// Block coordinates and types to place this frame.
    pub block_places: Vec<(i32, i32, i32, minerust::BlockType)>,
    /// Block coordinates whose owning subchunk (and its neighbors) should be
    /// marked dirty for re-meshing.
    pub mark_dirty: Vec<(i32, i32, i32)>,
}

#[cfg(test)]
mod depth_resolve_tests {
    #[test]
    fn depth_resolve_variants_validate_for_every_sample_count() {
        for samples in [1, 2, 4] {
            let source = super::depth_resolve_source(samples);
            let module = wgpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{samples}x: {e:?}"));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{samples}x: {e:?}"));
            assert!(source.contains(&format!("SAMPLE_COUNT: i32 = {samples};")));
        }
    }

    #[test]
    fn water_shader_parses_and_validates() {
        let source = include_str!("../shaders/water.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{e:?}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn terrain_shader_parses_and_validates() {
        let source = include_str!("../shaders/terrain.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{e:?}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn sky_shader_parses_and_validates() {
        let source = include_str!("../shaders/sky.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{e:?}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn sun_shader_parses_and_validates() {
        let source = include_str!("../shaders/sun.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{e:?}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn god_rays_shader_parses_and_validates() {
        let source = minerust::render::shadow_grid::god_rays_source();
        let module =
            wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{e:?}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn voxel_sdf_shader_parses_and_validates() {
        let source = include_str!("../shaders/voxel_sdf.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{e:?}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn composite_shader_parses_and_validates() {
        let source = crate::app::post::composite_source();
        let source = source.as_str();
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{e:?}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }
}
