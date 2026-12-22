use crate::logger::{LogLevel, log};

pub const WORLD_HEIGHT: i32 = 256;
pub const CHUNK_SIZE: i32 = 16;
/// Spacing of the interpolated cave-density lattice. A value of four reduces
/// expensive cave-noise evaluations to one per 4×4×4 voxel cell.
pub const CAVE_CELL_SIZE: i32 = 4;
pub const SUBCHUNK_HEIGHT: i32 = 16;
pub const NUM_SUBCHUNKS: i32 = WORLD_HEIGHT / SUBCHUNK_HEIGHT;
/// Maximum render distance in chunks. GPU buffer budgets are sized for it;
/// the distance actually used is [`render_distance`], set from the player's
/// settings at startup.
pub const RENDER_DISTANCE: i32 = if crate::MOBILE { 12 } else { 32 };
/// Render distance in chunks until the player changes it.
pub const DEFAULT_RENDER_DISTANCE: i32 = if crate::MOBILE { 6 } else { RENDER_DISTANCE };
/// Smallest render distance the settings accept.
pub const MIN_RENDER_DISTANCE: i32 = 4;
pub const SIMULATION_DISTANCE: i32 = RENDER_DISTANCE / 2;
pub const GENERATION_DISTANCE: i32 = RENDER_DISTANCE + 2;
pub const SEA_LEVEL: i32 = 64;

static RENDER_DISTANCE_SETTING: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(DEFAULT_RENDER_DISTANCE);

/// Sets the render distance (chunks), clamped to
/// [`MIN_RENDER_DISTANCE`]`..=`[`RENDER_DISTANCE`], and returns the value
/// used. Call it before the world and chunk loader are created: the
/// streaming order is computed once.
pub fn set_render_distance(chunks: i32) -> i32 {
    let chunks = chunks.clamp(MIN_RENDER_DISTANCE, RENDER_DISTANCE);
    RENDER_DISTANCE_SETTING.store(chunks, std::sync::atomic::Ordering::Relaxed);
    chunks
}

/// Render radius in chunks in use (see [`set_render_distance`]).
pub fn render_distance() -> i32 {
    RENDER_DISTANCE_SETTING.load(std::sync::atomic::Ordering::Relaxed)
}

/// Generation/prefetch radius for the current render distance.
pub fn generation_distance() -> i32 {
    render_distance() + (GENERATION_DISTANCE - RENDER_DISTANCE)
}

/// Columns further than this from the player are unloaded.
pub fn unload_distance() -> i32 {
    render_distance() + (CHUNK_UNLOAD_DISTANCE - RENDER_DISTANCE)
}

/// Horizontal distance (blocks) at which terrain seen from underwater is
/// fully fogged. Terrain beyond it is not drawn at all (see `cull.wgsl`), so
/// the terrain shader must reach the backdrop colour by exactly this range.
/// Mirrors `UNDERWATER_RANGE` in terrain.wgsl and cull.wgsl.
pub const UNDERWATER_RANGE: f32 = 48.0;

// Generation lattices and subchunk storage require exact cell boundaries.
const _: () = {
    assert!(CHUNK_SIZE > 0 && WORLD_HEIGHT > 0 && SUBCHUNK_HEIGHT > 0);
    assert!(WORLD_HEIGHT % SUBCHUNK_HEIGHT == 0);
    assert!(CAVE_CELL_SIZE > 0);
    assert!(CHUNK_SIZE % CAVE_CELL_SIZE == 0 && WORLD_HEIGHT % CAVE_CELL_SIZE == 0);
    assert!(RENDER_DISTANCE >= 0 && GENERATION_DISTANCE >= RENDER_DISTANCE);
    assert!(CHUNK_UNLOAD_DISTANCE >= GENERATION_DISTANCE);
};

/// Duration of one full day/night cycle, in seconds.
pub const DAY_LENGTH_SECONDS: f32 = 600.0;
/// Day-cycle speed in radians per second.
pub const SUN_MOVEMENT_SPEED: f32 = std::f32::consts::TAU / DAY_LENGTH_SECONDS;
/// Sun position at start-up: mid-morning, so terrain casts visible shadows
/// (π/2 would be noon).
pub const SUN_START_ANGLE: f32 = 0.95;
/// How fast `[` / `]` move the sun (radians per second).
pub const SUN_SCRUB_SPEED: f32 = 0.6;
/// Sideways tilt of the sun's daily arc, so even noon shadows fall at an
/// angle instead of straight down.
pub const SUN_PATH_TILT: f32 = 0.35;
pub const CHUNK_UNLOAD_DISTANCE: i32 = RENDER_DISTANCE + 5;
pub const TEX_GRASS_TOP: f32 = 0.0;
pub const TEX_GRASS_SIDE: f32 = 1.0;
pub const TEX_DIRT: f32 = 2.0;
pub const TEX_STONE: f32 = 3.0;
pub const TEX_SAND: f32 = 4.0;
pub const TEX_WATER: f32 = 5.0;
pub const TEX_WOOD_SIDE: f32 = 6.0;
pub const TEX_WOOD_TOP: f32 = 7.0;
pub const TEX_LEAVES: f32 = 8.0;
pub const TEX_BEDROCK: f32 = 9.0;
pub const TEX_SNOW: f32 = 10.0;
pub const TEX_GRAVEL: f32 = 11.0;
pub const TEX_CLAY: f32 = 12.0;
pub const TEX_ICE: f32 = 13.0;
pub const TEX_CACTUS: f32 = 14.0;
pub const TEX_DEAD_BUSH: f32 = 15.0;
pub const TEX_COAL_ORE: f32 = 16.0;
pub const TEX_IRON_ORE: f32 = 17.0;
pub const TEX_GOLD_ORE: f32 = 18.0;
pub const TEX_DIAMOND_ORE: f32 = 19.0;
pub const TEX_DEEPSLATE: f32 = 20.0;
pub const TEX_RED_SAND: f32 = 21.0;
pub const TEX_TERRACOTTA: f32 = 22.0;
pub const TEX_RED_TERRACOTTA: f32 = 23.0;
pub const TEX_WHITE_TERRACOTTA: f32 = 24.0;
pub const TEX_PODZOL_TOP: f32 = 25.0;
pub const TEX_PODZOL_SIDE: f32 = 26.0;
pub const TEX_MOSS: f32 = 27.0;
pub const TEX_MOSSY_STONE: f32 = 28.0;
pub const TEX_MYCELIUM_TOP: f32 = 29.0;
pub const TEX_MYCELIUM_SIDE: f32 = 30.0;
pub const TEX_MUSHROOM_STEM: f32 = 31.0;
pub const TEX_RED_MUSHROOM: f32 = 32.0;
pub const TEX_BROWN_MUSHROOM: f32 = 33.0;
pub const TEX_SANDSTONE: f32 = 34.0;
pub const TEX_BIRCH_LOG: f32 = 35.0;
pub const TEX_CHERRY_LEAVES: f32 = 36.0;
pub const TEX_MAGMA: f32 = 37.0;
pub const TEX_DRIPSTONE: f32 = 38.0;
pub const TEX_AMETHYST: f32 = 39.0;
pub const TEX_CALCITE: f32 = 40.0;
pub const TEX_CHERRY_LOG: f32 = 41.0;
pub const TEX_LAMP: f32 = 42.0;
pub const TEX_GLOWSTONE: f32 = 43.0;
pub const TEX_SHROOMLIGHT: f32 = 44.0;
pub const TEX_GLOW_CRYSTAL: f32 = 45.0;
pub const TEX_COBBLESTONE: f32 = 46.0;
pub const TEX_PLANKS: f32 = 47.0;
pub const TEX_BRICKS: f32 = 48.0;
pub const TEX_TUFF: f32 = 49.0;
pub const TEX_BASALT_SIDE: f32 = 50.0;
pub const TEX_BASALT_TOP: f32 = 51.0;
pub const TEX_OBSIDIAN: f32 = 52.0;
/// Side of one square atlas tile (and texture-array layer) in texels.
pub const TEXTURE_SIZE: u32 = 256;
/// Tiles per row in `assets/textures.png`; tile `i` is at column
/// `i % ATLAS_COLUMNS`, row `i / ATLAS_COLUMNS`.
pub const ATLAS_COLUMNS: u32 = 8;
/// Layers of the block texture array. `assets/textures.png` holds the first
/// [`BASE_TEXTURE_LAYERS`] tiles (regenerate it with
/// `tools/generate_block_textures.py` when adding base textures).
pub const TEXTURE_LAYERS: u32 = 64;
/// Layers with a fixed meaning (`MINECRAFT_TEXTURE_NAMES` in texture.rs and
/// the tiles of `assets/textures.png`). Layers from here up to
/// [`TEXTURE_LAYERS`] are handed out at startup to textures that resource-pack
/// models use (see `core::pack_model`).
pub const BASE_TEXTURE_LAYERS: u32 = 56;

/// Default presentation mode; selects Immediate, Mailbox, or Fifo by support.
/// Phones always sync to the display: frames it never shows only cost heat.
pub const DEFAULT_PRESENT_MODE: wgpu::PresentMode = if crate::MOBILE {
    wgpu::PresentMode::Fifo
} else {
    wgpu::PresentMode::AutoNoVsync
};

/// Maximum number of chunk-generation requests submitted to workers per frame.
pub const MAX_CHUNKS_PER_FRAME: usize = 16;
/// Maximum number of subchunk mesh-build requests submitted to workers per frame.
pub const MAX_MESH_BUILDS_PER_FRAME: usize = 32;
/// Minimum number of finished chunk columns committed to `World` in one frame.
/// This floor guarantees that streaming always progresses, even on a frame
/// that is already at its budget. Generation remains asynchronous; the commit
/// only spreads the main-thread insertion, neighbour invalidation and
/// visibility-cache rebuild.
pub const MAX_CHUNK_COMMITS_PER_FRAME: usize = 2;
/// Upper bound on chunk commits per frame once the commit window is cheap. The
/// allowance adapts between this ceiling and the floor above so the horizon
/// fills in seconds instead of tens of seconds.
pub const MAX_CHUNK_COMMITS_PER_FRAME_CEILING: usize = 32;
/// Target cost of the chunk-commit window used by the adaptive allowance.
pub const CHUNK_COMMIT_TARGET_MS: f32 = 1.5;
/// Minimum number of completed mesh results committed/uploaded per frame. Keeps
/// the visible edge growing while the frame is busy.
pub const MAX_MESH_COMMITS_PER_FRAME: usize = 2;
/// Upper bound on mesh commits per frame while the frame has spare time. Workers
/// prepare everything except the GPU write, so this can be much larger than the
/// floor without producing hitches.
pub const MAX_MESH_COMMITS_PER_FRAME_CEILING: usize = 24;
/// Time budget for draining completed mesh results in one frame.
pub const MESH_COMMIT_BUDGET: std::time::Duration = std::time::Duration::from_micros(1500);
/// Maximum outstanding requests in each background pipeline.
pub const MAX_PENDING_CHUNKS: usize = 512;
pub const MAX_PENDING_MESHES: usize = 512;
/// CPU threads reserved for rendering, input and other foreground work.
pub const RESERVED_CPU_THREADS: usize = 2;
pub const MAX_CHUNK_WORKERS: usize = 8;
pub const MAX_MESH_WORKERS: usize = 6;
pub const ASYNC_WORKER_COUNT: usize = 4;

pub const PLAYER_HEIGHT: f32 = 1.8;
pub const PLAYER_EYE_HEIGHT: f32 = 1.62;
pub const PLAYER_CROUCH_HEIGHT: f32 = 1.7;
pub const PLAYER_WIDTH: f32 = 0.35;
pub const PLAYER_BASE_SPEED: f32 = 4.8;
pub const PLAYER_SPRINT_SPEED: f32 = 16.0;
pub const PLAYER_CROUCH_SPEED_MULTIPLIER: f32 = 0.35;
pub const PLAYER_JUMP_HEIGHT: f32 = 1.0;

pub const DEFAULT_FOV: f32 = 70.0 * std::f32::consts::PI / 180.0;

pub const BLOCK_SIZE: f32 = 0.98;
pub const BLOCK_OFFSET: f32 = (1.0 - BLOCK_SIZE) / 2.0;

// The two pools share one budget. Each needs at least one worker even on
// single-core systems; larger machines leave room for foreground work.
fn worker_counts(cores: usize) -> (usize, usize) {
    let budget = cores.saturating_sub(RESERVED_CPU_THREADS).max(2);
    let mesh = (budget / 2).clamp(1, MAX_MESH_WORKERS);
    let chunk = (budget - mesh).clamp(1, MAX_CHUNK_WORKERS);
    (chunk, mesh)
}

pub fn get_chunk_worker_count() -> usize {
    let cores = num_cpus::get();
    let (chunk, mesh) = worker_counts(cores);
    log(
        LogLevel::Info,
        &format!("CPU cores: {cores}, chunk workers: {chunk}, mesh workers: {mesh}"),
    );
    chunk
}

pub fn get_mesh_worker_count() -> usize {
    worker_counts(num_cpus::get()).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_pools_share_a_bounded_cpu_budget() {
        for cores in 0usize..=256 {
            let (chunk, mesh) = worker_counts(cores);
            assert!((1..=MAX_CHUNK_WORKERS).contains(&chunk));
            assert!((1..=MAX_MESH_WORKERS).contains(&mesh));
            assert!(chunk + mesh <= cores.saturating_sub(RESERVED_CPU_THREADS).max(2));
        }
        assert_eq!(worker_counts(4), (1, 1));
        assert_eq!(worker_counts(8), (3, 3));
    }
}
