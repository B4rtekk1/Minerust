//! Voxel sun-shadow grid.
//!
//! Sun shadows are ray-marched per pixel through the voxel world instead of
//! being rasterised into shadow maps. Because the world is made of unit
//! cubes, an exact shadow test is just "does a ray towards the sun hit a
//! filled cell?". No geometry is re-rendered from the sun, so shadows are
//! pixel-exact blocky voxel shadows with no acne, peter-panning or cascade
//! seams, and moving the sun costs nothing on the CPU.
//!
//! # Making the march cheap
//!
//! The near tracer (`trace_sun_near` in terrain.wgsl, shared by the shadow
//! mask and the remote player models' own rays; the god rays build their own sun-space
//! occluder map from the same grid; `trace_reflection` in
//! water.wgsl follows it) is a two-level DDA, as in a brickmap ray tracer:
//!
//! - **Incremental 3-D DDA over 4×4×4 bricks**, one cell word per brick. A
//!   GPU-built 64³ field holds, per
//!   brick, either [`SDF_EMPTY_FLAG`] with the Chebyshev distance (up to
//!   [`SDF_RADIUS`] + 1 bricks) to the nearest non-empty brick at the same
//!   height or above (every consumer traces climbing rays, so the ground
//!   below never shortens a leap), or
//!   [`SDF_FULL_FLAG`] for a brick whose 64 cells all cast shadows, or 0.
//!   One read decides a step: an empty brick leaps to where the ray leaves
//!   the empty box above and around it, a full brick is a hit at once. Bricks of
//!   missing chunks are 0 (never skipped, never a hit), so a leap cannot
//!   cross unknown data.
//! - **Column stepping inside a brick.** A word of 0 whose 4×4 tile height
//!   lies above the ray enters the brick: an incremental 2-D DDA over its
//!   block columns. Each column's 256
//!   occupancy bits are contiguous (8 words, bit = `y`) and bricks are
//!   4-aligned, so the cells the ray crosses in one column of one brick are a
//!   single masked word read.
//!
//! Above the highest occluder of the whole grid, or outside its window, the
//! near tracer hands the ray over to the **far height field** (see
//! `FarGrid` below, used by the shadow mask): one height per block column
//! over the whole view distance, traced with a 2-D DDA that crosses a chunk
//! or 4×4 tile in one step while the ray is above it. It has no caves or
//! overhangs, which at that distance is rarely visible, and lets shadows
//! reach [`FAR_SHADOW_DISTANCE`] blocks instead of the near grid's 96.
//! Typical rays finish in a handful of steps instead of walking every cell.
//! The per-column, per-tile and per-chunk heights are still stored for the
//! water reflection tracer.
//!
//! # Layout
//!
//! The grid is a toroidal window: chunk column `(cx, cz)` always lives in
//! slot `(cx & 15, cz & 15)`, so when the player walks only the newly
//! entered columns are uploaded. Each slot records which column it holds;
//! the shader treats a slot holding another column as the end of the data
//! (lit). Per slot, one buffer holds [`BIT_WORDS`] occupancy words followed
//! by 256 column words and 16 tile heights (one `u32` each). A 4-word SDF
//! header and the 64³ brick cell words follow all slots in the same buffer.
//!
//! A column word holds the column height in bits 0..16 and, for the water
//! reflection tracer (`water.wgsl`), two atlas layers describing what a ray
//! hitting the column sees: bits 16..24 the top of the highest block
//! ([`COLUMN_TOP_SHIFT`]) and bits 24..32 the side of a block a few blocks
//! lower ([`COLUMN_WALL_SHIFT`]), e.g. grass over a stone cliff.

use crate::constants::{CHUNK_SIZE, SUBCHUNK_HEIGHT, WORLD_HEIGHT};
use crate::core::block::BlockType;
use crate::core::chunk::{Chunk, SubChunkStorage};
use crate::world::World;
use rustc_hash::FxHashSet;

/// Chunk columns along each horizontal side of the grid.
pub const SHADOW_GRID_CHUNKS: i32 = 16;
/// Chunk slots in the grid.
pub const SHADOW_SLOTS: usize = (SHADOW_GRID_CHUNKS * SHADOW_GRID_CHUNKS) as usize;
/// Block columns per chunk.
const COLUMNS: usize = (CHUNK_SIZE * CHUNK_SIZE) as usize;
/// Occupancy words per block column (one bit per block of height).
pub const COLUMN_WORDS: usize = WORLD_HEIGHT as usize / 32;
/// Occupancy words per chunk slot.
pub const BIT_WORDS: usize = COLUMNS * COLUMN_WORDS;
/// 4×4-column tiles per chunk.
const TILES: usize = COLUMNS / 16;
/// All words of one slot: bits, column heights, tile heights.
pub const WORDS_PER_SLOT: usize = BIT_WORDS + COLUMNS + TILES;
/// Brick width used by the conservative voxel distance field.
pub const SDF_BRICK_SIZE: i32 = 4;
/// Number of distance-field bricks along each axis.
pub const SDF_DIM: usize = 64;
/// Maximum exact Chebyshev distance stored by the distance field.
pub const SDF_RADIUS: i32 = 16;
/// Stored distance for any brick farther than [`SDF_RADIUS`].
pub const SDF_DISTANCE_CAP: u32 = (SDF_RADIUS + 1) as u32;
/// Cell word flag of an empty brick; the low 16 bits hold its distance.
pub const SDF_EMPTY_FLAG: u32 = 0x8000_0000;
/// Cell word flag of a brick whose 64 cells all cast shadows.
pub const SDF_FULL_FLAG: u32 = 0x4000_0000;
/// Number of cells in the cubic distance field.
pub const SDF_CELL_COUNT: usize = SDF_DIM * SDF_DIM * SDF_DIM;
/// Header and distance data are appended after all regular shadow slots.
pub const SDF_OFFSET: usize = SHADOW_SLOTS * WORDS_PER_SLOT;
const SDF_HEADER_WORDS: usize = 4;
const SDF_DISTANCE_OFFSET: usize = SDF_OFFSET + SDF_HEADER_WORDS;
const SDF_TOTAL_WORDS: usize = SDF_HEADER_WORDS + SDF_CELL_COUNT;
/// Bit planes of the stained-glass grid: a cell's glass palette index
/// (`1..8`, see `GLASS_TINTS`) is spread over this many occupancy-shaped
/// planes, plane `p` holding bit `p` of the index. Index 0 (no glass, or
/// clear glass, which does not tint) leaves every plane clear.
pub const GLASS_PLANES: usize = 3;
/// Glass words per chunk slot ([`GLASS_PLANES`] planes laid out like the
/// occupancy bits).
pub const GLASS_WORDS_PER_SLOT: usize = GLASS_PLANES * BIT_WORDS;
/// The glass planes of every slot follow the distance field in the bits
/// buffer. `terrain.wgsl` walks them to colour direct sunlight that fell
/// through stained glass.
pub const GLASS_OFFSET: usize = SDF_OFFSET + SDF_TOTAL_WORDS;
const GLASS_TOTAL_WORDS: usize = SHADOW_SLOTS * GLASS_WORDS_PER_SLOT;
/// Light-emitting blocks of each slot, for the GI's light sampling
/// (`sample_lights` in gi.wgsl), listed per subchunk so the sampler only
/// considers emitters near a surface (a cave full of glowing crystals
/// below must not crowd out the lamp next to it): per subchunk a count
/// followed by up to [`MAX_SUBCHUNK_LIGHTS`] packed entries (see
/// [`pack_light`]).
pub const LIGHT_WORDS_PER_SUBCHUNK: usize = 32;
pub const MAX_SUBCHUNK_LIGHTS: usize = LIGHT_WORDS_PER_SUBCHUNK - 1;
pub const LIGHT_WORDS_PER_SLOT: usize =
    LIGHT_WORDS_PER_SUBCHUNK * (WORLD_HEIGHT / SUBCHUNK_HEIGHT) as usize;
/// The light lists follow the glass planes in the bits buffer.
pub const LIGHTS_OFFSET: usize = GLASS_OFFSET + GLASS_TOTAL_WORDS;
const LIGHTS_TOTAL_WORDS: usize = SHADOW_SLOTS * LIGHT_WORDS_PER_SLOT;
/// One bit per texture-atlas layer: set when a light-emitting block shows
/// that layer. The terrain shader keeps the flood-filled block light on
/// those faces (the GI never lights an emitter by itself).
pub const EMISSIVE_LAYERS_OFFSET: usize = LIGHTS_OFFSET + LIGHTS_TOTAL_WORDS;
const EMISSIVE_LAYER_WORDS: usize = 8;
/// Baked resource-pack model quads (`BlockRegistry::model_quads`), read by
/// `quad_corner` in terrain.wgsl for model quads: per quad four corners of
/// (x, y, z, u, v) as floats, then a word with the axis normal (bits 0-2)
/// and the foliage-tint flag (bit 3), padded to [`MODEL_QUAD_WORDS`].
pub const MODEL_QUADS_OFFSET: usize = EMISSIVE_LAYERS_OFFSET + EMISSIVE_LAYER_WORDS;
pub const MODEL_QUAD_WORDS: usize = 24;
const MODEL_QUADS_TOTAL_WORDS: usize =
    crate::core::block::MAX_MODEL_QUADS * MODEL_QUAD_WORDS;

/// The GPU form of the baked model table (see [`MODEL_QUADS_OFFSET`]).
/// Quads of leaves take the foliage tint, others the grass tint.
pub fn model_quad_table() -> Vec<u32> {
    let registry = crate::core::block::block_registry();
    let mut foliage = vec![false; registry.model_quads().len()];
    for block in BlockType::all() {
        if block.is_leaves() {
            for variant in block.pack_variants() {
                for index in variant.start..variant.start + variant.count {
                    foliage[index as usize] = true;
                }
            }
        }
    }
    let mut words = Vec::with_capacity(registry.model_quads().len() * MODEL_QUAD_WORDS);
    for (quad, foliage) in registry.model_quads().iter().zip(foliage) {
        for corner in 0..4 {
            let [x, y, z] = quad.corners[corner];
            let [u, v] = quad.uvs[corner];
            words.extend([x, y, z, u, v].map(f32::to_bits));
        }
        words.push(u32::from(quad.normal_index) | (u32::from(foliage) << 3));
        words.resize(words.len() + MODEL_QUAD_WORDS - 21, 0);
    }
    words
}

/// [`EMISSIVE_LAYERS_OFFSET`]'s bit mask.
pub fn emissive_layer_mask() -> [u32; EMISSIVE_LAYER_WORDS] {
    let mut mask = [0u32; EMISSIVE_LAYER_WORDS];
    for block in BlockType::all() {
        if block.light_emission() == 0 {
            continue;
        }
        for face in 0..6 {
            let layer = block.tex_for_face(face) as usize;
            if layer < EMISSIVE_LAYER_WORDS * 32 {
                mask[layer / 32] |= 1 << (layer % 32);
            }
        }
    }
    mask
}
/// Terrain fragments within this many chunks of the camera that the shadow
/// mask does not describe (silhouettes) take a neighbouring pixel's mask,
/// and player models trace their own exact ray; further away they take the
/// mask as is. The mask itself
/// reaches [`FAR_SHADOW_DISTANCE`].
pub const SHADOW_DISTANCE_CHUNKS: i32 = 6;
/// [`SHADOW_DISTANCE_CHUNKS`] in blocks.
pub const SHADOW_DISTANCE: f32 = (SHADOW_DISTANCE_CHUNKS * CHUNK_SIZE) as f32;
/// Terrain fragments within this many blocks that the shadow mask does not
/// describe take a neighbouring pixel's mask (mirrors `NEAR_RAY_DISTANCE`
/// in WGSL).
pub const NEAR_RAY_DISTANCE: f32 = SHADOW_DISTANCE;
/// Chunk columns along each side of the far height field (the whole view
/// distance around the camera).
pub const FAR_GRID_CHUNKS: i32 = 64;
/// Chunk slots in the far height field.
pub const FAR_SLOTS: usize = (FAR_GRID_CHUNKS * FAR_GRID_CHUNKS) as usize;
/// Height words per far slot: 16 maxima of the 4×4-block columns, then the
/// 256 block-column heights packed four per word (u8, one past the highest
/// shadow caster, 255 at most).
pub const FAR_HEIGHTS_PER_SLOT: usize = 16 + COLUMNS / 4;
/// Packed top/wall atlas layers per block column, used by water reflections.
pub const FAR_MATERIALS_PER_SLOT: usize = COLUMNS;
/// Sun shadows reach this far: exact through the near grid, coarse (one
/// height per 4×4 block column) beyond it. Mirrors `params.y`.
pub const FAR_SHADOW_DISTANCE: f32 = 448.0;
/// Column steps of a far ray at most (mirrors `FAR_MAX_STEPS` in WGSL).
#[cfg(test)]
const FAR_MAX_STEPS: usize = 384;
/// Far chunks uploaded per frame at most, nearest first.
const FAR_UPLOADS_PER_FRAME: usize = 32;
/// Columns uploaded per frame at most, nearest first, so streaming in a
/// whole new window never causes a hitch.
const UPLOADS_PER_FRAME: usize = 4;
/// Maximum delay before rebuilding the SDF after safe streaming changes.
const SDF_DEFERRED_REBUILD_FRAMES: u64 = 8;
/// Byte offset of the far slot table (after the 16-byte parameters).
const FAR_SLOTS_OFFSET: usize = 16;
/// Byte offset of the far heights (after the slot table).
const FAR_HEIGHTS_OFFSET: usize = FAR_SLOTS_OFFSET + FAR_SLOTS * 16;
/// Tag of a slot that holds no column.
const EMPTY_TAG: i32 = i32::MIN;
/// Mask of the height in a column word (`WORLD_HEIGHT` fits in 9 bits).
pub const COLUMN_HEIGHT_MASK: u32 = 0x1ff;
/// Bit offset of the cave atlas layer (7 bits) in a column word: the side
/// texture of the ceiling of the highest cave below the surface, which a
/// reflected or bounced ray hitting the column deep underground sees.
pub const COLUMN_CAVE_SHIFT: u32 = 9;
/// Bit offset of the top-surface atlas layer in a column word.
pub const COLUMN_TOP_SHIFT: u32 = 16;
/// Bit offset of the wall atlas layer in a column word.
pub const COLUMN_WALL_SHIFT: u32 = 24;
/// Blocks below the top whose side texture stands for the column's walls.
const WALL_DEPTH: i32 = 4;
/// A ceiling at least this far below the top counts as a cave (mirrors
/// `CAVE_DEPTH` in the WGSL consumers): shallower gaps are overhangs.
const CAVE_DEPTH: i32 = 8;
const _: () = assert!(WORLD_HEIGHT as u32 <= COLUMN_HEIGHT_MASK);
const _: () = assert!(crate::constants::TEXTURE_LAYERS <= 128);
/// Step limit of a shadow ray (mirrors `SHADOW_MAX_ITERATIONS` in WGSL).
#[cfg(test)]
const SHADOW_MAX_ITERATIONS: usize = 128;
/// Nudge past a column or tile boundary (mirrors `SHADOW_STEP_EPSILON`).
#[cfg(test)]
const STEP_EPSILON: f32 = 1e-3;

const _: () = {
    assert!(
        SHADOW_GRID_CHUNKS.count_ones() == 1,
        "slot index uses `& (N - 1)`"
    );
    assert!(
        CHUNK_SIZE == 16,
        "the shader indexes columns with `& 15` / `>> 4`"
    );
    assert!(
        32 % SUBCHUNK_HEIGHT == 0,
        "a subchunk must fit inside one occupancy word"
    );
    assert!(WORLD_HEIGHT % 32 == 0);
    assert!(WORLD_HEIGHT as usize / SDF_BRICK_SIZE as usize == SDF_DIM);
    assert!(CHUNK_SIZE % SDF_BRICK_SIZE == 0);
};

/// The sun-ray brick tracer of `terrain.wgsl` (between its
/// `@shadow-trace-begin` / `@shadow-trace-end` markers). Shaders that need it
/// get it appended, so every consumer runs the very same traversal.
fn shadow_trace_block() -> &'static str {
    let terrain = include_str!("../shaders/terrain.wgsl");
    let begin = terrain
        .find("// @shadow-trace-begin")
        .expect("terrain.wgsl lacks the shadow-trace-begin marker");
    let end = terrain
        .find("// @shadow-trace-end")
        .expect("terrain.wgsl lacks the shadow-trace-end marker");
    &terrain[begin..end]
}

/// WGSL of the deferred shadow-mask compute passes (`shadow_mask.wgsl`).
pub fn shadow_mask_source() -> String {
    format!(
        "{}\n{}",
        include_str!("../shaders/shadow_mask.wgsl"),
        shadow_trace_block()
    )
}

/// The GI tracing helpers of terrain.wgsl (`trace_voxel`, `hit_radiance`,
/// …), between the `@gi-trace-begin` / `@gi-trace-end` markers.
fn gi_trace_block() -> &'static str {
    let terrain = include_str!("../shaders/terrain.wgsl");
    let begin = terrain
        .find("// @gi-trace-begin")
        .expect("terrain.wgsl lacks the gi-trace-begin marker");
    let end = terrain
        .find("// @gi-trace-end")
        .expect("terrain.wgsl lacks the gi-trace-end marker");
    &terrain[begin..end]
}

/// WGSL of the deferred GI compute passes (`gi.wgsl`).
pub fn gi_source() -> String {
    format!(
        "{}\n{}\n{}",
        include_str!("../shaders/gi.wgsl"),
        shadow_trace_block(),
        gi_trace_block()
    )
}

/// WGSL of the god-rays passes (`god_rays.wgsl`). They read the grid
/// through their own sun-space occluder map, not the sun tracer.
pub fn god_rays_source() -> String {
    include_str!("../shaders/god_rays.wgsl").to_string()
}

/// `true` if `block` stops direct sunlight.
pub fn casts_shadow(block: BlockType) -> bool {
    // Detail models (ladders, plants) are too thin to shadow a whole voxel.
    // Glowing ones (torches, crystals) stay in the grid: the GI finds and
    // keeps emitters by their occupied cell.
    (block.is_solid_opaque() || block.is_leaves() || block.is_partial())
        && (!block.is_model() || block.light_emission() > 0)
}

/// [`casts_shadow`] for every block id, so the per-block test in
/// [`column_bits`] is a table load instead of a `match`.
fn shadow_table() -> &'static [bool; 256] {
    static TABLE: std::sync::OnceLock<[bool; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [false; 256];
        for block in BlockType::all() {
            table[block.index()] = casts_shadow(block);
        }
        table
    })
}

/// Per-block flags of [`block_flags`]: casts a sun shadow.
const FLAG_SHADOW: u8 = 1;
/// Stained glass that tints sunlight ([`glass_planes`]).
const FLAG_GLASS: u8 = 2;
/// Emits block light ([`column_lights`]).
const FLAG_LIGHT: u8 = 4;

/// [`FLAG_SHADOW`], [`FLAG_GLASS`] and [`FLAG_LIGHT`] for every block id, so
/// one pass over a column finds its occluders and whether it holds any glass
/// or emitters at all (almost no column does).
fn block_flags() -> &'static [u8; 256] {
    static TABLE: std::sync::OnceLock<[u8; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u8; 256];
        for block in BlockType::all() {
            let mut flags = 0;
            if casts_shadow(block) {
                flags |= FLAG_SHADOW;
            }
            if block.glass_palette_index().unwrap_or(0) != 0 {
                flags |= FLAG_GLASS;
            }
            if block.light_emission_color() != [0; 3] {
                flags |= FLAG_LIGHT;
            }
            table[block.index()] = flags;
        }
        table
    })
}

/// Index of block column `(lx, lz)` within a slot.
#[inline]
pub fn column_index(lx: i32, lz: i32) -> usize {
    (lz * CHUNK_SIZE + lx) as usize
}

/// Index of the 4×4 tile holding column `(lx, lz)`.
#[inline]
fn tile_index(lx: i32, lz: i32) -> usize {
    ((lz >> 2) * 4 + (lx >> 2)) as usize
}

/// Occupancy and height pyramid of one chunk column, in slot layout.
pub struct ColumnBits {
    pub words: Vec<u32>,
    /// One past the highest occluding block (0 if none).
    pub max_y: i32,
    /// The column holds stained glass ([`glass_planes`] is not empty).
    pub has_glass: bool,
    /// The column holds light-emitting blocks ([`column_lights`] lists some).
    pub has_lights: bool,
}

impl ColumnBits {
    /// `true` if block `(lx, y, lz)` casts a shadow.
    pub fn occupied(&self, lx: i32, y: i32, lz: i32) -> bool {
        let word = self.words[column_index(lx, lz) * COLUMN_WORDS + (y / 32) as usize];
        word & (1 << (y % 32)) != 0
    }
}

/// Glass planes of a chunk column ([`GLASS_WORDS_PER_SLOT`] words) and one
/// past the highest stained-glass block, or `None` if the column has none.
pub fn glass_planes(chunk: &Chunk) -> Option<(Vec<u32>, u32)> {
    let mut words: Option<Vec<u32>> = None;
    let mut top = 0u32;
    let mut put = |lx: i32, y: i32, lz: i32, code: u8| {
        let words = words.get_or_insert_with(|| vec![0u32; GLASS_WORDS_PER_SLOT]);
        let at = column_index(lx, lz) * COLUMN_WORDS + (y / 32) as usize;
        for plane in 0..GLASS_PLANES {
            if code >> plane & 1 != 0 {
                words[plane * BIT_WORDS + at] |= 1 << (y % 32);
            }
        }
        top = top.max(y as u32 + 1);
    };
    // Palette index per block id, 0 for everything that does not tint.
    static CODES: std::sync::OnceLock<[u8; 256]> = std::sync::OnceLock::new();
    let codes = CODES.get_or_init(|| {
        let mut codes = [0u8; 256];
        for block in BlockType::all() {
            codes[block.index()] = block.glass_palette_index().unwrap_or(0);
        }
        codes
    });
    for (sy, sub) in chunk.subchunks.iter().enumerate() {
        if sub.is_empty {
            continue;
        }
        let base_y = sy as i32 * SUBCHUNK_HEIGHT;
        match sub.storage() {
            SubChunkStorage::Uniform(block) => {
                let code = codes[block.index()];
                if code != 0 {
                    for lz in 0..CHUNK_SIZE {
                        for lx in 0..CHUNK_SIZE {
                            for ly in 0..SUBCHUNK_HEIGHT {
                                put(lx, base_y + ly, lz, code);
                            }
                        }
                    }
                }
            }
            SubChunkStorage::Dense(blocks) => {
                let mut index = 0;
                for lx in 0..CHUNK_SIZE {
                    for ly in 0..SUBCHUNK_HEIGHT {
                        for lz in 0..CHUNK_SIZE {
                            let code = codes[blocks[index].index()];
                            if code != 0 {
                                put(lx, base_y + ly, lz, code);
                            }
                            index += 1;
                        }
                    }
                }
            }
        }
    }
    words.map(|w| (w, top))
}

/// One light: local x (bits 0-3), local z (4-7), y (8-15) and the block's
/// emitted light per channel, 0-15 (red 16-19, green 20-23, blue 24-27).
pub fn pack_light(lx: i32, y: i32, lz: i32, color: [u8; 3]) -> u32 {
    (lx as u32 & 15)
        | (lz as u32 & 15) << 4
        | (y as u32 & 255) << 8
        | u32::from(color[0].min(15)) << 16
        | u32::from(color[1].min(15)) << 20
        | u32::from(color[2].min(15)) << 24
}

/// The light-emitting blocks of a chunk column, per subchunk: a count, then
/// up to [`MAX_SUBCHUNK_LIGHTS`] packed lights (any further ones are left
/// out).
pub fn column_lights(chunk: &Chunk) -> Vec<u32> {
    static EMISSION: std::sync::OnceLock<[[u8; 3]; 256]> = std::sync::OnceLock::new();
    let emission = EMISSION.get_or_init(|| {
        let mut table = [[0u8; 3]; 256];
        for block in BlockType::all() {
            table[block.index()] = block.light_emission_color();
        }
        table
    });
    let mut words = vec![0u32; LIGHT_WORDS_PER_SLOT];
    let mut add = |lx: i32, y: i32, lz: i32, color: [u8; 3]| {
        let base = (y / SUBCHUNK_HEIGHT) as usize * LIGHT_WORDS_PER_SUBCHUNK;
        let count = words[base] as usize;
        if count < MAX_SUBCHUNK_LIGHTS {
            words[base + 1 + count] = pack_light(lx, y, lz, color);
            words[base] += 1;
        }
    };
    for (sy, sub) in chunk.subchunks.iter().enumerate() {
        if sub.is_empty {
            continue;
        }
        let base_y = sy as i32 * SUBCHUNK_HEIGHT;
        match sub.storage() {
            SubChunkStorage::Uniform(block) => {
                let color = emission[block.index()];
                if color != [0; 3] {
                    for lx in 0..CHUNK_SIZE {
                        for ly in 0..SUBCHUNK_HEIGHT {
                            for lz in 0..CHUNK_SIZE {
                                add(lx, base_y + ly, lz, color);
                            }
                        }
                    }
                }
            }
            SubChunkStorage::Dense(blocks) => {
                let mut index = 0;
                for lx in 0..CHUNK_SIZE {
                    for ly in 0..SUBCHUNK_HEIGHT {
                        for lz in 0..CHUNK_SIZE {
                            let color = emission[blocks[index].index()];
                            if color != [0; 3] {
                                add(lx, base_y + ly, lz, color);
                            }
                            index += 1;
                        }
                    }
                }
            }
        }
    }
    words
}

/// Bit per subchunk whose list in `lights` ([`column_lights`]) is not empty.
pub fn emitter_subchunk_mask(lights: &[u32]) -> u32 {
    lights
        .chunks_exact(LIGHT_WORDS_PER_SUBCHUNK)
        .enumerate()
        .filter(|(_, list)| list[0] > 0)
        .fold(0, |mask, (sy, _)| mask | 1 << sy)
}

/// Fourth word of a slot header: one past the highest stained glass (low 16
/// bits) and the [`emitter_subchunk_mask`] above it.
fn pack_slot_flags(glass_top: u32, emitter_mask: u32) -> i32 {
    ((glass_top & 0xffff) | emitter_mask << 16) as i32
}

/// Builds the occupancy bits and height pyramid of a chunk column.
pub fn column_bits(chunk: &Chunk) -> ColumnBits {
    let mut words = vec![0u32; WORDS_PER_SLOT];
    let flags = block_flags();
    // Union of the flags of every block in the column.
    let mut seen = 0u8;
    let set = |words: &mut [u32], lx: i32, y: i32, lz: i32| {
        words[column_index(lx, lz) * COLUMN_WORDS + (y / 32) as usize] |= 1 << (y % 32);
    };
    for (sy, sub) in chunk.subchunks.iter().enumerate() {
        if sub.is_empty {
            continue;
        }
        let base_y = sy as i32 * SUBCHUNK_HEIGHT;
        match sub.storage() {
            SubChunkStorage::Uniform(block) => {
                seen |= flags[block.index()];
                if casts_shadow(*block) {
                    for lz in 0..CHUNK_SIZE {
                        for lx in 0..CHUNK_SIZE {
                            for ly in 0..SUBCHUNK_HEIGHT {
                                set(&mut words, lx, base_y + ly, lz);
                            }
                        }
                    }
                }
            }
            SubChunkStorage::Dense(blocks) => {
                // Dense order is x-major, then y, then z. A subchunk is 16
                // blocks tall and starts on a multiple of 16, so it fills
                // one half of one occupancy word per column.
                let word = (base_y / 32) as usize;
                let shift = base_y % 32;
                let mut index = 0;
                for lx in 0..CHUNK_SIZE {
                    for ly in 0..SUBCHUNK_HEIGHT {
                        let bit = 1u32 << (shift + ly);
                        for lz in 0..CHUNK_SIZE {
                            let block_flags = flags[blocks[index].index()];
                            seen |= block_flags;
                            if block_flags & FLAG_SHADOW != 0 {
                                words[column_index(lx, lz) * COLUMN_WORDS + word] |= bit;
                            }
                            index += 1;
                        }
                    }
                }
            }
        }
    }

    // Height pyramid: per column, per 4×4 tile, per chunk.
    let mut max_y = 0;
    for lz in 0..CHUNK_SIZE {
        for lx in 0..CHUNK_SIZE {
            let column = column_index(lx, lz);
            let bits: [u32; COLUMN_WORDS] = words[column * COLUMN_WORDS..(column + 1) * COLUMN_WORDS]
                .try_into()
                .expect("column words");
            let height = bits
                .iter()
                .enumerate()
                .rev()
                .find(|(_, w)| **w != 0)
                .map_or(0, |(i, w)| i as u32 * 32 + 32 - w.leading_zeros());
            let tile = BIT_WORDS + COLUMNS + tile_index(lx, lz);
            words[tile] = words[tile].max(height);
            max_y = max_y.max(height as i32);
            // What a reflected ray hitting this column sees: the highest
            // block's top, and the side of a block a little lower down.
            let mut materials = 0;
            if height > 0 {
                let top = chunk.get_block(lx, height as i32 - 1, lz);
                // The wall and cave layers stand for every block of a long
                // stretch of the column, so they must never be a light
                // source: one lamp or glowstone in a cave ceiling would make
                // every reflected wall of that column glow with its texture.
                let plain = |block: BlockType| casts_shadow(block) && block.light_emission() == 0;
                let wall_y = (height as i32 - 1 - WALL_DEPTH).max(0);
                let wall = match chunk.get_block(lx, wall_y, lz) {
                    block if plain(block) => block,
                    _ if plain(top) => top,
                    _ => BlockType::Stone,
                };
                // The highest cave ceiling: a caster with open space below,
                // deep enough under the top not to be an overhang. A glowing
                // ceiling block shows the plain block above it instead.
                let occupied = |y: i32| (bits[(y / 32) as usize] >> (y % 32)) & 1 != 0;
                let cave = (1..height as i32 - CAVE_DEPTH)
                    .rev()
                    .find(|&y| occupied(y) && !occupied(y - 1))
                    .map_or(wall, |y| {
                        (y..height as i32)
                            .map(|y| chunk.get_block(lx, y, lz))
                            .take(WALL_DEPTH as usize)
                            .find(|&block| plain(block))
                            .unwrap_or(wall)
                    });
                materials = (top.tex_top() as u32) << COLUMN_TOP_SHIFT
                    | (wall.tex_side() as u32) << COLUMN_WALL_SHIFT
                    | (cave.tex_side() as u32) << COLUMN_CAVE_SHIFT;
            }
            words[BIT_WORDS + column] = height | materials;
        }
    }
    ColumnBits {
        words,
        max_y,
        has_glass: seen & FLAG_GLASS != 0,
        has_lights: seen & FLAG_LIGHT != 0,
    }
}

/// Far height field of a chunk column ([`FAR_HEIGHTS_PER_SLOT`] words):
/// the maximum of each 4×4-block column (`bz * 4 + bx`), then every block
/// column's height (`lz * 16 + lx`, a byte each), heights being one past the
/// highest shadow caster (0 if none).
pub fn far_column_heights(chunk: &Chunk) -> [u32; FAR_HEIGHTS_PER_SLOT] {
    let table = shadow_table();
    // One past the highest caster per block column, found top-down.
    let mut tops = [[0u32; CHUNK_SIZE as usize]; CHUNK_SIZE as usize];
    let mut remaining = COLUMNS;
    for (sy, sub) in chunk.subchunks.iter().enumerate().rev() {
        if remaining == 0 {
            break;
        }
        if sub.is_empty {
            continue;
        }
        let base_y = sy as i32 * SUBCHUNK_HEIGHT;
        for lx in 0..CHUNK_SIZE as usize {
            for lz in 0..CHUNK_SIZE as usize {
                if tops[lx][lz] != 0 {
                    continue;
                }
                let top = match sub.storage() {
                    SubChunkStorage::Uniform(block) => {
                        casts_shadow(*block).then_some(SUBCHUNK_HEIGHT - 1)
                    }
                    SubChunkStorage::Dense(blocks) => (0..SUBCHUNK_HEIGHT).rev().find(|&ly| {
                        let index = (lx * SUBCHUNK_HEIGHT as usize + ly as usize)
                            * CHUNK_SIZE as usize
                            + lz;
                        table[blocks[index].index()]
                    }),
                };
                if let Some(ly) = top {
                    tops[lx][lz] = (base_y + ly + 1) as u32;
                    remaining -= 1;
                }
            }
        }
    }
    let mut heights = [0u32; FAR_HEIGHTS_PER_SLOT];
    for lx in 0..CHUNK_SIZE as usize {
        for lz in 0..CHUNK_SIZE as usize {
            let top = tops[lx][lz].min(255);
            let brick = (lz / 4) * 4 + lx / 4;
            heights[brick] = heights[brick].max(top);
            let column = lz * CHUNK_SIZE as usize + lx;
            heights[16 + column / 4] |= top << ((column % 4) * 8);
        }
    }
    heights
}

/// Top and side atlas layers for every far block column. The height field
/// already identifies the visible top block; a few blocks lower gives cliffs
/// a useful wall colour without storing a second voxel grid.
fn far_column_materials(
    chunk: &Chunk,
    heights: &[u32; FAR_HEIGHTS_PER_SLOT],
) -> [u32; FAR_MATERIALS_PER_SLOT] {
    let mut materials = [0u32; FAR_MATERIALS_PER_SLOT];
    for lz in 0..CHUNK_SIZE {
        for lx in 0..CHUNK_SIZE {
            let column = column_index(lx, lz);
            let height = (heights[16 + column / 4] >> ((column % 4) * 8)) & 0xff;
            if height == 0 {
                continue;
            }
            let top = chunk.get_block(lx, height as i32 - 1, lz);
            let wall_y = (height as i32 - 1 - WALL_DEPTH).max(0);
            // Never a light source (see `column_bits`).
            let plain = |block: BlockType| casts_shadow(block) && block.light_emission() == 0;
            let wall = match chunk.get_block(lx, wall_y, lz) {
                block if plain(block) => block,
                _ if plain(top) => top,
                _ => BlockType::Stone,
            };
            materials[column] = top.tex_top() as u32 | (wall.tex_side() as u32) << 8;
        }
    }
    materials
}

/// Signature of a column's block-edit counters: changes only when a block of
/// the column changes (not when a neighbour's lighting re-meshes it).
///
/// The mix spreads edits across the 64-bit range; a plain sum of per-subchunk
/// counters can cancel two edits in different subchunks and hide a change.
fn column_version(chunk: &Chunk) -> u64 {
    const PRIME: u64 = 0x100_0000_01b3;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for subchunk in &chunk.subchunks {
        hash ^= subchunk.block_version as u64;
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// GPU layout of the grid header and slot table (`ShadowGrid` in WGSL).
/// A slot's last component is its stained-glass top (0 = no glass).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GridHeader {
    /// x: sun shadows enabled (0/1), y: shadow trace distance, z: highest
    /// occluder (exclusive) over all slots, w: water reflections enabled.
    params: [f32; 4],
    /// Per slot: chunk x, chunk z, max y (exclusive), unused.
    slots: [[i32; 4]; SHADOW_SLOTS],
    /// x: one past the highest stained glass over all slots (0 = none);
    /// the sun-tint march ends above it.
    glass: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SdfParams {
    origin_brick_xz: [i32; 2],
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SdfHeader {
    origin_brick_xz: [i32; 2],
    valid: u32,
    _pad: u32,
}

#[derive(Clone, Copy)]
struct Slot {
    tag: (i32, i32),
    version: u64,
    /// The slot's glass planes in the GPU buffer are not all zero.
    has_glass: bool,
}

#[derive(Clone, Copy)]
struct FarSlot {
    tag: (i32, i32),
    version: u64,
    /// One past the chunk's highest shadow caster.
    max_y: u32,
    /// Water materials were uploaded for this tag and version.
    materials_valid: bool,
}

/// Coarse height field covering the whole view distance (`FarGrid` in
/// shadow_mask.wgsl): a toroidal window of [`FAR_GRID_CHUNKS`]² chunk slots,
/// each with one height per 4×4-block column. Shadow rays that leave the
/// near grid, and pixels beyond it, continue here.
///
/// GPU layout: params (x: highest caster, y: water reflections, z: shadows),
/// then [`FAR_SLOTS`] `[cx, cz, max_y, 0]` tags and height words. A separate
/// buffer stores top/wall atlas layers for water's off-screen far hits.
struct FarGrid {
    buffer: wgpu::Buffer,
    materials: wgpu::Buffer,
    slots: Vec<FarSlot>,
    params: [f32; 4],
    params_dirty: bool,
    /// Columns waiting for an upload, sorted so the nearest is popped last.
    pending: Vec<(i32, i32, i32, u64)>,
    /// Window the slots were last reconciled against; `None` forces a scan.
    last_center: Option<(i32, i32)>,
}

impl FarGrid {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Far Shadow Height Field"),
                size: (FAR_HEIGHTS_OFFSET + FAR_SLOTS * FAR_HEIGHTS_PER_SLOT * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            materials: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Far Water Reflection Materials"),
                size: (FAR_SLOTS * FAR_MATERIALS_PER_SLOT * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            slots: vec![
                FarSlot {
                    tag: (EMPTY_TAG, EMPTY_TAG),
                    version: 0,
                    max_y: 0,
                    materials_valid: false
                };
                FAR_SLOTS
            ],
            params: [0.0; 4],
            params_dirty: true,
            pending: Vec::new(),
            last_center: None,
        }
    }

    fn slot_index(cx: i32, cz: i32) -> usize {
        let mask = FAR_GRID_CHUNKS - 1;
        ((cx & mask) + (cz & mask) * FAR_GRID_CHUNKS) as usize
    }

    /// Whether `(cx, cz)` belongs to the window scanned around `center`.
    fn in_window(center_cx: i32, center_cz: i32, cx: i32, cz: i32) -> bool {
        let half = FAR_GRID_CHUNKS / 2;
        let dx = cx - (center_cx - half);
        let dz = cz - (center_cz - half);
        (0..FAR_GRID_CHUNKS).contains(&dx) && (0..FAR_GRID_CHUNKS).contains(&dz)
    }

    /// Queues a column for upload, replacing an older entry for the same
    /// column so a stale version can never overwrite a newer one.
    fn queue_upload(&mut self, center_cx: i32, center_cz: i32, cx: i32, cz: i32, version: u64) {
        self.pending.retain(|&(_, px, pz, _)| px != cx || pz != cz);
        self.push_upload(center_cx, center_cz, cx, cz, version);
    }

    /// Queues a column known not to be pending (the full-window rescan
    /// starts from an empty queue and visits each column once). Skipping
    /// the dedupe scan keeps the rescan linear instead of quadratic in the
    /// number of queued columns.
    fn push_upload(&mut self, center_cx: i32, center_cz: i32, cx: i32, cz: i32, version: u64) {
        let d = (cx - center_cx).abs().max((cz - center_cz).abs());
        self.pending.push((d, cx, cz, version));
    }

    /// Queues or clears the window's columns reported in `dirty`.
    fn apply_dirty(
        &mut self,
        queue: &wgpu::Queue,
        world: &World,
        center_cx: i32,
        center_cz: i32,
        reflections: bool,
        dirty: &FxHashSet<(i32, i32)>,
    ) {
        for &(cx, cz) in dirty {
            if !Self::in_window(center_cx, center_cz, cx, cz) {
                continue;
            }
            let index = Self::slot_index(cx, cz);
            match world.chunks.get(&(cx, cz)) {
                Some(chunk) => {
                    let version = column_version(chunk);
                    let slot = self.slots[index];
                    if slot.tag != (cx, cz)
                        || slot.version != version
                        || (reflections && !slot.materials_valid)
                    {
                        self.queue_upload(center_cx, center_cz, cx, cz, version);
                    }
                }
                None if self.slots[index].tag == (cx, cz) => {
                    self.slots[index] = FarSlot {
                        tag: (EMPTY_TAG, EMPTY_TAG),
                        version: 0,
                        max_y: 0,
                        materials_valid: false,
                    };
                    self.write_tag(queue, index, [EMPTY_TAG, EMPTY_TAG, 0, 0]);
                    self.params_dirty = true;
                }
                None => {}
            }
        }
    }

    fn write_tag(&self, queue: &wgpu::Queue, index: usize, tag: [i32; 4]) {
        queue.write_buffer(
            &self.buffer,
            (FAR_SLOTS_OFFSET + index * 16) as u64,
            bytemuck::cast_slice(&tag),
        );
    }

    fn clear(&mut self, queue: &wgpu::Queue) {
        for index in 0..FAR_SLOTS {
            if self.slots[index].tag != (EMPTY_TAG, EMPTY_TAG) {
                self.slots[index].tag = (EMPTY_TAG, EMPTY_TAG);
                self.slots[index].materials_valid = false;
                self.write_tag(queue, index, [EMPTY_TAG, EMPTY_TAG, 0, 0]);
            }
        }
        self.pending.clear();
        self.last_center = None;
        self.params_dirty = true;
    }

    /// Streams changed chunks of the window around `(center_cx, center_cz)`,
    /// nearest first. Shadow and reflection enable bits are independent so
    /// `MINERUST_FAR_SHADOWS=off` does not remove water's world-space data.
    ///
    /// The full window is only scanned when it moves (or after a clear); on
    /// other frames only columns reported in `dirty` are looked at, and the
    /// persistent queue keeps draining across frames.
    fn update(
        &mut self,
        queue: &wgpu::Queue,
        world: &World,
        center_cx: i32,
        center_cz: i32,
        shadows: bool,
        reflections: bool,
        dirty: &FxHashSet<(i32, i32)>,
    ) {
        let flags = [
            f32::from(u8::from(reflections)),
            f32::from(u8::from(shadows)),
        ];
        if self.params[1] != flags[0] || self.params[2] != flags[1] {
            self.params[1] = flags[0];
            self.params[2] = flags[1];
            self.params_dirty = true;
            // Materials may need to be filled after re-enabling reflections.
            self.last_center = None;
        }
        if !(shadows || reflections) {
            // Changes while disabled were not applied; rescan on re-enable.
            self.last_center = None;
        } else if self.last_center != Some((center_cx, center_cz)) {
            // A window that moved by less than its size keeps the columns it
            // shares with the old one: those were reconciled before, and
            // their edits arrive through `dirty`. Only the strips that
            // entered are looked up (a full scan is 4096 scattered chunk
            // lookups, about a millisecond, on every chunk crossing).
            let previous = self.last_center.replace((center_cx, center_cz));
            let shifted = previous.filter(|&(px, pz)| {
                (px - center_cx).abs() < FAR_GRID_CHUNKS && (pz - center_cz).abs() < FAR_GRID_CHUNKS
            });
            if shifted.is_some() {
                // Queued columns that left would land in a slot now owned
                // by another column; the rest are re-prioritised.
                self.pending.retain_mut(|entry| {
                    let (_, cx, cz, _) = *entry;
                    entry.0 = (cx - center_cx).abs().max((cz - center_cz).abs());
                    Self::in_window(center_cx, center_cz, cx, cz)
                });
            } else {
                self.pending.clear();
            }
            let half = FAR_GRID_CHUNKS / 2;
            for cx in center_cx - half..center_cx + half {
                for cz in center_cz - half..center_cz + half {
                    if shifted.is_some_and(|(px, pz)| Self::in_window(px, pz, cx, cz)) {
                        continue;
                    }
                    let index = Self::slot_index(cx, cz);
                    match world.chunks.get(&(cx, cz)) {
                        Some(chunk) => {
                            let version = column_version(chunk);
                            let slot = self.slots[index];
                            if slot.tag != (cx, cz)
                                || slot.version != version
                                || (reflections && !slot.materials_valid)
                            {
                                // Not queued: it was outside the old window.
                                self.push_upload(center_cx, center_cz, cx, cz, version);
                            }
                        }
                        None if self.slots[index].tag != (EMPTY_TAG, EMPTY_TAG) => {
                            self.slots[index].tag = (EMPTY_TAG, EMPTY_TAG);
                            self.slots[index].materials_valid = false;
                            self.write_tag(queue, index, [EMPTY_TAG, EMPTY_TAG, 0, 0]);
                            self.params_dirty = true;
                        }
                        None => {}
                    }
                }
            }
            if shifted.is_some() {
                // Edits this frame to the columns the windows share.
                self.apply_dirty(queue, world, center_cx, center_cz, reflections, dirty);
            }
        } else {
            self.apply_dirty(queue, world, center_cx, center_cz, reflections, dirty);
        }

        if shadows || reflections {
            // Nearest last, so uploads pop from the end in O(1).
            self.pending
                .sort_unstable_by_key(|&(d, ..)| std::cmp::Reverse(d));
            let mut uploaded = 0;
            while uploaded < FAR_UPLOADS_PER_FRAME {
                let Some((_, cx, cz, _)) = self.pending.pop() else {
                    break;
                };
                uploaded += 1;
                let index = Self::slot_index(cx, cz);
                // The column may have been evicted while it waited in the
                // queue. Clear its slot only if the slot still belongs to it.
                let Some(chunk) = world.chunks.get(&(cx, cz)) else {
                    if self.slots[index].tag == (cx, cz) {
                        self.slots[index] = FarSlot {
                            tag: (EMPTY_TAG, EMPTY_TAG),
                            version: 0,
                            max_y: 0,
                            materials_valid: false,
                        };
                        self.write_tag(queue, index, [EMPTY_TAG, EMPTY_TAG, 0, 0]);
                        self.params_dirty = true;
                    }
                    continue;
                };
                // Use the current revision rather than the one captured when
                // queued: edits may have landed in an earlier frame.
                let version = column_version(chunk);
                let heights = far_column_heights(chunk);
                let max_y = heights[..16].iter().copied().max().unwrap_or(0);
                queue.write_buffer(
                    &self.buffer,
                    (FAR_HEIGHTS_OFFSET + index * FAR_HEIGHTS_PER_SLOT * 4) as u64,
                    bytemuck::cast_slice(&heights),
                );
                if reflections {
                    let materials = far_column_materials(chunk, &heights);
                    queue.write_buffer(
                        &self.materials,
                        (index * FAR_MATERIALS_PER_SLOT * 4) as u64,
                        bytemuck::cast_slice(&materials),
                    );
                }
                self.write_tag(queue, index, [cx, cz, max_y as i32, 0]);
                self.slots[index] = FarSlot {
                    tag: (cx, cz),
                    version,
                    max_y,
                    materials_valid: reflections,
                };
                self.params_dirty = true;
            }
        }
        if self.params_dirty {
            self.params[0] = self
                .slots
                .iter()
                .filter(|s| s.tag.0 != EMPTY_TAG)
                .map(|s| s.max_y)
                .max()
                .unwrap_or(0) as f32;
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.params));
            self.params_dirty = false;
        }
    }
}

/// CPU mirror and GPU buffers of the shadow grid.
pub struct ShadowGrid {
    bits: wgpu::Buffer,
    header_buffer: wgpu::Buffer,
    header: Box<GridHeader>,
    slots: Vec<Slot>,
    header_dirty: bool,
    world_id: u64,
    _sdf_scratch_a: wgpu::Buffer,
    _sdf_scratch_b: wgpu::Buffer,
    sdf_params: wgpu::Buffer,
    sdf_bind_group: wgpu::BindGroup,
    sdf_pipelines: Vec<wgpu::ComputePipeline>,
    sdf_dirty_urgent: bool,
    sdf_dirty_deferred_since: Option<u64>,
    frame: u64,
    /// The emissive-layer mask still has to be written to the bits buffer.
    emissive_mask_pending: bool,
    sdf_origin_brick_xz: [i32; 2],
    far: FarGrid,
    far_clear_pending: bool,
    /// `MINERUST_FAR_SHADOWS=off` keeps the far field disabled (A/B tests).
    far_disabled: bool,
    /// Near-window uploads waiting for their per-frame budget, nearest last.
    pending: Vec<(i32, i32, i32, u64)>,
    /// Center the near window was last scanned for; `None` forces a scan.
    last_center: Option<(i32, i32)>,
}

impl ShadowGrid {
    pub fn new(device: &wgpu::Device) -> Self {
        let bits = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow Grid Bits"),
            size: ((SHADOW_SLOTS * WORDS_PER_SLOT
                + SDF_TOTAL_WORDS
                + GLASS_TOTAL_WORDS
                + LIGHTS_TOTAL_WORDS
                + EMISSIVE_LAYER_WORDS
                + MODEL_QUADS_TOTAL_WORDS)
                * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut header = Box::new(GridHeader {
            params: [0.0; 4],
            slots: [[EMPTY_TAG, EMPTY_TAG, 0, 0]; SHADOW_SLOTS],
            glass: [0.0; 4],
        });
        header.params[1] = FAR_SHADOW_DISTANCE;
        let header_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow Grid Header"),
            size: std::mem::size_of::<GridHeader>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sdf_scratch_a = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voxel SDF Scratch A"),
            size: (SDF_CELL_COUNT * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sdf_scratch_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voxel SDF Scratch B"),
            size: (SDF_CELL_COUNT * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sdf_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voxel SDF Parameters"),
            size: std::mem::size_of::<SdfParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sdf_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Voxel SDF Bind Group Layout"),
                entries: &[
                    sdf_storage_entry(0, true),
                    sdf_storage_entry(1, false),
                    sdf_storage_entry(2, false),
                    sdf_storage_entry(3, false),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let sdf_shader = crate::render::shader::create_shader_module(device, wgpu::ShaderModuleDescriptor {
            label: Some("Voxel SDF Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/voxel_sdf.wgsl").into()),
        });
        let sdf_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voxel SDF Pipeline Layout"),
            bind_group_layouts: &[Some(&sdf_bind_group_layout)],
            immediate_size: 0,
        });
        let sdf_pipelines = ["build_occupancy", "distance_x", "distance_y", "distance_z"]
            .into_iter()
            .map(|entry_point| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(&sdf_pipeline_layout),
                    module: &sdf_shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let sdf_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Voxel SDF Bind Group"),
            layout: &sdf_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: header_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bits.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sdf_scratch_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sdf_scratch_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: sdf_params.as_entire_binding(),
                },
            ],
        });
        Self {
            bits,
            header_buffer,
            header,
            slots: vec![
                Slot {
                    tag: (EMPTY_TAG, EMPTY_TAG),
                    version: 0,
                    has_glass: false
                };
                SHADOW_SLOTS
            ],
            header_dirty: true,
            world_id: 0,
            _sdf_scratch_a: sdf_scratch_a,
            _sdf_scratch_b: sdf_scratch_b,
            sdf_params,
            sdf_bind_group,
            sdf_pipelines,
            sdf_dirty_urgent: true,
            sdf_dirty_deferred_since: None,
            frame: 0,
            emissive_mask_pending: true,
            sdf_origin_brick_xz: [i32::MIN; 2],
            far: FarGrid::new(device),
            far_clear_pending: false,
            far_disabled: std::env::var("MINERUST_FAR_SHADOWS").is_ok_and(|v| v == "off"),
            pending: Vec::new(),
            last_center: None,
        }
    }

    pub fn bits_buffer(&self) -> &wgpu::Buffer {
        &self.bits
    }

    pub fn header_buffer(&self) -> &wgpu::Buffer {
        &self.header_buffer
    }

    /// The far height field (`FarGrid` in shadow_mask.wgsl and water.wgsl).
    pub fn far_buffer(&self) -> &wgpu::Buffer {
        &self.far.buffer
    }

    /// Top/wall materials matching the far height field's block columns.
    pub fn far_material_buffer(&self) -> &wgpu::Buffer {
        &self.far.materials
    }

    /// Forgets every uploaded column (new or loaded world).
    pub fn clear(&mut self) {
        for (slot, meta) in self.slots.iter_mut().zip(self.header.slots.iter_mut()) {
            slot.tag = (EMPTY_TAG, EMPTY_TAG);
            *meta = [EMPTY_TAG, EMPTY_TAG, 0, 0];
        }
        self.header_dirty = true;
        self.far_clear_pending = true;
        self.pending.clear();
        self.last_center = None;
        self.mark_sdf_dirty_urgent();
    }

    /// Slot of chunk column `(cx, cz)`.
    pub fn slot_index(cx: i32, cz: i32) -> usize {
        let mask = SHADOW_GRID_CHUNKS - 1;
        ((cx & mask) + (cz & mask) * SHADOW_GRID_CHUNKS) as usize
    }

    /// Whether `(cx, cz)` belongs to the window scanned around `center`.
    fn in_window(center_cx: i32, center_cz: i32, cx: i32, cz: i32) -> bool {
        let half = SHADOW_GRID_CHUNKS / 2;
        let dx = cx - (center_cx - half);
        let dz = cz - (center_cz - half);
        (0..SHADOW_GRID_CHUNKS).contains(&dx) && (0..SHADOW_GRID_CHUNKS).contains(&dz)
    }

    /// Queues a column for upload, replacing an older entry for the same
    /// column so a stale version can never overwrite a newer one.
    fn queue_upload(&mut self, center_cx: i32, center_cz: i32, cx: i32, cz: i32, version: u64) {
        self.pending.retain(|&(_, px, pz, _)| px != cx || pz != cz);
        self.push_upload(center_cx, center_cz, cx, cz, version);
    }

    /// Queues a column known not to be pending (the full-window rescan
    /// starts from an empty queue and visits each column once). Skipping
    /// the dedupe scan keeps the rescan linear instead of quadratic in the
    /// number of queued columns.
    fn push_upload(&mut self, center_cx: i32, center_cz: i32, cx: i32, cz: i32, version: u64) {
        let d = (cx - center_cx).abs().max((cz - center_cz).abs());
        self.pending.push((d, cx, cz, version));
    }

    /// Streams changed columns around `(center_cx, center_cz)` to the GPU
    /// and updates the trace parameters. The grid is kept up to date while
    /// either sun shadows or voxel water reflections use it.
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        world: &World,
        center_cx: i32,
        center_cz: i32,
        shadows: bool,
        reflections: bool,
    ) {
        self.frame = self.frame.saturating_add(1);
        if std::mem::take(&mut self.emissive_mask_pending) {
            queue.write_buffer(
                &self.bits,
                (EMISSIVE_LAYERS_OFFSET * 4) as u64,
                bytemuck::cast_slice(&emissive_layer_mask()),
            );
            let table = model_quad_table();
            if !table.is_empty() {
                queue.write_buffer(
                    &self.bits,
                    (MODEL_QUADS_OFFSET * 4) as u64,
                    bytemuck::cast_slice(&table),
                );
            }
        }
        let enabled = shadows || reflections;
        if world.instance_id != self.world_id {
            self.world_id = world.instance_id;
            self.clear();
        }
        let shadows_were_enabled = self.header.params[0] >= 0.5;
        let reflections_were_enabled = self.header.params[3] >= 0.5;
        let flags = [
            f32::from(u8::from(shadows)),
            f32::from(u8::from(reflections)),
        ];
        if self.header.params[0] != flags[0] || self.header.params[3] != flags[1] {
            self.header.params[0] = flags[0];
            self.header.params[3] = flags[1];
            self.header_dirty = true;
            self.mark_sdf_dirty_deferred();
            if (shadows && !shadows_were_enabled) || (reflections && !reflections_were_enabled) {
                self.mark_sdf_dirty_urgent();
            }
        }
        // Drain even while disabled: the set must not accumulate edits that
        // happened while no consumer was active.
        let dirty = world.take_dirty_columns();
        if enabled {
            let half = SHADOW_GRID_CHUNKS / 2;
            let origin_brick_xz = [(center_cx - half) * 4, (center_cz - half) * 4];
            if self.sdf_origin_brick_xz != origin_brick_xz {
                self.sdf_origin_brick_xz = origin_brick_xz;
                self.mark_sdf_dirty_deferred();
            }
            if self.last_center != Some((center_cx, center_cz)) {
                // The window moved: reconcile every slot once. On all other
                // frames only the columns reported dirty are inspected.
                self.last_center = Some((center_cx, center_cz));
                self.pending.clear();
                for cx in center_cx - half..center_cx + half {
                    for cz in center_cz - half..center_cz + half {
                        let index = Self::slot_index(cx, cz);
                        match world.chunks.get(&(cx, cz)) {
                            Some(chunk) => {
                                let version = column_version(chunk);
                                let slot = self.slots[index];
                                if slot.tag != (cx, cz) || slot.version != version {
                                    self.push_upload(center_cx, center_cz, cx, cz, version);
                                }
                            }
                            None if self.slots[index].tag != (EMPTY_TAG, EMPTY_TAG) => {
                                self.slots[index].tag = (EMPTY_TAG, EMPTY_TAG);
                                self.header.slots[index] = [EMPTY_TAG, EMPTY_TAG, 0, 0];
                                self.header_dirty = true;
                                self.mark_sdf_dirty_deferred();
                            }
                            None => {}
                        }
                    }
                }
            } else {
                for &(cx, cz) in &dirty {
                    if !Self::in_window(center_cx, center_cz, cx, cz) {
                        continue;
                    }
                    let index = Self::slot_index(cx, cz);
                    match world.chunks.get(&(cx, cz)) {
                        Some(chunk) => {
                            let version = column_version(chunk);
                            let slot = self.slots[index];
                            if slot.tag != (cx, cz) || slot.version != version {
                                self.queue_upload(center_cx, center_cz, cx, cz, version);
                            }
                        }
                        None if self.slots[index].tag == (cx, cz) => {
                            self.slots[index] = Slot {
                                tag: (EMPTY_TAG, EMPTY_TAG),
                                version: 0,
                                has_glass: false,
                            };
                            self.header.slots[index] = [EMPTY_TAG, EMPTY_TAG, 0, 0];
                            self.header_dirty = true;
                            self.mark_sdf_dirty_deferred();
                        }
                        None => {}
                    }
                }
            }
            // Nearest last, so uploads pop from the end in O(1).
            self.pending
                .sort_unstable_by_key(|&(d, ..)| std::cmp::Reverse(d));
            let mut uploaded = 0;
            while uploaded < UPLOADS_PER_FRAME {
                let Some((_, cx, cz, _)) = self.pending.pop() else {
                    break;
                };
                uploaded += 1;
                let index = Self::slot_index(cx, cz);
                // Evicted while queued: clear the slot only if it still
                // belongs to that column.
                let Some(chunk) = world.chunks.get(&(cx, cz)) else {
                    if self.slots[index].tag == (cx, cz) {
                        self.slots[index] = Slot {
                            tag: (EMPTY_TAG, EMPTY_TAG),
                            version: 0,
                            has_glass: false,
                        };
                        self.header.slots[index] = [EMPTY_TAG, EMPTY_TAG, 0, 0];
                        self.header_dirty = true;
                        self.mark_sdf_dirty_deferred();
                    }
                    continue;
                };
                // Use the current revision: an edit may have landed after the
                // column was queued.
                let version = column_version(chunk);
                let column = column_bits(chunk);
                queue.write_buffer(
                    &self.bits,
                    (index * WORDS_PER_SLOT * 4) as u64,
                    bytemuck::cast_slice(&column.words),
                );
                // An edited column must reach the cell words at once: a
                // stale "full" or "empty" brick would be a wrong hit or skip.
                if self.slots[index].tag == (cx, cz) {
                    self.mark_sdf_dirty_urgent();
                } else {
                    self.mark_sdf_dirty_deferred();
                }
                // Stained glass: upload its planes, or wipe the planes of a
                // slot that held glass (this column or the one it replaced).
                // Both extra scans only run for the rare columns that need them.
                let glass = if column.has_glass { glass_planes(chunk) } else { None };
                let had_glass = self.slots[index].has_glass;
                let glass_offset = ((GLASS_OFFSET + index * GLASS_WORDS_PER_SLOT) * 4) as u64;
                let glass_top = match &glass {
                    Some((words, top)) => {
                        queue.write_buffer(&self.bits, glass_offset, bytemuck::cast_slice(words));
                        *top
                    }
                    None => {
                        if had_glass {
                            queue.write_buffer(
                                &self.bits,
                                glass_offset,
                                bytemuck::cast_slice(&vec![0u32; GLASS_WORDS_PER_SLOT]),
                            );
                        }
                        0
                    }
                };
                // Emitters for the GI's light sampling. Without any, the
                // header mask below keeps every reader away from the slot's
                // old list, so it needs no wiping.
                let emitter_mask = if column.has_lights {
                    let lights = column_lights(chunk);
                    queue.write_buffer(
                        &self.bits,
                        ((LIGHTS_OFFSET + index * LIGHT_WORDS_PER_SLOT) * 4) as u64,
                        bytemuck::cast_slice(&lights),
                    );
                    emitter_subchunk_mask(&lights)
                } else {
                    0
                };
                self.slots[index] = Slot {
                    tag: (cx, cz),
                    version,
                    has_glass: glass.is_some(),
                };
                self.header.slots[index] = [cx, cz, column.max_y, pack_slot_flags(glass_top, emitter_mask)];
                self.header_dirty = true;
            }
        } else {
            // No consumer right now: rescan the whole window when re-enabled.
            self.last_center = None;
        }
        if self.header_dirty {
            let max_y = self
                .header
                .slots
                .iter()
                .filter(|s| s[0] != EMPTY_TAG)
                .map(|s| s[2])
                .max()
                .unwrap_or(0);
            self.header.params[2] = max_y as f32;
            self.header.glass[0] = self
                .header
                .slots
                .iter()
                .filter(|s| s[0] != EMPTY_TAG)
                .map(|s| s[3] & 0xffff)
                .max()
                .unwrap_or(0) as f32;
            queue.write_buffer(&self.header_buffer, 0, bytemuck::bytes_of(&*self.header));
            self.header_dirty = false;
        }
        if std::mem::take(&mut self.far_clear_pending) {
            self.far.clear(queue);
        }
        self.far.update(
            queue,
            world,
            center_cx,
            center_cz,
            shadows && !self.far_disabled,
            reflections,
            &dirty,
        );
    }

    /// Records a GPU rebuild of the conservative brick distance field.
    /// Call after [`Self::update`] and before any shadow-grid consumer pass.
    pub fn encode_distance_field(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if !sdf_rebuild_due(
            self.sdf_dirty_urgent,
            self.sdf_dirty_deferred_since,
            self.frame,
        ) || (self.header.params[0] < 0.5 && self.header.params[3] < 0.5)
        {
            return;
        }
        let params = SdfParams {
            origin_brick_xz: self.sdf_origin_brick_xz,
            _pad: [0; 2],
        };
        let sdf_header = SdfHeader {
            origin_brick_xz: self.sdf_origin_brick_xz,
            valid: 1,
            _pad: 0,
        };
        queue.write_buffer(&self.sdf_params, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(
            &self.bits,
            (SDF_OFFSET * 4) as u64,
            bytemuck::bytes_of(&sdf_header),
        );

        for (index, pipeline) in self.sdf_pipelines.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(
                    [
                        "Voxel SDF Occupancy",
                        "Voxel SDF X",
                        "Voxel SDF Y",
                        "Voxel SDF Z",
                    ][index],
                ),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.sdf_bind_group, &[]);
            pass.dispatch_workgroups((SDF_CELL_COUNT as u32).div_ceil(64), 1, 1);
        }
        self.sdf_dirty_urgent = false;
        self.sdf_dirty_deferred_since = None;
    }

    fn mark_sdf_dirty_urgent(&mut self) {
        self.sdf_dirty_urgent = true;
        self.sdf_dirty_deferred_since = None;
    }

    fn mark_sdf_dirty_deferred(&mut self) {
        if !self.sdf_dirty_urgent && self.sdf_dirty_deferred_since.is_none() {
            self.sdf_dirty_deferred_since = Some(self.frame);
        }
    }
}

fn sdf_rebuild_due(urgent: bool, deferred_since: Option<u64>, frame: u64) -> bool {
    urgent
        || deferred_since
            .is_some_and(|since| frame.saturating_sub(since) >= SDF_DEFERRED_REBUILD_FRAMES)
}

fn sdf_storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn far_materials_describe_column_top_and_wall() {
        let mut chunk = Chunk::new(0, 0);
        chunk.set_block_raw(3, 66, 5, BlockType::Stone);
        chunk.set_block_raw(3, 70, 5, BlockType::Grass);
        chunk.rebuild_metadata();
        let heights = far_column_heights(&chunk);
        let materials = far_column_materials(&chunk, &heights);
        let material = materials[column_index(3, 5)];
        assert_eq!(material & 0xff, BlockType::Grass.tex_top() as u32);
        assert_eq!((material >> 8) & 0xff, BlockType::Stone.tex_side() as u32);
        assert!(materials[column_index(0, 0)] == 0);
    }

    #[test]
    fn slot_flags_keep_glass_height_and_emitter_subchunks_apart() {
        let mut lights = vec![0u32; LIGHT_WORDS_PER_SLOT];
        assert_eq!(emitter_subchunk_mask(&lights), 0);
        let top = lights.len() / LIGHT_WORDS_PER_SUBCHUNK - 1;
        lights[0] = 3;
        lights[top * LIGHT_WORDS_PER_SUBCHUNK] = 1;
        // Only the count word marks a subchunk, not leftovers in its list.
        lights[2 * LIGHT_WORDS_PER_SUBCHUNK + 1] = 7;
        let mask = emitter_subchunk_mask(&lights);
        assert_eq!(mask, 1 | 1 << top);
        // Every subchunk has a bit in the upper half of the word.
        assert!(top < 16);
        let word = pack_slot_flags(256, mask) as u32;
        assert_eq!(word & 0xffff, 256);
        assert_eq!(word >> 16, mask);
        assert_eq!(pack_slot_flags(0, mask) as u32 & 0xffff, 0);
    }

    #[test]
    fn sdf_rebuild_scheduling_prioritizes_urgent_and_delays_streaming() {
        assert!(sdf_rebuild_due(true, None, 0));
        assert!(!sdf_rebuild_due(false, None, 100));
        assert!(!sdf_rebuild_due(
            false,
            Some(10),
            10 + SDF_DEFERRED_REBUILD_FRAMES - 1
        ));
        assert!(sdf_rebuild_due(
            false,
            Some(10),
            10 + SDF_DEFERRED_REBUILD_FRAMES
        ));
    }

    #[test]
    fn column_bits_mark_occluders_and_heights() {
        let mut chunk = Chunk::new(0, 0);
        chunk.set_block_raw(3, 70, 5, BlockType::Stone);
        chunk.set_block_raw(1, 2, 1, BlockType::Leaves);
        chunk.set_block_raw(2, 90, 2, BlockType::Water);
        chunk.set_block_raw(4, 91, 4, BlockType::DeadBush);
        chunk.rebuild_metadata();
        let bits = column_bits(&chunk);
        assert!(bits.occupied(3, 70, 5));
        assert!(bits.occupied(1, 2, 1));
        assert!(!bits.occupied(2, 90, 2), "water lets the sun through");
        assert!(!bits.occupied(4, 91, 4), "plants do not shadow");
        assert!(!bits.occupied(3, 71, 5));
        assert_eq!(bits.max_y, 71);
        let column = |lx, lz| bits.words[BIT_WORDS + column_index(lx, lz)];
        assert_eq!(column(3, 5) & COLUMN_HEIGHT_MASK, 71);
        assert_eq!(column(1, 1) & COLUMN_HEIGHT_MASK, 3);
        assert_eq!(column(0, 0), 0);
        // Stone column: stone top; nothing below it, so the wall is stone too.
        assert_eq!(
            column(3, 5) >> COLUMN_TOP_SHIFT & 0xff,
            crate::constants::TEX_STONE as u32
        );
        assert_eq!(
            column(3, 5) >> COLUMN_WALL_SHIFT,
            crate::constants::TEX_STONE as u32
        );
        assert_eq!(
            column(1, 1) >> COLUMN_TOP_SHIFT & 0xff,
            crate::constants::TEX_LEAVES as u32
        );
        assert_eq!(bits.words[BIT_WORDS + COLUMNS + tile_index(3, 5)], 71);
        assert_eq!(bits.words[BIT_WORDS + COLUMNS + tile_index(1, 1)], 3);
    }

    #[test]
    fn column_bits_store_the_cave_ceiling_material() {
        let mut chunk = Chunk::new(0, 0);
        // Stone from 0 to 70 with a cave (air) at 30..40 under an obsidian
        // ceiling at 40.
        for y in 0..=70 {
            chunk.set_block_raw(2, y, 2, BlockType::Stone);
        }
        for y in 30..40 {
            chunk.set_block_raw(2, y, 2, BlockType::Air);
        }
        chunk.set_block_raw(2, 40, 2, BlockType::Obsidian);
        // A plain column has no cave: its cave layer is its wall layer.
        chunk.set_block_raw(5, 10, 5, BlockType::Stone);
        chunk.rebuild_metadata();
        let bits = column_bits(&chunk);
        let column = |lx, lz| bits.words[BIT_WORDS + column_index(lx, lz)];
        assert_eq!(column(2, 2) & COLUMN_HEIGHT_MASK, 71);
        assert_eq!(column(2, 2) >> COLUMN_CAVE_SHIFT & 0x7f, crate::constants::TEX_OBSIDIAN as u32);
        assert_eq!(column(2, 2) >> COLUMN_WALL_SHIFT, crate::constants::TEX_STONE as u32);
        assert_eq!(column(5, 5) >> COLUMN_CAVE_SHIFT & 0x7f, crate::constants::TEX_STONE as u32);
    }

    #[test]
    fn column_version_changes_for_edits_in_any_subchunk() {
        let mut chunk = Chunk::new(0, 0);
        let base = column_version(&chunk);
        chunk.set_block_raw(3, 5, 5, BlockType::Stone);
        chunk.rebuild_metadata();
        let lower = column_version(&chunk);
        assert_ne!(base, lower);
        chunk.set_block_raw(3, 200, 5, BlockType::Stone);
        chunk.rebuild_metadata();
        let upper = column_version(&chunk);
        assert_ne!(lower, upper);
        // A later edit right next to the first one: the per-subchunk counters
        // keep moving, so the signature must move again as well.
        chunk.set_block_raw(3, 6, 5, BlockType::Stone);
        chunk.rebuild_metadata();
        assert_ne!(upper, column_version(&chunk));
    }

    #[test]
    fn neighbouring_columns_never_share_a_slot() {
        let mut seen = std::collections::HashSet::new();
        for cx in -8..8 {
            for cz in 100..116 {
                assert!(seen.insert(ShadowGrid::slot_index(cx, cz)));
            }
        }
        assert_eq!(seen.len(), SHADOW_SLOTS);
    }

    #[test]
    fn shadow_mask_shader_parses_and_validates() {
        let source = shadow_mask_source();
        assert!(source.contains("fn trace_sun("));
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
    fn gi_shader_parses_and_validates() {
        let source = gi_source();
        assert!(source.contains("fn gi_hit_radiance("));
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
    fn shader_constants_match() {
        let shader = include_str!("../shaders/terrain.wgsl");
        for (name, value) in [
            ("SHADOW_SLOT_WORDS", WORDS_PER_SLOT),
            ("SHADOW_BIT_WORDS", BIT_WORDS),
            ("SHADOW_COLUMN_WORDS", COLUMN_WORDS),
            ("SHADOW_COLUMNS", COLUMNS),
        ] {
            let line = format!("const {name}: u32 = {value}u;");
            assert!(shader.contains(&line), "terrain.wgsl is missing `{line}`");
        }
        assert!(shader.contains(&format!("slots: array<vec4<i32>, {}>", SHADOW_SLOTS)));
        assert!(shader.contains(&format!("const GLASS_OFFSET: u32 = {GLASS_OFFSET}u;")));
        assert!(shader.contains(&format!(
            "const GLASS_SLOT_WORDS: u32 = {GLASS_WORDS_PER_SLOT}u;"
        )));
        assert!(shader.contains(&format!("const GLASS_PLANE_WORDS: u32 = {BIT_WORDS}u;")));
        assert!(shader.contains(&format!("const MODEL_QUADS_OFFSET: u32 = {MODEL_QUADS_OFFSET}u;")));
        assert!(shader.contains(&format!("const MODEL_QUAD_WORDS: u32 = {MODEL_QUAD_WORDS}u;")));
        assert!(shader.contains(&format!(
            "const EMISSIVE_LAYERS_OFFSET: u32 = {EMISSIVE_LAYERS_OFFSET}u;"
        )));
        let god_rays = include_str!("../shaders/god_rays.wgsl");
        for (name, value) in [
            ("MAP_SLOT_WORDS", WORDS_PER_SLOT),
            ("MAP_BIT_WORDS", BIT_WORDS),
            ("MAP_COLUMNS", COLUMNS),
        ] {
            let line = format!("const {name}: u32 = {value}u;");
            assert!(god_rays.contains(&line), "god_rays.wgsl is missing `{line}`");
        }
        assert!(god_rays.contains(&format!("slots: array<vec4<i32>, {}>", SHADOW_SLOTS)));
        let half_extent = SHADOW_GRID_CHUNKS * CHUNK_SIZE / 2;
        assert!(god_rays.contains(&format!("const GRID_HALF_EXTENT: f32 = {half_extent}.0;")));
        let gi = include_str!("../shaders/gi.wgsl");
        assert!(gi.contains(&format!("const LIGHTS_OFFSET: u32 = {LIGHTS_OFFSET}u;")));
        assert!(gi.contains(&format!("const LIGHT_SLOT_WORDS: u32 = {LIGHT_WORDS_PER_SLOT}u;")));
        assert!(gi.contains(&format!(
            "const LIGHT_SUBCHUNK_WORDS: u32 = {LIGHT_WORDS_PER_SUBCHUNK}u;"
        )));
        for shader in [
            include_str!("../shaders/terrain.wgsl"),
            include_str!("../shaders/water.wgsl"),
            include_str!("../shaders/voxel_sdf.wgsl"),
        ] {
            assert!(
                shader.contains(&format!("const SDF_DIM: i32 = {SDF_DIM};"))
                    || shader.contains(&format!("const SDF_DIM: u32 = {SDF_DIM}u;"))
            );
            assert!(shader.contains(&format!("const SDF_OFFSET: u32 = {SDF_OFFSET}u;")));
        }
        assert_eq!(SDF_DISTANCE_OFFSET, SDF_OFFSET + SDF_HEADER_WORDS);
        for shader in [
            include_str!("../shaders/terrain.wgsl"),
            include_str!("../shaders/voxel_sdf.wgsl"),
        ] {
            assert!(shader.contains(&format!(
                "const SDF_EMPTY_FLAG: u32 = 0x{SDF_EMPTY_FLAG:08x}u;"
            )));
            assert!(shader.contains(&format!(
                "const SDF_FULL_FLAG: u32 = 0x{SDF_FULL_FLAG:08x}u;"
            )));
        }
        assert!(
            include_str!("../shaders/voxel_sdf.wgsl")
                .contains(&format!("const SDF_RADIUS: i32 = {SDF_RADIUS};"))
        );
        let water = include_str!("../shaders/water.wgsl");
        assert!(water.contains(&format!("const FAR_GRID_CHUNKS: i32 = {FAR_GRID_CHUNKS};")));
        assert!(water.contains(&format!(
            "const FAR_SLOT_WORDS: u32 = {FAR_HEIGHTS_PER_SLOT}u;"
        )));
        assert!(water.contains("far_grid.params.y"));
        let mask = include_str!("../shaders/shadow_mask.wgsl");
        assert!(mask.contains(&format!("const FAR_GRID_CHUNKS: i32 = {FAR_GRID_CHUNKS};")));
        assert!(mask.contains(&format!(
            "const FAR_SLOT_WORDS: u32 = {FAR_HEIGHTS_PER_SLOT}u;"
        )));
        assert!(mask.contains(&format!("const FAR_MAX_STEPS: i32 = {FAR_MAX_STEPS};")));
        assert!(mask.contains(&format!("slots: array<vec4<i32>, {FAR_SLOTS}>")));
        assert_eq!(FAR_SLOTS_OFFSET, 16);
        assert!(include_str!("../shaders/terrain.wgsl").contains(&format!(
            "const NEAR_RAY_DISTANCE: f32 = {NEAR_RAY_DISTANCE:.1};"
        )));
    }

    #[test]
    fn sdf_reference_matches_brute_force_chebyshev_distances() {
        let mut occupied = vec![false; SDF_CELL_COUNT];
        let occupied_bricks = [(4usize, 5usize, 6usize), (60, 60, 60), (31, 32, 33)];
        for &(x, y, z) in &occupied_bricks {
            occupied[sdf_index(x, y, z)] = true;
        }
        let field = reference_distance_field(&occupied);
        for y in 0..SDF_DIM {
            for z in 0..SDF_DIM {
                for x in 0..SDF_DIM {
                    let boundary_distance = [x + 1, SDF_DIM - x, SDF_DIM - y, z + 1, SDF_DIM - z]
                        .into_iter()
                        .min()
                        .unwrap() as u32;
                    let nearest_occupied = occupied_bricks
                        .iter()
                        .filter(|&&(_, oy, _)| oy >= y)
                        .map(|&(ox, oy, oz)| {
                            x.abs_diff(ox).max(y.abs_diff(oy)).max(z.abs_diff(oz)) as u32
                        })
                        .min()
                        .unwrap_or(SDF_DISTANCE_CAP);
                    let expected = boundary_distance
                        .min(nearest_occupied)
                        .min(SDF_DISTANCE_CAP);
                    assert_eq!(
                        field[sdf_index(x, y, z)],
                        expected,
                        "distance at brick ({x}, {y}, {z})"
                    );
                }
            }
        }
    }

    /// CPU copy of the GPU data: slot words keyed by chunk.
    struct CpuGrid {
        columns: HashMap<(i32, i32), ColumnBits>,
        top: f32,
    }

    impl CpuGrid {
        fn occupied(&self, x: i32, y: i32, z: i32) -> Option<bool> {
            let c = self.columns.get(&(x >> 4, z >> 4))?;
            Some((0..WORLD_HEIGHT).contains(&y) && c.occupied(x & 15, y, z & 15))
        }
    }

    fn sdf_index(x: usize, y: usize, z: usize) -> usize {
        x + SDF_DIM * (z + SDF_DIM * y)
    }

    fn distance_transform_axis(input: &[u32], axis: usize) -> Vec<u32> {
        let mut output = vec![SDF_DISTANCE_CAP; SDF_CELL_COUNT];
        for y in 0..SDF_DIM {
            for z in 0..SDF_DIM {
                for x in 0..SDF_DIM {
                    let position = [x as i32, y as i32, z as i32];
                    let mut best = SDF_DISTANCE_CAP;
                    // The y pass looks upward only (see voxel_sdf.wgsl).
                    let lowest = if axis == 1 { 0 } else { -SDF_RADIUS };
                    for offset in lowest..=SDF_RADIUS {
                        let sample_axis = position[axis] + offset;
                        let source = if (0..SDF_DIM as i32).contains(&sample_axis) {
                            let mut sample = position;
                            sample[axis] = sample_axis;
                            input[sdf_index(
                                sample[0] as usize,
                                sample[1] as usize,
                                sample[2] as usize,
                            )]
                        } else {
                            0
                        };
                        best = best.min((offset.abs() as u32).max(source));
                    }
                    output[sdf_index(x, y, z)] = best;
                }
            }
        }
        output
    }

    /// CPU reference matching the three GPU axis transforms.
    fn reference_distance_field(occupied: &[bool]) -> Vec<u32> {
        assert_eq!(occupied.len(), SDF_CELL_COUNT);
        let initial: Vec<u32> = occupied
            .iter()
            .map(|&is_occupied| u32::from(!is_occupied) * SDF_DISTANCE_CAP)
            .collect();
        let along_x = distance_transform_axis(&initial, 0);
        let along_y = distance_transform_axis(&along_x, 1);
        distance_transform_axis(&along_y, 2)
    }

    /// Cell words as `voxel_sdf.wgsl` builds them (missing chunks: never
    /// skipped, never full).
    fn cells_for_grid(grid: &CpuGrid, origin_brick_xz: [i32; 2]) -> Vec<u32> {
        let mut occupied = vec![false; SDF_CELL_COUNT];
        let mut full = vec![false; SDF_CELL_COUNT];
        for y in 0..SDF_DIM {
            for z in 0..SDF_DIM {
                for x in 0..SDF_DIM {
                    let brick = [
                        origin_brick_xz[0] + x as i32,
                        y as i32,
                        origin_brick_xz[1] + z as i32,
                    ];
                    let (mut any, mut all) = (false, true);
                    for dy in 0..SDF_BRICK_SIZE {
                        for dz in 0..SDF_BRICK_SIZE {
                            for dx in 0..SDF_BRICK_SIZE {
                                match grid.occupied(
                                    brick[0] * SDF_BRICK_SIZE + dx,
                                    brick[1] * SDF_BRICK_SIZE + dy,
                                    brick[2] * SDF_BRICK_SIZE + dz,
                                ) {
                                    Some(true) => any = true,
                                    Some(false) => all = false,
                                    None => (any, all) = (true, false),
                                }
                            }
                        }
                    }
                    occupied[sdf_index(x, y, z)] = any;
                    full[sdf_index(x, y, z)] = all;
                }
            }
        }
        encode_cells(&reference_distance_field(&occupied), &full)
    }

    fn encode_cells(distances: &[u32], full: &[bool]) -> Vec<u32> {
        distances
            .iter()
            .zip(full)
            .map(|(&d, &f)| match (d, f) {
                (0, true) => SDF_FULL_FLAG,
                (0, false) => 0,
                (d, _) => SDF_EMPTY_FLAG | d,
            })
            .collect()
    }

    /// Line-for-line port of `trace_sun_near` in terrain.wgsl (exits count
    /// as lit). `steps` counts outer (brick) and inner (column) iterations.
    fn trace_bricks(
        grid: &CpuGrid,
        pos: [f32; 3],
        normal: [f32; 3],
        sun: [f32; 3],
        max_t: f32,
        cells: Option<(&[u32], [i32; 2])>,
        steps: &mut usize,
    ) -> f32 {
        let origin = [0, 1, 2].map(|i| pos[i] + normal[i] * 0.01);
        let moving = sun.map(|d| d.abs() > 1e-5);
        let positive = sun.map(|d| d > 0.0);
        let inv = [0, 1, 2].map(|i| if moving[i] { 1.0 / sun[i] } else { 1.0 });
        let brick_delta = [0, 1, 2].map(|i| if moving[i] { inv[i].abs() * 4.0 } else { 1e30 });
        let brick_step = positive.map(|p| if p { 1 } else { -1 });
        let column_delta = [0, 2].map(|i| if moving[i] { inv[i].abs() } else { 1e30 });
        let bounds = |brick: [i32; 3]| {
            [0, 1, 2].map(|i| {
                if moving[i] {
                    ((brick[i] + i32::from(positive[i])) as f32 * 4.0 - origin[i]) * inv[i]
                } else {
                    1e30
                }
            })
        };
        let leap_exit = |brick: [i32; 3], radius: i32| -> f32 {
            let mut exit = f32::INFINITY;
            for axis in 0..3 {
                if moving[axis] {
                    let bound = if positive[axis] {
                        (brick[axis] + radius + 1) as f32 * 4.0
                    } else {
                        (brick[axis] - radius) as f32 * 4.0
                    };
                    exit = exit.min((bound - origin[axis]) * inv[axis]);
                }
            }
            exit
        };
        let mut t = 0.0f32;
        let mut brick = origin.map(|v| (v / 4.0).floor() as i32);
        let mut t_brick = bounds(brick);
        for _ in 0..SHADOW_MAX_ITERATIONS {
            *steps += 1;
            if t > max_t {
                return 1.0;
            }
            let y = origin[1] + sun[1] * t;
            if y >= grid.top {
                return 1.0;
            }
            let Some(c) = grid.columns.get(&(brick[0] >> 2, brick[2] >> 2)) else {
                return 1.0;
            };
            let cell = cells.map_or(0, |(words, origin_brick_xz)| {
                let local = [brick[0] - origin_brick_xz[0], brick[2] - origin_brick_xz[1]];
                if (0..SDF_DIM as i32).contains(&brick[1])
                    && (0..SDF_DIM as i32).contains(&local[0])
                    && (0..SDF_DIM as i32).contains(&local[1])
                {
                    words[sdf_index(local[0] as usize, brick[1] as usize, local[1] as usize)]
                } else {
                    0
                }
            });
            if cell & SDF_EMPTY_FLAG != 0 {
                t = t.max(leap_exit(brick, (cell & 0xffff) as i32 - 1));
                brick = [0, 1, 2]
                    .map(|i| ((origin[i] + sun[i] * (t + STEP_EPSILON)) / 4.0).floor() as i32);
                t_brick = bounds(brick);
                continue;
            }
            if cell & SDF_FULL_FLAG != 0 {
                return 0.0;
            }
            let brick_exit = t_brick[0].min(t_brick[1]).min(t_brick[2]);
            let tile =
                c.words[BIT_WORDS + COLUMNS + tile_index((brick[0] & 3) * 4, (brick[2] & 3) * 4)];
            if y < tile as f32 {
                let brick_bottom = brick[1] * 4;
                let mut column = [0, 1].map(|k| {
                    let axis = k * 2;
                    ((origin[axis] + sun[axis] * (t + STEP_EPSILON)).floor() as i32)
                        .clamp(brick[axis] * 4, brick[axis] * 4 + 3)
                });
                let mut t_column = [0, 1].map(|k| {
                    let axis = k * 2;
                    if moving[axis] {
                        (column[k] as f32 + if positive[axis] { 1.0 } else { 0.0 } - origin[axis])
                            * inv[axis]
                    } else {
                        1e30
                    }
                });
                let mut t_in = t;
                for _ in 0..8 {
                    *steps += 1;
                    let t_out = t_column[0].min(t_column[1]).min(brick_exit);
                    let y0 = ((origin[1] + sun[1] * t_in).floor() as i32)
                        .max(brick_bottom)
                        .max(0);
                    let y1 = ((origin[1] + sun[1] * (t_out - 1e-4)).floor() as i32)
                        .min(brick_bottom + 3);
                    if (y0..=y1).any(|y| c.occupied(column[0] & 15, y, column[1] & 15)) {
                        return 0.0;
                    }
                    if t_out >= brick_exit {
                        break;
                    }
                    t_in = t_out;
                    let k = if t_column[0] <= t_column[1] { 0 } else { 1 };
                    t_column[k] += column_delta[k];
                    column[k] += brick_step[k * 2];
                    if column[0] >> 2 != brick[0] || column[1] >> 2 != brick[2] {
                        break;
                    }
                }
            }
            let axis = if t_brick[0] <= t_brick[1] && t_brick[0] <= t_brick[2] {
                0
            } else if t_brick[1] <= t_brick[2] {
                1
            } else {
                2
            };
            t = brick_exit;
            t_brick[axis] += brick_delta[axis];
            brick[axis] += brick_step[axis];
        }
        1.0
    }

    /// Line-for-line port of `trace_reflection` in water.wgsl: the first hit
    /// as (t, entry face normal).
    fn reflect_bricks(
        grid: &CpuGrid,
        origin: [f32; 3],
        dir: [f32; 3],
        max_t: f32,
        cells: Option<(&[u32], [i32; 2])>,
    ) -> Option<(f32, [f32; 3])> {
        let moving = dir.map(|d| d.abs() > 1e-5);
        let positive = dir.map(|d| d > 0.0);
        let inv = [0, 1, 2].map(|i| if moving[i] { 1.0 / dir[i] } else { 1.0 });
        let brick_delta = [0, 1, 2].map(|i| if moving[i] { inv[i].abs() * 4.0 } else { 1e30 });
        let brick_step = positive.map(|p| if p { 1 } else { -1 });
        let column_delta = [0, 2].map(|i| if moving[i] { inv[i].abs() } else { 1e30 });
        let bounds = |brick: [i32; 3]| {
            [0, 1, 2].map(|i| {
                if moving[i] {
                    ((brick[i] + i32::from(positive[i])) as f32 * 4.0 - origin[i]) * inv[i]
                } else {
                    1e30
                }
            })
        };
        let leap_exit = |brick: [i32; 3], radius: i32| -> (f32, [f32; 3]) {
            let mut exit = (1e30f32, [0.0f32; 3]);
            for axis in 0..3 {
                if moving[axis] {
                    let bound = if positive[axis] {
                        (brick[axis] + radius + 1) as f32 * 4.0
                    } else {
                        (brick[axis] - radius) as f32 * 4.0
                    };
                    let hit = (bound - origin[axis]) * inv[axis];
                    if hit < exit.0 {
                        let mut normal = [0.0; 3];
                        normal[axis] = -brick_step[axis] as f32;
                        exit = (hit, normal);
                    }
                }
            }
            exit
        };
        let mut t = 0.0f32;
        let mut brick = origin.map(|v| (v / 4.0).floor() as i32);
        let mut t_brick = bounds(brick);
        let mut entry_normal = [0.0, -1.0, 0.0];
        for _ in 0..SHADOW_MAX_ITERATIONS {
            let y = origin[1] + dir[1] * t;
            if y >= grid.top || t > max_t {
                return None;
            }
            let c = grid.columns.get(&(brick[0] >> 2, brick[2] >> 2))?;
            let cell = cells.map_or(0, |(words, origin_brick_xz)| {
                let local = [brick[0] - origin_brick_xz[0], brick[2] - origin_brick_xz[1]];
                if (0..SDF_DIM as i32).contains(&brick[1])
                    && (0..SDF_DIM as i32).contains(&local[0])
                    && (0..SDF_DIM as i32).contains(&local[1])
                {
                    words[sdf_index(local[0] as usize, brick[1] as usize, local[1] as usize)]
                } else {
                    0
                }
            });
            if cell & SDF_EMPTY_FLAG != 0 {
                let exit = leap_exit(brick, (cell & 0xffff) as i32 - 1);
                t = t.max(exit.0);
                entry_normal = exit.1;
                brick = [0, 1, 2]
                    .map(|i| ((origin[i] + dir[i] * (t + STEP_EPSILON)) / 4.0).floor() as i32);
                t_brick = bounds(brick);
                continue;
            }
            if cell & SDF_FULL_FLAG != 0 {
                return Some((t, entry_normal));
            }
            let brick_exit = t_brick[0].min(t_brick[1]).min(t_brick[2]);
            let tile =
                c.words[BIT_WORDS + COLUMNS + tile_index((brick[0] & 3) * 4, (brick[2] & 3) * 4)];
            if y < tile as f32 {
                let brick_bottom = brick[1] * 4;
                let mut column = [0, 1].map(|k| {
                    let axis = k * 2;
                    ((origin[axis] + dir[axis] * (t + STEP_EPSILON)).floor() as i32)
                        .clamp(brick[axis] * 4, brick[axis] * 4 + 3)
                });
                let mut t_column = [0, 1].map(|k| {
                    let axis = k * 2;
                    if moving[axis] {
                        (column[k] as f32 + if positive[axis] { 1.0 } else { 0.0 } - origin[axis])
                            * inv[axis]
                    } else {
                        1e30
                    }
                });
                let mut t_in = t;
                let mut column_normal = entry_normal;
                for _ in 0..8 {
                    let t_out = t_column[0].min(t_column[1]).min(brick_exit);
                    let y0 = ((origin[1] + dir[1] * t_in).floor() as i32)
                        .max(brick_bottom)
                        .max(0);
                    let y1 = ((origin[1] + dir[1] * (t_out - 1e-4)).floor() as i32)
                        .min(brick_bottom + 3);
                    if let Some(hit_y) =
                        (y0..=y1).find(|&y| c.occupied(column[0] & 15, y, column[1] & 15))
                    {
                        return Some(if hit_y == y0 && column_normal[1].abs() < 0.5 {
                            (t_in, column_normal)
                        } else {
                            ((hit_y as f32 - origin[1]) * inv[1], [0.0, -1.0, 0.0])
                        });
                    }
                    if t_out >= brick_exit {
                        break;
                    }
                    t_in = t_out;
                    let k = if t_column[0] <= t_column[1] { 0 } else { 1 };
                    t_column[k] += column_delta[k];
                    column[k] += brick_step[k * 2];
                    column_normal = [0.0; 3];
                    column_normal[k * 2] = -brick_step[k * 2] as f32;
                    if column[0] >> 2 != brick[0] || column[1] >> 2 != brick[2] {
                        break;
                    }
                }
            }
            let axis = if t_brick[0] <= t_brick[1] && t_brick[0] <= t_brick[2] {
                0
            } else if t_brick[1] <= t_brick[2] {
                1
            } else {
                2
            };
            t = brick_exit;
            t_brick[axis] += brick_delta[axis];
            brick[axis] += brick_step[axis];
            entry_normal = [0.0; 3];
            entry_normal[axis] = -brick_step[axis] as f32;
        }
        None
    }

    /// Ground truth for reflections: cell DDA to the first filled cell, as
    /// (cell, entry face normal).
    fn reflect_cells(
        grid: &CpuGrid,
        origin: [f32; 3],
        dir: [f32; 3],
    ) -> Option<([i32; 3], [f32; 3])> {
        let mut cell = origin.map(|v| v.floor() as i32);
        let step = dir.map(|d| if d > 0.0 { 1 } else { -1 });
        let delta = dir.map(|d| {
            if d.abs() > 1e-5 {
                (1.0 / d).abs()
            } else {
                f32::INFINITY
            }
        });
        let mut t_max = [0, 1, 2].map(|i| {
            if dir[i].abs() <= 1e-5 {
                f32::INFINITY
            } else {
                (cell[i] as f32 + if dir[i] > 0.0 { 1.0 } else { 0.0 } - origin[i]) / dir[i]
            }
        });
        let mut normal = [0.0, -1.0, 0.0];
        loop {
            if cell[1] as f32 >= grid.top {
                return None;
            }
            match grid.occupied(cell[0], cell[1], cell[2]) {
                None => return None,
                Some(true) => return Some((cell, normal)),
                Some(false) => {}
            }
            let axis = if t_max[0] < t_max[1] && t_max[0] < t_max[2] {
                0
            } else if t_max[1] < t_max[2] {
                1
            } else {
                2
            };
            cell[axis] += step[axis];
            t_max[axis] += delta[axis];
            normal = [0.0; 3];
            normal[axis] = -step[axis] as f32;
        }
    }

    #[test]
    fn reflection_tracer_finds_the_first_hit_like_a_cell_ray_march() {
        let generator = crate::world::ChunkGenerator::new(2026);
        let mut columns = HashMap::new();
        for cx in -3..3 {
            for cz in -3..3 {
                let mut chunk = generator.generate_chunk(cx, cz);
                chunk.rebuild_metadata();
                columns.insert((cx, cz), column_bits(&chunk));
            }
        }
        let top = columns.values().map(|c| c.max_y).max().unwrap() as f32;
        let grid = CpuGrid { columns, top };
        let origin_brick_xz = [-32, -32];
        let cells = cells_for_grid(&grid, origin_brick_xz);
        let mut rng = 0x9e37_79b9u32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng as f32 / u32::MAX as f32
        };
        let (mut total, mut hits, mut mismatches) = (0, 0, 0);
        while total < 6000 {
            let origin = [
                next() * 64.0 - 32.0,
                next() * (top - 2.0) + 1.0,
                next() * 64.0 - 32.0,
            ];
            if grid.occupied(
                origin[0].floor() as i32,
                origin[1].floor() as i32,
                origin[2].floor() as i32,
            ) != Some(false)
            {
                continue;
            }
            let raw = [next() * 2.0 - 1.0, next() * 0.95 + 0.05, next() * 2.0 - 1.0];
            let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
            let dir = raw.map(|v| v / len);
            total += 1;
            let truth = reflect_cells(&grid, origin, dir);
            hits += usize::from(truth.is_some());
            for field in [None, Some((cells.as_slice(), origin_brick_xz))] {
                let fast = reflect_bricks(&grid, origin, dir, 1e9, field).map(|(t, normal)| {
                    // Nudge into the cell behind the entered face.
                    let p = [0, 1, 2].map(|i| origin[i] + dir[i] * t - normal[i] * 1e-3);
                    (p.map(|v| v.floor() as i32), normal)
                });
                mismatches += usize::from(fast != truth);
            }
        }
        println!(
            "{total} reflection rays, {hits} hits, {mismatches} mismatches over both variants"
        );
        assert!(hits > 1000, "too few hits: {hits} of {total}");
        assert!(
            mismatches * 1000 <= total * 2,
            "{mismatches} of {} traces disagree",
            total * 2
        );
    }

    /// Line-for-line port of `trace_far` in shadow_mask.wgsl (with the
    /// chunk and tile skips optional, to check they never change a result).
    fn trace_far_cpu(
        far: &HashMap<(i32, i32), [u32; FAR_HEIGHTS_PER_SLOT]>,
        origin: [f32; 3],
        sun: [f32; 3],
        max_t: f32,
        skip_first: bool,
        skips: bool,
    ) -> f32 {
        let top = far
            .values()
            .flat_map(|h| h[..16].iter().copied())
            .max()
            .unwrap_or(0) as f32;
        let moving = [0, 2].map(|i| sun[i].abs() > 1e-5);
        let positive = [0, 2].map(|i| sun[i] > 0.0);
        let inv = [0, 1].map(|k| if moving[k] { 1.0 / sun[k * 2] } else { 1.0 });
        let step = positive.map(|p| if p { 1 } else { -1 });
        let delta = [0, 1].map(|k| if moving[k] { inv[k].abs() } else { 1e30 });
        let offset = positive.map(i32::from);
        let seed = |t: f32| {
            let column = [0, 1].map(|k| (origin[k * 2] + sun[k * 2] * t).floor() as i32);
            let t_column = [0, 1].map(|k| {
                if moving[k] {
                    ((column[k] + offset[k]) as f32 - origin[k * 2]) * inv[k]
                } else {
                    1e30
                }
            });
            (column, t_column)
        };
        let exit = |cell: [i32; 2], size: f32| {
            let exits = [0, 1].map(|k| {
                if moving[k] {
                    ((cell[k] + offset[k]) as f32 * size - origin[k * 2]) * inv[k]
                } else {
                    1e30
                }
            });
            exits[0].min(exits[1])
        };
        let mut t = 0.0f32;
        let (mut column, mut t_column) = seed(0.0);
        let mut skip = skip_first;
        for _ in 0..FAR_MAX_STEPS {
            let y = origin[1] + sun[1] * t;
            if y >= top || t > max_t {
                return 1.0;
            }
            let chunk = [column[0] >> 4, column[1] >> 4];
            let Some(heights) = far.get(&(chunk[0], chunk[1])) else {
                return 1.0;
            };
            let chunk_max = heights[..16].iter().copied().max().unwrap_or(0) as f32;
            if skips && !skip && y >= chunk_max {
                t = exit(chunk, 16.0);
                (column, t_column) = seed(t + 1e-3);
                continue;
            }
            let local = [column[0] & 15, column[1] & 15];
            if !skip {
                let tile = [column[0] >> 2, column[1] >> 2];
                if skips && y >= heights[((local[1] >> 2) * 4 + (local[0] >> 2)) as usize] as f32 {
                    t = exit(tile, 4.0);
                    (column, t_column) = seed(t + 1e-3);
                    continue;
                }
                let index = (local[1] * 16 + local[0]) as usize;
                let height = (heights[16 + index / 4] >> ((index % 4) * 8)) & 0xff;
                if y < height as f32 {
                    return 0.0;
                }
            }
            skip = false;
            let k = if t_column[0] <= t_column[1] { 0 } else { 1 };
            t = t_column[k];
            t_column[k] += delta[k];
            column[k] += step[k];
        }
        1.0
    }

    #[test]
    fn far_height_field_shadows_agree_with_exact_rays() {
        let generator = crate::world::ChunkGenerator::new(2026);
        let mut columns = HashMap::new();
        let mut far = HashMap::new();
        for cx in -4..4 {
            for cz in -4..4 {
                let mut chunk = generator.generate_chunk(cx, cz);
                chunk.rebuild_metadata();
                columns.insert((cx, cz), column_bits(&chunk));
                far.insert((cx, cz), far_column_heights(&chunk));
            }
        }
        // The far heights are the column tops of the exact data.
        for (&(cx, cz), heights) in &far {
            let c = &columns[&(cx, cz)];
            for (brick, &height) in heights[..16].iter().enumerate() {
                let (bx, bz) = ((brick % 4) as i32, (brick / 4) as i32);
                let expected = (0..16)
                    .map(|i| {
                        c.words[BIT_WORDS + column_index(bx * 4 + i % 4, bz * 4 + i / 4)]
                            & COLUMN_HEIGHT_MASK
                    })
                    .max()
                    .unwrap();
                assert_eq!(height, expected, "chunk ({cx}, {cz}) brick column {brick}");
            }
            for column in 0..COLUMNS {
                let packed = (heights[16 + column / 4] >> ((column % 4) * 8)) & 0xff;
                let exact = c.words[BIT_WORDS + column] & COLUMN_HEIGHT_MASK;
                assert_eq!(packed, exact.min(255), "chunk ({cx}, {cz}) column {column}");
            }
        }
        let top = columns.values().map(|c| c.max_y).max().unwrap() as f32;
        let grid = CpuGrid { columns, top };
        let mut rng = 0x2545_f491u32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng as f32 / u32::MAX as f32
        };
        let (mut total, mut agree, mut skip_mismatches, mut false_shadow) = (0, 0, 0, 0);
        for sun_angle in [0.5f32, 0.9, 1.3, 2.0] {
            let len = (0.35f32 * 0.35 + 1.0).sqrt();
            let sun = [0.35 / len, sun_angle.sin() / len, sun_angle.cos() / len];
            for _ in 0..3000 {
                let (x, z) = ((next() * 96.0 - 48.0) as i32, (next() * 96.0 - 48.0) as i32);
                // The top face of the column: what far pixels mostly show.
                let Some(y) = (0..grid.top as i32)
                    .rev()
                    .find(|&y| grid.occupied(x, y, z) == Some(true))
                else {
                    continue;
                };
                let pos = [
                    x as f32 + next() * 0.98 + 0.01,
                    y as f32 + 1.0,
                    z as f32 + next() * 0.98 + 0.01,
                ];
                let normal = [0.0, 1.0, 0.0];
                let truth = trace_cells(&grid, pos, normal, sun, &mut 0);
                let origin = [pos[0], pos[1] + 0.01, pos[2]];
                let coarse = trace_far_cpu(&far, origin, sun, 1e9, true, true);
                let unskipped = trace_far_cpu(&far, origin, sun, 1e9, true, false);
                total += 1;
                agree += usize::from(coarse == truth);
                false_shadow += usize::from(coarse < truth);
                skip_mismatches += usize::from(coarse != unskipped);
            }
        }
        println!(
            "{total} far rays: {agree} agree with exact rays ({false_shadow} false shadows), \
             {skip_mismatches} skip mismatches"
        );
        assert_eq!(
            skip_mismatches, 0,
            "the chunk and tile skips must not change any result"
        );
        assert!(
            agree * 100 >= total * 95,
            "far shadows agree on only {agree} of {total} rays"
        );
    }

    /// Plain 3-D DDA over every cell: the ground truth.
    fn trace_cells(
        grid: &CpuGrid,
        pos: [f32; 3],
        normal: [f32; 3],
        sun: [f32; 3],
        steps: &mut usize,
    ) -> f32 {
        let origin = [0, 1, 2].map(|i| pos[i] + normal[i] * 0.01);
        let mut cell = origin.map(|v| v.floor() as i32);
        let step = sun.map(|d| if d > 0.0 { 1 } else { -1 });
        let delta = sun.map(|d| {
            if d.abs() > 1e-5 {
                (1.0 / d).abs()
            } else {
                f32::INFINITY
            }
        });
        let mut t_max = [0, 1, 2].map(|i| {
            if sun[i].abs() <= 1e-5 {
                f32::INFINITY
            } else {
                (cell[i] as f32 + if sun[i] > 0.0 { 1.0 } else { 0.0 } - origin[i]) / sun[i]
            }
        });
        loop {
            *steps += 1;
            if cell[1] as f32 >= grid.top {
                return 1.0;
            }
            match grid.occupied(cell[0], cell[1], cell[2]) {
                None => return 1.0,
                Some(true) => return 0.0,
                Some(false) => {}
            }
            let axis = if t_max[0] < t_max[1] && t_max[0] < t_max[2] {
                0
            } else if t_max[1] < t_max[2] {
                1
            } else {
                2
            };
            cell[axis] += step[axis];
            t_max[axis] += delta[axis];
        }
    }

    #[test]
    fn brick_tracer_matches_cell_by_cell_ray_march() {
        let generator = crate::world::ChunkGenerator::new(2026);
        let mut columns = HashMap::new();
        for cx in -3..3 {
            for cz in -3..3 {
                let mut chunk = generator.generate_chunk(cx, cz);
                chunk.rebuild_metadata();
                columns.insert((cx, cz), column_bits(&chunk));
            }
        }
        let top = columns.values().map(|c| c.max_y).max().unwrap() as f32;
        let grid = CpuGrid { columns, top };
        let origin_brick_xz = [-32, -32];
        let sdf = cells_for_grid(&grid, origin_brick_xz);
        let normals = [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let mut rng = 0x1234_5678u32;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng as f32 / u32::MAX as f32
        };
        let (mut total, mut mismatches, mut shadowed) = (0, 0, 0);
        let (mut cell_steps, mut column_steps, mut sdf_steps) = (0usize, 0usize, 0usize);
        for sun_angle in [0.35f32, 0.7, 1.1, 1.57, 2.3] {
            let len = (0.35f32 * 0.35 + 1.0).sqrt();
            let sun = [0.35 / len, sun_angle.sin() / len, sun_angle.cos() / len];
            for _ in 0..4000 {
                // A random open face of a random block near the middle.
                let (x, z) = ((next() * 64.0 - 32.0) as i32, (next() * 64.0 - 32.0) as i32);
                let normal = normals[(next() * 5.0) as usize % 5];
                // Every open face of this column in this direction.
                let faces: Vec<i32> = (1..grid.top as i32)
                    .filter(|&y| {
                        grid.occupied(x, y, z) == Some(true)
                            && grid.occupied(
                                x + normal[0] as i32,
                                y + normal[1] as i32,
                                z + normal[2] as i32,
                            ) == Some(false)
                    })
                    .collect();
                if faces.is_empty() {
                    continue;
                }
                let y = faces[(next() * faces.len() as f32) as usize % faces.len()];
                if normal[0] * sun[0] + normal[1] * sun[1] + normal[2] * sun[2] <= 0.0 {
                    continue;
                }
                // A point on that face.
                let (u, v) = (next() * 0.98 + 0.01, next() * 0.98 + 0.01);
                let pos = match normal {
                    [0.0, 1.0, 0.0] => [x as f32 + u, y as f32 + 1.0, z as f32 + v],
                    [1.0, _, _] => [x as f32 + 1.0, y as f32 + u, z as f32 + v],
                    [-1.0, _, _] => [x as f32, y as f32 + u, z as f32 + v],
                    [_, _, 1.0] => [x as f32 + u, y as f32 + v, z as f32 + 1.0],
                    _ => [x as f32 + u, y as f32 + v, z as f32],
                };
                let truth = trace_cells(&grid, pos, normal, sun, &mut cell_steps);
                let fast = trace_bricks(&grid, pos, normal, sun, 1e9, None, &mut column_steps);
                let fast_sdf = trace_bricks(
                    &grid,
                    pos,
                    normal,
                    sun,
                    1e9,
                    Some((&sdf, origin_brick_xz)),
                    &mut sdf_steps,
                );
                total += 1;
                shadowed += usize::from(truth == 0.0);
                mismatches += usize::from(truth != fast || truth != fast_sdf);
            }
        }
        assert!(
            total > 2000 && shadowed > 200,
            "too few samples: {total}, {shadowed} shadowed"
        );
        println!(
            "{total} rays, {shadowed} shadowed, {mismatches} mismatches; \
             average steps: cell DDA {:.1}, brick tracer without cells {:.1}, with cells {:.1}",
            cell_steps as f32 / total as f32,
            column_steps as f32 / total as f32,
            sdf_steps as f32 / total as f32
        );
        assert!(
            sdf_steps * 3 < cell_steps,
            "the brick tracer should take far fewer steps"
        );
        assert!(
            mismatches * 1000 <= total,
            "{mismatches} of {total} rays disagree with the reference"
        );
    }

    #[test]
    fn sdf_skips_long_empty_corridors_with_fewer_steps() {
        let mut columns = HashMap::new();
        for cx in -8..8 {
            for cz in -8..8 {
                let mut chunk = Chunk::new(cx, cz);
                if cx == 0 && cz == 0 {
                    chunk.set_block_raw(8, 200, 8, BlockType::Stone);
                }
                chunk.rebuild_metadata();
                columns.insert((cx, cz), column_bits(&chunk));
            }
        }
        let grid = CpuGrid {
            columns,
            top: 201.0,
        };
        let origin_brick_xz = [-32, -32];
        let sdf = cells_for_grid(&grid, origin_brick_xz);
        let position = [1.5, 100.5, 8.5];
        let normal = [0.0; 3];
        let sun = [1.0, 0.0, 0.0];
        let mut reference_steps = 0;
        let mut sdf_steps = 0;
        let reference = trace_bricks(
            &grid,
            position,
            normal,
            sun,
            1e9,
            None,
            &mut reference_steps,
        );
        let accelerated = trace_bricks(
            &grid,
            position,
            normal,
            sun,
            1e9,
            Some((&sdf, origin_brick_xz)),
            &mut sdf_steps,
        );

        assert_eq!(accelerated, reference);
        assert!(
            sdf_steps < reference_steps,
            "SDF steps {sdf_steps} should be below {reference_steps}"
        );
    }

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn gpu_distance_field_matches_cpu_reference() {
        use std::time::Duration;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("explicit GPU test requires a Vulkan adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            ..Default::default()
        }))
        .unwrap();

        let mut chunk = Chunk::new(0, 0);
        chunk.set_block_raw(2, 30, 3, BlockType::Stone);
        chunk.set_block_raw(15, 90, 15, BlockType::Leaves);
        // One completely filled brick (blocks 4..8, 32..36, 4..8).
        for x in 4..8 {
            for y in 32..36 {
                for z in 4..8 {
                    chunk.set_block_raw(x, y, z, BlockType::Stone);
                }
            }
        }
        chunk.rebuild_metadata();
        let columns = column_bits(&chunk);
        let mut grid = ShadowGrid::new(&device);
        grid.header.params[0] = 1.0;
        grid.header.slots[ShadowGrid::slot_index(0, 0)] = [0, 0, columns.max_y, 0];
        grid.sdf_origin_brick_xz = [-32, -32];
        grid.sdf_dirty_urgent = true;
        queue.write_buffer(&grid.header_buffer, 0, bytemuck::bytes_of(&*grid.header));
        queue.write_buffer(
            &grid.bits,
            (ShadowGrid::slot_index(0, 0) * WORDS_PER_SLOT * 4) as u64,
            bytemuck::cast_slice(&columns.words),
        );

        let mut occupied = vec![false; SDF_CELL_COUNT];
        for y in 0..SDF_DIM {
            for z in 0..SDF_DIM {
                for x in 0..SDF_DIM {
                    let brick_x = -32 + x as i32;
                    let brick_z = -32 + z as i32;
                    let is_unknown_chunk = (brick_x >> 2) != 0 || (brick_z >> 2) != 0;
                    let is_occupied = if is_unknown_chunk {
                        true
                    } else {
                        let mut occupied_brick = false;
                        'cells: for dy in 0..SDF_BRICK_SIZE {
                            for dz in 0..SDF_BRICK_SIZE {
                                for dx in 0..SDF_BRICK_SIZE {
                                    let local_x = ((brick_x * SDF_BRICK_SIZE + dx) & 15) as i32;
                                    let local_z = ((brick_z * SDF_BRICK_SIZE + dz) & 15) as i32;
                                    if columns.occupied(
                                        local_x,
                                        y as i32 * SDF_BRICK_SIZE + dy,
                                        local_z,
                                    ) {
                                        occupied_brick = true;
                                        break 'cells;
                                    }
                                }
                            }
                        }
                        occupied_brick
                    };
                    occupied[sdf_index(x, y, z)] = is_occupied;
                }
            }
        }
        let mut full = vec![false; SDF_CELL_COUNT];
        full[sdf_index(32 + 1, 8, 32 + 1)] = true;
        let expected = encode_cells(&reference_distance_field(&occupied), &full);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voxel SDF Readback"),
            size: (SDF_CELL_COUNT * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Voxel SDF GPU Reference Test"),
        });
        grid.encode_distance_field(&queue, &mut encoder);
        encoder.copy_buffer_to_buffer(
            &grid.bits,
            (SDF_DISTANCE_OFFSET * 4) as u64,
            &readback,
            0,
            (SDF_CELL_COUNT * 4) as u64,
        );
        queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(30)),
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        let actual: Vec<u32> = mapped
            .chunks_exact(4)
            .map(|bytes| u32::from_ne_bytes(bytes.try_into().unwrap()))
            .collect();
        drop(mapped);
        readback.unmap();
        assert_eq!(actual, expected);
    }
}
