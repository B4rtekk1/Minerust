//! World-space sky light.
//!
//! Every non-opaque cell gets a sky light level in `0..=15` that depends only
//! on the world around it, never on where the camera is:
//!
//! 1. **Sky columns**: light falls straight down from the open sky at full
//!    strength until it hits an opaque block. Foliage dims it on the way
//!    (forest floors are shaded) and water dims it with depth.
//! 2. **Spreading**: light then flows sideways and around corners, losing a
//!    fixed amount per block, so overhangs, cave mouths and tunnels fade
//!    gradually into darkness.
//!
//! Light is solved per mesh job over a region padded by [`LIGHT_PAD`] blocks
//! around the subchunk, so faces near the subchunk's edges see the light
//! coming from their neighbours. Light from further than `LIGHT_PAD` blocks
//! away is ignored; with a falloff of [`SPREAD_COST`] per block it would have
//! decayed to (almost) nothing anyway.

use crate::constants::{CHUNK_SIZE, SUBCHUNK_HEIGHT};
use crate::core::block::BlockType;
use std::sync::OnceLock;

/// Blocks of context around the subchunk used to solve its light.
pub const LIGHT_PAD: i32 = 8;
/// Region side along X and Z.
pub const LIGHT_SIZE: usize = (CHUNK_SIZE + LIGHT_PAD * 2) as usize;
/// Region height.
pub const LIGHT_HEIGHT: usize = (SUBCHUNK_HEIGHT + LIGHT_PAD * 2) as usize;
pub const LIGHT_LEN: usize = LIGHT_SIZE * LIGHT_HEIGHT * LIGHT_SIZE;
pub const MAX_SKY_LIGHT: u8 = 15;
/// Light lost per block when spreading through air.
pub const SPREAD_COST: u8 = 2;
/// Light lost per block when block light spreads through the world.
pub const BLOCK_SPREAD_COST: u8 = 2;
const BLOCK_LIGHT_RADIUS: usize = (MAX_SKY_LIGHT as usize / BLOCK_SPREAD_COST as usize) + 1;

/// How a cell transports light.
pub const MEDIUM_OPAQUE: u8 = 0;
pub const MEDIUM_AIR: u8 = 1;
pub const MEDIUM_FOLIAGE: u8 = 2;
pub const MEDIUM_WATER: u8 = 3;

pub fn medium(block: BlockType) -> u8 {
    // The block registry is immutable once initialised, so the per-block
    // properties can be baked into flat tables. Meshing asks for these for
    // every cell of a 32³ region, where they dominate the snapshot pass.
    static MEDIUM_TABLE: OnceLock<[u8; 256]> = OnceLock::new();
    let table = MEDIUM_TABLE.get_or_init(|| {
        let mut table = [MEDIUM_AIR; 256];
        for (id, slot) in table.iter_mut().enumerate() {
            *slot = medium_uncached(BlockType::from_u8(id as u8));
        }
        table
    });
    table[block.id() as usize]
}

/// [`medium`] without the cached table; used to build that table.
fn medium_uncached(block: BlockType) -> u8 {
    match block {
        BlockType::Leaves | BlockType::CherryLeaves | BlockType::Ice => MEDIUM_FOLIAGE,
        b if b.is_water() => MEDIUM_WATER,
        b if b.is_solid_opaque() => MEDIUM_OPAQUE,
        _ => MEDIUM_AIR,
    }
}

/// Index of region cell `(x, y, z)` (all region-local, `0..LIGHT_SIZE` etc.).
#[inline]
pub fn light_index(x: usize, y: usize, z: usize) -> usize {
    (x * LIGHT_HEIGHT + y) * LIGHT_SIZE + z
}

/// Reusable buffers for [`solve`] and [`solve_block`].
///
/// Both solvers fill region-sized arrays plus a work queue. Mesh workers own
/// one of these and reuse it across subchunks, which removes several
/// allocations (and their zeroing) from every mesh job.
#[derive(Debug)]
pub struct LightScratch {
    /// Sky light result, one entry per region cell (see [`light_index`]).
    pub sky: Vec<u8>,
    /// Block light result, one entry per region cell.
    pub block: Vec<[u8; 3]>,
    queue: Vec<u32>,
    /// Per-source-face light field, reset through `face_touched`.
    face_light: Vec<[u8; 3]>,
    face_queue: Vec<(usize, [u8; 3])>,
    face_touched: Vec<(usize, usize)>,
}

impl Default for LightScratch {
    fn default() -> Self {
        Self {
            sky: vec![0; LIGHT_LEN],
            block: vec![[0; 3]; LIGHT_LEN],
            queue: Vec::new(),
            face_light: vec![[0; 3]; BLOCK_LOCAL_LEN],
            face_queue: Vec::new(),
            face_touched: Vec::new(),
        }
    }
}

impl LightScratch {
    /// Creates scratch buffers sized for one light region.
    pub fn new() -> Self {
        Self::default()
    }

    /// Solves sky light into [`Self::sky`].
    ///
    /// - `media`: [`medium`] of every cell, indexed by [`light_index`].
    /// - `sky_height`: per column (`x * LIGHT_SIZE + z`), the highest opaque
    ///   block in the whole world column (world Y), or `-1` if none.
    /// - `region_bottom`: world Y of region row `y = 0`.
    pub fn solve_sky(&mut self, media: &[u8], sky_height: &[i16], region_bottom: i32) {
        debug_assert_eq!(media.len(), LIGHT_LEN);
        self.sky.fill(0);
        self.queue.clear();
        let top = LIGHT_HEIGHT as i32 - 1;

        // 1. Sky columns.
        for x in 0..LIGHT_SIZE {
            for z in 0..LIGHT_SIZE {
                let highest = sky_height[x * LIGHT_SIZE + z] as i32;
                let mut level = if region_bottom + top > highest {
                    MAX_SKY_LIGHT
                } else {
                    0
                };
                let mut water_depth = 0u8;
                for y in (0..LIGHT_HEIGHT).rev() {
                    if level == 0 {
                        break;
                    }
                    let i = light_index(x, y, z);
                    match media[i] {
                        MEDIUM_OPAQUE => break,
                        MEDIUM_FOLIAGE => level = level.saturating_sub(2),
                        MEDIUM_WATER => {
                            water_depth += 1;
                            if water_depth % 2 == 0 {
                                level = level.saturating_sub(1);
                            }
                        }
                        _ => {}
                    }
                    self.sky[i] = level;
                }
            }
        }

        // 2. Spread. Only cells that can still brighten a neighbour start in
        // the queue, so open terrain (all cells already at full light) is
        // cheap.
        for x in 0..LIGHT_SIZE {
            for y in 0..LIGHT_HEIGHT {
                for z in 0..LIGHT_SIZE {
                    let i = light_index(x, y, z);
                    let level = self.sky[i];
                    if level <= SPREAD_COST {
                        continue;
                    }
                    let can_spread = neighbours(x, y, z)
                        .any(|n| media[n] != MEDIUM_OPAQUE && self.sky[n] + cost(media[n]) < level);
                    if can_spread {
                        self.queue.push(i as u32);
                    }
                }
            }
        }
        let mut head = 0;
        while head < self.queue.len() {
            let i = self.queue[head] as usize;
            head += 1;
            let level = self.sky[i];
            let (x, y, z) = position(i);
            for n in neighbours(x, y, z) {
                let medium = media[n];
                if medium == MEDIUM_OPAQUE {
                    continue;
                }
                let next = level.saturating_sub(cost(medium));
                if next > self.sky[n] {
                    self.sky[n] = next;
                    if next > SPREAD_COST {
                        self.queue.push(n as u32);
                    }
                }
            }
        }
    }

    /// Solves block light into [`Self::block`].
    ///
    /// Opaque source cells emit through each exposed face, and each emission
    /// is restricted to the half-space in front of that face. Light cannot
    /// enter or pass through other opaque cells.
    pub fn solve_block_light(&mut self, media: &[u8], sources: &[[u8; 3]]) {
        debug_assert_eq!(media.len(), LIGHT_LEN);
        debug_assert_eq!(sources.len(), LIGHT_LEN);
        self.block.fill([0; 3]);
        for (index, &source) in sources.iter().enumerate() {
            self.block[index] = std::array::from_fn(|channel| source[channel].min(MAX_SKY_LIGHT));
        }

        let directions = [
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ];
        for (index, &source) in sources.iter().enumerate() {
            if source == [0; 3] {
                continue;
            }
            let source_position = position(index);
            for direction in directions {
                spread_block_face(
                    media,
                    &mut self.block,
                    &mut self.face_light,
                    &mut self.face_queue,
                    &mut self.face_touched,
                    source_position,
                    direction,
                    source.map(|level| level.min(MAX_SKY_LIGHT)),
                );
            }
        }
    }
}

/// Solves sky light for one region.
///
/// Convenience wrapper around [`LightScratch::solve_sky`] for callers that do
/// not keep reusable scratch buffers.
pub fn solve(media: &[u8], sky_height: &[i16], region_bottom: i32) -> Vec<u8> {
    let mut scratch = LightScratch::new();
    scratch.solve_sky(media, sky_height, region_bottom);
    scratch.sky
}

/// Solves block light from emitted levels over one padded region.
///
/// Convenience wrapper around [`LightScratch::solve_block_light`].
pub fn solve_block(media: &[u8], sources: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let mut scratch = LightScratch::new();
    scratch.solve_block_light(media, sources);
    scratch.block
}

const BLOCK_LOCAL_SIDE: usize = BLOCK_LIGHT_RADIUS * 2 + 1;
const BLOCK_LOCAL_LEN: usize = BLOCK_LOCAL_SIDE * BLOCK_LOCAL_SIDE * BLOCK_LOCAL_SIDE;

fn spread_block_face(
    media: &[u8],
    light: &mut [[u8; 3]],
    face_light: &mut [[u8; 3]],
    queue: &mut Vec<(usize, [u8; 3])>,
    touched: &mut Vec<(usize, usize)>,
    source: (usize, usize, usize),
    direction: (i32, i32, i32),
    source_level: [u8; 3],
) {
    let Some((start_x, start_y, start_z)) = offset_position(source, direction) else {
        return;
    };
    let start = light_index(start_x, start_y, start_z);
    if media[start] == MEDIUM_OPAQUE {
        return;
    }

    let first_level = source_level.map(|level| level.saturating_sub(BLOCK_SPREAD_COST));
    if first_level == [0; 3] {
        return;
    }

    // `face_light` is left zeroed by every call (see the reset below), so no
    // per-face clearing is needed.
    let start_local = block_local_index((start_x, start_y, start_z), source, BLOCK_LOCAL_SIDE);
    face_light[start_local] = first_level;
    touched.push((start, start_local));
    if first_level.iter().any(|&level| level > BLOCK_SPREAD_COST) {
        queue.push((start, first_level));
    }

    let mut head = 0;
    while head < queue.len() {
        let (index, levels) = queue[head];
        head += 1;
        if levels.iter().all(|&level| level <= BLOCK_SPREAD_COST) {
            continue;
        }
        let next = levels.map(|level| level.saturating_sub(BLOCK_SPREAD_COST));
        let (x, y, z) = position(index);
        for neighbour in neighbours(x, y, z) {
            let neighbour_position = position(neighbour);
            if !in_face_half_space(neighbour_position, source, direction)
                || !within_block_radius(neighbour_position, source)
                || media[neighbour] == MEDIUM_OPAQUE
            {
                continue;
            }

            let local = block_local_index(neighbour_position, source, BLOCK_LOCAL_SIDE);
            if (0..3).any(|channel| next[channel] > face_light[local][channel]) {
                if face_light[local] == [0; 3] {
                    touched.push((neighbour, local));
                }
                for channel in 0..3 {
                    face_light[local][channel] = face_light[local][channel].max(next[channel]);
                }
                if next.iter().any(|&level| level > BLOCK_SPREAD_COST) {
                    queue.push((neighbour, next));
                }
            }
        }
    }

    for &(index, local) in touched.iter() {
        for channel in 0..3 {
            light[index][channel] = light[index][channel].max(face_light[local][channel]);
        }
        face_light[local] = [0; 3];
    }
    touched.clear();
    queue.clear();
}

#[inline]
fn offset_position(
    (x, y, z): (usize, usize, usize),
    (dx, dy, dz): (i32, i32, i32),
) -> Option<(usize, usize, usize)> {
    let (x, y, z) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
    (x >= 0
        && x < LIGHT_SIZE as i32
        && y >= 0
        && y < LIGHT_HEIGHT as i32
        && z >= 0
        && z < LIGHT_SIZE as i32)
        .then_some((x as usize, y as usize, z as usize))
}

#[inline]
fn in_face_half_space(
    (x, y, z): (usize, usize, usize),
    (source_x, source_y, source_z): (usize, usize, usize),
    direction: (i32, i32, i32),
) -> bool {
    match direction {
        (-1, 0, 0) => x < source_x,
        (1, 0, 0) => x > source_x,
        (0, -1, 0) => y < source_y,
        (0, 1, 0) => y > source_y,
        (0, 0, -1) => z < source_z,
        (0, 0, 1) => z > source_z,
        _ => false,
    }
}

#[inline]
fn within_block_radius(
    (x, y, z): (usize, usize, usize),
    (source_x, source_y, source_z): (usize, usize, usize),
) -> bool {
    x.abs_diff(source_x) <= BLOCK_LIGHT_RADIUS
        && y.abs_diff(source_y) <= BLOCK_LIGHT_RADIUS
        && z.abs_diff(source_z) <= BLOCK_LIGHT_RADIUS
}

#[inline]
fn block_local_index(
    (x, y, z): (usize, usize, usize),
    (source_x, source_y, source_z): (usize, usize, usize),
    local_side: usize,
) -> usize {
    let radius = BLOCK_LIGHT_RADIUS as isize;
    let (x, y, z) = (
        x as isize - source_x as isize + radius,
        y as isize - source_y as isize + radius,
        z as isize - source_z as isize + radius,
    );
    (x as usize * local_side + y as usize) * local_side + z as usize
}

#[inline]
fn cost(medium: u8) -> u8 {
    match medium {
        MEDIUM_AIR => SPREAD_COST,
        _ => SPREAD_COST + 1,
    }
}

#[inline]
fn position(i: usize) -> (usize, usize, usize) {
    let z = i % LIGHT_SIZE;
    let y = (i / LIGHT_SIZE) % LIGHT_HEIGHT;
    let x = i / (LIGHT_SIZE * LIGHT_HEIGHT);
    (x, y, z)
}

fn neighbours(x: usize, y: usize, z: usize) -> impl Iterator<Item = usize> {
    let candidates = [
        (x.wrapping_sub(1), y, z),
        (x + 1, y, z),
        (x, y.wrapping_sub(1), z),
        (x, y + 1, z),
        (x, y, z.wrapping_sub(1)),
        (x, y, z + 1),
    ];
    candidates.into_iter().filter_map(|(x, y, z)| {
        (x < LIGHT_SIZE && y < LIGHT_HEIGHT && z < LIGHT_SIZE).then(|| light_index(x, y, z))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(fill: impl Fn(usize, usize, usize) -> u8) -> Vec<u8> {
        let mut media = vec![MEDIUM_AIR; LIGHT_LEN];
        for x in 0..LIGHT_SIZE {
            for y in 0..LIGHT_HEIGHT {
                for z in 0..LIGHT_SIZE {
                    media[light_index(x, y, z)] = fill(x, y, z);
                }
            }
        }
        media
    }

    fn sky_heights(media: &[u8], region_bottom: i32) -> Vec<i16> {
        (0..LIGHT_SIZE * LIGHT_SIZE)
            .map(|c| {
                let (x, z) = (c / LIGHT_SIZE, c % LIGHT_SIZE);
                (0..LIGHT_HEIGHT)
                    .rev()
                    .find(|&y| media[light_index(x, y, z)] == MEDIUM_OPAQUE)
                    .map_or(-1, |y| (region_bottom + y as i32) as i16)
            })
            .collect()
    }

    #[test]
    fn open_sky_is_fully_lit_and_cave_is_dark() {
        // Solid ground up to y = 10 with a sealed pocket at y = 4.
        let media = region(|x, y, z| {
            if y == 4 && (10..14).contains(&x) && (10..14).contains(&z) {
                MEDIUM_AIR
            } else if y <= 10 {
                MEDIUM_OPAQUE
            } else {
                MEDIUM_AIR
            }
        });
        let light = solve(&media, &sky_heights(&media, 0), 0);
        assert_eq!(light[light_index(5, 20, 5)], MAX_SKY_LIGHT);
        assert_eq!(light[light_index(5, 11, 5)], MAX_SKY_LIGHT);
        assert_eq!(light[light_index(11, 4, 11)], 0);
    }

    #[test]
    fn light_fades_under_an_overhang() {
        // A roof at y = 20 over x < 16; open sky for x >= 16.
        let media = region(|x, y, _| {
            if y <= 5 || (y == 20 && x < 16) {
                MEDIUM_OPAQUE
            } else {
                MEDIUM_AIR
            }
        });
        let light = solve(&media, &sky_heights(&media, 0), 0);
        let under = |x: usize| light[light_index(x, 10, 16)];
        assert_eq!(under(20), MAX_SKY_LIGHT);
        assert_eq!(under(15), MAX_SKY_LIGHT - SPREAD_COST);
        assert_eq!(under(12), MAX_SKY_LIGHT - SPREAD_COST * 4);
        assert!(under(15) > under(12) && under(12) > under(8));
    }

    #[test]
    fn foliage_and_water_dim_light() {
        let media = region(|_, y, _| match y {
            0..=5 => MEDIUM_OPAQUE,
            6..=13 => MEDIUM_WATER,
            25 => MEDIUM_FOLIAGE,
            _ => MEDIUM_AIR,
        });
        let light = solve(&media, &sky_heights(&media, 0), 0);
        assert_eq!(light[light_index(16, 24, 16)], MAX_SKY_LIGHT - 2);
        assert!(light[light_index(16, 6, 16)] < light[light_index(16, 13, 16)]);
    }

    #[test]
    fn block_light_spreads_from_opaque_sources_and_stops_at_walls() {
        let source = light_index(16, 8, 16);
        let mut media = vec![MEDIUM_AIR; LIGHT_LEN];
        let mut sources = vec![[0u8; 3]; LIGHT_LEN];
        media[source] = MEDIUM_OPAQUE;
        sources[source] = [MAX_SKY_LIGHT; 3];
        for z in 0..LIGHT_SIZE {
            for y in 0..LIGHT_HEIGHT {
                media[light_index(20, y, z)] = MEDIUM_OPAQUE;
            }
        }

        let light = solve_block(&media, &sources);
        assert_eq!(light[source], [15; 3]);
        assert_eq!(light[light_index(15, 8, 16)], [13; 3]);
        assert_eq!(light[light_index(9, 8, 16)], [1; 3]);
        assert_eq!(light[light_index(8, 8, 16)], [0; 3]);
        assert_eq!(light[light_index(21, 8, 16)], [0; 3]);
    }

    #[test]
    fn block_light_preserves_independent_rgb_channels() {
        let source = light_index(16, 8, 16);
        let mut media = vec![MEDIUM_AIR; LIGHT_LEN];
        let mut sources = vec![[0u8; 3]; LIGHT_LEN];
        media[source] = MEDIUM_OPAQUE;
        sources[source] = [15, 7, 0];

        let light = solve_block(&media, &sources);
        assert_eq!(light[light_index(15, 8, 16)], [13, 5, 0]);
        assert_eq!(light[light_index(14, 8, 16)], [11, 3, 0]);
    }

    #[test]
    fn enclosed_block_light_source_lights_nothing() {
        let source = light_index(16, 8, 16);
        let media = vec![MEDIUM_OPAQUE; LIGHT_LEN];
        let mut sources = vec![[0u8; 3]; LIGHT_LEN];
        sources[source] = [MAX_SKY_LIGHT; 3];

        let light = solve_block(&media, &sources);
        for (index, &level) in light.iter().enumerate() {
            assert_eq!(
                level,
                if index == source {
                    [MAX_SKY_LIGHT; 3]
                } else {
                    [0; 3]
                }
            );
        }
    }

    #[test]
    fn block_light_only_leaves_through_exposed_faces() {
        let source = light_index(16, 8, 16);
        let media = region(|x, y, z| {
            if y <= 8 && (10..=20).contains(&x) && (10..=20).contains(&z) {
                MEDIUM_OPAQUE
            } else {
                MEDIUM_AIR
            }
        });
        let mut sources = vec![[0u8; 3]; LIGHT_LEN];
        sources[source] = [MAX_SKY_LIGHT; 3];

        let light = solve_block(&media, &sources);
        assert_eq!(light[light_index(16, 9, 16)], [13; 3]);
        assert_eq!(light[light_index(17, 9, 16)], [11; 3]);
        assert_eq!(light[light_index(21, 8, 16)], [0; 3]);
        assert_eq!(light[light_index(21, 7, 16)], [0; 3]);
    }
}
