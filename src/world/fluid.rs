//! Dynamic water.
//!
//! Water is stored as ordinary blocks: [`BlockType::Water`] is a source,
//! [`BlockType::WaterFlow1`]..[`BlockType::WaterFlow7`] are flowing cells
//! (a larger level is weaker and lower) and [`BlockType::WaterFalling`] is a
//! column falling straight down. A block edit schedules the cells around it;
//! every fluid tick then re-evaluates the scheduled cells:
//!
//! - A flowing cell takes its level from its neighbours: falling when water
//!   is above it, otherwise one weaker than its strongest horizontal
//!   neighbour, and it dries up once nothing feeds it. Two sources next to
//!   each other over solid ground (or more water) create a new source.
//! - Water falls into an open cell below. Water that cannot fall spreads
//!   sideways one level weaker, preferring the directions that lead to the
//!   nearest drop within [`SLOPE_FIND_DISTANCE`] blocks, so streams run
//!   downhill instead of flooding flat ground evenly.
//!
//! Every change schedules its neighbours for the next tick, so a stream
//! advances one block per tick and settles once nothing changes any more.
//! Cells next to a chunk that is not loaded are retried later instead of
//! leaking into the void.

use crate::constants::*;
use crate::core::block::BlockType;
use crate::world::terrain::World;
use rustc_hash::FxHashSet;

/// Seconds between fluid ticks.
pub const FLUID_TICK_SECONDS: f32 = 0.25;
/// How far (in blocks) water looks for a drop before choosing a direction.
pub const SLOPE_FIND_DISTANCE: i32 = 4;
/// Upper bound of cell updates in one tick; the rest waits for the next.
pub const MAX_FLUID_UPDATES_PER_TICK: usize = 8192;
/// Ticks between retries of cells that wait for a neighbouring chunk.
const DEFERRED_RETRY_TICKS: u32 = 8;

const HORIZONTAL: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Scheduled fluid updates of one [`World`].
#[derive(Default)]
pub struct FluidQueue {
    /// Cells to re-evaluate on the next tick.
    pending: FxHashSet<(i32, i32, i32)>,
    /// Cells next to unloaded chunks, retried every few ticks.
    deferred: FxHashSet<(i32, i32, i32)>,
    ticks: u32,
}

impl FluidQueue {
    /// Number of cells waiting for the next tick.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// `true` when nothing is scheduled (including deferred cells).
    pub fn is_idle(&self) -> bool {
        self.pending.is_empty() && self.deferred.is_empty()
    }
}

impl World {
    /// Schedules the cell at `(x, y, z)` and its six neighbours for a fluid
    /// update. Call after any block change that may let water move.
    pub fn schedule_fluid_around(&mut self, x: i32, y: i32, z: i32) {
        for (dx, dy, dz) in [
            (0, 0, 0),
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ] {
            let (px, py, pz) = (x + dx, y + dy, z + dz);
            if (0..WORLD_HEIGHT).contains(&py) {
                self.fluid.pending.insert((px, py, pz));
            }
        }
    }

    /// Read access to the fluid scheduler (for stats and tests).
    pub fn fluid_queue(&self) -> &FluidQueue {
        &self.fluid
    }

    /// Runs one fluid tick and returns each changed cell with its old and new
    /// block, so callers can invalidate geometry and only affected lighting.
    pub fn tick_fluids(&mut self) -> Vec<(i32, i32, i32, BlockType, BlockType)> {
        self.fluid.ticks = self.fluid.ticks.wrapping_add(1);
        if self.fluid.ticks % DEFERRED_RETRY_TICKS == 0 && !self.fluid.deferred.is_empty() {
            let deferred = std::mem::take(&mut self.fluid.deferred);
            self.fluid.pending.extend(deferred);
        }
        if self.fluid.pending.is_empty() {
            return Vec::new();
        }

        // Take this tick's batch; changes schedule into a fresh set.
        let mut batch: Vec<(i32, i32, i32)> = if self.fluid.pending.len() <= MAX_FLUID_UPDATES_PER_TICK
        {
            std::mem::take(&mut self.fluid.pending).into_iter().collect()
        } else {
            let batch: Vec<_> = self
                .fluid
                .pending
                .iter()
                .copied()
                .take(MAX_FLUID_UPDATES_PER_TICK)
                .collect();
            for cell in &batch {
                self.fluid.pending.remove(cell);
            }
            batch
        };
        // Hash-set order is arbitrary; a fixed order keeps the result
        // independent of it. Higher cells first, so falling water lands
        // before the cells below it are evaluated.
        batch.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)).then(a.2.cmp(&b.2)));

        let mut changed = Vec::new();
        for (x, y, z) in batch {
            self.update_fluid_cell(x, y, z, &mut changed);
        }
        changed
    }

    fn update_fluid_cell(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        changed: &mut Vec<(i32, i32, i32, BlockType, BlockType)>,
    ) {
        if !self.is_column_loaded(x, z) {
            return;
        }
        let block = self.get_block(x, y, z);
        if !block.is_water() {
            return;
        }
        if !self.neighbours_loaded(x, z) {
            self.fluid.deferred.insert((x, y, z));
            return;
        }

        let mut state = block;
        if block.is_flowing_water() {
            let next = self.flowing_state(x, y, z);
            if next != block {
                self.set_fluid_block(x, y, z, next, changed);
                if next == BlockType::Air {
                    return;
                }
                state = next;
            }
        }
        self.spread_fluid(x, y, z, state, changed);
    }

    /// The block a flowing (non-source) cell should become given its
    /// neighbours.
    fn flowing_state(&self, x: i32, y: i32, z: i32) -> BlockType {
        if self.get_block(x, y + 1, z).is_water() {
            return BlockType::WaterFalling;
        }
        let mut strongest: Option<u8> = None;
        let mut sources = 0;
        for (dx, dz) in HORIZONTAL {
            let Some(level) = self.get_block(x + dx, y, z + dz).water_level() else {
                continue;
            };
            if level == 0 {
                sources += 1;
            }
            // Falling water feeds its neighbours like a source.
            let level = if level == BlockType::WATER_FALLING_LEVEL {
                0
            } else {
                level
            };
            strongest = Some(strongest.map_or(level, |s| s.min(level)));
        }
        if sources >= 2 {
            let below = self.get_block(x, y - 1, z);
            if below.is_solid() || below == BlockType::Water {
                return BlockType::Water;
            }
        }
        match strongest {
            Some(level) if level < BlockType::WATER_MAX_FLOW_LEVEL => {
                BlockType::water_with_level(level + 1)
            }
            _ => BlockType::Air,
        }
    }

    fn spread_fluid(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        state: BlockType,
        changed: &mut Vec<(i32, i32, i32, BlockType, BlockType)>,
    ) {
        let below = self.get_block(x, y - 1, z);
        if y > 0 && can_flow_into(below, BlockType::WaterFalling) {
            self.set_fluid_block(x, y - 1, z, BlockType::WaterFalling, changed);
            // Falling water does not spread sideways; a source only does so
            // when it is part of a larger body of water.
            if state == BlockType::Water && self.adjacent_sources(x, y, z) >= 3 {
                self.spread_sideways(x, y, z, state, changed);
            }
            return;
        }
        // Water resting on more water (a pool below) stays put.
        if state != BlockType::Water && below.is_water() {
            return;
        }
        self.spread_sideways(x, y, z, state, changed);
    }

    fn spread_sideways(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        state: BlockType,
        changed: &mut Vec<(i32, i32, i32, BlockType, BlockType)>,
    ) {
        let level = match state.water_level() {
            Some(BlockType::WATER_FALLING_LEVEL) | None => 0,
            Some(level) => level,
        };
        if level >= BlockType::WATER_MAX_FLOW_LEVEL {
            return;
        }
        let next = BlockType::water_with_level(level + 1);
        for (dx, dz) in self.flow_directions(x, y, z) {
            let (nx, nz) = (x + dx, z + dz);
            if can_flow_into(self.get_block(nx, y, nz), next) {
                self.set_fluid_block(nx, y, nz, next, changed);
            }
        }
    }

    /// Horizontal directions water at `(x, y, z)` spreads to: those with the
    /// shortest path to a drop, or every open direction when there is no
    /// drop within reach.
    fn flow_directions(&self, x: i32, y: i32, z: i32) -> Vec<(i32, i32)> {
        let mut best = i32::MAX;
        let mut directions = Vec::with_capacity(4);
        for (dx, dz) in HORIZONTAL {
            let (nx, nz) = (x + dx, z + dz);
            if !self.is_passable(nx, y, nz) {
                continue;
            }
            let distance = if self.is_hole(nx, y, nz) {
                0
            } else {
                self.slope_distance(nx, y, nz, 1, (-dx, -dz))
            };
            if distance < best {
                best = distance;
                directions.clear();
            }
            if distance == best {
                directions.push((dx, dz));
            }
        }
        directions
    }

    /// Shortest horizontal distance from `(x, y, z)` to a drop, searching at
    /// most [`SLOPE_FIND_DISTANCE`] blocks without stepping back towards
    /// `from`. Returns a large value when there is none.
    fn slope_distance(&self, x: i32, y: i32, z: i32, depth: i32, from: (i32, i32)) -> i32 {
        let mut best = 1000;
        for (dx, dz) in HORIZONTAL {
            if (dx, dz) == from {
                continue;
            }
            let (nx, nz) = (x + dx, z + dz);
            if !self.is_passable(nx, y, nz) {
                continue;
            }
            if self.is_hole(nx, y, nz) {
                return depth;
            }
            if depth < SLOPE_FIND_DISTANCE {
                best = best.min(self.slope_distance(nx, y, nz, depth + 1, (-dx, -dz)));
            }
        }
        best
    }

    /// Water can move through `(x, y, z)`: it is open and not a source.
    fn is_passable(&self, x: i32, y: i32, z: i32) -> bool {
        let block = self.get_block(x, y, z);
        !block.is_solid() && block != BlockType::Water && self.is_column_loaded(x, z)
    }

    /// Water standing at `(x, y, z)` would fall: the cell below is open.
    fn is_hole(&self, x: i32, y: i32, z: i32) -> bool {
        y > 0 && !self.get_block(x, y - 1, z).is_solid()
    }

    fn adjacent_sources(&self, x: i32, y: i32, z: i32) -> usize {
        HORIZONTAL
            .iter()
            .filter(|(dx, dz)| self.get_block(x + dx, y, z + dz) == BlockType::Water)
            .count()
    }

    /// Writes a fluid change, records it and schedules its surroundings.
    fn set_fluid_block(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        block: BlockType,
        changed: &mut Vec<(i32, i32, i32, BlockType, BlockType)>,
    ) {
        let old_block = self.get_block(x, y, z);
        if old_block == block || !self.is_column_loaded(x, z) {
            return;
        }
        self.set_block(x, y, z, block);
        if let Some(chunk) = self
            .chunks
            .get_mut(&(x.div_euclid(CHUNK_SIZE), z.div_euclid(CHUNK_SIZE)))
        {
            // Flowed water is a world edit worth saving.
            chunk.player_modified = true;
        }
        changed.push((x, y, z, old_block, block));
        self.schedule_fluid_around(x, y, z);
    }

    fn is_column_loaded(&self, x: i32, z: i32) -> bool {
        self.chunks
            .contains_key(&(x.div_euclid(CHUNK_SIZE), z.div_euclid(CHUNK_SIZE)))
    }

    /// The chunks holding the horizontal neighbours of `(x, z)` (and the
    /// slope search around it) are loaded.
    fn neighbours_loaded(&self, x: i32, z: i32) -> bool {
        let reach = SLOPE_FIND_DISTANCE + 1;
        let (cx0, cx1) = ((x - reach).div_euclid(CHUNK_SIZE), (x + reach).div_euclid(CHUNK_SIZE));
        let (cz0, cz1) = ((z - reach).div_euclid(CHUNK_SIZE), (z + reach).div_euclid(CHUNK_SIZE));
        (cx0..=cx1).all(|cx| (cz0..=cz1).all(|cz| self.chunks.contains_key(&(cx, cz))))
    }
}

/// `true` when water arriving as `incoming` may replace `existing`.
fn can_flow_into(existing: BlockType, incoming: BlockType) -> bool {
    match existing {
        BlockType::Air | BlockType::DeadBush => true,
        _ => match (existing.water_level(), incoming.water_level()) {
            // Falling water replaces any flowing cell; flowing water only
            // replaces weaker flowing water.
            (Some(old), Some(BlockType::WATER_FALLING_LEVEL)) => {
                (1..=BlockType::WATER_MAX_FLOW_LEVEL).contains(&old)
            }
            (Some(old), Some(new)) => {
                (1..=BlockType::WATER_MAX_FLOW_LEVEL).contains(&old) && old > new
            }
            _ => false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::chunk::Chunk;

    /// A 3×3 chunk world with a flat stone floor at `y <= 10`.
    fn flat_world() -> World {
        let mut world = World::new_empty_with_seed(7);
        for cx in -1..=1 {
            for cz in -1..=1 {
                let mut chunk = Chunk::new(cx, cz);
                for x in 0..CHUNK_SIZE {
                    for z in 0..CHUNK_SIZE {
                        for y in 0..=10 {
                            chunk.set_block(x, y, z, BlockType::Stone);
                        }
                    }
                }
                world.chunks.insert((cx, cz), chunk);
            }
        }
        world
    }

    fn run_until_idle(world: &mut World, max_ticks: usize) -> usize {
        for tick in 0..max_ticks {
            world.tick_fluids();
            if world.fluid.pending.is_empty() {
                return tick;
            }
        }
        panic!("fluid did not settle in {max_ticks} ticks");
    }

    #[test]
    fn source_spreads_seven_blocks_on_flat_ground() {
        let mut world = flat_world();
        world.set_block(0, 11, 0, BlockType::Water);
        world.schedule_fluid_around(0, 11, 0);
        let changes = world.tick_fluids();
        assert!(changes.iter().any(|&(_, _, _, old, new)| {
            old == BlockType::Air && new.is_water()
        }));
        run_until_idle(&mut world, 100);

        assert_eq!(world.get_block(0, 11, 0), BlockType::Water);
        for d in 1..=7 {
            assert_eq!(
                world.get_block(d, 11, 0).water_level(),
                Some(d as u8),
                "level at distance {d}"
            );
            assert_eq!(world.get_block(0, 11, -d).water_level(), Some(d as u8));
        }
        assert_eq!(world.get_block(8, 11, 0), BlockType::Air);
        // Diagonal cells are reached through two steps.
        assert_eq!(world.get_block(3, 11, 3).water_level(), Some(6));
    }

    #[test]
    fn water_falls_off_a_ledge_and_spreads_below() {
        let mut world = flat_world();
        // A 1-block-high platform at x <= 0 with a source on it.
        for x in -5..=0 {
            for z in -5..=5 {
                world.set_block(x, 11, z, BlockType::Stone);
            }
        }
        world.set_block(-2, 12, 0, BlockType::Water);
        world.schedule_fluid_around(-2, 12, 0);
        run_until_idle(&mut world, 200);

        // The stream heads for the ledge rather than spreading backwards.
        assert_eq!(world.get_block(-3, 12, 0), BlockType::Air);
        assert_eq!(world.get_block(-1, 12, 0), BlockType::WaterFlow1);
        assert_eq!(world.get_block(0, 12, 0), BlockType::WaterFlow2);
        assert_eq!(world.get_block(1, 12, 0), BlockType::WaterFlow3);
        assert_eq!(world.get_block(1, 11, 0), BlockType::WaterFalling);
        // Landed water spreads again from full strength.
        assert_eq!(world.get_block(2, 11, 0), BlockType::WaterFlow1);
    }

    #[test]
    fn removing_the_source_drains_the_stream() {
        let mut world = flat_world();
        world.set_block(0, 11, 0, BlockType::Water);
        world.schedule_fluid_around(0, 11, 0);
        run_until_idle(&mut world, 100);
        assert!(world.get_block(4, 11, 0).is_water());

        world.set_block(0, 11, 0, BlockType::Air);
        world.schedule_fluid_around(0, 11, 0);
        run_until_idle(&mut world, 200);
        for x in -8..=8 {
            for z in -8..=8 {
                assert!(!world.get_block(x, 11, z).is_water(), "water left at {x},{z}");
            }
        }
    }

    #[test]
    fn two_sources_fill_the_gap_between_them() {
        let mut world = flat_world();
        world.set_block(0, 11, 0, BlockType::Water);
        world.set_block(2, 11, 0, BlockType::Water);
        world.schedule_fluid_around(0, 11, 0);
        world.schedule_fluid_around(2, 11, 0);
        run_until_idle(&mut world, 100);
        assert_eq!(world.get_block(1, 11, 0), BlockType::Water);
    }

    #[test]
    fn water_does_not_flow_into_unloaded_chunks() {
        let mut world = flat_world();
        // The edge of the loaded 3×3 area is x = 31.
        world.set_block(30, 11, 0, BlockType::Water);
        world.schedule_fluid_around(30, 11, 0);
        for _ in 0..50 {
            world.tick_fluids();
        }
        assert!(world.fluid.deferred.contains(&(30, 11, 0)));
        assert_eq!(world.get_block(29, 11, 0), BlockType::Air);
    }
}
