//! Hand-built structures of the [`GeneratorVersion::Realms`] generator.
//!
//! Everything here is deterministic and seamless across chunk borders:
//!
//! 1. Structures are anchored on global grids ([`DEEP`], [`MINES`],
//!    [`SURFACE`]). A grid cell's **plan** (piece list, heights, materials)
//!    is a pure function of `(seed, cell)` and reads terrain only through
//!    [`ChunkGenerator::sample_column`], never through generated blocks.
//! 2. Every chunk asks each grid for the plans whose area overlaps it and
//!    **draws** them through a [`Canvas`] that clips writes to the chunk. A
//!    drawing decision may only read the block it is about to change (or
//!    others in the same column), which is identical from every chunk.
//!
//! Plans are cached per generator, so a village or mine is laid out once
//! per worker instead of once per chunk.
//!
//! Layers, from deep to high:
//! - [`deep`]: vaulted **deep cities** (streets, houses, towers, temples, a
//!   ziggurat, a ring wall) and **grand caverns** (lakes, glowing mushrooms,
//!   giant pillars), each city joined to a mineshaft and the surface by a
//!   spiral staircase;
//! - [`mine`]: abandoned **mineshafts** — timbered corridors, crossings,
//!   stairways and rooms — with a wooden headframe over the entrance shaft;
//! - [`village`]: **villages** styled after their biome;
//! - [`landmarks`]: ruined watchtowers, desert pyramids, jungle temples,
//!   stone circles, swamp huts, lighthouses, fossils and cenotes.
//!
//! [`GeneratorVersion::Realms`]: crate::world::GeneratorVersion::Realms

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::constants::{CHUNK_SIZE, SEA_LEVEL, WORLD_HEIGHT};
use crate::core::biome::Biome;
use crate::core::block::BlockType;
use crate::core::chunk::Chunk;
use crate::world::generator::{ChunkGenerator, Rng};

mod deep;
mod landmarks;
mod mine;
mod village;

/// Margin around a chunk in which footprints are reported, so tree anchors
/// just outside the chunk agree with the chunk next door.
const FOOTPRINT_MARGIN: i32 = 10;
/// Plans kept per generator before the cache is flushed.
const CACHE_LIMIT: usize = 768;

/// A global placement grid. `reach` bounds how far any block of a plan may
/// lie outside the plan's own cell.
#[derive(Clone, Copy)]
struct Grid {
    kind: u8,
    cell: i32,
    reach: i32,
}

/// Deep cities and grand caverns.
const DEEP: Grid = Grid { kind: 0, cell: 640, reach: 220 };
/// Free-standing abandoned mineshafts.
const MINES: Grid = Grid { kind: 1, cell: 224, reach: 120 };
/// Villages and landmarks: at most one per cell, so they never overlap.
const SURFACE: Grid = Grid { kind: 2, cell: 176, reach: 64 };

/// Inclusive rectangle on the XZ plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub min_x: i32,
    pub min_z: i32,
    pub max_x: i32,
    pub max_z: i32,
}

impl Rect {
    pub const fn new(min_x: i32, min_z: i32, max_x: i32, max_z: i32) -> Self {
        Self { min_x, min_z, max_x, max_z }
    }

    pub const fn around(x: i32, z: i32, radius: i32) -> Self {
        Self::new(x - radius, z - radius, x + radius, z + radius)
    }

    pub const fn contains(&self, x: i32, z: i32) -> bool {
        x >= self.min_x && x <= self.max_x && z >= self.min_z && z <= self.max_z
    }

    pub const fn intersects(&self, other: &Rect) -> bool {
        self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_z <= other.max_z
            && self.max_z >= other.min_z
    }

    pub fn union(&self, other: &Rect) -> Rect {
        Rect::new(
            self.min_x.min(other.min_x),
            self.min_z.min(other.min_z),
            self.max_x.max(other.max_x),
            self.max_z.max(other.max_z),
        )
    }

    pub const fn grow(&self, margin: i32) -> Rect {
        Rect::new(
            self.min_x - margin,
            self.min_z - margin,
            self.max_x + margin,
            self.max_z + margin,
        )
    }
}

/// Inclusive axis-aligned box.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    pub min: [i32; 3],
    pub max: [i32; 3],
}

impl Bounds {
    pub fn new(a: [i32; 3], b: [i32; 3]) -> Self {
        Self {
            min: [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])],
            max: [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])],
        }
    }

    pub fn rect(&self) -> Rect {
        Rect::new(self.min[0], self.min[2], self.max[0], self.max[2])
    }

    pub fn intersects(&self, other: &Bounds) -> bool {
        (0..3).all(|i| self.min[i] <= other.max[i] && self.max[i] >= other.min[i])
    }
}

/// A planned structure.
pub(crate) struct Plan {
    /// Human-readable kind, for tools and tests.
    pub name: &'static str,
    /// A representative block position (entrance, centre or floor).
    pub anchor: [i32; 3],
    /// Every column the structure may write to.
    pub area: Rect,
    /// Surface areas kept clear of trees and boulders.
    pub footprints: Vec<Rect>,
    pub body: Body,
}

pub(crate) enum Body {
    Deep(Box<deep::Deep>),
    Mine(Box<mine::Mine>),
    Village(Box<village::Village>),
    Landmark(landmarks::Landmark),
}

impl Plan {
    fn draw(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        match &self.body {
            Body::Deep(deep) => deep.draw(generator, canvas),
            Body::Mine(mine) => mine.draw(generator, canvas),
            Body::Village(village) => village.draw(generator, canvas),
            Body::Landmark(landmark) => landmark.draw(generator, canvas),
        }
    }
}

/// Plans already laid out by one generator, keyed by grid and cell.
#[derive(Default)]
pub struct PlanCache(Mutex<FxHashMap<(u8, i32, i32), Option<Arc<Plan>>>>);

impl PlanCache {
    fn get(&self, generator: &ChunkGenerator, grid: Grid, cx: i32, cz: i32) -> Option<Arc<Plan>> {
        let key = (grid.kind, cx, cz);
        if let Some(plan) = self.0.lock().get(&key) {
            return plan.clone();
        }
        // Planning may consult other grids (a mine entrance checks the
        // surface grid), so the lock is not held while planning.
        let plan = plan_cell(generator, grid, cx, cz).map(Arc::new);
        let mut cache = self.0.lock();
        if cache.len() >= CACHE_LIMIT {
            cache.clear();
        }
        cache.insert(key, plan.clone());
        plan
    }
}

fn plan_cell(generator: &ChunkGenerator, grid: Grid, cx: i32, cz: i32) -> Option<Plan> {
    match grid.kind {
        0 => deep::plan(generator, cx, cz, grid.cell),
        1 => mine::plan_cell(generator, cx, cz, grid.cell),
        _ => plan_surface(generator, cx, cz, grid.cell),
    }
}

/// Plans of `grid` whose cells can reach into `rect`.
fn plans_near(generator: &ChunkGenerator, grid: Grid, rect: Rect) -> Vec<Arc<Plan>> {
    let reach = rect.grow(grid.reach);
    let mut plans = Vec::new();
    for cx in reach.min_x.div_euclid(grid.cell)..=reach.max_x.div_euclid(grid.cell) {
        for cz in reach.min_z.div_euclid(grid.cell)..=reach.max_z.div_euclid(grid.cell) {
            if let Some(plan) = generator.structure_cache.get(generator, grid, cx, cz) {
                plans.push(plan);
            }
        }
    }
    plans
}

/// Draws every structure overlapping the chunk and returns the footprints
/// that tree placement must avoid around it.
pub(crate) fn generate(
    generator: &ChunkGenerator,
    chunk: &mut Chunk,
    base_x: i32,
    base_z: i32,
    surfaces: &[i32],
) -> Vec<Rect> {
    let chunk_rect = Rect::new(base_x, base_z, base_x + CHUNK_SIZE - 1, base_z + CHUNK_SIZE - 1);
    let query = chunk_rect.grow(FOOTPRINT_MARGIN);
    let mut canvas = Canvas { chunk, base_x, base_z, surfaces };
    let mut footprints = Vec::new();
    // Deep first, surface last: a village well never gets cut by a mine.
    for grid in [DEEP, MINES, SURFACE] {
        for plan in plans_near(generator, grid, query) {
            if plan.area.intersects(&chunk_rect) {
                plan.draw(generator, &mut canvas);
            }
            footprints.extend(plan.footprints.iter().filter(|f| f.intersects(&query)));
        }
    }
    footprints
}

/// Structures anchored within `radius` blocks of `(x, z)`, as
/// `(name, [x, y, z])`, for tools and tests.
pub fn locate(generator: &ChunkGenerator, x: i32, z: i32, radius: i32) -> Vec<(&'static str, [i32; 3])> {
    let rect = Rect::around(x, z, radius);
    let mut found = Vec::new();
    for grid in [DEEP, MINES, SURFACE] {
        let mut seen = Vec::new();
        for cx in (rect.min_x - grid.reach).div_euclid(grid.cell)..=(rect.max_x + grid.reach).div_euclid(grid.cell) {
            for cz in (rect.min_z - grid.reach).div_euclid(grid.cell)..=(rect.max_z + grid.reach).div_euclid(grid.cell) {
                if seen.contains(&(cx, cz)) {
                    continue;
                }
                seen.push((cx, cz));
                if let Some(plan) = generator.structure_cache.get(generator, grid, cx, cz) {
                    if rect.contains(plan.anchor[0], plan.anchor[2]) {
                        found.push((plan.name, plan.anchor));
                    }
                }
            }
        }
    }
    found
}

/// `true` when a village or landmark claims any column of `rect`.
pub(crate) fn surface_claimed(generator: &ChunkGenerator, rect: Rect) -> bool {
    plans_near(generator, SURFACE, rect)
        .iter()
        .any(|plan| plan.footprints.iter().any(|f| f.intersects(&rect)))
}

// ── Surface site selection ─────────────────────────────────────────────── //

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SurfaceKind {
    Village,
    Watchtower,
    Pyramid,
    JungleTemple,
    StoneCircle,
    WitchHut,
    Lighthouse,
    Fossil,
    Cenote,
}

/// Which surface structures a biome hosts, with cumulative probabilities.
fn surface_table(biome: Biome) -> &'static [(SurfaceKind, f32)] {
    use SurfaceKind::*;
    match biome {
        Biome::Plains => &[(Village, 0.42), (StoneCircle, 0.52), (Watchtower, 0.62)],
        Biome::Meadow => &[(Village, 0.32), (StoneCircle, 0.48), (Watchtower, 0.62)],
        Biome::Forest | Biome::BirchForest => {
            &[(Village, 0.14), (Watchtower, 0.3), (StoneCircle, 0.4), (Cenote, 0.48)]
        }
        Biome::CherryGrove => &[(StoneCircle, 0.22), (Village, 0.38)],
        Biome::Taiga | Biome::OldGrowthTaiga => &[(Village, 0.26), (Watchtower, 0.46)],
        Biome::Tundra => &[(Village, 0.22), (Watchtower, 0.34)],
        Biome::Savanna => &[(Village, 0.38), (Cenote, 0.46), (Fossil, 0.52)],
        Biome::Desert => &[(Pyramid, 0.26), (Village, 0.5), (Fossil, 0.62)],
        Biome::Badlands => &[(Fossil, 0.16), (Watchtower, 0.32)],
        Biome::Jungle => &[(JungleTemple, 0.36), (Cenote, 0.56)],
        Biome::Swamp => &[(WitchHut, 0.48)],
        Biome::Beach | Biome::StonyShore => &[(Lighthouse, 0.42)],
        Biome::Island => &[(Lighthouse, 0.22)],
        Biome::Mountains => &[(Watchtower, 0.38)],
        Biome::SnowyPeaks => &[(Watchtower, 0.14)],
        Biome::MushroomFields => &[(StoneCircle, 0.14)],
        _ => &[],
    }
}

fn plan_surface(generator: &ChunkGenerator, cx: i32, cz: i32, cell: i32) -> Option<Plan> {
    let mut rng = Rng(u64::from(generator.hash2(cx, cz, 0x5eed_0051)) | 1);
    // Anchors keep away from the cell edge, so neighbours never overlap.
    let x = cx * cell + 48 + rng.below((cell - 96) as u32) as i32;
    let z = cz * cell + 48 + rng.below((cell - 96) as u32) as i32;
    let column = generator.column(x, z);
    let roll = rng.unit();
    let kind = surface_table(column.biome)
        .iter()
        .find(|&&(_, p)| roll < p)
        .map(|&(kind, _)| kind)?;
    let seed = rng.next();
    match kind {
        SurfaceKind::Village => village::plan(generator, x, z, column.biome, seed),
        other => landmarks::plan(generator, other, x, z, seed),
    }
}

/// `true` when the column is dry land well clear of rivers and lakes.
pub(crate) fn dry(generator: &ChunkGenerator, x: i32, z: i32) -> Option<i32> {
    let sample = generator.sample_column(x, z);
    let surface = sample.surface();
    (surface > SEA_LEVEL && sample.river < 0.1 && sample.lake < 0.05).then_some(surface)
}

/// Lowest and highest dry surface over the centre and an 8-point ring of
/// radius `r`; `None` if any of them is wet.
pub(crate) fn site_relief(generator: &ChunkGenerator, x: i32, z: i32, r: i32) -> Option<(i32, i32)> {
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for (dx, dz) in [(0, 0), (r, 0), (-r, 0), (0, r), (0, -r), (r, r), (-r, r), (r, -r), (-r, -r)] {
        let s = dry(generator, x + dx, z + dz)?;
        lo = lo.min(s);
        hi = hi.max(s);
    }
    Some((lo, hi))
}

// ── Drawing ────────────────────────────────────────────────────────────── //

/// Clipped writer for one chunk.
pub(crate) struct Canvas<'a> {
    chunk: &'a mut Chunk,
    base_x: i32,
    base_z: i32,
    /// Terrain surface of the chunk's columns (`lx * CHUNK_SIZE + lz`).
    surfaces: &'a [i32],
}

impl Canvas<'_> {
    #[inline]
    fn local(&self, x: i32, y: i32, z: i32) -> Option<(i32, i32, i32)> {
        let (lx, lz) = (x - self.base_x, z - self.base_z);
        ((0..CHUNK_SIZE).contains(&lx) && (0..CHUNK_SIZE).contains(&lz) && (1..WORLD_HEIGHT).contains(&y))
            .then_some((lx, y, lz))
    }

    /// Block at a world position, if it lies in this chunk.
    pub fn get(&self, x: i32, y: i32, z: i32) -> Option<BlockType> {
        self.local(x, y, z).map(|(lx, y, lz)| self.chunk.get_block(lx, y, lz))
    }

    /// Writes a block (never over bedrock).
    pub fn set(&mut self, x: i32, y: i32, z: i32, block: BlockType) {
        if let Some((lx, y, lz)) = self.local(x, y, z) {
            if self.chunk.get_block(lx, y, lz) != BlockType::Bedrock {
                self.chunk.set_block_raw(lx, y, lz, block);
            }
        }
    }

    /// Writes a block where `keep` does not hold for the existing one.
    pub fn set_unless(&mut self, x: i32, y: i32, z: i32, block: BlockType, keep: impl Fn(BlockType) -> bool) {
        if let Some((lx, y, lz)) = self.local(x, y, z) {
            let existing = self.chunk.get_block(lx, y, lz);
            if existing != BlockType::Bedrock && !keep(existing) {
                self.chunk.set_block_raw(lx, y, lz, block);
            }
        }
    }

    /// Fills `block` into a box where it doesn't already hold solid matter.
    pub fn fill_soft(&mut self, x: i32, y: i32, z: i32, block: BlockType) {
        self.set_unless(x, y, z, block, |b| !is_soft(b));
    }

    /// Clears a block to air, leaving water and bedrock in place.
    pub fn carve(&mut self, x: i32, y: i32, z: i32) {
        self.set_unless(x, y, z, BlockType::Air, |b| b.is_water());
    }

    /// Fills an inclusive box, clipped to the chunk.
    pub fn fill(&mut self, a: [i32; 3], b: [i32; 3], block: BlockType) {
        let x0 = a[0].min(b[0]).max(self.base_x);
        let x1 = a[0].max(b[0]).min(self.base_x + CHUNK_SIZE - 1);
        let z0 = a[2].min(b[2]).max(self.base_z);
        let z1 = a[2].max(b[2]).min(self.base_z + CHUNK_SIZE - 1);
        for x in x0..=x1 {
            for z in z0..=z1 {
                for y in a[1].min(b[1])..=a[1].max(b[1]) {
                    self.set(x, y, z, block);
                }
            }
        }
    }

    /// `true` if the chunk contains any column of `rect`.
    pub fn touches(&self, rect: &Rect) -> bool {
        rect.intersects(&Rect::new(
            self.base_x,
            self.base_z,
            self.base_x + CHUNK_SIZE - 1,
            self.base_z + CHUNK_SIZE - 1,
        ))
    }

    /// Columns of `rect` that lie in this chunk.
    pub fn columns(&self, rect: &Rect) -> impl Iterator<Item = (i32, i32)> + use<> {
        let x0 = rect.min_x.max(self.base_x);
        let x1 = rect.max_x.min(self.base_x + CHUNK_SIZE - 1);
        let z0 = rect.min_z.max(self.base_z);
        let z1 = rect.max_z.min(self.base_z + CHUNK_SIZE - 1);
        (x0..=x1).flat_map(move |x| (z0..=z1).map(move |z| (x, z)))
    }

    /// Terrain surface under a column of this chunk.
    pub fn surface(&self, generator: &ChunkGenerator, x: i32, z: i32) -> i32 {
        let (lx, lz) = (x - self.base_x, z - self.base_z);
        if (0..CHUNK_SIZE).contains(&lx) && (0..CHUNK_SIZE).contains(&lz) {
            self.surfaces[(lx * CHUNK_SIZE + lz) as usize]
        } else {
            generator.sample_column(x, z).surface()
        }
    }

    /// Supports a floor at `y` with `block` down to the first solid ground
    /// (at most `depth` blocks), so buildings never float over slopes.
    pub fn foundation(&mut self, x: i32, y: i32, z: i32, depth: i32, block: BlockType) {
        for dy in 0..depth {
            match self.get(x, y - dy, z) {
                Some(b) if is_soft(b) => self.set(x, y - dy, z, block),
                _ => return,
            }
        }
    }
}

/// Blocks a structure foundation or seal may replace.
pub(crate) fn is_soft(block: BlockType) -> bool {
    !block.is_solid()
        || block.is_water()
        || block.is_leaves()
        || matches!(block, BlockType::DeadBush | BlockType::Snow | BlockType::Cactus)
}

// ── Rotated local frames ───────────────────────────────────────────────── //

/// World directions by index: east (+X), south (+Z), west (−X), north (−Z).
pub(crate) const DIRS: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];

/// A building's local coordinate system: `u` across, `v` deep, `dy` up,
/// rotated by `rot` quarter turns about the origin.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub rot: u8,
}

impl Frame {
    pub fn pos(&self, u: i32, dy: i32, v: i32) -> (i32, i32, i32) {
        let (dx, dz) = match self.rot % 4 {
            0 => (u, v),
            1 => (-v, u),
            2 => (-u, -v),
            _ => (v, -u),
        };
        (self.x + dx, self.y + dy, self.z + dz)
    }

    /// World direction of local direction `d` (0 = +u, 1 = +v, 2 = −u, 3 = −v).
    pub fn dir(&self, d: u8) -> u8 {
        (d + self.rot) % 4
    }

    pub fn set(&self, canvas: &mut Canvas, u: i32, dy: i32, v: i32, block: BlockType) {
        let (x, y, z) = self.pos(u, dy, v);
        canvas.set(x, y, z, block);
    }

    pub fn get(&self, canvas: &Canvas, u: i32, dy: i32, v: i32) -> Option<BlockType> {
        let (x, y, z) = self.pos(u, dy, v);
        canvas.get(x, y, z)
    }

    /// World rectangle of the local box `u0..=u1 × v0..=v1`.
    pub fn rect(&self, u0: i32, v0: i32, u1: i32, v1: i32) -> Rect {
        let (ax, _, az) = self.pos(u0, 0, v0);
        let (bx, _, bz) = self.pos(u1, 0, v1);
        Rect::new(ax.min(bx), az.min(bz), ax.max(bx), az.max(bz))
    }

    /// Fills the local box with `block`.
    #[allow(clippy::too_many_arguments)]
    pub fn fill(&self, canvas: &mut Canvas, u0: i32, y0: i32, v0: i32, u1: i32, y1: i32, v1: i32, block: BlockType) {
        let (ax, ay, az) = self.pos(u0, y0, v0);
        let (bx, by, bz) = self.pos(u1, y1, v1);
        canvas.fill([ax, ay, az], [bx, by, bz], block);
    }

    /// Floors the local box `u0..=u1 × v0..=v1` at `dy = -1` and supports it
    /// down to the ground.
    pub fn foundation(&self, canvas: &mut Canvas, u0: i32, v0: i32, u1: i32, v1: i32, top: BlockType, fill: BlockType) {
        for u in u0..=u1 {
            for v in v0..=v1 {
                let (x, y, z) = self.pos(u, -1, v);
                if canvas.get(x, y, z).is_none() {
                    continue;
                }
                canvas.set(x, y, z, top);
                canvas.foundation(x, y - 1, z, 14, fill);
            }
        }
    }

    /// A gable roof over `u0..=u1 × v0..=v1` with eaves one block out; the
    /// ridge runs along `u`. `ends` fills the triangular gable walls at
    /// `u0` and `u1` (when given).
    #[allow(clippy::too_many_arguments)]
    pub fn gable(
        &self,
        canvas: &mut Canvas,
        u0: i32,
        u1: i32,
        v0: i32,
        v1: i32,
        dy: i32,
        stairs: fn(u8) -> BlockType,
        ridge: BlockType,
        ends: Option<BlockType>,
    ) {
        let (mut lo, mut hi, mut k) = (v0 - 1, v1 + 1, 0);
        while lo <= hi {
            for u in u0 - 1..=u1 + 1 {
                if lo == hi {
                    self.set(canvas, u, dy + k, lo, ridge);
                } else {
                    self.set(canvas, u, dy + k, lo, stairs(self.dir(1)));
                    self.set(canvas, u, dy + k, hi, stairs(self.dir(3)));
                }
            }
            if let Some(wall) = ends {
                for v in lo + 1..hi {
                    self.set(canvas, u0, dy + k, v, wall);
                    self.set(canvas, u1, dy + k, v, wall);
                }
            }
            lo += 1;
            hi -= 1;
            k += 1;
        }
    }
}

/// Wooden stairs ascending towards world direction `dir`.
pub(crate) fn wood_stairs(dir: u8) -> BlockType {
    [
        BlockType::WoodStairsEast,
        BlockType::WoodStairs,
        BlockType::WoodStairsWest,
        BlockType::WoodStairsNorth,
    ][dir as usize % 4]
}

/// Cobblestone stairs ascending towards world direction `dir`.
pub(crate) fn cobble_stairs(dir: u8) -> BlockType {
    [
        BlockType::CobblestoneStairsEast,
        BlockType::CobblestoneStairs,
        BlockType::CobblestoneStairsWest,
        BlockType::CobblestoneStairsNorth,
    ][dir as usize % 4]
}

/// Direction index of a unit step.
pub(crate) fn dir_of(dx: i32, dz: i32) -> u8 {
    DIRS.iter().position(|&d| d == (dx.signum(), dz.signum())).unwrap_or(0) as u8
}

/// The eight cells around a spiral staircase's post, in walking order.
const RING: [(i32, i32); 8] = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)];

/// A spiral staircase around a post at `(x, z)`. A player standing at `y0`
/// can climb to stand at `y1`; the shaft is cleared up to `clear_to`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spiral(
    canvas: &mut Canvas,
    x: i32,
    z: i32,
    y0: i32,
    y1: i32,
    clear_to: i32,
    stairs: fn(u8) -> BlockType,
    post: BlockType,
) {
    if !canvas.touches(&Rect::around(x, z, 1)) {
        return;
    }
    for y in y0..=clear_to {
        for (dx, dz) in RING {
            canvas.set(x + dx, y, z + dz, BlockType::Air);
        }
        if y < y1 {
            canvas.set(x, y, z, post);
        }
    }
    for y in y0..y1 {
        let j = (y - y0) as usize;
        let (cx, cz) = RING[j % 8];
        let (nx, nz) = RING[(j + 1) % 8];
        canvas.set(x + cx, y, z + cz, stairs(dir_of(nx - cx, nz - cz)));
    }
}

// ── Randomness helpers ─────────────────────────────────────────────────── //

/// Deterministic per-block chance in `0..1000`.
pub(crate) fn chance(generator: &ChunkGenerator, x: i32, y: i32, z: i32, stream: u32, permille: u32) -> bool {
    generator.hash3(x, y, z, stream) % 1000 < permille
}

/// Smooth value noise in `[-1, 1]` from the coordinate hash.
pub(crate) fn value_noise(generator: &ChunkGenerator, x: f32, z: f32, scale: f32, stream: u32) -> f32 {
    let (fx, fz) = (x / scale, z / scale);
    let (ix, iz) = (fx.floor() as i32, fz.floor() as i32);
    let (tx, tz) = (fx - ix as f32, fz - iz as f32);
    let (sx, sz) = (tx * tx * (3.0 - 2.0 * tx), tz * tz * (3.0 - 2.0 * tz));
    let at = |dx: i32, dz: i32| {
        (generator.hash2(ix + dx, iz + dz, stream) >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    };
    let a = at(0, 0) + (at(1, 0) - at(0, 0)) * sx;
    let b = at(0, 1) + (at(1, 1) - at(0, 1)) * sx;
    a + (b - a) * sz
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::generation::{GenerationConfig, QualityLevel, WorldPreset};

    fn realms(seed: u32) -> ChunkGenerator {
        ChunkGenerator::with_config(seed, GenerationConfig::for_preset(WorldPreset::Continents, QualityLevel::Low))
    }

    fn chunk_hash(chunk: &Chunk) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for x in 0..CHUNK_SIZE {
            for z in 0..CHUNK_SIZE {
                for y in 0..WORLD_HEIGHT {
                    hash = (hash ^ u64::from(chunk.get_block(x, y, z).id())).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
        hash
    }

    fn first(generator: &ChunkGenerator, name: &str) -> [i32; 3] {
        generator
            .locate_structures(0, 0, 3000)
            .into_iter()
            .find(|(n, _)| n.starts_with(name))
            .unwrap_or_else(|| panic!("no {name} within 3000 blocks"))
            .1
    }

    /// Counts blocks of the given kinds in the chunks around a point.
    fn count_near(generator: &ChunkGenerator, p: [i32; 3], radius: i32, wanted: &[BlockType]) -> usize {
        let mut count = 0;
        for cx in (p[0] - radius).div_euclid(CHUNK_SIZE)..=(p[0] + radius).div_euclid(CHUNK_SIZE) {
            for cz in (p[2] - radius).div_euclid(CHUNK_SIZE)..=(p[2] + radius).div_euclid(CHUNK_SIZE) {
                let chunk = generator.generate_chunk(cx, cz);
                for x in 0..CHUNK_SIZE {
                    for z in 0..CHUNK_SIZE {
                        for y in 1..WORLD_HEIGHT {
                            count += usize::from(wanted.contains(&chunk.get_block(x, y, z)));
                        }
                    }
                }
            }
        }
        count
    }

    #[test]
    fn realms_worlds_hold_every_layer_of_structures() {
        let generator = realms(12345);
        let found = generator.locate_structures(0, 0, 3000);
        for name in ["village", "mineshaft", "deep city", "grand cavern", "watchtower", "lighthouse"] {
            assert!(
                found.iter().any(|(n, _)| n.contains(name)),
                "no {name} within 3000 blocks: {found:?}"
            );
        }
        assert!(ChunkGenerator::new(12345).locate_structures(0, 0, 3000).is_empty());
    }

    #[test]
    fn structure_chunks_do_not_depend_on_generation_order() {
        // Chunks around a village and a deep city, generated by a fresh
        // generator and by one whose plan cache was warmed in another order.
        let warm = realms(12345);
        let village = first(&warm, "village");
        let city = first(&warm, "deep city");
        let mut keys = Vec::new();
        for p in [village, city] {
            for dx in -2..=2 {
                keys.push((p[0].div_euclid(CHUNK_SIZE) + dx * 2, p[2].div_euclid(CHUNK_SIZE) + dx));
            }
        }
        let expected: Vec<u64> = keys.iter().rev().map(|&(cx, cz)| chunk_hash(&warm.generate_chunk(cx, cz))).collect();
        for (i, &(cx, cz)) in keys.iter().enumerate() {
            let fresh = realms(12345);
            assert_eq!(chunk_hash(&fresh.generate_chunk(cx, cz)), expected[keys.len() - 1 - i], "chunk ({cx}, {cz})");
        }
    }

    #[test]
    fn villages_are_built_from_houses() {
        let generator = realms(12345);
        let village = first(&generator, "village");
        let built = count_near(&generator, village, 24, &[BlockType::Planks, BlockType::Sandstone, BlockType::Terracotta]);
        let lights = count_near(&generator, village, 24, &[BlockType::Lamp]);
        assert!(built > 100, "village at {village:?} has only {built} wall blocks");
        assert!(lights >= 3, "village at {village:?} has only {lights} lamps");
    }

    #[test]
    fn deep_cities_are_hollow_lit_and_built() {
        let generator = realms(12345);
        let [x, floor, z] = first(&generator, "deep city");
        let chunk = generator.generate_chunk(x.div_euclid(CHUNK_SIZE), z.div_euclid(CHUNK_SIZE));
        let (lx, lz) = (x.rem_euclid(CHUNK_SIZE), z.rem_euclid(CHUNK_SIZE));
        // The ziggurat stands on the plaza and the vault above it is open.
        assert!(chunk.get_block(lx, floor, lz).is_solid());
        assert_eq!(chunk.get_block(lx, floor + 14, lz), BlockType::Air);
        let glow = count_near(&generator, [x, floor, z], 30, &[BlockType::GlowCrystal, BlockType::Lamp]);
        assert!(glow > 20, "deep city at ({x}, {z}) is dark: {glow}");
    }

    #[test]
    fn mine_entrances_lead_down_a_spiral_staircase() {
        let generator = realms(12345);
        let [x, y, z] = first(&generator, "mineshaft (with headframe)");
        let chunk = generator.generate_chunk(x.div_euclid(CHUNK_SIZE), z.div_euclid(CHUNK_SIZE));
        let (lx, lz) = (x.rem_euclid(CHUNK_SIZE), z.rem_euclid(CHUNK_SIZE));
        let ground = generator.get_terrain_height_pub(x, z);
        assert_eq!(chunk.get_block(lx, ground + 5, lz), BlockType::Lamp, "no headframe lamp");
        // The post runs from the room up to the headframe, ringed by steps.
        for py in y..ground {
            assert_eq!(chunk.get_block(lx, py, lz), BlockType::Wood, "shaft post broken at y={py}");
        }
        let steps = (y..ground)
            .filter(|&py| {
                RING.iter().any(|&(dx, dz)| {
                    let (sx, sz) = (x + dx, z + dz);
                    (sx.div_euclid(CHUNK_SIZE), sz.div_euclid(CHUNK_SIZE)) == (x.div_euclid(CHUNK_SIZE), z.div_euclid(CHUNK_SIZE))
                        && chunk.get_block(sx.rem_euclid(CHUNK_SIZE), py, sz.rem_euclid(CHUNK_SIZE)).shape()
                            == crate::core::block::BlockShape::Stairs
                })
            })
            .count();
        assert!(steps > 0, "no stairs in the shaft");
    }
}
