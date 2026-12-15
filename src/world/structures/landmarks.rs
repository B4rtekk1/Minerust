//! Lone surface landmarks.
//!
//! - **Watchtower**: a mossy stone tower with a spiral staircase, landings,
//!   arrow slits and battlements; half of them are crumbling ruins.
//! - **Pyramid**: a stepped sandstone pyramid with a lit burial chamber and
//!   a pit down to a hidden treasure vault.
//! - **Jungle temple**: three overgrown tiers of mossy stone hung with vines.
//! - **Stone circle**: standing stones, some fallen, some joined by lintels,
//!   around a glowing altar.
//! - **Witch hut**: a plank hut on log stilts above the swamp.
//! - **Lighthouse**: a striped round tower with a glazed lantern room.
//! - **Fossil**: a giant skeleton half buried in the ground.
//! - **Cenote**: a sinkhole with vine-hung, mossy walls and a pool far below.

use std::f32::consts::TAU;

use super::{
    Body, Canvas, Frame, Plan, Rect, SurfaceKind, chance, cobble_stairs, dry, site_relief, spiral,
    value_noise, wood_stairs,
};
use crate::constants::SEA_LEVEL;
use crate::core::block::BlockType;
use crate::world::generator::{ChunkGenerator, Rng};

#[derive(Clone, Copy, Debug)]
struct Stone {
    x: i32,
    z: i32,
    ground: i32,
    height: i32,
    fallen: bool,
    /// Second block along this world direction (wide stones and fallen ones).
    along: (i32, i32),
    wide: bool,
}

pub(crate) struct Landmark {
    kind: SurfaceKind,
    x: i32,
    /// Ground level at the anchor.
    y: i32,
    z: i32,
    rot: u8,
    size: i32,
    height: i32,
    variant: u32,
    stream: u32,
    stones: Vec<Stone>,
    /// Lintels joining stones `a` and `b` at height `y`.
    lintels: Vec<(usize, usize, i32)>,
}

pub(crate) fn plan(generator: &ChunkGenerator, kind: SurfaceKind, x: i32, z: i32, seed: u64) -> Option<Plan> {
    let mut rng = Rng(seed | 1);
    let rot = rng.below(4) as u8;
    let variant = rng.next() as u32;
    let stream = rng.next() as u32;
    let mut landmark = Landmark {
        kind,
        x,
        y: 0,
        z,
        rot,
        size: 0,
        height: 0,
        variant,
        stream,
        stones: Vec::new(),
        lintels: Vec::new(),
    };
    let flat = |r: i32, tolerance: i32| site_relief(generator, x, z, r).filter(|(lo, hi)| hi - lo <= tolerance);
    let reach = match kind {
        SurfaceKind::Watchtower => {
            flat(4, 9)?;
            landmark.y = dry(generator, x, z)?;
            landmark.height = 13 + rng.below(10) as i32;
            6
        }
        SurfaceKind::Pyramid => {
            landmark.size = 9 + rng.below(4) as i32;
            flat(landmark.size, 10)?;
            landmark.y = dry(generator, x, z)?;
            landmark.size + 6
        }
        SurfaceKind::JungleTemple => {
            flat(7, 10)?;
            landmark.y = dry(generator, x, z)?;
            10
        }
        SurfaceKind::StoneCircle => {
            landmark.size = 7 + rng.below(3) as i32;
            flat(landmark.size, 10)?;
            landmark.y = dry(generator, x, z)?;
            let count = 9 + rng.below(4);
            let mut stones = Vec::new();
            for i in 0..count {
                let a = i as f32 / count as f32 * TAU + (rng.unit() - 0.5) * 0.25;
                let sx = x + (a.cos() * landmark.size as f32).round() as i32;
                let sz = z + (a.sin() * landmark.size as f32).round() as i32;
                let tangent = (-a.sin(), a.cos());
                let along = if tangent.0.abs() > tangent.1.abs() {
                    (tangent.0.signum() as i32, 0)
                } else {
                    (0, tangent.1.signum() as i32)
                };
                stones.push(Stone {
                    x: sx,
                    z: sz,
                    ground: generator.sample_column(sx, sz).surface(),
                    height: 3 + rng.below(3) as i32,
                    fallen: rng.below(6) == 0,
                    along,
                    wide: rng.below(3) == 0,
                });
            }
            for i in (0..stones.len()).step_by(2) {
                let j = (i + 1) % stones.len();
                let (a, b) = (stones[i], stones[j]);
                if !a.fallen && !b.fallen && a.height >= 4 && b.height >= 4 && rng.below(2) == 0 {
                    let top = (a.ground + a.height).max(b.ground + b.height);
                    stones[i].height = top - a.ground;
                    stones[j].height = top - b.ground;
                    landmark.lintels.push((i, j, top + 1));
                }
            }
            landmark.stones = stones;
            landmark.size + 3
        }
        SurfaceKind::WitchHut => {
            let mut ground = i32::MIN;
            for (dx, dz) in [(0, 0), (4, 4), (-4, 4), (4, -4), (-4, -4)] {
                let s = generator.sample_column(x + dx, z + dz).surface();
                if s < SEA_LEVEL - 4 {
                    return None;
                }
                ground = ground.max(s);
            }
            landmark.y = ground.max(SEA_LEVEL - 1) + 3;
            7
        }
        SurfaceKind::Lighthouse => {
            // On the shore: dry footing, but close to the sea.
            let mut lo = i32::MAX;
            let mut hi = i32::MIN;
            for (dx, dz) in [(0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)] {
                let s = generator.sample_column(x + dx, z + dz).surface();
                lo = lo.min(s);
                hi = hi.max(s);
            }
            if lo < SEA_LEVEL || hi - lo > 4 {
                return None;
            }
            landmark.y = hi;
            landmark.height = 17 + rng.below(7) as i32;
            5
        }
        SurfaceKind::Fossil => {
            landmark.y = dry(generator, x, z)?;
            landmark.size = 9 + rng.below(6) as i32;
            landmark.height = rng.below(3) as i32;
            landmark.size + 5
        }
        SurfaceKind::Cenote => {
            flat(8, 12)?;
            landmark.y = dry(generator, x, z)?;
            if landmark.y < SEA_LEVEL + 6 {
                return None;
            }
            landmark.size = 45 + rng.below(30) as i32; // radius × 10
            landmark.height = (landmark.y - 22 - rng.below(10) as i32).max(26);
            if landmark.height > landmark.y - 12 {
                return None;
            }
            (landmark.size as f32 * 0.16) as i32 + 4
        }
        SurfaceKind::Village => return None,
    };
    let area = Rect::around(x, z, reach);
    let name = match kind {
        SurfaceKind::Watchtower if landmark.variant % 2 == 0 => "ruined watchtower",
        SurfaceKind::Watchtower => "watchtower",
        SurfaceKind::Pyramid => "pyramid",
        SurfaceKind::JungleTemple => "jungle temple",
        SurfaceKind::StoneCircle => "stone circle",
        SurfaceKind::WitchHut => "witch hut",
        SurfaceKind::Lighthouse => "lighthouse",
        SurfaceKind::Fossil => "fossil",
        SurfaceKind::Cenote => "cenote",
        SurfaceKind::Village => "village",
    };
    let anchor = [x, landmark.y + 1, z];
    Some(Plan { name, anchor, area, footprints: vec![area], body: Body::Landmark(landmark) })
}

impl Landmark {
    fn frame(&self, dy: i32) -> Frame {
        Frame { x: self.x, y: self.y + dy, z: self.z, rot: self.rot }
    }

    pub fn draw(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        match self.kind {
            SurfaceKind::Watchtower => self.watchtower(generator, canvas),
            SurfaceKind::Pyramid => self.pyramid(generator, canvas),
            SurfaceKind::JungleTemple => self.jungle_temple(generator, canvas),
            SurfaceKind::StoneCircle => self.stone_circle(generator, canvas),
            SurfaceKind::WitchHut => self.witch_hut(canvas),
            SurfaceKind::Lighthouse => self.lighthouse(canvas),
            SurfaceKind::Fossil => self.fossil(canvas),
            SurfaceKind::Cenote => self.cenote(generator, canvas),
            SurfaceKind::Village => {}
        }
    }

    fn mossy(&self, generator: &ChunkGenerator, x: i32, y: i32, z: i32, moss: u32) -> BlockType {
        let h = generator.hash3(x, y, z, self.stream) % 100;
        if h < moss {
            BlockType::MossyStone
        } else if h < moss + 8 {
            BlockType::Stone
        } else {
            BlockType::Cobblestone
        }
    }

    fn watchtower(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        let f = self.frame(1);
        let h = self.height;
        let ruined = self.variant % 2 == 0;
        f.fill(canvas, -4, 0, -4, 4, h + 3, 4, BlockType::Air);
        f.foundation(canvas, -3, -3, 3, 3, BlockType::Cobblestone, BlockType::Cobblestone);
        for u in -3i32..=3 {
            for v in -3i32..=3 {
                let edge = u.abs() == 3 || v.abs() == 3;
                let corner = u.abs() == 3 && v.abs() == 3;
                for dy in 0..h + 2 {
                    let (x, y, z) = f.pos(u, dy, v);
                    if ruined && dy > h - 7 && chance(generator, x, y, z, 0x7a11, (dy - (h - 7)) as u32 * 120) {
                        continue;
                    }
                    if !edge {
                        let border = u.abs() == 2 || v.abs() == 2;
                        if border && dy % 5 == 4 && dy < h {
                            canvas.set(x, y, z, BlockType::Planks);
                        }
                        continue;
                    }
                    if dy >= h && (dy == h + 1 && !corner || (u + v) & 1 == 1) {
                        continue;
                    }
                    let slit = !corner && (u == 0 || v == 0) && dy % 4 == 2;
                    let door = v == -3 && u == 0 && dy < 2;
                    if !(slit || door) {
                        canvas.set(x, y, z, self.mossy(generator, x, y, z, 35));
                    }
                }
            }
        }
        let (x, y, z) = f.pos(0, 0, 0);
        spiral(canvas, x, z, y, y + h, y + h, cobble_stairs, BlockType::Wood);
        if !ruined {
            canvas.set(x, y + h, z, BlockType::Lamp);
            for (u, v) in [(-3, -3), (3, -3), (-3, 3), (3, 3)] {
                f.set(canvas, u, h + 2, v, BlockType::Lamp);
            }
        } else {
            // Rubble around the foot of the ruin.
            for u in -6i32..=6 {
                for v in -6i32..=6 {
                    let (rx, _, rz) = f.pos(u, 0, v);
                    if u.abs() <= 3 && v.abs() <= 3 || canvas.get(rx, 1, rz).is_none() {
                        continue;
                    }
                    let ground = canvas.surface(generator, rx, rz);
                    if chance(generator, rx, ground, rz, 0x7a12, 90) {
                        canvas.set(rx, ground + 1, rz, self.mossy(generator, rx, ground, rz, 45));
                    }
                }
            }
        }
    }

    fn pyramid(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        let f = self.frame(1);
        let hw = self.size;
        f.foundation(canvas, -hw, -hw, hw, hw, BlockType::Sandstone, BlockType::Sandstone);
        for k in 0..=hw {
            let half = hw - k;
            for u in -half..=half {
                for v in -half..=half {
                    let rim = u.abs() == half || v.abs() == half;
                    let block = match k % 5 {
                        2 if rim => BlockType::Terracotta,
                        4 if rim => BlockType::RedTerracotta,
                        _ => BlockType::Sandstone,
                    };
                    f.set(canvas, u, k, v, block);
                }
            }
        }
        f.set(canvas, 0, hw + 1, 0, BlockType::GlowCrystal);
        // Burial chamber.
        f.fill(canvas, -3, 1, -3, 3, 5, 3, BlockType::Air);
        for u in -3i32..=3 {
            for v in -3i32..=3 {
                let block = if (u + v) & 1 == 0 { BlockType::Terracotta } else { BlockType::Sandstone };
                f.set(canvas, u, 0, v, if u == 0 && v == 0 { BlockType::RedTerracotta } else { block });
            }
        }
        for (u, v) in [(-3, -3), (3, -3), (-3, 3), (3, 3)] {
            for dy in 1..5 {
                f.set(canvas, u, dy, v, BlockType::Sandstone);
            }
            f.set(canvas, u, 5, v, BlockType::Glowstone);
        }
        for (u, v) in [(-4, 0), (4, 0), (0, 4)] {
            f.set(canvas, u, 3, v, BlockType::Glowstone);
        }
        f.set(canvas, 0, 1, 0, BlockType::Calcite);
        f.set(canvas, 0, 2, 0, BlockType::GlowCrystal);
        for (u, v) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
            f.set(canvas, u, 1, v, BlockType::GoldOre);
        }
        // Entrance passage, cleared of drifting sand outside.
        f.fill(canvas, -1, 1, -hw - 4, 1, 3, -4, BlockType::Air);
        f.fill(canvas, -1, 0, -hw - 4, 1, 0, -hw - 1, BlockType::Air);
        f.set(canvas, -2, 4, -hw + 3, BlockType::Glowstone);
        f.set(canvas, 2, 4, -hw + 3, BlockType::Glowstone);
        // Pit to a hidden vault.
        f.fill(canvas, -3, -11, -1, 3, -6, 5, BlockType::Sandstone);
        f.fill(canvas, -2, -10, 0, 2, -8, 4, BlockType::Air);
        f.fill(canvas, 0, -7, 2, 0, 0, 2, BlockType::Air);
        f.set(canvas, 0, -6, 4, BlockType::Glowstone);
        for (u, v, block) in [
            (-2, 0, BlockType::GoldOre),
            (2, 0, BlockType::GoldOre),
            (-2, 4, BlockType::GoldOre),
            (2, 4, BlockType::DiamondOre),
            (0, 4, BlockType::Amethyst),
        ] {
            f.set(canvas, u, -10, v, block);
        }
        let _ = generator;
    }

    fn jungle_temple(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        let f = self.frame(1);
        f.fill(canvas, -8, 0, -8, 8, 13, 8, BlockType::Air);
        f.foundation(canvas, -7, -7, 7, 7, BlockType::MossyStone, BlockType::Cobblestone);
        let tiers = [(7, 0, 5), (5, 5, 3), (3, 8, 3)];
        for &(half, base, rows) in &tiers {
            for u in -half..=half {
                for v in -half..=half {
                    for dy in base..base + rows {
                        let (x, y, z) = f.pos(u, dy, v);
                        canvas.set(x, y, z, self.mossy(generator, x, y, z, 45));
                    }
                }
            }
            // Vines spilling over the tier edges.
            for u in -half - 1..=half + 1 {
                for v in -half - 1..=half + 1 {
                    if u.abs() != half + 1 && v.abs() != half + 1 {
                        continue;
                    }
                    let (x, y, z) = f.pos(u, base + rows - 1, v);
                    if !chance(generator, x, y, z, 0x9119, 320) {
                        continue;
                    }
                    let length = 1 + (generator.hash3(x, y, z, 0x911a) % 4) as i32;
                    for i in 0..length {
                        if f.get(canvas, u, base + rows - 1 - i, v) == Some(BlockType::Air) {
                            f.set(canvas, u, base + rows - 1 - i, v, BlockType::Leaves);
                        }
                    }
                }
            }
        }
        f.fill(canvas, -2, 11, -2, 2, 11, 2, BlockType::MossyStone);
        f.set(canvas, 0, 12, 0, BlockType::GlowCrystal);
        // Pillared hall inside the lowest tier.
        f.fill(canvas, -5, 1, -5, 5, 3, 5, BlockType::Air);
        for (u, v) in [(-3, -3), (3, -3), (-3, 3), (3, 3)] {
            for dy in 1..=3 {
                f.set(canvas, u, dy, v, BlockType::Cobblestone);
            }
        }
        f.fill(canvas, -1, 1, -8, 1, 3, -6, BlockType::Air);
        for w in -2..=2 {
            f.set(canvas, w, 0, -8, cobble_stairs(f.dir(1)));
        }
        f.set(canvas, 0, 1, 3, BlockType::MossyStone);
        f.set(canvas, 0, 2, 3, BlockType::GlowCrystal);
        for (u, v) in [(-1, 3), (1, 3)] {
            f.set(canvas, u, 1, v, BlockType::GoldOre);
        }
        for (u, v) in [(-6, 0), (6, 0), (0, 6), (-6, 3), (6, 3)] {
            f.set(canvas, u, 2, v, BlockType::Glowstone);
        }
    }

    fn stone_circle(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        let pale = self.variant % 3 == 0;
        let stone = |x: i32, y: i32, z: i32| {
            if pale {
                if generator.hash3(x, y, z, 0x5101) % 4 == 0 { BlockType::Stone } else { BlockType::Calcite }
            } else if generator.hash3(x, y, z, 0x5101) % 3 == 0 {
                BlockType::MossyStone
            } else {
                BlockType::Stone
            }
        };
        for s in &self.stones {
            if s.fallen {
                for k in 0..s.height {
                    let (x, z) = (s.x + s.along.0 * k, s.z + s.along.1 * k);
                    if canvas.get(x, 1, z).is_some() {
                        let ground = canvas.surface(generator, x, z);
                        canvas.set(x, ground + 1, z, stone(x, ground + 1, z));
                    }
                }
                continue;
            }
            let width = if s.wide { 2 } else { 1 };
            for k in 0..width {
                let (x, z) = (s.x + s.along.0 * k, s.z + s.along.1 * k);
                for y in s.ground - 1..=s.ground + s.height {
                    canvas.set(x, y, z, stone(x, y, z));
                }
            }
        }
        for &(a, b, y) in &self.lintels {
            let (a, b) = (self.stones[a], self.stones[b]);
            let steps = (b.x - a.x).abs().max((b.z - a.z).abs()).max(1);
            for i in 0..=steps {
                let x = a.x + ((b.x - a.x) as f32 * i as f32 / steps as f32).round() as i32;
                let z = a.z + ((b.z - a.z) as f32 * i as f32 / steps as f32).round() as i32;
                canvas.set(x, y, z, stone(x, y, z));
            }
        }
        // Altar.
        for dx in -1i32..=1 {
            for dz in -1i32..=1 {
                let (x, z) = (self.x + dx, self.z + dz);
                if canvas.get(x, 1, z).is_none() {
                    continue;
                }
                let ground = canvas.surface(generator, x, z);
                let block = if dx == 0 && dz == 0 { BlockType::MossyStone } else { BlockType::CobblestoneSlab };
                canvas.set(x, ground + 1, z, block);
                canvas.foundation(x, ground, z, 3, BlockType::Cobblestone);
            }
        }
        let ground = canvas.surface(generator, self.x, self.z);
        canvas.set(self.x, ground + 2, self.z, BlockType::GlowCrystal);
    }

    fn witch_hut(&self, canvas: &mut Canvas) {
        let f = self.frame(0);
        f.fill(canvas, -4, 0, -3, 4, 8, 6, BlockType::Air);
        f.fill(canvas, -3, -1, -2, 3, -1, 5, BlockType::Planks);
        for (u, v) in [(-3, -2), (3, -2), (-3, 5), (3, 5)] {
            let (x, y, z) = f.pos(u, -2, v);
            canvas.foundation(x, y, z, 16, BlockType::Wood);
        }
        for u in -3i32..=3 {
            for v in 0i32..=5 {
                let edge = u.abs() == 3 || v == 0 || v == 5;
                if !edge {
                    continue;
                }
                let corner = u.abs() == 3 && (v == 0 || v == 5);
                for dy in 0..3 {
                    let window = !corner && dy == 1 && (u.abs() == 3 && (v == 2 || v == 3) || v == 5 && u == 0);
                    let block = if corner {
                        BlockType::Wood
                    } else if window {
                        BlockType::Glass
                    } else {
                        BlockType::Planks
                    };
                    f.set(canvas, u, dy, v, block);
                }
            }
        }
        f.set(canvas, 0, 0, 0, BlockType::Air);
        f.set(canvas, 0, 1, 0, BlockType::Air);
        f.fill(canvas, -2, 3, 1, 2, 3, 4, BlockType::Planks);
        f.gable(canvas, -3, 3, 0, 5, 3, wood_stairs, BlockType::WoodSlab, Some(BlockType::Planks));
        // Porch posts and furnishing.
        for u in [-3, 3] {
            for dy in 0..2 {
                f.set(canvas, u, dy, -2, BlockType::Wood);
            }
        }
        f.set(canvas, 0, 2, 3, BlockType::Lamp);
        f.set(canvas, 2, 0, 4, BlockType::BrownMushroomBlock);
        f.set(canvas, -2, 0, 4, BlockType::RedMushroomBlock);
        f.set(canvas, -2, 1, 4, BlockType::GlowCrystal);
        f.set(canvas, 2, 0, 1, BlockType::Planks);
    }

    fn lighthouse(&self, canvas: &mut Canvas) {
        let h = self.height;
        let f = self.frame(1);
        let (cx, base, cz) = f.pos(0, 0, 0);
        let disc = |canvas: &mut Canvas, dy: i32, r_in: f32, r_out: f32, block: BlockType| {
            for dx in -4i32..=4 {
                for dz in -4i32..=4 {
                    let d = ((dx * dx + dz * dz) as f32).sqrt();
                    if d > r_in && d <= r_out {
                        canvas.set(cx + dx, base + dy, cz + dz, block);
                    }
                }
            }
        };
        disc(canvas, 0, -1.0, 4.6, BlockType::Air);
        for dy in 0..h + 7 {
            disc(canvas, dy, -1.0, 4.6, BlockType::Air);
        }
        for dx in -3i32..=3 {
            for dz in -3i32..=3 {
                if ((dx * dx + dz * dz) as f32).sqrt() <= 3.6 {
                    canvas.set(cx + dx, base - 1, cz + dz, BlockType::Cobblestone);
                    canvas.foundation(cx + dx, base - 2, cz + dz, 12, BlockType::Cobblestone);
                }
            }
        }
        for dy in 0..3 {
            disc(canvas, dy, 2.6, 3.6, BlockType::Cobblestone);
        }
        for dy in 0..h {
            let block = if (dy / 3) % 2 == 0 { BlockType::Calcite } else { BlockType::Bricks };
            disc(canvas, dy, 1.5, 2.6, block);
        }
        for dy in [6, 11, 16] {
            if dy < h - 1 {
                for (u, v) in [(2, 0), (-2, 0), (0, 2)] {
                    f.set(canvas, u, dy, v, BlockType::Glass);
                }
            }
        }
        for dy in 0..2 {
            f.set(canvas, 0, dy, -2, BlockType::Air);
            f.set(canvas, 0, dy, -3, BlockType::Air);
        }
        disc(canvas, h - 1, 1.5, 3.6, BlockType::Bricks);
        for dx in -4i32..=4 {
            for dz in -4i32..=4 {
                let d = ((dx * dx + dz * dz) as f32).sqrt();
                if d > 2.9 && d <= 3.6 && (dx + dz) & 1 == 0 {
                    canvas.set(cx + dx, base + h, cz + dz, BlockType::CobblestoneSlab);
                }
            }
        }
        spiral(canvas, cx, cz, base, base + h, base + h + 2, cobble_stairs, BlockType::Cobblestone);
        for dy in h..h + 3 {
            disc(canvas, dy, 1.5, 2.6, BlockType::Glass);
        }
        canvas.set(cx, base + h, cz, BlockType::Glowstone);
        canvas.set(cx, base + h + 1, cz, BlockType::Lamp);
        disc(canvas, h + 3, -1.0, 2.6, BlockType::Bricks);
        disc(canvas, h + 4, -1.0, 1.5, BlockType::Bricks);
        canvas.set(cx, base + h + 5, cz, BlockType::Lamp);
    }

    fn fossil(&self, canvas: &mut Canvas) {
        let f = self.frame(-(self.height));
        let length = self.size;
        let bone = BlockType::Calcite;
        for u in 0..=length {
            f.set(canvas, u, 2, 0, bone);
        }
        for u in length + 1..length + 4 {
            f.set(canvas, u, 1, 0, bone);
        }
        let mid = length as f32 / 2.0;
        for u in (2..length - 1).step_by(2) {
            let taper = 1.0 - ((u as f32 - mid) / mid).powi(2) * 0.5;
            let r = 3.4 * taper;
            for side in [-1.0f32, 1.0] {
                for k in 0..=10 {
                    let a = k as f32 / 10.0 * 2.2;
                    let v = (side * r * a.sin()).round() as i32;
                    let dy = (2.0 + r * a.cos() - r).round() as i32;
                    f.set(canvas, u, dy, v, bone);
                }
            }
        }
        // Skull with empty eye sockets.
        f.fill(canvas, -4, 1, -1, -1, 3, 1, bone);
        f.set(canvas, -4, 2, -1, BlockType::Air);
        f.set(canvas, -4, 2, 1, BlockType::Air);
        f.fill(canvas, -6, 1, 0, -5, 1, 0, bone);
    }

    fn cenote(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        let r0 = self.size as f32 / 10.0;
        let (top, bottom) = (self.y, self.height);
        let water = bottom + 4;
        let rect = Rect::around(self.x, self.z, (r0 * 1.6) as i32 + 3);
        for (x, z) in canvas.columns(&rect) {
            let d = (((x - self.x).pow(2) + (z - self.z).pow(2)) as f32).sqrt();
            let wobble = value_noise(generator, x as f32, z as f32, 5.0, self.stream);
            let radius = |y: i32| {
                let frac = ((top - y) as f32 / (top - bottom) as f32).clamp(0.0, 1.0);
                r0 * (1.0 + 0.5 * frac) + wobble * 1.1
            };
            for y in bottom - 1..=top + 4 {
                let r = radius(y);
                if d < r {
                    let block = if y == bottom - 1 {
                        if generator.hash3(x, y, z, self.stream) % 3 == 0 { BlockType::Clay } else { BlockType::Gravel }
                    } else if y <= water {
                        BlockType::Water
                    } else {
                        BlockType::Air
                    };
                    canvas.set(x, y, z, block);
                } else if d < r + 1.6 && y <= top {
                    if y <= water + 1 {
                        canvas.fill_soft(x, y, z, BlockType::MossyStone);
                    } else if canvas.get(x, y, z).is_some_and(|b| b.is_stone_like() || b == BlockType::Dirt) {
                        let h = generator.hash3(x, y, z, self.stream ^ 0xc3) % 100;
                        let lining = if h < 3 {
                            BlockType::Shroomlight
                        } else if h < 45 {
                            BlockType::Moss
                        } else {
                            BlockType::MossyStone
                        };
                        canvas.set(x, y, z, lining);
                    }
                }
            }
            // Vines down the walls from the rim.
            let rim = radius(top);
            if d < rim && d >= rim - 1.3 {
                let h = generator.hash2(x, z, self.stream ^ 0x7177);
                if h % 100 < 50 {
                    let length = 3 + (h >> 8) as i32 % 10;
                    for y in (top - length).max(water + 2)..=top {
                        canvas.set(x, y, z, BlockType::Leaves);
                    }
                }
            }
        }
    }
}
