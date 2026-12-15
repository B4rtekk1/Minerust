//! Villages.
//!
//! A village grows from a roofed well along up to four gravel streets.
//! Houses line both sides of every street with their doors facing it: small
//! cottages, larger halls, fenced fields with an irrigation channel and the
//! odd watchtower with a spiral staircase. Lamp posts light the streets and
//! streets cross rivers on plank bridges. Materials follow the biome:
//! timber-framed plank cottages in temperate land, stone-based cabins in
//! the north, terracotta in the savanna and flat-roofed sandstone in the
//! desert.

use super::{
    Body, Canvas, DIRS, Frame, Plan, Rect, chance, cobble_stairs, site_relief, spiral,
    wood_stairs,
};
use crate::constants::SEA_LEVEL;
use crate::core::biome::Biome;
use crate::core::block::BlockType;
use crate::world::generator::{ChunkGenerator, Rng};

#[derive(Clone, Copy)]
struct Style {
    wall: BlockType,
    lower: BlockType,
    frame: BlockType,
    floor: BlockType,
    foundation: BlockType,
    path: BlockType,
    stairs: fn(u8) -> BlockType,
    ridge: BlockType,
    flat_roof: Option<BlockType>,
    post: BlockType,
}

fn style(biome: Biome) -> Style {
    let timber = Style {
        wall: BlockType::Planks,
        lower: BlockType::Planks,
        frame: BlockType::Wood,
        floor: BlockType::Planks,
        foundation: BlockType::Cobblestone,
        path: BlockType::Gravel,
        stairs: wood_stairs,
        ridge: BlockType::WoodSlab,
        flat_roof: None,
        post: BlockType::Wood,
    };
    match biome {
        Biome::Taiga | Biome::OldGrowthTaiga | Biome::Tundra | Biome::SnowyPeaks | Biome::Mountains => Style {
            lower: BlockType::Cobblestone,
            frame: BlockType::Wood,
            stairs: cobble_stairs,
            ridge: BlockType::CobblestoneSlab,
            ..timber
        },
        Biome::Savanna => Style {
            wall: BlockType::Terracotta,
            lower: BlockType::Terracotta,
            path: BlockType::Gravel,
            ..timber
        },
        Biome::Desert | Biome::Badlands => Style {
            wall: BlockType::Sandstone,
            lower: BlockType::Sandstone,
            frame: BlockType::Sandstone,
            floor: BlockType::Sandstone,
            foundation: BlockType::Sandstone,
            path: BlockType::Gravel,
            stairs: cobble_stairs,
            ridge: BlockType::Sandstone,
            flat_roof: Some(BlockType::Sandstone),
            post: BlockType::Sandstone,
        },
        Biome::CherryGrove => Style {
            frame: BlockType::CherryLog,
            ..timber
        },
        _ => timber,
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Cottage,
    Hall,
    Field,
    Tower,
}

#[derive(Clone, Copy)]
struct Building {
    kind: Kind,
    /// Local `u` runs along the street, `v` away from it; the door is at
    /// `v = 0`, facing `−v`.
    frame: Frame,
    w: i32,
    d: i32,
    hash: u32,
}

impl Building {
    fn rect(&self) -> Rect {
        self.frame.rect(-1, -1, self.w, self.d)
    }
}

pub(crate) struct Village {
    x: i32,
    z: i32,
    y: i32,
    style: Style,
    streets: Vec<Rect>,
    buildings: Vec<Building>,
    lamps: Vec<(i32, i32)>,
}

pub(crate) fn plan(generator: &ChunkGenerator, x: i32, z: i32, biome: Biome, seed: u64) -> Option<Plan> {
    // Villages follow rolling terrain: only the core must be dry and not
    // too rugged; every building then checks its own plot.
    let (lo, hi) = site_relief(generator, x, z, 12)?;
    if hi - lo > 12 {
        return None;
    }
    let mut rng = Rng(seed | 1);
    let y = generator.sample_column(x, z).surface();
    let style = style(biome);
    let mut streets = Vec::new();
    let mut buildings: Vec<Building> = Vec::new();
    let mut lamps = Vec::new();
    let well = Rect::around(x, z, 3);
    let mut arms = 0;
    for dir in 0..4u8 {
        if rng.below(6) == 0 && arms + (4 - dir as i32) > 2 {
            continue;
        }
        arms += 1;
        let length = 18 + rng.below(22) as i32;
        let (dx, dz) = DIRS[dir as usize];
        let (lx, lz) = DIRS[(dir as usize + 1) % 4];
        let (ex, ez) = (x + dx * length, z + dz * length);
        streets.push(Rect::new(
            (x + dx * 3).min(ex) - lx.abs(),
            (z + dz * 3).min(ez) - lz.abs(),
            (x + dx * 3).max(ex) + lx.abs(),
            (z + dz * 3).max(ez) + lz.abs(),
        ));
        for side in [1i32, -1] {
            let mut t = 5 + rng.below(3) as i32;
            while t < length - 3 {
                let roll = rng.below(100);
                let hash = rng.next() as u32;
                let (kind, w, d) = match roll {
                    0..=44 => (Kind::Cottage, 5 + 2 * rng.below(2) as i32, 5),
                    45..=66 => (Kind::Hall, 7 + 2 * rng.below(2) as i32, 7),
                    67..=86 => (Kind::Field, 7, 7 + 2 * rng.below(2) as i32),
                    _ => (Kind::Tower, 5, 5),
                };
                // The door side (v = 0) faces the street, two blocks out.
                let (fx, fz) = (x + dx * t + lx * side * 3, z + dz * t + lz * side * 3);
                // Local +v points away from the street, local +u along it.
                let away = if side > 0 { (dir + 1) % 4 } else { (dir + 3) % 4 };
                let rot = (away + 3) % 4;
                let mut frame = Frame { x: fx, y: 0, z: fz, rot };
                // Shift so the street-side wall is centred on `t`.
                let (ox, _, oz) = frame.pos(w / 2, 0, 0);
                frame.x += fx - ox;
                frame.z += fz - oz;
                let (cx, _, cz) = frame.pos(w / 2, 0, d / 2);
                let mut building = Building { kind, frame, w, d, hash };
                let rect = building.rect();
                let clear = !rect.grow(1).intersects(&well)
                    && streets.iter().all(|s| !s.intersects(&rect))
                    && buildings.iter().all(|b| !b.rect().grow(1).intersects(&rect));
                let site = clear
                    .then(|| plot_ground(generator, &rect))
                    .flatten()
                    .filter(|&s| (s - y).abs() <= 14 && generator.sample_column(cx, cz).surface() <= s + 3);
                if let Some(s) = site {
                    building.frame.y = s + 1;
                    buildings.push(building);
                    t += w + 2 + rng.below(3) as i32;
                } else {
                    t += 3;
                }
            }
        }
        for k in (6..length).step_by(9) {
            let (px, pz) = (x + dx * k + lx * 2, z + dz * k + lz * 2);
            if buildings.iter().all(|b| !b.rect().contains(px, pz)) {
                lamps.push((px, pz));
            }
        }
    }
    if buildings.len() < 3 {
        return None;
    }
    let mut area = well;
    for street in &streets {
        area = area.union(street);
    }
    for building in &buildings {
        area = area.union(&building.rect().grow(1));
    }
    let footprints = vec![area.grow(2)];
    Some(Plan {
        name: "village",
        anchor: [x, y + 1, z],
        area: area.grow(1),
        footprints,
        body: Body::Village(Box::new(Village { x, z, y, style, streets, buildings, lamps })),
    })
}

/// Floor level for a building plot: the highest dry corner, if the plot is
/// gentle enough for a short foundation.
fn plot_ground(generator: &ChunkGenerator, rect: &Rect) -> Option<i32> {
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for (x, z) in [
        (rect.min_x + 1, rect.min_z + 1),
        (rect.max_x - 1, rect.min_z + 1),
        (rect.min_x + 1, rect.max_z - 1),
        (rect.max_x - 1, rect.max_z - 1),
    ] {
        let s = super::dry(generator, x, z)?;
        lo = lo.min(s);
        hi = hi.max(s);
    }
    (hi - lo <= 4).then_some(hi)
}

impl Village {
    pub fn draw(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        let s = self.style;
        for street in &self.streets {
            for (x, z) in canvas.columns(street) {
                let ground = canvas.surface(generator, x, z);
                if ground < SEA_LEVEL {
                    // Plank bridge over the water.
                    canvas.set(x, SEA_LEVEL, z, BlockType::Planks);
                    for y in SEA_LEVEL + 1..SEA_LEVEL + 4 {
                        canvas.set(x, y, z, BlockType::Air);
                    }
                    continue;
                }
                let path = if chance(generator, x, ground, z, 0x9a11, 120) { BlockType::Dirt } else { s.path };
                canvas.set(x, ground, z, path);
                for y in ground + 1..ground + 4 {
                    canvas.set(x, y, z, BlockType::Air);
                }
            }
        }
        if canvas.touches(&Rect::around(self.x, self.z, 3)) {
            self.well(generator, canvas);
        }
        for &(lx, lz) in &self.lamps {
            if canvas.get(lx, 1, lz).is_none() {
                continue;
            }
            let ground = canvas.surface(generator, lx, lz);
            if ground < SEA_LEVEL {
                continue;
            }
            for dy in 1..=2 {
                canvas.set(lx, ground + dy, lz, s.post);
            }
            canvas.set(lx, ground + 3, lz, BlockType::Lamp);
        }
        for building in &self.buildings {
            if canvas.touches(&building.rect().grow(1)) {
                self.building(generator, canvas, building);
            }
        }
    }

    fn well(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        let s = self.style;
        let y = self.y + 1;
        for dx in -2i32..=2 {
            for dz in -2i32..=2 {
                let (x, z) = (self.x + dx, self.z + dz);
                let ground = canvas.surface(generator, x, z);
                let rim = dx.abs() == 2 || dz.abs() == 2;
                canvas.foundation(x, y - 4, z, 10, s.foundation);
                for fy in y - 3..y {
                    canvas.set(x, fy, z, if rim { s.foundation } else { BlockType::Water });
                }
                canvas.set(x, y - 4, z, s.foundation);
                for fy in y..=y + 4 {
                    canvas.set(x, fy, z, BlockType::Air);
                }
                if rim {
                    canvas.set(x, y, z, s.foundation);
                }
                if ground >= y {
                    for fy in y + 1..=ground + 1 {
                        canvas.set(x, fy, z, BlockType::Air);
                    }
                }
                canvas.set(x, y + 4, z, s.ridge);
            }
        }
        for (dx, dz) in [(-2, -2), (2, -2), (-2, 2), (2, 2)] {
            for dy in 1..4 {
                canvas.set(self.x + dx, y + dy, self.z + dz, s.post);
            }
        }
        canvas.set(self.x, y + 3, self.z, BlockType::Lamp);
        // A cobbled square around the well.
        for dx in -3i32..=3 {
            for dz in -3i32..=3 {
                if dx.abs() == 3 || dz.abs() == 3 {
                    let ground = canvas.surface(generator, self.x + dx, self.z + dz);
                    if ground >= SEA_LEVEL {
                        canvas.set(self.x + dx, ground, self.z + dz, s.path);
                    }
                }
            }
        }
    }

    fn building(&self, generator: &ChunkGenerator, canvas: &mut Canvas, b: &Building) {
        let s = self.style;
        let f = b.frame;
        let (w, d) = (b.w, b.d);
        match b.kind {
            Kind::Field => {
                f.fill(canvas, -1, 0, -1, w, 3, d, BlockType::Air);
                f.foundation(canvas, -1, -1, w, d, BlockType::Dirt, s.foundation);
                for u in 0..w {
                    for v in 0..d {
                        let border = u == 0 || v == 0 || u == w - 1 || v == d - 1;
                        if border {
                            let log = if (v == 0 || v == d - 1) == (f.rot % 2 == 0) {
                                BlockType::WoodLogX
                            } else {
                                BlockType::WoodLogZ
                            };
                            f.set(canvas, u, -1, v, log);
                        } else if u == w / 2 {
                            f.set(canvas, u, -1, v, BlockType::Water);
                        } else {
                            f.set(canvas, u, -1, v, BlockType::Dirt);
                            let (x, y, z) = f.pos(u, 0, v);
                            if u % 2 == 1 && chance(generator, x, y, z, 0xf1e1, 650) {
                                let crop = if b.hash & 1 == 0 { BlockType::Leaves } else { BlockType::CherryLeaves };
                                canvas.set(x, y, z, crop);
                            }
                        }
                    }
                }
            }
            Kind::Cottage | Kind::Hall => {
                let wall_h = if matches!(b.kind, Kind::Hall) { 5 } else { 4 };
                f.fill(canvas, -1, 0, -1, w, wall_h + d / 2 + 3, d, BlockType::Air);
                f.foundation(canvas, 0, 0, w - 1, d - 1, s.floor, s.foundation);
                for u in 0..w {
                    for v in 0..d {
                        let edge = u == 0 || v == 0 || u == w - 1 || v == d - 1;
                        if !edge {
                            continue;
                        }
                        let corner = (u == 0 || u == w - 1) && (v == 0 || v == d - 1);
                        for dy in 0..wall_h {
                            let block = if corner {
                                s.frame
                            } else if dy == 0 {
                                s.lower
                            } else if dy == wall_h - 1 && s.flat_roof.is_none() {
                                s.frame
                            } else if dy == 2 && (u + v) % 2 == 0 && u > 0 && u < w - 1 || dy == 2 && (v % 2 == 0) && v > 0 && v < d - 1 {
                                BlockType::Glass
                            } else if dy == 1 && s.lower != s.wall {
                                s.lower
                            } else {
                                s.wall
                            };
                            f.set(canvas, u, dy, v, block);
                        }
                    }
                }
                // Doorway with a step.
                f.set(canvas, w / 2, 0, 0, BlockType::Air);
                f.set(canvas, w / 2, 1, 0, BlockType::Air);
                let (sx, sy, sz) = f.pos(w / 2, -1, -1);
                if canvas.get(sx, sy, sz).is_some_and(super::is_soft) {
                    canvas.set(sx, sy, sz, s.foundation);
                }
                match s.flat_roof {
                    Some(roof) => {
                        f.fill(canvas, 0, wall_h, 0, w - 1, wall_h, d - 1, roof);
                        for u in 0..w {
                            for v in 0..d {
                                let edge = u == 0 || v == 0 || u == w - 1 || v == d - 1;
                                if edge && (u + v) % 2 == 0 {
                                    f.set(canvas, u, wall_h + 1, v, roof);
                                }
                            }
                        }
                    }
                    None => {
                        f.fill(canvas, 1, wall_h - 1, 1, w - 2, wall_h - 1, d - 2, s.floor);
                        f.gable(canvas, 0, w - 1, 0, d - 1, wall_h, s.stairs, s.ridge, Some(s.wall));
                    }
                }
                // Furnishing: a lamp, a table with a chair and a crate.
                f.set(canvas, w / 2, wall_h - 2, d / 2, BlockType::Lamp);
                f.set(canvas, 1, 0, d - 2, BlockType::WoodSlab);
                f.set(canvas, 2, 0, d - 2, wood_stairs(f.dir(1)));
                f.set(canvas, w - 2, 0, d - 2, BlockType::Planks);
                if matches!(b.kind, Kind::Hall) {
                    f.set(canvas, w - 2, 0, 1, BlockType::Bricks);
                    f.set(canvas, w - 2, 1, 1, BlockType::Lamp);
                }
            }
            Kind::Tower => {
                let height = 9 + (b.hash % 4) as i32;
                f.fill(canvas, -1, 0, -1, w, height + 3, d, BlockType::Air);
                f.foundation(canvas, 0, 0, w - 1, d - 1, s.foundation, s.foundation);
                for u in 0..w {
                    for v in 0..d {
                        let edge = u == 0 || v == 0 || u == w - 1 || v == d - 1;
                        let corner = (u == 0 || u == w - 1) && (v == 0 || v == d - 1);
                        if !edge {
                            continue;
                        }
                        for dy in 0..height {
                            let slit = !corner && (u == w / 2 || v == d / 2) && dy % 4 == 2;
                            if slit {
                                continue;
                            }
                            f.set(canvas, u, dy, v, if corner { s.frame } else { s.foundation });
                        }
                        if corner || (u + v) % 2 == 0 {
                            f.set(canvas, u, height, v, s.foundation);
                        }
                    }
                }
                f.set(canvas, w / 2, 0, 0, BlockType::Air);
                f.set(canvas, w / 2, 1, 0, BlockType::Air);
                let (cx, y, cz) = f.pos(w / 2, 0, d / 2);
                spiral(canvas, cx, cz, y, y + height, y + height + 2, s.stairs, s.post);
                canvas.set(cx, y + height, cz, BlockType::Lamp);
            }
        }
    }
}
