//! Deep cities and grand caverns.
//!
//! Both live in a vaulted dome carved deep underground, its floor sealed so
//! the caves below never show through, its ceiling hung with glowing
//! crystal clusters and stalactites.
//!
//! - A **deep city** is a walled grid of streets around a plaza with a
//!   stepped ziggurat and obelisks. Its plots hold crumbling houses, watch
//!   towers with spiral stairs, colonnaded temples, glowing gardens with
//!   fountains, market stalls, ruins and huge pillars holding up the vault.
//!   A tunnel leaves through one gate to a spiral staircase that climbs past
//!   an abandoned mine to a headframe on the surface.
//! - A **grand cavern** is wild: a lake in a sunken bowl, stalagmites, moss,
//!   giant hourglass pillars and glowing mushrooms.

use std::f32::consts::TAU;

use super::mine::{self, Mine, Shaft};
use super::{
    Body, Canvas, DIRS, Frame, Plan, Rect, chance, cobble_stairs, dry, is_soft, spiral,
    surface_claimed, value_noise,
};
use crate::core::block::BlockType;
use crate::world::generator::{ChunkGenerator, Rng};

/// Street pitch of a deep city: 3-wide street + 9-wide plot.
const PITCH: i32 = 12;
/// Half extent of the central plaza.
const PLAZA: i32 = 12;

pub(crate) struct Deep {
    x: i32,
    z: i32,
    /// Standing level of the dome floor.
    floor: i32,
    radius: f32,
    height: f32,
    stream: u32,
    kind: Kind,
    mine: Option<Mine>,
    shaft: Option<Shaft>,
    /// Direction of the tunnel leaving the city towards the shaft.
    gate: u8,
}

enum Kind {
    City(City),
    Cavern(Cavern),
}

#[derive(Clone, Copy)]
struct Palette {
    wall: BlockType,
    trim: BlockType,
    pillar: BlockType,
    street: BlockType,
    paving: BlockType,
}

const PALETTES: [Palette; 3] = [
    // Dark basalt-and-deepslate city.
    Palette {
        wall: BlockType::Deepslate,
        trim: BlockType::Basalt,
        pillar: BlockType::Obsidian,
        street: BlockType::Basalt,
        paving: BlockType::Deepslate,
    },
    // Pale tuff and calcite.
    Palette {
        wall: BlockType::Tuff,
        trim: BlockType::Calcite,
        pillar: BlockType::Basalt,
        street: BlockType::Cobblestone,
        paving: BlockType::Tuff,
    },
    // Old brick-and-cobble dwarven halls.
    Palette {
        wall: BlockType::Cobblestone,
        trim: BlockType::Bricks,
        pillar: BlockType::Deepslate,
        street: BlockType::Gravel,
        paving: BlockType::Cobblestone,
    },
];

struct City {
    palette: Palette,
    wall_r: i32,
    plots: Vec<Plot>,
}

#[derive(Clone, Copy)]
enum PlotKind {
    House { stories: i32 },
    Tower,
    Temple,
    Garden,
    Ruin,
    Pillar,
    Market,
}

#[derive(Clone, Copy)]
struct Plot {
    /// Plot centre.
    x: i32,
    z: i32,
    kind: PlotKind,
    hash: u32,
    /// Headroom under the vault.
    max_h: i32,
    /// World direction the front door faces.
    facing: u8,
}

struct Cavern {
    water: i32,
    pillars: Vec<(i32, i32, f32)>,
    /// `(x, z, base y, stem height)`.
    mushrooms: Vec<(i32, i32, i32, i32)>,
}

pub(crate) fn plan(generator: &ChunkGenerator, cx: i32, cz: i32, cell: i32) -> Option<Plan> {
    let mut rng = Rng(u64::from(generator.hash2(cx, cz, 0xdee7)) | 1);
    let roll = rng.below(100);
    if roll >= 82 {
        return None;
    }
    let city = roll < 46;
    let x = cx * cell + 180 + rng.below((cell - 360) as u32) as i32;
    let z = cz * cell + 180 + rng.below((cell - 360) as u32) as i32;
    let radius = if city { 54.0 + rng.unit() * 16.0 } else { 30.0 + rng.unit() * 26.0 };
    let floor = if city { 19 + rng.below(6) as i32 } else { 16 + rng.below(16) as i32 };
    let wanted = if city { 30.0 + rng.unit() * 8.0 } else { 22.0 + rng.unit() * 18.0 };
    let mut min_surface = generator.sample_column(x, z).surface();
    for k in 0..12 {
        let a = k as f32 / 12.0 * TAU;
        for f in [0.55, 1.05] {
            let px = x + (a.cos() * radius * f) as i32;
            let pz = z + (a.sin() * radius * f) as i32;
            min_surface = min_surface.min(generator.sample_column(px, pz).surface());
        }
    }
    let height = wanted.min((min_surface - 14 - floor) as f32);
    if height < if city { 22.0 } else { 15.0 } {
        return None;
    }
    let stream = rng.next() as u32;
    let gate = rng.below(4) as u8;
    let mut deep = Deep {
        x,
        z,
        floor,
        radius,
        height,
        stream,
        kind: Kind::Cavern(Cavern { water: 0, pillars: Vec::new(), mushrooms: Vec::new() }),
        mine: None,
        shaft: None,
        gate,
    };
    let mut footprints = Vec::new();

    if city {
        let palette = PALETTES[rng.below(PALETTES.len() as u32) as usize];
        let wall_r = (radius * 0.84) as i32;
        let mut plots = Vec::new();
        for i in -5..5 {
            for j in -5..5 {
                // Plot centres sit between the street lines.
                let (u, v) = (i * PITCH + PITCH / 2, j * PITCH + PITCH / 2);
                if u.abs() <= PLAZA && v.abs() <= PLAZA {
                    continue;
                }
                let far = (((u.abs() + 5).pow(2) + (v.abs() + 5).pow(2)) as f32).sqrt();
                if far > wall_r as f32 {
                    continue;
                }
                let (px, pz) = (x + u, z + v);
                let hash = generator.hash2(px, pz, stream);
                let ceiling = deep.shape(generator, px, pz).map_or(floor + 8, |(_, c, _)| c);
                let max_h = ceiling - floor - 2;
                let kind = match hash % 100 {
                    _ if max_h < 8 => PlotKind::Ruin,
                    0..=33 => PlotKind::House { stories: 1 + ((hash >> 8) % 2) as i32 },
                    34..=45 => PlotKind::Tower,
                    46..=53 => PlotKind::Temple,
                    54..=63 => PlotKind::Garden,
                    64..=77 => PlotKind::Ruin,
                    78..=84 => PlotKind::Pillar,
                    _ => PlotKind::Market,
                };
                let facing = if u.abs() >= v.abs() {
                    if u > 0 { 2 } else { 0 }
                } else if v > 0 {
                    3
                } else {
                    1
                };
                plots.push(Plot { x: px, z: pz, kind, hash, max_h, facing });
            }
        }
        deep.kind = Kind::City(City { palette, wall_r, plots });

        // The way out: a tunnel through the gate to a spiral staircase that
        // passes an abandoned mine on its way to the surface.
        let (gx, gz) = DIRS[gate as usize];
        let r = radius as i32 + 7;
        let (sx, sz) = (x + gx * r, z + gz * r);
        let ground = generator.sample_column(sx, sz).surface();
        let mine_y = (floor + height as i32 - 6).min(ground - 20);
        if mine_y >= floor + 8 {
            deep.mine = mine::layout(generator, sx, mine_y, sz, rng.next());
        }
        let site = Rect::around(sx, sz, 4);
        let top = match dry(generator, sx, sz) {
            Some(g) if g > floor + 20 && !surface_claimed(generator, site) => {
                footprints.push(site);
                Some((g + 1, Some(g)))
            }
            _ => deep.mine.as_ref().map(|_| (mine_y, None)),
        };
        if let Some((top, headframe)) = top {
            deep.shaft = Some(Shaft { x: sx, z: sz, bottom: floor, top, headframe });
        }
    } else {
        let water = floor + 3;
        let mut pillars = Vec::new();
        for _ in 0..2 + rng.below(4) {
            let a = rng.unit() * TAU;
            let d = rng.unit() * radius * 0.6;
            pillars.push((x + (a.cos() * d) as i32, z + (a.sin() * d) as i32, 2.0 + rng.unit() * 2.5));
        }
        deep.kind = Kind::Cavern(Cavern { water, pillars, mushrooms: Vec::new() });
        let mut mushrooms = Vec::new();
        for _ in 0..5 + rng.below(9) {
            let a = rng.unit() * TAU;
            let d = rng.unit() * radius * 0.8;
            let (mx, mz) = (x + (a.cos() * d) as i32, z + (a.sin() * d) as i32);
            let stem = 4 + rng.below(6) as i32;
            if let Some((fy, cy, _)) = deep.shape(generator, mx, mz) {
                if fy > water && cy - fy > stem + 3 {
                    mushrooms.push((mx, mz, fy, stem));
                }
            }
        }
        if let Kind::Cavern(cavern) = &mut deep.kind {
            cavern.mushrooms = mushrooms;
        }
    }

    let mut area = Rect::around(x, z, radius.ceil() as i32 + 2);
    if let Some(mine) = &deep.mine {
        area = area.union(&mine.area());
    }
    if let Some(shaft) = deep.shaft {
        area = area.union(&Rect::around(shaft.x, shaft.z, 3));
    }
    let name = if city { "deep city" } else { "grand cavern" };
    Some(Plan { name, anchor: [x, floor, z], area, footprints, body: Body::Deep(Box::new(deep)) })
}

impl Deep {
    /// Dome profile of a column: `(first open y, last open y, t)` where `t`
    /// is 0 at the centre and 1 at the wall.
    fn shape(&self, generator: &ChunkGenerator, x: i32, z: i32) -> Option<(i32, i32, f32)> {
        let (dx, dz) = ((x - self.x) as f32, (z - self.z) as f32);
        let d = (dx * dx + dz * dz).sqrt();
        if d > self.radius * 1.1 {
            return None;
        }
        let edge = self.radius * (0.92 + 0.08 * value_noise(generator, x as f32, z as f32, 21.0, self.stream));
        let t = d / edge;
        if t >= 1.0 {
            return None;
        }
        let wobble = value_noise(generator, x as f32, z as f32, 8.0, self.stream ^ 0x51);
        let roof = self.floor as f32 + self.height * (1.0 - t * t).sqrt().powf(0.7) + wobble * 2.5;
        let floor = match self.kind {
            // Flat city floor rising into a rim at the wall.
            Kind::City(_) => self.floor as f32 + ((t - 0.86) / 0.14).clamp(0.0, 1.0).powi(2) * 8.0,
            // A sunken lake bowl in the middle of the cavern.
            Kind::Cavern(_) => self.floor as f32 + t * t * 13.0 + wobble * 1.5,
        };
        let (floor, roof) = (floor.round() as i32, roof.round() as i32);
        (roof > floor + 1).then_some((floor, roof, t))
    }

    pub fn draw(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        let dome = Rect::around(self.x, self.z, (self.radius * 1.1).ceil() as i32);
        if canvas.touches(&dome) {
            for (x, z) in canvas.columns(&dome) {
                let Some((fy, cy, t)) = self.shape(generator, x, z) else {
                    continue;
                };
                // Seal the floor so caves below never open into the dome.
                for y in fy - 4..fy {
                    canvas.fill_soft(x, y, z, BlockType::Deepslate);
                }
                for y in fy..=cy {
                    canvas.set(x, y, z, BlockType::Air);
                }
                self.ceiling(generator, canvas, x, cy, z);
                match &self.kind {
                    Kind::City(city) => self.city_ground(generator, canvas, city, x, fy, z, cy, t),
                    Kind::Cavern(cavern) => self.cavern_ground(generator, canvas, cavern, x, fy, z),
                }
            }
            match &self.kind {
                Kind::City(city) => self.draw_city(generator, canvas, city),
                Kind::Cavern(cavern) => self.draw_cavern(generator, canvas, cavern),
            }
        }
        if self.shaft.is_some() {
            self.draw_tunnel(canvas);
        }
        if let Some(mine) = &self.mine {
            mine.draw(generator, canvas);
        }
        if let Some(shaft) = self.shaft {
            mine::draw_shaft(canvas, shaft);
        }
    }

    /// Glowing crystal clusters, stalactites and glowstone on the vault.
    fn ceiling(&self, generator: &ChunkGenerator, canvas: &mut Canvas, x: i32, cy: i32, z: i32) {
        let h = generator.hash2(x, z, self.stream ^ 0xce11);
        let hang = |canvas: &mut Canvas, length: i32, body: BlockType, tip: BlockType| {
            for i in 0..length {
                let block = if i + 1 == length { tip } else { body };
                canvas.set(x, cy - i, z, block);
            }
        };
        if h % 41 == 0 {
            hang(canvas, 2 + ((h >> 8) % 4) as i32, BlockType::Amethyst, BlockType::GlowCrystal);
        } else if h % 9 == 0 {
            hang(canvas, 1 + ((h >> 8) % 4) as i32, BlockType::Dripstone, BlockType::Dripstone);
        } else if h % 131 == 0 {
            hang(canvas, 2, BlockType::Glowstone, BlockType::Glowstone);
        } else if h % 61 == 0 {
            canvas.set(x, cy + 1, z, BlockType::Shroomlight);
        }
    }

    // ── City ───────────────────────────────────────────────────────────── //

    #[allow(clippy::too_many_arguments)]
    fn city_ground(
        &self,
        generator: &ChunkGenerator,
        canvas: &mut Canvas,
        city: &City,
        x: i32,
        fy: i32,
        z: i32,
        cy: i32,
        t: f32,
    ) {
        let p = city.palette;
        let (u, v) = (x - self.x, z - self.z);
        let d = ((u * u + v * v) as f32).sqrt();
        let street = |w: i32| matches!(w.rem_euclid(PITCH), 0 | 1 | 11);
        let h = generator.hash2(x, z, self.stream ^ 0x9a7e);
        let ground = if d > city.wall_r as f32 + 2.0 || t > 0.86 {
            match h % 7 {
                0 => BlockType::Moss,
                1 | 2 => BlockType::Gravel,
                3 => BlockType::Tuff,
                _ => BlockType::Deepslate,
            }
        } else if u.abs() <= PLAZA && v.abs() <= PLAZA {
            if (d - 11.0).abs() < 0.7 {
                p.pillar
            } else if (u.abs() + v.abs()) % 4 == 0 {
                p.trim
            } else {
                p.street
            }
        } else if street(u) || street(v) {
            if u.rem_euclid(PITCH) == 0 && v.rem_euclid(PITCH) == 0 { p.trim } else { p.street }
        } else if h % 11 == 0 {
            BlockType::Gravel
        } else if h % 13 == 0 {
            BlockType::Cobblestone
        } else {
            p.paving
        };
        canvas.set(x, fy - 1, z, ground);

        // Ring wall with four gates on the avenues.
        let wall_h = 7.min(cy - fy - 2);
        if d >= city.wall_r as f32 && d < city.wall_r as f32 + 1.6 && wall_h > 2 {
            let gate = u.abs() <= 2 || v.abs() <= 2;
            for dy in 0..=wall_h {
                if gate && dy <= 4 {
                    continue;
                }
                if dy == wall_h && (u + v) & 1 == 1 {
                    continue;
                }
                if chance(generator, x, fy + dy, z, 0x3a11, 60 + dy as u32 * 35) {
                    continue;
                }
                let block = if dy == wall_h - 1 { p.trim } else { p.wall };
                canvas.set(x, fy + dy, z, block);
            }
        }
    }

    fn draw_city(&self, generator: &ChunkGenerator, canvas: &mut Canvas, city: &City) {
        let p = city.palette;
        let y = self.floor;
        // Ziggurat on the plaza: three tiers, stairs on every side and a
        // crystal spire on top.
        if canvas.touches(&Rect::around(self.x, self.z, PLAZA)) {
            let tiers = [(6, p.wall), (4, p.trim), (2, p.pillar)];
            for (k, &(half, block)) in tiers.iter().enumerate() {
                let base = y + k as i32 * 2;
                for dy in 0..2 {
                    canvas.fill(
                        [self.x - half, base + dy, self.z - half],
                        [self.x + half, base + dy, self.z + half],
                        block,
                    );
                }
                for d in 0..4u8 {
                    let (dx, dz) = DIRS[d as usize];
                    for s in 0..2 {
                        for w in -1..=1 {
                            let r = half + 1 - s;
                            let (sx, sz) = (self.x + dx * r + dz * w, self.z + dz * r + dx * w);
                            canvas.set(sx, base + s, sz, cobble_stairs((d + 2) % 4));
                        }
                    }
                }
                for (cx, cz) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    canvas.set(self.x + cx * half, base + 2, self.z + cz * half, BlockType::GlowCrystal);
                }
            }
            let top = y + 6;
            for dy in 0..4 {
                canvas.set(self.x, top + dy, self.z, BlockType::Amethyst);
            }
            canvas.set(self.x, top + 4, self.z, BlockType::GlowCrystal);
            canvas.set(self.x, top + 5, self.z, BlockType::GlowCrystal);
            for (dx, dz) in DIRS {
                canvas.set(self.x + dx, top + 1, self.z + dz, BlockType::Amethyst);
                canvas.set(self.x + dx, top + 2, self.z + dz, BlockType::GlowCrystal);
            }
            // Obelisks on the plaza corners.
            for (cx, cz) in [(-10, -10), (10, -10), (-10, 10), (10, 10)] {
                for dy in 0..6 {
                    canvas.set(self.x + cx, y + dy, self.z + cz, p.pillar);
                }
                canvas.set(self.x + cx, y + 6, self.z + cz, BlockType::GlowCrystal);
            }
        }
        // Lamp posts on the street crossings.
        for i in -6..=6 {
            for j in -6..=6 {
                let (u, v) = (i * PITCH, j * PITCH);
                if (u.abs() <= PLAZA && v.abs() <= PLAZA) || ((u * u + v * v) as f32).sqrt() > city.wall_r as f32 - 3.0 {
                    continue;
                }
                let (lx, lz) = (self.x + u, self.z + v);
                if canvas.get(lx, y, lz).is_none() {
                    continue;
                }
                for dy in 0..3 {
                    canvas.set(lx, y + dy, lz, p.pillar);
                }
                canvas.set(lx, y + 3, lz, BlockType::Lamp);
            }
        }
        for plot in &city.plots {
            if canvas.touches(&Rect::around(plot.x, plot.z, 6)) {
                self.draw_plot(generator, canvas, p, plot);
            }
        }
    }

    fn draw_plot(&self, generator: &ChunkGenerator, canvas: &mut Canvas, p: Palette, plot: &Plot) {
        let frame = Frame { x: plot.x, y: self.floor, z: plot.z, rot: (plot.facing + 1) % 4 };
        let h = plot.hash;
        match plot.kind {
            PlotKind::House { stories } => {
                let hw = 3 + (h >> 3) as i32 % 2;
                let hd = 3 + (h >> 5) as i32 % 2;
                let height = (stories * 5).min(plot.max_h - 1);
                house(generator, canvas, &frame, p, hw, hd, height, 40, true);
            }
            PlotKind::Ruin => {
                let hw = 2 + (h >> 3) as i32 % 3;
                let hd = 2 + (h >> 5) as i32 % 3;
                let height = (4 + (h >> 7) as i32 % 5).min(plot.max_h - 1);
                house(generator, canvas, &frame, p, hw, hd, height, 260, false);
            }
            PlotKind::Tower => {
                let height = (16 + (h >> 4) as i32 % 12).min(plot.max_h - 2);
                for u in -3i32..=3 {
                    for v in -3i32..=3 {
                        let edge = u.abs() == 3 || v.abs() == 3;
                        let corner = u.abs() == 3 && v.abs() == 3;
                        for dy in 0..height + 2 {
                            let (x, y, z) = frame.pos(u, dy, v);
                            if !edge {
                                if dy == height - 1 && (u.abs() == 2 || v.abs() == 2) {
                                    canvas.set(x, y, z, p.trim);
                                } else if dy < height + 2 {
                                    canvas.set(x, y, z, BlockType::Air);
                                }
                                continue;
                            }
                            if dy >= height && ((u + v) & 1 == 1 || dy == height + 1 && !corner) {
                                continue;
                            }
                            let slit = !corner && (u == 0 || v == 0) && dy % 5 == 3;
                            let door = v == -3 && u == 0 && dy < 3;
                            if slit || door || chance(generator, x, y, z, 0x70e1, 15 + dy as u32 * 6) {
                                canvas.set(x, y, z, BlockType::Air);
                            } else {
                                canvas.set(x, y, z, if corner { p.pillar } else { p.wall });
                            }
                        }
                    }
                }
                spiral(canvas, plot.x, plot.z, self.floor, self.floor + height, self.floor + height, cobble_stairs, p.pillar);
                canvas.set(plot.x, self.floor + height, plot.z, BlockType::GlowCrystal);
                for (u, v) in [(-3, -3), (3, -3), (-3, 3), (3, 3)] {
                    frame.set(canvas, u, height + 1, v, BlockType::Lamp);
                }
            }
            PlotKind::Temple => {
                let top = 7.min(plot.max_h - 1);
                frame.fill(canvas, -3, 0, -3, 3, 0, 3, p.trim);
                for d in 0..4u8 {
                    for w in -1..=1 {
                        let (u, v) = match d {
                            0 => (4, w),
                            1 => (w, 4),
                            2 => (-4, w),
                            _ => (w, -4),
                        };
                        frame.set(canvas, u, 0, v, cobble_stairs(frame.dir((d + 2) % 4)));
                    }
                }
                for u in -3i32..=3 {
                    for v in -3i32..=3 {
                        let column = (u.abs() == 3 || v.abs() == 3) && (u + v) % 2 == 0;
                        for dy in 1..top {
                            let block = if column { p.pillar } else { BlockType::Air };
                            frame.set(canvas, u, dy, v, block);
                        }
                        let (x, y, z) = frame.pos(u, top, v);
                        if !chance(generator, x, y, z, 0x7e3b, 140) {
                            canvas.set(x, y, z, p.trim);
                        }
                        if u.abs() <= 1 && v.abs() <= 1 && top + 1 < plot.max_h {
                            frame.set(canvas, u, top + 1, v, p.wall);
                        }
                    }
                }
                frame.set(canvas, 0, 1, 0, BlockType::Obsidian);
                frame.set(canvas, 0, 2, 0, BlockType::GlowCrystal);
                for (u, v) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    frame.set(canvas, u, 1, v, BlockType::Amethyst);
                }
                frame.set(canvas, 0, top - 1, 0, BlockType::Lamp);
            }
            PlotKind::Garden => {
                for u in -4..=4 {
                    for v in -4..=4 {
                        let (x, y, z) = frame.pos(u, -1, v);
                        let block = if chance(generator, x, y, z, 0x6a2d, 120) { BlockType::Shroomlight } else { BlockType::Moss };
                        canvas.set(x, y, z, block);
                    }
                }
                // Fountain: a rimmed pool around a glowing spout.
                for u in -2i32..=2 {
                    for v in -2i32..=2 {
                        if u.abs() == 2 || v.abs() == 2 {
                            frame.set(canvas, u, 0, v, p.trim);
                        } else {
                            frame.set(canvas, u, -1, v, BlockType::Water);
                        }
                    }
                }
                frame.set(canvas, 0, -1, 0, p.trim);
                frame.set(canvas, 0, 0, 0, p.trim);
                frame.set(canvas, 0, 1, 0, BlockType::GlowCrystal);
                for (i, (u, v)) in [(-3, -3), (3, -3), (-3, 3), (3, 3)].into_iter().enumerate() {
                    let stem = 3 + ((h >> (i * 3)) % 3) as i32;
                    glow_mushroom(canvas, &frame, u, v, stem, (h >> i) & 1 == 0);
                }
            }
            PlotKind::Pillar => {
                let ceiling = self.floor + plot.max_h + 3;
                for u in -4i32..=4 {
                    for v in -4i32..=4 {
                        let d = ((u * u + v * v) as f32).sqrt();
                        for y in self.floor..=ceiling {
                            let flare = (y - self.floor < 2) || (ceiling - y < 3);
                            let r = if flare { 3.6 } else { 2.6 };
                            if d > r {
                                continue;
                            }
                            let block = if d > r - 0.9 && (y - self.floor) % 7 == 4 {
                                BlockType::GlowCrystal
                            } else if flare {
                                p.trim
                            } else {
                                p.pillar
                            };
                            frame.set(canvas, u, y - self.floor, v, block);
                        }
                    }
                }
            }
            PlotKind::Market => {
                for (k, su) in [-3, 0, 3].into_iter().enumerate() {
                    let sh = h.rotate_left(k as u32 * 7);
                    if sh % 5 == 0 {
                        continue;
                    }
                    let canopy = match sh % 3 {
                        0 => BlockType::RedMushroomBlock,
                        1 => BlockType::BrownMushroomBlock,
                        _ => BlockType::WoodSlab,
                    };
                    for (pu, pv) in [(-1, -2), (1, -2), (-1, 0), (1, 0)] {
                        for dy in 0..3 {
                            frame.set(canvas, su + pu, dy, pv, BlockType::Wood);
                        }
                    }
                    for pu in -1..=1 {
                        for pv in -2..=0 {
                            frame.set(canvas, su + pu, 3, pv, canopy);
                        }
                        frame.set(canvas, su + pu, 0, -2, BlockType::Planks);
                    }
                    frame.set(canvas, su, 2, -1, BlockType::Lamp);
                    if sh & 16 != 0 {
                        frame.set(canvas, su, 0, 2, BlockType::Planks);
                        frame.set(canvas, su, 1, 2, BlockType::WoodSlab);
                    }
                }
            }
        }
    }

    // ── Grand cavern ───────────────────────────────────────────────────── //

    fn cavern_ground(&self, generator: &ChunkGenerator, canvas: &mut Canvas, cavern: &Cavern, x: i32, fy: i32, z: i32) {
        let h = generator.hash2(x, z, self.stream ^ 0x1a6e);
        if fy <= cavern.water {
            canvas.set(x, fy - 1, z, if h % 3 == 0 { BlockType::Clay } else { BlockType::Gravel });
            for y in fy..=cavern.water {
                canvas.set(x, y, z, BlockType::Water);
            }
            return;
        }
        let ground = match h % 9 {
            0..=3 => BlockType::Moss,
            4 => BlockType::MossyStone,
            5 => BlockType::Gravel,
            _ if h % 89 == 6 => BlockType::Shroomlight,
            _ => BlockType::Stone,
        };
        canvas.set(x, fy - 1, z, ground);
        if (h >> 8) % 23 == 0 {
            for i in 0..1 + ((h >> 13) % 5) as i32 {
                if canvas.get(x, fy + i, z) == Some(BlockType::Air) {
                    canvas.set(x, fy + i, z, BlockType::Dripstone);
                }
            }
        } else if (h >> 8) % 7 == 0 && ground == BlockType::Moss {
            canvas.set(x, fy, z, BlockType::Leaves);
        }
    }

    fn draw_cavern(&self, generator: &ChunkGenerator, canvas: &mut Canvas, cavern: &Cavern) {
        let bottom = self.floor - 3;
        let top = self.floor + self.height as i32 + 3;
        for &(px, pz, r) in &cavern.pillars {
            let rect = Rect::around(px, pz, (r * 1.7).ceil() as i32 + 1);
            for (x, z) in canvas.columns(&rect) {
                let d = (((x - px).pow(2) + (z - pz).pow(2)) as f32).sqrt();
                for y in bottom..=top {
                    let s = (y - bottom) as f32 / (top - bottom) as f32 * 2.0 - 1.0;
                    let ry = r * (1.0 + 0.7 * s * s);
                    if d > ry {
                        continue;
                    }
                    let block = if d > ry - 1.0 && chance(generator, x, y, z, 0x91a2, 25) {
                        BlockType::GlowCrystal
                    } else if (y / 4) % 3 == 0 {
                        BlockType::Basalt
                    } else {
                        BlockType::Stone
                    };
                    canvas.set(x, y, z, block);
                }
            }
        }
        for &(mx, mz, base, stem) in &cavern.mushrooms {
            if !canvas.touches(&Rect::around(mx, mz, 4)) {
                continue;
            }
            let frame = Frame { x: mx, y: base, z: mz, rot: 0 };
            glow_mushroom(canvas, &frame, 0, 0, stem, (mx ^ mz) & 1 == 0);
        }
    }

    /// Tunnel from the city gate to the foot of the exit shaft.
    fn draw_tunnel(&self, canvas: &mut Canvas) {
        let (gx, gz) = DIRS[self.gate as usize];
        let (lx, lz) = DIRS[(self.gate as usize + 1) % 4];
        let y = self.floor;
        for r in self.radius as i32 - 8..=self.radius as i32 + 5 {
            let (cx, cz) = (self.x + gx * r, self.z + gz * r);
            if !canvas.touches(&Rect::around(cx, cz, 1)) {
                continue;
            }
            for w in -1..=1 {
                let (x, z) = (cx + lx * w, cz + lz * w);
                if canvas.get(x, y - 1, z).is_some_and(is_soft) {
                    canvas.set(x, y - 1, z, BlockType::Planks);
                }
                for dy in 0..4 {
                    canvas.carve(x, y + dy, z);
                }
            }
            if r % 4 == 0 {
                for w in [-1, 1] {
                    for dy in 0..3 {
                        canvas.set(cx + lx * w, y + dy, cz + lz * w, BlockType::Wood);
                    }
                }
                for w in -1..=1 {
                    let beam = if lx != 0 { BlockType::WoodLogX } else { BlockType::WoodLogZ };
                    canvas.set(cx + lx * w, y + 3, cz + lz * w, beam);
                }
                if r % 8 == 0 {
                    canvas.set(cx, y + 3, cz, BlockType::Lamp);
                }
            }
        }
    }
}

/// A walled building of `±hw × ±hd` with `height` blocks of wall, storey
/// floors every five blocks, glazed windows, a flat roof and decay that
/// grows with height (`decay` permille at the base).
#[allow(clippy::too_many_arguments)]
fn house(
    generator: &ChunkGenerator,
    canvas: &mut Canvas,
    frame: &Frame,
    p: Palette,
    hw: i32,
    hd: i32,
    height: i32,
    decay: u32,
    roof: bool,
) {
    if height < 3 {
        return;
    }
    for u in -hw..=hw {
        for v in -hd..=hd {
            let edge = u.abs() == hw || v.abs() == hd;
            let corner = u.abs() == hw && v.abs() == hd;
            for dy in 0..height {
                let (x, y, z) = frame.pos(u, dy, v);
                if !edge {
                    let story_floor = dy > 0 && dy % 5 == 0 && !(u == hw - 1 && v.abs() <= 1);
                    canvas.set(x, y, z, if story_floor { p.trim } else { BlockType::Air });
                    continue;
                }
                let door = v == -hd && u == 0 && dy < 3;
                if door || chance(generator, x, y, z, 0x40de, decay + dy as u32 * 28) {
                    canvas.set(x, y, z, BlockType::Air);
                    continue;
                }
                let window = !corner && dy % 5 >= 2 && dy % 5 <= 3 && (u + v) & 1 == 0;
                let block = if corner {
                    p.pillar
                } else if window {
                    if generator.hash3(x, y, z, 0x91d0) % 3 == 0 { BlockType::Air } else { BlockType::Glass }
                } else if dy % 5 == 4 {
                    p.trim
                } else {
                    p.wall
                };
                canvas.set(x, y, z, block);
            }
            if roof {
                let (x, y, z) = frame.pos(u, height, v);
                if !chance(generator, x, y, z, 0x400f, decay / 2 + 30) {
                    canvas.set(x, y, z, p.trim);
                }
                if edge && (u + v) & 1 == 0 {
                    frame.set(canvas, u, height + 1, v, p.wall);
                }
            }
        }
    }
    if roof {
        frame.set(canvas, 0, height - 1, 0, BlockType::Lamp);
    } else {
        frame.set(canvas, 0, 0, 0, BlockType::GlowCrystal);
    }
    // Rubble fallen from the walls.
    for u in -hw - 1..=hw + 1 {
        for v in -hd - 1..=hd + 1 {
            if u.abs() <= hw && v.abs() <= hd {
                continue;
            }
            let (x, y, z) = frame.pos(u, 0, v);
            if chance(generator, x, y, z, 0x2bb1, 70 + decay / 3) {
                let rubble = if generator.hash3(x, y, z, 0x2bb2) % 2 == 0 { BlockType::Cobblestone } else { BlockType::Gravel };
                canvas.set(x, y, z, rubble);
            }
        }
    }
}

/// A huge glowing mushroom: a stem and a domed cap with a shroomlight heart.
fn glow_mushroom(canvas: &mut Canvas, frame: &Frame, u: i32, v: i32, stem: i32, red: bool) {
    let cap = if red { BlockType::RedMushroomBlock } else { BlockType::BrownMushroomBlock };
    for dy in 0..stem {
        frame.set(canvas, u, dy, v, BlockType::MushroomStem);
    }
    for du in -3i32..=3 {
        for dv in -3i32..=3 {
            let d = ((du * du + dv * dv) as f32).sqrt();
            if d <= 1.5 {
                frame.set(canvas, u + du, stem, v + dv, if d < 0.5 { BlockType::Shroomlight } else { cap });
                frame.set(canvas, u + du, stem - 1, v + dv, if d < 0.5 { BlockType::MushroomStem } else { BlockType::Shroomlight });
            } else if d <= 3.2 {
                frame.set(canvas, u + du, stem - 1, v + dv, cap);
                if d > 2.4 {
                    frame.set(canvas, u + du, stem - 2, v + dv, cap);
                }
            }
        }
    }
}
