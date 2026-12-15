//! Abandoned mineshafts.
//!
//! A mine grows from a start room like a tree of pieces: timbered
//! corridors (posts and a beam every four blocks, the odd hanging lamp),
//! crossings (some two storeys tall), stairways that climb or descend, and
//! further exits. Pieces never overlap and always stay at least eight blocks
//! under the terrain. Where a corridor crosses a cave the floor becomes a
//! plank bridge. Most mines have an entrance: a spiral staircase in a
//! shaft that rises to a wooden headframe on the surface.

use std::collections::VecDeque;

use super::{Bounds, Canvas, DIRS, Rect, chance, dry, is_soft, spiral, surface_claimed, wood_stairs};
use crate::constants::WORLD_HEIGHT;
use crate::core::block::BlockType;
use crate::world::generator::{ChunkGenerator, Rng};

const MAX_PIECES: usize = 72;
const MAX_DEPTH: u32 = 10;
/// Furthest a piece may lie from the start room, horizontally.
const MAX_SPAN: i32 = 88;
/// Corridor support spacing.
const SEGMENT: i32 = 4;
/// Rock kept between any piece and the terrain surface.
const ROOF: i32 = 8;

#[derive(Clone, Copy, Debug)]
enum Kind {
    Room { half_x: i32, half_z: i32, height: i32 },
    Corridor { dir: u8, length: i32 },
    Crossing { dir: u8, tall: bool },
    Stairs { dir: u8, steps: i32, down: bool },
}

#[derive(Clone, Copy, Debug)]
struct Piece {
    kind: Kind,
    /// Room: floor centre. Others: the first floor cell (their entrance).
    origin: [i32; 3],
    bounds: Bounds,
    hash: u32,
}

/// A vertical spiral staircase from a mine room up to the surface (or a
/// deep city's floor up to its mine).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shaft {
    pub x: i32,
    pub z: i32,
    /// Standing level at the bottom.
    pub bottom: i32,
    /// Standing level at the top.
    pub top: i32,
    /// Ground height under a surface headframe.
    pub headframe: Option<i32>,
}

pub(crate) struct Mine {
    pieces: Vec<Piece>,
    pub shaft: Option<Shaft>,
}

#[derive(Clone, Copy)]
struct Exit {
    pos: [i32; 3],
    dir: u8,
    depth: u32,
}

fn step(p: [i32; 3], dir: u8, n: i32) -> [i32; 3] {
    let (dx, dz) = DIRS[dir as usize % 4];
    [p[0] + dx * n, p[1], p[2] + dz * n]
}

/// Perpendicular ("left") direction.
fn side(dir: u8) -> u8 {
    (dir + 1) % 4
}

/// Plans a free-standing mine in one cell of the mines grid.
pub(crate) fn plan_cell(generator: &ChunkGenerator, cx: i32, cz: i32, cell: i32) -> Option<super::Plan> {
    let mut rng = Rng(u64::from(generator.hash2(cx, cz, 0x3171)) | 1);
    if rng.below(100) >= 42 {
        return None;
    }
    let x = cx * cell + 24 + rng.below((cell - 48) as u32) as i32;
    let z = cz * cell + 24 + rng.below((cell - 48) as u32) as i32;
    let surface = generator.sample_column(x, z).surface();
    let y = (16 + rng.below(36) as i32).min(surface - 20);
    if y < 14 {
        return None;
    }
    let seed = rng.next();
    let wants_entrance = rng.below(100) < 68;
    let mut mine = layout(generator, x, y, z, seed)?;
    let mut footprints = Vec::new();
    if wants_entrance {
        if let Some(ground) = dry(generator, x, z) {
            let site = Rect::around(x, z, 4);
            if ground > y + 10 && !surface_claimed(generator, site) {
                mine.shaft = Some(Shaft {
                    x,
                    z,
                    bottom: y,
                    top: ground + 1,
                    headframe: Some(ground),
                });
                footprints.push(site);
            }
        }
    }
    Some(super::Plan {
        name: if mine.shaft.is_some() { "mineshaft (with headframe)" } else { "mineshaft (hidden)" },
        anchor: [x, y, z],
        area: mine.area(),
        footprints,
        body: super::Body::Mine(Box::new(mine)),
    })
}

/// Lays out a mine whose start room is centred on `(x, z)` with its floor
/// at `y`. Returns `None` if not even the room fits underground.
pub(crate) fn layout(generator: &ChunkGenerator, x: i32, y: i32, z: i32, seed: u64) -> Option<Mine> {
    let mut rng = Rng(seed | 1);
    let start = (x, z);
    let fits = |b: &Bounds, pieces: &[Piece]| -> bool {
        if b.min[1] < 12 || b.max[1] > WORLD_HEIGHT - 40 {
            return false;
        }
        let (mx, mz) = ((b.min[0] + b.max[0]) / 2, (b.min[2] + b.max[2]) / 2);
        if (mx - start.0).abs().max((mz - start.1).abs()) > MAX_SPAN {
            return false;
        }
        if pieces.iter().any(|p| p.bounds.intersects(b)) {
            return false;
        }
        [(b.min[0], b.min[2]), (b.max[0], b.max[2]), (mx, mz)]
            .iter()
            .all(|&(px, pz)| generator.sample_column(px, pz).surface() - ROOF >= b.max[1])
    };

    let half_x = 3 + rng.below(4) as i32;
    let half_z = 3 + rng.below(4) as i32;
    let height = 4 + rng.below(3) as i32;
    let room = Bounds::new([x - half_x, y, z - half_z], [x + half_x, y + height - 1, z + half_z]);
    if !fits(&room, &[]) {
        return None;
    }
    let mut pieces = vec![Piece {
        kind: Kind::Room { half_x, half_z, height },
        origin: [x, y, z],
        bounds: room,
        hash: rng.next() as u32,
    }];
    let mut exits = VecDeque::new();
    for dir in 0..4u8 {
        let (dx, dz) = DIRS[dir as usize];
        let half_side = if dx != 0 { half_z } else { half_x };
        let reach = if dx != 0 { half_x } else { half_z };
        for _ in 0..1 + rng.below(2) {
            let offset = rng.below((half_side * 2 - 1) as u32) as i32 - (half_side - 1);
            let pos = if dx != 0 {
                [x + dx * (reach + 1), y, z + offset]
            } else {
                [x + offset, y, z + dz * (reach + 1)]
            };
            exits.push_back(Exit { pos, dir, depth: 0 });
        }
    }

    while let Some(exit) = exits.pop_front() {
        if pieces.len() >= MAX_PIECES || exit.depth > MAX_DEPTH {
            continue;
        }
        let roll = rng.below(100);
        let hash = rng.next() as u32;
        let (e, d) = (exit.pos, exit.dir);
        let l = DIRS[side(d) as usize];
        let depth = exit.depth + 1;
        if roll < 64 {
            // Corridor: shrink until it fits.
            let mut segments = 2 + rng.below(4) as i32;
            let branch_rolls = [rng.below(4), rng.below(4), rng.below(4), rng.below(4), rng.below(4)];
            while segments > 0 {
                let length = segments * SEGMENT + 1;
                let end = step(e, d, length - 1);
                let b = Bounds::new(
                    [e[0] - l.0, e[1], e[2] - l.1],
                    [end[0] + l.0, e[1] + 2, end[2] + l.1],
                );
                if fits(&b, &pieces) {
                    pieces.push(Piece {
                        kind: Kind::Corridor { dir: d, length },
                        origin: e,
                        bounds: b,
                        hash,
                    });
                    exits.push_back(Exit { pos: step(e, d, length), dir: d, depth });
                    for k in 1..segments {
                        let c = step(e, d, k * SEGMENT);
                        let roll = branch_rolls[(k as usize - 1) % branch_rolls.len()];
                        if roll == 0 {
                            exits.push_back(Exit { pos: step(c, side(d), 2), dir: side(d), depth });
                        } else if roll == 1 {
                            exits.push_back(Exit {
                                pos: step(c, (d + 3) % 4, 2),
                                dir: (d + 3) % 4,
                                depth,
                            });
                        }
                    }
                    break;
                }
                segments -= 1;
            }
        } else if roll < 81 {
            let tall = rng.below(3) == 0;
            let top = if tall { 6 } else { 2 };
            let far = step(e, d, 2);
            let b = Bounds::new(
                [e[0] - l.0, e[1], e[2] - l.1],
                [far[0] + l.0, e[1] + top, far[2] + l.1],
            );
            if fits(&b, &pieces) {
                pieces.push(Piece { kind: Kind::Crossing { dir: d, tall }, origin: e, bounds: b, hash });
                let mid = step(e, d, 1);
                exits.push_back(Exit { pos: step(e, d, 3), dir: d, depth });
                exits.push_back(Exit { pos: step(mid, side(d), 2), dir: side(d), depth });
                exits.push_back(Exit { pos: step(mid, (d + 3) % 4, 2), dir: (d + 3) % 4, depth });
                if tall {
                    let mut upper = step(mid, side(d), 2);
                    upper[1] += 4;
                    exits.push_back(Exit { pos: upper, dir: side(d), depth });
                }
            }
        } else {
            let steps = 4 + rng.below(4) as i32;
            let down = rng.below(3) != 0;
            let end = step(e, d, steps + 1);
            let (lo, hi) = if down { (e[1] - steps, e[1] + 3) } else { (e[1], e[1] + steps + 2) };
            let b = Bounds::new([e[0] - l.0, lo, e[2] - l.1], [end[0] + l.0, hi, end[2] + l.1]);
            if fits(&b, &pieces) {
                pieces.push(Piece { kind: Kind::Stairs { dir: d, steps, down }, origin: e, bounds: b, hash });
                let mut next = step(e, d, steps + 2);
                next[1] = if down { e[1] - steps } else { e[1] + steps };
                exits.push_back(Exit { pos: next, dir: d, depth });
            }
        }
    }
    Some(Mine { pieces, shaft: None })
}

impl Mine {
    /// Columns the mine may write to.
    pub fn area(&self) -> Rect {
        let mut area = self.pieces[0].bounds.rect().grow(1);
        for piece in &self.pieces {
            area = area.union(&piece.bounds.rect().grow(1));
        }
        if let Some(shaft) = self.shaft {
            area = area.union(&Rect::around(shaft.x, shaft.z, 3));
        }
        area
    }

    pub fn draw(&self, generator: &ChunkGenerator, canvas: &mut Canvas) {
        for piece in &self.pieces {
            if canvas.touches(&piece.bounds.rect().grow(1)) {
                draw_piece(generator, canvas, piece);
            }
        }
        if let Some(shaft) = self.shaft {
            draw_shaft(canvas, shaft);
        }
    }
}

/// Floor under a mine passage: plank bridges over caves, rock elsewhere.
fn floor(canvas: &mut Canvas, x: i32, y: i32, z: i32) {
    if canvas.get(x, y, z).is_some_and(is_soft) {
        canvas.set(x, y, z, BlockType::Planks);
    }
}

/// Horizontal log running along world direction `dir`.
fn beam(dir: u8) -> BlockType {
    if dir % 2 == 0 { BlockType::WoodLogX } else { BlockType::WoodLogZ }
}

fn draw_piece(generator: &ChunkGenerator, canvas: &mut Canvas, piece: &Piece) {
    let [ox, oy, oz] = piece.origin;
    match piece.kind {
        Kind::Room { half_x, half_z, height } => {
            for x in ox - half_x..=ox + half_x {
                for z in oz - half_z..=oz + half_z {
                    let edge = (x - ox).abs() == half_x || (z - oz).abs() == half_z;
                    for y in oy..oy + height {
                        // Rounded upper edges.
                        if !(edge && y == oy + height - 1) {
                            canvas.carve(x, y, z);
                        }
                    }
                    if canvas.get(x, oy - 1, z).is_some_and(is_soft) {
                        canvas.set(x, oy - 1, z, BlockType::Planks);
                    } else if chance(generator, x, oy, z, 0x3172, 700) {
                        canvas.set(x, oy - 1, z, BlockType::Dirt);
                    } else {
                        canvas.set(x, oy - 1, z, BlockType::Gravel);
                    }
                }
            }
            // Lamps in the four corners of the ceiling.
            for (sx, sz) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                canvas.set(ox + sx * (half_x - 1), oy + height - 1, oz + sz * (half_z - 1), BlockType::Lamp);
            }
            // A few abandoned crates against the walls.
            for i in 0..3u32 {
                let h = piece.hash.rotate_left(i * 9);
                let (x, z) = if h % 2 == 0 {
                    (ox + (h as i32 >> 4).rem_euclid(half_x * 2 - 1) - half_x + 1, oz + half_z * if h & 4 == 0 { 1 } else { -1 })
                } else {
                    (ox + half_x * if h & 4 == 0 { 1 } else { -1 }, oz + (h as i32 >> 4).rem_euclid(half_z * 2 - 1) - half_z + 1)
                };
                canvas.set(x, oy, z, BlockType::Planks);
                if h & 8 != 0 {
                    canvas.set(x, oy + 1, z, BlockType::WoodSlab);
                }
            }
        }
        Kind::Corridor { dir, length } => {
            let l = DIRS[side(dir) as usize];
            for i in 0..length {
                let [cx, _, cz] = step(piece.origin, dir, i);
                for w in -1..=1 {
                    let (x, z) = (cx + l.0 * w, cz + l.1 * w);
                    floor(canvas, x, oy - 1, z);
                    for y in oy..oy + 3 {
                        canvas.carve(x, y, z);
                    }
                }
                let h = generator.hash2(cx, cz, piece.hash);
                if i % SEGMENT == 2 {
                    // Timber set: two posts and a cross beam.
                    for w in [-1, 1] {
                        for y in oy..oy + 2 {
                            canvas.set(cx + l.0 * w, y, cz + l.1 * w, BlockType::Wood);
                        }
                    }
                    for w in -1..=1 {
                        canvas.set(cx + l.0 * w, oy + 2, cz + l.1 * w, beam(side(dir)));
                    }
                    if h % 5 == 0 {
                        canvas.set(cx, oy + 2, cz, BlockType::Lamp);
                    }
                } else if i % SEGMENT == 3 {
                    let w = if h & 1 == 0 { 1 } else { -1 };
                    let (x, z) = (cx + l.0 * w, cz + l.1 * w);
                    match (h >> 3) % 16 {
                        // A crate, sometimes with a slab lid.
                        0 => {
                            canvas.set(x, oy, z, BlockType::Planks);
                            canvas.set(x, oy + 1, z, BlockType::WoodSlab);
                        }
                        // Minor cave-in.
                        1 | 2 => canvas.set(x, oy, z, BlockType::Gravel),
                        // Rotten plank on the floor.
                        3 => canvas.set(x, oy, z, BlockType::WoodSlab),
                        _ => {}
                    }
                }
            }
        }
        Kind::Crossing { dir, tall } => {
            let l = DIRS[side(dir) as usize];
            let top = if tall { 6 } else { 2 };
            for i in 0..3 {
                let [cx, _, cz] = step(piece.origin, dir, i);
                for w in -1..=1 {
                    let (x, z) = (cx + l.0 * w, cz + l.1 * w);
                    floor(canvas, x, oy - 1, z);
                    for y in oy..=oy + top {
                        canvas.carve(x, y, z);
                    }
                    canvas.set(x, oy + top + 1, z, BlockType::Planks);
                    if i != 1 && w != 0 {
                        for y in oy..=oy + top {
                            canvas.set(x, y, z, BlockType::Wood);
                        }
                    }
                }
            }
            if tall {
                let [cx, _, cz] = step(piece.origin, dir, 1);
                canvas.set(cx, oy + top + 1, cz, BlockType::Lamp);
            }
        }
        Kind::Stairs { dir, steps, down } => {
            let l = DIRS[side(dir) as usize];
            let stairs = if down { wood_stairs((dir + 2) % 4) } else { wood_stairs(dir) };
            for i in 0..steps + 2 {
                let [cx, _, cz] = step(piece.origin, dir, i);
                // Standing base of this cell and the block forming its tread.
                let (tread, base, is_step) = if i == 0 {
                    (oy - 1, oy, false)
                } else if i <= steps {
                    if down { (oy - i, oy - i + 1, true) } else { (oy + i - 1, oy + i, true) }
                } else if down {
                    (oy - steps - 1, oy - steps, false)
                } else {
                    (oy + steps - 1, oy + steps, false)
                };
                for w in -1..=1 {
                    let (x, z) = (cx + l.0 * w, cz + l.1 * w);
                    if is_step {
                        canvas.set(x, tread, z, stairs);
                    } else {
                        floor(canvas, x, tread, z);
                    }
                    for y in base..base + 3 {
                        canvas.carve(x, y, z);
                    }
                }
            }
        }
    }
}

pub(crate) fn draw_shaft(canvas: &mut Canvas, shaft: Shaft) {
    let Shaft { x, z, bottom, top, headframe } = shaft;
    let clear_to = if headframe.is_some() { top + 3 } else { top + 2 };
    spiral(canvas, x, z, bottom, top, clear_to, wood_stairs, BlockType::Wood);
    let Some(ground) = headframe else {
        return;
    };
    // Headframe: a stone collar, four posts, beams, a slab roof and a lamp
    // over the stairwell.
    for dx in -2i32..=2 {
        for dz in -2i32..=2 {
            let rim = dx.abs() == 2 || dz.abs() == 2;
            if rim {
                canvas.set(x + dx, ground, z + dz, BlockType::Cobblestone);
                canvas.foundation(x + dx, ground - 1, z + dz, 8, BlockType::Cobblestone);
                for y in ground + 1..ground + 5 {
                    canvas.set(x + dx, y, z + dz, BlockType::Air);
                }
                let beam_dir = if dx.abs() == 2 { 1 } else { 0 };
                canvas.set(x + dx, ground + 5, z + dz, beam(beam_dir));
            }
            canvas.set(x + dx, ground + 6, z + dz, BlockType::WoodSlab);
        }
    }
    for (dx, dz) in [(-2, -2), (2, -2), (-2, 2), (2, 2)] {
        for y in ground + 1..=ground + 5 {
            canvas.set(x + dx, y, z + dz, BlockType::Wood);
        }
    }
    for y in top..ground + 5 {
        canvas.set(x, y, z, BlockType::Wood);
    }
    canvas.set(x, ground + 5, z, BlockType::Lamp);
    // A ridge of planks gives the roof a little pitch.
    for d in -1..=1 {
        canvas.set(x + d, ground + 7, z, BlockType::WoodSlab);
    }
}
