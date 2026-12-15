//! Dev tool: finds a straight walkable path through a crystal grotto near
//! the spawn of a Realms world, for the GI sprint test
//! (`MINERUST_BENCH_VIEW=path`, see docs/profiling.md).
//!
//! ```text
//! cargo run --release --example find_crystal_path -- [seed] [radius_chunks]
//! ```

use std::collections::HashMap;

use minerust::{BlockType, CHUNK_SIZE, Chunk, ChunkGenerator, GenerationConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seed: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(12345);
    let radius: i32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(12);
    let generator = ChunkGenerator::with_config(seed, GenerationConfig::from_env());
    let (sx, sz) = generator.find_spawn_column();
    let (scx, scz) = (sx.div_euclid(CHUNK_SIZE), sz.div_euclid(CHUNK_SIZE));
    let mut chunks: HashMap<(i32, i32), Chunk> = HashMap::new();
    for cx in scx - radius - 1..=scx + radius + 1 {
        for cz in scz - radius - 1..=scz + radius + 1 {
            chunks.insert((cx, cz), generator.generate_chunk(cx, cz));
        }
    }
    let block = |x: i32, y: i32, z: i32| {
        chunks
            .get(&(x.div_euclid(CHUNK_SIZE), z.div_euclid(CHUNK_SIZE)))
            .map_or(BlockType::Stone, |c| c.get_block(x.rem_euclid(CHUNK_SIZE), y, z.rem_euclid(CHUNK_SIZE)))
    };
    let walkable = |x: i32, y: i32, z: i32| {
        block(x, y - 1, z).is_solid()
            && block(x, y, z) == BlockType::Air
            && block(x, y + 1, z) == BlockType::Air
            && block(x, y + 2, z) == BlockType::Air
    };
    // Best (score, start, end) over straight, level X/Z runs (a level
    // path keeps the GI test free of whole-block camera jumps).
    let mut best: Option<(usize, [i32; 3], [i32; 3])> = None;
    let r = radius * CHUNK_SIZE;
    for (dx, dz) in [(1, 0), (0, 1)] {
        for a in (sx - r..sx + r).step_by(2) {
            for b in (sz - r..sz + r).step_by(2) {
                for y0 in 12..50 {
                    if !walkable(a, y0, b) || walkable(a - dx, y0, b - dz) {
                        continue;
                    }
                    let (mut x, mut y, mut z, mut len) = (a, y0, b, 0);
                    loop {
                        let (nx, nz) = (x + dx, z + dz);
                        let next = walkable(nx, y, nz).then_some(y);
                        match next {
                            Some(ny) if len < 48 => {
                                x = nx;
                                y = ny;
                                z = nz;
                                len += 1;
                            }
                            _ => break,
                        }
                    }
                    if len < 16 {
                        continue;
                    }
                    let mut glow = 0;
                    for i in 0..=len {
                        let (px, pz) = (a + dx * i, b + dz * i);
                        for ox in -6..=6 {
                            for oz in -6..=6 {
                                for oy in -4..=8 {
                                    if block(px + ox, y0 + oy, pz + oz) == BlockType::GlowCrystal {
                                        glow += 1;
                                    }
                                }
                            }
                        }
                    }
                    let score = glow * len as usize;
                    if best.is_none_or(|(s, _, _)| score > s) {
                        best = Some((score, [a, y0, b], [x, y, z]));
                    }
                }
            }
        }
    }
    match best {
        Some((score, s, e)) => println!(
            "MINERUST_BENCH_PATH={},{},{},{},{},{}   (score {score}, spawn {sx},{sz})",
            s[0], s[1], s[2], e[0], e[1], e[2]
        ),
        None => println!("no crystal path within {radius} chunks"),
    }
}
