//! Lists active volcanoes for a seed (development helper).
//!
//! ```text
//! cargo run --release --example find_volcano -- [seed] [radius_blocks]
//! ```
//!
//! Scans a square of the world on a 16-block grid, keeps one sample per
//! distinct crater and prints its position and summit height. Useful when
//! tuning volcano frequency, size or placement.

use minerust::{Biome, ChunkGenerator};

fn main() {
    let seed = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(12345);
    let radius: i32 = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let generator = ChunkGenerator::new(seed);
    let mut hits: Vec<(i32, i32)> = Vec::new();
    for x in (-radius..=radius).step_by(16) {
        for z in (-radius..=radius).step_by(16) {
            if generator.get_biome(x, z) != Biome::Volcanic {
                continue;
            }
            // Collapse the many volcanic columns of one cone into a single
            // entry, keeping the first (roughly crater-centre) sample.
            if hits
                .iter()
                .any(|&(px, pz)| (px - x).abs().max((pz - z).abs()) < 128)
            {
                continue;
            }
            hits.push((x, z));
        }
    }
    println!("seed {seed}: {} volcano samples", hits.len());
    for &(x, z) in hits.iter().take(20) {
        println!(
            "  ({x}, {z}) summit {}",
            generator.get_terrain_height_pub(x, z)
        );
    }
}
