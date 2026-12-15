//! Lists the structures of a Realms world around a point.
//!
//! ```text
//! cargo run --release --example find_structures -- [seed] [radius] [center_x] [center_z] [preset] [quality]
//! ```
//!
//! Prints every village, landmark, mineshaft, deep city and grand cavern
//! anchored within `radius` blocks, nearest first, with a `/tp`-style
//! position.

use minerust::{ChunkGenerator, GenerationConfig, QualityLevel, WorldPreset};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seed: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(12345);
    let radius: i32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1500);
    let cx: i32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let cz: i32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    let preset = args.get(5).and_then(|n| WorldPreset::from_name(n)).unwrap_or_default();
    let quality = args.get(6).and_then(|n| QualityLevel::from_name(n)).unwrap_or_default();
    let generator = ChunkGenerator::with_config(seed, GenerationConfig::for_preset(preset, quality));

    let mut found = generator.locate_structures(cx, cz, radius);
    let dist = |p: &[i32; 3]| (((p[0] - cx).pow(2) + (p[2] - cz).pow(2)) as f32).sqrt();
    found.sort_by(|a, b| dist(&a.1).total_cmp(&dist(&b.1)));
    let mut counts = std::collections::BTreeMap::new();
    for (name, p) in &found {
        *counts.entry(*name).or_insert(0) += 1;
        println!("{:>6.0} m  {:<28} {} {} {}", dist(p), name, p[0], p[1], p[2]);
    }
    println!("\n{} structures within {radius} blocks of ({cx}, {cz}):", found.len());
    for (name, count) in counts {
        println!("  {count:>4} × {name}");
    }
}
