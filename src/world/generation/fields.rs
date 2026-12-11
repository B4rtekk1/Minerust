//! Noise field definitions used by the advanced terrain pipeline.
//!
//! Fields are split by geological role rather than by noise type.  Each field
//! owns its own seed and octave configuration, which keeps the stages of the
//! pipeline independent: changing the mountain-range frequency cannot
//! accidentally alter coastline noise, and quality levels can add detail
//! octaves without changing the low-frequency structure.

use fastnoise_lite::{FastNoiseLite, FractalType, NoiseType};

use super::config::GenerationConfig;

fn simplex(seed: u32, frequency: f32, octaves: i32) -> FastNoiseLite {
    let mut noise = FastNoiseLite::with_seed(seed as i32);
    noise.set_noise_type(Some(NoiseType::OpenSimplex2));
    noise.set_frequency(Some(frequency.max(1.0e-6)));
    if octaves > 1 {
        noise.set_fractal_type(Some(FractalType::FBm));
        noise.set_fractal_octaves(Some(octaves));
        noise.set_fractal_lacunarity(Some(2.0));
        noise.set_fractal_gain(Some(0.5));
    }
    noise
}

fn ridged(seed: u32, frequency: f32, octaves: i32, gain: f32) -> FastNoiseLite {
    let mut noise = simplex(seed, frequency, octaves);
    noise.set_fractal_type(Some(FractalType::Ridged));
    noise.set_fractal_gain(Some(gain));
    // Weighted strength tilts the fractal towards its strongest octaves,
    // giving mountain crests a coherent spine instead of isolated spikes.
    noise.set_fractal_weighted_strength(Some(0.55));
    noise
}

fn ping_pong(seed: u32, frequency: f32, octaves: i32) -> FastNoiseLite {
    let mut noise = simplex(seed, frequency, octaves);
    noise.set_fractal_type(Some(FractalType::PingPong));
    noise.set_fractal_ping_pong_strength(Some(2.0));
    noise
}

/// All 2-D fields sampled by the terrain pipeline.
pub struct FieldSet {
    pub warp_x: FastNoiseLite,
    pub warp_z: FastNoiseLite,

    // Macro structure.
    pub continents: FastNoiseLite,
    pub erosion: FastNoiseLite,
    pub range_mask: FastNoiseLite,
    pub ranges: FastNoiseLite,
    pub ridge_detail: FastNoiseLite,
    pub peaks: FastNoiseLite,
    pub plateaus: FastNoiseLite,

    // Meso and micro structure.
    pub hills: FastNoiseLite,
    pub cliffs: FastNoiseLite,
    pub canyons: FastNoiseLite,
    pub dunes: FastNoiseLite,
    pub crags: FastNoiseLite,

    // Coasts and water.
    pub islands: FastNoiseLite,
    pub archipelago: FastNoiseLite,
    pub river: FastNoiseLite,
    pub river_detail: FastNoiseLite,
    pub lakes: FastNoiseLite,
    pub discharge: FastNoiseLite,

    // Climate.
    pub temperature: FastNoiseLite,
    pub humidity: FastNoiseLite,
    pub forest: FastNoiseLite,

    // Fantasy relief.
    pub fantasy: FastNoiseLite,
    pub spires: FastNoiseLite,

    /// Noise reused for volcano flank gullies.
    pub gullies: FastNoiseLite,
}

impl FieldSet {
    pub fn new(seed: u32, config: &GenerationConfig) -> Self {
        let s = |index: u32| {
            seed.wrapping_mul(0x9e37_79b9)
                .wrapping_add(index.wrapping_mul(0x85eb_ca6b))
        };
        // Horizontal feature size: a larger `terrain_scale` means larger
        // continents, so frequencies are divided by it.
        let scale = 1.0 / config.terrain_scale;
        let octave = config.quality.octave_bonus();
        let macro_octaves = (5 + octave).clamp(2, 8);
        let meso_octaves = (3 + octave).clamp(1, 6);
        let micro_octaves = (2 + octave).clamp(1, 4);
        let biome_scale = config.biome_scale.recip();

        Self {
            warp_x: simplex(s(1), 0.0024 * scale, 3 + octave.max(0)),
            warp_z: simplex(s(2), 0.0024 * scale, 3 + octave.max(0)),

            continents: simplex(s(3), 0.00078 * scale, macro_octaves),
            erosion: simplex(s(4), 0.0017 * scale, 4 + octave.max(0)),
            range_mask: simplex(s(5), 0.0011 * scale, 3),
            ranges: ridged(
                s(6),
                0.0028 * scale * config.mountain_frequency,
                (4 + octave).clamp(2, 7),
                0.52,
            ),
            ridge_detail: ridged(
                s(7),
                0.011 * scale * config.mountain_frequency,
                (3 + octave).clamp(1, 5),
                0.48,
            ),
            peaks: simplex(s(8), 0.0055 * scale, meso_octaves),
            plateaus: simplex(s(9), 0.0032 * scale, 3),

            hills: simplex(s(10), 0.0105 * scale, meso_octaves),
            cliffs: ridged(s(11), 0.019 * scale, (2 + octave).clamp(1, 5), 0.5),
            canyons: simplex(s(12), 0.0036 * scale, 3),
            dunes: ridged(s(13), 0.024 * scale, micro_octaves, 0.5),
            crags: ridged(s(14), 0.032 * scale, micro_octaves, 0.55),

            islands: simplex(s(15), 0.0105 * scale, meso_octaves),
            archipelago: simplex(s(16), 0.0019 * scale, 3),
            river: simplex(s(17), 0.0015 * scale, 3),
            river_detail: simplex(s(18), 0.0042 * scale, 2),
            lakes: simplex(s(19), 0.0040 * scale, 2),
            discharge: simplex(s(20), 0.0013 * scale, 2),

            temperature: simplex(s(21), 0.00062 * biome_scale, 3),
            humidity: simplex(s(22), 0.00086 * biome_scale, 3),
            forest: simplex(s(23), 0.012 * biome_scale, 2),

            fantasy: ridged(s(24), 0.0065 * scale, 4, 0.5),
            spires: ping_pong(s(25), 0.055 * scale, 2),

            gullies: simplex(s(26), 0.046 * scale, 2),
        }
    }
}
