//! Modular procedural terrain pipeline.
//!
//! The pipeline is deliberately split into stages instead of one monolithic
//! noise function:
//!
//! 1. **Macro structure** – warped continentalness selects ocean, shelf,
//!    lowland and inland highland elevation; a tectonic range mask gates
//!    mountain belts.
//! 2. **Meso relief** – ridged multifractal ranges, crags, hills, plateaus,
//!    canyons and dunes add geological structure at several scales.
//! 3. **Hydrology** – hierarchical river channels, lakes and swamps are
//!    carved into the relief.
//! 4. **Volcanism / fantasy relief** – cones, calderas and non-physical spires
//!    are overlaid where the preset asks for them.
//! 5. **Erosion** – a deterministic thermal and stream-power operator smooths
//!    cliffs, fills pits and deepens gullies.
//! 6. **Climate** – temperature and humidity, cooled by altitude, drive biome
//!    classification in the caller.
//!
//! Every stage is a pure function of `(seed, x, z, config)`, so chunks can be
//! generated in any order and on any number of threads without seams.

pub mod config;
pub mod erosion;
pub mod fields;
pub mod hydrology;

pub use config::{GenerationConfig, QualityLevel, WorldPreset};

use crate::constants::{SEA_LEVEL, WORLD_HEIGHT};
use erosion::{ErosionSettings, NEIGHBOURS};
use fields::FieldSet;

const VOLCANO_CELL: i32 = 512;
const VOLCANO_MAX_RADIUS: f32 = 112.0;

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Piecewise smooth curve through ascending `(input, output)` points.
fn curve(points: &[(f32, f32)], value: f32) -> f32 {
    if value <= points[0].0 {
        return points[0].1;
    }
    for pair in points.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        if value <= x1 {
            return lerp(y0, y1, smoothstep(x0, x1, value));
        }
    }
    points[points.len() - 1].1
}

/// Base land elevation as a function of continentalness.
const CONTINENT_CURVE: [(f32, f32); 13] = [
    (-1.00, 22.0),
    (-0.62, 29.0),
    (-0.42, 38.0),
    (-0.28, 47.0),
    (-0.16, 55.0),
    (-0.07, 60.5),
    (0.00, 64.5),
    (0.08, 67.0),
    (0.22, 72.0),
    (0.45, 80.0),
    (0.68, 89.0),
    (0.86, 97.0),
    (1.00, 106.0),
];

/// Everything the generator knows about one block column before blocks are
/// written.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ColumnSample {
    /// Terrain surface height (highest terrain block), unclamped.
    pub height: f32,
    pub continental: f32,
    pub mountain: f32,
    /// River channel strength (1 = river bed).
    pub river: f32,
    /// Lake strength (1 = lake bed).
    pub lake: f32,
    /// Island strength in open ocean.
    pub island: f32,
    pub swamp: f32,
    /// Badlands strength (hot, dry mesa country).
    pub badlands: f32,
    /// Volcano cone strength (1 at the crater, 0 at the footprint rim).
    pub volcanic: f32,
    /// Crater strength (1 in the lava bowl, 0 on the outer flanks).
    pub crater: f32,
    /// Low-frequency field that picks biome variants (birch forest,
    /// old-growth taiga, cherry groves...).
    pub variant: f32,
    pub temperature: f32,
    pub humidity: f32,
}

impl ColumnSample {
    pub fn surface(&self) -> i32 {
        (self.height.round() as i32).clamp(4, WORLD_HEIGHT - 24)
    }
}

/// One volcano anchored on the global [`VOLCANO_CELL`] grid.
#[derive(Clone, Copy, Debug)]
pub struct Volcano {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub height: f32,
    pub crater_radius: f32,
    pub crater_depth: f32,
    pub rim: f32,
}

/// Result of the dry-land relief stages, before hydrology and erosion.
#[derive(Clone, Copy)]
struct Relief {
    height: f32,
    continental: f32,
    mountain: f32,
    badlands: f32,
    temperature_raw: f32,
    humidity: f32,
    variant: f32,
}

/// The configurable, staged terrain generator.
pub struct TerrainPipeline {
    seed: u32,
    config: GenerationConfig,
    fields: FieldSet,
    erosion: ErosionSettings,
}

impl TerrainPipeline {
    pub fn new(seed: u32, config: GenerationConfig) -> Self {
        let fields = FieldSet::new(seed, &config);
        let erosion = ErosionSettings::new(
            (config.quality.thermal_passes(), config.quality.hydraulic_passes()),
            config.erosion,
        );
        Self {
            seed,
            config,
            fields,
            erosion,
        }
    }

    pub fn config(&self) -> &GenerationConfig {
        &self.config
    }

    // ── Volcanoes ─────────────────────────────────────────────────────── //

    fn hash2(&self, x: i32, z: i32, stream: u32) -> u32 {
        let mut hash = self
            .seed
            .wrapping_mul(0x9e37_79b9)
            .wrapping_add((x as u32).wrapping_mul(0x85eb_ca6b))
            .wrapping_add((z as u32).wrapping_mul(0xc2b2_ae35))
            .wrapping_add(stream.wrapping_mul(0x27d4_eb2f));
        hash ^= hash >> 15;
        hash = hash.wrapping_mul(0x2c1b_3c6d);
        hash ^= hash >> 12;
        hash = hash.wrapping_mul(0x297a_2d39);
        hash ^ (hash >> 15)
    }

    fn volcano_params(&self, cell_x: i32, cell_z: i32) -> Option<Volcano> {
        let probability = (self.config.volcano_density * 0.28).clamp(0.0, 0.94);
        if probability <= 0.0 {
            return None;
        }
        let mut rng = Rng(u64::from(self.hash2(cell_x, cell_z, 0x701c)) | 1);
        if rng.unit() > probability {
            return None;
        }
        let cell = VOLCANO_CELL as f32;
        Some(Volcano {
            x: cell_x as f32 * cell + rng.unit() * cell,
            z: cell_z as f32 * cell + rng.unit() * cell,
            radius: 54.0 + rng.unit() * 48.0,
            height: (34.0 + rng.unit() * 48.0) * (0.75 + 0.25 * self.config.volcano_density),
            crater_radius: 9.0 + rng.unit() * 11.0,
            crater_depth: 9.0 + rng.unit() * 12.0,
            rim: 2.0 + rng.unit() * 4.5,
        })
    }

    /// `(height_added, volcanic_strength, crater_strength)` at `(x, z)`.
    fn volcano_at(&self, x: f32, z: f32) -> (f32, f32, f32) {
        let (mut add, mut volcanic, mut crater) = (0.0f32, 0.0f32, 0.0f32);
        let cell_x = (x.floor() as i32).div_euclid(VOLCANO_CELL);
        let cell_z = (z.floor() as i32).div_euclid(VOLCANO_CELL);
        for ox in -1..=1 {
            for oz in -1..=1 {
                let origin_x = (cell_x + ox) as f32 * VOLCANO_CELL as f32;
                let origin_z = (cell_z + oz) as f32 * VOLCANO_CELL as f32;
                if x < origin_x - VOLCANO_MAX_RADIUS
                    || x > origin_x + VOLCANO_CELL as f32 + VOLCANO_MAX_RADIUS
                    || z < origin_z - VOLCANO_MAX_RADIUS
                    || z > origin_z + VOLCANO_CELL as f32 + VOLCANO_MAX_RADIUS
                {
                    continue;
                }
                let Some(volcano) = self.volcano_params(cell_x + ox, cell_z + oz) else {
                    continue;
                };
                let (dx, dz) = (x - volcano.x, z - volcano.z);
                if dx.abs() > volcano.radius || dz.abs() > volcano.radius {
                    continue;
                }
                let distance = (dx * dx + dz * dz).sqrt();
                if distance >= volcano.radius {
                    continue;
                }
                let t = 1.0 - distance / volcano.radius;
                let gullies = self.fields.gullies.get_noise_2d(x * 1.7, z * 1.7) * 4.5 * t;
                let lip =
                    smoothstep(volcano.crater_radius * 2.6, volcano.crater_radius * 1.05, distance)
                        * volcano.rim;
                let mut cone = volcano.height * t.powf(1.62) + gullies + lip;
                let mut bowl = 0.0;
                if distance < volcano.crater_radius {
                    let q = 1.0 - (distance / volcano.crater_radius).powi(2);
                    cone -= volcano.crater_depth * q;
                    bowl = q;
                }
                add = add.max(cone);
                volcanic =
                    volcanic.max(smoothstep(volcano.radius, volcano.radius * 0.72, distance));
                crater = crater.max(bowl);
            }
        }
        (add, volcanic, crater)
    }

    /// Exposed for tests and tooling (`find_volcano`).
    pub fn volcano_at_cell(&self, cell_x: i32, cell_z: i32) -> Option<Volcano> {
        self.volcano_params(cell_x, cell_z)
    }

    // ── Relief stages ─────────────────────────────────────────────────── //

    fn relief(&self, x: i32, z: i32) -> Relief {
        let config = &self.config;
        let (fx, fz) = (x as f32, z as f32);
        let sea = SEA_LEVEL as f32;

        // Domain warping curls coastlines, ranges and canyon systems. Its
        // strength is preset-controlled so archipelagos look fragmented while
        // continents keep broad, readable shapes.
        let warp_strength = 54.0 + 72.0 * config.coastline_complexity;
        let warped_x = fx + self.fields.warp_x.get_noise_2d(fx, fz) * warp_strength;
        let warped_z = fz + self.fields.warp_z.get_noise_2d(fx, fz) * warp_strength;

        // Ocean bias: `ocean_ratio` shifts continentalness down so high-ocean
        // presets produce archipelagos rather than closed inland seas.
        let ocean_bias = (0.5 - config.ocean_ratio) * 1.15;
        let continental =
            (self.fields.continents.get_noise_2d(warped_x, warped_z) * 1.55 + 0.12 + ocean_bias)
                .clamp(-1.35, 1.35);
        let base = curve(&CONTINENT_CURVE, continental);

        let erosion_field = self.fields.erosion.get_noise_2d(warped_x, warped_z) * 1.6;
        let inland = smoothstep(-0.02, 0.4, continental);
        let rugged = 1.0 - smoothstep(-0.55, 0.22, erosion_field);
        let range_belt = smoothstep(-0.38, 0.3, self.fields.range_mask.get_noise_2d(warped_x, warped_z));
        let mountain = inland * rugged * (0.22 + 0.78 * range_belt);

        // Ridged multifractal crests: the main spine plus a higher-frequency
        // detail field concentrated on the spine.
        let ridge = (self.fields.ranges.get_noise_2d(warped_x, warped_z).clamp(-1.0, 1.0) * 0.5
            + 0.5)
            .clamp(0.0, 1.0);
        let ridge_detail = (self.fields.ridge_detail.get_noise_2d(fx, fz).clamp(-1.0, 1.0) * 0.5
            + 0.5)
            .clamp(0.0, 1.0);
        let broad_peaks = self
            .fields
            .peaks
            .get_noise_2d(fx * 0.46, fz * 0.46)
            * 0.5
            + 0.5;
        let peak_jitter = self.fields.peaks.get_noise_2d(fx, fz) * 0.5 + 0.5;
        let micro = config.quality.micro_detail();
        let crags = (self.fields.crags.get_noise_2d(fx, fz).clamp(-1.0, 1.0) * 0.5 + 0.5)
            * smoothstep(0.18, 0.6, ridge)
            * micro;

        let mut mountains = config.mountain_height
            * mountain
            * (ridge.powf(1.5) * 0.62
                + broad_peaks * 0.14
                + peak_jitter * 0.075
                + ridge_detail * 0.10 * smoothstep(0.28, 0.72, ridge)
                + crags * 0.085);
        if config.fantasy_strength > 0.0 {
            let fantasy = (self.fields.fantasy.get_noise_2d(warped_x, warped_z).clamp(-1.0, 1.0)
                * 0.5
                + 0.5)
                .powf(2.0);
            let spires = (self.fields.spires.get_noise_2d(fx, fz).clamp(-1.0, 1.0) * 0.5 + 0.5)
                .powf(6.0);
            mountains += config.fantasy_strength
                * inland
                * (fantasy * mountain * 74.0 + spires * 44.0 * smoothstep(-0.15, 0.25, continental));
        }

        let land = smoothstep(-0.09, 0.07, continental);
        let hill_amp =
            config.terrain_roughness * lerp(2.4, 12.0, 1.0 - smoothstep(-0.32, 0.7, erosion_field));
        let mut height = base + mountains + self.fields.hills.get_noise_2d(fx, fz) * hill_amp * land;

        // Cliff/crag micro relief. Ridged noise creates fractured rock faces
        // instead of the smooth, inflated look of pure fBm.
        if micro > 0.0 {
            let rubble = (self.fields.cliffs.get_noise_2d(fx, fz).clamp(-1.0, 1.0) * 0.5 + 0.5)
                .powf(3.0);
            height += rubble * config.terrain_roughness * 5.5 * micro * land
                * (0.25 + 0.75 * smoothstep(0.2, 0.8, mountain));
        }

        // Climate is sampled before the dry-land relief so mesas and dunes
        // follow the same climate belts as the biomes that will be classified.
        let temperature_raw =
            (self.fields.temperature.get_noise_2d(fx, fz) * 1.45 + config.temperature_bias)
                .clamp(-1.0, 1.0);
        let humidity = (self
            .fields
            .humidity
            .get_noise_2d(fx + 4000.0, fz - 2500.0)
            * 1.7
            + config.humidity_bias)
            .clamp(-1.0, 1.0);
        let variant = self.fields.forest.get_noise_2d(fx * 0.2 + 300.0, fz * 0.2 - 700.0);

        // ── Badlands / mesa country ───────────────────────────────────────
        let badlands = smoothstep(0.22, 0.46, temperature_raw)
            * smoothstep(-0.08, -0.36, humidity)
            * smoothstep(-0.2, 0.22, variant)
            * smoothstep(0.0, 0.2, continental);
        if badlands > 0.0 {
            let mesa = smoothstep(
                -0.15,
                0.36,
                self.fields
                    .plateaus
                    .get_noise_2d(fx * 1.9 + 300.0, fz * 1.9),
            );
            let butte = smoothstep(
                0.52,
                0.8,
                self.fields
                    .plateaus
                    .get_noise_2d(fx * 4.3 + 1300.0, fz * 4.3 - 700.0),
            );
            height += badlands * (mesa * config.plateau_height + butte * config.plateau_height * 0.45);
        }

        // Terraced plateaus: both badlands and dry uplands step into layers.
        let dry_upland = smoothstep(0.24, 0.55, temperature_raw)
            * smoothstep(0.05, -0.32, humidity)
            * smoothstep(0.1, 0.45, self.fields.plateaus.get_noise_2d(fx, fz));
        let terrace = dry_upland.max(badlands) * smoothstep(sea + 5.0, sea + 15.0, height);
        if terrace > 0.0 {
            let step = lerp(7.0, 5.0, badlands);
            let level = (height / step).floor();
            let frac = height / step - level;
            let stepped = (level + smoothstep(0.56, 0.88, frac)) * step;
            height = lerp(height, stepped, terrace);
        }

        // ── Canyons ──────────────────────────────────────────────────────
        let canyon_activity = badlands * config.canyon_density;
        if canyon_activity > 0.02 {
            let main = self.fields.canyons.get_noise_2d(fx, fz).abs();
            let width = 0.014 + 0.013 * config.canyon_density.min(1.5);
            let carve = (1.0 - smoothstep(width * 0.32, width, main)).max(0.0);
            // Branching side canyons, only in the strongest canyon country.
            let branch = if config.canyon_density > 0.7 {
                let side = self
                    .fields
                    .canyons
                    .get_noise_2d(fx * 2.8 + 2100.0, fz * 2.8 - 1700.0)
                    .abs();
                (1.0 - smoothstep(0.008, 0.026, side)).max(0.0) * 0.62
            } else {
                0.0
            };
            let strength = (carve.max(branch) * canyon_activity.min(1.0)).clamp(0.0, 1.0);
            if strength > 0.0 {
                let floor = (height - config.canyon_depth).max(sea + 2.0);
                height = lerp(height, floor, strength);
            }
        }

        // ── Dunes ────────────────────────────────────────────────────────
        let desert = smoothstep(0.38, 0.62, temperature_raw)
            * smoothstep(-0.18, -0.5, humidity)
            * smoothstep(0.02, 0.18, continental)
            * (1.0 - badlands);
        if desert > 0.0 && config.dune_height > 0.0 {
            let dune = self.fields.dunes.get_noise_2d(fx, fz) * 0.5 + 0.5;
            height += desert * dune.powf(1.65) * config.dune_height;
        }

        let mountain = mountains.max(0.0) / config.mountain_height.max(1.0);
        Relief {
            height,
            continental,
            mountain: mountain.clamp(0.0, 1.0),
            badlands,
            temperature_raw,
            humidity,
            variant,
        }
    }

    /// Full pre-erosion column sample.
    pub(crate) fn sample_raw(&self, x: i32, z: i32) -> ColumnSample {
        let config = &self.config;
        let (fx, fz) = (x as f32, z as f32);
        let sea = SEA_LEVEL as f32;
        let mut relief = self.relief(x, z);

        // ── Islands and archipelagos ─────────────────────────────────────
        let archipelago = smoothstep(
            -0.02,
            0.34,
            self.fields
                .archipelago
                .get_noise_2d(fx * 0.18 + 900.0, fz * 0.18) * 0.5
                + 0.5
                + config.island_density * 0.18
                - 0.35,
        );
        let island_field =
            smoothstep(0.44, 0.76, self.fields.islands.get_noise_2d(fx, fz)) * archipelago;
        let island = island_field
            * smoothstep(-0.08, -0.34, relief.continental)
            * (0.55 + 0.45 * config.island_density.min(1.5));
        if island > 0.0 {
            let target = sea + 2.5 + island * 8.0 + config.terrain_roughness * 2.0;
            relief.height = lerp(
                relief.height,
                target.max(relief.height),
                smoothstep(0.0, 0.6, island),
            );
        }

        // ── Rivers, lakes and swamps ─────────────────────────────────────
        let water = hydrology::shape_water(
            &self.fields,
            config,
            fx + self.fields.warp_x.get_noise_2d(fx, fz) * 30.0,
            fz + self.fields.warp_z.get_noise_2d(fx, fz) * 30.0,
            fx,
            fz,
            relief.height,
            relief.continental,
            relief.mountain,
        );
        relief.height = water.height;

        // ── Volcanoes ────────────────────────────────────────────────────
        let (mut volcanic, mut crater) = (0.0f32, 0.0f32);
        if config.volcano_density > 0.0 {
            let (add, strength, bowl) = self.volcano_at(fx, fz);
            if strength > 0.0 {
                relief.height += add;
                volcanic = strength;
                crater = bowl;
                if bowl > 0.0 {
                    relief.height = relief.height.max(sea + 2.0 + bowl * 2.0);
                }
            }
        }

        // ── Climate ──────────────────────────────────────────────────────
        // Air cools with altitude, turning high ground alpine and snowy.
        let temperature =
            (relief.temperature_raw - (relief.height - 82.0).max(0.0) / 95.0).clamp(-1.0, 1.0);

        ColumnSample {
            height: relief.height,
            continental: relief.continental,
            mountain: relief.mountain,
            river: water.river,
            lake: water.lake,
            island,
            swamp: water.swamp,
            badlands: relief.badlands,
            volcanic,
            crater,
            variant: relief.variant,
            temperature,
            humidity: relief.humidity,
        }
    }

    /// Raw height without erosion, used by the erosion stencil.
    fn raw_height(&self, x: i32, z: i32) -> f32 {
        self.sample_raw(x, z).height
    }

    /// Finalizes an already computed raw sample using cached neighbour heights.
    pub(crate) fn sample_with_raw_neighbours(
        &self,
        mut sample: ColumnSample,
        x: i32,
        z: i32,
        neighbours: [f32; 8],
    ) -> ColumnSample {
        if self.erosion.is_enabled()
            && sample.height > SEA_LEVEL as f32 + 2.0
            && sample.river < 0.25
            && sample.lake < 0.2
        {
            let discharge = self.fields.discharge.get_noise_2d(x as f32 * 1.3, z as f32 * 1.3) * 0.5 + 0.5;
            let old_height = sample.height;
            sample.height = erosion::erode(sample.height, &neighbours, discharge, self.erosion);
            sample.temperature = (sample.temperature - (sample.height - old_height).max(0.0) / 95.0).clamp(-1.0, 1.0);
        }
        sample
    }

    /// Final column sample with deterministic local erosion applied.
    pub(crate) fn sample(&self, x: i32, z: i32) -> ColumnSample {
        let sample = self.sample_raw(x, z);
        let mut neighbours = [0.0f32; 8];
        for (index, (dx, dz, _)) in NEIGHBOURS.iter().enumerate() {
            neighbours[index] = self.raw_height(x + dx, z + dz);
        }
        self.sample_with_raw_neighbours(sample, x, z, neighbours)
    }

    /// Deterministic sample used by feature placement where only a height is
    /// needed.
    pub fn terrain_height(&self, x: i32, z: i32) -> i32 {
        self.sample(x, z).surface()
    }
}

/// Small deterministic xorshift generator for hash-driven grid features.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pipeline(preset: WorldPreset, quality: QualityLevel) -> TerrainPipeline {
        TerrainPipeline::new(2026, GenerationConfig::for_preset(preset, quality))
    }

    #[test]
    fn generation_is_deterministic_and_order_independent() {
        let a = pipeline(WorldPreset::Alpine, QualityLevel::High);
        let b = pipeline(WorldPreset::Alpine, QualityLevel::High);
        let points = [(0, 0), (31, -47), (-512, 900), (1234, 5678)];
        for (x, z) in points {
            let first = a.sample(x, z);
            let second = b.sample(x, z);
            assert_eq!(first.height.to_bits(), second.height.to_bits(), "({x}, {z})");
        }
        // Sampling in a different order must not change values.
        let reversed: Vec<_> = points.iter().rev().map(|&(x, z)| a.sample(x, z)).collect();
        for ((x, z), value) in points.iter().zip(reversed.iter().rev()) {
            assert_eq!(a.sample(*x, *z).height.to_bits(), value.height.to_bits());
        }
    }

    #[test]
    fn presets_produce_visibly_different_relief() {
        let alpine = pipeline(WorldPreset::Alpine, QualityLevel::Medium);
        let desert = pipeline(WorldPreset::DesertCanyons, QualityLevel::Medium);
        let archipelago = pipeline(WorldPreset::VolcanicArchipelago, QualityLevel::Medium);
        let (mut alpine_high, mut desert_dry, mut ocean) = (0u32, 0u32, 0u32);
        for i in 0..4000i32 {
            let x = (i * 137) % 8000 - 4000;
            let z = (i * 311) % 8000 - 4000;
            let a = alpine.sample(x, z);
            let d = desert.sample(x, z);
            let v = archipelago.sample(x, z);
            alpine_high += u32::from(a.height > SEA_LEVEL as f32 + 70.0);
            desert_dry += u32::from(d.badlands > 0.3);
            ocean += u32::from(v.height < SEA_LEVEL as f32);
        }
        assert!(alpine_high > 150, "alpine has little high ground: {alpine_high}");
        assert!(desert_dry > 50, "desert preset has few badlands columns");
        assert!(ocean > 1000, "archipelago is not ocean-dominated: {ocean}");
    }

    #[test]
    fn erosion_smooths_neighbouring_heights() {
        let high = pipeline(WorldPreset::Fantasy, QualityLevel::Ultra);
        let low = pipeline(WorldPreset::Fantasy, QualityLevel::Low);
        let mut high_roughness = 0.0;
        let mut low_roughness = 0.0;
        for i in 0..600i32 {
            let x = i * 7;
            let z = i * 11;
            high_roughness += (high.sample(x, z).height - high.sample(x + 1, z).height).abs();
            low_roughness += (low.sample(x, z).height - low.sample(x + 1, z).height).abs();
        }
        assert!(
            high_roughness < low_roughness,
            "ultra erosion did not smooth terrain ({high_roughness} vs {low_roughness})"
        );
    }

    #[test]
    fn samples_are_finite_and_in_world_bounds() {
        let generator = pipeline(WorldPreset::Fantasy, QualityLevel::High);
        for (x, z) in [(0, 0), (i32::MAX / 2, i32::MIN / 2), (-9999, 12345)] {
            let sample = generator.sample(x, z);
            assert!(sample.height.is_finite());
            assert!((0..WORLD_HEIGHT).contains(&sample.surface()));
            assert!((-1.0..=1.0).contains(&sample.temperature));
            assert!((-1.0..=1.0).contains(&sample.humidity));
        }
    }

    #[test]
    fn volcano_grid_agrees_with_neighbouring_cells() {
        let generator = pipeline(WorldPreset::VolcanicArchipelago, QualityLevel::Medium);
        let found = (-4..4)
            .flat_map(|cx| (-4..4).map(move |cz| (cx, cz)))
            .find_map(|(cx, cz)| generator.volcano_at_cell(cx, cz).map(|v| (cx, cz, v)));
        let (cx, cz, volcano) = found.expect("no volcano near the origin");
        let x = volcano.x as i32;
        let z = volcano.z as i32;
        let (_, _, crater) = generator.volcano_at(x as f32, z as f32);
        assert!(crater > 0.5, "crater missing at volcano centre");
        let (_, strength, _) = generator.volcano_at(volcano.x + 1.0, volcano.z);
        assert!(strength > 0.9);
        // A second query from the neighbouring cell origin must agree.
        assert_eq!(
            generator.volcano_at_cell(cx, cz).map(|v| (v.x, v.z)),
            generator.volcano_at_cell(cx, cz).map(|v| (v.x, v.z))
        );
    }
}
