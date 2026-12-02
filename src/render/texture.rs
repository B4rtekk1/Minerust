use image::GenericImageView;
use std::path::Path;

use crate::constants::{ATLAS_COLUMNS, TEXTURE_LAYERS, TEXTURE_SIZE};

/// Loads the block texture atlas from disk and extracts its tiles into a
/// flat, layer-ordered byte array suitable for upload as a `Texture2DArray`.
///
/// The atlas is a grid of square tiles, [`ATLAS_COLUMNS`] wide, holding
/// [`TEXTURE_LAYERS`] tiles. Tiles are read in row-major order
/// (left-to-right, top-to-bottom) and concatenated so that layer `i`
/// occupies bytes `[i * tile² * 4 .. (i+1) * tile² * 4]`.
///
/// # Returns
/// A tuple `(data, tile_width, tile_height)` where `data` is the raw RGBA8
/// pixel data in layer order.
///
/// # Errors
/// Returns a descriptive `String` if the file cannot be opened or does not
/// hold a full grid of [`TEXTURE_LAYERS`] square tiles.
pub fn load_texture_atlas_from_file<P: AsRef<Path>>(
    path: P,
) -> Result<(Vec<u8>, u32, u32), String> {
    let img = image::open(path).map_err(|e| format!("Failed to load texture: {}", e))?;
    let rgba = img.to_rgba8();
    let (width, height) = img.dimensions();

    let rows = TEXTURE_LAYERS.div_ceil(ATLAS_COLUMNS);
    if width % ATLAS_COLUMNS != 0 || height % rows != 0 {
        return Err(format!(
            "Texture atlas {}x{} is not a {}x{} tile grid (re-run tools/generate_block_textures.py)",
            width, height, ATLAS_COLUMNS, rows
        ));
    }

    let tile_w = width / ATLAS_COLUMNS;
    let tile_h = height / rows;

    if tile_w != tile_h {
        return Err(format!(
            "Texture atlas tiles are not square: {}x{}",
            tile_w, tile_h
        ));
    }

    let mut layers = Vec::with_capacity((tile_w * tile_h * 4 * TEXTURE_LAYERS) as usize);

    // Extract each tile in row-major order and append it as a contiguous layer.
    for i in 0..TEXTURE_LAYERS {
        let col = i % ATLAS_COLUMNS;
        let row = i / ATLAS_COLUMNS;
        let start_x = col * tile_w;
        let start_y = row * tile_h;

        // Only cutout materials (leaves, dead bushes) are alpha-tested.
        // Stray transparent texels elsewhere would show through the opaque
        // terrain pipeline (which skips `discard` for early depth testing),
        // so seal them.
        let cutout = crate::render::quad::is_cutout_material(i as u8);
        for y in 0..tile_h {
            for x in 0..tile_w {
                let mut pixel = rgba.get_pixel(start_x + x, start_y + y).0;
                if !cutout && i != crate::constants::TEX_WATER as u32 {
                    pixel[3] = 255;
                }
                layers.extend_from_slice(&pixel);
            }
        }
    }

    Ok((layers, tile_w, tile_h))
}

/// Procedurally generates a [`TEXTURE_LAYERS`]-layer RGBA8 texture array at runtime.
///
/// Each layer is a `TEXTURE_SIZE × TEXTURE_SIZE` tile whose appearance is
/// driven by a fast integer hash function, avoiding any file I/O.  This is
/// useful as a fallback when no atlas file is present, or during development.
///
/// The returned `Vec` is packed in layer-major order: layer `i` occupies
/// bytes `[i * TEXTURE_SIZE² * 4 .. (i+1) * TEXTURE_SIZE² * 4]`, matching
/// the layout expected by a `Texture2DArray` upload.
///
/// # Texture index mapping
/// | Index | Block         | Notes                                      |
/// |-------|---------------|--------------------------------------------|
/// | 0     | Grass top     | Green with subtle noise                    |
/// | 1     | Grass side    | Green strip (top 3 px) over dirt           |
/// | 2     | Dirt          | Brown with noise                           |
/// | 3     | Stone         | Grey with noise                            |
/// | 4     | Sand          | Light tan with noise                       |
/// | 5     | Water         | Semi-transparent blue (alpha 200)          |
/// | 6     | Wood side     | Bark with vertical stripe pattern          |
/// | 7     | Wood top      | Concentric ring pattern                    |
/// | 8     | Leaves        | Green with transparent holes (alpha 0/240) |
/// | 9     | Bedrock       | Very dark gray with noise                  |
/// | 10    | Snow          | Near-white with slight blue tint           |
/// | 11    | Gravel        | Grey with pebble pattern                   |
/// | 12    | Clay          | Muted gray-pink with noise                 |
/// | 13    | Ice           | Light blue, semi-transparent (alpha 220)   |
/// | 14    | Cactus        | Green with darker border                   |
/// | 15    | Dead bush     | Sparse brown branches, mostly transparent  |
pub fn generate_texture_atlas() -> Vec<u8> {
    let total_pixels = (TEXTURE_SIZE * TEXTURE_SIZE * TEXTURE_LAYERS) as usize;
    let mut data = vec![0u8; total_pixels * 4];

    /// Writes one RGBA pixel into `data` at the given layer and pixel coordinates.
    ///
    /// Silently does nothing if the computed index would exceed the buffer,
    /// guarding against accidental out-of-bounds writes during development.
    let set_pixel = |data: &mut [u8], tex_idx: u32, x: u32, y: u32, r: u8, g: u8, b: u8, a: u8| {
        let layer_size = (TEXTURE_SIZE * TEXTURE_SIZE * 4) as usize;
        let layer_offset = tex_idx as usize * layer_size;
        let pixel_offset = ((y * TEXTURE_SIZE + x) * 4) as usize;
        let idx = layer_offset + pixel_offset;

        if idx + 3 < data.len() {
            data[idx] = r;
            data[idx + 1] = g;
            data[idx + 2] = b;
            data[idx + 3] = a;
        }
    };

    /// A fast, seed-able integer hash that maps `(x, y, seed)` to a pseudo-random
    /// byte in `[0, 255]`.  Used to add per-pixel noise to every texture.
    ///
    /// The constants are from well-known hash multiplier families (Knuth,
    /// Murmur-style) and produce good avalanche with minimal arithmetic.
    let hash = |x: u32, y: u32, seed: u32| -> u8 {
        let n = x
            .wrapping_mul(374_761_393)
            .wrapping_add(y.wrapping_mul(668_265_263))
            .wrapping_add(seed);
        let n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
        ((n ^ (n >> 16)) & 0xFF) as u8
    };

    for tex_idx in 0..TEXTURE_LAYERS {
        for y in 0..TEXTURE_SIZE {
            for x in 0..TEXTURE_SIZE {
                let (r, g, b, a) = match tex_idx {
                    // --- Grass top: solid green with per-pixel brightness noise ---
                    0 => {
                        let noise = hash(x, y, 0) as i32 - 128;
                        let g_val = (100 + noise / 8).clamp(60, 140) as u8;
                        (50, g_val, 30, 255)
                    }

                    // --- Grass side: green cap (top 3 rows) blending into dirt ---
                    1 => {
                        if y < 3 {
                            // Green cap strip.
                            let noise = hash(x, y, 1) as i32 - 128;
                            let g_val = (100 + noise / 8).clamp(60, 140) as u8;
                            (50, g_val, 30, 255)
                        } else {
                            // Dirt body.
                            let noise = hash(x, y, 2) as i32 - 128;
                            let base = 139 + noise / 10;
                            (
                                base.clamp(100, 160) as u8,
                                (base - 40).clamp(60, 120) as u8,
                                (base - 80).clamp(20, 60) as u8,
                                255,
                            )
                        }
                    }

                    // --- Dirt: noisy brown ---
                    2 => {
                        let noise = hash(x, y, 3) as i32 - 128;
                        let base = 139 + noise / 8;
                        (
                            base.clamp(100, 170) as u8,
                            (base - 40).clamp(60, 130) as u8,
                            (base - 80).clamp(20, 70) as u8,
                            255,
                        )
                    }

                    // --- Stone: noisy mid-grey ---
                    3 => {
                        let noise = hash(x, y, 4) as i32 - 128;
                        let base = 128 + noise / 6;
                        let v = base.clamp(90, 160) as u8;
                        (v, v, v, 255)
                    }

                    // --- Sand: warm tan with gentle noise ---
                    4 => {
                        let noise = hash(x, y, 5) as i32 - 128;
                        let base = 220 + noise / 12;
                        (
                            base.clamp(180, 240) as u8,
                            (base - 20).clamp(160, 220) as u8,
                            (base - 80).clamp(100, 160) as u8,
                            255,
                        )
                    }

                    // --- Water: semi-transparent blue with ripple noise ---
                    5 => {
                        let noise = hash(x, y, 6) as i32 - 128;
                        let b_val = 180 + noise / 10;
                        (
                            30,
                            (100 + noise / 15) as u8,
                            b_val.clamp(150, 220) as u8,
                            200, // Semi-transparent so underlying geometry shows through.
                        )
                    }

                    // --- Wood side (bark): vertical stripe grain pattern ---
                    6 => {
                        // Brighten pixels at the edges of each 4-px stripe column.
                        let stripe = if x % 4 == 0 || x % 4 == 3 { 10i32 } else { 0 };
                        let noise = hash(x, y, 7) as i32 - 128;
                        let base = 100 + noise / 12 + stripe;
                        (
                            (base + 30).clamp(80, 150) as u8,
                            base.clamp(50, 120) as u8,
                            (base - 30).clamp(20, 70) as u8,
                            255,
                        )
                    }

                    // --- Wood top (end grain): concentric ring pattern ---
                    7 => {
                        let cx = x as i32 - 8;
                        let cy = y as i32 - 8;
                        // Darken every third distance step to simulate growth rings.
                        let dist = ((cx * cx + cy * cy) as f32).sqrt() as i32;
                        let ring = if dist % 3 == 0 { 20i32 } else { 0 };
                        let noise = hash(x, y, 8) as i32 - 128;
                        let base = 150 + noise / 15 - ring;
                        (
                            base.clamp(100, 180) as u8,
                            (base - 40).clamp(60, 140) as u8,
                            (base - 80).clamp(20, 80) as u8,
                            255,
                        )
                    }

                    // --- Leaves: green with random transparent holes ---
                    8 => {
                        let noise = hash(x, y, 9);
                        if noise > 180 {
                            (0, 0, 0, 0) // Punch a transparent hole through the leaf cluster.
                        } else {
                            let g_val = 80 + noise / 4;
                            (30, g_val, 20, 240)
                        }
                    }

                    // --- Bedrock: very dark noisy grey ---
                    9 => {
                        let noise = hash(x, y, 10) as i32 - 128;
                        let base = 50 + noise / 8;
                        let v = base.clamp(30, 80) as u8;
                        (v, v, v, 255)
                    }

                    // --- Snow: near-white with a slight cool blue tint ---
                    10 => {
                        let noise = hash(x, y, 11) as i32 - 128;
                        let base = 245 + noise / 20;
                        let v = base.clamp(230, 255) as u8;
                        // Blue channel is nudged +5 for a cool tint.
                        (v, v, (v as i32 + 5).min(255) as u8, 255)
                    }

                    // --- Gravel: gray with scattered darker pebble patches ---
                    11 => {
                        let noise = hash(x, y, 12);
                        // Every third bucket of the hash value creates a darker pebble.
                        let pebble = if (noise / 40) % 3 == 0 { 30i32 } else { 0 };
                        let base = 120 + (noise as i32 / 10) - pebble;
                        let v = base.clamp(80, 150) as u8;
                        (v, v, v, 255)
                    }

                    // --- Clay: smooth muted gray-pink ---
                    12 => {
                        let noise = hash(x, y, 13) as i32 - 128;
                        let base = 150 + noise / 12;
                        (
                            base.clamp(120, 170) as u8,
                            (base - 20).clamp(100, 150) as u8,
                            (base - 10).clamp(110, 160) as u8,
                            255,
                        )
                    }

                    // --- Ice: light blue, semi-transparent ---
                    13 => {
                        let noise = hash(x, y, 14) as i32 - 128;
                        let base = 200 + noise / 15;
                        (
                            base.clamp(170, 230) as u8,
                            (base + 20).clamp(190, 250) as u8,
                            255,
                            220, // Partially transparent to show water or blocks beneath.
                        )
                    }

                    // --- Cactus side: green with darker border pixels ---
                    14 => {
                        let edge =
                            x == 0 || x == TEXTURE_SIZE - 1 || y == 0 || y == TEXTURE_SIZE - 1;
                        let noise = hash(x, y, 15) as i32 - 128;
                        if edge {
                            (30, 80, 20, 255) // Darker outline simulates the cactus ridge.
                        } else {
                            let g_val = 120 + noise / 10;
                            (40, g_val.clamp(100, 150) as u8, 30, 255)
                        }
                    }

                    // --- Dead bush: sparse brown branch pixels, rest transparent ---
                    15 => {
                        let noise = hash(x, y, 16);
                        // A diagonal pattern filtered by noise produces sparse twigs.
                        let is_branch = (x + y) % 5 == 0 && noise > 100;
                        if is_branch {
                            (100, 70, 40, 255)
                        } else {
                            (0, 0, 0, 0)
                        }
                    }

                    // Newer layers: a noisy fill of the block's base colour.
                    _ => {
                        let [r, g, b] = fallback_layer_color(tex_idx);
                        let noise = hash(x / 16, y / 16, tex_idx) as i32 - 128;
                        let shade = |c: u8| (c as i32 + noise / 6).clamp(0, 255) as u8;
                        (shade(r), shade(g), shade(b), 255)
                    }
                };
                set_pixel(&mut data, tex_idx, x, y, r, g, b, a);
            }
        }
    }

    data
}

/// Base colour of the procedural fallback for layers added after the
/// original sixteen (only used when `assets/textures.png` is missing).
fn fallback_layer_color(layer: u32) -> [u8; 3] {
    match layer {
        16 => [90, 90, 92],    // coal ore
        17 => [150, 130, 115], // iron ore
        18 => [110, 100, 60],  // gold ore
        19 => [70, 120, 120],  // diamond ore
        20 => [64, 64, 72],    // deepslate
        21 => [190, 100, 40],  // red sand
        22 => [158, 94, 66],   // terracotta
        23 => [146, 62, 46],   // red terracotta
        24 => [212, 180, 163], // white terracotta
        25 => [94, 64, 28],    // podzol top
        26 => [110, 76, 46],   // podzol side
        27 => [84, 108, 40],   // moss
        28 => [100, 116, 80],  // mossy stone
        29 => [112, 98, 110],  // mycelium top
        30 => [116, 90, 76],   // mycelium side
        31 => [206, 200, 188], // mushroom stem
        32 => [196, 44, 42],   // red mushroom
        33 => [146, 110, 80],  // brown mushroom
        34 => [214, 196, 140], // sandstone
        35 => [224, 222, 214], // birch log
        36 => [236, 168, 196], // cherry leaves
        37 => [200, 80, 20],   // magma
        38 => [134, 106, 90],  // dripstone
        39 => [130, 96, 190],  // amethyst
        40 => [214, 216, 212], // calcite
        41 => [60, 38, 48],    // cherry log
        42 => [246, 164, 54],  // lamp
        _ => [128, 128, 128],
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// PBR material layers
// ─────────────────────────────────────────────────────────────────────────────

/// The material layer of albedo layer `i` is `i + PBR_LAYER_OFFSET` in the
/// block texture array (mirrors `PBR_LAYER_OFFSET` in `terrain.wgsl`).
pub const PBR_LAYER_OFFSET: u32 = TEXTURE_LAYERS;

/// Surface parameters of one albedo layer.
#[derive(Clone, Copy, Debug)]
struct LayerMaterial {
    roughness: f32,
    metallic: f32,
    /// Strength of the normal map derived from the albedo's brightness.
    bump: f32,
    /// Texels of this layer that are saturated or bright are metal (ores).
    metal_flecks: bool,
}

const DEFAULT_MATERIAL: LayerMaterial =
    LayerMaterial { roughness: 0.8, metallic: 0.0, bump: 1.6, metal_flecks: false };

/// Material of every albedo layer, gathered from the blocks that use it.
fn layer_materials() -> Vec<LayerMaterial> {
    use crate::core::block::BlockType;
    let mut table: Vec<Option<LayerMaterial>> = vec![None; TEXTURE_LAYERS as usize];
    for block in BlockType::all() {
        if block == BlockType::Air {
            continue;
        }
        for face in 0..6 {
            let layer = block.tex_for_face(face) as usize;
            if layer >= table.len() || table[layer].is_some() {
                continue;
            }
            let roughness = block.roughness();
            let smooth = roughness < 0.3;
            table[layer] = Some(LayerMaterial {
                roughness,
                metallic: block.metallic(),
                bump: if smooth {
                    0.25
                } else if matches!(block, BlockType::Planks | BlockType::Bricks | BlockType::Cobblestone) {
                    2.6
                } else {
                    1.6 + roughness
                },
                metal_flecks: matches!(
                    block,
                    BlockType::IronOre | BlockType::GoldOre | BlockType::DiamondOre
                ),
            });
        }
    }
    table.into_iter().map(|m| m.unwrap_or(DEFAULT_MATERIAL)).collect()
}

fn srgb_encode(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Builds the material layers that follow the albedo layers in the texture
/// array: for every `size`×`size` albedo tile an RGBA8 tile holding the
/// tangent-space normal (xy, from the albedo's brightness), roughness and
/// metallic. The array is sampled as sRGB, so rgb are stored sRGB-encoded
/// (they decode to the intended linear values); metallic is in alpha, which
/// is never encoded.
///
/// Returns `albedo` followed by [`TEXTURE_LAYERS`] material layers.
pub fn build_pbr_layers(albedo: &[u8], size: u32) -> Vec<u8> {
    let layer_bytes = (size * size * 4) as usize;
    assert_eq!(albedo.len(), layer_bytes * TEXTURE_LAYERS as usize);
    let materials = layer_materials();
    let mut out = Vec::with_capacity(albedo.len() * 2);
    out.extend_from_slice(albedo);
    out.resize(albedo.len() * 2, 0);

    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let per_thread = (TEXTURE_LAYERS as usize).div_ceil(threads);
    let (_, pbr) = out.split_at_mut(albedo.len());
    std::thread::scope(|scope| {
        for (chunk_index, chunk) in pbr.chunks_mut(per_thread * layer_bytes).enumerate() {
            let materials = &materials;
            scope.spawn(move || {
                for (i, tile) in chunk.chunks_mut(layer_bytes).enumerate() {
                    let layer = chunk_index * per_thread + i;
                    let src = &albedo[layer * layer_bytes..(layer + 1) * layer_bytes];
                    material_tile(src, tile, size as usize, materials[layer]);
                }
            });
        }
    });
    out
}

fn material_tile(src: &[u8], dst: &mut [u8], size: usize, material: LayerMaterial) {
    // Brightness is the height field; one box blur takes the pixel noise
    // out so the normals follow the texture's features, not its dithering.
    let lum = |i: usize| {
        (0.2126 * src[i * 4] as f32 + 0.7152 * src[i * 4 + 1] as f32 + 0.0722 * src[i * 4 + 2] as f32)
            / 255.0
    };
    // The box blur spans ~1/32 of the tile so the bumps follow the
    // texture's shapes (pebbles, bark grooves), not single-texel noise.
    // Cut-out texels (leaves, dead bush) are left out of it, so the hole
    // edges do not turn into steep fake ridges.
    let opaque = |i: usize| src[i * 4 + 3] >= 128;
    let radius = (size / 64).max(1);
    let blur_axis = |num: &[f32], den: &[f32], horizontal: bool| {
        let mut out_num = vec![0.0f32; size * size];
        let mut out_den = vec![0.0f32; size * size];
        for y in 0..size {
            for x in 0..size {
                let (mut n, mut d) = (0.0, 0.0);
                for o in 0..=2 * radius {
                    let (sx, sy) = if horizontal {
                        ((x + size + o - radius) % size, y)
                    } else {
                        (x, (y + size + o - radius) % size)
                    };
                    n += num[sy * size + sx];
                    d += den[sy * size + sx];
                }
                out_num[y * size + x] = n;
                out_den[y * size + x] = d;
            }
        }
        (out_num, out_den)
    };
    let weight: Vec<f32> = (0..size * size).map(|i| if opaque(i) { 1.0 } else { 0.0 }).collect();
    let weighted: Vec<f32> = (0..size * size).map(|i| lum(i) * weight[i]).collect();
    let (num, den) = blur_axis(&weighted, &weight, true);
    let (num, den) = blur_axis(&num, &den, false);
    let height: Vec<f32> =
        num.iter().zip(&den).map(|(n, d)| if *d > 0.0 { n / d } else { 0.0 }).collect();
    let at = |x: usize, y: usize| height[(y % size) * size + (x % size)];
    let solid = |x: usize, y: usize| opaque((y % size) * size + (x % size));
    let step = radius;
    for y in 0..size {
        for x in 0..size {
            let (xp, xm, yp, ym) = (x + step, x + size - step, y + step, y + size - step);
            let flat = !(solid(xp, y) && solid(xm, y) && solid(x, yp) && solid(x, ym));
            let (dx, dy) = if flat {
                (0.0, 0.0)
            } else {
                (at(xp, y) - at(xm, y), at(x, yp) - at(x, ym))
            };
            // Gentle relief: around 10° average tilt on the stony layers.
            let k = material.bump;
            let (nx, ny, nz) = (-dx * k, -dy * k, 1.0f32);
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            let i = y * size + x;
            let l = lum(i);
            let (r, g, b) = (src[i * 4] as f32, src[i * 4 + 1] as f32, src[i * 4 + 2] as f32);
            let chroma = (r.max(g).max(b) - r.min(g).min(b)) / 255.0;
            let fleck = if material.metal_flecks {
                smoothstep(0.12, 0.28, chroma).max(smoothstep(0.62, 0.8, l))
            } else {
                0.0
            };
            let metallic = material.metallic.max(fleck);
            let mut roughness = if material.roughness < 0.3 {
                material.roughness
            } else {
                (material.roughness + (0.5 - l) * 0.22).clamp(0.2, 1.0)
            };
            roughness = roughness * (1.0 - fleck) + 0.28 * fleck;
            dst[i * 4] = srgb_encode(nx * inv * 0.5 + 0.5);
            dst[i * 4 + 1] = srgb_encode(ny * inv * 0.5 + 0.5);
            dst[i * 4 + 2] = srgb_encode(roughness);
            dst[i * 4 + 3] = (metallic.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
}

#[cfg(test)]
mod pbr_tests {
    use super::*;

    #[test]
    fn material_layers_follow_the_albedo_and_stay_in_range() {
        let size = 16u32;
        let albedo: Vec<u8> = (0..size * size * 4 * TEXTURE_LAYERS)
            .map(|i| ((i * 31) % 251) as u8)
            .collect();
        let out = build_pbr_layers(&albedo, size);
        assert_eq!(out.len(), albedo.len() * 2);
        assert_eq!(&out[..albedo.len()], &albedo[..]);
        // Flat albedo gives a flat normal pointing straight out.
        let flat = vec![128u8; albedo.len()];
        let out = build_pbr_layers(&flat, size);
        let first = &out[flat.len()..flat.len() + 4];
        assert_eq!(first[0], srgb_encode(0.5));
        assert_eq!(first[1], srgb_encode(0.5));
    }

    #[test]
    fn terrain_shader_uses_the_same_layer_offset() {
        let shader = include_str!("../shaders/terrain.wgsl");
        assert!(shader.contains(&format!("const PBR_LAYER_OFFSET: u32 = {PBR_LAYER_OFFSET}u;")));
    }
}
