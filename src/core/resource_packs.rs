//! Resource packs the game reads block textures and models from.
//!
//! Every folder in `assets/text/` is a pack, in name order, ahead of the
//! bundled `assets/textures-mc`: a texture or model comes from the first pack
//! that has it. Two formats are understood:
//!
//! * **Java** (`pack.mcmeta`): `assets/minecraft/textures/block/<name>.png`
//!   with LabPBR `_n` / `_s` maps, plus block models and blockstates
//!   (see [`crate::core::pack_model`]).
//! * **Bedrock** (`manifest.json`, e.g. RTX packs): `textures/blocks/` `.tga`
//!   or `.png` files with a `texture_set.json` naming a
//!   `metalness_emissive_roughness[_subsurface]` map and a `normal` or
//!   `heightmap` map. Bedrock has no block models (block shapes are built
//!   into that game), so models still come from Java packs. Its texture
//!   names differ from Java's; [`bedrock_aliases`] translates the ones the
//!   engine uses, and the pack's own `terrain_texture.json` is honoured.
//!
//! The engine names textures the Java way (`grass_block_top`); the loader
//! converts whatever it finds into LabPBR-style maps, the format the rest
//! of the texture pipeline understands.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::Value;

use crate::logger::{LogLevel, log};

/// Folder whose sub-folders are resource packs (highest priority first, by
/// name).
pub const PACKS_DIR: &str = "assets/text";
/// The bundled Java pack, used for anything the packs above lack.
pub const BUNDLED_PACK: &str = "assets/textures-mc";

/// Format of a resource pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackKind {
    Java,
    Bedrock,
}

/// One resource pack on disk.
#[derive(Debug)]
pub struct ResourcePack {
    pub name: String,
    pub root: PathBuf,
    pub kind: PackKind,
    /// Bedrock `terrain_texture.json` entries: texture key → path without
    /// extension, relative to the pack root.
    terrain: HashMap<String, String>,
}

/// A block texture found in a pack, converted to the engine's maps.
pub struct PackTexture {
    pub albedo: image::RgbaImage,
    /// LabPBR normal map: RG normal (DirectX), B ambient occlusion, A height
    /// (all 0 when the pack has no height).
    pub normal: Option<image::RgbaImage>,
    /// LabPBR specular map: R smoothness, G F0/metal, B porosity/SSS,
    /// A emission (255 = none).
    pub specular: Option<image::RgbaImage>,
    /// Format of the pack the texture came from.
    pub kind: PackKind,
}

/// The packs, highest priority first.
pub fn resource_packs() -> &'static [ResourcePack] {
    static PACKS: OnceLock<Vec<ResourcePack>> = OnceLock::new();
    PACKS.get_or_init(|| {
        let mut roots: Vec<PathBuf> = std::fs::read_dir(PACKS_DIR)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect()
            })
            .unwrap_or_default();
        roots.sort();
        roots.push(PathBuf::from(BUNDLED_PACK));
        let packs: Vec<ResourcePack> = roots.into_iter().filter_map(|root| open_pack(&root)).collect();
        for pack in &packs {
            log(
                LogLevel::Info,
                &format!("Resource pack: {} ({:?}, {})", pack.name, pack.kind, pack.root.display()),
            );
        }
        packs
    })
}

/// Recognises a pack folder (possibly one level deeper, as unzipped packs
/// often are).
fn open_pack(root: &Path) -> Option<ResourcePack> {
    let name = root.file_name()?.to_string_lossy().into_owned();
    if root.join("manifest.json").is_file() || root.join("textures/blocks").is_dir() {
        let terrain = read_terrain_textures(root);
        return Some(ResourcePack {
            name,
            root: root.to_path_buf(),
            kind: PackKind::Bedrock,
            terrain,
        });
    }
    if root.join("pack.mcmeta").is_file() || root.join("assets/minecraft").is_dir() {
        return Some(ResourcePack {
            name,
            root: root.to_path_buf(),
            kind: PackKind::Java,
            terrain: HashMap::new(),
        });
    }
    // A single sub-folder holding the real pack.
    let mut inner = std::fs::read_dir(root).ok()?.filter_map(Result::ok).map(|e| e.path()).filter(|p| p.is_dir());
    let only = inner.next()?;
    if inner.next().is_some() {
        return None;
    }
    open_pack(&only)
}

/// Bedrock JSON allows `//` comments.
fn read_lenient_json(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    let stripped: String = text
        .lines()
        .map(|line| match line.find("//") {
            // Keep `//` inside strings such as URLs.
            Some(i) if line[..i].matches('"').count() % 2 == 0 => &line[..i],
            _ => line,
        })
        .collect::<Vec<_>>()
        .join("\n");
    match serde_json::from_str(&stripped) {
        Ok(value) => Some(value),
        Err(error) => {
            log(LogLevel::Warning, &format!("Resource pack: {} is not valid JSON ({error})", path.display()));
            None
        }
    }
}

fn read_terrain_textures(root: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(json) = read_lenient_json(&root.join("textures/terrain_texture.json")) else {
        return map;
    };
    let Some(data) = json.get("texture_data").and_then(Value::as_object) else {
        return map;
    };
    for (key, entry) in data {
        let mut textures = entry.get("textures").unwrap_or(entry);
        if let Value::Array(list) = textures {
            match list.first() {
                Some(first) => textures = first,
                None => continue,
            }
        }
        let path = match textures {
            Value::String(path) => Some(path.as_str()),
            Value::Object(object) => object
                .get("path")
                .and_then(Value::as_str)
                .or_else(|| object.get("variations")?.as_array()?.first()?.get("path")?.as_str()),
            _ => None,
        };
        if let Some(path) = path {
            map.insert(key.clone(), path.to_string());
        }
    }
    map
}

/// Bedrock names of the Java textures the engine uses, where they differ.
pub fn bedrock_aliases(java: &str) -> &'static [&'static str] {
    match java {
        "grass_block_top" => &["grass_top"],
        "grass_block_side" => &["grass_side"],
        "oak_log" => &["log_oak"],
        "oak_log_top" => &["log_oak_top"],
        "oak_leaves" => &["leaves_oak"],
        "birch_log" => &["log_birch"],
        "birch_leaves" => &["leaves_birch"],
        "spruce_leaves" => &["leaves_spruce"],
        "cherry_log" => &["cherry_log_side"],
        "dead_bush" => &["deadbush"],
        "deepslate" => &["deepslate/deepslate"],
        "terracotta" => &["hardened_clay"],
        "red_terracotta" => &["hardened_clay_stained_red"],
        "white_terracotta" => &["hardened_clay_stained_white"],
        "podzol_top" => &["dirt_podzol_top"],
        "podzol_side" => &["dirt_podzol_side"],
        "moss_block" => &["moss_block"],
        "mossy_cobblestone" => &["cobblestone_mossy"],
        "mushroom_stem" => &["mushroom_block_skin_stem"],
        "red_mushroom_block" => &["mushroom_block_skin_red"],
        "brown_mushroom_block" => &["mushroom_block_skin_brown"],
        "sandstone" => &["sandstone_normal"],
        "redstone_lamp" => &["redstone_lamp_on"],
        "oak_planks" => &["planks_oak"],
        "bricks" => &["brick"],
        "torch" => &["torch_on"],
        "short_grass" => &["tallgrass"],
        "tall_grass_bottom" => &["double_plant_grass_bottom"],
        "tall_grass_top" => &["double_plant_grass_top"],
        "dripstone_block" => &["dripstone_block"],
        _ => &[],
    }
}

/// Path (without extension) of a Bedrock texture key in `pack`.
fn bedrock_texture_base(pack: &ResourcePack, key: &str) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(path) = pack.terrain.get(key) {
        candidates.push(pack.root.join(path));
    }
    candidates.push(pack.root.join("textures/blocks").join(key));
    candidates
        .into_iter()
        .find(|base| ["tga", "png"].iter().any(|ext| base.with_extension(ext).is_file()))
}

/// The file of a texture in `pack`: Java name for Java packs, aliases then
/// the same name for Bedrock packs.
fn locate(pack: &ResourcePack, name: &str) -> Option<PathBuf> {
    match pack.kind {
        PackKind::Java => {
            let path = pack.root.join("assets/minecraft/textures/block").join(format!("{name}.png"));
            path.is_file().then_some(path)
        }
        PackKind::Bedrock => bedrock_aliases(name)
            .iter()
            .copied()
            .chain(std::iter::once(name))
            .find_map(|key| bedrock_texture_base(pack, key)),
    }
}

/// `true` when some pack has the block texture `name`.
pub fn has_texture(name: &str) -> bool {
    resource_packs().iter().any(|pack| locate(pack, name).is_some())
}

/// Decodes an image, keeping the first frame of a vertical flipbook strip,
/// resized to `size`×`size`.
fn load_image(path: &Path, size: u32) -> Option<image::RgbaImage> {
    let mut rgba = match image::open(path) {
        Ok(image) => image.to_rgba8(),
        Err(error) => {
            log(LogLevel::Warning, &format!("Resource pack: cannot decode {} ({error})", path.display()));
            return None;
        }
    };
    let (w, h) = rgba.dimensions();
    if h > w && w > 0 && h % w == 0 {
        rgba = image::imageops::crop_imm(&rgba, 0, 0, w, w).to_image();
    }
    if rgba.width() != size || rgba.height() != size {
        rgba = image::imageops::resize(&rgba, size, size, image::imageops::FilterType::Nearest);
    }
    Some(rgba)
}

fn with_any_extension(base: &Path) -> Option<PathBuf> {
    ["tga", "png"].iter().map(|ext| base.with_extension(ext)).find(|p| p.is_file())
}

/// A Bedrock texture-set layer: a file next to the colour map, or a
/// uniform value (`[r, g, b(, a)]` or `"#rrggbb"`).
fn texture_set_layer(dir: &Path, value: Option<&Value>, size: u32) -> Option<image::RgbaImage> {
    match value? {
        Value::String(text) if text.starts_with('#') => {
            let hex = u32::from_str_radix(text.trim_start_matches('#'), 16).ok()?;
            let rgb = [(hex >> 16) as u8, (hex >> 8) as u8, hex as u8, 255];
            Some(image::RgbaImage::from_pixel(size, size, image::Rgba(rgb)))
        }
        Value::String(name) => with_any_extension(&dir.join(name)).and_then(|p| load_image(&p, size)),
        Value::Array(values) => {
            let v: Vec<u8> = values.iter().filter_map(Value::as_u64).map(|v| v.min(255) as u8).collect();
            let pixel = [*v.first()?, *v.get(1)?, *v.get(2)?, v.get(3).copied().unwrap_or(255)];
            Some(image::RgbaImage::from_pixel(size, size, image::Rgba(pixel)))
        }
        _ => None,
    }
}

/// Bedrock `metalness_emissive_roughness[_subsurface]` → LabPBR specular.
fn mers_to_labpbr(mers: &image::RgbaImage, has_subsurface: bool) -> image::RgbaImage {
    let mut out = mers.clone();
    for pixel in out.pixels_mut() {
        let [metal, emissive, roughness, subsurface] = pixel.0;
        pixel.0 = [
            255 - roughness,
            if metal >= 128 { 255 } else { 10 },
            if has_subsurface && subsurface > 0 {
                65 + (u16::from(subsurface) * 190 / 255) as u8
            } else {
                0
            },
            if emissive == 0 { 255 } else { emissive.min(254) },
        ];
    }
    out
}

/// Bedrock normal map → LabPBR normal (no AO, no height).
fn normal_to_labpbr(normal: &image::RgbaImage) -> image::RgbaImage {
    let mut out = normal.clone();
    for pixel in out.pixels_mut() {
        pixel.0 = [pixel.0[0], pixel.0[1], 255, 0];
    }
    out
}

/// Bedrock heightmap → LabPBR normal with the height kept for parallax.
fn heightmap_to_labpbr(height: &image::RgbaImage) -> image::RgbaImage {
    let (w, h) = height.dimensions();
    let at = |x: i64, y: i64| f32::from(height.get_pixel(x.rem_euclid(w as i64) as u32, y.rem_euclid(h as i64) as u32).0[0]) / 255.0;
    let strength = w as f32 / 16.0;
    image::RgbaImage::from_fn(w, h, |x, y| {
        let (x, y) = (x as i64, y as i64);
        let dx = (at(x + 1, y) - at(x - 1, y)) * 0.5 * strength;
        let dy = (at(x, y + 1) - at(x, y - 1)) * 0.5 * strength;
        let len = (dx * dx + dy * dy + 1.0).sqrt();
        let encode = |v: f32| ((v * 0.5 + 0.5) * 255.0 + 0.5) as u8;
        image::Rgba([encode(-dx / len), encode(dy / len), 255, (at(x, y) * 255.0) as u8])
    })
}

/// Loads texture `name` from the first pack that has it, as `size`×`size`
/// maps.
pub fn load_texture(name: &str, size: u32) -> Option<PackTexture> {
    for pack in resource_packs() {
        let Some(path) = locate(pack, name) else {
            continue;
        };
        match pack.kind {
            PackKind::Java => {
                let albedo = load_image(&path, size)?;
                let sibling = |suffix: &str| {
                    let p = path.with_file_name(format!("{name}{suffix}.png"));
                    p.is_file().then(|| load_image(&p, size)).flatten()
                };
                return Some(PackTexture {
                    albedo,
                    normal: sibling("_n"),
                    specular: sibling("_s"),
                    kind: PackKind::Java,
                });
            }
            PackKind::Bedrock => {
                let color_path = with_any_extension(&path)?;
                let mut albedo = load_image(&color_path, size)?;
                let dir = path.parent().unwrap_or(Path::new("."));
                let stem = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                let set = read_lenient_json(&path.with_file_name(format!("{stem}.texture_set.json")));
                let set = set.as_ref().and_then(|v| v.get("minecraft:texture_set"));
                let (mut normal, mut specular) = (None, None);
                if let Some(set) = set {
                    if let Some(map) = texture_set_layer(dir, set.get("metalness_emissive_roughness_subsurface"), size) {
                        specular = Some(mers_to_labpbr(&map, true));
                    } else if let Some(map) = texture_set_layer(dir, set.get("metalness_emissive_roughness"), size) {
                        specular = Some(mers_to_labpbr(&map, false));
                    }
                    if let Some(map) = texture_set_layer(dir, set.get("normal"), size) {
                        normal = Some(normal_to_labpbr(&map));
                    } else if let Some(map) = texture_set_layer(dir, set.get("heightmap"), size) {
                        normal = Some(heightmap_to_labpbr(&map));
                    }
                }
                if name == "grass_block_side" {
                    // Bedrock marks the grass fringe with opaque grey texels
                    // (the dirt is transparent); the engine tints green
                    // texels of this layer, so colour the fringe green.
                    for pixel in albedo.pixels_mut() {
                        if pixel.0[3] >= 128 {
                            let grey = f32::from(pixel.0[0]);
                            pixel.0 = [(grey * 0.55) as u8, (grey * 0.85) as u8, (grey * 0.38) as u8, 255];
                        } else {
                            pixel.0[3] = 255;
                        }
                    }
                }
                return Some(PackTexture {
                    albedo,
                    normal,
                    specular,
                    kind: PackKind::Bedrock,
                });
            }
        }
    }
    None
}

/// Java packs, highest priority first (block models come only from these).
pub fn java_pack_roots() -> Vec<PathBuf> {
    resource_packs()
        .iter()
        .filter(|p| p.kind == PackKind::Java)
        .map(|p| p.root.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mers_converts_to_labpbr_channels() {
        let mers = image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 180, 0]));
        let spec = mers_to_labpbr(&mers, true);
        let [smooth, metal, sss, emission] = spec.get_pixel(0, 0).0;
        assert_eq!(smooth, 75);
        assert!(metal >= 230, "metal");
        assert_eq!(sss, 0);
        assert_eq!(emission, 255, "no emission");
        let glowing = image::RgbaImage::from_pixel(1, 1, image::Rgba([0, 200, 255, 255]));
        let spec = mers_to_labpbr(&glowing, true);
        assert_eq!(spec.get_pixel(0, 0).0, [0, 10, 255, 200]);
    }

    #[test]
    fn flat_heightmap_gives_an_upright_normal() {
        let flat = image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 128, 255]));
        let n = heightmap_to_labpbr(&flat);
        let [r, g, ..] = n.get_pixel(1, 1).0;
        assert!((127..=129).contains(&r) && (127..=129).contains(&g));
    }

    #[test]
    fn aliases_translate_java_names() {
        assert_eq!(bedrock_aliases("grass_block_top"), &["grass_top"]);
        assert_eq!(bedrock_aliases("torch"), &["torch_on"]);
        assert!(bedrock_aliases("stone").is_empty());
    }
}
