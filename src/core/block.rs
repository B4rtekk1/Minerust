//! Block types and their properties.
//!
//! A block is a one-byte id, [`BlockType`]. What a block *is* — its name,
//! collision, textures, light, material — comes from data: `blocks.json` in
//! the base `assets/` pack and in every mod (see [`crate::content`] and
//! `docs/modding.md`). The base game's blocks have fixed ids and named
//! constants (`BlockType::Stone`) so engine code can refer to them; blocks
//! added by mods get the next free ids at startup.
//!
//! Property lookups are a table read ([`BlockDef`] indexed by id), so they
//! are cheap enough for the mesher's inner loops.

use std::collections::HashMap;
use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::content::{self, ContentPack};
use crate::logger::{LogLevel, log};

/// Colour that light picks up when it passes through each glass palette
/// entry (index 0 is clear glass). Mirrors `GLASS_TINTS` in `terrain.wgsl`
/// and `water.wgsl`; the palette index is what the GPU light-tint grid and
/// the glass quad material store, see [`BlockType::glass_palette_index`].
pub const GLASS_TINTS: [[f32; 3]; 8] = [
    [1.00, 1.00, 1.00], // clear
    [1.00, 0.18, 0.16], // red
    [1.00, 0.90, 0.20], // yellow
    [0.25, 0.95, 0.30], // green
    [0.20, 0.90, 0.95], // cyan
    [0.22, 0.38, 1.00], // blue
    [0.62, 0.28, 0.95], // purple
    [1.00, 0.45, 0.78], // pink
];

/// Quad material ids of glass start here (`GLASS_MATERIAL_BASE + palette
/// index`); they lie above every texture-array layer, so the translucent
/// shader can tell glass from water by the material alone.
pub const GLASS_MATERIAL_BASE: u8 = 128;

/// Maximum number of block types (ids are one byte).
pub const MAX_BLOCK_TYPES: usize = 256;

/// The base game's data file, compiled in as a fallback for when
/// `assets/blocks.json` is not next to the executable.
const EMBEDDED_BLOCKS_JSON: &str = include_str!("../../assets/blocks.json");

/// A block id. `BlockType::Air` (0) is empty space.
///
/// Copy, one byte, cheap to store in dense
/// [`SubChunk`](crate::core::chunk::SubChunk) buffers. Ids are stable for
/// the base game's blocks (saves and the network protocol store them);
/// ids of mod blocks depend on the set of installed mods.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
#[repr(transparent)]
pub struct BlockType(u8);

macro_rules! builtin_blocks {
    ($( $(#[$doc:meta])* $name:ident = $id:literal, $key:literal; )*) => {
        #[allow(non_upper_case_globals)]
        impl BlockType {
            $( $(#[$doc])* pub const $name: BlockType = BlockType($id); )*

            /// The base game's blocks, in id order (`ALL[i].id() == i`).
            /// Use [`BlockType::all`] to include blocks added by mods.
            pub const ALL: [BlockType; [$($id),*].len()] = [$(BlockType::$name),*];
        }

        /// Content keys of the base game's blocks, indexed by id.
        const BUILTIN_KEYS: [&str; [$($id),*].len()] = [$($key),*];
        /// Rust constant names of the base game's blocks (for `Debug`).
        const BUILTIN_NAMES: [&str; [$($id),*].len()] = [$(stringify!($name)),*];
    };
}

builtin_blocks! {
    /// Empty space. The default block for uninitialised chunks.
    Air = 0, "minerust:air";
    /// Grass-covered dirt. Distinct top, side, and bottom textures.
    Grass = 1, "minerust:grass";
    /// Plain dirt. Used beneath grass and in terrain generation.
    Dirt = 2, "minerust:dirt";
    /// Generic stone. Relatively slow to break.
    Stone = 3, "minerust:stone";
    /// Sand. Found in deserts and beaches.
    Sand = 4, "minerust:sand";
    /// Water. Transparent, non-solid fluid block rendered in a separate pass.
    Water = 5, "minerust:water";
    /// Wood log. Has distinct top/side textures.
    Wood = 6, "minerust:wood";
    /// Tree leaves. Transparent and rendered with face-against-leaves culling.
    Leaves = 7, "minerust:leaves";
    /// Indestructible bedrock at the bottom of the world.
    Bedrock = 8, "minerust:bedrock";
    /// Snow layer. Fast to break.
    Snow = 9, "minerust:snow";
    /// Gravel. High-roughness stone variant.
    Gravel = 10, "minerust:gravel";
    /// Clay. Slightly reflective, found near water.
    Clay = 11, "minerust:clay";
    /// Ice. Low roughness and a small metallic value, giving it a glossy look.
    Ice = 12, "minerust:ice";
    /// Cactus. Solid, fast to break.
    Cactus = 13, "minerust:cactus";
    /// Dead bush. Non-solid decoration; instantly breakable.
    DeadBush = 14, "minerust:dead_bush";
    /// Wooden stair block. Transparent for culling purposes.
    WoodStairs = 15, "minerust:wood_stairs";
    /// Horizontal wood log aligned along the X axis.
    WoodLogX = 16, "minerust:wood_log_x";
    /// Horizontal wood log aligned along the Z axis.
    WoodLogZ = 17, "minerust:wood_log_z";
    /// Stone with coal seams; common at every depth.
    CoalOre = 18, "minerust:coal_ore";
    /// Stone with iron deposits; mid depths.
    IronOre = 19, "minerust:iron_ore";
    /// Deepslate with gold veins; deep underground and in badlands.
    GoldOre = 20, "minerust:gold_ore";
    /// Deepslate with diamonds; only near the bottom of the world.
    DiamondOre = 21, "minerust:diamond_ore";
    /// Dark, dense stone of the deep underground.
    Deepslate = 22, "minerust:deepslate";
    /// Iron-rich sand of the badlands.
    RedSand = 23, "minerust:red_sand";
    /// Orange fired clay, the main badlands layer.
    Terracotta = 24, "minerust:terracotta";
    /// Red terracotta band.
    RedTerracotta = 25, "minerust:red_terracotta";
    /// Pale terracotta band.
    WhiteTerracotta = 26, "minerust:white_terracotta";
    /// Needle-covered forest floor of old-growth taiga.
    Podzol = 27, "minerust:podzol";
    /// Soft moss carpet block (lush caves, old forests).
    Moss = 28, "minerust:moss";
    /// Moss-overgrown stone.
    MossyStone = 29, "minerust:mossy_stone";
    /// Fungal soil of mushroom fields.
    Mycelium = 30, "minerust:mycelium";
    /// Stem of a huge mushroom.
    MushroomStem = 31, "minerust:mushroom_stem";
    /// Cap of a huge red mushroom.
    RedMushroomBlock = 32, "minerust:red_mushroom_block";
    /// Cap of a huge brown mushroom.
    BrownMushroomBlock = 33, "minerust:brown_mushroom_block";
    /// Compressed sand under deserts.
    Sandstone = 34, "minerust:sandstone";
    /// White birch trunk.
    BirchLog = 35, "minerust:birch_log";
    /// Pink cherry blossom foliage (alpha tested, like leaves).
    CherryLeaves = 36, "minerust:cherry_leaves";
    /// Glowing volcanic rock found in deep caves.
    Magma = 37, "minerust:magma";
    /// Stalactites and stalagmites of dripstone caves.
    Dripstone = 38, "minerust:dripstone";
    /// Purple crystal lining geodes.
    Amethyst = 39, "minerust:amethyst";
    /// White mineral shell around geodes.
    Calcite = 40, "minerust:calcite";
    /// Dark cherry wood trunk.
    CherryLog = 41, "minerust:cherry_log";
    /// Simple test lamp that emits warm block light.
    Lamp = 42, "minerust:lamp";
    /// Golden mineral that glows in deep caves.
    Glowstone = 43, "minerust:glowstone";
    /// Warm fungal growth found in lush caves.
    Shroomlight = 44, "minerust:shroomlight";
    /// Luminous crystal found in geodes and dripstone caves.
    GlowCrystal = 45, "minerust:glow_crystal";
    /// Rough stone made from broken rock.
    Cobblestone = 46, "minerust:cobblestone";
    /// Cut wooden boards.
    Planks = 47, "minerust:planks";
    /// Fired masonry blocks.
    Bricks = 48, "minerust:bricks";
    /// Soft volcanic stone found underground.
    Tuff = 49, "minerust:tuff";
    /// Dark volcanic rock with a distinct top face.
    Basalt = 50, "minerust:basalt";
    /// Dense, glassy volcanic rock.
    Obsidian = 51, "minerust:obsidian";
    /// Flowing water, level 1 (strongest, next to a source).
    WaterFlow1 = 52, "minerust:water_flow1";
    /// Flowing water, level 2.
    WaterFlow2 = 53, "minerust:water_flow2";
    /// Flowing water, level 3.
    WaterFlow3 = 54, "minerust:water_flow3";
    /// Flowing water, level 4.
    WaterFlow4 = 55, "minerust:water_flow4";
    /// Flowing water, level 5.
    WaterFlow5 = 56, "minerust:water_flow5";
    /// Flowing water, level 6.
    WaterFlow6 = 57, "minerust:water_flow6";
    /// Flowing water, level 7 (weakest, the last cell of a stream).
    WaterFlow7 = 58, "minerust:water_flow7";
    /// Water falling straight down (a waterfall column).
    WaterFalling = 59, "minerust:water_falling";
    /// Clear glass.
    Glass = 60, "minerust:glass";
    /// Red stained glass.
    RedGlass = 61, "minerust:red_glass";
    /// Yellow stained glass.
    YellowGlass = 62, "minerust:yellow_glass";
    /// Green stained glass.
    GreenGlass = 63, "minerust:green_glass";
    /// Cyan stained glass.
    CyanGlass = 64, "minerust:cyan_glass";
    /// Blue stained glass.
    BlueGlass = 65, "minerust:blue_glass";
    /// Purple stained glass.
    PurpleGlass = 66, "minerust:purple_glass";
    /// Pink stained glass.
    PinkGlass = 67, "minerust:pink_glass";
}

impl fmt::Debug for BlockType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match BUILTIN_NAMES.get(self.0 as usize) {
            Some(name) => f.write_str(name),
            None => write!(f, "{}", self.key()),
        }
    }
}

// Serialized as the bare id byte. Postcard writes the old enum's variant
// index as a one-byte varint for ids below 128, so existing saves read
// back unchanged.
impl Serialize for BlockType {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.0)
    }
}

impl<'de> Deserialize<'de> for BlockType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        u8::deserialize(deserializer).map(BlockType::from_u8)
    }
}

/// Everything the engine knows about one block type.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockDef {
    /// Namespaced content key, e.g. `minerust:stone`.
    pub key: String,
    /// Name shown in the HUD and inventory.
    pub name: String,
    /// Obstructs movement.
    pub solid: bool,
    /// Lets light and sight through (includes every translucent block).
    pub transparent: bool,
    /// Drawn in the translucent pass (water and glass).
    pub translucent: bool,
    /// Seconds to break by hand; `f32::INFINITY` is unbreakable.
    pub break_time: f32,
    /// Block light emitted, `0..=15`.
    pub light: u8,
    pub color: [f32; 3],
    pub top_color: [f32; 3],
    pub bottom_color: [f32; 3],
    pub tex_top: u8,
    pub tex_side: u8,
    pub tex_bottom: u8,
    /// Texture layer per face direction (`0/1` = X, `2` = bottom, `3` = top,
    /// `4/5` = Z).
    pub face_textures: [u8; 6],
    pub roughness: f32,
    pub metallic: f32,
    /// Free-form tags. The engine understands `leaves`, `log`, `stone_like`
    /// and `partial` (a block that does not fill its cell, so faces next to
    /// it are drawn).
    pub tags: Vec<String>,
    pub leaves: bool,
    pub log: bool,
    pub stone_like: bool,
    pub partial: bool,
    /// `Some(level)` for water (see [`BlockType::water_level`]).
    pub water_level: Option<u8>,
    /// `Some(index)` into [`GLASS_TINTS`] for glass.
    pub glass: Option<u8>,
}

/// One entry of `blocks.json`. Every field is optional so a later pack can
/// override only what it changes; see `docs/modding.md`.
#[derive(Deserialize, Default, Clone)]
#[serde(deny_unknown_fields)]
struct BlockEntry {
    key: String,
    name: Option<String>,
    solid: Option<bool>,
    transparent: Option<bool>,
    unbreakable: Option<bool>,
    break_time: Option<f32>,
    light: Option<u8>,
    textures: Option<TextureSpec>,
    axis: Option<Axis>,
    color: Option<[f32; 3]>,
    top_color: Option<[f32; 3]>,
    bottom_color: Option<[f32; 3]>,
    roughness: Option<f32>,
    metallic: Option<f32>,
    tags: Option<Vec<String>>,
    water_level: Option<u8>,
    glass: Option<u8>,
}

/// Texture names (or raw layer numbers) per face group.
#[derive(Deserialize, Default, Clone)]
#[serde(deny_unknown_fields)]
struct TextureSpec {
    all: Option<TextureRef>,
    top: Option<TextureRef>,
    side: Option<TextureRef>,
    bottom: Option<TextureRef>,
    /// The two faces on a horizontal block's `axis`.
    end: Option<TextureRef>,
}

#[derive(Deserialize, Clone)]
#[serde(untagged)]
enum TextureRef {
    Name(String),
    Layer(u8),
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Axis {
    X,
    Y,
    Z,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlocksFile {
    #[serde(default)]
    texture_layers: HashMap<String, u8>,
    #[serde(default)]
    blocks: Vec<BlockEntry>,
}

/// All block types: the base game's, then those added by mods.
pub struct BlockRegistry {
    /// Indexed by id, padded to [`MAX_BLOCK_TYPES`] with copies of air so
    /// every possible id byte has an entry.
    defs: Vec<BlockDef>,
    count: usize,
    by_key: HashMap<String, BlockType>,
}

/// The block registry, loaded on first use from every content pack.
pub fn block_registry() -> &'static BlockRegistry {
    static REGISTRY: OnceLock<BlockRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        BlockRegistry::from_layers(&content::read_layers("blocks.json", EMBEDDED_BLOCKS_JSON))
    })
}

impl BlockRegistry {
    /// Builds the registry from `blocks.json` layers in load order. An
    /// invalid base file is fatal; an invalid mod file is logged and skipped.
    fn from_layers(layers: &[(&ContentPack, String)]) -> Self {
        let mut entries: Vec<BlockEntry> = BUILTIN_KEYS
            .iter()
            .map(|key| BlockEntry { key: key.to_string(), ..Default::default() })
            .collect();
        let mut index: HashMap<String, usize> =
            BUILTIN_KEYS.iter().enumerate().map(|(i, k)| (k.to_string(), i)).collect();
        let mut defined = vec![false; BUILTIN_KEYS.len()];
        let mut texture_layers: HashMap<String, u8> = HashMap::new();

        for (pack, text) in layers {
            let file: BlocksFile = match serde_json::from_str(text) {
                Ok(file) => file,
                Err(error) if pack.is_base() => panic!("base blocks.json is invalid: {error}"),
                Err(error) => {
                    log(
                        LogLevel::Error,
                        &format!("Mod `{}`: blocks.json ignored, it is invalid: {error}", pack.id),
                    );
                    continue;
                }
            };
            for (name, layer) in file.texture_layers {
                texture_layers.insert(name, layer);
            }
            for mut entry in file.blocks {
                entry.key = pack.qualify(&entry.key);
                match index.get(&entry.key) {
                    Some(&i) => {
                        if i < defined.len() {
                            defined[i] = true;
                        }
                        merge_entry(&mut entries[i], entry);
                    }
                    None if entries.len() >= MAX_BLOCK_TYPES => log(
                        LogLevel::Error,
                        &format!(
                            "Mod `{}`: block `{}` ignored, all {MAX_BLOCK_TYPES} block ids are in use",
                            pack.id, entry.key
                        ),
                    ),
                    None => {
                        index.insert(entry.key.clone(), entries.len());
                        entries.push(entry);
                    }
                }
            }
        }
        if let Some(i) = defined.iter().position(|d| !d) {
            panic!("base blocks.json does not define `{}`", BUILTIN_KEYS[i]);
        }

        let mut defs: Vec<BlockDef> = entries.iter().map(|e| resolve(e, &texture_layers)).collect();
        let count = defs.len();
        let by_key = defs
            .iter()
            .enumerate()
            .map(|(i, def)| (def.key.clone(), BlockType(i as u8)))
            .collect();
        defs.resize(MAX_BLOCK_TYPES, defs[0].clone());
        Self { defs, count, by_key }
    }

    /// Number of registered block types.
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The block with this content key (`minerust:stone`).
    pub fn resolve(&self, key: &str) -> Option<BlockType> {
        self.by_key.get(key).copied()
    }

    pub fn get(&self, block: BlockType) -> &BlockDef {
        &self.defs[block.0 as usize]
    }
}

/// Applies the fields `over` sets on top of `base`.
fn merge_entry(base: &mut BlockEntry, over: BlockEntry) {
    macro_rules! take {
        ($($field:ident),*) => { $( if over.$field.is_some() { base.$field = over.$field; } )* };
    }
    take!(
        name, solid, transparent, unbreakable, break_time, light, textures, axis, color,
        top_color, bottom_color, roughness, metallic, tags, water_level, glass
    );
}

fn texture_layer(reference: &TextureRef, layers: &HashMap<String, u8>, key: &str) -> u8 {
    match reference {
        TextureRef::Layer(layer) => *layer,
        TextureRef::Name(name) => layers.get(name).copied().unwrap_or_else(|| {
            log(
                LogLevel::Error,
                &format!("Block `{key}`: unknown texture `{name}`, using layer 0"),
            );
            0
        }),
    }
}

/// Turns a merged entry into the final definition, filling defaults.
fn resolve(entry: &BlockEntry, layers: &HashMap<String, u8>) -> BlockDef {
    let key = entry.key.as_str();
    let spec = entry.textures.clone().unwrap_or_default();
    let get = |r: &Option<TextureRef>| r.as_ref().map(|r| texture_layer(r, layers, key));
    let all = get(&spec.all);
    let top = get(&spec.top).or(all);
    let side = get(&spec.side).or(all).or(top);
    let top = top.or(side).unwrap_or(0);
    let side = side.unwrap_or(top);
    let bottom = get(&spec.bottom).or(get(&spec.side)).or(all).unwrap_or(top);
    let end = get(&spec.end).unwrap_or(top);
    let axis = entry.axis.unwrap_or(Axis::Y);
    let (tex_top, tex_side, tex_bottom, face_textures) = match axis {
        Axis::Y => (top, side, bottom, [side, side, bottom, top, side, side]),
        Axis::X => (side, side, side, [end, end, side, side, side, side]),
        Axis::Z => (side, side, side, [side, side, side, side, end, end]),
    };

    let glass = entry.glass.filter(|&g| (g as usize) < GLASS_TINTS.len());
    if entry.glass.is_some() && glass.is_none() {
        log(LogLevel::Error, &format!("Block `{key}`: glass palette index must be 0..=7"));
    }
    let water_level = entry.water_level;
    let translucent = water_level.is_some() || glass.is_some();
    let tags = entry.tags.clone().unwrap_or_default();
    let has = |tag: &str| tags.iter().any(|t| t == tag);
    let color = entry.color.unwrap_or([0.5; 3]);
    BlockDef {
        key: entry.key.clone(),
        name: entry.name.clone().unwrap_or_else(|| entry.key.clone()),
        solid: entry.solid.unwrap_or(true),
        transparent: translucent || entry.transparent.unwrap_or(false),
        translucent,
        break_time: if entry.unbreakable == Some(true) {
            f32::INFINITY
        } else {
            entry.break_time.unwrap_or(1.0).max(0.0)
        },
        light: entry.light.unwrap_or(0).min(15),
        color,
        top_color: entry.top_color.unwrap_or(color),
        bottom_color: entry.bottom_color.unwrap_or(color),
        tex_top,
        tex_side,
        tex_bottom,
        face_textures,
        roughness: entry.roughness.unwrap_or(0.8).clamp(0.0, 1.0),
        metallic: entry.metallic.unwrap_or(0.0).clamp(0.0, 1.0),
        leaves: has("leaves"),
        log: has("log"),
        stone_like: has("stone_like"),
        partial: has("partial"),
        tags,
        water_level,
        glass,
    }
}

impl BlockType {
    /// Level reported by [`Self::water_level`] for falling water.
    pub const WATER_FALLING_LEVEL: u8 = 8;
    /// Weakest flowing level; water does not spread past it.
    pub const WATER_MAX_FLOW_LEVEL: u8 = 7;

    #[inline]
    fn def(self) -> &'static BlockDef {
        block_registry().get(self)
    }

    /// Numeric id (as stored in saves and sent over the network).
    #[inline]
    pub const fn id(self) -> u8 {
        self.0
    }

    /// The id as an index into per-block tables.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Converts a numeric id back to a block. Unknown ids become
    /// [`BlockType::Air`].
    pub fn from_u8(id: u8) -> BlockType {
        if (id as usize) < block_registry().len() {
            BlockType(id)
        } else {
            BlockType::Air
        }
    }

    /// The block with this content key (`minerust:stone`).
    pub fn from_key(key: &str) -> Option<BlockType> {
        block_registry().resolve(key)
    }

    /// Every registered block, the base game's first, in id order.
    pub fn all() -> impl Iterator<Item = BlockType> {
        (0..block_registry().len()).map(|i| BlockType(i as u8))
    }

    /// Namespaced content key, e.g. `minerust:stone`.
    pub fn key(self) -> &'static str {
        &self.def().key
    }

    /// The full definition of this block.
    pub fn definition(self) -> &'static BlockDef {
        self.def()
    }

    /// `true` when the block carries this tag in its definition.
    pub fn has_tag(self, tag: &str) -> bool {
        self.def().tags.iter().any(|t| t == tag)
    }

    /// `true` for any water: a source, flowing or falling.
    #[inline]
    pub fn is_water(&self) -> bool {
        self.def().water_level.is_some()
    }

    /// Water level: `0` for a source, `1..=7` for flowing water (larger is
    /// weaker), [`Self::WATER_FALLING_LEVEL`] for falling water, `None` for
    /// anything that is not water.
    #[inline]
    pub fn water_level(&self) -> Option<u8> {
        self.def().water_level
    }

    /// Water block for `level` (see [`Self::water_level`]); levels past
    /// [`Self::WATER_MAX_FLOW_LEVEL`] other than the falling level are air.
    pub fn water_with_level(level: u8) -> BlockType {
        match level {
            0 => BlockType::Water,
            1 => BlockType::WaterFlow1,
            2 => BlockType::WaterFlow2,
            3 => BlockType::WaterFlow3,
            4 => BlockType::WaterFlow4,
            5 => BlockType::WaterFlow5,
            6 => BlockType::WaterFlow6,
            7 => BlockType::WaterFlow7,
            Self::WATER_FALLING_LEVEL => BlockType::WaterFalling,
            _ => BlockType::Air,
        }
    }

    /// `true` for flowing or falling water (water that is not a source).
    #[inline]
    pub fn is_flowing_water(&self) -> bool {
        self.water_level().is_some_and(|level| level != 0)
    }

    /// Surface height of a water cell as a fraction of the block, used for
    /// the lowered tops of flowing water. Sources and falling water are
    /// (nearly) full; each flowing level is a ninth lower.
    pub fn water_surface_height(&self) -> Option<f32> {
        match self.water_level()? {
            0 | Self::WATER_FALLING_LEVEL => Some(8.0 / 9.0),
            level => Some((8 - level) as f32 / 9.0),
        }
    }

    /// `true` for clear and stained glass.
    #[inline]
    pub fn is_glass(&self) -> bool {
        self.def().glass.is_some()
    }

    /// `true` for blocks drawn in the translucent pass: water and glass.
    #[inline]
    pub fn is_translucent(&self) -> bool {
        self.def().translucent
    }

    /// Index into [`GLASS_TINTS`] (`0` = clear glass), `None` for non-glass.
    pub fn glass_palette_index(&self) -> Option<u8> {
        self.def().glass
    }

    /// Colour of the light that passes through this glass, `None` for
    /// non-glass blocks.
    pub fn glass_tint(&self) -> Option<[f32; 3]> {
        self.glass_palette_index().map(|i| GLASS_TINTS[i as usize])
    }

    /// Quad material of this glass in the translucent mesh, `None` for
    /// non-glass blocks.
    pub fn glass_material(&self) -> Option<u8> {
        self.glass_palette_index().map(|i| GLASS_MATERIAL_BASE + i)
    }

    /// `true` for any kind of tree foliage (tag `leaves`).
    pub fn is_leaves(&self) -> bool {
        self.def().leaves
    }

    /// `true` for any kind of tree trunk (tag `log`).
    pub fn is_log(&self) -> bool {
        self.def().log
    }

    /// `true` for the stone family that ores and cave decoration replace
    /// (tag `stone_like`).
    pub fn is_stone_like(&self) -> bool {
        self.def().stone_like
    }

    /// Base RGB colour used for vertex colouring and the minimap, in linear
    /// `[0, 1]` space.
    pub fn color(&self) -> [f32; 3] {
        self.def().color
    }

    /// RGB colour of the top face (`top_color`, defaulting to `color`).
    pub fn top_color(&self) -> [f32; 3] {
        self.def().top_color
    }

    /// RGB colour of the bottom face (`bottom_color`, defaulting to `color`).
    pub fn bottom_color(&self) -> [f32; 3] {
        self.def().bottom_color
    }

    /// Returns `true` if this block physically obstructs movement.
    #[inline]
    pub fn is_solid(&self) -> bool {
        self.def().solid
    }

    /// Returns `true` if this block allows light (and visibility) to pass
    /// through.
    #[inline]
    pub fn is_transparent(&self) -> bool {
        self.def().transparent
    }

    /// Returns `true` if this block is both non-transparent and non-air.
    ///
    /// Used by [`SubChunk::check_fully_opaque`](crate::core::chunk::SubChunk::check_fully_opaque)
    /// to determine whether an entire sub-chunk can occlude its neighbors.
    #[inline]
    pub fn is_solid_opaque(&self) -> bool {
        !self.is_transparent() && *self != BlockType::Air
    }

    /// Returns `true` if a face of `self` should be rendered when `neighbor`
    /// is the adjacent block.
    ///
    /// # Rules (in priority order)
    /// 1. Always render against [`BlockType::Air`].
    /// 2. Glass renders against any transparent neighbor except more of the
    ///    same glass. Water never renders faces against any non-air block.
    /// 3. Any block renders against water.
    /// 4. Leaves render against other leaves (avoids solid interior
    ///    artifacts).
    /// 5. Any block renders against a `partial` block (e.g. stairs).
    /// 6. Any block renders against a transparent neighbor.
    pub fn should_render_face_against(&self, neighbor: BlockType) -> bool {
        if neighbor == BlockType::Air {
            return true;
        }
        if self.is_glass() {
            return neighbor != *self && neighbor.is_transparent();
        }
        if self.is_water() {
            return false;
        }
        if neighbor.is_water() {
            return true;
        }
        if self.is_leaves() && neighbor.is_leaves() {
            return true;
        }
        if neighbor.def().partial {
            return true;
        }
        neighbor.is_transparent()
    }

    /// Seconds for a player to break this block by hand; `0.0` is instant
    /// and [`f32::INFINITY`] unbreakable.
    pub fn break_time(&self) -> f32 {
        self.def().break_time
    }

    /// Returns this block's light emission level (`0..=15`).
    #[inline]
    pub fn light_emission(&self) -> u8 {
        // Emission is queried for every cell of the mesher's padded region;
        // cache the registry lookup in a flat id-indexed table. The registry
        // is immutable after initialisation, so the table never goes stale.
        static EMISSION_TABLE: OnceLock<[u8; MAX_BLOCK_TYPES]> = OnceLock::new();
        let table = EMISSION_TABLE.get_or_init(|| {
            let mut table = [0u8; MAX_BLOCK_TYPES];
            for block in BlockType::all() {
                table[block.0 as usize] = block.def().light;
            }
            table
        });
        table[self.0 as usize]
    }

    /// Returns `true` if this block emits block light.
    pub fn is_emissive(&self) -> bool {
        self.light_emission() > 0
    }

    /// Texture-array layer of the **top** face.
    pub fn tex_top(&self) -> f32 {
        self.def().tex_top as f32
    }

    /// Texture-array layer of the **side** faces.
    pub fn tex_side(&self) -> f32 {
        self.def().tex_side as f32
    }

    /// Texture-array layer of the **bottom** face.
    pub fn tex_bottom(&self) -> f32 {
        self.def().tex_bottom as f32
    }

    /// Texture-array layer for a world face direction.
    ///
    /// Face directions match the terrain mesher: `0/1 = X`, `2/3 = Y`
    /// (bottom/top), `4/5 = Z`. Horizontal blocks (`axis` x or z) show their
    /// `end` texture on the faces along that axis.
    pub fn tex_for_face(&self, face_dir: i32) -> f32 {
        self.def().face_textures.get(face_dir as usize).copied().unwrap_or(0) as f32
    }

    /// PBR roughness (`0.0` = mirror, `1.0` = fully diffuse).
    pub fn roughness(&self) -> f32 {
        self.def().roughness
    }

    /// PBR metallic value (`0.0` = dielectric, `1.0` = metal).
    pub fn metallic(&self) -> f32 {
        self.def().metallic
    }

    /// Human-readable name shown in the HUD and inventory.
    pub fn display_name(&self) -> &'static str {
        &self.def().name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::TEXTURE_LAYERS;

    #[test]
    fn ids_round_trip_through_all() {
        for (id, block) in BlockType::ALL.iter().enumerate() {
            assert_eq!(block.index(), id, "{block:?} is out of order in ALL");
            assert_eq!(BlockType::from_u8(id as u8), *block);
            assert_eq!(BlockType::from_key(block.key()), Some(*block));
        }
        assert_eq!(BlockType::from_u8(250), BlockType::Air);
        assert_eq!(format!("{:?}", BlockType::WoodLogX), "WoodLogX");
    }

    #[test]
    fn base_blocks_json_lists_builtin_blocks_in_id_order() {
        let file: BlocksFile = serde_json::from_str(EMBEDDED_BLOCKS_JSON).unwrap();
        let keys: Vec<_> = file.blocks.iter().map(|b| b.key.as_str()).collect();
        assert_eq!(&keys[..BUILTIN_KEYS.len()], BUILTIN_KEYS);
    }

    #[test]
    fn serialized_ids_match_the_old_enum_encoding() {
        // The old enum encoded as a varint variant index: one byte below 128.
        let bytes = postcard::to_allocvec(&vec![BlockType::Air, BlockType::Stone, BlockType::PinkGlass]).unwrap();
        assert_eq!(bytes, [3, 0, 3, 67]);
        let back: Vec<BlockType> = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back, [BlockType::Air, BlockType::Stone, BlockType::PinkGlass]);
    }

    #[test]
    fn every_texture_index_fits_the_atlas() {
        for block in BlockType::all() {
            for face in 0..6 {
                let tex = block.tex_for_face(face) as u32;
                assert!(tex < TEXTURE_LAYERS, "{block:?} face {face} uses layer {tex}");
            }
        }
    }

    #[test]
    fn glass_is_translucent_and_does_not_hide_itself() {
        for block in BlockType::all() {
            assert_eq!(block.is_glass(), block.glass_palette_index().is_some());
            if !block.is_glass() {
                continue;
            }
            assert!(block.is_transparent() && block.is_solid() && !block.is_solid_opaque());
            assert!(block.glass_material().unwrap() >= GLASS_MATERIAL_BASE);
            assert!(!block.should_render_face_against(block));
            assert!(block.should_render_face_against(BlockType::Air));
            assert!(!block.should_render_face_against(BlockType::Stone));
            assert!(BlockType::Stone.should_render_face_against(block));
        }
        assert!(BlockType::RedGlass.should_render_face_against(BlockType::BlueGlass));
        assert_eq!(BlockType::Glass.glass_tint(), Some([1.0; 3]));
    }

    #[test]
    fn emissive_blocks_emit_block_light() {
        for (block, level) in [
            (BlockType::Lamp, 15),
            (BlockType::Glowstone, 15),
            (BlockType::Shroomlight, 14),
            (BlockType::GlowCrystal, 11),
            (BlockType::Magma, 6),
        ] {
            assert_eq!(block.light_emission(), level);
            assert!(block.is_emissive());
        }
        for block in BlockType::all() {
            assert_eq!(block.is_emissive(), block.light_emission() > 0);
        }
    }

    #[test]
    fn water_levels_round_trip() {
        for level in 0..=BlockType::WATER_MAX_FLOW_LEVEL {
            assert_eq!(BlockType::water_with_level(level).water_level(), Some(level));
        }
        let falling = BlockType::water_with_level(BlockType::WATER_FALLING_LEVEL);
        assert_eq!(falling, BlockType::WaterFalling);
        assert!(falling.is_flowing_water() && !BlockType::Water.is_flowing_water());
    }

    fn pack(id: &str) -> ContentPack {
        ContentPack {
            id: id.into(),
            name: id.into(),
            version: "1".into(),
            description: String::new(),
            root: Default::default(),
            priority: 0,
        }
    }

    #[test]
    fn mods_override_and_add_blocks() {
        let base = pack(content::BASE_NAMESPACE);
        let ruby = pack("ruby");
        let broken = pack("broken");
        let layers = [
            (&base, EMBEDDED_BLOCKS_JSON.to_string()),
            (
                &ruby,
                r#"{ "texture_layers": { "ruby_alias": 19 },
                     "blocks": [
                       { "key": "minerust:stone", "break_time": 9.0 },
                       { "key": "ruby_ore", "name": "Ruby Ore", "light": 4,
                         "textures": { "all": "ruby_alias" }, "tags": ["stone_like", "gem"] },
                       { "key": "ruby_log", "axis": "z", "textures": { "end": "wood_top", "side": "birch_log" } }
                     ] }"#
                    .to_string(),
            ),
            (&broken, "{ not json".to_string()),
        ];
        let registry = BlockRegistry::from_layers(&layers);
        assert_eq!(registry.len(), BUILTIN_KEYS.len() + 2);

        let stone = registry.get(BlockType::Stone);
        assert_eq!(stone.break_time, 9.0);
        assert_eq!(stone.name, "Stone", "fields a mod does not set are kept");

        let ore = registry.get(registry.resolve("ruby:ruby_ore").unwrap());
        assert_eq!((ore.name.as_str(), ore.light), ("Ruby Ore", 4));
        assert_eq!(ore.face_textures, [19; 6]);
        assert!(ore.stone_like && ore.solid && !ore.transparent);
        assert!(ore.tags.contains(&"gem".to_string()));

        let log = registry.get(registry.resolve("ruby:ruby_log").unwrap());
        let wood_top = registry.get(BlockType::Wood).tex_top;
        let birch = registry.get(BlockType::BirchLog).tex_side;
        assert_eq!(log.face_textures, [birch, birch, birch, birch, wood_top, wood_top]);
        assert_eq!(log.name, "ruby:ruby_log");

        // Unused ids read as air.
        assert_eq!(registry.get(BlockType(250)).key, "minerust:air");
    }
}
