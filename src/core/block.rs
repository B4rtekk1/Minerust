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
use crate::core::pack_model::{self, BakedQuad};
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

/// Geometry a block occupies inside its cell.
///
/// `Cube` blocks fill the whole cell. `Stairs`, `Slab` and `Model` blocks are
/// *partial* shapes: they are drawn with custom geometry, let light through
/// and are skipped by the greedy mesher, which cannot merge their faces.
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BlockShape {
    /// The ordinary full block.
    #[default]
    Cube,
    /// Two stacked half-cells, with a half-height step on one side.
    Stairs,
    /// One half of the cell along [`Axis`].
    Slab,
    /// Small detail geometry (torches, ladders, crystals, plants): a list of
    /// boxes in 1/16-block units from the block's `model` entry. Boxes with
    /// zero thickness are double-sided planes. Models are drawn with fine
    /// quads, never hide neighbouring faces and cast no sun shadow.
    Model,
}

/// Where a [`BlockShape::Model`] block rests.
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Attach {
    /// Stands on the block below (torch, crystal cluster, plant).
    #[default]
    Floor,
    /// Hangs on a wall. The model is authored facing north (against the wall
    /// on its +Z side) and turned to the block's [`Facing`], which points
    /// away from the wall.
    Wall,
}

/// One box of a [`BlockShape::Model`], in cell-local `0..=1` units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// Texture pixel (`0..16`) at the top-left corner of each face, in face
    /// order (`-X, +X, -Y, +Y, -Z, +Z`). `None` maps the face's position in
    /// the cell onto the texture, as for full blocks.
    pub uv: [Option<[u8; 2]>; 6],
}

impl ModelBox {
    /// Axis along which the box is flat (a double-sided plane), if any.
    pub fn flat_axis(&self) -> Option<usize> {
        (0..3).find(|&axis| (self.max[axis] - self.min[axis]).abs() < SHAPE_EPS)
    }
}

/// Horizontal direction a stair block ascends towards (its full-height side).
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Facing {
    /// Towards negative Z.
    #[default]
    North,
    /// Towards positive X.
    East,
    /// Towards positive Z.
    South,
    /// Towards negative X.
    West,
}

impl Facing {
    /// Unit step `(dx, dz)` this direction points along.
    pub fn offset(self) -> (i32, i32) {
        match self {
            Facing::North => (0, -1),
            Facing::East => (1, 0),
            Facing::South => (0, 1),
            Facing::West => (-1, 0),
        }
    }

    /// `true` when a model block at `block` (with this facing, mounted as
    /// `attach`) rests on the block at offset `(dx, dy, dz)` from it.
    pub fn rests_on(self, attach: Attach, dx: i32, dy: i32, dz: i32) -> bool {
        match attach {
            Attach::Floor => (dx, dy, dz) == (0, -1, 0),
            // A wall block faces away from its wall.
            Attach::Wall => {
                let (fx, fz) = self.offset();
                (dx, dy, dz) == (-fx, 0, -fz)
            }
        }
    }

    /// Cardinal direction closest to a horizontal vector. Used to orient
    /// newly placed stairs from the player's view.
    pub fn from_horizontal(x: f32, z: f32) -> Self {
        if x.abs() >= z.abs() {
            if x >= 0.0 { Facing::East } else { Facing::West }
        } else if z >= 0.0 {
            Facing::South
        } else {
            Facing::North
        }
    }
}

/// Which half of a cell a partial block occupies.
///
/// For stairs `Top` is the upside-down variant. For slabs along the Y axis it
/// is the upper half; along X/Z it is the half with the larger coordinate.
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Half {
    /// Lower half (the common case).
    #[default]
    Bottom,
    /// Upper half, or the upside-down stair.
    Top,
}

/// One axis-aligned box of a block's shape, in cell-local `0..=1` units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl BlockBox {
    /// The full `1 × 1 × 1` cell.
    pub const CUBE: BlockBox = BlockBox {
        min: [0.0; 3],
        max: [1.0; 3],
    };

    /// `true` when `point` lies inside the box (boundaries included).
    pub fn contains(&self, point: [f32; 3]) -> bool {
        (0..3).all(|axis| point[axis] >= self.min[axis] && point[axis] <= self.max[axis])
    }
}

/// Tolerance used when comparing face planes of shape boxes.
pub const SHAPE_EPS: f32 = 1e-4;

/// Axis (0 = X, 1 = Y, 2 = Z) of a box face in `0..6` order.
///
/// Face order matches the mesher and [`BlockType::tex_for_face`]:
/// `0 = −X, 1 = +X, 2 = −Y, 3 = +Y, 4 = −Z, 5 = +Z`.
pub fn face_axis(face: usize) -> usize {
    face / 2
}

/// Coordinate of a box face along its axis.
pub fn face_plane(min: &[f32; 3], max: &[f32; 3], face: usize) -> f32 {
    let axis = face_axis(face);
    if face.is_multiple_of(2) {
        min[axis]
    } else {
        max[axis]
    }
}

/// `true` when `face` lies on the outer boundary of the block's cell.
pub fn face_is_boundary(min: &[f32; 3], max: &[f32; 3], face: usize) -> bool {
    let axis = face_axis(face);
    if face.is_multiple_of(2) {
        min[axis].abs() < SHAPE_EPS
    } else {
        (max[axis] - 1.0).abs() < SHAPE_EPS
    }
}

/// `true` when `other` covers the rectangle of a box face on the same plane.
pub fn box_covers_face(other: &BlockBox, min: &[f32; 3], max: &[f32; 3], face: usize) -> bool {
    let axis = face_axis(face);
    let plane = face_plane(min, max, face);
    let on_plane =
        (other.min[axis] - plane).abs() < SHAPE_EPS || (other.max[axis] - plane).abs() < SHAPE_EPS;
    on_plane
        && (0..3)
            .filter(|&a| a != axis)
            .all(|a| other.min[a] <= min[a] + SHAPE_EPS && other.max[a] >= max[a] - SHAPE_EPS)
}

/// `true` when another box of the same block hides `this` box's `face`.
pub fn own_face_is_covered(block: BlockType, this: &BlockBox, face: usize) -> bool {
    block
        .collision_boxes()
        .iter()
        .filter(|other| !std::ptr::eq(*other, this))
        .any(|other| box_covers_face(other, &this.min, &this.max, face))
}

/// `true` when a neighbouring partial block covers this face at the shared
/// cell boundary. Air, water and see-through blocks never hide it, and solid
/// opaque neighbours are rejected earlier by `should_render_face_against`.
pub fn neighbour_covers_face(
    neighbor: BlockType,
    min: &[f32; 3],
    max: &[f32; 3],
    face: usize,
) -> bool {
    if !neighbor.is_partial() || !neighbor.is_solid() || neighbor.is_model() {
        return false;
    }
    let axis = face_axis(face);
    let plane = if face.is_multiple_of(2) { 1.0 } else { 0.0 };
    neighbor.collision_boxes().iter().any(|other| {
        let other_plane = if face.is_multiple_of(2) {
            other.max[axis]
        } else {
            other.min[axis]
        };
        (other_plane - plane).abs() < SHAPE_EPS
            && (0..3)
                .filter(|&a| a != axis)
                .all(|a| other.min[a] <= min[a] + SHAPE_EPS && other.max[a] >= max[a] - SHAPE_EPS)
    })
}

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
    /// Wooden stair block, ascending towards +Z (south) by default.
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
    /// Wooden stairs ascending towards −Z (north).
    WoodStairsNorth = 68, "minerust:wood_stairs_north";
    /// Wooden stairs ascending towards +X (east).
    WoodStairsEast = 69, "minerust:wood_stairs_east";
    /// Wooden stairs ascending towards −X (west).
    WoodStairsWest = 70, "minerust:wood_stairs_west";
    /// Upside-down wooden stairs ascending towards +Z (south).
    WoodStairsUpsideDownSouth = 71, "minerust:wood_stairs_upside_down_south";
    /// Upside-down wooden stairs ascending towards −Z (north).
    WoodStairsUpsideDownNorth = 72, "minerust:wood_stairs_upside_down_north";
    /// Upside-down wooden stairs ascending towards +X (east).
    WoodStairsUpsideDownEast = 73, "minerust:wood_stairs_upside_down_east";
    /// Upside-down wooden stairs ascending towards −X (west).
    WoodStairsUpsideDownWest = 74, "minerust:wood_stairs_upside_down_west";
    /// Lower-half wooden slab.
    WoodSlab = 75, "minerust:wood_slab";
    /// Upper-half wooden slab.
    WoodSlabTop = 76, "minerust:wood_slab_top";
    /// Wooden slab standing vertically against the −X side of its cell.
    WoodVerticalSlabX = 77, "minerust:wood_vertical_slab_x";
    /// Wooden slab standing vertically against the +X side of its cell.
    WoodVerticalSlabXHigh = 78, "minerust:wood_vertical_slab_x_high";
    /// Wooden slab standing vertically against the −Z side of its cell.
    WoodVerticalSlabZ = 79, "minerust:wood_vertical_slab_z";
    /// Wooden slab standing vertically against the +Z side of its cell.
    WoodVerticalSlabZHigh = 80, "minerust:wood_vertical_slab_z_high";
    /// Cobblestone stairs ascending towards +Z (south).
    CobblestoneStairs = 81, "minerust:cobblestone_stairs";
    /// Cobblestone stairs ascending towards −Z (north).
    CobblestoneStairsNorth = 82, "minerust:cobblestone_stairs_north";
    /// Cobblestone stairs ascending towards +X (east).
    CobblestoneStairsEast = 83, "minerust:cobblestone_stairs_east";
    /// Cobblestone stairs ascending towards −X (west).
    CobblestoneStairsWest = 84, "minerust:cobblestone_stairs_west";
    /// Upside-down cobblestone stairs ascending towards +Z (south).
    CobblestoneStairsUpsideDownSouth = 85, "minerust:cobblestone_stairs_upside_down_south";
    /// Upside-down cobblestone stairs ascending towards −Z (north).
    CobblestoneStairsUpsideDownNorth = 86, "minerust:cobblestone_stairs_upside_down_north";
    /// Upside-down cobblestone stairs ascending towards +X (east).
    CobblestoneStairsUpsideDownEast = 87, "minerust:cobblestone_stairs_upside_down_east";
    /// Upside-down cobblestone stairs ascending towards −X (west).
    CobblestoneStairsUpsideDownWest = 88, "minerust:cobblestone_stairs_upside_down_west";
    /// Lower-half cobblestone slab.
    CobblestoneSlab = 89, "minerust:cobblestone_slab";
    /// Upper-half cobblestone slab.
    CobblestoneSlabTop = 90, "minerust:cobblestone_slab_top";
    /// Cobblestone slab standing vertically against the −X side of its cell.
    CobblestoneVerticalSlabX = 91, "minerust:cobblestone_vertical_slab_x";
    /// Cobblestone slab standing vertically against the +X side of its cell.
    CobblestoneVerticalSlabXHigh = 92, "minerust:cobblestone_vertical_slab_x_high";
    /// Cobblestone slab standing vertically against the −Z side of its cell.
    CobblestoneVerticalSlabZ = 93, "minerust:cobblestone_vertical_slab_z";
    /// Cobblestone slab standing vertically against the +Z side of its cell.
    CobblestoneVerticalSlabZHigh = 94, "minerust:cobblestone_vertical_slab_z_high";
    /// Torch standing on the floor; warm block light.
    Torch = 95, "minerust:torch";
    /// Torch on a wall, facing north (the wall is on its south side).
    WallTorchNorth = 96, "minerust:wall_torch_north";
    /// Torch on a wall, facing east.
    WallTorchEast = 97, "minerust:wall_torch_east";
    /// Torch on a wall, facing south.
    WallTorchSouth = 98, "minerust:wall_torch_south";
    /// Torch on a wall, facing west.
    WallTorchWest = 99, "minerust:wall_torch_west";
    /// Climbable ladder on a wall, facing north.
    Ladder = 100, "minerust:ladder";
    /// Ladder facing east.
    LadderEast = 101, "minerust:ladder_east";
    /// Ladder facing south.
    LadderSouth = 102, "minerust:ladder_south";
    /// Ladder facing west.
    LadderWest = 103, "minerust:ladder_west";
    /// Small glowing crystals growing from the floor (crossed planes).
    CrystalCluster = 104, "minerust:crystal_cluster";
    /// Short grass plant (resource-pack `short_grass` model).
    ShortGrass = 105, "minerust:short_grass";
    /// Lower half of tall grass.
    TallGrass = 106, "minerust:tall_grass";
    /// Upper half of tall grass (rests on the lower half).
    TallGrassTop = 107, "minerust:tall_grass_top";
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
    /// RGB tint of emitted block light, with each channel in `0..=1`.
    pub light_color: [f32; 3],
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
    /// Cell geometry. Non-cube shapes are partial blocks.
    pub shape: BlockShape,
    /// Direction a stair block ascends towards.
    pub facing: Facing,
    /// Which half of the cell a stair or slab uses.
    pub half: Half,
    /// Axis a slab is cut along (Y = horizontal slab, X/Z = vertical slab).
    pub axis: Axis,
    /// Collision/render boxes of the shape, in cell-local units.
    pub boxes: [BlockBox; 2],
    /// Number of valid entries in [`Self::boxes`].
    pub box_count: u8,
    /// Blocks sharing this family are orientations of the same item; placing
    /// one picks the family member that matches the clicked face.
    pub family: String,
    /// Detail geometry of a [`BlockShape::Model`] block (empty otherwise).
    pub model: Vec<ModelBox>,
    /// Where a model block rests.
    pub attach: Attach,
    /// Resource-pack model variants (`pack_model`), as ranges of
    /// [`BlockRegistry::model_quads`]; one is picked per position.
    pub pack_variants: Vec<PackVariant>,
}

/// One baked resource-pack variant of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PackVariant {
    /// First quad in [`BlockRegistry::model_quads`].
    pub start: u32,
    pub count: u32,
    /// Relative chance (blockstate `weight`).
    pub weight: u32,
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
    light_color: Option<[f32; 3]>,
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
    shape: Option<BlockShape>,
    facing: Option<Facing>,
    half: Option<Half>,
    family: Option<String>,
    model: Option<Vec<ModelBoxEntry>>,
    attach: Option<Attach>,
    /// Minecraft blockstate to take the block's model from, e.g.
    /// `"oak_leaves"` or `"tall_grass[half=lower]"`.
    pack_model: Option<String>,
}

/// One box of a model in `blocks.json`: corners in pixels (`0..=16`).
#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct ModelBoxEntry {
    from: [f32; 3],
    to: [f32; 3],
    #[serde(default)]
    uv: ModelUvEntry,
}

/// Optional texture origins (top-left pixel) per face group of a model box.
#[derive(Deserialize, Clone, Default)]
#[serde(deny_unknown_fields)]
struct ModelUvEntry {
    top: Option<[u8; 2]>,
    bottom: Option<[u8; 2]>,
    side: Option<[u8; 2]>,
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

/// Axis a block is aligned or cut along.
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    X,
    #[default]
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
    /// Every baked resource-pack quad (see [`BlockDef::pack_variants`]).
    model_quads: Vec<BakedQuad>,
    /// Texture names given the layers from `BASE_TEXTURE_LAYERS` up.
    extra_textures: Vec<String>,
}

/// Maximum number of baked resource-pack quads (the GPU table's capacity).
pub const MAX_MODEL_QUADS: usize = 4096;

/// Texture-array layer of a resource-pack texture file name: one of the
/// base layers when the name matches, else a new layer from the spare range.
fn pack_texture_layer(extra: &mut Vec<String>, name: &str, fallback: u8) -> u8 {
    use crate::constants::{BASE_TEXTURE_LAYERS, TEXTURE_LAYERS};
    if let Some(layer) = crate::render::texture::base_layer_named(name) {
        return layer;
    }
    if let Some(index) = extra.iter().position(|n| n == name) {
        return (BASE_TEXTURE_LAYERS as usize + index) as u8;
    }
    if !crate::core::resource_packs::has_texture(name) {
        log(
            LogLevel::Warning,
            &format!("Resource pack: texture `{name}` not found, using the block's own texture"),
        );
        return fallback;
    }
    if (BASE_TEXTURE_LAYERS as usize + extra.len()) < TEXTURE_LAYERS as usize {
        extra.push(name.to_string());
        return (BASE_TEXTURE_LAYERS as usize + extra.len() - 1) as u8;
    }
    log(
        LogLevel::Warning,
        &format!("Resource pack: no texture layer left for `{name}`, using the block's own texture"),
    );
    fallback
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
            .map(|key| BlockEntry {
                key: key.to_string(),
                ..Default::default()
            })
            .collect();
        let mut index: HashMap<String, usize> = BUILTIN_KEYS
            .iter()
            .enumerate()
            .map(|(i, k)| (k.to_string(), i))
            .collect();
        let mut defined = vec![false; BUILTIN_KEYS.len()];
        let mut texture_layers: HashMap<String, u8> = HashMap::new();

        for (pack, text) in layers {
            let file: BlocksFile = match serde_json::from_str(text) {
                Ok(file) => file,
                Err(error) if pack.is_base() => panic!("base blocks.json is invalid: {error}"),
                Err(error) => {
                    log(
                        LogLevel::Error,
                        &format!(
                            "Mod `{}`: blocks.json ignored, it is invalid: {error}",
                            pack.id
                        ),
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

        let mut defs: Vec<BlockDef> = entries
            .iter()
            .map(|e| resolve(e, &texture_layers))
            .collect();
        // Resource-pack models, baked once into one quad table.
        let mut model_quads: Vec<BakedQuad> = Vec::new();
        let mut extra_textures: Vec<String> = Vec::new();
        let packs = crate::core::resource_packs::java_pack_roots();
        for (def, entry) in defs.iter_mut().zip(&entries) {
            let Some(spec) = entry.pack_model.as_deref() else {
                continue;
            };
            let cube = def.shape == BlockShape::Cube;
            let fallback = def.tex_side;
            let Some(models) = pack_model::bake_block(&packs, spec, true, cube, &mut |name| {
                pack_texture_layer(&mut extra_textures, name, fallback)
            }) else {
                continue;
            };
            for model in models {
                if model_quads.len() + model.quads.len() > MAX_MODEL_QUADS {
                    log(
                        LogLevel::Warning,
                        &format!("Block `{}`: resource-pack model table is full", def.key),
                    );
                    break;
                }
                def.pack_variants.push(PackVariant {
                    start: model_quads.len() as u32,
                    count: model.quads.len() as u32,
                    weight: model.weight,
                });
                model_quads.extend(model.quads);
            }
            if def.shape == BlockShape::Model && def.model.is_empty() {
                // Aim at (and outline) what the pack model draws.
                let quads = def.pack_variants.first().map_or(&[][..], |v| {
                    &model_quads[v.start as usize..(v.start + v.count) as usize]
                });
                if let Some(bounds) = quad_bounds(quads) {
                    def.boxes = [bounds, BlockBox::CUBE];
                    def.box_count = 1;
                }
            }
        }
        let count = defs.len();
        let by_key = defs
            .iter()
            .enumerate()
            .map(|(i, def)| (def.key.clone(), BlockType(i as u8)))
            .collect();
        defs.resize(MAX_BLOCK_TYPES, defs[0].clone());
        Self {
            defs,
            count,
            by_key,
            model_quads,
            extra_textures,
        }
    }

    /// Every baked resource-pack quad, indexed by [`PackVariant`] ranges.
    pub fn model_quads(&self) -> &[BakedQuad] {
        &self.model_quads
    }

    /// Texture file names of the layers from `BASE_TEXTURE_LAYERS` up.
    pub fn extra_textures(&self) -> &[String] {
        &self.extra_textures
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
        name,
        solid,
        transparent,
        unbreakable,
        break_time,
        light,
        light_color,
        textures,
        axis,
        color,
        top_color,
        bottom_color,
        roughness,
        metallic,
        tags,
        water_level,
        glass,
        shape,
        facing,
        half,
        family,
        model,
        attach,
        pack_model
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
        log(
            LogLevel::Error,
            &format!("Block `{key}`: glass palette index must be 0..=7"),
        );
    }
    let water_level = entry.water_level;
    let translucent = water_level.is_some() || glass.is_some();
    let tags = entry.tags.clone().unwrap_or_default();
    let has = |tag: &str| tags.iter().any(|t| t == tag);
    let color = entry.color.unwrap_or([0.5; 3]);
    let light_color = entry
        .light_color
        .unwrap_or([1.0, 0.72, 0.42])
        .map(|channel| channel.clamp(0.0, 1.0));
    let shape = entry.shape.unwrap_or(BlockShape::Cube);
    let facing = entry.facing.unwrap_or(Facing::South);
    let half = entry.half.unwrap_or(Half::Bottom);
    let partial = shape != BlockShape::Cube || has("partial");
    let attach = entry.attach.unwrap_or_default();
    let model = if shape == BlockShape::Model {
        model_boxes(entry.model.as_deref().unwrap_or(&[]), attach, facing)
    } else {
        Vec::new()
    };
    let (boxes, box_count) = if shape == BlockShape::Model {
        // Selection, raycast and (for solid models) collision use the
        // model's bounding box.
        ([model_bounds(&model), BlockBox::CUBE], 1)
    } else {
        shape_boxes(shape, axis, facing, half)
    };
    BlockDef {
        key: entry.key.clone(),
        name: entry.name.clone().unwrap_or_else(|| entry.key.clone()),
        solid: entry.solid.unwrap_or(true),
        transparent: translucent || entry.transparent.unwrap_or(partial),
        translucent,
        break_time: if entry.unbreakable == Some(true) {
            f32::INFINITY
        } else {
            entry.break_time.unwrap_or(1.0).max(0.0)
        },
        light: entry.light.unwrap_or(0).min(15),
        light_color,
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
        partial,
        tags,
        water_level,
        glass,
        shape,
        facing,
        half,
        axis,
        boxes,
        box_count,
        family: entry.family.clone().unwrap_or_else(|| entry.key.clone()),
        model,
        attach,
        pack_variants: Vec::new(),
    }
}

/// Bounding box of baked quads clamped to the cell, `None` for no quads.
fn quad_bounds(quads: &[BakedQuad]) -> Option<BlockBox> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for corner in quads.iter().flat_map(|q| q.corners.iter()) {
        for axis in 0..3 {
            min[axis] = min[axis].min(corner[axis].clamp(0.0, 1.0));
            max[axis] = max[axis].max(corner[axis].clamp(0.0, 1.0));
        }
    }
    (min[0] <= max[0]).then(|| {
        let mut b = BlockBox { min, max };
        for axis in 0..3 {
            if b.max[axis] - b.min[axis] < 1.0 / 16.0 {
                let centre = (b.min[axis] + b.max[axis]) * 0.5;
                b.min[axis] = (centre - 1.0 / 32.0).max(0.0);
                b.max[axis] = (centre + 1.0 / 32.0).min(1.0);
            }
        }
        b
    })
}

/// Model boxes in cell units, turned from the authored (north-facing)
/// orientation to `facing` for wall-mounted blocks.
fn model_boxes(entries: &[ModelBoxEntry], attach: Attach, facing: Facing) -> Vec<ModelBox> {
    // Proper rotations about the vertical axis, in pixel units.
    let turn = |x: f32, z: f32| -> (f32, f32) {
        if attach != Attach::Wall {
            return (x, z);
        }
        match facing {
            Facing::North => (x, z),
            Facing::South => (16.0 - x, 16.0 - z),
            Facing::East => (16.0 - z, x),
            Facing::West => (z, 16.0 - x),
        }
    };
    entries
        .iter()
        .map(|entry| {
            let (ax, az) = turn(entry.from[0], entry.from[2]);
            let (bx, bz) = turn(entry.to[0], entry.to[2]);
            let lo = [ax.min(bx), entry.from[1].min(entry.to[1]), az.min(bz)];
            let hi = [ax.max(bx), entry.from[1].max(entry.to[1]), az.max(bz)];
            let side = entry.uv.side;
            ModelBox {
                min: lo.map(|v| (v / 16.0).clamp(0.0, 1.0)),
                max: hi.map(|v| (v / 16.0).clamp(0.0, 1.0)),
                uv: [side, side, entry.uv.bottom, entry.uv.top, side, side],
            }
        })
        .collect()
}

/// Bounding box of a model; planes get a sliver of thickness so rays and
/// the outline still find them. An empty model selects the whole cell.
fn model_bounds(model: &[ModelBox]) -> BlockBox {
    if model.is_empty() {
        return BlockBox::CUBE;
    }
    let mut min = [1.0f32; 3];
    let mut max = [0.0f32; 3];
    for b in model {
        for axis in 0..3 {
            min[axis] = min[axis].min(b.min[axis]);
            max[axis] = max[axis].max(b.max[axis]);
        }
    }
    for axis in 0..3 {
        if max[axis] - min[axis] < 1.0 / 16.0 {
            let centre = (min[axis] + max[axis]) * 0.5;
            min[axis] = (centre - 1.0 / 32.0).max(0.0);
            max[axis] = (centre + 1.0 / 32.0).min(1.0);
        }
    }
    BlockBox { min, max }
}

/// Builds the cell-local boxes of a shape.
///
/// Stairs are a full lower half plus the back quarter, or their vertical
/// mirror (`Half::Top`) for upside-down stairs. Slabs are one half-cell.
fn shape_boxes(shape: BlockShape, axis: Axis, facing: Facing, half: Half) -> ([BlockBox; 2], u8) {
    let stairs = |facing: Facing| {
        let lower = BlockBox {
            min: [0.0, 0.0, 0.0],
            max: [1.0, 0.5, 1.0],
        };
        let upper = match facing {
            Facing::North => BlockBox {
                min: [0.0, 0.5, 0.0],
                max: [1.0, 1.0, 0.5],
            },
            Facing::South => BlockBox {
                min: [0.0, 0.5, 0.5],
                max: [1.0, 1.0, 1.0],
            },
            Facing::West => BlockBox {
                min: [0.0, 0.5, 0.0],
                max: [0.5, 1.0, 1.0],
            },
            Facing::East => BlockBox {
                min: [0.5, 0.5, 0.0],
                max: [1.0, 1.0, 1.0],
            },
        };
        [lower, upper]
    };
    match shape {
        BlockShape::Cube => ([BlockBox::CUBE, BlockBox::CUBE], 1),
        BlockShape::Stairs => {
            let mut boxes = stairs(facing);
            if half == Half::Top {
                // Mirror both boxes around y = 0.5 for upside-down stairs.
                let [lower, upper] = stairs(facing);
                // Keep the full half first, matching bottom stairs.
                boxes = [
                    BlockBox {
                        min: [lower.min[0], 1.0 - lower.max[1], lower.min[2]],
                        max: [lower.max[0], 1.0 - lower.min[1], lower.max[2]],
                    },
                    BlockBox {
                        min: [upper.min[0], 1.0 - upper.max[1], upper.min[2]],
                        max: [upper.max[0], 1.0 - upper.min[1], upper.max[2]],
                    },
                ];
            }
            (boxes, 2)
        }
        BlockShape::Slab => {
            let box_ = match (axis, half) {
                (Axis::Y, Half::Bottom) => BlockBox {
                    min: [0.0, 0.0, 0.0],
                    max: [1.0, 0.5, 1.0],
                },
                (Axis::Y, Half::Top) => BlockBox {
                    min: [0.0, 0.5, 0.0],
                    max: [1.0, 1.0, 1.0],
                },
                (Axis::X, Half::Bottom) => BlockBox {
                    min: [0.0, 0.0, 0.0],
                    max: [0.5, 1.0, 1.0],
                },
                (Axis::X, Half::Top) => BlockBox {
                    min: [0.5, 0.0, 0.0],
                    max: [1.0, 1.0, 1.0],
                },
                (Axis::Z, Half::Bottom) => BlockBox {
                    min: [0.0, 0.0, 0.0],
                    max: [1.0, 1.0, 0.5],
                },
                (Axis::Z, Half::Top) => BlockBox {
                    min: [0.0, 0.0, 0.5],
                    max: [1.0, 1.0, 1.0],
                },
            };
            ([box_, BlockBox::CUBE], 1)
        }
        // Built from the model in `resolve`.
        BlockShape::Model => ([BlockBox::CUBE, BlockBox::CUBE], 1),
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

    /// Cell geometry of this block.
    #[inline]
    pub fn shape(&self) -> BlockShape {
        self.def().shape
    }

    /// Horizontal direction a stair block ascends towards.
    #[inline]
    pub fn facing(&self) -> Facing {
        self.def().facing
    }

    /// Which half of the cell a stair or slab uses.
    #[inline]
    pub fn half(&self) -> Half {
        self.def().half
    }

    /// Axis a slab is cut along (`Y` for horizontal slabs).
    #[inline]
    pub fn axis(&self) -> Axis {
        self.def().axis
    }

    /// `true` for stairs, slabs and any block tagged `partial`: their faces
    /// need custom geometry and cannot be greedy-merged.
    #[inline]
    pub fn is_partial(&self) -> bool {
        self.def().partial
    }

    /// `true` for [`BlockShape::Model`] detail blocks (torches, ladders, …).
    #[inline]
    pub fn is_model(&self) -> bool {
        self.def().shape == BlockShape::Model
    }

    /// Detail boxes of a model block (empty for every other shape).
    #[inline]
    pub fn model_boxes(&self) -> &'static [ModelBox] {
        &self.def().model
    }

    /// Resource-pack model variants of this block (empty without one).
    #[inline]
    pub fn pack_variants(&self) -> &'static [PackVariant] {
        &self.def().pack_variants
    }

    /// The resource-pack variant used at a world position (weighted, stable
    /// per position like Minecraft's random block models).
    pub fn pack_variant_at(&self, x: i32, y: i32, z: i32) -> Option<PackVariant> {
        let variants = self.pack_variants();
        if variants.len() <= 1 {
            return variants.first().copied();
        }
        let mut h = (x as u32).wrapping_mul(0x8da6_b343)
            ^ (y as u32).wrapping_mul(0xd816_3841)
            ^ (z as u32).wrapping_mul(0xcb1a_b31f);
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb_352d);
        h ^= h >> 15;
        let total: u32 = variants.iter().map(|v| v.weight).sum();
        let mut pick = h % total.max(1);
        for variant in variants {
            if pick < variant.weight {
                return Some(*variant);
            }
            pick -= variant.weight;
        }
        variants.last().copied()
    }

    /// Where a model block rests.
    #[inline]
    pub fn attach(&self) -> Attach {
        self.def().attach
    }

    /// `true` when the player can aim at the block (to break it or build
    /// against it): solid blocks and detail models.
    #[inline]
    pub fn is_targetable(&self) -> bool {
        self.is_solid() || self.is_model()
    }

    /// `true` for blocks the player can climb (tag `climbable`, ladders).
    pub fn is_climbable(&self) -> bool {
        self.has_tag("climbable")
    }

    /// Blocks sharing a family are orientations of the same placeable item.
    #[inline]
    pub fn family(&self) -> &'static str {
        &self.def().family
    }

    /// Collision and rendering boxes of this block in cell-local `0..=1` units.
    #[inline]
    pub fn collision_boxes(&self) -> &'static [BlockBox] {
        let def = self.def();
        &def.boxes[..def.box_count as usize]
    }

    /// `true` when a cell-local point lies inside one of this block's boxes.
    pub fn intersects_point(&self, point: [f32; 3]) -> bool {
        self.collision_boxes().iter().any(|b| b.contains(point))
    }

    /// Normal of the nearest box face to a cell-local point inside the block.
    /// Used to find the clicked face of a partial block for placement.
    pub fn face_normal_at_point(&self, point: [f32; 3]) -> [i32; 3] {
        let mut best = ([0, 1, 0], f32::INFINITY);
        for b in self.collision_boxes() {
            if !b.contains(point) {
                continue;
            }
            let candidates = [
                (point[0] - b.min[0], [-1, 0, 0]),
                (b.max[0] - point[0], [1, 0, 0]),
                (point[1] - b.min[1], [0, -1, 0]),
                (b.max[1] - point[1], [0, 1, 0]),
                (point[2] - b.min[2], [0, 0, -1]),
                (b.max[2] - point[2], [0, 0, 1]),
            ];
            for (distance, normal) in candidates {
                if distance < best.1 {
                    best = (normal, distance);
                }
            }
        }
        best.0
    }

    /// Chooses the orientation of this block for a placement.
    ///
    /// `hit_local` is the point the player clicked inside the targeted block
    /// (`0..=1` per axis). Stairs clicked on a side face rest their full-height
    /// side against that wall and rise away from it; top/bottom clicks follow
    /// the player's facing. Horizontal slabs become top slabs when the ceiling
    /// is clicked or when the upper half of a side face is clicked. Vertical
    /// slabs stand against the clicked side, or on the side of the new cell
    /// nearest the clicked edge of a top/bottom face. Blocks without family
    /// variants (for example a mod's single stair block) are placed unchanged.
    pub fn placed_block(
        &self,
        face_dir: i32,
        player_facing: Facing,
        hit_local: [f32; 3],
    ) -> BlockType {
        let def = self.def();
        // Side faces pick the upper or lower half from the click height.
        let side_half = if hit_local[1] >= 0.5 {
            Half::Top
        } else {
            Half::Bottom
        };
        match def.shape {
            BlockShape::Cube => *self,
            BlockShape::Model => {
                // `face_dir` points from the clicked block to the new cell, so
                // a side click hangs the block on that wall, facing away.
                let wall_facing = match face_dir {
                    0 => Some(Facing::West),
                    1 => Some(Facing::East),
                    4 => Some(Facing::North),
                    5 => Some(Facing::South),
                    _ => None,
                };
                if let Some(variant) =
                    wall_facing.and_then(|facing| self.model_variant(Attach::Wall, Some(facing)))
                {
                    return variant;
                }
                if let Some(variant) = self.model_variant(Attach::Floor, None) {
                    return variant;
                }
                // Wall-only blocks (ladders) placed on a floor face the player.
                let towards_player = match player_facing {
                    Facing::North => Facing::South,
                    Facing::South => Facing::North,
                    Facing::East => Facing::West,
                    Facing::West => Facing::East,
                };
                self.model_variant(Attach::Wall, Some(towards_player))
                    .unwrap_or(*self)
            }
            BlockShape::Stairs => {
                // `face_dir` points from the clicked block to the new cell, so
                // the clicked wall sits on the opposite side of the new cell.
                // The stairs' full-height side rests against that wall and the
                // steps rise away from it.
                let facing = match face_dir {
                    0 => Facing::East,
                    1 => Facing::West,
                    4 => Facing::South,
                    5 => Facing::North,
                    _ => player_facing,
                };
                let half = if face_dir == 2 {
                    Half::Top
                } else {
                    Half::Bottom
                };
                self.family_variant(BlockShape::Stairs, Axis::Y, facing, half)
                    .unwrap_or(*self)
            }
            BlockShape::Slab if def.axis == Axis::Y => {
                let target_half = match face_dir {
                    2 => Half::Top,
                    3 => Half::Bottom,
                    _ => side_half,
                };
                self.family_variant(BlockShape::Slab, Axis::Y, Facing::South, target_half)
                    .unwrap_or(*self)
            }
            BlockShape::Slab => {
                let (axis, half) = match face_dir {
                    // Side clicks: stand the slab against the clicked face.
                    0 => (Axis::X, Half::Top),
                    1 => (Axis::X, Half::Bottom),
                    4 => (Axis::Z, Half::Top),
                    5 => (Axis::Z, Half::Bottom),
                    // Top/bottom clicks: back the slab onto the nearest edge
                    // of the clicked face, so clicking the rear half of a
                    // block puts the slab at the back of the new cell.
                    _ => {
                        let dx = (hit_local[0] - 0.5).abs();
                        let dz = (hit_local[2] - 0.5).abs();
                        if dx >= dz {
                            (
                                Axis::X,
                                if hit_local[0] >= 0.5 {
                                    Half::Top
                                } else {
                                    Half::Bottom
                                },
                            )
                        } else {
                            (
                                Axis::Z,
                                if hit_local[2] >= 0.5 {
                                    Half::Top
                                } else {
                                    Half::Bottom
                                },
                            )
                        }
                    }
                };
                self.family_variant(BlockShape::Slab, axis, Facing::South, half)
                    .unwrap_or(*self)
            }
        }
    }

    /// Model block of this family with the given mount (and facing, for
    /// wall blocks).
    fn model_variant(&self, attach: Attach, facing: Option<Facing>) -> Option<BlockType> {
        let family = self.def().family.as_str();
        BlockType::all().find(|block| {
            let def = block.def();
            def.family == family
                && def.shape == BlockShape::Model
                && def.attach == attach
                && facing.is_none_or(|facing| def.facing == facing)
        })
    }

    fn family_variant(
        &self,
        shape: BlockShape,
        axis: Axis,
        facing: Facing,
        half: Half,
    ) -> Option<BlockType> {
        let family = self.def().family.as_str();
        BlockType::all().find(|block| {
            let def = block.def();
            def.family == family
                && def.shape == shape
                && def.axis == axis
                && def.facing == facing
                && def.half == half
        })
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

    /// Returns this block's emitted RGB light levels (`0..=15` per channel).
    #[inline]
    pub fn light_emission_color(&self) -> [u8; 3] {
        static EMISSION_COLOR_TABLE: OnceLock<[[u8; 3]; MAX_BLOCK_TYPES]> = OnceLock::new();
        let table = EMISSION_COLOR_TABLE.get_or_init(|| {
            let mut table = [[0u8; 3]; MAX_BLOCK_TYPES];
            for block in BlockType::all() {
                let def = block.def();
                table[block.0 as usize] = def
                    .light_color
                    .map(|channel| (channel * f32::from(def.light)).round() as u8);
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
        self.def()
            .face_textures
            .get(face_dir as usize)
            .copied()
            .unwrap_or(0) as f32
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

    #[test]
    fn pack_models_bake_grass_and_leaf_decorations() {
        // Short grass falls back to the embedded vanilla cross.
        let grass = BlockType::ShortGrass.pack_variants();
        assert_eq!(grass.len(), 1);
        assert_eq!(grass[0].count, 4);
        assert!(BlockType::ShortGrass.is_targetable() && !BlockType::ShortGrass.is_solid());
        assert!(BlockType::TallGrassTop.facing().rests_on(BlockType::TallGrassTop.attach(), 0, -1, 0));
        let quads = block_registry().model_quads();
        assert!(quads.len() <= MAX_MODEL_QUADS);
        // Leaves are plain cubes (no resource-pack decoration).
        assert!(BlockType::Leaves.pack_variants().is_empty());
        assert!(BlockType::CherryLeaves.pack_variants().is_empty());
    }

    #[test]
    fn wall_models_turn_away_from_their_wall() {
        // Authored facing north: the wall is on the +Z side.
        let north = BlockType::Ladder.model_boxes()[0];
        assert!((north.max[2] - 1.0).abs() < SHAPE_EPS && (north.min[2] - 15.0 / 16.0).abs() < SHAPE_EPS);
        let south = BlockType::LadderSouth.model_boxes()[0];
        assert!(south.min[2].abs() < SHAPE_EPS && (south.max[2] - 1.0 / 16.0).abs() < SHAPE_EPS);
        let east = BlockType::LadderEast.model_boxes()[0];
        assert!(east.min[0].abs() < SHAPE_EPS && (east.max[0] - 1.0 / 16.0).abs() < SHAPE_EPS);
        let west = BlockType::LadderWest.model_boxes()[0];
        assert!((west.max[0] - 1.0).abs() < SHAPE_EPS);
    }

    #[test]
    fn model_blocks_are_partial_targetable_and_non_solid() {
        for block in [BlockType::Torch, BlockType::WallTorchEast, BlockType::Ladder, BlockType::CrystalCluster, BlockType::DeadBush] {
            assert!(block.is_model(), "{block:?}");
            assert!(block.is_partial() && block.is_transparent() && !block.is_solid());
            assert!(block.is_targetable());
        }
        assert!(BlockType::Ladder.is_climbable());
        assert!(!BlockType::Torch.is_climbable());
        assert_eq!(BlockType::Torch.light_emission(), 12);
        // Crossed planes keep a selectable bounding box.
        let bounds = BlockType::CrystalCluster.collision_boxes()[0];
        assert!(bounds.max[0] - bounds.min[0] > 0.9 && bounds.max[2] - bounds.min[2] > 0.9);
        assert_eq!(BlockType::CrystalCluster.model_boxes()[0].flat_axis(), Some(0));
    }

    #[test]
    fn torches_and_ladders_mount_on_the_clicked_face() {
        let torch = BlockType::Torch;
        assert_eq!(torch.placed_block(3, Facing::North, [0.5; 3]), BlockType::Torch);
        // face_dir 0: the new cell is on the clicked block's -X side, so the
        // torch hangs on its +X wall and faces west.
        assert_eq!(torch.placed_block(0, Facing::North, [0.5; 3]), BlockType::WallTorchWest);
        assert_eq!(torch.placed_block(1, Facing::North, [0.5; 3]), BlockType::WallTorchEast);
        assert_eq!(torch.placed_block(4, Facing::North, [0.5; 3]), BlockType::WallTorchNorth);
        assert_eq!(torch.placed_block(5, Facing::North, [0.5; 3]), BlockType::WallTorchSouth);
        let ladder = BlockType::Ladder;
        assert_eq!(ladder.placed_block(1, Facing::North, [0.5; 3]), BlockType::LadderEast);
        // On a floor a ladder faces the player.
        assert_eq!(ladder.placed_block(3, Facing::North, [0.5; 3]), BlockType::LadderSouth);
        assert_eq!(BlockType::CrystalCluster.placed_block(1, Facing::North, [0.5; 3]), BlockType::CrystalCluster);
    }

    #[test]
    fn models_rest_on_their_support() {
        let torch = BlockType::Torch;
        assert!(torch.facing().rests_on(torch.attach(), 0, -1, 0));
        assert!(!torch.facing().rests_on(torch.attach(), 1, 0, 0));
        // A west-facing wall torch hangs on the block to its east.
        let wall = BlockType::WallTorchWest;
        assert!(wall.facing().rests_on(wall.attach(), 1, 0, 0));
        assert!(!wall.facing().rests_on(wall.attach(), -1, 0, 0));
        assert!(!wall.facing().rests_on(wall.attach(), 0, -1, 0));
    }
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
        let bytes = postcard::to_allocvec(&vec![
            BlockType::Air,
            BlockType::Stone,
            BlockType::PinkGlass,
        ])
        .unwrap();
        assert_eq!(bytes, [3, 0, 3, 67]);
        let back: Vec<BlockType> = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(
            back,
            [BlockType::Air, BlockType::Stone, BlockType::PinkGlass]
        );
    }

    #[test]
    fn every_texture_index_fits_the_atlas() {
        for block in BlockType::all() {
            for face in 0..6 {
                let tex = block.tex_for_face(face) as u32;
                assert!(
                    tex < TEXTURE_LAYERS,
                    "{block:?} face {face} uses layer {tex}"
                );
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
        assert_eq!(BlockType::Lamp.light_emission_color(), [15, 11, 6]);
        assert_eq!(BlockType::GlowCrystal.light_emission_color(), [5, 7, 11]);
    }

    #[test]
    fn water_levels_round_trip() {
        for level in 0..=BlockType::WATER_MAX_FLOW_LEVEL {
            assert_eq!(
                BlockType::water_with_level(level).water_level(),
                Some(level)
            );
        }
        let falling = BlockType::water_with_level(BlockType::WATER_FALLING_LEVEL);
        assert_eq!(falling, BlockType::WaterFalling);
        assert!(falling.is_flowing_water() && !BlockType::Water.is_flowing_water());
    }

    #[test]
    fn partial_shapes_have_expected_collision_boxes() {
        let stairs = BlockType::WoodStairs;
        assert_eq!(stairs.shape(), BlockShape::Stairs);
        assert!(stairs.is_partial() && stairs.is_solid() && !stairs.is_solid_opaque());
        let boxes = stairs.collision_boxes();
        assert_eq!(boxes.len(), 2);
        assert_eq!(
            (boxes[0].min, boxes[0].max),
            ([0.0, 0.0, 0.0], [1.0, 0.5, 1.0])
        );
        assert_eq!(
            (boxes[1].min, boxes[1].max),
            ([0.0, 0.5, 0.5], [1.0, 1.0, 1.0])
        );

        let upside_down = BlockType::WoodStairsUpsideDownNorth;
        assert_eq!(upside_down.half(), Half::Top);
        assert_eq!(
            (
                upside_down.collision_boxes()[1].min,
                upside_down.collision_boxes()[1].max
            ),
            ([0.0, 0.0, 0.0], [1.0, 0.5, 0.5])
        );

        let slab = BlockType::WoodSlab;
        assert_eq!(slab.shape(), BlockShape::Slab);
        assert_eq!(
            slab.collision_boxes(),
            &[BlockBox {
                min: [0.0, 0.0, 0.0],
                max: [1.0, 0.5, 1.0],
            }]
        );
        let top = BlockType::CobblestoneSlabTop;
        assert_eq!(top.collision_boxes()[0].min[1], 0.5);
        let vertical = BlockType::WoodVerticalSlabZHigh;
        assert_eq!(vertical.axis(), Axis::Z);
        assert_eq!(vertical.collision_boxes()[0].min[2], 0.5);

        assert!(!BlockType::Stone.is_partial());
        assert_eq!(BlockType::Stone.collision_boxes(), &[BlockBox::CUBE]);
    }

    #[test]
    fn placement_picks_the_matching_orientation_variant() {
        let centre = [0.5; 3];
        let stairs = BlockType::WoodStairs;
        // Top/bottom clicks follow the player's facing.
        assert_eq!(
            stairs.placed_block(3, Facing::North, centre),
            BlockType::WoodStairsNorth
        );
        assert_eq!(
            stairs.placed_block(3, Facing::East, centre),
            BlockType::WoodStairsEast
        );
        assert_eq!(
            stairs.placed_block(2, Facing::West, centre),
            BlockType::WoodStairsUpsideDownWest
        );
        // Side clicks treat the clicked block as a wall: the stairs rise away
        // from it. `face_dir` points from the clicked block towards the new
        // cell, so the wall is on the opposite side.
        assert_eq!(
            stairs.placed_block(5, Facing::South, centre),
            BlockType::WoodStairsNorth
        );
        assert_eq!(
            stairs.placed_block(0, Facing::North, centre),
            BlockType::WoodStairsEast
        );
        assert_eq!(
            stairs.placed_block(4, Facing::East, centre),
            BlockType::WoodStairs
        );
        assert_eq!(
            stairs.placed_block(1, Facing::West, centre),
            BlockType::WoodStairsWest
        );

        let slab = BlockType::WoodSlab;
        assert_eq!(
            slab.placed_block(3, Facing::North, centre),
            BlockType::WoodSlab
        );
        assert_eq!(
            slab.placed_block(2, Facing::North, centre),
            BlockType::WoodSlabTop
        );
        // The upper/lower half of a side face picks the slab half.
        assert_eq!(
            slab.placed_block(1, Facing::North, [0.5, 0.75, 0.5]),
            BlockType::WoodSlabTop
        );
        assert_eq!(
            slab.placed_block(1, Facing::North, [0.5, 0.25, 0.5]),
            BlockType::WoodSlab
        );

        let vertical = BlockType::WoodVerticalSlabX;
        // Side clicks stand the slab against the clicked wall.
        assert_eq!(
            vertical.placed_block(0, Facing::North, centre),
            BlockType::WoodVerticalSlabXHigh
        );
        assert_eq!(
            vertical.placed_block(1, Facing::North, centre),
            BlockType::WoodVerticalSlabX
        );
        assert_eq!(
            vertical.placed_block(4, Facing::North, centre),
            BlockType::WoodVerticalSlabZHigh
        );
        assert_eq!(
            vertical.placed_block(5, Facing::North, centre),
            BlockType::WoodVerticalSlabZ
        );
        // Top/bottom clicks use the clicked point: the nearest edge of the
        // face decides which side of the new cell gets the slab.
        assert_eq!(
            vertical.placed_block(3, Facing::North, [0.9, 0.5, 0.5]),
            BlockType::WoodVerticalSlabXHigh
        );
        assert_eq!(
            vertical.placed_block(3, Facing::North, [0.1, 0.5, 0.5]),
            BlockType::WoodVerticalSlabX
        );
        assert_eq!(
            vertical.placed_block(2, Facing::North, [0.5, 0.5, 0.9]),
            BlockType::WoodVerticalSlabZHigh
        );
        assert_eq!(
            vertical.placed_block(2, Facing::North, [0.5, 0.5, 0.1]),
            BlockType::WoodVerticalSlabZ
        );

        // A block with no family variants still places as itself.
        assert_eq!(
            BlockType::Stone.placed_block(2, Facing::East, centre),
            BlockType::Stone
        );
    }

    #[test]
    fn orientation_variants_drop_the_family_item() {
        let registry = crate::core::item::item_registry();
        let item = registry.resolve("minerust:wood_stairs").unwrap();
        for block in [
            BlockType::WoodStairsNorth,
            BlockType::WoodStairsUpsideDownEast,
            BlockType::CobblestoneStairsWest,
        ] {
            let expected = if block.family() == "cobblestone_stairs" {
                registry.resolve("minerust:cobblestone_stairs").unwrap()
            } else {
                item
            };
            assert_eq!(registry.item_for_block(block), Some(expected));
            let drops = registry.roll_block_loot(block);
            assert_eq!(drops.len(), 1);
            assert_eq!(drops[0].item, expected);
        }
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
        assert_eq!(
            log.face_textures,
            [birch, birch, birch, birch, wood_top, wood_top]
        );
        assert_eq!(log.name, "ruby:ruby_log");

        // Unused ids read as air.
        assert_eq!(registry.get(BlockType(250)).key, "minerust:air");
    }
}
