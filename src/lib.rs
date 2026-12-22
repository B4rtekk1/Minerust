pub mod core;

pub mod player;

pub mod render;

pub mod world;

pub mod biome {
    pub use crate::core::biome::*;
}
pub mod block {
    pub use crate::core::block::*;
}
pub mod chunk {
    pub use crate::core::chunk::*;
}
pub mod uniforms {
    pub use crate::core::uniforms::*;
}
pub mod vertex {
    pub use crate::core::vertex::*;
}

pub mod camera {
    pub use crate::player::camera::*;
}
pub mod input {
    pub use crate::player::input::*;
}

pub mod frustum {
    pub use crate::render::frustum::*;
}
pub mod mesh {
    pub use crate::render::mesh::*;
}
pub mod texture {
    pub use crate::render::texture::*;
}
pub mod mesh_loader {
    pub use crate::render::mesh_loader::*;
}

pub mod chunk_generator {
    pub use crate::world::generator::*;
}
pub mod chunk_loader {
    pub use crate::world::loader::*;
}

mod commands;
pub mod constants;
pub mod content;

/// Directs the library's log messages (content and mod loading, world
/// generation) to `path` as well as stdout.
pub fn init_logger(path: &str) {
    logger::init_logger(path);
}
mod logger;
mod minerust_data;
pub mod save;
mod shader_utils;

pub use constants::*;
/// Whether this is the light build for phones: a cheap renderer and a short
/// render distance (the `mobile` feature, always on in the Android app).
pub const MOBILE: bool = cfg!(feature = "mobile");
pub use constants::{get_chunk_worker_count, get_mesh_worker_count};
pub use core::{
    Attach, Axis, Biome, BlockBox, BlockShape, BlockType, Chunk, Facing, FoodItem, Half, ItemDefinition,
    ItemId, ItemKind, ItemRegistry, ItemStack, ItemState, LootEntry, LootTable, SubChunk,
    SubChunkStorage, ToolItem, ToolType, Uniforms, Vertex, item_registry,
};
pub use player::{
    Camera, DiggingState, FurnaceInventory, InputState, Inventory, InventoryAction,
    InventoryTransactionResult, InventoryUiState, PlayerInventory, PlayerSlot, RaycastHit,
    SlotRule,
};
pub use render::{
    AABB, DrawIndirect, IndirectBufferBudget, IndirectManager, MeshLoader, PackedQuad, SubchunkKey,
    add_greedy_quad, add_quad, build_block_outline, build_crosshair, build_item_model,
    build_player_model, extract_frustum_planes, generate_texture_atlas,
    load_texture_atlas_from_file,
};
pub use save::{
    DEFAULT_WORLD_FILE, SavedInventory, SavedItemStack, SavedWorld, load_world, save_world,
};
pub use vertex::OutlineVertex;
pub use world::{
    ChunkGenResult, ChunkGenerator, ChunkLoader, GenerationConfig, GeneratorVersion, QualityLevel,
    World, WorldPreset,
};
pub use world::{EntityId, ItemEntity, block_for_item, drop_for_block};
