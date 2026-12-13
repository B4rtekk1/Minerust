use std::collections::HashMap;

use std::sync::OnceLock;

use serde::Deserialize;

use crate::BlockType;
use crate::content::{self, ContentPack};
use crate::logger::{LogLevel, log};

/// The base game's item file, compiled in as a fallback for when
/// `assets/items.json` is not next to the executable.
const EMBEDDED_ITEMS_JSON: &str = include_str!("../../assets/items.json");

/// Compact runtime identifier. Saves and network protocols use [`ItemDefinition::key`],
/// never this registration-order-dependent value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ItemId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ItemState {
    /// Remaining durability for tools. `None` means that this stack has no
    /// per-instance state and can therefore stack with an identical item.
    pub durability: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItemStack {
    pub item: ItemId,
    pub count: u16,
    pub state: ItemState,
}

impl ItemStack {
    pub fn new(item: ItemId, count: u16) -> Self {
        Self {
            item,
            count,
            state: ItemState::default(),
        }
    }

    pub fn can_stack_with(&self, other: &Self) -> bool {
        self.item == other.item && self.state == other.state
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ItemKind {
    Block { block: BlockType },
    Tool(ToolItem),
    Food(FoodItem),
    Material,
    Generic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum ToolType {
    Pickaxe,
    Axe,
    Shovel,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToolItem {
    pub tool_type: ToolType,
    pub mining_speed: f32,
    pub harvest_level: u8,
    pub attack_damage: f32,
    pub max_durability: u16,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoodItem {
    pub hunger: f32,
    pub saturation: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LootEntry {
    pub item: ItemId,
    pub min: u16,
    pub max: u16,
    pub chance_percent: u8,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LootTable {
    pub entries: Vec<LootEntry>,
}

#[derive(Debug, Clone)]
pub struct ItemDefinition {
    pub id: ItemId,
    pub key: &'static str,
    pub display_name: &'static str,
    pub max_stack: u16,
    pub kind: ItemKind,
}

impl ItemDefinition {
    pub fn placeable_block(&self) -> Option<BlockType> {
        match self.kind {
            ItemKind::Block { block } => Some(block),
            _ => None,
        }
    }

    pub fn max_durability(&self) -> Option<u16> {
        match self.kind {
            ItemKind::Tool(tool) => Some(tool.max_durability),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct ItemRegistry {
    definitions: Vec<ItemDefinition>,
    by_key: HashMap<&'static str, ItemId>,
    by_block: HashMap<BlockType, ItemId>,
    by_family: HashMap<String, ItemId>,
    loot_by_block: HashMap<BlockType, LootTable>,
    start_inventory: Vec<(ItemId, u16)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ItemsFile {
    items: Vec<ItemEntry>,
    #[serde(default)]
    start_inventory: Vec<StartEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ItemEntry {
    key: String,
    name: String,
    #[serde(default = "default_max_stack")]
    max_stack: u16,
    /// Block placed by this item: a block key (`minerust:stone`) or, for
    /// older files, a base-game block name (`Stone`).
    block: Option<String>,
    tool: Option<ToolEntry>,
    food: Option<FoodEntry>,
}

#[derive(Deserialize)]
struct ToolEntry {
    #[serde(rename = "type")]
    tool_type: ToolType,
    mining_speed: f32,
    harvest_level: u8,
    attack_damage: f32,
    max_durability: u16,
}

#[derive(Deserialize)]
struct FoodEntry {
    hunger: f32,
    saturation: f32,
}

fn default_max_stack() -> u16 {
    64
}

/// Block named by an item entry: a content key, or a base-game block's
/// Rust name as written by older `items.json` files.
fn resolve_block(name: &str) -> Option<BlockType> {
    BlockType::from_key(name).or_else(|| BlockType::all().find(|b| format!("{b:?}") == name))
}

#[derive(Deserialize)]
struct StartEntry {
    item: String,
    count: u16,
}

impl ItemRegistry {
    fn new(
        entries: Vec<(&'static str, &'static str, u16, ItemKind)>,
        start_inventory: Vec<(ItemId, u16)>,
    ) -> Self {
        let mut definitions = Vec::with_capacity(entries.len());
        let mut by_key = HashMap::with_capacity(entries.len());
        let mut by_block = HashMap::with_capacity(entries.len());
        let mut by_family = HashMap::with_capacity(entries.len());
        for (key, display_name, max_stack, kind) in entries {
            let id = ItemId(definitions.len() as u32);
            definitions.push(ItemDefinition {
                id,
                key,
                display_name,
                max_stack,
                kind,
            });
            by_key.insert(key, id);
            if let ItemKind::Block { block } = kind {
                by_block.insert(block, id);
                by_family.entry(block.family().to_string()).or_insert(id);
            }
        }
        let mut loot_by_block = HashMap::with_capacity(by_block.len());
        for (&block, &item) in &by_block {
            loot_by_block.insert(
                block,
                LootTable {
                    entries: vec![LootEntry {
                        item,
                        min: 1,
                        max: 1,
                        chance_percent: 100,
                    }],
                },
            );
        }
        Self {
            definitions,
            by_key,
            by_block,
            by_family,
            loot_by_block,
            start_inventory,
        }
    }

    /// Parses `assets/items.json`: every item (blocks, tools, food) and the
    /// stacks a fresh inventory starts with. Panics with a descriptive
    /// message on malformed data, since the file is compiled in.
    /// Builds the registry from `items.json` layers in load order. An entry
    /// whose key an earlier pack defined replaces it; `start_inventory`
    /// lists are concatenated. An invalid base file is fatal; an invalid mod
    /// file is logged and skipped.
    fn from_layers(layers: &[(&ContentPack, String)]) -> Self {
        let mut items: Vec<ItemEntry> = Vec::new();
        let mut start_entries: Vec<StartEntry> = Vec::new();
        for (pack, text) in layers {
            let file: ItemsFile = match serde_json::from_str(text) {
                Ok(file) => file,
                Err(error) if pack.is_base() => panic!("base items.json is invalid: {error}"),
                Err(error) => {
                    log(
                        LogLevel::Error,
                        &format!(
                            "Mod `{}`: items.json ignored, it is invalid: {error}",
                            pack.id
                        ),
                    );
                    continue;
                }
            };
            for mut item in file.items {
                item.key = pack.qualify(&item.key);
                item.block = item.block.map(|block| {
                    if block.contains(':') || resolve_block(&block).is_some() {
                        block
                    } else {
                        pack.qualify(&block)
                    }
                });
                match items.iter_mut().find(|existing| existing.key == item.key) {
                    Some(existing) => *existing = item,
                    None => items.push(item),
                }
            }
            for mut entry in file.start_inventory {
                entry.item = pack.qualify(&entry.item);
                start_entries.push(entry);
            }
        }

        let entries = items
            .into_iter()
            .map(|item| {
                let block = item.block.as_deref().and_then(|name| {
                    let block = resolve_block(name);
                    if block.is_none() {
                        log(
                            LogLevel::Error,
                            &format!("Item `{}`: unknown block `{name}`; it will not place anything", item.key),
                        );
                    }
                    block
                });
                let kind = match (block, item.tool, item.food) {
                    (Some(block), None, None) => ItemKind::Block { block },
                    (None, Some(tool), None) => ItemKind::Tool(ToolItem {
                        tool_type: tool.tool_type,
                        mining_speed: tool.mining_speed,
                        harvest_level: tool.harvest_level,
                        attack_damage: tool.attack_damage,
                        max_durability: tool.max_durability,
                    }),
                    (None, None, Some(food)) => ItemKind::Food(FoodItem {
                        hunger: food.hunger,
                        saturation: food.saturation,
                    }),
                    (None, None, None) => ItemKind::Generic,
                    _ => {
                        log(
                            LogLevel::Error,
                            &format!("Item `{}` sets more than one of block/tool/food; treated as a plain item", item.key),
                        );
                        ItemKind::Generic
                    }
                };
                // Definitions live for the whole program.
                let key: &'static str = Box::leak(item.key.into_boxed_str());
                let name: &'static str = Box::leak(item.name.into_boxed_str());
                (key, name, item.max_stack.max(1), kind)
            })
            .collect::<Vec<_>>();
        let start = start_entries
            .into_iter()
            .filter_map(
                |entry| match entries.iter().position(|e| e.0 == entry.item) {
                    Some(id) => Some((ItemId(id as u32), entry.count)),
                    None => {
                        log(
                            LogLevel::Error,
                            &format!("Start inventory item `{}` is not defined", entry.item),
                        );
                        None
                    }
                },
            )
            .collect();
        Self::new(entries, start)
    }

    pub fn start_inventory(&self) -> &[(ItemId, u16)] {
        &self.start_inventory
    }

    pub fn get(&self, id: ItemId) -> &ItemDefinition {
        &self.definitions[id.0 as usize]
    }

    pub fn resolve(&self, key: &str) -> Option<ItemId> {
        self.by_key.get(key).copied()
    }

    pub fn item_for_block(&self, block: BlockType) -> Option<ItemId> {
        self.by_block
            .get(&block)
            .or_else(|| self.by_family.get(block.family()))
            .copied()
    }

    pub fn new_stack(&self, item: ItemId, count: u16) -> ItemStack {
        let definition = self.get(item);
        ItemStack {
            item,
            count: count.min(definition.max_stack),
            state: ItemState {
                durability: definition.max_durability(),
            },
        }
    }

    pub fn loot_for_block(&self, block: BlockType) -> Option<&LootTable> {
        self.loot_by_block.get(&block)
    }

    pub fn roll_block_loot(&self, block: BlockType) -> Vec<ItemStack> {
        if let Some(table) = self.loot_for_block(block) {
            return table
                .entries
                .iter()
                .filter_map(|entry| {
                    (rand::random::<u8>() % 100 < entry.chance_percent)
                        .then(|| self.new_stack(entry.item, entry.min))
                })
                .collect();
        }
        // Orientation variants share one item: a placed north-facing stair
        // drops the family's base item again.
        self.item_for_block(block)
            .map(|item| vec![self.new_stack(item, 1)])
            .unwrap_or_default()
    }
}

/// The item registry, loaded on first use from every content pack.
pub fn item_registry() -> &'static ItemRegistry {
    static REGISTRY: OnceLock<ItemRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        ItemRegistry::from_layers(&content::read_layers("items.json", EMBEDDED_ITEMS_JSON))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_stacks_get_per_instance_durability() {
        let registry = item_registry();
        let pickaxe = registry.resolve("minerust:iron_pickaxe").unwrap();
        let stack = registry.new_stack(pickaxe, 99);
        assert_eq!(stack.count, 1);
        assert_eq!(stack.state.durability, Some(250));
    }

    #[test]
    fn json_defines_every_glass_block_and_starting_stacks() {
        let registry = item_registry();
        for block in BlockType::all().filter(|b| b.is_glass()) {
            let id = registry
                .item_for_block(block)
                .expect("glass item registered");
            assert!(
                registry
                    .start_inventory()
                    .iter()
                    .any(|&(item, _)| item == id),
                "{block:?} missing from the start inventory"
            );
        }
        assert!(registry.resolve("minerust:lamp").is_some());
    }

    #[test]
    fn mods_add_and_replace_items() {
        let pack = |id: &str| ContentPack {
            id: id.into(),
            name: id.into(),
            version: "1".into(),
            description: String::new(),
            root: Default::default(),
            priority: 0,
        };
        let base = pack(content::BASE_NAMESPACE);
        let ruby = pack("ruby");
        let layers = [
            (&base, EMBEDDED_ITEMS_JSON.to_string()),
            (
                &ruby,
                r#"{ "items": [
                       { "key": "minerust:apple", "name": "Golden Apple", "max_stack": 8,
                         "food": { "hunger": 8.0, "saturation": 9.0 } },
                       { "key": "ruby", "name": "Ruby" },
                       { "key": "stone_brick", "name": "Stone Brick", "block": "minerust:stone" },
                       { "key": "ghost", "name": "Ghost", "block": "does_not_exist" }
                     ],
                     "start_inventory": [ { "item": "ruby", "count": 3 } ] }"#
                    .to_string(),
            ),
        ];
        let registry = ItemRegistry::from_layers(&layers);
        let apple = registry.get(registry.resolve("minerust:apple").unwrap());
        assert_eq!((apple.display_name, apple.max_stack), ("Golden Apple", 8));
        let ruby_id = registry.resolve("ruby:ruby").unwrap();
        assert_eq!(registry.get(ruby_id).kind, ItemKind::Generic);
        assert_eq!(registry.get(ruby_id).max_stack, 64);
        let brick = registry.get(registry.resolve("ruby:stone_brick").unwrap());
        assert_eq!(brick.placeable_block(), Some(BlockType::Stone));
        assert_eq!(
            registry.get(registry.resolve("ruby:ghost").unwrap()).kind,
            ItemKind::Generic
        );
        assert!(registry.start_inventory().contains(&(ruby_id, 3)));
    }

    #[test]
    fn block_loot_is_defined_by_the_registry() {
        let drops = item_registry().roll_block_loot(BlockType::Stone);
        assert_eq!(drops.len(), 1);
        assert_eq!(item_registry().get(drops[0].item).key, "minerust:stone");
    }
}
