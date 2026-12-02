use std::collections::HashMap;

use once_cell::sync::Lazy;
use serde::Deserialize;

use crate::BlockType;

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
    loot_by_block: HashMap<BlockType, LootTable>,
    start_inventory: Vec<(ItemId, u16)>,
}

#[derive(Deserialize)]
struct ItemsFile {
    items: Vec<ItemEntry>,
    #[serde(default)]
    start_inventory: Vec<StartEntry>,
}

#[derive(Deserialize)]
struct ItemEntry {
    key: String,
    name: String,
    max_stack: u16,
    block: Option<BlockType>,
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

#[derive(Deserialize)]
struct StartEntry {
    item: String,
    count: u16,
}

impl ItemRegistry {
    fn new(entries: Vec<(&'static str, &'static str, u16, ItemKind)>, start_inventory: Vec<(ItemId, u16)>) -> Self {
        let mut definitions = Vec::with_capacity(entries.len());
        let mut by_key = HashMap::with_capacity(entries.len());
        let mut by_block = HashMap::with_capacity(entries.len());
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
            loot_by_block,
            start_inventory,
        }
    }

    /// Parses `assets/items.json`: every item (blocks, tools, food) and the
    /// stacks a fresh inventory starts with. Panics with a descriptive
    /// message on malformed data, since the file is compiled in.
    fn from_json(json: &str) -> Self {
        let file: ItemsFile = serde_json::from_str(json).expect("assets/items.json is invalid");
        let entries = file
            .items
            .into_iter()
            .map(|item| {
                let kind = match (item.block, item.tool, item.food) {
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
                    _ => panic!("item `{}` has more than one of block/tool/food", item.key),
                };
                // Definitions live for the whole program.
                let key: &'static str = Box::leak(item.key.into_boxed_str());
                let name: &'static str = Box::leak(item.name.into_boxed_str());
                (key, name, item.max_stack, kind)
            })
            .collect::<Vec<_>>();
        let start = file
            .start_inventory
            .into_iter()
            .map(|entry| {
                let id = entries
                    .iter()
                    .position(|e| e.0 == entry.item)
                    .unwrap_or_else(|| panic!("start inventory item `{}` is not defined", entry.item));
                (ItemId(id as u32), entry.count)
            })
            .collect();
        Self::new(entries, start)
    }

    /// Stacks a new player starts with (`start_inventory` in `items.json`).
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
        self.by_block.get(&block).copied()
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
        self.loot_for_block(block)
            .into_iter()
            .flat_map(|table| &table.entries)
            .filter_map(|entry| {
                (rand::random::<u8>() % 100 < entry.chance_percent)
                    .then(|| self.new_stack(entry.item, entry.min))
            })
            .collect()
    }
}

static REGISTRY: Lazy<ItemRegistry> = Lazy::new(|| ItemRegistry::from_json(include_str!("../../assets/items.json")));

pub fn item_registry() -> &'static ItemRegistry {
    &REGISTRY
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
        for block in BlockType::ALL.into_iter().filter(|b| b.is_glass()) {
            let id = registry.item_for_block(block).expect("glass item registered");
            assert!(
                registry.start_inventory().iter().any(|&(item, _)| item == id),
                "{block:?} missing from the start inventory"
            );
        }
        assert!(registry.resolve("minerust:lamp").is_some());
    }

    #[test]
    fn block_loot_is_defined_by_the_registry() {
        let drops = item_registry().roll_block_loot(BlockType::Stone);
        assert_eq!(drops.len(), 1);
        assert_eq!(item_registry().get(drops[0].item).key, "minerust:stone");
    }
}
