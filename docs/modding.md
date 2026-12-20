# Modding

Blocks, items, the starting inventory, settings and key bindings are plain
data files. You can change them, or add new content, without touching the
Rust code or recompiling.

| What | Where | Format |
|---|---|---|
| Base blocks | `assets/blocks.json` | [Blocks](#blocks) |
| Base items, starting inventory | `assets/items.json` | [Items](#items) |
| Mods | `mods/<id>/` | [Mods](#mods) |
| Graphics, render distance, FOV, mouse | `settings.toml` in the config folder | [Settings](#settings) |
| Keys | `keybinds.toml` in the config folder | [Key bindings](#key-bindings) |

The config folder is `~/.config/minerust/` on Linux and
`%APPDATA%\Minerust\Minerust\config\` on Windows. Both files are created with
their defaults on the first start.

Errors in a mod are written to the log (`~/.local/share/minerust/logs/` on
Linux, `%APPDATA%\Minerust\Minerust\data\logs\` on Windows) and the broken file
is skipped. An invalid base file in `assets/` stops the game with a message
naming it.

## Mods

A mod is a folder in `mods/` (next to `assets/`) with a `mod.json` manifest
and any of `blocks.json` and `items.json`:

```text
mods/
└── example_gems/
    ├── mod.json
    ├── blocks.json
    └── items.json
```

```json
{
  "id": "example_gems",
  "name": "Example: Gems",
  "version": "1.0.0",
  "description": "What the mod does.",
  "priority": 0,
  "enabled": true
}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Namespace of the mod's content: lowercase letters, digits and `_`, not `minerust` |
| `name`, `version`, `description` | no | Shown in the log |
| `priority` | no | Load order, lower first (default 0); ties load alphabetically by id |
| `enabled` | no | `false` skips the mod |

The base game loads first, then every enabled mod in order. Each file is
read from every pack in that order:

- An entry with a **new key** adds content.
- An entry with a **key that already exists** changes it. For blocks only
  the fields it sets are replaced; an item entry replaces the whole item.
- `start_inventory` lists are combined.

Keys are namespaced: `minerust:stone` is the base game's stone. Inside a mod,
a key without a namespace belongs to the mod (`ruby_block` in
`example_gems` becomes `example_gems:ruby_block`). Use the full key to refer
to another pack's content.

A complete example is in [`modding/example_gems`](modding/example_gems). To
try it, copy the folder into `mods/`, or point the game at the examples
without copying:

```bash
MINERUST_MODS_DIR=docs/modding cargo run --release
```

### Limits

- **Textures:** new blocks reuse the base game's textures by name (listed
  under `texture_layers` in `assets/blocks.json`). Custom texture files are
  not supported yet.
- **Ids:** there are 256 block ids, 95 of them used by the base game. Mod
  block ids are assigned in load order, and saved worlds store ids. Adding,
  removing or reordering mods that add blocks can change what those blocks
  load as in existing worlds (blocks of a removed mod load as air).
- **Multiplayer:** the client and the server need the same mods.
- **Behaviour:** blocks get their behaviour from properties and tags. Water
  flow is implemented by the engine and cannot be created from data alone.
  Stairs and slabs are data-driven through `shape`, `facing`, `half` and
  `axis` (see below).

## Blocks

`blocks.json` has an optional `texture_layers` map (texture name → layer
in the texture array) and a `blocks` list:

```json
{
  "blocks": [
    {
      "key": "ruby_block",
      "name": "Ruby Block",
      "break_time": 3.0,
      "light": 7,
      "light_color": [0.8, 0.15, 0.9],
      "textures": { "all": "amethyst" },
      "color": [0.75, 0.12, 0.18],
      "roughness": 0.3,
      "tags": ["gem"]
    }
  ]
}
```

| Field | Default | Meaning |
|---|---|---|
| `key` | required | Content key |
| `name` | the key | Name in the HUD and inventory |
| `solid` | `true` | Blocks movement |
| `transparent` | `false` | Lets light and sight through (faces behind it are drawn) |
| `break_time` | `1.0` | Seconds to mine by hand; `0` is instant |
| `unbreakable` | `false` | Cannot be mined (like bedrock) |
| `light` | `0` | Block light emitted, `0`–`15` |
| `light_color` | `[1.0, 0.72, 0.42]` | RGB tint of emitted block light; each channel is clamped to `0`–`1` |
| `textures` | layer 0 | See below |
| `axis` | `"y"` | `"y"`, `"x"` or `"z"`: the axis a slab is cut along, or the direction of horizontal blocks such as fallen logs |
| `shape` | `"cube"` | `"cube"`, `"stairs"`, `"slab"` or `"model"`; non-cube shapes are partial blocks |
| `facing` | `"south"` | `"north"`, `"east"`, `"south"` or `"west"`: the direction stairs ascend towards, or the direction a wall-mounted model faces (away from its wall) |
| `model` | — | Boxes of a `"model"` block, see [Detail models](#detail-models) |
| `attach` | `"floor"` | `"floor"` or `"wall"`: what a `"model"` block rests on |
| `pack_model` | — | Minecraft blockstate to take the model from, see [Resource-pack models](#resource-pack-models) |
| `half` | `"bottom"` | `"bottom"` or `"top"`: lower/upper horizontal slab, or normal/upside-down stairs. For vertical slabs (`axis` `"x"`/`"z"`) it selects the low or high half of the axis |
| `family` | the key | Groups orientation variants so they share an item and loot drop; the first block of a family is its base item |
| `color` | `[0.5, 0.5, 0.5]` | Linear RGB, used for inventory icons and dropped items |
| `top_color`, `bottom_color` | `color` | Per-face colours |
| `roughness` | `0.8` | PBR roughness, `0` mirror to `1` matte |
| `metallic` | `0.0` | PBR metalness |
| `tags` | `[]` | Free-form tags; see below |
| `water_level` | — | Marks the block as water (`0` source … `7`, `8` falling) |
| `glass` | — | Marks the block as glass with tint `0`–`7` (clear, red, yellow, green, cyan, blue, purple, pink) |

**Textures** take texture names (or raw layer numbers):

| Form | Faces |
|---|---|
| `{ "all": "stone" }` | every face |
| `{ "top": "grass_top", "side": "grass_side", "bottom": "dirt" }` | top, the four sides, bottom; `bottom` defaults to `side`, `side` to `top` |
| `{ "end": "wood_top", "side": "wood_side" }` with `"axis": "x"` | `end` on the two faces along the axis, `side` elsewhere |

**Tags the engine understands:**

| Tag | Effect |
|---|---|
| `leaves` | Foliage: faces between two leaf blocks are still drawn |
| `log` | Tree trunk |
| `stone_like` | Stone family that ores and cave decoration may replace |
| `partial` | Does not fill its cell (like stairs), so neighbouring faces are drawn; set automatically for non-cube shapes |
| `climbable` | The player climbs it like a ladder (walk forward or hold jump to go up, sneak to hold on) |

### Stairs and slabs

A `shape` other than `cube` is a partial block: collision, shadows and the
mesher all follow the shape's boxes instead of the full cell. Orientation is
stored in the block definition, not in per-voxel state, so every orientation
needs its own block id (as in the base game). Give all variants the same
`family` so they share an item and a loot drop:

```json
[
  { "key": "ruby_stairs", "shape": "stairs", "facing": "south", "family": "ruby_stairs" },
  { "key": "ruby_stairs_north", "shape": "stairs", "facing": "north", "family": "ruby_stairs" },
  { "key": "ruby_slab", "shape": "slab", "half": "bottom", "family": "ruby_slab" },
  { "key": "ruby_slab_top", "shape": "slab", "half": "top", "family": "ruby_slab" },
  { "key": "ruby_vertical_slab_x", "shape": "slab", "axis": "x", "family": "ruby_vertical_slab" },
  { "key": "ruby_vertical_slab_x_high", "shape": "slab", "axis": "x", "half": "top", "family": "ruby_vertical_slab" }
]
```

When placed, the engine picks the variant from the clicked face, the exact
point the player clicked inside that block, and the player's facing. Clicking
the upper half of a side face places a top slab (the lower half places a
bottom slab); clicking a ceiling also turns a slab into a top slab. Clicking
a side face counts as a wall for stairs: their full-height side rests against
it and they rise away from it. On top or bottom clicks stairs follow the
player's horizontal facing instead. Vertical slabs stand against a clicked
side face, while top/bottom clicks put them on the side of the new cell
nearest the clicked edge of the face. A family must contain the base variant
(`half: "bottom"`, `facing: "south"` for stairs, `axis: "y"` for horizontal
slabs); this is the block that `placed_block` falls back to.

### Detail models

`"shape": "model"` draws small geometry with 1/16-block precision: torches,
ladders, crystals, plants. `model` is a list of boxes with corners in pixels
(`0`–`16`); a box that is flat along one axis is a double-sided plane, so two
crossed planes make a plant:

```json
[
  { "key": "ruby_torch", "solid": false, "transparent": true, "light": 12,
    "textures": { "all": "ruby_torch" }, "shape": "model", "attach": "floor",
    "family": "ruby_torch",
    "model": [ { "from": [7, 0, 7], "to": [9, 10, 9], "uv": { "top": [7, 6] } } ] },
  { "key": "ruby_wall_torch_east", "solid": false, "transparent": true, "light": 12,
    "textures": { "all": "ruby_torch" }, "shape": "model", "attach": "wall",
    "facing": "east", "family": "ruby_torch",
    "model": [ { "from": [7, 3, 14], "to": [9, 13, 16], "uv": { "side": [7, 6] } } ] },
  { "key": "ruby_flower", "solid": false, "transparent": true,
    "textures": { "all": "ruby_flower" }, "shape": "model",
    "model": [ { "from": [8, 0, 0], "to": [8, 16, 16] }, { "from": [0, 0, 8], "to": [16, 16, 8] } ] }
]
```

A face shows the part of the texture under its position in the cell, like a
full block would; `uv` overrides the texture pixel at the top-left corner of
the `top`, `bottom` or `side` faces (a torch's top shows its flame). Write
wall models as if they hung on the wall on their +Z side (facing north); the
engine turns them for the other facings. When placed, a side click picks the
family's wall variant that faces away from the clicked block, any other click
the floor variant (a family with only wall variants faces the player). A
model breaks and drops when the block it rests on is broken.

Models never hide neighbouring faces and cast no sun shadow (glowing ones are
kept in the GI's voxel grid as light sources). Their bounding box is what the
player aims at, and what collides when the block is `solid`. Textures with
transparent pixels need an alpha-tested layer (`is_cutout_material` in
`src/render/quad.rs`).

### Resource packs

Put resource packs in `assets/text/` (one folder per pack, used in name
order, before the bundled `assets/textures-mc`). Each block texture comes
from the first pack that has it:

- **Java** packs (`pack.mcmeta`): `textures/block/*.png` with LabPBR `_n`
  and `_s` maps, plus block models and blockstates.
- **Bedrock** packs (`manifest.json`, e.g. RTX packs): `textures/blocks/`
  `.tga`/`.png` with `texture_set.json` (MER/MERS, `normal` or `heightmap`),
  converted to the engine's LabPBR layout. Java texture names are mapped to
  Bedrock ones (`grass_block_top` → `grass_top`, `torch` → `torch_on`, …;
  `bedrock_aliases` in `src/core/resource_packs.rs`), and the pack's
  `terrain_texture.json` overrides are honoured. Bedrock has no block models
  (its block shapes are built into that game), so models keep coming from
  Java packs or the embedded vanilla copies.

Animated (flipbook) textures use their first frame.

### Resource-pack models

`"pack_model"` takes a block's geometry from the first Java resource pack
that has it (blockstates, then models, then textures), e.g.
`"oak_leaves"` or, to pick a blockstate variant, `"tall_grass[half=lower]"`.
Every face of every element is baked at startup: parent models, `#texture`
references, per-face `uv`, `rotation`, `cullface` and `tintindex`, element
rotations (classic `axis`/`angle`/`rescale` and the free `x`/`y`/`z` Euler
form of newer Blockbench exports), and weighted blockstate variants with
`x`/`y` turns, one picked per block position. Elements may reach outside the
cell and face any direction.

- On a `"cube"` block (leaves), a full-cube element is left to the ordinary
  block and only the other elements are added, and only on blocks that
  border open space: this is how "3D leaves" packs work.
- On a `"model"` block every element is drawn and the block is aimed at by
  the model's bounds.
- Files the pack does not have fall back to embedded vanilla copies
  (`block`, `cube`, `cube_all`, `leaves`, `cross`, `tinted_cross`, and the
  grass, fern and tall-grass models and blockstates). A missing or broken
  file only logs a warning and the block keeps its `blocks.json` look; a
  missing texture uses the block's own `textures`.
- Textures that are not one of the base layers get one of 8 spare layers
  (alpha-tested, climate-tinted where `tintindex` is set); up to 4096 baked
  faces fit in the model table.

```json
{ "key": "ruby_grass", "solid": false, "transparent": true, "break_time": 0.05,
  "textures": { "all": "dead_bush" }, "shape": "model", "pack_model": "short_grass" }
```

## Items

```json
{
  "items": [
    { "key": "ruby_block", "name": "Ruby Block", "block": "ruby_block" },
    { "key": "iron_pickaxe", "name": "Iron Pickaxe", "max_stack": 1,
      "tool": { "type": "Pickaxe", "mining_speed": 6.0, "harvest_level": 2,
                "attack_damage": 4.0, "max_durability": 250 } },
    { "key": "apple", "name": "Apple", "max_stack": 16,
      "food": { "hunger": 4.0, "saturation": 2.4 } }
  ],
  "start_inventory": [
    { "item": "ruby_block", "count": 64 }
  ]
}
```

| Field | Default | Meaning |
|---|---|---|
| `key` | required | Content key; saved inventories store it, so keep it stable |
| `name` | required | Display name |
| `max_stack` | `64` | Stack size |
| `block` | — | Block placed by the item (block key) |
| `tool` | — | `type` is `Pickaxe`, `Axe` or `Shovel` |
| `food` | — | Hunger and saturation restored |

An item has at most one of `block`, `tool` and `food`; with none it is a
plain material. Breaking a block drops the item whose `block` is that block.

`start_inventory` items are given to the player when they enter a world
without them.

## Settings

`settings.toml`:

```toml
[graphics]
water = "realistic"      # "realistic" | "classic"
anti_aliasing = "4x"     # "4x" | "2x" | "off"
shadows = true

[game]
render_distance = 32     # chunks, 4–32
fov = 70.0               # vertical, degrees, 30–120
mouse_sensitivity = 1.0  # multiplier
```

Edit it while the game is closed. Missing values use their defaults and
out-of-range values are clamped. The graphics options can also be changed in
the menu, which saves them back to this file.

## Key bindings

`keybinds.toml` maps actions to keys, using
[winit `KeyCode` names](https://docs.rs/winit/latest/winit/keyboard/enum.KeyCode.html).
An action can have several keys; actions you leave out keep their defaults.

```toml
forward = "KeyW"
jump = ["Space", "KeyJ"]
inventory = "Tab"
```

| Action | Default |
|---|---|
| `forward`, `backward`, `left`, `right` | `KeyW`, `KeyS`, `KeyA`, `KeyD` |
| `jump`, `sprint`, `sneak` | `Space`, `ShiftLeft`, `ControlLeft` |
| `inventory`, `pause`, `drop_item` | `KeyE`, `Escape`, `KeyQ` |
| `hotbar1` … `hotbar9` | `Digit1` … `Digit9` |
| `save_world`, `load_world` | `F5`, `F9` |
| `toggle_hud`, `debug_overlay`, `fullscreen` | `F1`, `KeyC`, `F11` |
| `toggle_shadows`, `toggle_occlusion_culling` | `F7`, `F4` |
| `sun_backward`, `sun_forward` | `BracketLeft`, `BracketRight` |

Menu navigation and text fields keep their fixed keys.
