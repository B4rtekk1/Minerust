<div align="center">

# Minerust

**A voxel sandbox with a GPU-driven, ray-traced renderer, written in Rust.**

[![CI](https://github.com/B4rtekk1/Minerust/actions/workflows/ci.yml/badge.svg)](https://github.com/B4rtekk1/Minerust/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/B4rtekk1/Minerust?include_prereleases&sort=semver)](https://github.com/B4rtekk1/Minerust/releases)
[![Rust 2024](https://img.shields.io/badge/rust-2024_edition-CE422B?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![wgpu](https://img.shields.io/badge/wgpu-30-4C8CBF)](https://wgpu.rs/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img src="docs/images/media/flythrough.gif" alt="Flying over a cherry-blossom archipelago with ray-traced water reflections" width="100%">

[**Download**](https://github.com/B4rtekk1/Minerust/releases) ·
[Features](#features) ·
[Getting started](#getting-started) ·
[Controls](#controls) ·
[Documentation](#documentation) ·
[Contributing](#contributing)

</div>

Minerust renders large procedural voxel worlds with GPU-side culling and
indirect drawing, ray-traces sun shadows, reflections and bounce light
through a voxel grid, and streams terrain in on background threads. On top
of the engine sits a playable sandbox: mining and building, an inventory
with tools and durability, dropped items, flowing water, saves and early
TCP multiplayer.

> [!NOTE]
> Minerust is experimental and under active development. Save formats,
> rendering internals and gameplay can change between versions.

## Highlights

| | |
|---|---|
| **Ray-traced lighting** | Sun shadows, reflections, one-bounce global illumination and god rays, traced through a voxel grid with a brick distance field. |
| **GPU-driven terrain** | Frustum and Hi-Z occlusion culling run in compute shaders and write indirect draw lists. The CPU never touches individual chunks at draw time. |
| **23 biomes** | Deterministic, seed-based worlds: volcanoes, painted mesas, alpine ranges, cherry groves, islands, caves, rivers and more. |
| **Streaming** | Multi-threaded, distance-prioritised generation and meshing up to a 32-chunk render distance. |
| **A real sandbox** | Mining, building, stairs and slabs, inventory, tools with durability, saves and TCP multiplayer. |

## Gallery

<div align="center">

<img src="docs/images/screenshots/lake-volcano.png" alt="A bay with a glowing volcano on the horizon" width="49%">
<img src="docs/images/screenshots/painted-cliffs.png" alt="Painted cliffs above the ocean" width="49%">
<img src="docs/images/screenshots/lake-coast.jpg" alt="A turquoise lake below desert terraces and cherry groves" width="49%">
<img src="docs/images/screenshots/cherry-islands.jpg" alt="Cherry-blossom islets scattered across the sea" width="49%">
<img src="docs/images/screenshots/sunset-god-rays.jpg" alt="Sunlight scattering through haze over desert hills" width="49%">
<img src="docs/images/screenshots/moonlit-water.jpg" alt="Moon and stars over reflective water at dusk" width="49%">

<sub>All captured in-game on an RTX 3050 Laptop GPU. A higher-quality
<a href="docs/images/media/flythrough.mp4">MP4 of the fly-over</a> is in the repository.</sub>

</div>

## Quick start

```bash
git clone https://github.com/B4rtekk1/Minerust.git
cd Minerust
cargo run --release
```

Or grab a prebuilt Windows or Linux build from the
[releases page](https://github.com/B4rtekk1/Minerust/releases), unpack it and
run `minerust`. Details, dependencies and the dedicated server are in
[Getting started](#getting-started).

## How a frame is built

```mermaid
flowchart LR
    A[Seed] --> B[Chunk generation<br/>background threads]
    B --> C[Greedy / quad meshing]
    C --> D[(GPU arenas<br/>12-byte packed quads)]
    D --> E[Compute culling<br/>frustum + Hi-Z]
    E --> F[Indirect draws<br/>+ depth prepass]
    F --> G[Voxel ray tracing<br/>shadows, GI, reflections]
    G --> H[Water, god rays,<br/>TAA, bloom]
    H --> I[HDR composite]
```

The full pass-by-pass breakdown is in [docs/architecture.md](docs/architecture.md).

## Features

### Rendering

- **GPU-driven terrain:** compute culling (frustum + Hi-Z occlusion) writes
  indirect draw lists per subchunk and face direction, drawn with
  `multi_draw_indirect_count` where supported.
- **Vertex pulling** from 12-byte packed quads stored in shared, growable
  GPU arenas with free-list allocation and compaction.
- **Ray-traced lighting** through a voxel occupancy grid with a brick
  distance field: per-pixel sun shadows, reflections, one-bounce global
  illumination, stained-glass tinted sunlight and god rays.
- **PBR terrain materials** (normal, roughness and metallic maps).
- **Water** with reflections, refraction, Fresnel, foam and underwater fog.
- Depth prepass, procedural sky with a day/night cycle, sun and moon,
  configurable anti-aliasing (TAA, MSAA 4×/2×, off), HDR composite with
  tonemapping.
- Far terrain switches to greedily merged meshes beyond 160 blocks.

### World

- Deterministic, seed-based generation: 23 biomes (plains, forests, taiga,
  jungle, savanna, desert, badlands, mountains, snowy peaks, volcanoes,
  swamps, mushroom fields, cherry groves, oceans, rivers, lakes, islands and
  more), caves, ores, trees and structures.
- Dramatic "Vista" terrain (generator version 3, the default for new worlds):
  sharp snow-capped alpine ranges, basalt volcanoes with glowing lava craters,
  tall stratified red and painted-pink mesas cut by deep canyons, eroded hoodoo
  spires, wind-blown dunes, blossom-covered islands and wooded islets in lakes.
  Existing saves keep the generator version they were created with.
- 16 × 256 × 16 chunk columns split into 16³ subchunks; 32-chunk render
  distance.
- Multi-threaded, distance-prioritised chunk generation and meshing with
  versioned results, so stale meshes are never shown.
- Dynamic water simulation and sky light flood fill.

### Gameplay

- Mining with per-block break times, placement, drops and item pickup.
- Stairs plus horizontal and vertical slabs with shape-aware collision and
  placement-aware orientation, including the exact spot clicked on a block.
- 27-slot inventory plus 9-slot hotbar, stacking, shift-click moves.
- Item registry with blocks, tools (durability), food and materials.
- Compact binary saves (`postcard`) that store only player-modified
  chunks; the rest is regenerated from the seed.
- Early TCP multiplayer: dedicated headless server, position/rotation and
  block-change sync, chat, remote player models with name tags.

## Getting started

### Download

Prebuilt Windows and Linux builds are attached to each
[release](https://github.com/B4rtekk1/Minerust/releases). Unpack the archive
and run `minerust` (keep the `assets` folder next to it).

### Build from source

You need Rust **1.85 or newer** (2024 edition) and a GPU supported by wgpu
(Vulkan, Direct3D 12 or Metal).

```bash
git clone https://github.com/B4rtekk1/Minerust.git
cd Minerust
cargo run --release
```

Use release mode: debug builds are far too slow for a voxel renderer.

<details>
<summary>Linux build dependencies</summary>

On Debian/Ubuntu:

```bash
sudo apt-get install pkg-config libx11-dev libxcursor-dev libxi-dev \
  libxrandr-dev libxinerama-dev libxkbcommon-dev libwayland-dev libasound2-dev
```

On NVIDIA with Wayland the game uses XWayland by default, because native
Wayland fullscreen fails on some hybrid laptops. Set `MINERUST_WAYLAND=1`
to force native Wayland.

</details>

### Android

[`android/`](android/README.md) builds an APK with a light renderer, a
shorter render distance and touch controls:

```sh
cd android && ./gradlew assembleRelease
```

### Dedicated server

```bash
cargo run --release -- --server               # port 25565
cargo run --release -- --server --port 12345
```

The server is headless. It currently relays and validates player state; it
is not yet an authoritative world simulation.

## Controls

| Input | Action |
|---|---|
| `W` `A` `S` `D` | Move |
| `Space` / `Left Shift` / `Left Ctrl` | Jump / sprint / sneak |
| Mouse | Look around |
| Left mouse | Mine the targeted block |
| Right mouse | Place the selected block (hold to keep placing) |
| `1`–`9`, mouse wheel | Select hotbar slot |
| `E` | Inventory |
| `Q` / `Ctrl` + `Q` | Drop one item / the whole stack |
| `Esc` | Close inventory, back to menu |
| `F5` / `F9` | Save / load world |
| `[` / `]` (hold) | Move the sun backwards / forwards |
| `F1` | Toggle HUD |
| `C` | Performance overlay |
| `F4` | Toggle Hi-Z occlusion culling |
| `F7` | Toggle ray-traced sun shadows |
| `F11` | Borderless fullscreen |

Graphics options (anti-aliasing, shadows, water quality) are in the menu and
saved to `graphics.cfg` in the platform config directory.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Data flow, streaming, meshing and every GPU pass in frame order |
| [docs/profiling.md](docs/profiling.md) | Built-in benchmark, debug switches, setting costs, Nsight GPU Trace |
| [docs/development.md](docs/development.md) | Development reference and common tasks |
| [docs/folder-structure.md](docs/folder-structure.md) | What every folder and module contains |
| [docs/README.md](docs/README.md) | Map of all documentation, including per-module guides in `src/*/README.md` |

<details>
<summary>Repository layout</summary>

```text
Minerust/
├── .github/       CI and release workflows, issue/PR templates, community files
├── assets/        Texture atlas, item data, fonts, menu art
├── docs/          Project documentation
├── examples/      mesh_bench, world_map, cave_slice, find_volcano
├── src/
│   ├── app/       Event loop, initialisation, input, per-frame update and render
│   ├── core/      Blocks, items, biomes, chunks
│   ├── render/    GPU arenas, culling, meshing, shadow grid, textures
│   ├── shaders/   WGSL shaders
│   ├── world/     Generation, streaming, lighting, fluids
│   ├── player/    Camera, physics, inventory
│   ├── multiplayer/  TCP protocol, client and server
│   └── ui/        Menus, HUD, inventory UI
├── tests/         Integration tests (GPU tests are opt-in)
└── tools/         Asset generation scripts
```

</details>

## Roadmap

- [x] GPU-driven terrain with Hi-Z occlusion culling
- [x] Ray-traced shadows, reflections and one-bounce GI
- [x] Temporal anti-aliasing
- [x] Saves and early TCP multiplayer
- [ ] Half-resolution, temporally accumulated GI and reflections
- [ ] LOD stitching so the 2×2×2 far mesh can be drawn
- [ ] Crafting and furnace processing
- [ ] Mob spawning and AI
- [ ] Authoritative multiplayer world state

Ideas and bug reports are welcome in
[issues](https://github.com/B4rtekk1/Minerust/issues).

## Contributing

Contributions are welcome. Please read the
[contributing guide](.github/CONTRIBUTING.md) first and follow the
[code of conduct](.github/CODE_OF_CONDUCT.md). Before opening a pull request:

```bash
cargo fmt
cargo clippy --all-targets
cargo test
```

Report security issues privately as described in the
[security policy](.github/SECURITY.md).

## License

Minerust is released under the [MIT License](LICENSE).
