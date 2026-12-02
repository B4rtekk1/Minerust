# Minerust documentation

## 📚 Documentation Structure

This project includes comprehensive documentation across multiple files. Here's your guide to navigate them:

## Current implementation snapshot

- The renderer stores detailed near and merged far terrain geometry; GPU culling selects
  far geometry from 160 blocks. The generated 2×2×2 terrain mesh is stored but not drawn
  until subchunk LOD boundaries are stitched.
- Multiplayer currently supports TCP only. The dedicated server is an early relay/state
  foundation, not a fully authoritative world simulation.
- `src/utils/` contains settings/GPU-memory prototypes, but its module root is empty, so
  these files are not wired into the runtime. Some module guides label older sketches.

## 🎯 Start Here

1. **[README.md](../README.md)** ⭐ *Main Project Overview*
   - High-level project description
   - Key features and capabilities
   - Performance highlights
   - Getting started instructions

2. **[folder-structure.md](folder-structure.md)** ⭐ *Complete Folder Guide*
   - Overview of all directories
   - What each folder contains
   - Architecture overview
   - Key dependencies

3. **[development.md](development.md)** - Development Reference
   - Build instructions
   - Code organization principles
   - Core systems explanation
   - Debugging and optimization tips

4. **[architecture.md](architecture.md)** - Frame Architecture
   - World data units and streaming
   - Meshing and GPU geometry arenas
   - Every render/compute pass, in order

5. **[profiling.md](profiling.md)** - Profiling & Benchmarks
   - Built-in benchmark and environment switches
   - Graphics settings and their cost
   - Nsight Graphics GPU Trace recipe

## 📁 Module Documentation

Selected modules have README guides; consult the Rust source for exact current APIs.

### Core Modules

- **[src/README.md](../src/README.md)** - Source code organization
- **[src/app/README.md](../src/app/README.md)** - Application logic & main loop
- **[src/core/README.md](../src/core/README.md)** - World data structures
- **[src/render/README.md](../src/render/README.md)** - GPU rendering pipeline
- **[src/world/README.md](../src/world/README.md)** - Procedural generation
- **[src/player/README.md](../src/player/README.md)** - Camera & movement
- **[src/multiplayer/README.md](../src/multiplayer/README.md)** - Networking

### Supporting Modules

- **[src/ui/README.md](../src/ui/README.md)** - User interface system
- **[src/utils/README.md](../src/utils/README.md)** - Placeholder module status
- **[assets/README.md](../assets/README.md)** - Game assets guide

## 🗂️ Documentation Map

```
minerust/
├── README.md                          ← Project overview
├── docs/
│   ├── README.md                      ← This file (documentation map)
│   ├── architecture.md                ← Frame graph and data flow
│   ├── profiling.md                   ← Benchmarks, GPU timings, Nsight
│   ├── development.md                 ← Development reference
│   └── folder-structure.md            ← Complete folder guide
├── .github/CONTRIBUTING.md            ← How to contribute
│
├── src/README.md                      ← Source code overview
│   ├── app/README.md                  ← Application module
│   ├── core/README.md                 ← Core systems
│   ├── render/README.md               ← Rendering pipeline
│   ├── world/README.md                ← World generation
│   ├── player/README.md               ← Player system
│   ├── multiplayer/README.md          ← Networking
│   ├── ui/README.md                   ← UI system
│   └── utils/README.md                ← Utilities
│
└── assets/README.md                   ← Assets guide
```

## 🔍 Quick Reference by Topic

### If You Want to Understand...

**How the game starts and runs:**
→ Read [src/app/README.md](../src/app/README.md)

**How blocks and chunks work:**
→ Read [src/core/README.md](../src/core/README.md)

**How rendering works:**
→ Read [src/render/README.md](../src/render/README.md)

**How the world is generated:**
→ Read [src/world/README.md](../src/world/README.md)

**How the player moves and sees:**
→ Read [src/player/README.md](../src/player/README.md)

**How multiplayer works:**
→ Read [src/multiplayer/README.md](../src/multiplayer/README.md)

**How UI and menus work:**
→ Read [src/ui/README.md](../src/ui/README.md)

**Current utility-module status:**
→ Read [src/utils/README.md](../src/utils/README.md)

**All assets and resources:**
→ Read [assets/README.md](../assets/README.md)

**Building and development:**
→ Read [development.md](development.md)

**Complete overview:**
→ Read [folder-structure.md](folder-structure.md)

## 📊 Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│              Minerust Game Engine                   │
├─────────────────────────────────────────────────────┤
│                                                     │
│  ┌─────────────────────────────────────────┐       │
│  │         Application Layer (app/)        │       │
│  │  • Main game loop                       │       │
│  │  • Input handling                       │       │
│  │  • Window management                    │       │
│  └──────────────────┬──────────────────────┘       │
│                     │                              │
│  ┌──────────────────▼──────────────────────┐       │
│  │       Game Systems Integration          │       │
│  │                                         │       │
│  ├─────────────────────────────────────┬──┤       │
│  │                                     │  │       │
│  ▼                                     ▼  ▼       │
│ ┌──────────────┐  ┌──────────────┐  ┌────────┐  │
│ │  Rendering  │  │  World Mgmt  │  │ Player │  │
│ │   (render/) │  │  (world/)    │  │(player/)│  │
│ └──────┬───────┘  └──────┬───────┘  └─────┬──┘  │
│        │                 │               │      │
│  ┌─────▼─────────────────▼───────────────▼──┐  │
│  │       Core Data Structures (core/)       │  │
│  │  • Block types                           │  │
│  │  • Chunks                                │  │
│  │  • Biomes                                │  │
│  └──────────────────────────────────────────┘  │
│                                                  │
│  ┌──────────────────────────────────────────┐   │
│  │    Multiplayer Layer (multiplayer/)      │   │
│  │  • Network protocol                      │   │
│  │  • Client/Server communication           │   │
│  └──────────────────────────────────────────┘   │
│                                                  │
│  ┌──────────────────────────────────────────┐   │
│  │     UI (ui/)                              │   │
│  │  • Menus & HUD                           │   │
│  └──────────────────────────────────────────┘   │
│                                                  │
└─────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────┐
│            External Dependencies                   │
├─────────────────────────────────────────────────────┤
│  wgpu (GPU) │ winit (window) │ tokio (networking) │ │
│  glam       │ glyphon        │ fastnoise-lite     │ │
└─────────────────────────────────────────────────────┘
```

## 🚀 Getting Started

1. **First Time?** Start with [README.md](../README.md)
2. **Want to build?** See [development.md](development.md)
3. **Understanding structure?** Read [folder-structure.md](folder-structure.md)
4. **Specific module?** Find it in the [documentation map above](#-documentation-map)

## 📖 Reading Recommendations

**By Experience Level:**

### Beginners
1. [README.md](../README.md) - Overview
2. [folder-structure.md](folder-structure.md) - Project organization
3. [src/README.md](../src/README.md) - Source organization
4. Choose a module of interest

### Intermediate
1. [development.md](development.md) - Development setup
2. [src/app/README.md](../src/app/README.md) - Main loop
3. [src/core/README.md](../src/core/README.md) - Data structures
4. [src/render/README.md](../src/render/README.md) - Rendering

### Advanced
1. All module READMEs
2. [development.md](development.md) - Optimization & debugging
3. Source code itself (read the implementations)
4. Performance profiling & benchmarking

## 💡 Key Concepts

### Core Concepts
- **Block** - Single voxel unit (16×16×16 per chunk)
- **Chunk** - 16×16×256 block column
- **SubChunk** - 16×16×16 block section (part of chunk)
- **Biome** - Region with specific generation rules

### Technical Concepts
- **GPU-Driven Rendering** - GPU handles culling and draw commands
- **Frustum Culling** - Skip rendering chunks outside view
- **Mesh Arenas** - Growable packed-quad buffers with indirect draw metadata
- **Async Generation** - Chunks generated on background threads
- **TCP Protocol** - The only currently supported multiplayer transport

### Architecture Patterns
- **Module Separation** - Clear responsibility boundaries
- **Dependency Inversion** - Low coupling between systems
- **Resource Pooling** - Reuse allocations efficiently
- **Lazy Loading** - Load resources only when needed

## 🔧 Common Tasks

### I want to...

**Modify game graphics/rendering**
→ [src/render/README.md](../src/render/README.md)

**Change world generation**
→ [src/world/README.md](../src/world/README.md)

**Adjust player movement/controls**
→ [src/player/README.md](../src/player/README.md)

**Add new UI elements**
→ [src/ui/README.md](../src/ui/README.md)

**Inspect graphics/UI options**
→ [src/app/README.md](../src/app/README.md) and [src/ui/README.md](../src/ui/README.md)

**Debug a problem**
→ [development.md](development.md)

**Add multiplayer feature**
→ [src/multiplayer/README.md](../src/multiplayer/README.md)

**Optimize performance**
→ [development.md](development.md) - Performance section

## 📚 External Resources

**Rust:**
- [The Rust Book](https://doc.rust-lang.org/book/)
- [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)

**Graphics:**
- [wgpu documentation](https://docs.rs/wgpu/)
- [Learn WGSL](https://learn.wgpu.rs/)

**Game Development:**
- [Minecraft Wiki](https://minecraft.fandom.com/)
- [Game Engine Architecture](https://gameenginebook.com/)

**Networking:**
- [Tokio TCP stream](https://docs.rs/tokio/latest/tokio/net/struct.TcpStream.html)
- [Game Network Programming](https://gafferongames.com/)

## 📞 Support

For module overviews, see the linked README files. Some detailed sections are historical
design notes rather than verified API references; consult the Rust source for exact types,
data flow, and behavior.

## 📝 Documentation Maintenance

All documentation files in this project follow these principles:
1. **Clear Structure** - Easy to scan and navigate
2. **Code Examples** - Practical usage patterns
3. **Diagrams** - Visual system relationships
4. **Module Focus** - Each file covers its scope
5. **Cross-References** - Links to related docs

---

**Documentation Last Updated:** 2026-11-26
**Status:** Active Development

For the latest updates, check the main [README.md](../README.md).

