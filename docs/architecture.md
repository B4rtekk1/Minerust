# Architecture

This page describes how a frame is produced: how terrain gets from the
generator to the screen, and which GPU passes run in which order. For where
the code lives, see [folder-structure.md](folder-structure.md).

## World data

| Unit | Size | Notes |
|---|---|---|
| Chunk column | 16 × 256 × 16 blocks | Unit of generation, streaming and unloading |
| Subchunk | 16 × 16 × 16 blocks | Unit of meshing, culling and drawing (16 per column) |
| Render distance | 32 chunks | `RENDER_DISTANCE` in `src/constants.rs` |
| Generation distance | 34 chunks | Prefetch ring beyond the render distance |
| Unload distance | 37 chunks | Columns further away are evicted |

## Data flow

```mermaid
flowchart TD
    P[Player / camera] --> L[ChunkLoader<br/>distance-priority queue]
    L -->|worker threads| G[Terrain generator]
    G --> W[(World<br/>chunk columns)]
    W -->|dirty subchunks| M[MeshLoader<br/>worker threads]
    M -->|PackedQuad streams<br/>near / far / water| A[Shared GPU arenas]
    W -->|occupancy bits| S[Shadow voxel grid<br/>+ distance field]
    A --> C[Compute culling<br/>frustum + Hi-Z]
    C --> D[Indirect draw lists]
    D --> R[Render passes]
    S --> R
```

### Chunk streaming

`ChunkLoader` (`src/world/loader.rs`) keeps a priority heap of missing
columns ordered by distance to the player and feeds a pool of generator
threads. Finished columns are committed to `World` a few per frame
(`MAX_CHUNK_COMMITS_PER_FRAME`) so a burst of completed work never stalls a
frame.

### Meshing

Inserting a column marks its subchunks, and those of its eight neighbours,
dirty. A subchunk is only sent to a mesh worker once all eight neighbouring
columns are loaded, because the mesher snapshots a padded block and light
region that reaches into every neighbour; meshing earlier would bake wrong
boundary faces and sky light and need redoing.

Each subchunk carries a mesh version. A worker result is accepted only if
the version still matches, so a mesh built from stale data never replaces a
newer one.

Workers produce several quad streams per subchunk: detailed near terrain, a
greedily merged far variant (selected beyond 160 blocks), a 2×2×2 LOD
variant (selected beyond 320 blocks), and water.

### GPU geometry

Terrain and water quads live in large shared, growable arenas
(`src/render/indirect.rs`) with free-list sub-allocation and compaction,
instead of one buffer per subchunk. Quads are packed into 12 bytes and
expanded in the vertex shader (vertex pulling).

## Frame passes

All passes are recorded into one command encoder in `State::render`
(`src/app/render.rs`):

| # | Pass | Kind | Purpose |
|---|---|---|---|
| 1 | Shadow grid / distance field | compute | Streams changed columns into the voxel occupancy window and rebuilds the brick distance field |
| 2 | Culling | compute | Frustum + Hi-Z (previous frame) test per subchunk and face direction; writes indirect draw lists, sorted front to back |
| 3 | Terrain depth prepass | render | Depth only, so shading later runs with an `Equal` test and no overdraw |
| 4 | Depth resolve | compute | MSAA depth → single-sample depth and the Hi-Z seed |
| 5 | Hi-Z generation | compute | Depth pyramid used by next frame's culling |
| 6 | Shadow mask | compute | Traces one sun ray per visible pixel through the voxel grid (trace, refine, rays) |
| 6b | GI | compute | Half-resolution one-bounce GI: 1 ray per sample for half of the samples per frame (checkerboard), hits lit through a jittered sun probe, temporal accumulation (reprojected, up to 16 samples) and three edge-aware à-trous passes (`src/shaders/gi.wgsl`) |
| 7 | Opaque | render | Terrain shading (PBR, ray-marched reflections, upsampled GI), dropped items and remote players, sky, sun/moon |
| 8 | God rays + denoise | compute | Quarter-resolution ray-marched light shafts |
| 9 | Transparent | render | Water (reflection, refraction, foam) and the targeted-block outline; resolves MSAA |
| 10 | Composite | render | Tonemapping, underwater grading, god-ray upsampling, vignette, menu blur |
| 11 | UI + text | render | Crosshair, hotbar, inventory, menus, glyphon text |

When the adapter supports `MULTI_DRAW_INDIRECT_COUNT`, the GPU also decides
how many draws run; otherwise unused draw slots are cleared to empty draws.

### Voxel ray tracing

Sun shadows, reflections, GI bounces and water reflections all trace rays
through the same occupancy grid (`src/render/shadow_grid.rs`): one bit per
block for a 16 × 16 chunk window around the player, plus a brick (4 × 4 × 4)
distance field that lets rays skip empty space. Water and shadow rays continue
from their exact near-grid exit point into the 64 × 64 chunk far height field.
Its per-chunk and per-tile height leaps cover the whole render distance without
a sparse-list search; water additionally reads per-column top/wall materials,
so off-screen and distant terrain remains visible in reflections. Far hits are
height-field approximations (no caves or overhangs), while near hits remain
exact. Ray cost grows with the number of bricks and blocks visited, so it is
the main lever for GPU time; see [profiling.md](profiling.md) for measurement.
