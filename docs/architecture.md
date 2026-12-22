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
boundary faces, sky light and colored block light and need redoing.

Sky light and RGB block light are solved over that region. Emissive block
properties provide a level and an RGB tint; light spreads through open cells,
loses strength with distance, and is baked per face corner into packed geometry
for smooth, colored terrain shading.

Each subchunk carries a mesh version. A worker result is accepted only if
the version still matches, so a mesh built from stale data never replaces a
newer one.

Workers produce several quad streams per subchunk: detailed near terrain, a
greedily merged far variant (selected beyond 160 blocks), a 2×2×2 LOD
variant (selected beyond 320 blocks), and water.

### GPU geometry

Terrain and water quads live in large shared, growable arenas
(`src/render/indirect.rs`) with free-list sub-allocation and compaction,
instead of one buffer per subchunk. Quads are packed into 16 bytes and
expanded in the vertex shader (vertex pulling). The terrain arena starts at
the size the render distance needs (512 MB at 32 chunks, about 6,000 quads
per column), so it is reserved while the game loads: growing it mid-play
copies the whole arena on the GPU, and the background allocation holds
wgpu's memory-allocator lock, stalling every `write_buffer` on the main
thread for 6–16 ms.

## Frame passes

All passes are recorded into one command encoder in `State::render`
(`src/app/render.rs`):

| # | Pass | Kind | Purpose |
|---|---|---|---|
| 1 | Shadow grid / distance field | compute | Streams changed columns into the voxel occupancy window and rebuilds the brick distance field |
| 2 | Culling | compute | Frustum + Hi-Z (previous frame) test per subchunk and face direction; writes indirect draw lists, sorted front to back |
| 3 | Terrain depth prepass | render | Depth plus a prepass code (R16Uint: the exact face normal in bits 0..3, the atlas layer above), so shading later runs with an `Equal` test and no overdraw, the shadow mask and GI never have to guess normals from depth, and GI and reflections know each sample's material |
| 4 | Depth resolve | compute | MSAA depth → single-sample nearest depth with that sample's prepass code (Rg32Float) and the Hi-Z seed |
| 5 | Hi-Z generation | compute | Depth pyramid used by next frame's culling |
| 6 | Shadow mask | compute | Traces one sun ray per visible pixel through the voxel grid (trace, refine, rays). Without TAA shadow edges get four more rays per pixel; with TAA its jitter does the same job |
| 6b | GI | compute | Half-resolution voxel GI: checkerboard ray tracing plus emitter light by ReSTIR DI (per-sample reservoirs from RIS candidates over the light-emitting blocks of the 3×3×3 surrounding subchunks with visibility reuse, temporal reuse and two spatial reuse passes, one shadow ray to shade), material/depth-validated temporal accumulation with variance clipping, three variance-guided à-trous passes and a dynamic world-space irradiance cache (`src/shaders/gi.wgsl`). Near the camera the traced emitter light replaces the flood-filled vertex block light. Irradiance-cache cells (2 blocks apart) also store the plane of the surface they were filled from, and lookups skip cells whose surface faces away or lies behind a solid block, so light does not leak through the walls of narrow corridors; traced hits take their sky ambient from the cover above them (column heights), so sealed caves get no daylight ambient. The same passes also trace the terrain's environment reflections (`reflect_trace`, `reflect_temporal`): one voxel ray per half-resolution sample within 80 blocks, around the face's mirror direction jittered within the material's average roughness lobe, accumulated over frames with plane-validated reprojection. Tracing them in the terrain fragment shader cost about 1.5 ms at 1080p, mostly through the tracer's register use slowing every terrain fragment |
| 7 | Opaque | render | Terrain shading (PBR, upsampled GI and traced reflections, sky reflections per pixel with the mapped normal; no ray tracing of its own), dropped items and remote players, sky, sun/moon |
| 8 | Sun map + god rays + temporal + denoise | compute | Ray-marched volumetric light shafts at half (default), quarter or full resolution (`god_rays.wgsl`, `src/app/god_rays.rs`, `[graphics] god_rays`). A 512² sun-space occluder map (an orthographic shadow map seen from the sun, 0.375 blocks per texel, snapped to world space) is first built from the shadow grid: one ray per texel falls from above the highest caster through a chunk / 4×4 tile / column DDA to the first caster. 20 jittered steps per texel then read it with 2×2 PCF instead of tracing the grid. Lit air with something above it within 24 blocks (column height of the grid: roof, canopy, cave ceiling) is "covered" and dusty and scatters with a two-lobe Henyey-Greenstein phase, so beams through windows and leaves stand out; open lit air only scatters through a narrow forward lobe (golden crepuscular rays towards a low sun, no flat veil at noon), since terrain already applies aerial perspective. The output is relative to the sun irradiance the terrain uses; the composite tints it. Animated IGN jitter, a temporal pass reprojecting the history through the march distance with variance clipping, then a 3×3 depth-aware blur. The temporal pass alternates between two accumulation textures, so nothing is copied |
| 9 | Transparent | render | Static water (reflection and refraction) and the targeted-block outline; resolves MSAA |
| 9b | TAA | compute | With `anti_aliasing = "taa"` the scene is drawn with a Halton sub-pixel jitter; the resolve reprojects the history with dilated depth, samples it with Catmull-Rom, rejects it by stored distance and YCoCg variance clipping, and blends on reversibly tonemapped colour (`src/shaders/taa.wgsl`, `src/app/post.rs`). A static pixel keeps about 20 frames of history (blend 0.05), longer than the 16-phase jitter cycle, so sub-pixel detail such as leaves does not pulse with it. The light shafts are upsampled and added to the HDR scene in this pass (`god_rays_apply.wgsl`), so their depth-aware upsampling is averaged across the jitter too |
| 9c | Bloom + auto exposure | render + compute | Physically based bloom mip chain (13-tap downsample with Karis average, tent upsample) and a log-luminance histogram with percentile averaging and eye-like adaptation (`bloom.wgsl`, `exposure.wgsl`) |
| 10 | Composite | render | Exposure, bloom, ACES tonemapping, post-TAA sharpening, underwater grading, god-ray upsampling (only without TAA, `GOD_RAYS_IN_TAA` override), vignette, menu blur |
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
exact. The general-direction `trace_voxel` used by GI and terrain reflections
now checks the brick occupancy flag before voxel occupancy: empty 4³ bricks
are skipped with a brick-boundary DDA, while occupied or unknown bricks retain
exact voxel traversal. It deliberately ignores the distance stored in the SDF,
whose larger leaps are only guaranteed for climbing rays. Water and sun rays
continue to use that directional distance. Compare release-build GPU timings
with the benchmark procedure in [profiling.md](profiling.md); shader-level
brick and occupancy visit counts still need GPU instrumentation before
claiming a measured speedup.

### Global illumination

GI hit shading reconstructs repeating face UVs from the voxel hit position,
samples the actual albedo and PBR atlas layers, and chooses mip level from the
ray footprint. The 224-layer texture array stores 56 albedo layers followed by
PBR, emissive, and material-detail layers. LabPBR `_s` maps provide perceptual
smoothness, metal classification, porosity/subsurface, and emissive strength;
alpha 255 is treated as the no-emission sentinel. `_n` maps provide tangent
normals, AO and height. Material AO darkens indirect light and reflections
(not the ray-traced sun); height drives parallax occlusion mapping in
`fs_opaque` (up to 24 steps, 0.25-block depth, fading out with the material
LOD, skipped for cut-out layers whose alpha test runs on the flat UV). Material emission
is sampled per texel by terrain shading, reflections, and GI, while block RGB
emission supplies the fallback when no emissive map is present; its strength is
masked by albedo brightness so only luminous-looking texels emit. LabPBR alpha
255 leaves that block-emission fallback intact. Porosity raises roughness
slightly and subsurface strength adds a back-lit diffuse term.
Temporal history stores the face plane, depth, material layer, luminance variance
and confidence.
Reprojection rejects material/depth mismatches and clips history to the
current same-surface neighborhood; the spatial filter uses variance to avoid
blurring high-contrast color bleeding.

A snapped, camera-following `48 × 24 × 48` irradiance grid stores RGB,
confidence and the surface direction at a two-block cell spacing. Visible
surfaces refresh cells from filtered GI, with a direct-light seed while GI
converges; off-screen cells retain their world-space values with decaying
confidence. Traced hits query this cache for a damped second bounce, and the
cache carries that contribution forward for further approximate bounces.
Terrain can use confident cache values when screen-space GI has no matching
sample, extending indirect lighting slightly beyond the direct ray range.

### Texture materials

The texture array is arranged in four 56-layer groups: albedo, PBR (tangent
normal XY, roughness, metallic), emissive (linear RGB color and strength), and
material detail (porosity, subsurface strength, AO, height). The Minecraft texture loader
matches each albedo tile with its `_n.png` and `_s.png` maps before generating
mip levels. LabPBR smoothness is converted to squared roughness; the green
channel's metal values (230–255) map to metallic, and blue values encode either
porosity (0–64) or subsurface (65–255). Alpha 255 means no emission; other alpha
values encode emission strength. Non-emissive resource packs continue to use
block-defined light emission and albedo-derived PBR fallbacks.
