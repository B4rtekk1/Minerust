// Volumetric light shafts ("god rays"): single scattering of sun (or moon)
// light in the air, ray-marched against the voxel shadow grid.
//
// Runs at full, half or quarter resolution (`GodRaysResolution`). A
// sun-space occluder map is first built from the voxel shadow grid
// (`sun_map_main`); every texel then marches its view ray up to the scene
// depth and reads that map at each sample to decide whether the air there
// is lit. Lit air in-scatters sunlight with a forward-peaked (Mie-like) phase
// function plus an isotropic part, so shafts read from the side as well as
// towards the sun. Lit air under cover (a roof, leaves, a cave ceiling) is
// dusty, so beams through windows and canopies stand out as in path traced
// renderers; open, uniformly lit air only gets a faint haze so it does not
// wash out the image (terrain fog already does aerial perspective).
// `temporal` and `denoise` below accumulate and filter the jittered result;
// the composite pass upsamples it, tints it with the light colour and adds it.

struct Uniforms {
    view_proj:      mat4x4<f32>,
    inv_view_proj:  mat4x4<f32>,
    camera_pos:     vec3<f32>,
    time:           f32,
    sun_position:   vec3<f32>,
    is_underwater:  f32,
    screen_size:    vec2<f32>,
    water_level:    f32,
    _pad_water:     f32,
    moon_position:  vec3<f32>,
    _pad1_moon:     f32,
    moon_intensity: f32,
    wind_dir_x:     f32,
    wind_dir_z:     f32,
    wind_speed:     f32,
    rain_factor:    f32,
    sky_visibility: f32,
    menu_blur:      f32,
    _pad_uniforms:  f32,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

// Full-resolution, single-sampled scene depth.
@group(0) @binding(1)
var scene_depth: texture_2d<f32>;

@group(0) @binding(2)
var<storage, read> shadow_bits: array<u32>;

struct ShadowGrid {
    params: vec4<f32>,
    slots: array<vec4<i32>, 256>,
};

@group(0) @binding(3)
var<storage, read> shadow_grid: ShadowGrid;

@group(0) @binding(4)
var god_rays_out: texture_storage_2d<rgba16float, write>;

// `denoise` pass: raw march result in, filtered shafts out.
@group(0) @binding(5)
var rays_in: texture_2d<f32>;

@group(0) @binding(6)
var rays_out: texture_storage_2d<rgba16float, write>;

// `temporal` pass: last frame's accumulation in, this frame's out.
@group(0) @binding(7)
var history_in: texture_2d<f32>;

@group(0) @binding(8)
var accum_out: texture_storage_2d<rgba16float, write>;

struct TemporalParams {
    prev_view_proj:   mat4x4<f32>,
    prev_camera_pos:  vec3<f32>,
    history_valid:    f32,
    frame:            f32,
    _pad0:            f32,
    _pad1:            f32,
    _pad2:            f32,
};

@group(0) @binding(9)
var<uniform> temporal_params: TemporalParams;

// Sun-space occluder map (`sun_map` pass): per texel the light-space depth
// of the first shadow caster a ray from the light meets. Written by
// `sun_map_main`, read by the march.
@group(0) @binding(10)
var sun_map_out: texture_storage_2d<r32float, write>;

@group(0) @binding(11)
var sun_map: texture_2d<f32>;

/// Share of the reprojected history kept per frame (about 12 frames).
const HISTORY_WEIGHT: f32 = 0.92;
/// History is clipped to the current 3×3 mean ± this many deviations.
const HISTORY_CLIP_SIGMA: f32 = 1.5;
/// History taps whose distance differs more than this (relative) from the
/// reprojected point belong to another surface.
const HISTORY_DISTANCE_TOLERANCE: f32 = 0.12;

// Same depth weighting as the composite upsample.
const DENOISE_DEPTH_EXP2_SCALE: f32 = 34.617359;

// Jittered steps per texel and frame; `temporal` averages ~12 frames. The
// occluder map makes a step a handful of texel reads, so the march can
// afford enough of them for crisp beams.
const MARCH_STEPS: i32 = 20;
const MARCH_DISTANCE: f32 = 96.0;

// ── Sun-space occluder map ────────────────────────────────────────────────
// An orthographic "shadow map" seen from the light, built every frame from
// the voxel shadow grid instead of rasterised geometry: one ray per texel
// falls from above the highest caster along the light direction and stops
// at the first shadow-casting cell. Air at light-space depth `d` is lit
// when it lies above that hit. The march then decides visibility with four
// texel reads (bilinear PCF, soft sub-block beam edges) instead of tracing
// a ray through the grid at every sample.
// Shared with `GodRays::SUN_MAP_SIZE` in god_rays.rs.
const SUN_MAP_SIZE: u32 = 512u;
/// Half the side of the map in blocks; covers the whole march.
const SUN_MAP_HALF_EXTENT: f32 = 96.0;
const SUN_MAP_TEXEL: f32 = 2.0 * SUN_MAP_HALF_EXTENT / f32(SUN_MAP_SIZE);
/// Stored where the light ray meets nothing: every depth is lit.
const SUN_MAP_NO_HIT: f32 = -1e30;
/// Depth bias (blocks) of the visibility test.
const SUN_MAP_BIAS: f32 = 0.03;
/// Horizontal half extent of the loaded near grid (16 chunks).
const GRID_HALF_EXTENT: f32 = 128.0;
const MAP_TILE_STEPS: i32 = 128;

// Near grid layout (mirrors the `@shadow-trace` block of terrain.wgsl).
const MAP_SLOT_WORDS: u32 = 2320u;
const MAP_BIT_WORDS: u32 = 2048u;
const MAP_COLUMNS: u32 = 256u;

// Scattering coefficient of the air (per block). Lit air with something
// above it (a roof, a canopy, a cave ceiling or overhang) is "covered" and
// dusty: a sunbeam through a window or a gap in the leaves is clearly
// visible, as in path traced renderers. Lit air open to the sky only gets a
// thin haze: open, uniformly lit air would add a veil that flattens the
// image, and the terrain's fog already does aerial perspective.
const OUTDOOR_DENSITY: f32 = 0.012;
const COVERED_DENSITY: f32 = 0.05;
// Covered air beyond this distance (blocks per e-fold) thins back to the
// outdoor haze: lit pockets under distant canopies would otherwise glow.
const COVERED_DISTANCE_FADE: f32 = 28.0;
// Open lit air only scatters through a narrow forward lobe: towards a low
// sun the shafts between trees and hills glow, elsewhere the open air stays
// clear (the terrain's aerial fog already hazes the distance; a broad lobe
// here laid a flat, washed-out veil over the whole image at noon).
const OPEN_AIR_SCATTER: f32 = 0.30;
const OPEN_AIR_G: f32 = 0.86;
// A cover (roof, canopy) higher than this above the sample stops counting.
const COVER_DISTANCE: f32 = 24.0;
// Outdoor haze thins with height above the sea (blocks per e-fold).
const HAZE_HEIGHT: f32 = 48.0;
// Extinction relative to scattering (albedo of the dust ~0.9).
const EXTINCTION_SCALE: f32 = 1.1;

// Phase function: a sharp forward Mie lobe, a broad one and a weak
// isotropic floor (two-lobe Henyey-Greenstein, as in film and path traced
// renderers). Looking towards the light the beams glow strongly; seen from
// the side they stay visible but quieter, so outdoor haze does not wash the
// whole image.
const MIE_G_SHARP: f32 = 0.82;
const MIE_G_BROAD: f32 = 0.35;
const MIE_SHARP_SHARE: f32 = 0.35;
// Upper limit of the phase (in units of the isotropic phase): a long path
// along a beam towards the sun must not outshine everything.
const PHASE_CAP: f32 = 9.0;
// Brightness of the in-scattered light (1.0 = physically based for the
// densities above; raised a little for the look).
const INTENSITY: f32 = 4.0;

// Faint sky-lit in-scattering in shadowed air outdoors.
const AMBIENT_SCATTER: f32 = 0.008;
// Dust right in front of the eye is not seen: standing inside a beam must
// not lay a uniform veil over the whole screen.
const NEAR_SHAFT_FADE_START: f32 = 0.75;
const NEAR_SHAFT_FADE_END: f32 = 3.5;
// Soft limit of the in-scattered light (relative to the irradiance):
// looking along a beam into the sun glows without blowing out to white.
const SHAFT_KNEE: f32 = 1.4;
// Open-air haze fades with distance into the terrain's aerial fog.
const OPEN_AIR_DISTANCE_FADE: f32 = 64.0;

/// Interleaved gradient noise, shifted every frame (Jimenez 2014): a
/// low-discrepancy pattern in space and time, which the temporal pass
/// averages out quickly.
fn temporal_noise(pixel: vec2<f32>, frame: f32) -> f32 {
    let p = pixel + 5.588238 * frame;
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn world_from_ndc(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let world_h = uniforms.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return world_h.xyz / select(world_h.w, 1e-5, abs(world_h.w) < 1e-5);
}

/// Distance of the nearest depth sample in the texel's footprint
/// (`MARCH_DISTANCE` for sky). `footprint` is 1, 2 or 4 depth pixels per
/// side; up to 2×2 corner taps are read. The nearest sample is found in depth
/// space and unprojected once.
fn footprint_distance(pixel: vec2<u32>, footprint: u32, depth_size: vec2<u32>) -> f32 {
    let last = depth_size - vec2<u32>(1u);
    let far = min(pixel + vec2<u32>(footprint - 1u), last);
    var depth = textureLoad(scene_depth, vec2<i32>(pixel), 0).r;
    if footprint > 1u {
        depth = min(depth, min(
            textureLoad(scene_depth, vec2<i32>(vec2<u32>(far.x, pixel.y)), 0).r,
            min(textureLoad(scene_depth, vec2<i32>(vec2<u32>(pixel.x, far.y)), 0).r,
                textureLoad(scene_depth, vec2<i32>(far), 0).r)));
    }
    if depth >= 0.9999 {
        return MARCH_DISTANCE;
    }
    let uv = (vec2<f32>(pixel) + vec2<f32>(0.5 * f32(footprint))) / vec2<f32>(depth_size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return min(length(world_from_ndc(ndc, depth) - uniforms.camera_pos), MARCH_DISTANCE);
}

fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) / (12.566371 * denom * sqrt(denom));
}

/// Strength of the light that casts shafts (0 when none), and whether it is
/// the moon. Mirrored by `god_rays` in composite.wgsl.
fn shaft_light(sun_dir: vec3<f32>) -> f32 {
    let use_moon = sun_dir.y <= 0.02;
    // Shafts read best with a low sun; at noon they are kept but subtler.
    let sun_strength = smoothstep(0.008, 0.10, sun_dir.y)
        * mix(1.0, 0.82, smoothstep(0.35, 0.9, sun_dir.y));
    let moon_strength = clamp(uniforms.moon_intensity, 0.0, 1.0) * 0.25;
    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    return select(sun_strength, moon_strength, use_moon) * (1.0 - 0.65 * rain);
}

/// Orthographic light-space frame of the occluder map: the light direction,
/// two axes across it, and the offset that snaps the map to its texel grid
/// in world space (camera moves then never make the map's beams crawl).
struct LightFrame {
    dir: vec3<f32>,
    right: vec3<f32>,
    up: vec3<f32>,
    offset: vec2<f32>,
};

fn light_direction() -> vec3<f32> {
    let sun_dir = normalize(uniforms.sun_position);
    return select(sun_dir, normalize(uniforms.moon_position), sun_dir.y <= 0.02);
}

fn light_frame() -> LightFrame {
    var frame: LightFrame;
    frame.dir = light_direction();
    let helper = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(frame.dir.z) > 0.9);
    frame.right = normalize(cross(helper, frame.dir));
    frame.up = cross(frame.dir, frame.right);
    let camera = vec2<f32>(dot(uniforms.camera_pos, frame.right), dot(uniforms.camera_pos, frame.up));
    frame.offset = floor(camera / SUN_MAP_TEXEL) * SUN_MAP_TEXEL - camera;
    return frame;
}

/// Shafts are traced at all: a light above the horizon and voxel data.
fn shafts_active() -> bool {
    return uniforms.is_underwater < 0.5 && uniforms.menu_blur < 0.999
        && (shadow_grid.params.x >= 0.5 || shadow_grid.params.w >= 0.5)
        && light_direction().y > 0.02;
}

/// Light-space depth (relative to the camera) where the ray falling from the
/// light through world point `base` (depth 0) meets the first shadow caster
/// of the near grid, or `SUN_MAP_NO_HIT`. A 3-level DDA over chunks, 4×4
/// block tiles and columns: a chunk or tile whose highest caster lies below
/// the ray's lowest point in it is crossed in one step, and the cells a ray crosses
/// in one column are a masked read of the column's occupancy words.
fn trace_light_down(base: vec3<f32>, light: vec3<f32>) -> f32 {
    let top = shadow_grid.params.z;
    let y_min = max(uniforms.camera_pos.y - MARCH_DISTANCE - 2.0, 0.0);
    if top <= y_min {
        return SUN_MAP_NO_HIT;
    }
    let d_start = (top + 0.01 - base.y) / light.y;
    let origin = base + light * d_start;
    let dir = -light;
    var t_max = (origin.y - y_min) / light.y;

    let moving = abs(dir.xz) > vec2<f32>(1e-5);
    let positive = dir.xz > vec2<f32>(0.0);
    let inv_dir = 1.0 / select(vec2<f32>(1.0), dir.xz, moving);

    // Clip to the loaded window around the camera.
    let box_min = uniforms.camera_pos.xz - vec2<f32>(GRID_HALF_EXTENT);
    let box_max = uniforms.camera_pos.xz + vec2<f32>(GRID_HALF_EXTENT);
    let t0 = (box_min - origin.xz) * inv_dir;
    let t1 = (box_max - origin.xz) * inv_dir;
    let inside = (origin.xz >= box_min) & (origin.xz <= box_max);
    let t_near = select(select(vec2<f32>(1e30), vec2<f32>(-1e30), inside), min(t0, t1), moving);
    let t_far = select(vec2<f32>(1e30), max(t0, t1), moving);
    var t = max(max(t_near.x, t_near.y), 0.0);
    t_max = min(t_max, min(t_far.x, t_far.y));
    if t >= t_max {
        return SUN_MAP_NO_HIT;
    }

    let tile_step = select(vec2<i32>(-1), vec2<i32>(1), positive);
    let tile_delta = select(vec2<f32>(1e30), abs(inv_dir) * 4.0, moving);
    let column_delta = select(vec2<f32>(1e30), abs(inv_dir), moving);
    let bound_offset = select(vec2<f32>(0.0), vec2<f32>(1.0), positive);
    var tile = vec2<i32>(floor((origin.xz + dir.xz * (t + 1e-3)) / 4.0));
    var t_tile = select(vec2<f32>(1e30), ((vec2<f32>(tile) + bound_offset) * 4.0 - origin.xz) * inv_dir, moving);

    for (var i = 0; i < MAP_TILE_STEPS; i++) {
        if t >= t_max {
            break;
        }
        let chunk = tile >> vec2<u32>(2u);
        let index = (chunk.x & 15) + (chunk.y & 15) * 16;
        let slot = shadow_grid.slots[index];
        // A chunk that is not loaded, or whose highest caster lies below the
        // ray's lowest point in it, is crossed in one step.
        let t_chunk = select(vec2<f32>(1e30), ((vec2<f32>(chunk) + bound_offset) * 16.0 - origin.xz) * inv_dir, moving);
        let t_chunk_exit = min(min(t_chunk.x, t_chunk.y), t_max);
        if slot.x != chunk.x || slot.y != chunk.y || origin.y + dir.y * t_chunk_exit >= f32(slot.z) {
            t = t_chunk_exit;
            tile = vec2<i32>(floor((origin.xz + dir.xz * (t + 1e-3)) / 4.0));
            t_tile = select(vec2<f32>(1e30), ((vec2<f32>(tile) + bound_offset) * 4.0 - origin.xz) * inv_dir, moving);
            continue;
        }
        let t_exit = min(min(t_tile.x, t_tile.y), t_max);
        // The ray's lowest point in this tile.
        let y_exit = origin.y + dir.y * t_exit;
        {
            let slot_base = u32(index) * MAP_SLOT_WORDS;
            let tile_local = tile & vec2<i32>(3);
            let tile_height = f32(shadow_bits[slot_base + MAP_BIT_WORDS + MAP_COLUMNS + u32(tile_local.y * 4 + tile_local.x)]);
            if y_exit < tile_height {
                let tile_min = tile * 4;
                var column = clamp(vec2<i32>(floor(origin.xz + dir.xz * (t + 1e-3))), tile_min, tile_min + vec2<i32>(3));
                var t_column = select(vec2<f32>(1e30), (vec2<f32>(column) + bound_offset - origin.xz) * inv_dir, moving);
                var t_in = t;
                for (var j = 0; j < 8; j++) {
                    let t_out = min(min(t_column.x, t_column.y), t_exit);
                    let local = column & vec2<i32>(15);
                    let column_index = u32(local.y * 16 + local.x);
                    let height = i32(shadow_bits[slot_base + MAP_BIT_WORDS + column_index] & 0x1ffu);
                    let y_lo = origin.y + dir.y * t_out;
                    if y_lo < f32(height) {
                        let cell_hi = min(i32(floor(origin.y + dir.y * t_in)), height - 1);
                        let cell_lo = max(i32(floor(y_lo)), 0);
                        var w = cell_hi >> 5u;
                        let w_lo = cell_lo >> 5u;
                        let column_base = slot_base + column_index * 8u;
                        while cell_hi >= cell_lo && w >= w_lo {
                            let lo_bit = u32(max(cell_lo - w * 32, 0));
                            let hi_bit = u32(min(cell_hi - w * 32, 31));
                            let mask = (0xffffffffu >> (31u - hi_bit)) & (0xffffffffu << lo_bit);
                            let bits = shadow_bits[column_base + u32(w)] & mask;
                            if bits != 0u {
                                let cell = w * 32 + i32(firstLeadingBit(bits));
                                // Through the cell's top face, or its side.
                                let t_hit = max(t_in, (origin.y - f32(cell + 1)) / light.y);
                                return d_start - t_hit;
                            }
                            w -= 1;
                        }
                    }
                    if t_out >= t_exit {
                        break;
                    }
                    t_in = t_out;
                    if t_column.x <= t_column.y {
                        t_column.x += column_delta.x;
                        column.x += tile_step.x;
                    } else {
                        t_column.y += column_delta.y;
                        column.y += tile_step.y;
                    }
                    if any((column >> vec2<u32>(2u)) != tile) {
                        break;
                    }
                }
            }
        }
        t = t_exit;
        if t_tile.x <= t_tile.y {
            t_tile.x += tile_delta.x;
            tile.x += tile_step.x;
        } else {
            t_tile.y += tile_delta.y;
            tile.y += tile_step.y;
        }
    }
    return SUN_MAP_NO_HIT;
}

@compute @workgroup_size(8, 8)
fn sun_map_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= SUN_MAP_SIZE || id.y >= SUN_MAP_SIZE {
        return;
    }
    var depth = SUN_MAP_NO_HIT;
    if shafts_active() {
        let frame = light_frame();
        let across = (vec2<f32>(id.xy) + vec2<f32>(0.5) - vec2<f32>(f32(SUN_MAP_SIZE) * 0.5)) * SUN_MAP_TEXEL
            + frame.offset;
        let base = uniforms.camera_pos + frame.right * across.x + frame.up * across.y;
        depth = trace_light_down(base, frame.dir);
    }
    textureStore(sun_map_out, vec2<i32>(id.xy), vec4<f32>(depth, 0.0, 0.0, 0.0));
}

/// Light visibility of air at `coord` (map texel coordinates, texel centres
/// at integers) and light-space `depth`: bilinear PCF over the 2×2 texels.
/// Outside the map counts as lit.
fn sun_map_visibility(coord: vec2<f32>, depth: f32) -> f32 {
    let last = f32(SUN_MAP_SIZE - 1u);
    if any(coord < vec2<f32>(0.0)) || any(coord >= vec2<f32>(last)) {
        return 1.0;
    }
    let base = vec2<i32>(floor(coord));
    let f = coord - vec2<f32>(base);
    let d = depth + SUN_MAP_BIAS;
    let v00 = select(0.0, 1.0, d >= textureLoad(sun_map, base, 0).r);
    let v10 = select(0.0, 1.0, d >= textureLoad(sun_map, base + vec2<i32>(1, 0), 0).r);
    let v01 = select(0.0, 1.0, d >= textureLoad(sun_map, base + vec2<i32>(0, 1), 0).r);
    let v11 = select(0.0, 1.0, d >= textureLoad(sun_map, base + vec2<i32>(1, 1), 0).r);
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

/// 0..1: how strongly the air at `pos` is under cover (a roof, a canopy, a
/// cave ceiling or overhang within `COVER_DISTANCE` above it), from the
/// column height of the near grid: one read instead of an upward trace.
fn cover_at(pos: vec3<f32>) -> f32 {
    let column = vec2<i32>(floor(pos.xz));
    let chunk = column >> vec2<u32>(4u);
    let index = (chunk.x & 15) + (chunk.y & 15) * 16;
    let slot = shadow_grid.slots[index];
    if slot.x != chunk.x || slot.y != chunk.y {
        return 0.0;
    }
    let local = column & vec2<i32>(15);
    let height = f32(shadow_bits[u32(index) * MAP_SLOT_WORDS + MAP_BIT_WORDS + u32(local.y * 16 + local.x)] & 0x1ffu);
    let above = height - pos.y;
    return select(0.0, 1.0 - smoothstep(COVER_DISTANCE * 0.6, COVER_DISTANCE, above), above > 0.5);
}

fn march(texel: vec2<u32>, out_size: vec2<u32>) -> vec4<f32> {
    if !shafts_active() {
        return vec4<f32>(vec3<f32>(0.0), MARCH_DISTANCE);
    }

    let sun_dir = normalize(uniforms.sun_position);
    let light_strength = shaft_light(sun_dir);
    if light_strength <= 0.001 {
        return vec4<f32>(vec3<f32>(0.0), MARCH_DISTANCE);
    }
    let frame = light_frame();
    let light_dir = frame.dir;

    let uv = (vec2<f32>(texel) + vec2<f32>(0.5)) / vec2<f32>(out_size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let depth_size = textureDimensions(scene_depth);
    // Depth pixels per god-rays texel (1, 2 or 4): march to the nearest
    // depth of the footprint so no sample lands behind a thin occluder.
    let footprint = max(depth_size.x / max(out_size.x, 1u), 1u);
    let depth_pixel = min(texel * footprint, depth_size - vec2<u32>(1u));
    let march_distance = footprint_distance(depth_pixel, footprint, depth_size);

    // Direction from a mid-depth point keeps sky texels stable.
    let ray_dir = normalize(world_from_ndc(ndc, 0.5) - uniforms.camera_pos);
    if march_distance <= 0.05 {
        return vec4<f32>(vec3<f32>(0.0), march_distance);
    }

    let cos_theta = clamp(dot(ray_dir, light_dir), -1.0, 1.0);
    // Phase in units of the isotropic phase (1/4π).
    let lobes = mix(henyey_greenstein(cos_theta, MIE_G_BROAD), henyey_greenstein(cos_theta, MIE_G_SHARP), MIE_SHARP_SHARE);
    let phase = min(lobes * 12.566371, PHASE_CAP);
    // Open air: the narrow lobe only, and quieter under a high sun.
    let open_phase = min(henyey_greenstein(cos_theta, OPEN_AIR_G) * 12.566371, PHASE_CAP)
        * OPEN_AIR_SCATTER * mix(1.0, 0.3, smoothstep(0.25, 0.75, sun_dir.y));
    // Sky light in shadowed air outdoors, from the camera's smoothed sky
    // visibility (nothing in a closed room or a cave).
    let ambient = AMBIENT_SCATTER * smoothstep(0.15, 0.85, clamp(uniforms.sky_visibility, 0.0, 1.0));
    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    // Mornings and evenings are hazier; rain thickens the air.
    let haze = (1.0 + 0.8 * (1.0 - smoothstep(0.05, 0.4, sun_dir.y))) * (1.0 + 1.5 * rain);
    let horizon_haze = 1.0 + (1.0 - smoothstep(0.02, 0.35, abs(ray_dir.y))) * 0.35;

    // The ray in the occluder map: map coordinates and light depth are
    // linear in the distance along it.
    let map_center = vec2<f32>(f32(SUN_MAP_SIZE) * 0.5 - 0.5);
    let map_origin = map_center - frame.offset / SUN_MAP_TEXEL;
    let map_step = vec2<f32>(dot(ray_dir, frame.right), dot(ray_dir, frame.up)) / SUN_MAP_TEXEL;
    let depth_step = dot(ray_dir, light_dir);

    let jitter = temporal_noise(vec2<f32>(texel), temporal_params.frame);

    var transmittance = 1.0;
    var scattered = 0.0;
    for (var i = 0; i < MARCH_STEPS; i++) {
        // Steps grow with distance: detail where shafts are large on screen.
        let fraction0 = f32(i) / f32(MARCH_STEPS);
        let fraction1 = f32(i + 1) / f32(MARCH_STEPS);
        let distance0 = mix(fraction0, fraction0 * fraction0, 0.6) * march_distance;
        let distance1 = mix(fraction1, fraction1 * fraction1, 0.6) * march_distance;
        let step_length = distance1 - distance0;
        let distance = distance0 + jitter * step_length;
        let sample_pos = uniforms.camera_pos + ray_dir * distance;

        let height = max(sample_pos.y - uniforms.water_level, 0.0);
        let outdoor = OUTDOOR_DENSITY * exp(-height / HAZE_HEIGHT) * horizon_haze;
        // Samples above every occluder are lit and open.
        var visible = 1.0;
        var covered = 0.0;
        if sample_pos.y < shadow_grid.params.z {
            visible = sun_map_visibility(map_origin + map_step * distance, depth_step * distance);
            if visible > 0.0 {
                covered = cover_at(sample_pos);
            }
        }
        covered *= exp(-distance / COVERED_DISTANCE_FADE);
        let density = mix(outdoor, COVERED_DENSITY, covered) * haze;
        let extinction = density * EXTINCTION_SCALE;
        // Light scattered towards the camera over the step, integrated
        // analytically against the step's own extinction (energy conserving
        // for any step length).
        let segment = (1.0 - exp(-extinction * step_length)) / EXTINCTION_SCALE;
        let open_share = open_phase * exp(-distance / OPEN_AIR_DISTANCE_FADE);
        let lit = visible * mix(open_share, phase, covered);
        let near_fade = smoothstep(NEAR_SHAFT_FADE_START, NEAR_SHAFT_FADE_END, distance);
        scattered += transmittance * segment * (lit + ambient) * near_fade;
        transmittance *= exp(-extinction * step_length);
    }

    // Relative to the light's irradiance; the composite pass multiplies by
    // it (the same sun colour and strength the terrain is lit with).
    let linear = scattered * light_strength * INTENSITY;
    let value = linear / (1.0 + linear / SHAFT_KNEE);
    return vec4<f32>(vec3<f32>(value), march_distance);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let out_size = textureDimensions(god_rays_out);
    if id.x >= out_size.x || id.y >= out_size.y {
        return;
    }
    let rays = march(id.xy, out_size);
    textureStore(god_rays_out, vec2<i32>(id.xy), rays);
}

// Reprojects last frame's accumulation through this texel's march distance,
// rejects taps from other surfaces, clips it to the current neighbourhood
// (variance clipping) and blends it with the new jittered march.
@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(rays_in));
    let pixel = vec2<i32>(id.xy);
    if any(pixel >= size) {
        return;
    }
    let current = textureLoad(rays_in, pixel, 0);
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let tap = textureLoad(rays_in, clamp(pixel + vec2<i32>(x, y), vec2<i32>(0), size - vec2<i32>(1)), 0).rgb;
            m1 += tap;
            m2 += tap * tap;
        }
    }
    m1 /= 9.0;
    m2 /= 9.0;
    let sigma = sqrt(max(m2 - m1 * m1, vec3<f32>(0.0)));

    var result = current;
    if temporal_params.history_valid > 0.5 {
        let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(size);
        let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let ray_dir = normalize(world_from_ndc(ndc, 0.5) - uniforms.camera_pos);
        let world = uniforms.camera_pos + ray_dir * current.a;
        let clip = temporal_params.prev_view_proj * vec4<f32>(world, 1.0);
        if clip.w > 1e-4 {
            let prev_ndc = clip.xy / clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
                let expected = min(length(world - temporal_params.prev_camera_pos), MARCH_DISTANCE);
                let coord = prev_uv * vec2<f32>(size) - vec2<f32>(0.5);
                let base = vec2<i32>(floor(coord));
                let f = fract(coord);
                var history = vec3<f32>(0.0);
                var weight_sum = 0.0;
                for (var i = 0; i < 4; i++) {
                    let offset = vec2<i32>(i & 1, i >> 1);
                    let tap = textureLoad(history_in, clamp(base + offset, vec2<i32>(0), size - vec2<i32>(1)), 0);
                    let bilinear = select(1.0 - f.x, f.x, offset.x == 1) * select(1.0 - f.y, f.y, offset.y == 1);
                    let same_surface = abs(tap.a - expected) <= HISTORY_DISTANCE_TOLERANCE * max(expected, 1.0);
                    let weight = select(0.0, bilinear, same_surface);
                    history += tap.rgb * weight;
                    weight_sum += weight;
                }
                if weight_sum > 0.05 {
                    history = clamp(history / weight_sum,
                        m1 - sigma * HISTORY_CLIP_SIGMA, m1 + sigma * HISTORY_CLIP_SIGMA);
                    let keep = HISTORY_WEIGHT * smoothstep(0.05, 0.6, weight_sum);
                    result = vec4<f32>(mix(current.rgb, history, keep), current.a);
                }
            }
        }
    }
    textureStore(accum_out, pixel, result);
}

// 3×3 depth-aware blur of the accumulated march at the god-rays resolution:
// the temporal pass already removed most of the jitter, so a small kernel
// keeps the shaft edges sharp before the composite's 2×2 bilateral upsample.
@compute @workgroup_size(8, 8)
fn denoise(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(rays_in));
    let pixel = vec2<i32>(id.xy);
    if any(pixel >= size) {
        return;
    }
    let center = textureLoad(rays_in, pixel, 0);
    var sum = center.rgb * 4.0;
    var weight_sum = 4.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if x == 0 && y == 0 {
                continue;
            }
            let tap = textureLoad(rays_in, clamp(pixel + vec2<i32>(x, y), vec2<i32>(0), size - vec2<i32>(1)), 0);
            let spatial = select(1.0, 2.0, x == 0 || y == 0);
            let depth_inv_scale = 1.0 / max(max(tap.a, center.a), 1.0);
            let weight = spatial * exp2(-abs(tap.a - center.a) * depth_inv_scale * DENOISE_DEPTH_EXP2_SCALE);
            sum += tap.rgb * weight;
            weight_sum += weight;
        }
    }
    textureStore(rays_out, pixel, vec4<f32>(sum / weight_sum, center.a));
}
