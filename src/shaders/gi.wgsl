// Deferred, denoised voxel global illumination with a dynamic world-space
// irradiance cache for additional diffuse bounces.
//
// Like the shadow mask, GI is traced from the resolved depth buffer instead
// of inside the terrain fragment shader, at half resolution (one sample per
// 2×2 pixels, from the pixel at the block's top-left corner):
//
// 1. `trace`    — checkerboard: half of the samples per frame. Reconstructs
//                 the surface (position, axis-aligned normal) and traces
//                 GI_RAYS cosine-distributed ray(s) through the
//                 voxel grid, rotated by a per-pixel, per-frame noise. Writes
//                 noisy irradiance and the surface plane, depth and material.
// 2. `temporal` — material/depth-aware reprojection with neighborhood and
//                 variance clipping, plus variance/confidence history.
// 3. `atrous`   — three edge-aware, variance-guided passes.
// 4. `update_cache` — refreshes a snapped world-space irradiance grid from
//                     visible surfaces and preserves/decays unseen cells.
//
// Direct light from light-emitting blocks comes from ReSTIR DI (see the
// "ReSTIR DI" section): per-sample reservoirs built from RIS candidates
// with temporal and spatial reuse, shaded with one shadow ray
// (`restir_spatial`, `restir_final`) and added to the noisy estimate the
// temporal pass accumulates. The terrain shader
// replaces its flood-filled vertex block light by this wherever the GI has
// converged, so emitters cast real, colour-correct shadows; their light
// also reaches further bounces through the irradiance cache.
//
// The terrain shader upsamples the result with the same plane test
// (`gi_sample` in terrain.wgsl). Hits are lit with a jittered voxel probe
// towards the sun (`sun_probe`) rather than a full shadow ray. The tracing
// helpers (`trace_voxel`, `fast_global_illumination`, …) are appended
// verbatim from terrain.wgsl by
// `gi_source()` in src/render/shadow_grid.rs.

struct Uniforms {
    view_proj:      mat4x4<f32>,
    inv_view_proj:  mat4x4<f32>,
    camera_pos:     vec3<f32>,
    time:           f32,
    sun_dir:        vec3<f32>,
    is_underwater:  f32,
    screen_size:    vec2<f32>,
    water_level:    f32,
    reflection_mode: f32,
    moon_position:  vec3<f32>,
    _pad1_moon:     f32,
    moon_intensity: f32,
    wind_dir_x:     f32,
    wind_dir_z:     f32,
    wind_speed:     f32,
    rain_factor:    f32,
    sky_visibility: f32,
    menu_blur:      f32,
    fog_far:        f32,
    reflection_distance: f32,
    render_radius:  f32,
};

struct ShadowGrid {
    params: vec4<f32>,
    slots: array<vec4<i32>, 256>,
    glass: vec4<f32>,
};

/// Per-frame parameters (GiParams in src/app/gi.rs).
struct GiParams {
    prev_view_proj: mat4x4<f32>,
    prev_camera_pos: vec3<f32>,
    /// Frame counter, rotates the ray pattern.
    frame: u32,
    /// World position of the centre of irradiance-cache cell (0, 0, 0).
    cache_origin: vec3<f32>,
    cache_spacing: f32,
    prev_cache_origin: vec3<f32>,
    /// 1 = ignore all history (first frame, resize).
    reset: u32,
    /// À-trous step in half-resolution pixels (per-pass uniform).
    step: i32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
/// Nearest-sample depth, full resolution (depth_resolve.wgsl).
@group(0) @binding(1) var scene_depth: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> shadow_bits: array<u32>;
@group(0) @binding(3) var<storage, read> shadow_grid: ShadowGrid;
@group(0) @binding(4) var texture_atlas: texture_2d_array<f32>;
@group(0) @binding(5) var texture_sampler: sampler;
@group(0) @binding(6) var<uniform> gi: GiParams;

/// Surface metadata, packed into 8 bytes (`pack_geometry`): almost every
/// pass reads it for each of its taps.
@group(0) @binding(7) var geometry_out: texture_storage_2d<rg32uint, write>;
@group(0) @binding(8) var geometry: texture_2d<u32>;
@group(0) @binding(9) var geometry_prev: texture_2d<u32>;
/// Noisy irradiance of this frame (rgb).
@group(0) @binding(10) var raw_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var raw_in: texture_2d<f32>;
/// Accumulated irradiance (rgb) and history length in frames (a).
@group(0) @binding(12) var history_prev: texture_2d<f32>;
@group(0) @binding(13) var history_out: texture_storage_2d<rgba16float, write>;
/// Luminance variance in r and temporal confidence in a.
@group(0) @binding(16) var variance_prev: texture_2d<f32>;
@group(0) @binding(17) var variance_out: texture_storage_2d<rgba16float, write>;
/// Previous and next camera-following, world-aligned irradiance cache.
@group(0) @binding(18) var cache_prev: texture_3d<f32>;
@group(0) @binding(19) var cache_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(20) var cache_direction_prev: texture_3d<f32>;
/// À-trous input and output: irradiance (rgb), sample weight (a).
@group(0) @binding(14) var filter_in: texture_2d<f32>;
@group(0) @binding(15) var filter_out: texture_storage_2d<rgba16float, write>;
/// ReSTIR reservoirs (see `Reservoir`): emitter point and W in one
/// texture, colour and M packed in another. Last frame's, this pass's
/// output and this pass's input.
@group(0) @binding(25) var reservoir_pos_prev: texture_2d<f32>;
@group(0) @binding(26) var reservoir_meta_prev: texture_2d<u32>;
@group(0) @binding(27) var reservoir_pos_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(28) var reservoir_meta_out: texture_storage_2d<r32uint, write>;
@group(0) @binding(29) var reservoir_pos_in: texture_2d<f32>;
@group(0) @binding(30) var reservoir_meta_in: texture_2d<u32>;
/// Shaded ReSTIR emitter light of the samples traced this frame.
@group(0) @binding(31) var direct_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(32) var direct_in: texture_2d<f32>;
/// Final filtered GI and current geometry/variance, read by `update_cache`.
@group(0) @binding(21) var cache_current: texture_2d<f32>;
// Traced reflections (section 5): this frame's rays, and the temporally
// accumulated result the terrain shader reads (ping-pong).
@group(0) @binding(33) var refl_raw_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(34) var refl_raw_in: texture_2d<f32>;
@group(0) @binding(35) var refl_history_prev: texture_2d<f32>;
@group(0) @binding(36) var refl_history_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(22) var variance_current: texture_2d<f32>;
@group(0) @binding(23) var cache_direction_out: texture_storage_3d<rgba16float, write>;

/// Rays per sample per frame. One is enough: the temporal accumulation and
/// the à-trous filter average far more than a few rays per frame would.
const GI_RAYS: i32 = 1;
/// Longest history in new samples. With checkerboard tracing a sample gets
/// a new ray every second frame, so this spans 40 frames.
const MAX_HISTORY: f32 = 20.0;
/// Confidence gained per traced sample. Confidence decides how much of the
/// flood-filled block light the traced emitter light replaces, so a slow
/// ramp makes lighting switch models visibly whenever history is lost.
const CONFIDENCE_STEP: f32 = 0.125;
/// Confidence of a disoccluded sample seeded from its neighbourhood.
const SEED_CONFIDENCE: f32 = 0.35;
/// Half-width of the history clipping box, in neighbourhood deviations.
const CLIP_SIGMAS: f32 = 2.5;
/// Luminance cap of a single noisy sample (fireflies from emitters a
/// block away).
const MAX_SAMPLE_LUMA: f32 = 16.0;
/// How much more the à-trous filter blurs a sample with no confidence than
/// a converged one.
const SPATIAL_BOOST: f32 = 4.0;
const GI_TRACE_RANGE: f32 = 96.0;
const CACHE_RANGE: f32 = 112.0;
const CACHE_DECAY: f32 = 0.97;

// Light lists in the shadow-grid bits buffer (`column_lights` in
// src/render/shadow_grid.rs): per slot a count, then packed lights.
const LIGHTS_OFFSET: u32 = 2428932u;
const LIGHT_SLOT_WORDS: u32 = 512u;
const LIGHT_SUBCHUNK_WORDS: u32 = 32u;
/// Radiant intensity of a level-15 emitter (radiance × area of a block
/// face), in the units of the terrain's vertex lighting.
const LIGHT_INTENSITY: f32 = 8.0;
/// Emitters reach this many blocks per light level (the window ends the
/// inverse-square tail smoothly, like the flood fill's falloff).
const LIGHT_REACH_PER_LEVEL: f32 = 1.2;
/// Cell steps of an emitter shadow ray: a level-15 light reaches 18 blocks,
/// and a diagonal ray through dense terrain takes up to three single-cell
/// steps per block. Running out counts as shadowed (`emitter_visible`).
const LIGHT_SHADOW_STEPS: i32 = 64;

const AXIS_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);
/// Tangents per normal index (any orthonormal pair works for sampling).
const AXIS_TANGENTS = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, -1.0),
    vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
);

/// Steps per block of the packed depth: 20 bits reach 128 blocks, past
/// CACHE_RANGE, in steps far below every depth tolerance.
const GEOMETRY_DEPTH_SCALE: f32 = 8192.0;

/// Surface metadata (x = normal index + 1, y = plane offset, z = linear
/// depth, w = material atlas layer + 1; all 0 = no surface) as two words:
/// the plane offset, then normal (bits 0..3), layer (3..12) and depth.
/// `gi_sample` in terrain.wgsl reads the normal and the plane offset.
fn pack_geometry(g: vec4<f32>) -> vec4<u32> {
    let depth = u32(clamp(g.z * GEOMETRY_DEPTH_SCALE + 0.5, 0.0, 1048575.0));
    return vec4<u32>(bitcast<u32>(g.y), u32(g.x) | (u32(g.w) << 3u) | (depth << 12u), 0u, 0u);
}

fn unpack_geometry(words: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(
        f32(words.y & 7u),
        bitcast<f32>(words.x),
        f32(words.y >> 12u) / GEOMETRY_DEPTH_SCALE,
        f32((words.y >> 3u) & 0x1ffu),
    );
}

fn geometry_at(q: vec2<i32>) -> vec4<f32> {
    return unpack_geometry(textureLoad(geometry, q, 0).xy);
}

fn geometry_prev_at(q: vec2<i32>) -> vec4<f32> {
    return unpack_geometry(textureLoad(geometry_prev, q, 0).xy);
}

/// Size of the half-resolution targets, read from a texture the calling
/// pass does not also write (`trace` writes the geometry it would read).
fn half_size() -> vec2<i32> {
    return vec2<i32>(textureDimensions(geometry));
}

fn normal_index(n: vec3<f32>) -> u32 {
    if n.x < -0.5 { return 0u; }
    if n.x > 0.5 { return 1u; }
    if n.y < -0.5 { return 2u; }
    if n.y > 0.5 { return 3u; }
    if n.z < -0.5 { return 4u; }
    return 5u;
}

// ── Surface reconstruction (as in shadow_mask.wgsl) ───────────────────── //

fn world_at(pixel: vec2<i32>, size: vec2<i32>) -> vec4<f32> {
    let p = clamp(pixel, vec2<i32>(0), size - vec2<i32>(1));
    let depth = textureLoad(scene_depth, p, 0).r;
    if depth >= 1.0 {
        return vec4<f32>(0.0);
    }
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = uniforms.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return vec4<f32>(h.xyz / h.w, 1.0);
}

/// Pull-back (fraction of the camera vector) that moves a point rebuilt
/// from the depth buffer out of the surface it lies on. With standard depth
/// and a 0.1 near plane, a depth one rounding step away from the truth is
/// about 6e-7 * d² blocks off along the view ray, so the error grows with
/// the square of the distance; the f32 matrix multiply adds as much again.
/// 1e-4 * d alone was too little beyond ~200 blocks: seen from high up the
/// rebuilt points sank into the terrain on some jitter phases, and the
/// shadow rays starting there darkened the whole traced range for a frame.
fn depth_pullback(to_camera: vec3<f32>) -> f32 {
    return 1e-4 + 3e-6 * length(to_camera);
}

fn footprint(c: vec3<f32>, lo: vec4<f32>, hi: vec4<f32>) -> vec3<f32> {
    let d_hi = hi.xyz - c;
    let d_lo = c - lo.xyz;
    if hi.w > 0.5 && (lo.w < 0.5 || dot(d_hi, d_hi) <= dot(d_lo, d_lo)) {
        return d_hi;
    }
    if lo.w > 0.5 {
        return d_lo;
    }
    return vec3<f32>(0.0);
}

/// Position (xyz) and axis normal index + 1 (w; 0 = sky) of a full-res pixel.
fn surface_at(pixel: vec2<i32>, size: vec2<i32>) -> vec4<f32> {
    let c = world_at(pixel, size);
    if c.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let to_camera = uniforms.camera_pos - c.xyz;
    // Exact face normal from the depth prepass (same code as w below);
    // reconstruct it from depth differences only where it is missing.
    let code = f32(u32(textureLoad(scene_depth, clamp(pixel, vec2<i32>(0), size - vec2<i32>(1)), 0).g) & 7u);
    if code >= 0.5 && code <= 6.5 {
        return vec4<f32>(c.xyz + to_camera * depth_pullback(to_camera), round(code));
    }
    let dx = footprint(c.xyz, world_at(pixel - vec2<i32>(1, 0), size), world_at(pixel + vec2<i32>(1, 0), size));
    let dy = footprint(c.xyz, world_at(pixel - vec2<i32>(0, 1), size), world_at(pixel + vec2<i32>(0, 1), size));
    var n = cross(dx, dy);
    if dot(n, n) < 1e-12 {
        n = to_camera;
    }
    let a = abs(n);
    var normal: vec3<f32>;
    if a.x >= a.y && a.x >= a.z {
        normal = vec3<f32>(sign(n.x), 0.0, 0.0);
    } else if a.y >= a.z {
        normal = vec3<f32>(0.0, sign(n.y), 0.0);
    } else {
        normal = vec3<f32>(0.0, 0.0, sign(n.z));
    }
    if dot(normal, to_camera) < 0.0 {
        normal = -normal;
    }
    return vec4<f32>(c.xyz + to_camera * depth_pullback(to_camera), f32(normal_index(normal) + 1u));
}

/// `true` when two face planes (normal index + 1, offset) are the same.
/// `tolerance` grows with distance (depth reconstruction error).
fn same_plane(a: vec2<f32>, b: vec2<f32>, tolerance: f32) -> bool {
    return a.x > 0.5 && abs(a.x - b.x) < 0.5 && abs(a.y - b.y) < tolerance;
}

/// Face plane of a reconstructed surface (see `geometry_out`).
fn plane_of(surface: vec4<f32>) -> vec2<f32> {
    if surface.w < 0.5 {
        return vec2<f32>(0.0);
    }
    return vec2<f32>(surface.w, dot(AXIS_NORMALS[u32(surface.w) - 1u], surface.xyz));
}

fn plane_tolerance(pos: vec3<f32>) -> f32 {
    return 0.05 + 0.004 * length(pos - uniforms.camera_pos);
}

/// Material id available from the shadow grid's per-column top/wall layers.
/// The layer id is stable across frames and changes when a visible material
/// is replaced without moving its face.
fn surface_material_layer(pos: vec3<f32>, normal: vec3<f32>) -> u32 {
    let cell = vec3<i32>(floor(pos - normal * 0.01));
    if cell.y < 0 || cell.y >= 256 {
        return 0u;
    }
    let chunk = cell.xz >> vec2<u32>(4u);
    let index = (chunk.x & 15) + (chunk.y & 15) * 16;
    let slot = shadow_grid.slots[index];
    if slot.x != chunk.x || slot.y != chunk.y {
        return 0u;
    }
    let local = cell.xz & vec2<i32>(15);
    let column = u32(local.y * 16 + local.x);
    let materials = shadow_bits[u32(index) * SHADOW_SLOT_WORDS + SHADOW_BIT_WORDS + column];
    // Top near the column's top, wall below it, the cave ceiling deep
    // underground (see `column_bits` in shadow_grid.rs).
    let height = i32(materials & 0x1ffu);
    let near_top = cell.y + 2 >= height;
    let underground = cell.y + 8 < height;
    let layer = select(select((materials >> 24u) & 0xffu, (materials >> 9u) & 0x7fu, underground),
        (materials >> 16u) & 0xffu, near_top || (normal.y > 0.5 && !underground));
    return layer + 1u;
}

/// Trilinear irradiance lookup. Cache confidence participates in the weights,
/// so stale or newly exposed cells contribute less instead of smearing.
fn cache_sample(world_pos: vec3<f32>, surface_normal: vec3<f32>) -> vec4<f32> {
    if gi.reset != 0u {
        return vec4<f32>(0.0);
    }
    let size = vec3<i32>(textureDimensions(cache_prev));
    let coord = (world_pos - gi.prev_cache_origin) / gi.cache_spacing;
    let base = vec3<i32>(floor(coord));
    let f = fract(coord);
    var radiance = vec3<f32>(0.0);
    var total_weight = 0.0;
    for (var i = 0; i < 8; i++) {
        let offset = vec3<i32>(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        let cell = base + offset;
        if any(cell < vec3<i32>(0)) || any(cell >= size) {
            continue;
        }
        let value = textureLoad(cache_prev, cell, 0);
        if value.a <= 0.0 {
            continue;
        }
        let stored = textureLoad(cache_direction_prev, cell, 0);
        let center = gi.prev_cache_origin + vec3<f32>(cell) * gi.cache_spacing;
        if !cache_cell_visible(world_pos, surface_normal, center, stored) {
            continue;
        }
        let direction = stored.xyz;
        let axis_weight = mix(vec3<f32>(1.0) - f, f, vec3<f32>(offset));
        let directional_weight = smoothstep(-0.2, 0.65, dot(normalize(direction), surface_normal));
        let weight = axis_weight.x * axis_weight.y * axis_weight.z * value.a * directional_weight;
        radiance += value.rgb * weight;
        total_weight += weight;
    }
    if total_weight <= 1e-4 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(radiance / total_weight, clamp(total_weight, 0.0, 1.0));
}

// ── 1. Trace ─────────────────────────────────────────────────────────── //

/// Interleaved gradient noise (Jimenez 2014).
fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

/// `true` when the voxel at `cell` is filled; cells outside the loaded
/// window count as empty.
fn cell_filled(cell: vec3<i32>) -> bool {
    if cell.y < 0 || cell.y >= 256 {
        return false;
    }
    let chunk = cell.xz >> vec2<u32>(4u);
    let index = (chunk.x & 15) + (chunk.y & 15) * 16;
    let slot = shadow_grid.slots[index];
    if slot.x != chunk.x || slot.y != chunk.y {
        return false;
    }
    let local = cell.xz & vec2<i32>(15);
    let word = shadow_bits[u32(index) * SHADOW_SLOT_WORDS
        + u32(local.y * 16 + local.x) * SHADOW_COLUMN_WORDS + u32(cell.y >> 5)];
    return ((word >> (u32(cell.y) & 31u)) & 1u) != 0u;
}

const SUN_PROBES: i32 = 4;
/// Farthest probe along the sun ray (blocks).
const SUN_PROBE_REACH: f32 = 16.0;

/// Stochastic sun visibility at a traced hit: SUN_PROBES voxel tests along
/// the sun direction, one per stratum of [1, SUN_PROBE_REACH] blocks,
/// jittered every frame. The probes are independent loads instead of a
/// dependent ray march (the full shadow ray cost three times the rest of
/// the GI trace), and the temporal accumulation turns the jitter into an
/// average over the whole segment. Anything beyond the reach counts as lit
/// unless that point lies under cover (`hit_sky_exposure`).
fn sun_probe(pos: vec3<f32>, normal: vec3<f32>, sun: vec3<f32>, jitter: f32) -> f32 {
    let origin = pos + normal * 0.05;
    let span = (SUN_PROBE_REACH - 1.0) / f32(SUN_PROBES);
    for (var i = 0; i < SUN_PROBES; i++) {
        let t = 1.0 + (f32(i) + jitter) * span;
        if cell_filled(vec3<i32>(floor(origin + sun * t))) {
            return 0.0;
        }
    }
    // Beyond the reach counts as lit only out in the open: a probe that
    // ends deep under the terrain (a long cave passage towards the sun)
    // is in the dark.
    if hit_sky_exposure(origin + sun * SUN_PROBE_REACH, vec3<f32>(0.0)) < HIT_SKY_EXPOSURE * 0.5 {
        return 0.0;
    }
    return 1.0;
}

/// Material-aware outgoing radiance at a GI hit, with a stochastic sun probe
/// instead of a full shadow ray.
fn gi_hit_radiance(hit: VoxelHit, origin: vec3<f32>, dir: vec3<f32>, jitter: f32) -> vec3<f32> {
    let pos = origin + dir * hit.t;
    let sun_dir = uniforms.sun_dir;
    let day_factor = clamp(sun_dir.y, 0.0, 1.0);
    let twilight = smoothstep(-0.1, 0.15, sun_dir.y) * smoothstep(0.4, 0.0, sun_dir.y);
    let uv = hit_texture_uv(pos, hit.normal, hit.layer);
    let tile_size = f32(textureDimensions(texture_atlas, 0).x);
    let lod = clamp(log2(max(hit.t * tile_size * 2.0 / max(uniforms.screen_size.y, 1.0), 1.0)), 0.0, log2(tile_size));
    let albedo = textureSampleLevel(texture_atlas, texture_sampler, uv, i32(hit.layer), lod).rgb;
    let pbr = textureSampleLevel(
        texture_atlas,
        texture_sampler,
        uv,
        i32(hit.layer + PBR_LAYER_OFFSET),
        lod,
    );
    let emission = textureSampleLevel(
        texture_atlas,
        texture_sampler,
        uv,
        i32(hit.layer + EMISSIVE_LAYER_OFFSET),
        lod,
    );
    let details = textureSampleLevel(
        texture_atlas,
        texture_sampler,
        uv,
        i32(hit.layer + MATERIAL_DETAIL_LAYER_OFFSET),
        lod,
    );
    let roughness = clamp(pbr.b + details.r * 0.12, 0.04, 1.0);
    let metallic = clamp(pbr.a, 0.0, 1.0);
    var sun = 0.0;
    let n_dot_l = dot(hit.normal, sun_dir);
    if n_dot_l > 0.0 && day_factor > 0.0 {
        sun = n_dot_l * sun_probe(pos, hit.normal, sun_dir, jitter);
    }
    // Hits are rarely open to the whole sky; none at all under cover.
    let ambient = fast_global_illumination(hit.normal, sun_dir, day_factor, twilight, hit_sky_exposure(pos, hit.normal));
    let lit = sun_tint_color(day_factor) * (sun * 0.62 * day_factor) + ambient;
    let cached = cache_sample(pos, hit.normal);
    let subsurface = albedo * details.g * sun_tint_color(day_factor)
        * max(-dot(hit.normal, sun_dir), 0.0) * day_factor * 0.08;
    let diffuse = albedo * (1.0 - metallic) * (lit + cached.rgb * cached.a * (0.25 + 0.25 * roughness));
    let reflected_sun = reflect(-sun_dir, hit.normal);
    let specular_power = mix(128.0, 4.0, roughness);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let specular = f0
        * pow(max(dot(reflected_sun, -dir), 0.0), specular_power)
        * sun
        * (1.0 - roughness)
        * 0.25;
    return diffuse + specular + subsurface + emission.rgb * emission.a * 2.2;
}

/// Noisy irradiance at one surface (`GI_RAYS` rays), already scaled like
/// the former in-shader estimate (0.8 × mean radiance).
// ── Emitter light sampling ──────────────────────────────────────────── //

/// PCG hash (Jarzynski and Olano 2020).
fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn unit_float(v: u32) -> f32 {
    return f32(v >> 8u) * (1.0 / 16777216.0);
}

// ── ReSTIR DI: emitter light (Bitterli et al. 2020) ─────────────────── //
//
// Every half-resolution sample keeps a reservoir holding one point on an
// emitting block (its "sample" y), the reservoir's weight sum, its sample
// count M and the unbiased contribution weight W = w_sum / (M · p̂(y)).
// The target function p̂ is the luminance of the unshadowed irradiance the
// point gives the surface. Per frame, as in the original algorithm:
//
// 1. `initial_reservoir` — RIS over RESTIR_CANDIDATES emitter points drawn
//    uniformly (stratified) from the emitters of the 3×3×3 subchunks
//    around the surface,
//    then one shadow ray: an occluded pick keeps its M but gets W = 0
//    ("visibility reuse");
// 2. `temporal_reuse` — merges the reservoir the surface had last frame
//    (reprojected, same face plane), with its M capped at
//    RESTIR_TEMPORAL_CAP × the new M;
// 3. two spatial iterations (`restir_spatial`, `restir_final`) — each merges
//    RESTIR_SPATIAL_TAPS random neighbours within RESTIR_SPATIAL_RADIUS that
//    face the same way at a similar depth (the biased, 1/M-normalised
//    variant the paper uses in real time);
// 4. shading — the final sample's irradiance × W, with one shadow ray.
//
// The final reservoirs are kept for the next frame's temporal reuse.

/// Initial candidates per reservoir.
const RESTIR_CANDIDATES: i32 = 8;
/// Temporal M cap, as a multiple of the initial candidate count. Kept low:
/// reuse is biased dark (samples are shared across pixels that see
/// different occluders), and the bias grows with the history length. At
/// 20 a standing camera built up far more history than a moving one, so
/// emitter light dimmed by ~2 % whenever the camera moved and came back
/// when it stopped (pumping); at 2 still and moving frames match and the
/// GI noise is lower too (path test: moving error −25 %).
const RESTIR_TEMPORAL_CAP: f32 = 2.0;
/// Neighbours merged per spatial iteration.
const RESTIR_SPATIAL_TAPS: i32 = 5;
/// Spatial reuse radius in half-resolution samples (30 full-res pixels).
const RESTIR_SPATIAL_RADIUS: f32 = 15.0;
/// Relative depth difference beyond which a neighbour is not reused.
const RESTIR_DEPTH_TOLERANCE: f32 = 0.1;

struct Reservoir {
    /// Point on the emitting block.
    point: vec3<f32>,
    /// Emitted colour, 4 bits per channel (0 = no sample).
    color: u32,
    w_sum: f32,
    m: f32,
    /// Unbiased contribution weight.
    w: f32,
};

fn empty_reservoir() -> Reservoir {
    return Reservoir(vec3<f32>(0.0), 0u, 0.0, 0.0, 0.0);
}

fn emitter_color(packed: u32) -> vec3<f32> {
    return vec3<f32>(f32(packed & 15u), f32((packed >> 4u) & 15u), f32((packed >> 8u) & 15u)) / 15.0;
}

/// Unshadowed irradiance from a glowing point `point` of colour `color` at
/// a surface `pos` with normal `normal`.
fn emitter_irradiance(point: vec3<f32>, color: vec3<f32>, pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let to_light = point - pos;
    let dist2 = dot(to_light, to_light);
    let dist = sqrt(dist2);
    let cos_theta = dot(normal, to_light) / max(dist, 1e-4);
    let level = max(color.r, max(color.g, color.b)) * 15.0;
    let reach = max(level * LIGHT_REACH_PER_LEVEL, 1.0);
    let x = dist / reach;
    let window = clamp(1.0 - x * x * x * x, 0.0, 1.0);
    return color * (LIGHT_INTENSITY * max(cos_theta, 0.0) * window * window / max(dist2, 0.5));
}

/// Target function p̂: luminance of the unshadowed contribution.
fn target_pdf(r: Reservoir, pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    if r.color == 0u {
        return 0.0;
    }
    return dot(emitter_irradiance(r.point, emitter_color(r.color), pos, normal), vec3<f32>(0.2126, 0.7152, 0.0722));
}

/// Streams one candidate into `r`; `u` is a uniform random number.
fn reservoir_update(r: ptr<function, Reservoir>, point: vec3<f32>, color: u32, weight: f32, u: f32) {
    (*r).w_sum += weight;
    if weight > 0.0 && u * (*r).w_sum < weight {
        (*r).point = point;
        (*r).color = color;
    }
}

/// Sets W from the weight sum, M and the target at the shading point.
fn reservoir_finalize(r: ptr<function, Reservoir>, pos: vec3<f32>, normal: vec3<f32>) {
    let p = target_pdf(*r, pos, normal);
    (*r).w = select(0.0, (*r).w_sum / ((*r).m * p), p > 0.0 && (*r).m > 0.0);
}

/// Merges reservoir `other` (whose sample is re-evaluated at this surface)
/// into `r`.
fn reservoir_merge(r: ptr<function, Reservoir>, other: Reservoir, pos: vec3<f32>, normal: vec3<f32>, u: f32) {
    let weight = target_pdf(other, pos, normal) * other.w * other.m;
    reservoir_update(r, other.point, other.color, weight, u);
    (*r).m += other.m;
}

fn load_reservoir(point_w: vec4<f32>, packed: u32) -> Reservoir {
    var r: Reservoir;
    r.point = point_w.xyz;
    r.w = point_w.w;
    r.color = packed & 0xfffu;
    r.m = f32(packed >> 12u);
    r.w_sum = 0.0;
    return r;
}

fn packed_reservoir(r: Reservoir) -> u32 {
    return r.color | (u32(clamp(r.m, 0.0, 1048575.0)) << 12u);
}

/// Writes this pass's reservoir. An empty one (M = 0, most of the world)
/// only stores its packed word: with no colour and no samples, readers
/// never use the stale point next to it.
fn store_reservoir(h: vec2<i32>, r: Reservoir) {
    let packed = packed_reservoir(r);
    if packed != 0u {
        textureStore(reservoir_pos_out, h, vec4<f32>(r.point, r.w));
    }
    textureStore(reservoir_meta_out, h, vec4<u32>(packed, 0u, 0u, 0u));
}

/// `true` when nothing blocks the way from the surface to the emitter
/// point, and the emitter is still there.
fn emitter_visible(pos: vec3<f32>, normal: vec3<f32>, point: vec3<f32>) -> bool {
    let target_cell = vec3<i32>(floor(point));
    if !cell_filled(target_cell) {
        return false;
    }
    let origin = pos + normal * 0.03;
    let to_light = point - origin;
    let dist = length(to_light);
    let dir = to_light / dist;
    let hit = trace_voxel(origin, dir, dist, LIGHT_SHADOW_STEPS);
    // Out of steps short of the light: unknown, so shadowed (counting it as
    // lit leaked lamp light through walls in narrow passages).
    if hit.exhausted {
        return false;
    }
    if !hit.found {
        return true;
    }
    // Reaching the emitter's own block counts as lit.
    let cell = vec3<i32>(floor(origin + dir * (hit.t + 1e-3)));
    return all(cell == target_cell);
}

/// Offset of neighbouring subchunk `c` (0..27) from the home subchunk.
fn subchunk_offset(c: i32) -> vec3<i32> {
    return vec3<i32>(c % 3 - 1, (c / 3) % 3 - 1, c / 9 - 1);
}

/// Light list of neighbouring subchunk `c`: (first word, emitter count);
/// count 0 where it is empty or not loaded.
fn emitter_count(home: vec3<i32>, c: i32) -> vec2<u32> {
    let cell = home + subchunk_offset(c);
    if cell.y < 0 || cell.y >= 16 {
        return vec2<u32>(0u);
    }
    let index = (cell.x & 15) + (cell.z & 15) * 16;
    let slot = shadow_grid.slots[index];
    if slot.x != cell.x || slot.y != cell.z {
        return vec2<u32>(0u);
    }
    let base = LIGHTS_OFFSET + u32(index) * LIGHT_SLOT_WORDS + u32(cell.y) * LIGHT_SUBCHUNK_WORDS;
    return vec2<u32>(base, shadow_bits[base]);
}

/// Which of the 27 subchunks around `home` hold emitters (bit c, see
/// `subchunk_offset`), from the per-column masks in the grid header: 9
/// reads for every sample instead of a list lookup per subchunk.
fn emitter_subchunks(home: vec3<i32>) -> u32 {
    if home.y < -1 || home.y > 16 {
        return 0u;
    }
    var mask = 0u;
    for (var k = 0; k < 9; k++) {
        let column = home.xz + vec2<i32>(k % 3 - 1, k / 3 - 1);
        let slot = shadow_grid.slots[(column.x & 15) + (column.y & 15) * 16];
        if slot.x != column.x || slot.y != column.y {
            continue;
        }
        // The column's bits for home.y - 1, home.y, home.y + 1 (0 outside
        // the world), spread to every third bit.
        let levels = (((bitcast<u32>(slot.w) >> 16u) << 2u) >> u32(home.y + 1)) & 7u;
        let spread = (levels & 1u) | ((levels & 2u) << 2u) | ((levels & 4u) << 4u);
        mask |= spread << u32(k % 3 + (k / 3) * 9);
    }
    return mask;
}

/// RIS over emitter points around the surface, then visibility reuse.
fn initial_reservoir(pos: vec3<f32>, normal: vec3<f32>, seed: u32) -> Reservoir {
    var r = empty_reservoir();
    r.m = f32(RESTIR_CANDIDATES);
    let home = vec3<i32>(
        i32(floor(pos.x)) >> 4u,
        i32(floor(pos.y)) >> 4u,
        i32(floor(pos.z)) >> 4u,
    );
    // Bit c: neighbouring subchunk c holds emitters (most are empty). A
    // mask instead of a compacted list keeps everything in registers.
    let mask = emitter_subchunks(home);
    var total = 0u;
    for (var rest = mask; rest != 0u; rest &= rest - 1u) {
        total += emitter_count(home, i32(firstTrailingBit(rest))).y;
    }
    if total == 0u {
        // No emitters around: an empty reservoir (M = 0) that the reuse
        // passes skip at once.
        r.m = 0.0;
        return r;
    }
    var rng = pcg(seed);
    // Stratified candidates: each is uniform over all `total` emitters (the
    // source pdf, then a uniform point in its block), and they come out
    // sorted, so one walk over the non-empty subchunks serves them all.
    let offset = unit_float(rng);
    var bits = mask;
    var c = i32(firstTrailingBit(bits));
    var found = emitter_count(home, c);
    var before = 0u;
    for (var k = 0; k < RESTIR_CANDIDATES; k++) {
        let pick = min(u32((f32(k) + offset) / f32(RESTIR_CANDIDATES) * f32(total)), total - 1u);
        while pick >= before + found.y && bits != 0u {
            before += found.y;
            bits &= bits - 1u;
            c = i32(firstTrailingBit(bits));
            found = emitter_count(home, c);
        }
        let word = shadow_bits[found.x + 1u + (pick - before)];
        let chunk = (home + subchunk_offset(c)).xz;
        rng = pcg(rng);
        let jx = unit_float(rng);
        rng = pcg(rng);
        let jy = unit_float(rng);
        rng = pcg(rng);
        let jz = unit_float(rng);
        // A point inside the glowing cube, so reuse integrates its whole
        // extent (soft shadows, no point-light singularity).
        let local = vec3<i32>(i32(word & 15u), i32((word >> 8u) & 255u), i32((word >> 4u) & 15u));
        var candidate = empty_reservoir();
        candidate.point = vec3<f32>(f32(chunk.x * 16 + local.x), f32(local.y), f32(chunk.y * 16 + local.z))
            + vec3<f32>(0.5) + (vec3<f32>(jx, jy, jz) - vec3<f32>(0.5)) * 0.9;
        candidate.color = (word >> 16u) & 0xfffu;
        let weight = target_pdf(candidate, pos, normal) * f32(total);
        rng = pcg(rng);
        reservoir_update(&r, candidate.point, candidate.color, weight, unit_float(rng));
    }
    reservoir_finalize(&r, pos, normal);
    if r.w > 0.0 && !emitter_visible(pos, normal, r.point) {
        r.w = 0.0;
    }
    return r;
}

/// Merges the reservoir this surface had last frame.
fn temporal_reuse(current: Reservoir, surface: vec4<f32>, metadata: vec4<f32>, seed: u32, size: vec2<i32>) -> Reservoir {
    if gi.reset != 0u {
        return current;
    }
    let pos = surface.xyz;
    let normal = AXIS_NORMALS[u32(surface.w) - 1u];
    let clip = gi.prev_view_proj * vec4<f32>(pos, 1.0);
    if clip.w <= 0.0 {
        return current;
    }
    let ndc = clip.xy / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let q = vec2<i32>(round(uv * vec2<f32>(size) - vec2<f32>(0.25)));
    if any(q < vec2<i32>(0)) || any(q >= size) {
        return current;
    }
    let old_geometry = geometry_prev_at(q);
    let prev_distance = length(pos - gi.prev_camera_pos);
    if !same_plane(metadata.xy, old_geometry.xy, plane_tolerance(pos))
        || abs(prev_distance - old_geometry.z) > max(0.15, prev_distance * 0.08) {
        return current;
    }
    var prev = load_reservoir(textureLoad(reservoir_pos_prev, q, 0), textureLoad(reservoir_meta_prev, q, 0).r);
    // The emitter was removed since.
    if prev.color != 0u && !cell_filled(vec3<i32>(floor(prev.point))) {
        prev.w = 0.0;
    }
    prev.m = min(prev.m, RESTIR_TEMPORAL_CAP * current.m);
    var r = empty_reservoir();
    var rng = pcg(seed ^ 0x9e3779b9u);
    reservoir_merge(&r, current, pos, normal, unit_float(rng));
    rng = pcg(rng);
    reservoir_merge(&r, prev, pos, normal, unit_float(rng));
    reservoir_finalize(&r, pos, normal);
    return r;
}

/// Initial candidates plus temporal reuse for sample `h`; writes its
/// reservoir. `surface` is empty (w = 0) where GI is off.
fn restir_begin(h: vec2<i32>, surface: vec4<f32>, metadata: vec4<f32>) {
    var r = empty_reservoir();
    if surface.w > 0.5 && length(surface.xyz - uniforms.camera_pos) <= GI_TRACE_RANGE {
        let normal = AXIS_NORMALS[u32(surface.w) - 1u];
        let seed = pcg(u32(h.x) * 73856093u ^ u32(h.y) * 19349663u ^ gi.frame * 83492791u);
        let size = vec2<i32>(textureDimensions(raw_out));
        r = temporal_reuse(initial_reservoir(surface.xyz, normal, seed), surface, metadata, seed, size);
    }
    store_reservoir(h, r);
}

/// One spatial reuse iteration at sample `h`; returns the merged reservoir
/// and the surface it was evaluated for (w = 0: none).
fn spatial_reuse(h: vec2<i32>, salt: u32) -> Reservoir {
    let size = half_size();
    // Empty (M = 0): no emitters around, nothing to reuse.
    let packed = textureLoad(reservoir_meta_in, h, 0).r;
    if (packed >> 12u) == 0u {
        return empty_reservoir();
    }
    let g = geometry_at(h);
    let center = load_reservoir(textureLoad(reservoir_pos_in, h, 0), packed);
    if g.x < 0.5 {
        return center;
    }
    let pos = world_at(h * 2, vec2<i32>(uniforms.screen_size)).xyz;
    let normal = AXIS_NORMALS[u32(g.x) - 1u];
    var rng = pcg(u32(h.x) * 2654435761u ^ u32(h.y) * 40503u ^ gi.frame * 2246822519u ^ salt);
    var r = empty_reservoir();
    reservoir_merge(&r, center, pos, normal, unit_float(rng));
    for (var k = 0; k < RESTIR_SPATIAL_TAPS; k++) {
        rng = pcg(rng);
        let radius = RESTIR_SPATIAL_RADIUS * sqrt(unit_float(rng));
        rng = pcg(rng);
        let angle = unit_float(rng) * 6.2831853;
        let q = h + vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * radius));
        if any(q < vec2<i32>(0)) || any(q >= size) || all(q == h) {
            continue;
        }
        let tap_packed = textureLoad(reservoir_meta_in, q, 0).r;
        if (tap_packed >> 12u) == 0u {
            continue;
        }
        let tap = geometry_at(q);
        // Same facing (axis normals) and a similar depth.
        if abs(tap.x - g.x) >= 0.5 || abs(tap.z - g.z) > RESTIR_DEPTH_TOLERANCE * g.z {
            continue;
        }
        let neighbour = load_reservoir(textureLoad(reservoir_pos_in, q, 0), tap_packed);
        rng = pcg(rng);
        reservoir_merge(&r, neighbour, pos, normal, unit_float(rng));
    }
    reservoir_finalize(&r, pos, normal);
    return r;
}

fn trace_sample(surface: vec4<f32>, h: vec2<i32>) -> vec3<f32> {
    let ni = u32(surface.w) - 1u;
    let normal = AXIS_NORMALS[ni];
    let tangent = AXIS_TANGENTS[ni];
    let bitangent = cross(normal, tangent);
    let origin = surface.xyz + normal * 0.03;
    // Golden-ratio steps decorrelate successive frames.
    let frame = f32(gi.frame % 64u);
    let n1 = fract(ign(vec2<f32>(h)) + frame * 0.618034);
    let n2 = fract(ign(vec2<f32>(h) + vec2<f32>(37.0, 17.0)) + frame * 0.754878);
    var irradiance = vec3<f32>(0.0);
    for (var k = 0; k < GI_RAYS; k++) {
        // Cosine-weighted hemisphere, stratified between the rays.
        let u = fract(n2 + f32(k) / f32(GI_RAYS));
        let up = sqrt(1.0 - u);
        let side = sqrt(u);
        let angle = (n1 + f32(k) / f32(GI_RAYS)) * 6.2831853;
        let dir = normalize(normal * up + (tangent * cos(angle) + bitangent * sin(angle)) * side);
        let hit = trace_voxel(origin, dir, GI_MAX_T, GI_STEPS);
        if hit.found {
            let fade = 1.0 - smoothstep(GI_MAX_T * 0.5, GI_MAX_T, hit.t);
            irradiance += gi_hit_radiance(hit, origin, dir, fract(n1 * 3.7 + n2)) * fade;
        }
    }
    // Emitter light is added separately, by ReSTIR (`direct_in`).
    return irradiance * (0.8 / f32(GI_RAYS));
}

/// Surface of half-resolution sample `h`, or none (w = 0) where GI is off
/// or out of range.
fn gi_surface(h: vec2<i32>) -> vec4<f32> {
    var surface = surface_at(h * 2, vec2<i32>(uniforms.screen_size));
    let grid_on = (shadow_grid.params.x > 0.5 || shadow_grid.params.w > 0.5) && uniforms.is_underwater < 0.5;
    if surface.w > 0.5 && (!grid_on || length(surface.xyz - uniforms.camera_pos) > CACHE_RANGE) {
        surface.w = 0.0;
    }
    return surface;
}

fn surface_metadata(surface: vec4<f32>, h: vec2<i32>) -> vec4<f32> {
    if surface.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let normal = AXIS_NORMALS[u32(surface.w) - 1u];
    let plane = plane_of(surface);
    // The exact atlas layer from the depth prepass where it drew this
    // sample, the shadow grid's per-column estimate elsewhere.
    let code = u32(textureLoad(scene_depth, h * 2, 0).g);
    let layer = select(surface_material_layer(surface.xyz, normal), (code >> 3u) + 1u, (code & 7u) != 0u);
    return vec4<f32>(plane, length(surface.xyz - uniforms.camera_pos), f32(layer));
}

/// Checkerboard tracing: each invocation owns two horizontally adjacent
/// samples, writes the geometry of both and traces only one, alternating
/// every frame and row. The other sample gets no new ray this frame (raw
/// alpha 0) and keeps its history. Choosing by row and frame rather than
/// per lane keeps every lane of a warp on the same code path.
@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(raw_out));
    let pair = vec2<i32>(id.xy);
    if pair.y >= size.y || pair.x * 2 >= size.x {
        return;
    }
    let shift = i32((id.y + gi.frame) & 1u);
    let traced = vec2<i32>(pair.x * 2 + shift, pair.y);
    let skipped = vec2<i32>(pair.x * 2 + 1 - shift, pair.y);
    if skipped.x < size.x {
        let surface = gi_surface(skipped);
        let metadata = surface_metadata(surface, skipped);
        textureStore(geometry_out, skipped, pack_geometry(metadata));
        textureStore(raw_out, skipped, vec4<f32>(0.0));
        // Every sample keeps a reservoir, traced this frame or not, so
        // spatial reuse stays dense.
        restir_begin(skipped, surface, metadata);
    }
    if traced.x < size.x {
        let surface = gi_surface(traced);
        let metadata = surface_metadata(surface, traced);
        var raw = vec4<f32>(0.0);
        if surface.w > 0.5 && length(surface.xyz - uniforms.camera_pos) <= GI_TRACE_RANGE {
            raw = vec4<f32>(trace_sample(surface, traced), 1.0);
        }
        textureStore(geometry_out, traced, pack_geometry(metadata));
        textureStore(raw_out, traced, raw);
        restir_begin(traced, surface, metadata);
    }
}

// ── 1b. ReSTIR spatial reuse and shading ─────────────────────────────── //

/// First spatial iteration.
@compute @workgroup_size(8, 8)
fn restir_spatial(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = vec2<i32>(id.xy);
    if any(h >= half_size()) {
        return;
    }
    let r = spatial_reuse(h, 0x51u);
    store_reservoir(h, r);
}

/// Second spatial iteration; keeps the result for next frame's temporal
/// reuse and shades the samples traced this frame with one shadow ray.
@compute @workgroup_size(8, 8)
fn restir_final(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = vec2<i32>(id.xy);
    if any(h >= half_size()) {
        return;
    }
    let r = spatial_reuse(h, 0xa7u);
    store_reservoir(h, r);
    var direct = vec3<f32>(0.0);
    let traced = (h.x & 1) == i32((u32(h.y) + gi.frame) & 1u);
    let g = geometry_at(h);
    if traced && g.x > 0.5 && r.w > 0.0 {
        let pos = world_at(h * 2, vec2<i32>(uniforms.screen_size)).xyz;
        let normal = AXIS_NORMALS[u32(g.x) - 1u];
        if emitter_visible(pos, normal, r.point) {
            direct = emitter_irradiance(r.point, emitter_color(r.color), pos, normal) * r.w;
        }
    }
    textureStore(direct_out, h, vec4<f32>(direct, 1.0));
}

// ── 2. Temporal accumulation ─────────────────────────────────────────── //

/// This frame's noisy estimate of sample `q`: traced bounce light plus the
/// ReSTIR emitter light (alpha 0: not traced this frame).
fn raw_at(q: vec2<i32>) -> vec4<f32> {
    let raw = textureLoad(raw_in, q, 0);
    if raw.a <= 0.0 {
        return raw;
    }
    return vec4<f32>(raw.rgb + textureLoad(direct_in, q, 0).rgb, raw.a);
}

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = half_size();
    let h = vec2<i32>(id.xy);
    if any(h >= size) {
        return;
    }
    let g = geometry_at(h);
    let raw = raw_at(h);
    if g.x < 0.5 {
        textureStore(history_out, h, vec4<f32>(0.0));
        textureStore(variance_out, h, vec4<f32>(0.0));
        return;
    }
    var history = vec3<f32>(0.0);
    var length_prev = 0.0;
    var variance = 0.0;
    var confidence = 0.0;
    let pos = world_at(h * 2, vec2<i32>(uniforms.screen_size)).xyz;
    if gi.reset == 0u {
        // Where this surface was on screen last frame, in half-res texels.
        let clip = gi.prev_view_proj * vec4<f32>(pos, 1.0);
        if clip.w > 0.0 {
            let ndc = clip.xy / clip.w;
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            // Sample centres sit at the top-left full-res pixel of each 2×2.
            let p = uv * vec2<f32>(size) - vec2<f32>(0.25);
            let base = vec2<i32>(floor(p));
            let f = p - floor(p);
            let tolerance = plane_tolerance(pos);
            // Geometry stores the distance to the camera of its own frame:
            // compare with this point's distance to last frame's camera, or
            // every surface fails the test as soon as the camera moves.
            let prev_distance = length(pos - gi.prev_camera_pos);
            var sum = vec4<f32>(0.0);
            var variance_sum = vec4<f32>(0.0);
            var weight = 0.0;
            for (var i = 0; i < 4; i++) {
                let o = vec2<i32>(i & 1, i >> 1);
                let q = base + o;
                if any(q < vec2<i32>(0)) || any(q >= size) {
                    continue;
                }
                let old_geometry = geometry_prev_at(q);
                // Taps lie up to a texel from the reprojected point, which
                // on grazing faces is several tenths of a block of distance;
                // the plane test already pins the face, this only rejects
                // coplanar faces seen across an occluder.
                let same_depth = abs(prev_distance - old_geometry.z) <= max(0.15, prev_distance * 0.08);
                let same_material = abs(g.w - old_geometry.w) < 0.5;
                if !same_plane(g.xy, old_geometry.xy, tolerance) || !same_depth || !same_material {
                    continue;
                }
                let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
                sum += textureLoad(history_prev, q, 0) * w;
                variance_sum += textureLoad(variance_prev, q, 0) * w;
                weight += w;
            }
            if weight > 0.05 {
                history = sum.rgb / weight;
                length_prev = sum.a / weight;
                let variance_history = variance_sum / weight;
                variance = variance_history.r;
                confidence = variance_history.a;
            }
        }
    }
    // This frame's traced samples on the same face plane and material:
    // mean and spread, used to seed disoccluded samples, to clip stale
    // history and to tame fireflies.
    let tolerance_here = plane_tolerance(pos);
    var raw_sum = vec3<f32>(0.0);
    var raw_sum2 = vec3<f32>(0.0);
    var neighborhood_count = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = h + vec2<i32>(x, y);
            if any(q < vec2<i32>(0)) || any(q >= size) {
                continue;
            }
            let tap_geometry = geometry_at(q);
            let tap_raw = raw_at(q);
            if tap_raw.a <= 0.0 || abs(g.w - tap_geometry.w) >= 0.5
                || !same_plane(g.xy, tap_geometry.xy, tolerance_here) {
                continue;
            }
            let v = firefly_clamp(tap_raw.rgb);
            raw_sum += v;
            raw_sum2 += v * v;
            neighborhood_count += 1.0;
        }
    }
    let raw_mean = raw_sum / max(neighborhood_count, 1.0);
    let raw_sigma = sqrt(max(raw_sum2 / max(neighborhood_count, 1.0) - raw_mean * raw_mean, vec3<f32>(0.0)));

    if length_prev <= 0.0 && neighborhood_count > 0.0 {
        // Disoccluded: start from the neighbourhood average instead of one
        // noisy sample (or nothing, on a checkerboard-skipped sample).
        history = raw_mean;
        length_prev = min(neighborhood_count * 0.5, 2.0);
        variance = dot(raw_sigma * raw_sigma, vec3<f32>(0.299, 0.587, 0.114));
        confidence = SEED_CONFIDENCE;
    }

    if raw.a < 0.5 {
        // Checkerboard or outside the direct trace range: retain valid
        // history while confidence slowly decays.
        textureStore(history_out, h, vec4<f32>(history, length_prev));
        textureStore(variance_out, h, vec4<f32>(variance, 0.0, 0.0, confidence * 0.995));
        return;
    }
    // Clip reprojected history to a box around this frame's neighbourhood,
    // widened by its spread and the measured variance so real high-contrast
    // GI survives. Too few taps say nothing reliable: keep the history.
    if neighborhood_count >= 3.0 && length_prev > 0.0 {
        let margin = vec3<f32>(2.0 * sqrt(max(variance, 0.0)) + 0.03);
        let box_min = raw_mean - raw_sigma * CLIP_SIGMAS - margin;
        let box_max = raw_mean + raw_sigma * CLIP_SIGMAS + margin;
        history = clamp(history, box_min, box_max);
    }
    // Only an absolute firefly cap: a cap relative to the history would
    // bias long (still) histories darker than short (moving) ones.
    let fresh = firefly_clamp(raw.rgb);
    let length_now = min(select(0.0, length_prev, length_prev > 0.0) + 1.0, MAX_HISTORY);
    let color = mix(history, fresh, 1.0 / length_now);
    let luminance_delta = dot(fresh - history, vec3<f32>(0.299, 0.587, 0.114));
    variance = mix(variance, luminance_delta * luminance_delta, 1.0 / length_now);
    confidence = min(confidence + CONFIDENCE_STEP, 1.0);
    textureStore(history_out, h, vec4<f32>(color, length_now));
    textureStore(variance_out, h, vec4<f32>(variance, 0.0, 0.0, confidence));
}

/// Caps one sample's luminance, keeping its colour.
fn firefly_clamp(c: vec3<f32>) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    return c * min(1.0, MAX_SAMPLE_LUMA / max(luma, 1e-4));
}

// ── 3. Edge-aware à-trous filter ─────────────────────────────────────── //

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) id: vec3<u32>) {
    atrous_filter(vec2<i32>(id.xy), false);
}

/// The last à-trous pass. Samples left without any estimate (beyond the
/// trace range, fresh disocclusions) get the irradiance cache instead,
/// stored premultiplied with the cache confidence negated in alpha, so the
/// terrain pass blends them with its plane-checked bilinear upsampling
/// rather than running the 8-cell cache lookup (with 24 voxel visibility
/// probes) itself for every such full-resolution pixel. `update_cache`
/// treats alpha <= 0 as no estimate, as before.
@compute @workgroup_size(8, 8)
fn atrous_final(@builtin(global_invocation_id) id: vec3<u32>) {
    atrous_filter(vec2<i32>(id.xy), true);
}

fn atrous_filter(h: vec2<i32>, final_pass: bool) {
    let size = half_size();
    if any(h >= size) {
        return;
    }
    let g = geometry_at(h);
    if g.x < 0.5 {
        textureStore(filter_out, h, vec4<f32>(0.0));
        return;
    }
    let position = world_at(h * 2, vec2<i32>(uniforms.screen_size)).xyz;
    let tolerance = plane_tolerance(position);
    let center = textureLoad(filter_in, h, 0);
    let center_variance = textureLoad(variance_prev, h, 0);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    var confidence_sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = h + vec2<i32>(x, y) * gi.step;
            if any(q < vec2<i32>(0)) || any(q >= size) {
                continue;
            }
            let tap_geometry = geometry_at(q);
            if !same_plane(g.xy, tap_geometry.xy, tolerance)
                || abs(g.w - tap_geometry.w) >= 0.5
                || abs(g.z - tap_geometry.z) > max(0.08, tolerance * 1.5) {
                continue;
            }
            // Alpha 0: no estimate yet (fresh, untraced sample).
            let tap = textureLoad(filter_in, q, 0);
            if tap.a <= 0.0 {
                continue;
            }
            // B-spline-like 3×3 kernel: 1/4, 1/2, 1/4 per axis.
            let tap_variance = textureLoad(variance_prev, q, 0);
            let variance_scale = sqrt(max(center_variance.r + tap_variance.r, 1e-5));
            let center_luma = dot(center.rgb, vec3<f32>(0.299, 0.587, 0.114));
            let tap_luma = dot(tap.rgb, vec3<f32>(0.299, 0.587, 0.114));
            // Young samples (fresh history while moving) are mostly noise:
            // let them blend across larger luminance differences.
            let youth = 1.0 + SPATIAL_BOOST * (1.0 - clamp(center_variance.a, 0.0, 1.0));
            let color_weight = exp(-abs(center_luma - tap_luma) / ((2.0 * variance_scale + 0.02) * youth));
            let w = select(0.5, 1.0, x == 0)
                * select(0.5, 1.0, y == 0)
                * color_weight
                * max(tap_variance.a, 0.05);
            sum += tap.rgb * w;
            confidence_sum += tap_variance.a * w;
            weight += w;
        }
    }
    if weight <= 0.0 {
        if final_pass {
            let cached = cache_sample(position, AXIS_NORMALS[u32(g.x) - 1u]);
            textureStore(filter_out, h, vec4<f32>(cached.rgb * cached.a, -cached.a));
            return;
        }
        textureStore(filter_out, h, vec4<f32>(center.rgb, 0.0));
        return;
    }
    textureStore(filter_out, h, vec4<f32>(sum / weight, confidence_sum / weight));
}

/// Builds the dynamic cache from temporally filtered visible surfaces. Cells
/// outside the current view retain their world-space value with decaying
/// confidence; newly visible cells get a direct-light seed until GI converges.
@compute @workgroup_size(4, 4, 4)
fn update_cache(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec3<i32>(textureDimensions(cache_prev));
    let cell = vec3<i32>(id);
    if any(cell >= size) {
        return;
    }
    let world_pos = gi.cache_origin + vec3<f32>(cell) * gi.cache_spacing;
    var value = vec4<f32>(0.0);
    var direction_value = vec4<f32>(0.0);

    if gi.reset == 0u {
        let old_cell = vec3<i32>(round((world_pos - gi.prev_cache_origin) / gi.cache_spacing));
        if all(old_cell >= vec3<i32>(0)) && all(old_cell < size) {
            value = textureLoad(cache_prev, old_cell, 0);
            direction_value = textureLoad(cache_direction_prev, old_cell, 0);
            value.a *= CACHE_DECAY;
        }
    }

    let clip = uniforms.view_proj * vec4<f32>(world_pos, 1.0);
    if clip.w > 0.0 {
        let ndc = clip.xy / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) {
            let h = vec2<i32>(uv * uniforms.screen_size * 0.5);
            let h_size = half_size();
            if all(h >= vec2<i32>(0)) && all(h < h_size) {
                let surface = world_at(h * 2, vec2<i32>(uniforms.screen_size));
                let metadata = geometry_at(h);
                if surface.w > 0.5 && metadata.x > 0.5 && metadata.w > 0.5
                    && distance(surface.xyz, world_pos) <= gi.cache_spacing * 0.9 {
                    let filtered = textureLoad(cache_current, h, 0);
                    let confidence = textureLoad(variance_current, h, 0).a;
                    if filtered.a > 0.0 && confidence > 0.05
                        && metadata.z <= GI_TRACE_RANGE {
                        value = vec4<f32>(filtered.rgb, confidence);
                    } else {
                        var hit: VoxelHit;
                        hit.found = true;
                        hit.t = 0.0;
                        hit.normal = AXIS_NORMALS[u32(metadata.x) - 1u];
                        hit.layer = u32(metadata.w) - 1u;
                        let jitter = fract(ign(vec2<f32>(cell.xz)) + f32(gi.frame) * 0.618034);
                        let radiance = gi_hit_radiance(hit, surface.xyz, vec3<f32>(0.0), jitter) * 0.8;
                        value = vec4<f32>(radiance, 0.2);
                    }
                    // The surface's normal and plane offset from the cell
                    // centre, for the visibility test of `cache_cell_visible`.
                    let surface_normal = AXIS_NORMALS[u32(metadata.x) - 1u];
                    direction_value = vec4<f32>(surface_normal, dot(surface_normal, surface.xyz - world_pos));
                }
            }
        }
    }

    value = vec4<f32>(clamp(value.rgb, vec3<f32>(0.0), vec3<f32>(32.0)), value.a);
    textureStore(cache_out, cell, value);
    textureStore(cache_direction_out, cell, direction_value);
}

// ── 5. Reflections ───────────────────────────────────────────────────── //
//
// The terrain shader's environment reflection used to trace its voxel ray
// in the fragment shader; the tracer's registers slowed the whole terrain
// pass down (about 1.5 ms at 1080p). Here one ray per half-resolution
// sample follows the face's mirror direction, jittered within the
// material's roughness lobe every frame, and `reflect_temporal`
// accumulates the hits. The terrain shader upsamples the result on the
// same face plane and adds the sky for the share of rays that missed, with
// its own normal-mapped direction.

/// Mirror strength below which a sample traces no ray (the terrain shader
/// skips reflections below 0.012 with its mapped normal; a little margin).
const REFLECTION_TRACE_STRENGTH: f32 = 0.008;
const REFLECTION_ROUGHNESS_MARGIN: f32 = 0.25;

struct ReflectionMaterial {
    roughness: f32,
    f0: vec3<f32>,
};

/// Average roughness and F0 of an atlas layer: its 1×1 mip (the terrain
/// shader uses the per-texel values; a ray only needs the lobe width).
fn reflection_material(layer: u32) -> ReflectionMaterial {
    let tile_lod = log2(f32(textureDimensions(texture_atlas, 0).x));
    let pbr = textureSampleLevel(texture_atlas, texture_sampler, vec2<f32>(0.5), i32(layer + PBR_LAYER_OFFSET), tile_lod);
    let albedo = textureSampleLevel(texture_atlas, texture_sampler, vec2<f32>(0.5), i32(layer), tile_lod).rgb;
    var m: ReflectionMaterial;
    m.roughness = clamp(pbr.b, 0.18, 1.0);
    m.f0 = mix(vec3<f32>(0.04), albedo, pbr.a);
    return m;
}

/// Whether the block column at `pos` is within the drawn (2r+1)² chunk square
/// (`collect_visible_columns` in render.rs).
fn column_rendered(pos: vec3<f32>) -> bool {
    let camera_chunk = vec2<i32>(floor(uniforms.camera_pos.xz / 16.0));
    let d = vec2<i32>(floor(pos.xz / 16.0)) - camera_chunk;
    let r = i32(uniforms.render_radius);
    return max(abs(d.x), abs(d.y)) <= r;
}

@compute @workgroup_size(8, 8)
fn reflect_trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = vec2<i32>(id.xy);
    if any(h >= half_size()) {
        return;
    }
    let g = geometry_at(h);
    var result = vec4<f32>(0.0);
    if g.x > 0.5 && g.w > 0.5 && g.z < REFLECTION_RANGE {
        let pos = world_at(h * 2, vec2<i32>(uniforms.screen_size)).xyz;
        let normal = AXIS_NORMALS[u32(g.x) - 1u];
        let view_dir = normalize(uniforms.camera_pos - pos);
        let m = reflection_material(u32(g.w) - 1u);
        let n_dot_v = clamp(dot(normal, view_dir), 0.001, 1.0);
        // Single texels are glossier than the layer's average: test with a
        // smoother surface so no texel the terrain shader reflects on is
        // left without a ray (it would see open sky instead of its
        // surroundings).
        let test_roughness = max(min(m.roughness, REFLECTION_MAX_ROUGHNESS) - REFLECTION_ROUGHNESS_MARGIN, 0.18);
        let fresnel = fresnel_rough(m.f0, n_dot_v, test_roughness);
        let gloss = (1.0 - test_roughness) * (1.0 - test_roughness);
        if max(fresnel.r, max(fresnel.g, fresnel.b)) * gloss > REFLECTION_TRACE_STRENGTH {
            let alpha = m.roughness * m.roughness;
            let frame = f32(gi.frame % 64u);
            let n1 = fract(ign(vec2<f32>(h)) + frame * 0.618034);
            let n2 = fract(ign(vec2<f32>(h) + vec2<f32>(37.0, 17.0)) + frame * 0.754878);
            let n3 = fract(n1 * 7.31 + n2 * 3.17);
            // The terrain shader's wobble lobe, plus a little spread for the
            // normal maps the face plane does not see.
            var dir = reflect(-view_dir, normal);
            dir = normalize(dir + (vec3<f32>(n1, n2, n3) - 0.5) * (alpha * 0.35 + 0.06));
            dir = normalize(dir + normal * max(0.0, 0.05 - dot(dir, normal)));
            let rough = m.roughness >= REFLECTION_ROUGH;
            let origin = pos + normal * 0.03;
            let hit = trace_voxel(
                origin,
                dir,
                select(REFLECTION_MAX_T, REFLECTION_ROUGH_MAX_T, rough),
                select(REFLECTION_STEPS, REFLECTION_ROUGH_STEPS, rough),
            );
            // Alpha: ±(1 + roughness), positive for a hit, so the temporal
            // pass needs no atlas lookup; 0 = no ray traced.
            result = vec4<f32>(0.0, 0.0, 0.0, -1.0 - m.roughness);
            // Terrain outside the drawn chunk square is not on screen, so
            // it is not reflected either (the ray leaves for the sky).
            let drawn = column_rendered(origin + dir * hit.t - hit.normal * 0.01);
            if hit.found && drawn {
                result = vec4<f32>(firefly_clamp(hit_radiance(hit, origin, dir)), 1.0 + m.roughness);
            } else if hit.exhausted && drawn {
                // Out of steps in a tight space: not open sky. A black hit
                // keeps the terrain pass from filling it with sky colour,
                // which showed as bright spots in cave corners.
                result = vec4<f32>(0.0, 0.0, 0.0, 1.0 + m.roughness);
            }
        }
    }
    textureStore(refl_raw_out, h, result);
}

/// A raw reflection sample as radiance and hit coverage (see `reflect_trace`).
fn reflection_value(raw: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(raw.rgb, select(0.0, 1.0, raw.a > 0.0));
}

@compute @workgroup_size(8, 8)
fn reflect_temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = half_size();
    let h = vec2<i32>(id.xy);
    if any(h >= size) {
        return;
    }
    let raw = textureLoad(refl_raw_in, h, 0);
    // No ray here (no surface, out of range, or too matte to reflect).
    if raw.a == 0.0 {
        textureStore(refl_history_out, h, vec4<f32>(0.0));
        return;
    }
    let current = reflection_value(raw);
    let roughness = abs(raw.a) - 1.0;
    let g = geometry_at(h);
    let pos = world_at(h * 2, vec2<i32>(uniforms.screen_size)).xyz;
    let tolerance = plane_tolerance(pos);

    // This frame's rays around the sample: the box the history may stay in.
    var lo = current;
    var hi = current;
    for (var i = 0; i < 4; i++) {
        let q = clamp(h + array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1))[i],
            vec2<i32>(0), size - vec2<i32>(1));
        let tap = textureLoad(refl_raw_in, q, 0);
        if tap.a != 0.0 {
            let v = reflection_value(tap);
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }

    var result = current;
    if gi.reset == 0u {
        let clip = gi.prev_view_proj * vec4<f32>(pos, 1.0);
        if clip.w > 0.0 {
            let ndc = clip.xy / clip.w;
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            let p = uv * vec2<f32>(size) - vec2<f32>(0.25);
            let base = vec2<i32>(floor(p));
            let f = p - floor(p);
            let prev_distance = length(pos - gi.prev_camera_pos);
            var sum = vec4<f32>(0.0);
            var weight = 0.0;
            for (var i = 0; i < 4; i++) {
                let o = vec2<i32>(i & 1, i >> 1);
                let q = base + o;
                if any(q < vec2<i32>(0)) || any(q >= size) {
                    continue;
                }
                let old_geometry = geometry_prev_at(q);
                let same_depth = abs(prev_distance - old_geometry.z) <= max(0.15, prev_distance * 0.08);
                if !same_plane(g.xy, old_geometry.xy, tolerance) || !same_depth
                    || abs(g.w - old_geometry.w) >= 0.5 {
                    continue;
                }
                let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
                sum += textureLoad(refl_history_prev, q, 0) * w;
                weight += w;
            }
            if weight > 0.05 {
                // Rough lobes average many jittered frames; sharp
                // reflections keep a short history so they follow the view
                // without smearing.
                let keep = mix(0.6, 0.9, smoothstep(0.2, 0.6, roughness));
                let margin = (hi - lo) * 0.25 + vec4<f32>(0.02);
                result = mix(current, clamp(sum / weight, lo - margin, hi + margin), keep);
            }
        }
    }
    textureStore(refl_history_out, h, result);
}
