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
// Direct light from light-emitting blocks is added in `trace` too: each
// traced sample picks one emitter by resampled importance sampling (RIS)
// among a few random candidates from the 3×3 chunk columns around it and
// traces one shadow ray to it (`sample_lights`). The terrain shader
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

/// Surface metadata: x = normal index + 1, y = plane offset, z = linear depth,
/// w = material atlas layer + 1 (0 = no surface).
@group(0) @binding(7) var geometry_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var geometry: texture_2d<f32>;
@group(0) @binding(9) var geometry_prev: texture_2d<f32>;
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
/// Final filtered GI and current geometry/variance, read by `update_cache`.
@group(0) @binding(21) var cache_current: texture_2d<f32>;
@group(0) @binding(22) var variance_current: texture_2d<f32>;
@group(0) @binding(23) var cache_direction_out: texture_storage_3d<rgba16float, write>;

/// Rays per sample per frame. One is enough: the temporal accumulation and
/// the à-trous filter average far more than a few rays per frame would.
const GI_RAYS: i32 = 1;
/// Longest history in new samples. With checkerboard tracing a sample gets
/// a new ray every second frame, so this spans 32 frames.
const MAX_HISTORY: f32 = 16.0;
const GI_TRACE_RANGE: f32 = 44.0;
const CACHE_RANGE: f32 = 60.0;
const CACHE_DECAY: f32 = 0.97;

// Light lists in the shadow-grid bits buffer (`column_lights` in
// src/render/shadow_grid.rs): per slot a count, then packed lights.
const LIGHTS_OFFSET: u32 = 2428932u;
const LIGHT_SLOT_WORDS: u32 = 512u;
const LIGHT_SUBCHUNK_WORDS: u32 = 32u;
/// Candidates per sample for the resampled light choice.
const LIGHT_CANDIDATES: i32 = 6;
/// Radiant intensity of a level-15 emitter (radiance × area of a block
/// face), in the units of the terrain's vertex lighting.
const LIGHT_INTENSITY: f32 = 8.0;
/// Emitters reach this many blocks per light level (the window ends the
/// inverse-square tail smoothly, like the flood fill's falloff).
const LIGHT_REACH_PER_LEVEL: f32 = 1.2;
const LIGHT_SHADOW_STEPS: i32 = 48;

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
    let code = textureLoad(scene_depth, clamp(pixel, vec2<i32>(0), size - vec2<i32>(1)), 0).g;
    if code >= 0.5 && code <= 6.5 {
        return vec4<f32>(c.xyz + to_camera * 1e-4, round(code));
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
    return vec4<f32>(c.xyz + to_camera * 1e-4, f32(normal_index(normal) + 1u));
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
    let height = i32(materials & 0xffffu);
    let near_top = cell.y + 2 >= height;
    let layer = select((materials >> 24u) & 0xffu, (materials >> 16u) & 0xffu, near_top || normal.y > 0.5);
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
        let direction = textureLoad(cache_direction_prev, cell, 0).xyz;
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
/// average over the whole segment. Anything beyond the reach counts as lit.
fn sun_probe(pos: vec3<f32>, normal: vec3<f32>, sun: vec3<f32>, jitter: f32) -> f32 {
    let origin = pos + normal * 0.05;
    let span = (SUN_PROBE_REACH - 1.0) / f32(SUN_PROBES);
    for (var i = 0; i < SUN_PROBES; i++) {
        let t = 1.0 + (f32(i) + jitter) * span;
        if cell_filled(vec3<i32>(floor(origin + sun * t))) {
            return 0.0;
        }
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
    // Hits are rarely open to the whole sky; take the ambient down a bit.
    let ambient = fast_global_illumination(hit.normal, sun_dir, day_factor, twilight, 0.75);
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

struct LightSample {
    /// Unshadowed irradiance at the surface.
    irradiance: vec3<f32>,
    /// Point on the emitting block the shadow ray aims at.
    position: vec3<f32>,
};

/// Packed light `word` of chunk column `chunk` (see `pack_light` in
/// shadow_grid.rs), seen from `pos` on a face with normal `normal`. The
/// emitter is a glowing cube: `jitter` picks a point inside it, so the
/// temporal accumulation integrates its whole extent (soft shadows and a
/// correct near field instead of a point light's singularity).
fn light_at(chunk: vec2<i32>, word: u32, pos: vec3<f32>, normal: vec3<f32>, jitter: vec3<f32>) -> LightSample {
    var sample: LightSample;
    let local = vec3<i32>(i32(word & 15u), i32((word >> 8u) & 255u), i32((word >> 4u) & 15u));
    let color = vec3<f32>(
        f32((word >> 16u) & 15u),
        f32((word >> 20u) & 15u),
        f32((word >> 24u) & 15u),
    ) / 15.0;
    sample.position = vec3<f32>(f32(chunk.x * 16 + local.x), f32(local.y), f32(chunk.y * 16 + local.z))
        + vec3<f32>(0.5) + (jitter - vec3<f32>(0.5)) * 0.9;
    let to_light = sample.position - pos;
    let dist2 = dot(to_light, to_light);
    let dist = sqrt(dist2);
    let cos_theta = dot(normal, to_light) / max(dist, 1e-4);
    let level = max(color.r, max(color.g, color.b)) * 15.0;
    let reach = max(level * LIGHT_REACH_PER_LEVEL, 1.0);
    let x = dist / reach;
    let window = clamp(1.0 - x * x * x * x, 0.0, 1.0);
    sample.irradiance = color * (LIGHT_INTENSITY * max(cos_theta, 0.0) * window * window / max(dist2, 0.5));
    return sample;
}

/// Shadowed emitter irradiance at a surface. Candidates are drawn uniformly
/// among all emitters of the 3×3×3 subchunks around the surface; one is
/// kept by resampled importance sampling (RIS) with its unshadowed
/// contribution as the target, then a single shadow ray decides its
/// visibility.
fn sample_lights(pos: vec3<f32>, normal: vec3<f32>, seed: u32) -> vec3<f32> {
    let home = vec3<i32>(
        i32(floor(pos.x)) >> 4u,
        i32(floor(pos.y)) >> 4u,
        i32(floor(pos.z)) >> 4u,
    );
    // Non-empty neighbouring subchunks (most are empty): list base, count
    // and column, compacted so each candidate draw walks only these.
    var bases: array<u32, 27>;
    var counts: array<u32, 27>;
    var chunks: array<vec2<i32>, 27>;
    var cells = 0;
    var total = 0u;
    for (var c = 0; c < 27; c++) {
        let cell = home + vec3<i32>(c % 3 - 1, (c / 3) % 3 - 1, c / 9 - 1);
        if cell.y < 0 || cell.y >= 16 {
            continue;
        }
        let index = (cell.x & 15) + (cell.z & 15) * 16;
        let slot = shadow_grid.slots[index];
        if slot.x != cell.x || slot.y != cell.z {
            continue;
        }
        let base = LIGHTS_OFFSET + u32(index) * LIGHT_SLOT_WORDS + u32(cell.y) * LIGHT_SUBCHUNK_WORDS;
        let count = shadow_bits[base];
        if count == 0u {
            continue;
        }
        bases[cells] = base;
        counts[cells] = count;
        chunks[cells] = cell.xz;
        cells++;
        total += count;
    }
    if total == 0u {
        return vec3<f32>(0.0);
    }
    var rng = seed;
    var chosen: LightSample;
    var chosen_target = 0.0;
    var weight_sum = 0.0;
    for (var k = 0; k < LIGHT_CANDIDATES; k++) {
        rng = pcg(rng);
        var pick = rng % total;
        var c = 0;
        while c + 1 < cells && pick >= counts[c] {
            pick -= counts[c];
            c++;
        }
        let word = shadow_bits[bases[c] + 1u + pick];
        let chunk = chunks[c];
        rng = pcg(rng);
        let jx = unit_float(rng);
        rng = pcg(rng);
        let jy = unit_float(rng);
        rng = pcg(rng);
        let jz = unit_float(rng);
        let candidate = light_at(chunk, word, pos, normal, vec3<f32>(jx, jy, jz));
        // Target: unshadowed luminance; source pdf: 1 / total.
        let target_pdf = dot(candidate.irradiance, vec3<f32>(0.2126, 0.7152, 0.0722));
        let weight = target_pdf * f32(total);
        weight_sum += weight;
        rng = pcg(rng);
        if weight > 0.0 && unit_float(rng) * weight_sum < weight {
            chosen = candidate;
            chosen_target = target_pdf;
        }
    }
    if chosen_target <= 0.0 {
        return vec3<f32>(0.0);
    }
    // Shadow ray to the chosen point; reaching the emitter's own block
    // counts as lit (it is itself in the occupancy grid).
    let origin = pos + normal * 0.03;
    let to_light = chosen.position - origin;
    let dist = length(to_light);
    let dir = to_light / dist;
    let hit = trace_voxel(origin, dir, dist, LIGHT_SHADOW_STEPS);
    if hit.found {
        let cell = vec3<i32>(floor(origin + dir * (hit.t + 1e-3)));
        if any(cell != vec3<i32>(floor(chosen.position))) {
            return vec3<f32>(0.0);
        }
    }
    return chosen.irradiance * (weight_sum / (f32(LIGHT_CANDIDATES) * chosen_target));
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
    let seed = pcg(u32(h.x) * 73856093u ^ u32(h.y) * 19349663u ^ gi.frame * 83492791u);
    return irradiance * (0.8 / f32(GI_RAYS)) + sample_lights(surface.xyz, normal, seed);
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

fn surface_metadata(surface: vec4<f32>) -> vec4<f32> {
    if surface.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let normal = AXIS_NORMALS[u32(surface.w) - 1u];
    let plane = plane_of(surface);
    return vec4<f32>(
        plane,
        length(surface.xyz - uniforms.camera_pos),
        f32(surface_material_layer(surface.xyz, normal)),
    );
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
        textureStore(geometry_out, skipped, surface_metadata(gi_surface(skipped)));
        textureStore(raw_out, skipped, vec4<f32>(0.0));
    }
    if traced.x < size.x {
        let surface = gi_surface(traced);
        var raw = vec4<f32>(0.0);
        if surface.w > 0.5 && length(surface.xyz - uniforms.camera_pos) <= GI_TRACE_RANGE {
            raw = vec4<f32>(trace_sample(surface, traced), 1.0);
        }
        textureStore(geometry_out, traced, surface_metadata(surface));
        textureStore(raw_out, traced, raw);
    }
}

// ── 2. Temporal accumulation ─────────────────────────────────────────── //

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = half_size();
    let h = vec2<i32>(id.xy);
    if any(h >= size) {
        return;
    }
    let g = textureLoad(geometry, h, 0);
    let raw = textureLoad(raw_in, h, 0);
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
            var sum = vec4<f32>(0.0);
            var variance_sum = vec4<f32>(0.0);
            var weight = 0.0;
            for (var i = 0; i < 4; i++) {
                let o = vec2<i32>(i & 1, i >> 1);
                let q = base + o;
                if any(q < vec2<i32>(0)) || any(q >= size) {
                    continue;
                }
                let old_geometry = textureLoad(geometry_prev, q, 0);
                let same_depth = abs(g.z - old_geometry.z) <= max(0.08, tolerance * 1.5);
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
    if raw.a < 0.5 {
        // Checkerboard or outside the direct trace range: retain valid
        // history while confidence slowly decays.
        textureStore(history_out, h, vec4<f32>(history, length_prev));
        textureStore(variance_out, h, vec4<f32>(variance, 0.0, 0.0, confidence * 0.995));
        return;
    }
    // Clip reprojected history to this frame's same-material neighborhood,
    // expanded by its measured variance to preserve real high-contrast GI.
    var neighborhood_min = vec3<f32>(1e20);
    var neighborhood_max = vec3<f32>(-1e20);
    var neighborhood_count = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = h + vec2<i32>(x, y);
            if any(q < vec2<i32>(0)) || any(q >= size) {
                continue;
            }
            let tap_geometry = textureLoad(geometry, q, 0);
            let tap_raw = textureLoad(raw_in, q, 0);
            if tap_raw.a <= 0.0 || abs(g.w - tap_geometry.w) >= 0.5
                || !same_plane(g.xy, tap_geometry.xy, plane_tolerance(pos)) {
                continue;
            }
            neighborhood_min = min(neighborhood_min, tap_raw.rgb);
            neighborhood_max = max(neighborhood_max, tap_raw.rgb);
            neighborhood_count += 1.0;
        }
    }
    if neighborhood_count > 0.0 && length_prev > 0.0 {
        let clip_margin = 2.0 * sqrt(max(variance, 0.0)) + 0.015;
        history = clamp(history, neighborhood_min - vec3<f32>(clip_margin), neighborhood_max + vec3<f32>(clip_margin));
    }
    let length_now = min(select(0.0, length_prev, length_prev > 0.0) + 1.0, MAX_HISTORY);
    let color = mix(history, raw.rgb, 1.0 / length_now);
    let luminance_delta = dot(raw.rgb - history, vec3<f32>(0.299, 0.587, 0.114));
    variance = mix(variance, luminance_delta * luminance_delta, 1.0 / length_now);
    confidence = min(confidence + 1.0 / MAX_HISTORY, 1.0);
    textureStore(history_out, h, vec4<f32>(color, length_now));
    textureStore(variance_out, h, vec4<f32>(variance, 0.0, 0.0, confidence));
}

// ── 3. Edge-aware à-trous filter ─────────────────────────────────────── //

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = half_size();
    let h = vec2<i32>(id.xy);
    if any(h >= size) {
        return;
    }
    let g = textureLoad(geometry, h, 0);
    if g.x < 0.5 {
        textureStore(filter_out, h, vec4<f32>(0.0));
        return;
    }
    let tolerance = plane_tolerance(world_at(h * 2, vec2<i32>(uniforms.screen_size)).xyz);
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
            let tap_geometry = textureLoad(geometry, q, 0);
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
            let color_weight = exp(-abs(center_luma - tap_luma) / (2.0 * variance_scale + 0.02));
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
            direction_value.a *= CACHE_DECAY;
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
                let metadata = textureLoad(geometry, h, 0);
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
                    direction_value = vec4<f32>(AXIS_NORMALS[u32(metadata.x) - 1u], value.a);
                }
            }
        }
    }

    value = vec4<f32>(clamp(value.rgb, vec3<f32>(0.0), vec3<f32>(32.0)), value.a);
    textureStore(cache_out, cell, value);
    textureStore(cache_direction_out, cell, direction_value);
}
