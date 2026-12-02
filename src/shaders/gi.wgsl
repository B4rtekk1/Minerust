// Deferred, denoised one-bounce global illumination.
//
// Like the shadow mask, GI is traced from the resolved depth buffer instead
// of inside the terrain fragment shader, at half resolution (one sample per
// 2×2 pixels, from the pixel at the block's top-left corner):
//
// 1. `trace`    — checkerboard: half of the samples per frame. Reconstructs
//                 the surface (position, axis-aligned normal) and traces
//                 GI_RAYS cosine-distributed ray(s) through the
//                 voxel grid, rotated by a per-pixel, per-frame noise. Writes
//                 the noisy irradiance and the surface's face plane (normal
//                 index and offset) to the geometry target.
// 2. `temporal` — reprojects each sample into the previous frame and blends
//                 it into the history (up to MAX_HISTORY frames). History is
//                 rejected where the previous surface does not match
//                 (disocclusion, a block placed or removed), so it never
//                 ghosts across geometry.
// 3. `atrous`   — three edge-aware à-trous passes (step 1, 2, 4) that only
//                 average samples on the same block face plane, so light
//                 never leaks across block edges.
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
    /// 1 = ignore all history (first frame, resize).
    reset: u32,
    /// À-trous step in half-resolution pixels (per-pass uniform).
    step: i32,
    _pad: vec2<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
/// Nearest-sample depth, full resolution (depth_resolve.wgsl).
@group(0) @binding(1) var scene_depth: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> shadow_bits: array<u32>;
@group(0) @binding(3) var<storage, read> shadow_grid: ShadowGrid;
@group(0) @binding(4) var texture_atlas: texture_2d_array<f32>;
@group(0) @binding(5) var texture_sampler: sampler;
@group(0) @binding(6) var<uniform> gi: GiParams;

/// Face plane per half-resolution sample: x = normal index + 1 (0 = no
/// surface: sky, or out of GI range), y = plane offset dot(normal, position).
/// Two samples are on the same face plane when both match, which is all the
/// filters need; positions come from the depth buffer where required.
@group(0) @binding(7) var geometry_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(8) var geometry: texture_2d<f32>;
@group(0) @binding(9) var geometry_prev: texture_2d<f32>;
/// Noisy irradiance of this frame (rgb).
@group(0) @binding(10) var raw_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var raw_in: texture_2d<f32>;
/// Accumulated irradiance (rgb) and history length in frames (a).
@group(0) @binding(12) var history_prev: texture_2d<f32>;
@group(0) @binding(13) var history_out: texture_storage_2d<rgba16float, write>;
/// À-trous input and output: irradiance (rgb), sample weight (a).
@group(0) @binding(14) var filter_in: texture_2d<f32>;
@group(0) @binding(15) var filter_out: texture_storage_2d<rgba16float, write>;

/// Rays per sample per frame. One is enough: the temporal accumulation and
/// the à-trous filter average far more than a few rays per frame would.
const GI_RAYS: i32 = 1;
/// Longest history in new samples. With checkerboard tracing a sample gets
/// a new ray every second frame, so this spans 32 frames.
const MAX_HISTORY: f32 = 16.0;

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
    let dx = footprint(c.xyz, world_at(pixel - vec2<i32>(1, 0), size), world_at(pixel + vec2<i32>(1, 0), size));
    let dy = footprint(c.xyz, world_at(pixel - vec2<i32>(0, 1), size), world_at(pixel + vec2<i32>(0, 1), size));
    let to_camera = uniforms.camera_pos - c.xyz;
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

/// `hit_radiance` (terrain.wgsl) with the probe instead of a shadow ray.
fn gi_hit_radiance(hit: VoxelHit, origin: vec3<f32>, dir: vec3<f32>, jitter: f32) -> vec3<f32> {
    let pos = origin + dir * hit.t;
    let sun_dir = uniforms.sun_dir;
    let day_factor = clamp(sun_dir.y, 0.0, 1.0);
    let twilight = smoothstep(-0.1, 0.15, sun_dir.y) * smoothstep(0.4, 0.0, sun_dir.y);
    let albedo = textureSampleLevel(texture_atlas, texture_sampler, vec2<f32>(0.5), i32(hit.layer), 16.0).rgb;
    var sun = 0.0;
    let n_dot_l = dot(hit.normal, sun_dir);
    if n_dot_l > 0.0 && day_factor > 0.0 {
        sun = n_dot_l * sun_probe(pos, hit.normal, sun_dir, jitter);
    }
    // Hits are rarely open to the whole sky; take the ambient down a bit.
    let ambient = fast_global_illumination(hit.normal, sun_dir, day_factor, twilight, 0.75);
    let lit = sun_tint_color(day_factor) * (sun * 0.62 * day_factor) + ambient;
    return albedo * lit + emissive_glow(hit.layer) * 2.2;
}

/// Noisy irradiance at one surface (`GI_RAYS` rays), already scaled like
/// the former in-shader estimate (0.8 × mean radiance).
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
    return irradiance * (0.8 / f32(GI_RAYS));
}

/// Surface of half-resolution sample `h`, or none (w = 0) where GI is off
/// or out of range.
fn gi_surface(h: vec2<i32>) -> vec4<f32> {
    var surface = surface_at(h * 2, vec2<i32>(uniforms.screen_size));
    let grid_on = (shadow_grid.params.x > 0.5 || shadow_grid.params.w > 0.5) && uniforms.is_underwater < 0.5;
    if surface.w > 0.5 && (!grid_on || length(surface.xyz - uniforms.camera_pos) > GI_RANGE) {
        // Outside the traced range the terrain shader does not use GI.
        surface.w = 0.0;
    }
    return surface;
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
        textureStore(geometry_out, skipped, vec4<f32>(plane_of(gi_surface(skipped)), 0.0, 0.0));
        textureStore(raw_out, skipped, vec4<f32>(0.0));
    }
    if traced.x < size.x {
        let surface = gi_surface(traced);
        var raw = vec4<f32>(0.0);
        if surface.w > 0.5 {
            raw = vec4<f32>(trace_sample(surface, traced), 1.0);
        }
        textureStore(geometry_out, traced, vec4<f32>(plane_of(surface), 0.0, 0.0));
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
    let g = textureLoad(geometry, h, 0).xy;
    let raw = textureLoad(raw_in, h, 0);
    if g.x < 0.5 {
        textureStore(history_out, h, vec4<f32>(0.0));
        return;
    }
    var history = vec3<f32>(0.0);
    var length_prev = 0.0;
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
            var weight = 0.0;
            for (var i = 0; i < 4; i++) {
                let o = vec2<i32>(i & 1, i >> 1);
                let q = base + o;
                if any(q < vec2<i32>(0)) || any(q >= size) {
                    continue;
                }
                // Reject history from another surface (disocclusion).
                if !same_plane(g, textureLoad(geometry_prev, q, 0).xy, tolerance) {
                    continue;
                }
                let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
                sum += textureLoad(history_prev, q, 0) * w;
                weight += w;
            }
            if weight > 0.05 {
                history = sum.rgb / weight;
                length_prev = sum.a / weight;
            }
        }
    }
    if raw.a < 0.5 {
        // No ray this frame (checkerboard): carry the history over; with
        // none, the sample stays empty (length 0) and the filter fills it.
        textureStore(history_out, h, vec4<f32>(history, length_prev));
        return;
    }
    let length_now = min(length_prev + 1.0, MAX_HISTORY);
    let color = mix(history, raw.rgb, 1.0 / length_now);
    textureStore(history_out, h, vec4<f32>(color, length_now));
}

// ── 3. Edge-aware à-trous filter ─────────────────────────────────────── //

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = half_size();
    let h = vec2<i32>(id.xy);
    if any(h >= size) {
        return;
    }
    let g = textureLoad(geometry, h, 0).xy;
    if g.x < 0.5 {
        textureStore(filter_out, h, vec4<f32>(0.0));
        return;
    }
    let tolerance = plane_tolerance(world_at(h * 2, vec2<i32>(uniforms.screen_size)).xyz);
    let center = textureLoad(filter_in, h, 0);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = h + vec2<i32>(x, y) * gi.step;
            if any(q < vec2<i32>(0)) || any(q >= size) {
                continue;
            }
            if !same_plane(g, textureLoad(geometry, q, 0).xy, tolerance) {
                continue;
            }
            // Alpha 0: no estimate yet (fresh, untraced sample).
            let tap = textureLoad(filter_in, q, 0);
            if tap.a <= 0.0 {
                continue;
            }
            // B-spline-like 3×3 kernel: 1/4, 1/2, 1/4 per axis.
            let w = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0);
            sum += tap.rgb * w;
            weight += w;
        }
    }
    if weight <= 0.0 {
        textureStore(filter_out, h, vec4<f32>(center.rgb, 0.0));
        return;
    }
    textureStore(filter_out, h, vec4<f32>(sum / weight, 1.0));
}
