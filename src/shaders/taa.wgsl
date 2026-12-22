// Temporal anti-aliasing resolve (src/app/post.rs).
//
// The scene is rendered with a sub-pixel projection jitter that cycles
// through a Halton(2, 3) sequence, so successive frames sample different
// points inside every pixel. This pass accumulates them into a history
// image:
//
// 1. The current frame is reconstructed at the pixel centre from its 3×3
//    neighbourhood with a Gaussian fit of the Blackman-Harris filter,
//    weighted by each sample's jittered position ("unjittering").
// 2. The history is reprojected with the motion of the nearest surface in
//    the 3×3 neighbourhood (depth dilation keeps silhouettes from trailing)
//    and sampled with a 5-tap Catmull-Rom filter, which stays sharp under
//    sub-pixel motion where bilinear filtering would blur.
// 3. History that belongs to another surface is rejected twice: by a
//    distance test against the distance stored in the history's alpha, and
//    by clipping it towards the variance box of the current neighbourhood
//    in YCoCg space.
// 4. All neighbourhood work and the blend happen on reversibly tonemapped
//    colours (Karis 2014), so a few very bright HDR samples cannot dominate
//    the average and cause flicker.
//
// Output: rgb = anti-aliased linear HDR colour, a = distance from the
// camera to the dilated surface (read back by the next frame's test).

struct TaaParams {
    /// Current frame, without jitter.
    view_proj: mat4x4<f32>,
    /// Previous frame, without jitter.
    prev_view_proj: mat4x4<f32>,
    /// Inverse of the jittered current matrix (matches the depth buffer).
    inv_view_proj: mat4x4<f32>,
    /// xyz: camera position, w: 1 = discard the history.
    camera_pos: vec4<f32>,
    prev_camera_pos: vec4<f32>,
    /// xy: jitter in pixels (image space, y down).
    jitter: vec4<f32>,
    /// Normalised 3×3 reconstruction weights, row-major (taa_filter_weights in
    /// post.rs): pixel p + offset shows what lies at its centre minus the
    /// jitter, weighted by a Gaussian fit of the Blackman-Harris filter.
    filter_weights: array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<uniform> params: TaaParams;
@group(0) @binding(1) var current: texture_2d<f32>;
@group(0) @binding(2) var scene_depth: texture_2d<f32>;
@group(0) @binding(3) var history: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var output: texture_storage_2d<rgba16float, write>;

/// The scene uniforms (as in composite.wgsl), for the light shafts.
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

@group(0) @binding(6) var<uniform> uniforms: Uniforms;
/// Light shafts (god_rays.wgsl), added to the scene before the resolve
/// (`god_rays` in god_rays_apply.wgsl, appended to this shader).
@group(0) @binding(7) var god_rays_texture: texture_2d<f32>;

/// The 2×2 shaft texels around `uv` (see god_rays_apply.wgsl).
fn gather_god_rays(uv: vec2<f32>) -> ShaftTexels {
    return ShaftTexels(
        textureGather(0, god_rays_texture, linear_sampler, uv),
        textureGather(3, god_rays_texture, linear_sampler, uv),
    );
}

/// Weight of the newest frame in a converged, static pixel (≈ the average
/// of the last 20 frames). It must average more than the 16-phase jitter
/// cycle (`JITTER_PHASES` in post.rs): at 0.1 (≈ 10 frames) sub-pixel
/// detail such as alpha-tested leaves against the sky pulsed with the
/// cycle, about 40 % more frame-to-frame change on leaves.
const BLEND_STATIC: f32 = 0.05;
/// Weight under fast motion: history is resampled every frame then, and a
/// shorter memory keeps it from going soft.
const BLEND_MOVING: f32 = 0.4;
/// Motion (pixels per frame) at which `BLEND_MOVING` is reached.
const MOTION_FULL: f32 = 24.0;
/// Width of the variance clipping box in standard deviations: wider for a
/// still image, where sub-pixel detail makes every jittered frame's
/// neighbourhood differ and a tight box would keep resetting the history
/// (shimmer), tighter in motion, where it prevents ghosting.
const VARIANCE_GAMMA_STILL: f32 = 1.75;
const VARIANCE_GAMMA_MOVING: f32 = 1.0;
/// Motion (pixels per frame) at which the moving box width is reached.
const MOTION_TIGHT: f32 = 2.0;
/// Relative distance mismatch beyond which the history shows another surface.
const DISOCCLUSION_TOLERANCE: f32 = 0.06;
const MAX_HDR: f32 = 65000.0;

fn max3(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

/// Reversible tonemap: compresses HDR into [0, 1) without a hue shift.
fn tonemap(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + max3(c));
}

fn tonemap_inverse(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - max3(c), 1e-4);
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(c, vec3<f32>(0.25, 0.5, 0.25)),
        dot(c, vec3<f32>(0.5, 0.0, -0.5)),
        dot(c, vec3<f32>(-0.25, 0.5, -0.25)),
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let t = c.x - c.z;
    return vec3<f32>(t + c.y, c.x + c.z, t - c.y);
}

/// Finite, non-negative scene colour.
fn sanitize(c: vec3<f32>) -> vec3<f32> {
    if any(c != c) {
        return vec3<f32>(0.0);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(MAX_HDR));
}

/// Pixel coordinates (top-left origin) of a world position, or a negative
/// value when it lies behind the camera.
fn project(m: mat4x4<f32>, pos: vec3<f32>, size: vec2<f32>) -> vec2<f32> {
    let clip = m * vec4<f32>(pos, 1.0);
    if clip.w <= 1e-6 {
        return vec2<f32>(-1e6);
    }
    let ndc = clip.xy / clip.w;
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * size;
}

/// Pulls `c` towards the centre of the box until it lies inside it
/// (Playdead's clip, sharper than a per-channel clamp).
fn clip_to_box(c: vec3<f32>, box_min: vec3<f32>, box_max: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (box_max + box_min);
    let extents = 0.5 * (box_max - box_min) + vec3<f32>(1e-6);
    let offset = c - center;
    let units = abs(offset / extents);
    let largest = max3(units);
    if largest > 1.0 {
        return center + offset / largest;
    }
    return c;
}

fn history_at(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(history, linear_sampler, uv, 0.0).rgb;
}

/// Bicubic Catmull-Rom history sample from five bilinear taps (the four
/// corner taps of the 4×4 footprint carry negligible weight).
fn history_catmull_rom(uv: vec2<f32>, size: vec2<f32>) -> vec3<f32> {
    let sample_pos = uv * size;
    let center = floor(sample_pos - 0.5) + 0.5;
    let f = sample_pos - center;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let offset12 = w2 / w12;
    let uv0 = (center - 1.0) / size;
    let uv3 = (center + 2.0) / size;
    let uv12 = (center + offset12) / size;
    let weights = array<f32, 5>(
        w12.x * w0.y,
        w0.x * w12.y,
        w12.x * w12.y,
        w3.x * w12.y,
        w12.x * w3.y,
    );
    var color = history_at(vec2<f32>(uv12.x, uv0.y)) * weights[0];
    color += history_at(vec2<f32>(uv0.x, uv12.y)) * weights[1];
    color += history_at(uv12) * weights[2];
    color += history_at(vec2<f32>(uv3.x, uv12.y)) * weights[3];
    color += history_at(vec2<f32>(uv12.x, uv3.y)) * weights[4];
    let total = weights[0] + weights[1] + weights[2] + weights[3] + weights[4];
    return sanitize(color / total);
}

/// Whether the history around `history_uv` shows a surface that is still
/// in this pixel's neighbourhood. Each history texel stores the distance of
/// its own dilated (nearest) surface; it is accepted when that distance
/// lies anywhere between the nearest and farthest surface of the current
/// 3×3 neighbourhood (`near`..`far`, measured from the previous camera).
/// Comparing against the whole range matters for sub-pixel detail far away:
/// whether a thin trunk or ridge is the nearest surface of a neighbourhood
/// changes with the jitter phase, and a single-distance test would then
/// throw the history away every few frames (shimmer).
fn history_matches(history_uv: vec2<f32>, near: f32, far: f32) -> bool {
    let low = near * (1.0 - DISOCCLUSION_TOLERANCE) - 0.05;
    let high = far * (1.0 + DISOCCLUSION_TOLERANCE) + 0.05;
    // The 2×2 texels around the reprojected point (the bilinear footprint,
    // clamped at the edges by the sampler) in one fetch.
    let stored = textureGather(3, history, linear_sampler, history_uv);
    return any((stored >= vec4<f32>(low)) & (stored <= vec4<f32>(high)));
}

fn unproject(pixel: vec2<i32>, depth: f32, size_f: vec2<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + 0.5) / size_f;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = params.inv_view_proj * vec4<f32>(ndc, min(depth, 1.0), 1.0);
    return h.xyz / h.w;
}

/// Threads per workgroup side; the shared tile adds a one-pixel apron.
const GROUP: u32 = 16u;
const TILE: u32 = GROUP + 2u;
const TILE_TEXELS: u32 = TILE * TILE;

// The 3×3 neighbourhoods of a workgroup overlap almost completely: load
// each pixel's (tonemapped YCoCg) colour and depth once into shared memory.
// One array per channel, so neighbouring threads touch neighbouring 32-bit
// words (a vec3 array has a 16-byte stride).
var<workgroup> tile_y: array<f32, TILE_TEXELS>;
var<workgroup> tile_co: array<f32, TILE_TEXELS>;
var<workgroup> tile_cg: array<f32, TILE_TEXELS>;
var<workgroup> tile_depth: array<f32, TILE_TEXELS>;

@compute @workgroup_size(16, 16)
fn resolve(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let size = vec2<i32>(textureDimensions(current));
    let origin = vec2<i32>(group.xy * GROUP) - vec2<i32>(1);
    // Frame constants of the light-shaft upsampling, once per thread.
    let shafts_setup = god_rays_setup(clamp(uniforms.menu_blur, 0.0, 1.0));
    for (var i = local_index; i < TILE_TEXELS; i += GROUP * GROUP) {
        let q = clamp(origin + vec2<i32>(vec2<u32>(i % TILE, i / TILE)), vec2<i32>(0), size - vec2<i32>(1));
        let depth = textureLoad(scene_depth, q, 0).r;
        // The light shafts join the scene here rather than in the composite
        // pass: their depth-aware upsampling flips between a leaf and the
        // sky behind it as the jitter moves, which TAA averages only if it
        // sees it.
        let shafts = god_rays_at(shafts_setup, q, depth);
        let c = rgb_to_ycocg(tonemap(sanitize(textureLoad(current, q, 0).rgb + shafts)));
        tile_y[i] = c.x;
        tile_co[i] = c.y;
        tile_cg[i] = c.z;
        tile_depth[i] = depth;
    }
    workgroupBarrier();

    let p = vec2<i32>(id.xy);
    if any(p >= size) {
        return;
    }
    let size_f = vec2<f32>(size);

    // ── Neighbourhood: statistics, reconstruction, nearest surface ────── //
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var box_min = vec3<f32>(1e9);
    var box_max = vec3<f32>(-1e9);
    var filtered = vec3<f32>(0.0);
    var closest_depth = 2.0;
    var closest_offset = vec2<i32>(0);
    var farthest_depth = -1.0;
    var farthest_offset = vec2<i32>(0);
    let center = (local_id.y + 1u) * TILE + local_id.x + 1u;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let t = u32(i32(center) + y * i32(TILE) + x);
            let c = vec3<f32>(tile_y[t], tile_co[t], tile_cg[t]);
            m1 += c;
            m2 += c * c;
            box_min = min(box_min, c);
            box_max = max(box_max, c);
            let k = (y + 1) * 3 + x + 1;
            filtered += c * params.filter_weights[k / 4][k % 4];
            let depth = tile_depth[t];
            if depth < closest_depth {
                closest_depth = depth;
                closest_offset = vec2<i32>(x, y);
            }
            if depth > farthest_depth {
                farthest_depth = depth;
                farthest_offset = vec2<i32>(x, y);
            }
        }
    }
    let closest = clamp(p + closest_offset, vec2<i32>(0), size - vec2<i32>(1));
    let farthest = clamp(p + farthest_offset, vec2<i32>(0), size - vec2<i32>(1));
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));

    // ── Reprojection ──────────────────────────────────────────────────── //
    // The depth sample belongs to the jittered image, so it is unprojected
    // with the jittered inverse; motion is measured between the two
    // unjittered projections of that point. The jitter moves the image by
    // `jitter` pixels (post.rs `next_jitter`), so this frame's unjittered
    // projection is simply the sample's pixel centre minus the jitter.
    let pos = unproject(closest, closest_depth, size_f);
    let now_px = vec2<f32>(closest) + 0.5 - params.jitter.xy;
    let prev_px = project(params.prev_view_proj, pos, size_f);
    let motion = now_px - prev_px;
    let history_px = vec2<f32>(p) + 0.5 - motion;
    let history_uv = history_px / size_f;

    var result = filtered;
    let on_screen = all(history_uv >= vec2<f32>(0.0)) && all(history_uv <= vec2<f32>(1.0))
        && prev_px.x > -1e5;
    if params.camera_pos.w < 0.5 && on_screen {
        let near = length(pos - params.prev_camera_pos.xyz);
        let far = length(unproject(farthest, farthest_depth, size_f) - params.prev_camera_pos.xyz);
        if history_matches(history_uv, near, max(far, near)) {
            let motion_px = length(motion);
            let gamma = mix(VARIANCE_GAMMA_STILL, VARIANCE_GAMMA_MOVING,
                clamp(motion_px / MOTION_TIGHT, 0.0, 1.0));
            box_min = max(box_min, mean - gamma * sigma);
            box_max = min(box_max, mean + gamma * sigma);
            let previous = rgb_to_ycocg(tonemap(history_catmull_rom(history_uv, size_f)));
            let clipped = clip_to_box(previous, box_min, box_max);
            let blend = mix(BLEND_STATIC, BLEND_MOVING, clamp(motion_px / MOTION_FULL, 0.0, 1.0));
            result = mix(clipped, filtered, blend);
        }
    }

    let color = sanitize(tonemap_inverse(max(ycocg_to_rgb(result), vec3<f32>(0.0))));
    textureStore(output, p, vec4<f32>(color, length(pos - params.camera_pos.xyz)));
}
