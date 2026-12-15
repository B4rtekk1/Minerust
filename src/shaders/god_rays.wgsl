// Volumetric light shafts ("god rays"): single scattering of sun (or moon)
// light in the air, ray-marched against the voxel shadow grid.
//
// Runs at full, half or quarter resolution (`GodRaysResolution`). Every
// texel marches its view ray up to the scene depth; at each sample a ray
// towards the light through the shadow grid decides whether the air there is
// lit. Lit air in-scatters sunlight with a forward-peaked (Mie-like) phase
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

/// Share of the reprojected history kept per frame (about 12 frames).
const HISTORY_WEIGHT: f32 = 0.92;
/// History is clipped to the current 3×3 mean ± this many deviations.
const HISTORY_CLIP_SIGMA: f32 = 1.5;
/// History taps whose distance differs more than this (relative) from the
/// reprojected point belong to another surface.
const HISTORY_DISTANCE_TOLERANCE: f32 = 0.12;

// Same depth weighting as the composite upsample.
const DENOISE_DEPTH_EXP2_SCALE: f32 = 34.617359;

const SHADOW_TRACE_STEPS: i32 = 16;
const SHADOW_TRACE_DISTANCE: f32 = 64.0;

// Jittered steps per texel and frame; `temporal` averages ~12 frames.
const MARCH_STEPS: i32 = 12;
const MARCH_DISTANCE: f32 = 96.0;

// Scattering coefficient of the air (per block). Lit air with something
// above it (a roof, a canopy, a cave ceiling or overhang) is "covered" and
// dusty: a sunbeam through a window or a gap in the leaves is clearly
// visible, as in path traced renderers. Lit air open to the sky only gets a
// faint haze: open, uniformly lit air would add a veil that flattens the
// image, and the terrain's fog already does aerial perspective.
const OUTDOOR_DENSITY: f32 = 0.010;
const COVERED_DENSITY: f32 = 0.045;
// Covered air beyond this distance (blocks per e-fold) thins back to the
// outdoor haze: lit pockets under distant canopies would otherwise glow.
const COVERED_DISTANCE_FADE: f32 = 24.0;
// Share of the outdoor in-scattering kept for open lit air.
const OPEN_AIR_SCATTER: f32 = 0.15;
// How far up a lit sample looks for cover, and the brick steps for it.
const COVER_DISTANCE: f32 = 24.0;
const COVER_TRACE_STEPS: i32 = 8;
// Outdoor haze thins with height above the sea (blocks per e-fold).
const HAZE_HEIGHT: f32 = 48.0;
// Extinction relative to scattering (albedo of the dust ~0.9).
const EXTINCTION_SCALE: f32 = 1.1;

// Phase function: a forward Mie lobe and an isotropic part. The isotropic
// share keeps a shaft seen from the side visible; the lobe makes it glow
// when looking towards the light.
const MIE_G: f32 = 0.6;
const MIE_SHARE: f32 = 0.45;
// Brightness of the in-scattered light (1.0 = physically based for the
// densities above; raised a little for the look).
const INTENSITY: f32 = 5.0;

// Faint sky-lit in-scattering in shadowed air outdoors.
const AMBIENT_SCATTER: f32 = 0.03;
// Dust right in front of the eye is not seen: standing inside a beam must
// not lay a uniform veil over the whole screen.
const NEAR_SHAFT_FADE_START: f32 = 0.75;
const NEAR_SHAFT_FADE_END: f32 = 3.5;
// Soft limit of the in-scattered light (relative to the irradiance):
// looking along a beam into the sun glows without blowing out to white.
const SHAFT_KNEE: f32 = 0.9;
// Open-air haze fades with distance into the terrain's aerial fog.
const OPEN_AIR_DISTANCE_FADE: f32 = 64.0;

/// Interleaved gradient noise, shifted every frame (Jimenez 2014): a
/// low-discrepancy pattern in space and time, which the temporal pass
/// averages out quickly.
fn temporal_noise(pixel: vec2<f32>, frame: f32) -> f32 {
    let p = pixel + 5.588238 * frame;
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// 1.0 when `pos` sees the light, 0.0 when a shadow-casting block is in the
// way: the brick tracer shared with terrain.wgsl (`trace_sun_steps`, appended
// by `god_rays_source()` in shadow_grid.rs). Out of steps counts as lit, so
// long grazing traces at a low sun do not turn into false shadows.
fn light_visible(pos: vec3<f32>, light_dir: vec3<f32>, max_t: f32) -> f32 {
    // A normal of 4 × the light direction starts the ray 0.04 towards the light.
    return trace_sun_steps(pos, light_dir * 4.0, light_dir, max_t, SHADOW_TRACE_STEPS);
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

fn march(texel: vec2<u32>, out_size: vec2<u32>) -> vec4<f32> {
    if uniforms.is_underwater > 0.5 || uniforms.menu_blur >= 0.999
        || (shadow_grid.params.x < 0.5 && shadow_grid.params.w < 0.5) {
        return vec4<f32>(vec3<f32>(0.0), MARCH_DISTANCE);
    }

    let sun_dir = normalize(uniforms.sun_position);
    let use_moon = sun_dir.y <= 0.02;
    let light_dir = select(sun_dir, normalize(uniforms.moon_position), use_moon);
    let light_strength = shaft_light(sun_dir);
    if light_dir.y <= 0.02 || light_strength <= 0.001 {
        return vec4<f32>(vec3<f32>(0.0), MARCH_DISTANCE);
    }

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
    // The forward lobe is capped: a long path along a beam towards the sun
    // would otherwise outshine everything.
    let phase = mix(1.0, min(henyey_greenstein(cos_theta, MIE_G) * 12.566371, 4.0), MIE_SHARE);
    // Sky light in shadowed air outdoors, from the camera's smoothed sky
    // visibility (nothing in a closed room or a cave).
    let ambient = AMBIENT_SCATTER * smoothstep(0.15, 0.85, clamp(uniforms.sky_visibility, 0.0, 1.0));
    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    // Mornings and evenings are hazier; rain thickens the air.
    let haze = (1.0 + 0.8 * (1.0 - smoothstep(0.05, 0.4, sun_dir.y))) * (1.0 + 1.5 * rain);
    let horizon_haze = 1.0 + (1.0 - smoothstep(0.02, 0.35, abs(ray_dir.y))) * 0.35;

    let jitter = temporal_noise(vec2<f32>(texel), temporal_params.frame);
    let trace_distance = min(shadow_grid.params.y, SHADOW_TRACE_DISTANCE);
    let up = vec3<f32>(0.0, 1.0, 0.0);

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
        // Samples above every occluder are lit and open; skip the traces.
        let below_top = sample_pos.y < shadow_grid.params.z;
        var visible = 1.0;
        var covered = 0.0;
        if below_top {
            visible = light_visible(sample_pos, light_dir, trace_distance);
            if visible > 0.5 {
                covered = 1.0 - trace_sun_steps(sample_pos, vec3<f32>(0.0), up, COVER_DISTANCE, COVER_TRACE_STEPS);
            }
        }
        covered *= exp(-distance / COVERED_DISTANCE_FADE);
        let density = mix(outdoor, COVERED_DENSITY, covered) * haze;
        let extinction = density * EXTINCTION_SCALE;
        // Light scattered towards the camera over the step, integrated
        // analytically against the step's own extinction (energy conserving
        // for any step length).
        let segment = (1.0 - exp(-extinction * step_length)) / EXTINCTION_SCALE;
        let open_share = OPEN_AIR_SCATTER * exp(-distance / OPEN_AIR_DISTANCE_FADE);
        let lit = visible * phase * mix(open_share, 1.0, covered);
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
