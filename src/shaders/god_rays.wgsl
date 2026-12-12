// Ray-marched volumetric light shafts ("god rays").
//
// Runs at a quarter of the surface resolution per axis: every texel marches
// the view ray through height fog and, at each sample, traces a ray towards
// the sun (or moon) through the voxel shadow grid. Lit samples in-scatter
// light, occluded ones do not, which produces visible shafts behind trees,
// cliffs and cave openings. The composite pass depth-aware upsamples the result.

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

// Same depth weighting as the composite upsample.
const DENOISE_DEPTH_EXP2_SCALE: f32 = 34.617359;

const SHADOW_TRACE_STEPS: i32 = 24;
const SHADOW_TRACE_DISTANCE: f32 = 64.0;

// Few, jittered steps: the `denoise` pass below and the composite's
// depth-aware upsample smooth the remaining noise.
const MARCH_STEPS: i32 = 9;
const MARCH_DISTANCE: f32 = 96.0;
const SCATTERING: f32 = 0.02;
const HG_G: f32 = 0.68;
const AMBIENT_SCATTER: f32 = 0.045;
const NEAR_SHAFT_FADE_START: f32 = 0.5;
const NEAR_SHAFT_FADE_END: f32 = 3.0;
const SHAFT_DISTANCE_FADE: f32 = 220.0;
const INTENSITY: f32 = 3.6;

fn interleaved_gradient_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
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

/// Distance of the nearest of the four depth samples of a 2×2 footprint
/// (`MARCH_DISTANCE` for sky). The nearest sample is found in depth space and
/// unprojected once, instead of unprojecting all four.
fn footprint_distance(pixel: vec2<u32>, depth_size: vec2<u32>) -> f32 {
    let last = depth_size - vec2<u32>(1u);
    let next = min(pixel + vec2<u32>(1u), last);
    let depth = min(
        min(textureLoad(scene_depth, vec2<i32>(pixel), 0).r,
            textureLoad(scene_depth, vec2<i32>(vec2<u32>(next.x, pixel.y)), 0).r),
        min(textureLoad(scene_depth, vec2<i32>(vec2<u32>(pixel.x, next.y)), 0).r,
            textureLoad(scene_depth, vec2<i32>(next), 0).r));
    if depth >= 0.9999 {
        return MARCH_DISTANCE;
    }
    // Position of the pixel that holds the nearest depth is approximated by
    // the footprint centre; the offset is under one depth pixel.
    let uv = (vec2<f32>(pixel) + vec2<f32>(1.0)) / vec2<f32>(depth_size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return min(length(world_from_ndc(ndc, depth) - uniforms.camera_pos), MARCH_DISTANCE);
}

fn march(texel: vec2<u32>, out_size: vec2<u32>) -> vec4<f32> {
    if uniforms.is_underwater > 0.5 || uniforms.menu_blur >= 0.999
        || (shadow_grid.params.x < 0.5 && shadow_grid.params.w < 0.5) {
        return vec4<f32>(vec3<f32>(0.0), MARCH_DISTANCE);
    }

    let sun_dir = normalize(uniforms.sun_position);
    let use_moon = sun_dir.y <= 0.02;
    let light_dir = select(sun_dir, normalize(uniforms.moon_position), use_moon);
    if light_dir.y <= 0.02 {
        return vec4<f32>(vec3<f32>(0.0), MARCH_DISTANCE);
    }
    // Shafts read best with a low sun; at noon they are kept but subtler.
    let sun_strength = smoothstep(0.008, 0.10, sun_dir.y)
        * mix(1.0, 0.82, smoothstep(0.35, 0.9, sun_dir.y));
    let moon_strength = clamp(uniforms.moon_intensity, 0.0, 1.0) * 0.25;
    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    let light_strength = select(sun_strength, moon_strength, use_moon) * (1.0 - 0.65 * rain);
    if light_strength <= 0.001 {
        return vec4<f32>(vec3<f32>(0.0), MARCH_DISTANCE);
    }

    let uv = (vec2<f32>(texel) + vec2<f32>(0.5)) / vec2<f32>(out_size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let depth_size = textureDimensions(scene_depth);
    let depth_pixel = min(vec2<u32>(uv * vec2<f32>(depth_size)), depth_size - vec2<u32>(1u));
    let march_distance = footprint_distance(depth_pixel, depth_size);

    // Direction from a mid-depth point keeps sky texels stable; use the nearest
    // depth in a 2x2 footprint to avoid marching across foliage into the sky.
    let ray_dir = normalize(world_from_ndc(ndc, 0.5) - uniforms.camera_pos);
    if march_distance <= 0.05 {
        return vec4<f32>(vec3<f32>(0.0), march_distance);
    }

    let cos_theta = clamp(dot(ray_dir, light_dir), -1.0, 1.0);
    let g2 = HG_G * HG_G;
    let hg = max(1.0 + g2 - 2.0 * HG_G * cos_theta, 1e-3);
    let phase = (1.0 - g2) / (12.56637 * hg * sqrt(hg)) + 0.06;
    let sun_color = mix(vec3<f32>(1.0, 0.48, 0.24), vec3<f32>(1.0, 0.94, 0.82),
        smoothstep(0.04, 0.50, sun_dir.y));
    let moon_color = vec3<f32>(0.48, 0.62, 1.0);
    let light_color = select(sun_color, moon_color, use_moon);
    let horizon_haze = 1.0
        + (1.0 - smoothstep(0.02, 0.35, abs(ray_dir.y))) * 0.35;

    let jitter = interleaved_gradient_noise(vec2<f32>(texel));
    let trace_distance = min(shadow_grid.params.y, SHADOW_TRACE_DISTANCE);
    var transmittance = 1.0;
    var shaft_scattering = 0.0;

    for (var i = 0; i < MARCH_STEPS; i++) {
        let fraction0 = f32(i) / f32(MARCH_STEPS);
        let fraction1 = f32(i + 1) / f32(MARCH_STEPS);
        let march_fraction0 = mix(fraction0, fraction0 * fraction0, 0.6);
        let march_fraction1 = mix(fraction1, fraction1 * fraction1, 0.6);
        let distance0 = march_fraction0 * march_distance;
        let distance1 = march_fraction1 * march_distance;
        let step_length = distance1 - distance0;
        let distance = distance0 + jitter * step_length;
        let sample_pos = uniforms.camera_pos + ray_dir * distance;
        let height = sample_pos.y - uniforms.water_level;
        let density = exp(-max(height, 0.0) / 48.0) * horizon_haze;
        let segment = 1.0 - exp(-density * SCATTERING * step_length);
        // Samples above every occluder are always lit; skip the trace.
        var visible = 1.0;
        if sample_pos.y < shadow_grid.params.z {
            visible = light_visible(sample_pos, light_dir, trace_distance);
        }
        // Keep a faint atmospheric veil in shadow while concentrating most
        // of the energy in light-visible gaps between terrain silhouettes.
        let direct_scatter = mix(AMBIENT_SCATTER, 1.0, visible);
        let near_fade = smoothstep(NEAR_SHAFT_FADE_START, NEAR_SHAFT_FADE_END, distance);
        let distance_fade = exp(-distance / SHAFT_DISTANCE_FADE);
        shaft_scattering += transmittance * segment * direct_scatter * near_fade * distance_fade;
        transmittance *= 1.0 - segment;
    }

    return vec4<f32>(light_color * (shaft_scattering * phase * light_strength * INTENSITY), march_distance);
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

// 3×3 depth-aware blur at the god-rays resolution (1/16 of the pixels). It
// removes the march jitter so the composite pass can upsample with a cheap
// 2×2 bilateral filter instead of a wide 4×4 one at full resolution.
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
