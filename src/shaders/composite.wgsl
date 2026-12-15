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

@group(0) @binding(1)
var scene_texture: texture_2d<f32>;

@group(0) @binding(2)
var composite_sampler: sampler;

// Ray-marched light shafts written by god_rays.wgsl (reduced resolution).
@group(0) @binding(3)
var god_rays_texture: texture_2d<f32>;

// Full-resolution linear depth used to keep the low-resolution shafts inside
// the same foreground/background surfaces during upsampling.
@group(0) @binding(4)
var scene_depth: texture_2d<f32>;

// Bloom chain (src/app/post.rs): every level added onto level 0.
@group(0) @binding(5)
var bloom_texture: texture_2d<f32>;

@group(0) @binding(6)
var bloom_sampler: sampler;

// Auto exposure (exposure.wgsl), updated earlier this frame.
struct ExposureState {
    exposure: f32,
    average_log_lum: f32,
    target_exposure: f32,
    /// Post-TAA sharpening strength (0 without TAA).
    sharpen: f32,
};

@group(0) @binding(7)
var<storage, read> exposure_state: ExposureState;

/// Levels summed into the bloom result (`BLOOM_LEVELS` in post.rs).
const BLOOM_LEVELS: f32 = 6.0;
/// Share of the scene's light scattered into the bloom (lens and eye
/// veiling glare). Physically based: no threshold, highlights show only
/// because they are bright.
const BLOOM_STRENGTH: f32 = 0.045;

const GOD_RAYS_MAX_DISTANCE: f32 = 96.0;
const GOD_RAYS_DEPTH_EXP2_SCALE: f32 = 34.617359;

var<private> positions: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
);

var<private> uvs: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0)
);

fn sample_scene(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(scene_texture, composite_sampler, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
}

fn cover_uv(uv: vec2<f32>, blur: f32) -> vec2<f32> {
    if blur <= 0.001 {
        return uv;
    }

    let texture_size_u = textureDimensions(scene_texture);
    let texture_size = vec2<f32>(f32(texture_size_u.x), f32(texture_size_u.y));
    let screen_aspect = uniforms.screen_size.x / max(uniforms.screen_size.y, 1.0);
    let texture_aspect = texture_size.x / max(texture_size.y, 1.0);
    var covered = uv;

    if screen_aspect > texture_aspect {
        covered.y = 0.5 + (uv.y - 0.5) * (texture_aspect / screen_aspect);
    } else {
        covered.x = 0.5 + (uv.x - 0.5) * (screen_aspect / texture_aspect);
    }

    return covered;
}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Unsharp mask on the 4-neighbourhood, limited to the neighbourhood's own
// range so edges gain contrast without halos or ringing. Applied after TAA,
// whose history resampling softens fine texture detail slightly.
fn sharpen(uv: vec2<f32>, color: vec3<f32>, texel: vec2<f32>, strength: f32) -> vec3<f32> {
    let n = sample_scene(uv + vec2<f32>(0.0, -texel.y));
    let s = sample_scene(uv + vec2<f32>(0.0, texel.y));
    let e = sample_scene(uv + vec2<f32>(texel.x, 0.0));
    let w = sample_scene(uv + vec2<f32>(-texel.x, 0.0));
    let lo = min(color, min(min(n, s), min(e, w)));
    let hi = max(color, max(max(n, s), max(e, w)));
    let blurred = (n + s + e + w) * 0.25;
    return clamp(color + (color - blurred) * strength, lo, hi);
}

// Narkowicz's fit of the ACES filmic curve (input in linear scene units).
fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn screen_hash(pixel: vec2<f32>) -> f32 {
    // Interleaved gradient noise: no `sin`, well distributed for dithering.
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn world_from_ndc(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let world_h = uniforms.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return world_h.xyz / select(world_h.w, 1e-5, abs(world_h.w) < 1e-5);
}

fn scene_view_distance(uv: vec2<f32>) -> f32 {
    let size = textureDimensions(scene_depth);
    let pixel = min(vec2<u32>(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(size)), size - vec2<u32>(1u));
    let depth = textureLoad(scene_depth, vec2<i32>(pixel), 0).r;
    if depth >= 0.9999 {
        return GOD_RAYS_MAX_DISTANCE;
    }
    let pixel_uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(size);
    let ndc = vec2<f32>(pixel_uv.x * 2.0 - 1.0, 1.0 - pixel_uv.y * 2.0);
    return min(length(world_from_ndc(ndc, depth) - uniforms.camera_pos), GOD_RAYS_MAX_DISTANCE);
}

fn load_god_rays(pixel: vec2<i32>, size: vec2<u32>) -> vec4<f32> {
    let clamped_pixel = clamp(pixel, vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    return textureLoad(god_rays_texture, clamped_pixel, 0);
}

// Light shafts at full, half or quarter resolution (already accumulated and
// denoised), upsampled with a depth-aware 2×2 filter.
fn god_rays(uv: vec2<f32>, blur: f32) -> vec3<f32> {
    if uniforms.is_underwater > 0.5 || blur >= 0.999 {
        return vec3<f32>(0.0);
    }

    let sun_dir = normalize(uniforms.sun_position);
    let use_moon = sun_dir.y <= 0.02;
    let light_dir = select(sun_dir, normalize(uniforms.moon_position), use_moon);
    // The march already scales by the light's strength (god_rays.wgsl
    // `shaft_light`) and writes zero when there is no light.
    if light_dir.y <= 0.02 {
        return vec3<f32>(0.0);
    }

    let size_u = textureDimensions(god_rays_texture);
    let ray_coord = uv * vec2<f32>(size_u) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(ray_coord));
    let blend = fract(ray_coord);

    let r00 = load_god_rays(base, size_u);
    let r10 = load_god_rays(base + vec2<i32>(1, 0), size_u);
    let r01 = load_god_rays(base + vec2<i32>(0, 1), size_u);
    let r11 = load_god_rays(base + vec2<i32>(1, 1), size_u);

    // No shafts anywhere in this footprint (sky, caves, shade): skip the
    // depth unprojection and the weights altogether.
    let peak = max(max(max(r00.r, r00.g), max(r00.b, r10.r)),
                   max(max(r10.g, r10.b), max(max(r01.r, r01.g), max(r01.b, max(r11.r, max(r11.g, r11.b))))));
    if peak < 0.0004 {
        return vec3<f32>(0.0);
    }

    let target_depth = scene_view_distance(uv);
    let rays = array<vec4<f32>, 4>(r00, r10, r01, r11);

    // 2×2 bilateral upsample: bilinear weights scaled by depth similarity,
    // so shafts do not bleed across silhouettes such as leaves. The source
    // was already denoised at its own resolution (god_rays.wgsl `denoise`).
    var weighted_rays = vec3<f32>(0.0);
    var weight_sum = 0.0;
    var bilinear_rays = vec3<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let x = i & 1;
        let y = i >> 1;
        let wx = select(1.0 - blend.x, blend.x, x == 1);
        let wy = select(1.0 - blend.y, blend.y, y == 1);
        let ray = rays[i];
        let depth_inv_scale = 1.0 / max(max(ray.a, target_depth), 1.0);
        let depth_weight = exp2(-abs(ray.a - target_depth) * depth_inv_scale * GOD_RAYS_DEPTH_EXP2_SCALE);
        let weight = wx * wy * depth_weight;
        weighted_rays += ray.rgb * weight;
        weight_sum += weight;
        bilinear_rays += ray.rgb * (wx * wy);
    }

    // god_rays.wgsl stores in-scattering relative to the light's irradiance;
    // scale it by the direct light the terrain is lit with (terrain.wgsl
    // `vertex_lighting`), so a shaft matches the sunlit patch it ends on.
    let day_factor = clamp(sun_dir.y, 0.0, 1.0);
    let sun_irradiance = mix(vec3<f32>(1.0, 0.78, 0.52), vec3<f32>(1.0, 0.96, 0.86), day_factor)
        * 0.62 * day_factor;
    // Dust scatters the long wavelengths slightly more: a warm, golden beam.
    let dust_tint = vec3<f32>(1.0, 0.90, 0.74);
    let light_color = select(sun_irradiance * dust_tint, vec3<f32>(0.48, 0.62, 1.0) * 0.12, use_moon);
    if weight_sum > 1e-4 {
        return light_color * weighted_rays / weight_sum * (1.0 - blur);
    }
    return light_color * bilinear_rays * (1.0 - blur);
}

fn color_grade(color_in: vec3<f32>, uv: vec2<f32>, blur: f32) -> vec3<f32> {
    var color = max(color_in, vec3<f32>(0.0));
    let sun_height = normalize(uniforms.sun_position).y;
    let daylight = smoothstep(-0.10, 0.28, sun_height);
    // Exposure before the filmic curve, adapted to the scene's average
    // brightness (post.rs, exposure.wgsl): caves and night open up, bright
    // snow and sky are brought down, with an eye-like delay.
    var world_exposure = exposure_state.exposure;
    if !(world_exposure > 0.0) {
        world_exposure = mix(1.65, 1.12, daylight);
    }
    color *= mix(world_exposure, 1.0, blur);
    let luma = luminance(color);

    // Preserve the atlas palette, but separate adjacent shades and gently
    // balance cool shadows against warm sunlight.
    let saturation = mix(1.075, 0.90, blur);
    color = mix(vec3<f32>(luma), color, saturation);
    color = (color - vec3<f32>(0.5)) * mix(1.025, 0.94, blur) + vec3<f32>(0.5);

    let shadow_weight = 1.0 - smoothstep(0.06, 0.42, luma);
    let highlight_weight = smoothstep(0.58, 0.96, luma);
    color *= mix(vec3<f32>(1.0), vec3<f32>(0.96, 0.985, 1.035), shadow_weight * 0.22);
    color *= mix(vec3<f32>(1.0), vec3<f32>(1.025, 1.005, 0.965), highlight_weight * 0.18);
    color += vec3<f32>(0.014, 0.016, 0.020) * shadow_weight * (1.0 - blur);

    // A restrained vignette draws the eye without making the corners visibly
    // black. It is softened further while the menu blur is active.
    var centered = uv * 2.0 - 1.0;
    centered.x *= uniforms.screen_size.x / max(uniforms.screen_size.y, 1.0);
    let vignette = 1.0 - smoothstep(0.42, 1.82, dot(centered, centered)) * mix(0.045, 0.025, blur);
    return clamp(aces_tonemap(color * vignette), vec3<f32>(0.0), vec3<f32>(1.0));
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    out.uv = uvs[vertex_index];
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let blur = clamp(uniforms.menu_blur, 0.0, 1.0);
    let uv = clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let sample_uv = cover_uv(uv, blur);
    let texture_size_u = textureDimensions(scene_texture);
    let texture_size = vec2<f32>(f32(texture_size_u.x), f32(texture_size_u.y));
    let texel = vec2<f32>(1.0, 1.0) / max(texture_size, vec2<f32>(1.0, 1.0));

    var color = sample_scene(sample_uv);
    if exposure_state.sharpen > 0.0 && blur <= 0.001 {
        color = sharpen(sample_uv, color, texel, exposure_state.sharpen);
    }

    if uniforms.is_underwater > 0.5 && blur < 0.5 {
        // Very small wavelength separation at the edge of the lens sells the
        // underwater refraction without making the image difficult to read.
        let radial = (sample_uv - vec2<f32>(0.5)) * 1.6;
        let shift = radial * texel * (1.2 + 0.25 * sin(uniforms.time * 0.8));
        color.r = sample_scene(sample_uv + shift).r;
        color.b = sample_scene(sample_uv - shift).b;
        color = mix(color, color * vec3<f32>(0.83, 0.96, 1.08), 0.28);
    }

    // Energy-conserving bloom: a small share of every pixel's light is
    // replaced by the multi-scale blur of its surroundings.
    if blur < 0.999 {
        let bloom = textureSampleLevel(bloom_texture, bloom_sampler, uv, 0.0).rgb / BLOOM_LEVELS;
        color = mix(color, bloom, BLOOM_STRENGTH * (1.0 - blur));
    }

    if blur > 0.001 {
        var blurred = color * 0.08;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 4.0,  0.0)) * 0.08;
        blurred += sample_scene(sample_uv + texel * vec2<f32>(-4.0,  0.0)) * 0.08;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 0.0,  4.0)) * 0.08;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 0.0, -4.0)) * 0.08;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 5.5,  5.5)) * 0.07;
        blurred += sample_scene(sample_uv + texel * vec2<f32>(-5.5,  5.5)) * 0.07;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 5.5, -5.5)) * 0.07;
        blurred += sample_scene(sample_uv + texel * vec2<f32>(-5.5, -5.5)) * 0.07;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 10.0,  0.0)) * 0.05;
        blurred += sample_scene(sample_uv + texel * vec2<f32>(-10.0,  0.0)) * 0.05;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 0.0,  10.0)) * 0.05;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 0.0, -10.0)) * 0.05;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 14.0,  14.0)) * 0.03;
        blurred += sample_scene(sample_uv + texel * vec2<f32>(-14.0,  14.0)) * 0.03;
        blurred += sample_scene(sample_uv + texel * vec2<f32>( 14.0, -14.0)) * 0.03;
        blurred += sample_scene(sample_uv + texel * vec2<f32>(-14.0, -14.0)) * 0.03;

        color = mix(color, blurred * 0.82, blur);
    }

    color += god_rays(uv, blur);
    color = color_grade(color, uv, blur);

    // One-LSB triangular-ish dither prevents visible banding in the smooth sky
    // gradient after conversion to the 8-bit swap-chain target.
    let pixel = floor(uv * max(uniforms.screen_size, vec2<f32>(1.0)));
    let dither = (screen_hash(pixel) - 0.5) / 255.0;
    color = clamp(color + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(color, 1.0);
}
