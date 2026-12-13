struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    time: f32,
    sun_position: vec3<f32>,
    is_underwater: f32,
    screen_size: vec2<f32>,
    water_level: f32,
    water_quality: f32,
    moon_position: vec3<f32>,
    _pad1_moon: f32,
    moon_intensity: f32,
    wind_dir_x: f32,
    wind_dir_z: f32,
    wind_speed: f32,
    rain_factor: f32,
    sky_visibility: f32,
    menu_blur: f32,
    fog_far: f32,
    reflection_distance: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var scene_depth: texture_2d<f32>;
@group(0) @binding(2) var cloud_output: texture_storage_2d<rgba16float, write>;

const CLOUD_BASE_MIN: f32 = 128.0;
const CLOUD_BASE_ABOVE_WATER: f32 = 92.0;
const CLOUD_VOLUME_HEIGHT: f32 = 110.0;
const CLOUD_MAX_DISTANCE: f32 = 1200.0;
const CLOUD_STEPS: i32 = 48;
const LIGHT_STEPS: i32 = 2;

fn hash11(p: f32) -> f32 {
    var x = fract(p * 0.1031);
    x *= x + 33.33;
    return fract(x * (x + x));
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise2(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    let a = hash21(cell);
    let b = hash21(cell + vec2<f32>(1.0, 0.0));
    let c = hash21(cell + vec2<f32>(0.0, 1.0));
    let d = hash21(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn weather_map(p: vec2<f32>) -> f32 {
    let broad = value_noise2(p * 0.62);
    let detail = value_noise2(p * 1.31 + vec2<f32>(7.1, 3.7));
    return broad * 0.72 + detail * 0.28;
}

fn value_noise3(p: vec3<f32>) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash11(dot(cell, vec3<f32>(127.1, 311.7, 74.7)));
    let n100 = hash11(dot(cell + vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(127.1, 311.7, 74.7)));
    let n010 = hash11(dot(cell + vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(127.1, 311.7, 74.7)));
    let n110 = hash11(dot(cell + vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(127.1, 311.7, 74.7)));
    let n001 = hash11(dot(cell + vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(127.1, 311.7, 74.7)));
    let n101 = hash11(dot(cell + vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(127.1, 311.7, 74.7)));
    let n011 = hash11(dot(cell + vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(127.1, 311.7, 74.7)));
    let n111 = hash11(dot(cell + vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(127.1, 311.7, 74.7)));
    let z0 = mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y);
    let z1 = mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y);
    return mix(z0, z1, u.z);
}

fn cloud_density(world_pos: vec3<f32>, cloud_base: f32, wind: vec2<f32>, rain: f32) -> f32 {
    let h = world_pos.y - cloud_base;
    if h < 0.0 || h > CLOUD_VOLUME_HEIGHT { return 0.0; }

    let advected = world_pos + vec3<f32>(wind.x, 0.0, wind.y) * 48.0;
    let horizontal = advected.xz;
    // Keep cloud puffs small and separated, like the blocky scattered clouds
    // seen in the reference sky.
    // A broad weather mask controls where clouds can form; a much finer body
    // field breaks it into separate, compact cumulus puffs.
    let broad = weather_map(horizontal * 0.010);
    let warp = vec2<f32>(
        value_noise2(horizontal * 0.060 + vec2<f32>(23.7, 8.1)),
        value_noise2(horizontal * 0.060 + vec2<f32>(5.2, 31.4)),
    ) - vec2<f32>(0.5);
    let shaped = weather_map((horizontal + warp * 8.0) * 0.060);
    let coverage = smoothstep(0.30 - rain * 0.08, 0.68 - rain * 0.10, broad);
    let cloud_field = shaped * 0.78 + broad * 0.22;
    let base_threshold = mix(0.76, 0.68, coverage);

    let vertical = clamp(h / CLOUD_VOLUME_HEIGHT, 0.0, 1.0);
    let lower_profile = smoothstep(0.0, 0.14, vertical)
        * (1.0 - smoothstep(0.62, 1.0, vertical));
    let profile = lower_profile;

    let detail = value_noise3(advected * vec3<f32>(0.055, 0.075, 0.055));
    let erosion = (1.0 - detail) * mix(0.13, 0.045, coverage);
    let density = smoothstep(base_threshold, base_threshold + 0.055, cloud_field - erosion)
        * profile * min(coverage * 1.15, 0.82);
    return density;
}

fn reconstruct_world(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let h = uniforms.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}

fn raymarch_clouds(pixel: vec2<u32>) -> vec4<f32> {
    if uniforms.is_underwater > 0.5 || uniforms.sky_visibility < 0.04 {
        return vec4<f32>(0.0);
    }

    let full_size = vec2<u32>(uniforms.screen_size);
    let source_pixel = min(pixel * 2u + vec2<u32>(1u), full_size - vec2<u32>(1u));
    let uv = (vec2<f32>(source_pixel) + vec2<f32>(0.5)) / uniforms.screen_size;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let far_world = reconstruct_world(ndc, 1.0);
    let ray_dir = normalize(far_world - uniforms.camera_pos);
    if abs(ray_dir.y) < 0.0001 { return vec4<f32>(0.0); }

    let cloud_base = max(CLOUD_BASE_MIN, uniforms.water_level + CLOUD_BASE_ABOVE_WATER);
    let cloud_top = cloud_base + CLOUD_VOLUME_HEIGHT;
    let t0 = (cloud_base - uniforms.camera_pos.y) / ray_dir.y;
    let t1 = (cloud_top - uniforms.camera_pos.y) / ray_dir.y;
    let ray_start = max(min(t0, t1), 0.0);
    let scene_depth_value = textureLoad(scene_depth, vec2<i32>(source_pixel), 0).x;
    var ray_end = min(max(t0, t1), ray_start + CLOUD_MAX_DISTANCE);
    if scene_depth_value < 0.999999 {
        let surface = reconstruct_world(ndc, scene_depth_value);
        ray_end = min(ray_end, length(surface - uniforms.camera_pos));
    }
    if ray_end <= ray_start { return vec4<f32>(0.0); }

    let wind_dir = vec2<f32>(uniforms.wind_dir_x, uniforms.wind_dir_z);
    let wind = wind_dir * uniforms.wind_speed * uniforms.time * 0.0018;
    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    let sun_dir = normalize(uniforms.sun_position);
    let step_len = (ray_end - ray_start) / f32(CLOUD_STEPS);
    let jitter = hash21(vec2<f32>(pixel) + vec2<f32>(0.37, 0.73));
    var t = ray_start + jitter * step_len;
    var transmittance = 1.0;
    var accumulated_color = vec3<f32>(0.0);

    for (var i = 0; i < CLOUD_STEPS; i++) {
        let world_pos = uniforms.camera_pos + ray_dir * t;
        let density = cloud_density(world_pos, cloud_base, wind, rain);
        if density > 0.012 {
            var light_depth = 0.0;
            if sun_dir.y > -0.02 {
                for (var light_step = 1; light_step <= LIGHT_STEPS; light_step++) {
                    let light_pos = world_pos + sun_dir * (f32(light_step) * 18.0);
                    light_depth += cloud_density(light_pos, cloud_base, wind, rain) * 0.48;
                }
            }
            let sun_transmittance = exp(-light_depth * 1.7);
            let sample_alpha = 1.0 - exp(-density * step_len * 0.009);
            let direct = sun_transmittance * max(sun_dir.y * 0.65 + 0.35, 0.12);
            let powder = 1.0 - exp(-density * 2.2);
            let phase = 0.22 + 0.78 * pow(max(dot(ray_dir, sun_dir), 0.0), 5.0);
            let dusk = 1.0 - smoothstep(0.04, 0.32, sun_dir.y);
            let sun_color = mix(vec3<f32>(1.0, 0.96, 0.86), vec3<f32>(1.0, 0.48, 0.25), dusk);
            let sky_ambient = mix(vec3<f32>(0.34, 0.36, 0.40), vec3<f32>(0.88, 0.90, 0.92),
                smoothstep(-0.15, 0.5, sun_dir.y));
            let multiple_scattering = vec3<f32>(0.48, 0.48, 0.46) * (1.0 - sun_transmittance) * 0.42;
            let silver_lining = pow(max(dot(ray_dir, sun_dir), 0.0), 14.0)
                * (1.0 - smoothstep(0.08, 0.75, density)) * direct * 0.85;
            let ambient_occlusion = exp(-density * 1.15 - light_depth * 0.35);
            let lighting = sky_ambient * (0.27 + powder * 0.16) * ambient_occlusion
                + sun_color * direct * phase * (0.44 + powder * 0.48)
                + multiple_scattering + sun_color * silver_lining;
            let distance_fade = exp(-t * 0.00012);
            let atmospheric_color = mix(sky_ambient, lighting, distance_fade);
            accumulated_color += atmospheric_color * sample_alpha * transmittance;
            transmittance *= 1.0 - sample_alpha;
            if transmittance < 0.025 { break; }
        }
        t += step_len;
    }

    let alpha = (1.0 - transmittance) * clamp(uniforms.sky_visibility, 0.0, 1.0);
    if alpha < 0.002 { return vec4<f32>(0.0); }
    return vec4<f32>(accumulated_color / max(1.0 - transmittance, 1e-5), alpha);
}

@compute @workgroup_size(8, 8, 1)
fn march(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(cloud_output);
    if id.x >= size.x || id.y >= size.y { return; }
    textureStore(cloud_output, vec2<i32>(id.xy), raymarch_clouds(id.xy));
}

@group(0) @binding(0) var cloud_texture: texture_2d<f32>;
@group(0) @binding(1) var upsample_depth: texture_2d<f32>;

struct CompositeVertex {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_composite(@builtin(vertex_index) index: u32) -> CompositeVertex {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: CompositeVertex;
    out.position = vec4<f32>(positions[index], 0.0, 1.0);
    return out;
}

@fragment
fn fs_composite(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let full_size = textureDimensions(upsample_depth);
    let cloud_size = textureDimensions(cloud_texture);
    let pixel = min(vec2<u32>(position.xy), full_size - vec2<u32>(1u));
    let center_depth = textureLoad(upsample_depth, vec2<i32>(pixel), 0).x;
    let cloud_pos = (vec2<f32>(pixel) + vec2<f32>(0.5))
        * vec2<f32>(cloud_size) / vec2<f32>(full_size) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(cloud_pos));
    let fraction = fract(cloud_pos);
    var sum = vec4<f32>(0.0);
    var total = 0.0;

    for (var y = 0; y <= 1; y++) {
        for (var x = 0; x <= 1; x++) {
            let offset = vec2<i32>(x, y);
            let cloud_pixel = clamp(base + offset, vec2<i32>(0), vec2<i32>(cloud_size) - vec2<i32>(1));
            let depth_pixel = min(vec2<u32>(cloud_pixel) * 2u + vec2<u32>(1u), full_size - vec2<u32>(1u));
            let sample_depth = textureLoad(upsample_depth, vec2<i32>(depth_pixel), 0).x;
            let same_layer = (center_depth >= 0.999999) == (sample_depth >= 0.999999);
            let depth_weight = select(0.0, exp(-abs(center_depth - sample_depth) * 90.0), same_layer);
            let wx = select(1.0 - fraction.x, fraction.x, x == 1);
            let wy = select(1.0 - fraction.y, fraction.y, y == 1);
            let weight = depth_weight * wx * wy;
            sum += textureLoad(cloud_texture, cloud_pixel, 0) * weight;
            total += weight;
        }
    }

    if total < 1e-5 {
        let nearest = clamp(vec2<i32>(round(cloud_pos)), vec2<i32>(0), vec2<i32>(cloud_size) - vec2<i32>(1));
        return textureLoad(cloud_texture, nearest, 0);
    }
    return sum / total;
}
