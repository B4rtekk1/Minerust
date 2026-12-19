// Upsampling and tinting of the light shafts (god_rays.wgsl output), shared
// by composite.wgsl (no TAA) and taa.wgsl (added to the HDR scene before
// the resolve, so TAA averages the depth-aware upsampling across jittered
// silhouettes such as leaves against the sky). Appended to both shaders,
// which must declare `uniforms` (the scene uniforms: inv_view_proj,
// camera_pos, sun_position, moon_position, is_underwater), `scene_depth`
// (resolved depth) and `god_rays_texture`.

const GOD_RAYS_MAX_DISTANCE: f32 = 96.0;
const GOD_RAYS_DEPTH_EXP2_SCALE: f32 = 34.617359;

fn god_rays_world_from_ndc(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let world_h = uniforms.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return world_h.xyz / select(world_h.w, 1e-5, abs(world_h.w) < 1e-5);
}

/// Distance from the camera to the resolved-depth surface at `pixel`
/// (`depth` read from `scene_depth` there), capped at the march length.
fn god_rays_view_distance_at(pixel: vec2<i32>, depth: f32, depth_size: vec2<f32>) -> f32 {
    if depth >= 0.9999 {
        return GOD_RAYS_MAX_DISTANCE;
    }
    let pixel_uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / depth_size;
    let ndc = vec2<f32>(pixel_uv.x * 2.0 - 1.0, 1.0 - pixel_uv.y * 2.0);
    return min(length(god_rays_world_from_ndc(ndc, depth) - uniforms.camera_pos), GOD_RAYS_MAX_DISTANCE);
}

fn load_god_rays(pixel: vec2<i32>, size: vec2<u32>) -> vec4<f32> {
    let clamped_pixel = clamp(pixel, vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    return textureLoad(god_rays_texture, clamped_pixel, 0);
}

/// What `god_rays_at` needs that is the same for every pixel of a frame:
/// computed once per thread, not per sample (taa.wgsl upsamples the shafts
/// for every pixel of its tile and apron).
struct GodRaysSetup {
    /// False when no shafts can show (underwater, menu, light below the
    /// horizon): skip the texture reads entirely.
    enabled: bool,
    /// Light colour, already faded by the menu blur.
    color: vec3<f32>,
    size: vec2<u32>,
    size_f: vec2<f32>,
    depth_size_f: vec2<f32>,
};

fn god_rays_setup(blur: f32) -> GodRaysSetup {
    var s: GodRaysSetup;
    let sun_dir = normalize(uniforms.sun_position);
    let use_moon = sun_dir.y <= 0.02;
    let light_dir = select(sun_dir, normalize(uniforms.moon_position), use_moon);
    // The march already scales by the light's strength (god_rays.wgsl
    // `shaft_light`) and writes zero when there is no light.
    s.enabled = uniforms.is_underwater <= 0.5 && blur < 0.999 && light_dir.y > 0.02;
    // god_rays.wgsl stores in-scattering relative to the light's irradiance;
    // scale it by the direct light the terrain is lit with (terrain.wgsl
    // `vertex_lighting`), so a shaft matches the sunlit patch it ends on.
    let day_factor = clamp(sun_dir.y, 0.0, 1.0);
    let sun_irradiance = mix(vec3<f32>(1.0, 0.78, 0.52), vec3<f32>(1.0, 0.96, 0.86), day_factor)
        * 0.62 * day_factor;
    // The beam takes the colour of the light itself (golden at a low sun,
    // near white at noon); an extra warm tint turns it muddy brown over dark
    // ground.
    s.color = select(sun_irradiance * vec3<f32>(1.0, 0.97, 0.92), vec3<f32>(0.48, 0.62, 1.0) * 0.12, use_moon)
        * (1.0 - blur);
    s.size = textureDimensions(god_rays_texture);
    s.size_f = vec2<f32>(s.size);
    s.depth_size_f = vec2<f32>(textureDimensions(scene_depth));
    return s;
}

// Light shafts at full, half or quarter resolution (already accumulated and
// denoised), upsampled with a depth-aware 2×2 filter, for resolved-depth
// pixel `pixel` whose depth is `depth`.
fn god_rays_at(s: GodRaysSetup, pixel: vec2<i32>, depth: f32) -> vec3<f32> {
    if !s.enabled {
        return vec3<f32>(0.0);
    }
    let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / s.depth_size_f;
    let ray_coord = uv * s.size_f - vec2<f32>(0.5);
    let base = vec2<i32>(floor(ray_coord));
    let blend = fract(ray_coord);

    let r00 = load_god_rays(base, s.size);
    let r10 = load_god_rays(base + vec2<i32>(1, 0), s.size);
    let r01 = load_god_rays(base + vec2<i32>(0, 1), s.size);
    let r11 = load_god_rays(base + vec2<i32>(1, 1), s.size);

    // No shafts anywhere in this footprint (sky, caves, shade): skip the
    // depth unprojection and the weights altogether.
    let peak = max(max(max(r00.rgb, r10.rgb), max(r01.rgb, r11.rgb)), vec3<f32>(0.0));
    if max(peak.r, max(peak.g, peak.b)) < 0.0004 {
        return vec3<f32>(0.0);
    }

    let target_depth = god_rays_view_distance_at(pixel, depth, s.depth_size_f);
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
    if weight_sum > 1e-4 {
        return s.color * weighted_rays / weight_sum;
    }
    return s.color * bilinear_rays;
}

/// `god_rays_at` for a screen position (composite.wgsl, one call per pixel).
fn god_rays(uv: vec2<f32>, blur: f32) -> vec3<f32> {
    let s = god_rays_setup(blur);
    if !s.enabled {
        return vec3<f32>(0.0);
    }
    let size = textureDimensions(scene_depth);
    let pixel = vec2<i32>(min(vec2<u32>(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(size)), size - vec2<u32>(1u)));
    return god_rays_at(s, pixel, textureLoad(scene_depth, pixel, 0).r);
}
