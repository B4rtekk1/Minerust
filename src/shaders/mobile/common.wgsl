// Shared by every shader of the mobile renderer (src/app/scene/mobile.rs),
// which prepends this file to world.wgsl and sky.wgsl.
//
// Everything that is constant for a frame (sky palette, light per face
// direction, exposure) is computed on the CPU, so the shaders only
// interpolate, multiply and tone-map. There is one pass over the scene and no
// ray marching, shadow map, screen-space effect or HDR target.

struct Uniforms {
    view_proj:      mat4x4<f32>,
    inv_view_proj:  mat4x4<f32>,
    camera_pos:     vec3<f32>,
    time:           f32,
    sun_dir:        vec3<f32>,
    is_underwater:  f32,
    screen_size:    vec2<f32>,
    water_level:    f32,
    water_quality:  f32,
    moon_dir:       vec3<f32>,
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

/// `FrameLight` in src/app/scene/mobile.rs.
struct FrameLight {
    /// Sky overhead (rgb) and exposure (a).
    zenith: vec4<f32>,
    /// Sky at the horizon, (rgb); daylight 0..1 (a).
    horizon: vec4<f32>,
    /// Sunrise / sunset glow (rgb) and its strength (a).
    glow: vec4<f32>,
    /// Horizontal direction towards the sun (xy).
    sun_flat: vec4<f32>,
    /// Colour of direct sunlight.
    sun_color: vec4<f32>,
    /// Light per face direction (index into NORMALS): in the dark, …
    ambient_dark: array<vec4<f32>, 6>,
    /// … added per unit of sky exposure, …
    ambient_sky: array<vec4<f32>, 6>,
    /// … and direct sunlight on faces open to the sky.
    sun: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var texture_atlas: texture_2d_array<f32>;
/// Repeats: merged quads tile their texture without `fract` in the shader.
@group(0) @binding(2) var texture_sampler: sampler;
/// Baked resource-pack model quads (`model_quad_table` in shadow_grid.rs).
@group(0) @binding(3) var<storage, read> model_quads: array<u32>;
@group(0) @binding(4) var<uniform> frame: FrameLight;

/// What everything fades into underwater (the sky pass draws it too).
const UNDERWATER_COLOR = vec3<f32>(0.075, 0.26, 0.42);
/// UNDERWATER_RANGE in constants.rs: terrain beyond it is not drawn.
const UNDERWATER_RANGE: f32 = 48.0;

/// Exposure and Narkowicz's fit of the ACES filmic curve. The colour target
/// is 8-bit sRGB, so every material shader tone-maps its own output.
fn tonemap(color: vec3<f32>) -> vec3<f32> {
    let x = color * frame.zenith.a;
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Sky in the horizontal direction `flat_dir` (normalized) at height `y`.
fn sky_color(flat_dir: vec2<f32>, y_in: f32) -> vec3<f32> {
    let y = clamp(y_in, 0.0, 1.0);
    let u = 1.0 - y;
    let w = max(u * u * u * u, exp2(-y * 16.0));
    let facing = dot(flat_dir, frame.sun_flat.xy) * 0.5 + 0.5;
    let f2 = facing * facing;
    let fan = (f2 * f2 * 0.85 + facing * 0.15) * exp2(-y * 6.0);
    let sky = mix(frame.zenith.rgb, frame.horizon.rgb, w);
    return mix(sky, frame.glow.rgb, clamp(fan * frame.glow.a, 0.0, 0.92));
}

/// How much a point fades into UNDERWATER_COLOR, evaluated per vertex. There
/// is no other fog: in the open the view stays clear up to its edge.
fn haze_at(world_pos: vec3<f32>) -> f32 {
    if uniforms.is_underwater < 0.5 {
        return 0.0;
    }
    return smoothstep(4.0, UNDERWATER_RANGE * 0.9, length(world_pos.xz - uniforms.camera_pos.xz));
}
