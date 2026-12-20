// Sun and moon billboards, Minecraft style: square discs whose edges follow
// the sun's path across the sky. Instance 0 is the sun, instance 1 the moon.
//
// Output is premultiplied alpha (the pipeline blends with
// PREMULTIPLIED_ALPHA_BLENDING): the disc is opaque (alpha 1, hides the
// stars), the corona around it is purely additive (alpha 0).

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

/// Billboard distance from the camera (inside the far plane).
const DISTANCE: f32 = 180.0;
/// Half angular size of the sun / moon disc (radians).
const SUN_HALF_ANGLE: f32 = 0.042;
const MOON_HALF_ANGLE: f32 = 0.034;
/// The quad spans this many disc half-sizes, leaving room for the corona.
const QUAD_SCALE: f32 = 3.2;
/// Disc brightness in HDR units at noon (the bloom spreads it).
const SUN_INTENSITY: f32 = 14.0;
const MOON_INTENSITY: f32 = 1.35;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) packed:   u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    /// Position on the quad in disc half-sizes (disc edge at |x|,|y| = 1).
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) body: u32,
};

/// Colour of direct sunlight after its path through the air (same as
/// `sun_light_color` in sky.wgsl).
fn sun_light_color(sun_y: f32) -> vec3<f32> {
    let air_mass = clamp(1.0 / max(sun_y + 0.12, 0.12), 1.0, 8.5);
    return exp(-vec3<f32>(0.025, 0.070, 0.170) * air_mass);
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@vertex
fn vs_sun(model: VertexInput, @builtin(instance_index) instance: u32) -> VertexOutput {
    var out: VertexOutput;
    let is_moon = instance == 1u;
    let dir = normalize(select(uniforms.sun_position, uniforms.moon_position, is_moon));
    let half_angle = select(SUN_HALF_ANGLE, MOON_HALF_ANGLE, is_moon);

    // The sun's path circles the X axis: align one edge with that axis and
    // the other with the direction of motion.
    var right = vec3<f32>(1.0, 0.0, 0.0) - dir * dir.x;
    if dot(right, right) < 1e-4 {
        right = vec3<f32>(0.0, 0.0, 1.0);
    }
    right = normalize(right);
    let up = cross(dir, right);

    let half_size = tan(half_angle) * DISTANCE * QUAD_SCALE;
    let world_pos = uniforms.camera_pos + dir * DISTANCE
        + (right * model.position.x + up * model.position.y) * half_size;

    out.clip_position = uniforms.view_proj * vec4<f32>(world_pos, 1.0);
    // Just in front of the far plane: behind all terrain, over the sky.
    out.clip_position.z = out.clip_position.w * 0.99999;
    out.local = model.position.xy * QUAD_SCALE;
    out.body = instance;
    return out;
}

/// Fades the corona out before the quad's edge so it never shows.
fn quad_fade(local: vec2<f32>) -> f32 {
    let m = max(abs(local.x), abs(local.y));
    return 1.0 - smoothstep(QUAD_SCALE * 0.72, QUAD_SCALE * 0.98, m);
}

fn shade_sun(local: vec2<f32>, aa: f32) -> vec4<f32> {
    let sun_y = normalize(uniforms.sun_position).y;
    let light = sun_light_color(sun_y);
    let low = 1.0 - smoothstep(0.0, 0.30, sun_y);

    let m = max(abs(local.x), abs(local.y));
    let disc = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, m);

    // White-hot core, a warmer rim towards the square's edge, and a hint of
    // the Minecraft sun's lighter centre.
    let core = 1.0 - smoothstep(0.15, 0.95, m);
    let rim_tint = mix(vec3<f32>(1.0, 0.86, 0.55), vec3<f32>(1.0, 0.62, 0.30), low);
    let disc_color = mix(rim_tint, vec3<f32>(1.0, 0.98, 0.94), core * 0.75 + 0.25)
        * light * SUN_INTENSITY * mix(1.0, 0.55, low);

    // Round corona hugging the square, plus a wider soft halo.
    let r = length(local);
    let corona = exp(-max(r - 0.85, 0.0) * 3.2) * 0.55 + exp(-r * 0.9) * 0.18;
    let corona_color = light * mix(vec3<f32>(1.0, 0.95, 0.85), vec3<f32>(1.0, 0.65, 0.35), low)
        * corona * quad_fade(local) * 2.2;

    return vec4<f32>(disc_color * disc + corona_color * (1.0 - disc), disc);
}

fn shade_moon(local: vec2<f32>, aa: f32) -> vec4<f32> {
    let m = max(abs(local.x), abs(local.y));
    let disc = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, m);

    // Pixel-art surface: 8×8 texels of grey "maria" on a pale face.
    let texel = floor((local * 0.5 + 0.5) * 8.0);
    let n = hash21(texel + vec2<f32>(3.0, 11.0));
    let blob = hash21(floor(texel * 0.5) + vec2<f32>(7.0, 1.0));
    var shade = 1.0 - 0.12 * n;
    shade -= select(0.0, 0.20, blob > 0.62);
    let edge_dark = mix(1.0, 0.82, smoothstep(0.55, 1.0, m));
    let moon_color = vec3<f32>(0.86, 0.89, 0.97) * shade * edge_dark * MOON_INTENSITY;

    let r = length(local);
    let corona = exp(-max(r - 0.9, 0.0) * 3.5) * 0.10;
    let corona_color = vec3<f32>(0.55, 0.65, 0.95) * corona * quad_fade(local);

    return vec4<f32>(moon_color * disc + corona_color * (1.0 - disc), disc);
}

@fragment
fn fs_sun(in: VertexOutput) -> @location(0) vec4<f32> {
    // Edge anti-aliasing width, taken in uniform control flow.
    let aa = max(length(fwidth(in.local)) * 0.75, 0.002);
    let is_moon = in.body == 1u;
    let body_y = select(normalize(uniforms.sun_position).y, normalize(uniforms.moon_position).y, is_moon);

    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    let open_sky = clamp(uniforms.sky_visibility, 0.0, 1.0)
        * select(0.0, 1.0, uniforms.camera_pos.y >= 0.0);
    // Sinks behind the horizon over a few degrees.
    let visibility = smoothstep(-0.06, 0.02, body_y) * open_sky * mix(1.0, 0.06, rain);
    if visibility <= 0.001 || uniforms.is_underwater > 0.5 {
        discard;
    }

    var out: vec4<f32>;
    if is_moon {
        out = shade_moon(in.local, aa);
    } else {
        out = shade_sun(in.local, aa);
    }
    out = out * visibility;
    if out.a < 0.001 && max(out.r, max(out.g, out.b)) < 1e-4 {
        discard;
    }
    return out;
}
