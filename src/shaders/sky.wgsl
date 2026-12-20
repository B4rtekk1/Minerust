// Sky dome: a Minecraft-style two-colour sky (deep zenith over a bright
// horizon band) whose colours follow the time of day, a sunrise/sunset fan
// towards the sun, a soft aureole around it and square stars that turn with
// the celestial sphere. The sun and moon discs are billboards (sun.wgsl).
//
// The palette block below is shared with terrain.wgsl and water.wgsl (fog
// and reflections), so distant land and water fade exactly into the sky.

struct Uniforms {
    view_proj:      mat4x4<f32>,
    inv_view_proj:  mat4x4<f32>,
    camera_pos:     vec3<f32>,
    time:           f32,
    sun_position:   vec3<f32>,
    is_underwater:  f32,
    _screen_size:   vec2<f32>,
    _water_level:   f32,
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

const TAU: f32 = 6.28318530718;
/// Star cells along one cube-face edge (one cell ≈ 1° of sky).
const STAR_GRID: f32 = 96.0;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) packed:   u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc_pos:   vec2<f32>,
    @location(1) world_dir: vec3<f32>,
};

@vertex
fn vs_sky(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    // Exactly on the far plane: drawn after terrain with LessEqual, only
    // uncovered pixels (depth still cleared to 1.0) pass.
    out.clip_position = vec4<f32>(model.position.xy, 1.0, 1.0);
    out.ndc_pos       = model.position.xy;
    let world_h = uniforms.inv_view_proj * vec4<f32>(model.position.xy, 1.0, 1.0);
    out.world_dir = world_h.xyz / world_h.w - uniforms.camera_pos;
    return out;
}

// ── Sky palette ─────────────────────────────────────────────────────────── //
// SHARED with terrain.wgsl and water.wgsl: keep the three copies identical.
struct SkyPalette {
    zenith:      vec3<f32>,
    horizon:     vec3<f32>,
    /// Sunrise / sunset fan colour and strength.
    glow:        vec3<f32>,
    glow_amount: f32,
};

/// Sky colours for a sun height (`sun_y`, -1..1) and rain (0..1). Keyframes:
/// night, blue hour, sunrise, golden hour, full day.
fn sky_palette(sun_y: f32, rain: f32) -> SkyPalette {
    let t0 = smoothstep(-0.32, -0.12, sun_y);
    let t1 = smoothstep(-0.12, 0.00, sun_y);
    let t2 = smoothstep(0.00, 0.16, sun_y);
    let t3 = smoothstep(0.16, 0.45, sun_y);

    var z = mix(vec3<f32>(0.0035, 0.0055, 0.0150), vec3<f32>(0.020, 0.030, 0.085), t0);
    z = mix(z, vec3<f32>(0.060, 0.100, 0.260), t1);
    z = mix(z, vec3<f32>(0.090, 0.200, 0.520), t2);
    z = mix(z, vec3<f32>(0.100, 0.240, 0.620), t3);

    var h = mix(vec3<f32>(0.0110, 0.0160, 0.0360), vec3<f32>(0.085, 0.080, 0.150), t0);
    h = mix(h, vec3<f32>(0.420, 0.360, 0.420), t1);
    h = mix(h, vec3<f32>(0.560, 0.580, 0.660), t2);
    h = mix(h, vec3<f32>(0.480, 0.620, 0.840), t3);

    var p: SkyPalette;
    p.glow_amount = smoothstep(-0.24, -0.03, sun_y) * (1.0 - smoothstep(0.03, 0.30, sun_y));
    p.glow = mix(vec3<f32>(0.85, 0.22, 0.08), vec3<f32>(1.10, 0.55, 0.22), smoothstep(-0.14, 0.10, sun_y));

    // Overcast: desaturated, darker zenith, flat grey horizon.
    let zl = dot(z, vec3<f32>(0.2126, 0.7152, 0.0722));
    let hl = dot(h, vec3<f32>(0.2126, 0.7152, 0.0722));
    z = mix(z, vec3<f32>(zl) * vec3<f32>(0.80, 0.86, 0.95), rain * 0.85);
    h = mix(h, vec3<f32>(hl) * vec3<f32>(0.78, 0.82, 0.88), rain * 0.80);
    p.zenith = z;
    p.horizon = h;
    p.glow_amount *= 1.0 - 0.85 * rain;
    return p;
}

/// Sky along `dir` without the sun's own glow. At `dir.y == 0` this is the
/// fog colour the terrain fades into.
fn sky_base(dir: vec3<f32>, sun_dir: vec3<f32>, rain: f32) -> vec3<f32> {
    let p = sky_palette(sun_dir.y, rain);
    let y = clamp(dir.y, 0.0, 1.0);
    let u = 1.0 - y;
    // Broad gradient plus a brighter band hugging the horizon.
    let w = max(u * u * u * u, exp2(-y * 16.0));
    var col = mix(p.zenith, p.horizon, w);

    // Sunrise / sunset fan: strongest on the horizon under the sun, it wraps
    // a little around the sky and fades with height.
    let flat_v = normalize(vec3<f32>(dir.x, 0.0, dir.z) + vec3<f32>(1e-4, 0.0, 0.0));
    let flat_s = normalize(vec3<f32>(sun_dir.x, 0.0, sun_dir.z) + vec3<f32>(1e-4, 0.0, 0.0));
    let facing = dot(flat_v, flat_s) * 0.5 + 0.5;
    let f2 = facing * facing;
    let fan = (f2 * f2 * 0.85 + facing * 0.15) * exp2(-y * 6.0);
    col = mix(col, p.glow, clamp(fan * p.glow_amount, 0.0, 0.92));
    // Faint pink band opposite the sun (Belt of Venus).
    let anti = (1.0 - facing) * (1.0 - facing);
    col += vec3<f32>(0.10, 0.05, 0.08) * anti * exp2(-y * 9.0) * p.glow_amount;
    return col;
}

/// Colour of direct sunlight after its path through the air: white at noon,
/// orange-red near the horizon.
fn sun_light_color(sun_y: f32) -> vec3<f32> {
    let air_mass = clamp(1.0 / max(sun_y + 0.12, 0.12), 1.0, 8.5);
    return exp(-vec3<f32>(0.025, 0.070, 0.170) * air_mass);
}
// ── End of shared sky palette ───────────────────────────────────────────── //

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

/// Soft glow of the atmosphere around the sun (the disc is in sun.wgsl).
fn sun_aureole(view_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let above = smoothstep(-0.12, 0.02, sun_dir.y);
    let c = dot(view_dir, sun_dir);
    let low = 1.0 - smoothstep(0.0, 0.35, sun_dir.y);
    let glow = exp((c - 1.0) * 380.0) * 1.10
        + exp((c - 1.0) * 45.0) * mix(0.20, 0.38, low)
        + exp((c - 1.0) * 7.0) * mix(0.06, 0.16, low);
    return sun_light_color(sun_dir.y) * glow * above;
}

/// Moonlit haze around the moon.
fn moon_glow(view_dir: vec3<f32>, moon_dir: vec3<f32>) -> vec3<f32> {
    let above = smoothstep(-0.05, 0.05, moon_dir.y);
    let c = dot(view_dir, moon_dir);
    let glow = exp((c - 1.0) * 220.0) * 0.06 + exp((c - 1.0) * 18.0) * 0.015;
    return vec3<f32>(0.55, 0.65, 0.90) * glow * above;
}

/// Small square stars, Minecraft-like, fixed on a sphere that turns with the
/// sun. `px` is the pixel footprint in star-grid cells (for anti-aliasing).
fn star_field(star_dir: vec3<f32>, px: f32) -> vec3<f32> {
    let a = abs(star_dir);
    var uv: vec2<f32>;
    var face: f32;
    if a.x >= a.y && a.x >= a.z {
        uv = star_dir.yz / a.x;
        face = select(0.0, 1.0, star_dir.x > 0.0);
    } else if a.y >= a.z {
        uv = star_dir.xz / a.y;
        face = select(2.0, 3.0, star_dir.y > 0.0);
    } else {
        uv = star_dir.xy / a.z;
        face = select(4.0, 5.0, star_dir.z > 0.0);
    }
    let grid = uv * STAR_GRID;
    let cell = floor(grid);
    let local = grid - cell;
    let seed = cell + vec2<f32>(face * 157.0, face * 71.0);
    let h = hash21(seed);
    if h < 0.935 {
        return vec3<f32>(0.0);
    }
    let center = vec2<f32>(0.25, 0.25) + 0.5 * vec2<f32>(hash21(seed + 17.3), hash21(seed + 41.9));
    let r = (h - 0.935) / 0.065;            // 0..1, also brightness rank
    let size = mix(0.045, 0.13, r * r);
    let q = abs(local - center);
    let m = max(q.x, q.y);
    let aa = max(px, 0.01);
    // Keep sub-pixel stars as faint dots instead of letting them flicker.
    let coverage = (1.0 - smoothstep(size - aa, size + aa, m)) * min(1.0, size / aa);
    let twinkle = 0.80 + 0.20 * sin(uniforms.time * (1.3 + 2.5 * hash21(seed + 3.1)) + h * TAU);
    let tint = mix(vec3<f32>(1.00, 0.90, 0.78), vec3<f32>(0.80, 0.88, 1.00), hash21(seed + 9.7));
    return tint * coverage * mix(0.35, 1.6, r) * twinkle;
}

fn rainbow(view_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let rain_vis = smoothstep(0.04, 0.42, uniforms.rain_factor)
        * (1.0 - smoothstep(0.72, 1.0, uniforms.rain_factor));
    let vis = smoothstep(0.02, 0.18, sun_dir.y) * (1.0 - smoothstep(0.35, 0.55, sun_dir.y)) * rain_vis;
    if vis < 0.001 { return vec3<f32>(0.0); }
    let anti_sun = normalize(vec3<f32>(-sun_dir.x, sun_dir.y, -sun_dir.z));
    let angle_deg = degrees(acos(clamp(dot(view_dir, anti_sun), -1.0, 1.0)));
    let arc = 1.0 - smoothstep(0.0, 1.0, abs(angle_deg - 42.0) / 2.0);
    if arc < 0.001 { return vec3<f32>(0.0); }
    let arc_r = 1.0 - smoothstep(0.0, 1.0, abs(angle_deg - 42.5) / 1.4);
    let arc_g = 1.0 - smoothstep(0.0, 1.0, abs(angle_deg - 42.0) / 1.4);
    let arc_b = 1.0 - smoothstep(0.0, 1.0, abs(angle_deg - 41.5) / 1.4);
    return vec3<f32>(arc_r, arc_g, arc_b) * arc * smoothstep(-0.05, 0.15, view_dir.y) * vis * 0.28;
}

fn underwater_color(ndc_pos: vec2<f32>, view_dir: vec3<f32>, time: f32) -> vec4<f32> {
    let uv       = ndc_pos * 0.5 + 0.5;
    let ripples  = sin(uv.x * 12.0 + time * 1.8) * sin(uv.y * 8.5 - time * 1.2);
    let caustics = ripples * 0.03 + sin((uv.x + uv.y) * 16.0 + time * 0.7) * 0.015;
    let depth_fog  = mix(vec3<f32>(0.012, 0.075, 0.22), vec3<f32>(0.05, 0.20, 0.36), uv.y);
    let up         = max(0.0, view_dir.y);
    let light_rays = up * up * (sin(uv.x * 18.0 + time * 2.0) * 0.5 + 0.5) * 0.10;
    let tint       = vec3<f32>(0.18, 0.42, 0.58) + vec3<f32>(0.08, 0.12, 0.14) * caustics;
    return vec4<f32>((depth_fog + tint + light_rays) * (1.0 + caustics), 1.0);
}

@fragment
fn fs_sky(in: VertexOutput) -> @location(0) vec4<f32> {
    let view_dir = normalize(in.world_dir);
    // Pixel footprint, taken in uniform control flow (derivatives).
    let px = length(fwidth(view_dir)) * STAR_GRID;

    if uniforms.is_underwater > 0.5 {
        return underwater_color(in.ndc_pos, view_dir, uniforms.time);
    }

    let sun_dir = normalize(uniforms.sun_position);
    let moon_dir = normalize(uniforms.moon_position);
    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    let open_sky = clamp(uniforms.sky_visibility, 0.0, 1.0)
        * select(0.0, 1.0, uniforms.camera_pos.y >= 0.0);
    let celestial = open_sky * mix(1.0, 0.08, rain);

    var sky = sky_base(view_dir, sun_dir, rain);
    // Below the horizon (past the edge of the world) the haze darkens gently.
    sky *= mix(1.0, 0.72, smoothstep(0.0, -0.5, view_dir.y));

    sky += sun_aureole(view_dir, sun_dir) * celestial;
    sky += moon_glow(view_dir, moon_dir) * celestial;

    // Stars: rotate the view into a frame that turns with the sun (its path
    // circles the X axis), so the night sky wheels overhead.
    let night = smoothstep(0.05, -0.22, sun_dir.y) * celestial;
    if night > 0.001 {
        let yz = normalize(sun_dir.yz + vec2<f32>(0.0, 1e-5));
        let s = yz.x;
        let c = yz.y;
        let star_dir = vec3<f32>(view_dir.x, view_dir.y * c - view_dir.z * s, view_dir.y * s + view_dir.z * c);
        let horizon_fade = smoothstep(-0.02, 0.18, view_dir.y);
        sky += star_field(star_dir, px) * night * horizon_fade * 0.55;
    }

    sky += rainbow(view_dir, sun_dir) * open_sky;
    return vec4<f32>(max(sky, vec3<f32>(0.0)), 1.0);
}
