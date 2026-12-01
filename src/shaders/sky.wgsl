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

// ---------------------------------------------------------------------------
// Stałe
// ---------------------------------------------------------------------------
const TAU:                  f32 = 6.28318530718;
const PI:                   f32 = 3.14159265359;
const MIE_G:                f32 = 0.78;   // asymetria fazy Mie
const STAR_DENSITY:         f32 = 420.0;  // gęstość pola gwiazd
const MOON_DISK_THRESHOLD:  f32 = 0.9985; // próg kąta dysku księżyca
const MOON_DISK_HALF_ANGLE: f32 = 0.0045; // połowa kąta dysku księżyca [rad]
const PLANET_RADIUS:        f32 = 6400.0;
const ATMOSPHERE_HEIGHT:    f32 = 120.0;
const BETA_RAYLEIGH:         vec3<f32> = vec3<f32>(0.006, 0.014, 0.034);
const BETA_MIE:              vec3<f32> = vec3<f32>(0.012, 0.012, 0.012);

// ---------------------------------------------------------------------------
// Struktury
// ---------------------------------------------------------------------------
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) packed:   u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc_pos:    vec2<f32>,
    @location(1) world_dir:  vec3<f32>,   // kierunek widoku interpolowany z VS
};

// Zestaw parametrów atmosferycznych obliczanych raz w fs_sky
// i przekazywanych do funkcji pomocniczych.
struct AtmosParams {
    sun_dir:  vec3<f32>,
    moon_dir: vec3<f32>,
    day:      f32,
    dusk:     f32,
    night:    f32,
    sun_h:    f32,
};

// ---------------------------------------------------------------------------
// Vertex shader — kierunek widoku obliczany tu raz, nie w każdym fragmencie
// ---------------------------------------------------------------------------
@vertex
fn vs_sky(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    // Exactly on the far plane: drawn after terrain with LessEqual, only
    // uncovered pixels (depth still cleared to 1.0) pass.
    out.clip_position = vec4<f32>(model.position.xy, 1.0, 1.0);
    out.ndc_pos       = model.position.xy;

    let clip    = vec4<f32>(model.position.xy, 1.0, 1.0);
    let world_h = uniforms.inv_view_proj * clip;
    out.world_dir = world_h.xyz / world_h.w - uniforms.camera_pos;
    return out;
}


// ---------------------------------------------------------------------------
// Hash / noise (sin-free: `sin` runs on the scarce XU pipe)
// ---------------------------------------------------------------------------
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

fn value_noise(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    let a = hash21(cell);
    let b = hash21(cell + vec2<f32>(1.0, 0.0));
    let c = hash21(cell + vec2<f32>(0.0, 1.0));
    let d = hash21(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

/// Four octaves, normalised to 0..1.
fn fbm(p: vec2<f32>) -> f32 {
    var q = p;
    var v = 0.5333 * value_noise(q);
    q = q * 2.03 + vec2<f32>(5.2, 1.3);
    v += 0.2667 * value_noise(q);
    q = q * 2.01 + vec2<f32>(1.7, 9.2);
    v += 0.1333 * value_noise(q);
    q = q * 2.02 + vec2<f32>(8.3, 2.8);
    v += 0.0667 * value_noise(q);
    return v;
}

/// Two octaves: enough for the light-direction tap of the cloud shading.
fn fbm_lite(p: vec2<f32>) -> f32 {
    return 0.6667 * value_noise(p) + 0.3333 * value_noise(p * 2.03 + vec2<f32>(5.2, 1.3));
}

// ---------------------------------------------------------------------------
// Analytic sky dome: a three-state gradient (day / dusk / night) instead of a
// ray-marched atmosphere. The horizon colour matches the terrain haze
// (`horizon_color` in terrain.wgsl), so distant terrain fades into the sky.
// ---------------------------------------------------------------------------
fn horizon_fog_color(view_dir: vec3<f32>, ap: AtmosParams) -> vec3<f32> {
    let color = vec3<f32>(0.70, 0.84, 0.98) * ap.day
        + vec3<f32>(0.010, 0.014, 0.034) * ap.night
        + vec3<f32>(0.96, 0.52, 0.30) * ap.dusk * 0.55;
    let flat_sun = normalize(vec3<f32>(ap.sun_dir.x, 0.0, ap.sun_dir.z) + vec3<f32>(1e-4));
    let flat_view = normalize(vec3<f32>(view_dir.x, 0.0, view_dir.z) + vec3<f32>(1e-4));
    let forward = max(dot(flat_view, flat_sun), 0.0);
    let f2 = forward * forward;
    let f6 = f2 * f2 * f2;
    return color + vec3<f32>(1.0, 0.72, 0.42) * f6 * (0.10 * ap.day + 0.35 * ap.dusk);
}

fn sky_gradient(view_dir: vec3<f32>, ap: AtmosParams) -> vec3<f32> {
    let y = max(view_dir.y, 0.0);
    let u = 1.0 - y;
    let u2 = u * u;
    let w = u2 * u;                 // 1 at the horizon, falls off quickly upwards
    let flat_sun = normalize(vec3<f32>(ap.sun_dir.x, 0.0, ap.sun_dir.z) + vec3<f32>(1e-4));
    let flat_view = normalize(vec3<f32>(view_dir.x, 0.0, view_dir.z) + vec3<f32>(1e-4));
    let toward = clamp(dot(flat_view, flat_sun) * 0.5 + 0.5, 0.0, 1.0);
    let toward2 = toward * toward;

    // Day: deep blue zenith, pale haze at the horizon, a touch of warmth
    // around the sun.
    let day_zenith = vec3<f32>(0.12, 0.30, 0.72);
    let day_mid    = vec3<f32>(0.30, 0.55, 0.90);
    let day_horiz  = vec3<f32>(0.70, 0.84, 0.98);
    var day_col = mix(mix(day_zenith, day_mid, smoothstep(0.0, 0.5, 1.0 - y)), day_horiz, w);
    day_col += vec3<f32>(0.16, 0.10, 0.02) * toward2 * w;

    // Dusk: indigo above, orange on the sun side, mauve opposite it.
    let dusk_zenith = vec3<f32>(0.09, 0.13, 0.36);
    let dusk_horiz  = mix(vec3<f32>(0.60, 0.40, 0.60), vec3<f32>(1.00, 0.52, 0.24), toward);
    var dusk_col = mix(dusk_zenith, dusk_horiz, u2);
    dusk_col += vec3<f32>(1.0, 0.60, 0.28) * w * toward2 * 0.30;

    // Night: near-black blue with a faint lift towards the horizon and a
    // wash of moonlight.
    let night_col = mix(vec3<f32>(0.004, 0.009, 0.030), vec3<f32>(0.024, 0.040, 0.092), w)
        + vec3<f32>(0.018, 0.028, 0.058) * uniforms.moon_intensity * (0.35 + 0.65 * w);

    var col = mix(night_col, day_col, ap.day);
    col = mix(col, dusk_col, ap.dusk * 0.88);
    return col;
}

// ---------------------------------------------------------------------------
// Sun (powers by repeated squaring)
// ---------------------------------------------------------------------------
fn sun_glow(view_dir: vec3<f32>, ap: AtmosParams) -> vec3<f32> {
    let above = smoothstep(-0.12, 0.04, ap.sun_h);
    if above <= 0.001 { return vec3<f32>(0.0); }

    let cos_s = clamp(dot(view_dir, ap.sun_dir), 0.0, 1.0);
    let c2   = cos_s  * cos_s;
    let c4   = c2     * c2;
    let c8   = c4     * c4;
    let c16  = c8     * c8;
    let c32  = c16    * c16;
    let c64  = c32    * c32;
    let c128 = c64    * c64;
    let core  = c128 * c32;         // ≈ cos^160
    let inner = c32 * c4;           // ≈ cos^36
    let outer = c8;
    let halo  = c2 * sqrt(cos_s) * 0.03;   // cos^2.5

    let horizon_boost = 1.0 - smoothstep(-0.12, 0.42, ap.sun_h);
    let warm = mix(vec3<f32>(1.0, 0.82, 0.54), vec3<f32>(1.0, 0.97, 0.93),
                   smoothstep(0.12, 0.75, ap.sun_h));

    return warm * (core * 1.8 + inner * 0.52 + outer * 0.12 + halo * 0.8)
        * sqrt(above) * (0.65 + 0.45 * horizon_boost);
}

// ---------------------------------------------------------------------------
// Clouds: a single flat layer projected onto the sky, so they shrink towards
// the horizon in perspective. Shaded by one density tap towards the sun
// (thick towards the sun = dark base, thin = bright silver rim), then blended
// over the sky rather than added to it. Returns (rgb, alpha).
// ---------------------------------------------------------------------------
fn cloud_layer(view_dir: vec3<f32>, ap: AtmosParams, time: f32) -> vec4<f32> {
    let vis = clamp(ap.day * 1.4 + ap.dusk * 0.8 + ap.night * 0.18, 0.0, 1.0);
    let y = view_dir.y;
    if vis <= 0.001 || y <= 0.015 { return vec4<f32>(0.0); }

    let p = view_dir.xz / (y + 0.14) * 0.42 + vec2<f32>(time * 0.010, time * 0.004);
    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    let threshold = mix(0.54, 0.36, rain);
    let n = fbm(p);
    let coverage = smoothstep(threshold, threshold + 0.24, n);
    let fade = smoothstep(0.015, 0.22, y);
    var alpha = coverage * fade * vis;
    if alpha <= 0.002 { return vec4<f32>(0.0); }

    // Density one step towards the sun decides how much light gets through.
    let sun_flat = ap.sun_dir.xz / max(length(ap.sun_dir.xz), 1e-3);
    let toward_sun = fbm_lite(p + sun_flat * 0.07);
    let lit = clamp(0.55 + (n - toward_sun) * 3.2, 0.0, 1.0);
    let thin = 1.0 - smoothstep(threshold, threshold + 0.40, n);
    let sun_align = max(dot(view_dir, ap.sun_dir), 0.0);
    let sa2 = sun_align * sun_align;

    var lit_col = mix(vec3<f32>(0.46, 0.52, 0.66), vec3<f32>(1.0, 0.99, 0.97), ap.day);
    lit_col = mix(lit_col, vec3<f32>(1.0, 0.64, 0.40), ap.dusk * 0.75);
    lit_col = mix(lit_col, vec3<f32>(0.10, 0.12, 0.20), ap.night * 0.9);
    var shade_col = lit_col * vec3<f32>(0.56, 0.63, 0.80);
    shade_col = mix(shade_col, vec3<f32>(0.46, 0.30, 0.46), ap.dusk * 0.55);

    var col = mix(shade_col, lit_col, lit);
    col += vec3<f32>(1.0, 0.90, 0.72) * thin * sa2 * sa2 * (0.20 + 0.40 * ap.day) * (1.0 - ap.night);
    col = mix(col, vec3<f32>(0.24, 0.28, 0.34), rain * 0.85);
    alpha = min(alpha * mix(1.0, 1.15, rain), 0.94);
    return vec4<f32>(col, alpha);
}

// ---------------------------------------------------------------------------
// Pole gwiazd z migotaniem
// ---------------------------------------------------------------------------
fn star_field(view_dir: vec3<f32>, time: f32, night_factor: f32) -> vec3<f32> {
    if night_factor < 0.01 { return vec3<f32>(0.0); }

    let p = floor(view_dir * STAR_DENSITY);
    let h = hash21(p.xz + vec2<f32>(p.y, p.y * 0.37));
    if h < 0.978 { return vec3<f32>(0.0); }

    let twinkle    = 0.75 + 0.25 * sin(time * mix(1.5, 4.0, hash11(h * 73.0)) + h * TAU);
    let horizon    = smoothstep(0.02, 0.16, view_dir.y);
    let brightness = smoothstep(0.978, 0.9995, h) * twinkle * horizon * night_factor;

    let warm_star = vec3<f32>(1.00, 0.90, 0.74);
    let cool_star = vec3<f32>(0.78, 0.88, 1.00);
    let tint      = mix(warm_star, cool_star, hash11(h * 91.7));

    return tint * brightness * 1.25;
}

fn milky_way(view_dir: vec3<f32>, night_factor: f32) -> vec3<f32> {
    if night_factor < 0.01 { return vec3<f32>(0.0); }

    let galactic_pole = normalize(vec3<f32>(-0.31, 0.86, 0.40));
    let band = exp(-abs(dot(view_dir, galactic_pole)) * 20.0);
    let longitude = atan2(view_dir.z, view_dir.x) / TAU + 0.5;
    let latitude = atan2(view_dir.y, length(view_dir.xz)) / PI + 0.5;
    let dust = fbm(vec2<f32>(longitude * 32.0, latitude * 18.0));
    let structure = smoothstep(0.28, 0.74, dust) * (0.55 + 0.45 * (1.0 - dust));
    let horizon = smoothstep(-0.02, 0.14, view_dir.y);
    return vec3<f32>(0.30, 0.39, 0.62) * band * structure * horizon * night_factor * 0.20;
}

// ---------------------------------------------------------------------------
// Smugi meteorów (shooting stars) — animowane w czasie
// ---------------------------------------------------------------------------
fn shooting_stars(view_dir: vec3<f32>, time: f32, night_factor: f32) -> vec3<f32> {
    if night_factor < 0.01 { return vec3<f32>(0.0); }

    let horizon = smoothstep(0.02, 0.14, view_dir.y);
    if horizon < 0.001 { return vec3<f32>(0.0); }

    var result = vec3<f32>(0.0);

    // 3 niezależne meteory z różnymi fazami
    for (var i = 0u; i < 3u; i++) {
        let fi     = f32(i);
        let period = 7.0 + fi * 4.3;                    // okresy: 7, 11.3, 15.6 s
        let t      = fract((time * 0.2 + fi * 0.37) / period);
        if t > 0.18 { continue; }                        // smuga widoczna przez 18% okresu

        let fade = smoothstep(0.0, 0.04, t) * smoothstep(0.18, 0.10, t);
        if fade < 0.001 { continue; }

        // Losowy kierunek startu i trajektoria dla każdego meteoru
        let seed   = fi * 13.7;
        let start  = normalize(vec3<f32>(
            sin(seed * 1.3) * 0.8, 0.3 + hash11(seed) * 0.5, cos(seed * 2.1) * 0.8));
        let trail  = normalize(vec3<f32>(sin(seed * 0.7), -0.4, cos(seed * 1.9)));

        // Pozycja głowicy meteoru wzdłuż trajektorii
        let head_pos = normalize(start + trail * t * 3.5);
        let cos_h    = dot(view_dir, head_pos);

        // Smuga: punkty wzdłuż trail za głowicą
        var streak = 0.0;
        for (var s = 0u; s < 8u; s++) {
            let sf      = f32(s) / 7.0;
            let seg_pos = normalize(start + trail * (t - sf * 0.06) * 3.5);
            let cos_seg = dot(view_dir, seg_pos);
            streak     += pow(max(cos_seg, 0.0), 800.0) * (1.0 - sf * 0.85);
        }

        result += vec3<f32>(0.95, 0.92, 0.85) * streak * fade * night_factor * horizon * 2.5;
    }

    return result;
}

// ---------------------------------------------------------------------------
// Aurora borealis — pionowe kurtyny przy głębokiej nocy
// ---------------------------------------------------------------------------
fn aurora(view_dir: vec3<f32>, time: f32, night_factor: f32) -> vec3<f32> {
    // Pojawia się tylko przy mocnej nocy i dość wysoko nad horyzontem
    let strength = smoothstep(0.65, 0.95, night_factor);
    if strength < 0.001 { return vec3<f32>(0.0); }

    // Aurora żyje tylko powyżej horyzontu
    let h = clamp(view_dir.y, 0.0, 1.0);
    if h < 0.02 { return vec3<f32>(0.0); }

    let lon = atan2(view_dir.z, view_dir.x) / TAU; // 0..1

    // Pionowe kurtyny — kilka harmonicznych w osi lon
    let wave1 = sin(lon * 8.0  + time * 0.18) * 0.5 + 0.5;
    let wave2 = sin(lon * 13.0 - time * 0.11) * 0.5 + 0.5;
    let wave3 = sin(lon * 5.0  + time * 0.07 + 1.4) * 0.5 + 0.5;
    let curtain = wave1 * 0.5 + wave2 * 0.3 + wave3 * 0.2;

    // Pionowa obwiednia: wąski pas na średnich wysokościach
    let height_band = smoothstep(0.0, 0.12, h) * smoothstep(0.72, 0.30, h);

    // Wewnętrzne migotanie
    let shimmer = sin(lon * 42.0 + time * 1.3) * 0.5 + 0.5;
    let intensity = curtain * height_band * (0.6 + shimmer * 0.4);

    if intensity < 0.001 { return vec3<f32>(0.0); }

    // Gradient koloru: zielono-teal u dołu → fioletowy u góry
    let green  = vec3<f32>(0.10, 0.72, 0.38);
    let purple = vec3<f32>(0.42, 0.12, 0.68);
    let teal   = vec3<f32>(0.05, 0.60, 0.72);
    let hue    = mix(mix(green, teal, wave2), purple, h * 0.6);

    return hue * intensity * strength * 0.45;
}

// ---------------------------------------------------------------------------
// Dysk księżyca z detalem powierzchni i bezpiecznym tangent-frame
// ---------------------------------------------------------------------------
fn moon_disk(view_dir: vec3<f32>, ap: AtmosParams) -> vec3<f32> {
    if ap.night < 0.01 { return vec3<f32>(0.0); }

    let cos_m = dot(view_dir, ap.moon_dir);

    if cos_m < MOON_DISK_THRESHOLD {
        let halo = pow(max(cos_m, 0.0), 64.0) * 0.03
                 + pow(max(cos_m, 0.0), 12.0) * 0.008;
        return vec3<f32>(0.52, 0.58, 0.76) * halo * ap.night;
    }

    // Bezpieczny tangent-frame — unika degeneracji gdy moon_dir ≈ up
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0),
                        vec3<f32>(1.0, 0.0, 0.0),
                        abs(ap.moon_dir.y) > 0.99);
    let right  = normalize(cross(ap.moon_dir, up_ref));
    let up     = normalize(cross(right, ap.moon_dir));

    let disk_uv = vec2<f32>(
        dot(view_dir - ap.moon_dir, right),
        dot(view_dir - ap.moon_dir, up)
    ) / MOON_DISK_HALF_ANGLE;

    let disk_r2 = dot(disk_uv, disk_uv);
    if disk_r2 > 1.0 { return vec3<f32>(0.0); }

    let limb           = sqrt(max(0.0, 1.0 - disk_r2));
    let limb_darkening = mix(0.58, 1.0, limb);
    let disk_mask      = 1.0 - smoothstep(0.95, 1.0, disk_r2);

    // Subtelny detail powierzchni — kratery przez hash noise
    let crater_noise = hash21(disk_uv * 8.0)  * 0.04
                     + hash21(disk_uv * 19.0) * 0.02
                     - 0.03;
    let surface_detail = 1.0 + crater_noise;

    let surface_tint = mix(
        vec3<f32>(0.92, 0.88, 0.74),
        vec3<f32>(0.85, 0.91, 0.98),
        clamp(ap.moon_dir.y * 2.0, 0.0, 1.0),
    );

    let halo = vec3<f32>(0.52, 0.58, 0.76)
        * (pow(max(cos_m, 0.0), 20.0) * 0.014
         + pow(max(cos_m, 0.0), 72.0) * 0.045);

    return (surface_tint * limb_darkening * surface_detail * disk_mask + halo) * ap.night;
}

fn rainbow(view_dir: vec3<f32>, ap: AtmosParams) -> vec3<f32> {
    let rain_vis = smoothstep(0.04, 0.42, uniforms.rain_factor)
        * (1.0 - smoothstep(0.72, 1.0, uniforms.rain_factor));
    let vis = smoothstep(0.02, 0.18, ap.sun_h)
        * (1.0 - smoothstep(0.35, 0.55, ap.sun_h)) * rain_vis;
    if vis < 0.001 { return vec3<f32>(0.0); }

    let anti_sun  = normalize(vec3<f32>(-ap.sun_dir.x, ap.sun_dir.y, -ap.sun_dir.z));
    let cos_angle = clamp(dot(view_dir, anti_sun), -1.0, 1.0);
    let angle_deg = degrees(acos(cos_angle));   // 0..180°

    let arc       = 1.0 - smoothstep(0.0, 1.0, abs(angle_deg - 42.0) / 2.0);
    if arc < 0.001 { return vec3<f32>(0.0); }

    let arc_r = 1.0 - smoothstep(0.0, 1.0, abs(angle_deg - 42.5) / 1.4);
    let arc_g = 1.0 - smoothstep(0.0, 1.0, abs(angle_deg - 42.0) / 1.4);
    let arc_b = 1.0 - smoothstep(0.0, 1.0, abs(angle_deg - 41.5) / 1.4);

    let height_mask = smoothstep(-0.05, 0.15, view_dir.y);

    return vec3<f32>(arc_r, arc_g, arc_b) * arc * height_mask * vis * 0.28;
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

    if uniforms.is_underwater > 0.5 {
        return underwater_color(in.ndc_pos, view_dir, uniforms.time);
    }

    var ap: AtmosParams;
    ap.sun_dir  = normalize(uniforms.sun_position);
    ap.moon_dir = normalize(uniforms.moon_position);
    ap.sun_h    = ap.sun_dir.y;
    ap.day      = smoothstep(-0.02, 0.22,  ap.sun_h);
    ap.dusk     = 1.0 - smoothstep(0.02, 0.34, abs(ap.sun_h));
    ap.night    = clamp(-ap.sun_h * 4.0 - 0.05, 0.0, 1.0);

    let open_sky = clamp(uniforms.sky_visibility, 0.0, 1.0)
        * select(0.0, 1.0, uniforms.camera_pos.y >= 0.0);
    let rain = clamp(uniforms.rain_factor, 0.0, 1.0);
    let celestial_visibility = open_sky * mix(1.0, 0.08, rain);
    let night_sky = ap.night * celestial_visibility;

    var sky = sky_gradient(view_dir, ap);
    let horizon_airglow = exp2(-abs(view_dir.y) * 23.0) * ap.night * 0.035;
    sky += vec3<f32>(0.12, 0.18, 0.32) * horizon_airglow;
    // Overcast weather keeps a brighter horizon and a darker zenith.
    if rain > 0.001 {
        let overcast_h = sqrt(clamp(view_dir.y * 0.5 + 0.5, 0.0, 1.0));
        let overcast = mix(vec3<f32>(0.43, 0.47, 0.51), vec3<f32>(0.15, 0.18, 0.23), overcast_h);
        sky = mix(sky, overcast, rain * 0.74);
    }
    let horizon_match = 1.0 - smoothstep(0.0, 0.045, abs(view_dir.y));
    if horizon_match > 0.001 {
        sky = mix(sky, horizon_fog_color(view_dir, ap), horizon_match * 0.82);
    }

    sky += sun_glow(view_dir, ap) * celestial_visibility;
    sky += star_field(view_dir, uniforms.time, night_sky);
    sky += milky_way(view_dir, night_sky);
    sky += shooting_stars(view_dir, uniforms.time, night_sky);
    sky += aurora(view_dir, uniforms.time, night_sky);
    sky += moon_disk(view_dir, ap) * celestial_visibility;

    let clouds = cloud_layer(view_dir, ap, uniforms.time);
    sky = mix(sky, clouds.rgb, clouds.a * open_sky);

    sky += rainbow(view_dir, ap) * open_sky;

    if ap.dusk > 0.01 {
        let band = max(0.0, 1.0 - abs(view_dir.y));
        let b2 = band * band;
        sky += vec3<f32>(1.0, 0.40, 0.16) * (b2 * sqrt(band)) * ap.dusk * 0.06;
    }

    sky *= vec3<f32>(0.98, 0.99, 1.02);
    return vec4<f32>(clamp(sky, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
