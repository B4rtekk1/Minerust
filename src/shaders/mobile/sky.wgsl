// Mobile sky, sun and moon (after common.wgsl).

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) packed: u32,
};

struct SkyOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) direction: vec3<f32>,
};

@vertex
fn vs_sky(in: VertexInput) -> SkyOutput {
    var out: SkyOutput;
    // On the far plane, drawn after the terrain: only open pixels are shaded.
    out.clip_position = vec4<f32>(in.position.xy, 1.0, 1.0);
    let far = uniforms.inv_view_proj * vec4<f32>(in.position.xy, 1.0, 1.0);
    out.direction = far.xyz / far.w - uniforms.camera_pos;
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

/// Square stars on a grid over the upper hemisphere.
fn stars(dir: vec3<f32>) -> f32 {
    let grid = dir.xz / (1.0 + dir.y) * 90.0;
    let cell = floor(grid);
    let h = hash21(cell);
    if h < 0.965 {
        return 0.0;
    }
    let q = abs(grid - cell - 0.5);
    return (1.0 - step(0.16, max(q.x, q.y))) * (h - 0.965) * 28.0;
}

@fragment
fn fs_sky(in: SkyOutput) -> @location(0) vec4<f32> {
    if uniforms.is_underwater > 0.5 {
        return vec4<f32>(tonemap(UNDERWATER_COLOR), 1.0);
    }
    let dir = normalize(in.direction);
    let flat_dir = dir.xz / max(length(dir.xz), 1e-3);
    var color = sky_color(flat_dir, dir.y) * mix(1.0, 0.72, smoothstep(0.0, -0.5, dir.y));
    let toward_sun = max(dot(dir, uniforms.sun_dir), 0.0);
    let glow = pow(toward_sun, 8.0) * 0.10 + pow(toward_sun, 64.0) * 0.25;
    color += frame.sun_color.rgb * glow * uniforms.sky_visibility;
    let night = (1.0 - frame.horizon.a) * uniforms.sky_visibility;
    if night > 0.3 && dir.y > 0.02 {
        color += vec3<f32>(0.80, 0.88, 1.0) * stars(dir) * night * smoothstep(0.02, 0.2, dir.y) * 0.4;
    }
    return vec4<f32>(tonemap(color), 1.0);
}

// ── Sun (instance 0) and moon (instance 1): square discs with a halo ──────── //
const DISTANCE: f32 = 100.0;
const HALO_SCALE: f32 = 3.0;

struct DiscOutput {
    @builtin(position) clip_position: vec4<f32>,
    /// Position in disc half-sizes: the disc ends at |x|, |y| = 1.
    @location(0) local: vec2<f32>,
    /// Disc colour, already faded near the horizon.
    @location(1) @interpolate(flat) color: vec4<f32>,
};

@vertex
fn vs_disc(in: VertexInput, @builtin(instance_index) instance: u32) -> DiscOutput {
    let is_moon = instance == 1u;
    let dir = select(uniforms.sun_dir, uniforms.moon_dir, is_moon);
    // One edge follows the path across the sky, which circles the X axis.
    let right = normalize(vec3<f32>(1.0, 0.0, 0.0) - dir * dir.x);
    let up = cross(dir, right);
    let half_size = select(0.042, 0.034, is_moon) * DISTANCE * HALO_SCALE;
    let pos = uniforms.camera_pos + dir * DISTANCE + (right * in.position.x + up * in.position.y) * half_size;

    var out: DiscOutput;
    out.clip_position = uniforms.view_proj * vec4<f32>(pos, 1.0);
    // In front of the sky, behind all terrain.
    out.clip_position.z = out.clip_position.w * 0.99999;
    out.local = in.position.xy * HALO_SCALE;
    let visible = smoothstep(-0.06, 0.02, dir.y) * uniforms.sky_visibility
        * select(1.0, 0.0, uniforms.is_underwater > 0.5);
    let color = select(frame.sun_color.rgb * vec3<f32>(1.0, 0.95, 0.84), vec3<f32>(0.78, 0.82, 0.92), is_moon);
    out.color = vec4<f32>(color, visible);
    return out;
}

/// Premultiplied: opaque disc, additive halo.
@fragment
fn fs_disc(in: DiscOutput) -> @location(0) vec4<f32> {
    let m = max(abs(in.local.x), abs(in.local.y));
    let disc = 1.0 - step(1.0, m);
    let halo = max(1.0 - length(in.local) / HALO_SCALE, 0.0);
    return vec4<f32>(in.color.rgb * (disc + halo * halo * 0.30 * (1.0 - disc)), disc) * in.color.a;
}
