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

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) tex_index: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_outline(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let half_width_px = model.uv.x;
    let side = model.normal.w;

    let clip_a = uniforms.view_proj * vec4<f32>(model.position, 1.0);
    var clip_b = uniforms.view_proj * vec4<f32>(model.normal.xyz, 1.0);
    // An edge running behind the camera: pull the far end back in front of
    // the near plane, or its perspective divide flips the line direction.
    if clip_b.w < 1e-3 && clip_a.w > 1e-3 {
        clip_b = mix(clip_a, clip_b, (clip_a.w - 1e-3) / (clip_a.w - clip_b.w));
    }

    // Expand the segment sideways by `half_width_px` real pixels, for any
    // window size and aspect ratio.
    let screen = max(uniforms.screen_size, vec2<f32>(1.0));
    let ndc_a = clip_a.xy / clip_a.w;
    let ndc_b = clip_b.xy / max(clip_b.w, 1e-3);
    let delta_px = (ndc_b - ndc_a) * screen * 0.5;
    let dir = select(vec2<f32>(1.0, 0.0), normalize(delta_px), dot(delta_px, delta_px) > 1e-8);
    let perp_px = vec2<f32>(-dir.y, dir.x);
    let offset_ndc = perp_px * half_width_px * 2.0 / screen * clip_a.w;

    out.clip_position = vec4<f32>(clip_a.xy + offset_ndc * side, clip_a.zw);
    out.color = model.color;
    return out;
}

@fragment
fn fs_outline(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}
