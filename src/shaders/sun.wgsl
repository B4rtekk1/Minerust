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
    @location(1) packed: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sun(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let uv_idx = (model.packed >> 11u) & 0x3u;
    let uvs = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0)
    );

    let sun_dir = normalize(uniforms.sun_position);
    let sun_world_pos = uniforms.camera_pos + sun_dir * 180.0;

    let forward = -sun_dir;
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    var right = normalize(cross(world_up, forward));
    if length(right) < 0.01 {
        right = vec3<f32>(1.0, 0.0, 0.0);
    }
    let up = cross(forward, right);

    let size = 220.0;

    let offset = right * model.position.x * size + up * model.position.y * size;
    let world_pos = sun_world_pos + offset;

    out.clip_position = uniforms.view_proj * vec4<f32>(world_pos, 1.0);
    out.clip_position.z = out.clip_position.w * 0.99999;
    out.uv = uvs[uv_idx % 4u];

    return out;
}

@fragment
fn fs_sun(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv * 2.0 - 1.0;
    let dist = length(uv);

    let edge_fade = 1.0 - smoothstep(0.92, 1.0, dist);

    let sun_height = normalize(uniforms.sun_position).y;
    let above_horizon = smoothstep(-0.05, 0.02, sun_height);
    let sun_visibility = above_horizon * edge_fade;
    if sun_visibility <= 0.001 {
        discard;
    }

    let sunset_factor = 1.0 - smoothstep(0.08, 0.72, sun_height);
    let air_mass = clamp(1.0 / max(0.14, sun_height + 0.14), 1.0, 7.0);
    let extinction = exp(-vec3<f32>(0.018, 0.043, 0.095) * air_mass * 0.9);
    let base_color = vec3<f32>(1.20, 1.14, 1.05) * extinction;
    let reddening = smoothstep(1.0, 5.5, air_mass);

    let disk_radius = 0.025;
    let disk_mask = 1.0 - smoothstep(disk_radius - 0.0015, disk_radius + 0.0015, dist);
    let disk_n = clamp(dist / disk_radius, 0.0, 1.0);
    let limb_darkening = mix(1.14, 0.76, pow(disk_n, 1.65));
    let solar_rim = exp(-pow((disk_n - 0.91) / 0.065, 2.0));
    let rim_color = mix(vec3<f32>(1.0, 0.46, 0.19), vec3<f32>(1.0, 0.82, 0.54),
        smoothstep(0.02, 0.38, sun_height));
    let disk_color = base_color * limb_darkening + rim_color * solar_rim * 0.18;

    let inner_halo = exp(-pow(dist / (disk_radius * 2.0), 2.0));
    let outer_radius = mix(0.085, 0.15, sunset_factor);
    let outer_halo = exp(-pow(dist / outer_radius, 1.35));
    let halo_tint = mix(base_color, vec3<f32>(1.0, 0.49, 0.23), reddening * 0.88);

    var final_color = vec3<f32>(0.0);
    final_color += disk_color * disk_mask * 1.85;
    final_color += rim_color * solar_rim * disk_mask * 0.12;
    final_color += halo_tint * inner_halo * 0.20;
    final_color += halo_tint * outer_halo * 0.045;

    var final_alpha = 0.0;
    final_alpha += disk_mask;
    final_alpha += inner_halo * 0.14;
    final_alpha += outer_halo * 0.035;

    if uniforms.is_underwater > 0.5 {
        final_color *= vec3<f32>(0.1, 0.4, 0.8);
        final_alpha *= 0.3;
    }

    final_color *= sun_visibility;
    final_alpha = clamp(final_alpha * sun_visibility, 0.0, 1.0);

    if final_alpha < 0.001 {
        discard;
    }

    return vec4<f32>(final_color, final_alpha);
}
