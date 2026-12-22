// Mobile terrain, dynamic models, water and glass (after common.wgsl).
// The packed quad layout is documented in src/render/quad.rs; the full
// renderer's terrain.wgsl and water.wgsl decode the same data.

struct PackedQuad { origin_and_face: u32, size_material_ao: u32, light: u32, light_rgb: u32, }
struct SubchunkMeta {
    aabb_min: vec4<f32>,
    // Draw data the vertex shader does not need (`SubchunkGpuMeta`).
    _rest: array<vec4<f32>, 15>,
}
@group(1) @binding(0) var<storage, read> quads: array<PackedQuad>;
@group(1) @binding(1) var<storage, read> subchunks: array<SubchunkMeta>;

const EDGE_U = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, -1.0),
    vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
);
const EDGE_V = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
);
const NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);
const CORNERS = array<vec2<f32>, 4>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
);

/// Face value marking a baked model quad (`MODEL_QUAD_FACE` in quad.rs).
const MODEL_QUAD_FACE: u32 = 6u;
const MODEL_QUAD_WORDS: u32 = 24u;

// Climate colours (see terrain.wgsl and `GRASS_TINTS` in src/core/biome.rs).
const GRASS_TINTS = array<vec3<f32>, 15>(
    vec3<f32>(0.58, 0.67, 0.60), vec3<f32>(0.52, 0.66, 0.60), vec3<f32>(0.47, 0.64, 0.60),
    vec3<f32>(0.50, 0.64, 0.40), vec3<f32>(0.40, 0.62, 0.38), vec3<f32>(0.33, 0.58, 0.40),
    vec3<f32>(0.62, 0.76, 0.32), vec3<f32>(0.47, 0.75, 0.29), vec3<f32>(0.32, 0.66, 0.27),
    vec3<f32>(0.72, 0.75, 0.30), vec3<f32>(0.54, 0.78, 0.26), vec3<f32>(0.28, 0.72, 0.22),
    vec3<f32>(0.82, 0.72, 0.36), vec3<f32>(0.66, 0.75, 0.28), vec3<f32>(0.22, 0.74, 0.18),
);
const LEAVES_TINT_SCALE = vec3<f32>(0.78, 0.86, 0.80);
const GRASS_TOP_LUMA:  f32 = 0.2623;
const GRASS_SIDE_LUMA: f32 = 0.2303;
const LEAVES_LUMA:     f32 = 0.1359;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tex_index: u32,
    /// Climate colour over the texture's base luminance; a = 0: untinted,
    /// 1: whole texture, 2: only its green texels (grass sides).
    @location(2) @interpolate(flat) tint: vec4<f32>,
    /// All light reaching the surface (rgb) and underwater haze (a).
    @location(3) light: vec4<f32>,
};

/// Light on a face: sky and ground light by exposure, sun where the sky
/// light says it is open.
fn surface_light(normal_index: u32, sky_level: f32, occlusion: f32, color: vec3<f32>) -> vec3<f32> {
    let exposure = pow(0.80, (1.0 - sky_level) * 15.0);
    let ambient = frame.ambient_dark[normal_index].rgb + frame.ambient_sky[normal_index].rgb * exposure;
    let sun = frame.sun[normal_index].rgb * smoothstep(0.35, 0.95, exposure);
    return (ambient * occlusion + sun * mix(0.80, 1.0, occlusion)) * color;
}

fn climate_tint(layer: u32, tint: u32, model: bool, foliage: bool) -> vec4<f32> {
    if tint == 0u || tint > 15u {
        return vec4<f32>(0.0);
    }
    let key = select(layer, select(0u, 8u, foliage), model);
    // Grass, grass side, leaves and resource-pack model layers only.
    if key != 0u && key != 1u && key != 8u {
        return vec4<f32>(0.0);
    }
    if key == 8u {
        return vec4<f32>(pow(GRASS_TINTS[tint - 1u] * LEAVES_TINT_SCALE, vec3<f32>(2.2)) / LEAVES_LUMA, 1.0);
    }
    let side = key == 1u;
    let luma = select(GRASS_TOP_LUMA, GRASS_SIDE_LUMA, side);
    return vec4<f32>(pow(GRASS_TINTS[tint - 1u], vec3<f32>(2.2)) / luma, select(1.0, 2.0, side));
}

@vertex
fn vs_terrain(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) subchunk_id: u32) -> VertexOutput {
    let quad = quads[vertex_id / 4u];
    let bits = quad.origin_and_face;
    let size_bits = quad.size_material_ao;
    let fine = (bits >> 31u) != 0u;
    let corner = (vertex_id + select((bits >> 30u) & 0x1u, 0u, fine)) % 4u;
    let layer = (size_bits >> 12u) & 0xffu;
    let cell = vec3<f32>(f32(bits & 0x3fu), f32((bits >> 6u) & 0x3fu), f32((bits >> 12u) & 0x3fu)) * 0.5;
    var face = (bits >> 18u) & 0x7u;
    let model = face == MODEL_QUAD_FACE;
    var foliage = false;
    var local: vec3<f32>;
    var uv: vec2<f32>;

    if model {
        let id = (size_bits & 0xfffu) | (((size_bits >> 20u) & 0xffu) << 12u);
        let base = id * MODEL_QUAD_WORDS;
        let k = base + corner * 5u;
        local = cell + vec3<f32>(
            bitcast<f32>(model_quads[k]), bitcast<f32>(model_quads[k + 1u]), bitcast<f32>(model_quads[k + 2u]),
        );
        uv = vec2<f32>(bitcast<f32>(model_quads[k + 3u]), bitcast<f32>(model_quads[k + 4u]));
        let quad_meta = model_quads[base + 20u];
        face = quad_meta & 0x7u;
        foliage = ((quad_meta >> 3u) & 1u) != 0u;
    } else {
        let unit = select(0.5, 0.0625, fine);
        let size = vec2<f32>(f32(size_bits & 0x3fu), f32((size_bits >> 6u) & 0x3fu)) * unit;
        let at = CORNERS[corner] * size;
        local = cell + EDGE_U[face] * at.x + EDGE_V[face] * at.y;
        uv = vec2<f32>(at.x, size.y - at.y);
        if fine {
            local += vec3<f32>(f32((bits >> 21u) & 0x7u), f32((bits >> 24u) & 0x7u), f32((bits >> 27u) & 0x7u)) * 0.0625;
            uv += vec2<f32>(f32((size_bits >> 20u) & 0xfu), f32((size_bits >> 24u) & 0xfu)) * 0.0625;
        }
    }
    face = min(face, 5u);
    let world_pos = subchunks[subchunk_id].aabb_min.xyz + local;

    // Detail and model quads carry no occlusion or vertex colour.
    let plain = fine || model;
    let ao_level = select((size_bits >> (20u + corner * 2u)) & 0x3u, 3u, plain);
    let occlusion = mix(0.52, 1.0, f32(ao_level) / 3.0);
    let color_bits = select((bits >> 21u) & 0x1ffu, 0x1ffu, plain);
    let color = vec3<f32>(
        f32(color_bits & 0x7u), f32((color_bits >> 3u) & 0x7u), f32((color_bits >> 6u) & 0x7u),
    ) / 7.0;
    let sky_level = f32((quad.light >> (corner * 4u)) & 0xfu) / 15.0;
    let block_level = vec3<f32>(
        f32((quad.light >> (16u + corner * 4u)) & 0xfu),
        f32((quad.light_rgb >> (corner * 4u)) & 0xfu),
        f32((quad.light_rgb >> (16u + corner * 4u)) & 0xfu),
    ) / 15.0;

    var out: VertexOutput;
    out.clip_position = uniforms.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = uv;
    out.tex_index = layer;
    out.tint = climate_tint(layer, size_bits >> 28u, model, foliage);
    // Water absorbs sun and sky light with depth, red first.
    let water_depth = max(uniforms.water_level + 1.0 - world_pos.y, 0.0);
    var light = surface_light(face, sky_level, occlusion, color)
        * exp2(-water_depth * vec3<f32>(0.145, 0.065, 0.029))
        + pow(block_level, vec3<f32>(1.35)) * occlusion * 1.6;
    if uniforms.is_underwater > 0.5 {
        light *= vec3<f32>(0.4, 0.7, 1.0);
    }
    out.light = vec4<f32>(light, haze_at(world_pos));
    return out;
}

fn shade(in: VertexOutput, texel: vec3<f32>) -> vec4<f32> {
    var albedo = texel;
    if in.tint.a > 0.5 && (in.tint.a < 1.5 || texel.g - max(texel.r, texel.b) >= 0.04) {
        albedo = in.tint.rgb * dot(texel, vec3<f32>(0.2126, 0.7152, 0.0722));
    }
    return vec4<f32>(tonemap(mix(albedo * in.light.rgb, UNDERWATER_COLOR, in.light.a)), 1.0);
}

@fragment
fn fs_opaque(in: VertexOutput) -> @location(0) vec4<f32> {
    return shade(in, textureSample(texture_atlas, texture_sampler, in.uv, i32(in.tex_index)).rgb);
}

/// Alpha-tested blocks and models. Separate, because `discard` turns off
/// early depth rejection (and hidden-surface removal) on mobile GPUs.
@fragment
fn fs_cutout(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(texture_atlas, texture_sampler, in.uv, i32(in.tex_index));
    if texel.a < 0.5 { discard; }
    return shade(in, texel.rgb);
}

// ── Remote players and dropped items (shared `Vertex` format) ─────────────── //
struct ModelInput {
    @location(0) position: vec3<f32>,
    @location(1) packed: u32,
};

@vertex
fn vs_model(in: ModelInput) -> VertexOutput {
    let corner = (in.packed >> 11u) & 0x3u;
    let size = vec2<f32>(f32(((in.packed >> 13u) & 0xfu) + 1u), f32(((in.packed >> 17u) & 0xfu) + 1u));
    let color = vec3<f32>(
        f32((in.packed >> 23u) & 0x7u), f32((in.packed >> 26u) & 0x7u), f32((in.packed >> 29u) & 0x7u),
    ) / 7.0;
    let uvs = array<vec2<f32>, 4>(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0));
    var out: VertexOutput;
    out.clip_position = uniforms.view_proj * vec4<f32>(in.position, 1.0);
    out.uv = uvs[corner] * size;
    out.tex_index = (in.packed >> 3u) & 0xffu;
    out.tint = vec4<f32>(0.0);
    // Next to the camera, so its own sky visibility is a fair estimate.
    let light = surface_light(min(in.packed & 0x7u, 5u), clamp(uniforms.sky_visibility, 0.0, 1.0),
        mix(0.52, 1.0, f32((in.packed >> 21u) & 0x3u) / 3.0), color);
    out.light = vec4<f32>(light, haze_at(in.position));
    return out;
}

// ── Water and glass ───────────────────────────────────────────────────────── //
const WATER_SURFACE_OFFSET: f32 = 0.15;
const GLASS_MATERIAL_BASE: u32 = 128u;
/// `GLASS_TINTS` in src/core/block.rs; entry 0 is clear glass.
const GLASS_TINTS = array<vec3<f32>, 8>(
    vec3<f32>(1.00, 1.00, 1.00),
    vec3<f32>(1.00, 0.18, 0.16),
    vec3<f32>(1.00, 0.90, 0.20),
    vec3<f32>(0.25, 0.95, 0.30),
    vec3<f32>(0.20, 0.90, 0.95),
    vec3<f32>(0.22, 0.38, 1.00),
    vec3<f32>(0.62, 0.28, 0.95),
    vec3<f32>(1.00, 0.45, 0.78),
);

struct WaterOutput {
    @builtin(position) clip_position: vec4<f32>,
    /// From the camera to the surface, in blocks.
    @location(0) to_surface: vec3<f32>,
    @location(1) @interpolate(flat) normal: vec3<f32>,
    /// Water: blocks of water below the surface. Glass: sky light, 0..15.
    @location(2) level: f32,
    @location(3) @interpolate(flat) material: u32,
    @location(4) uv: vec2<f32>,
    @location(5) haze: f32,
};

@vertex
fn vs_water(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) subchunk_id: u32) -> WaterOutput {
    let quad = quads[vertex_id / 4u];
    let bits = quad.origin_and_face;
    // Starting at the next corner flips the diagonal.
    let corner = (vertex_id + ((bits >> 30u) & 0x1u)) % 4u;
    let face = min((bits >> 18u) & 0x7u, 5u);
    let size = vec2<f32>(f32(quad.size_material_ao & 0x3fu), f32((quad.size_material_ao >> 6u) & 0x3fu)) * 0.5;
    let cell = vec3<f32>(f32(bits & 0x3fu), f32((bits >> 6u) & 0x3fu), f32((bits >> 12u) & 0x3fu)) * 0.5;
    let at = CORNERS[corner] * size;
    var pos = subchunks[subchunk_id].aabb_min.xyz + cell + EDGE_U[face] * at.x + EDGE_V[face] * at.y;

    let material = (quad.size_material_ao >> 12u) & 0xffu;
    if material < GLASS_MATERIAL_BASE {
        // Flowing water: sixteenths this corner sits below the block top.
        let drop = f32((quad.light >> (16u + corner * 4u)) & 0xfu) / 16.0;
        if face == 3u || drop > 0.0 {
            pos.y -= max(WATER_SURFACE_OFFSET, drop);
        }
    }

    var out: WaterOutput;
    out.clip_position = uniforms.view_proj * vec4<f32>(pos, 1.0);
    out.to_surface = pos - uniforms.camera_pos;
    out.normal = NORMALS[face];
    out.level = f32((quad.light >> (corner * 4u)) & 0xfu);
    out.material = material;
    out.uv = at;
    out.haze = haze_at(pos);
    return out;
}

@fragment
fn fs_water(in: WaterOutput) -> @location(0) vec4<f32> {
    let view = normalize(in.to_surface);
    let daylight = mix(0.10, 1.0, frame.horizon.a);
    let depth = 1.0 - exp2(-in.level * 0.35);
    var color = mix(vec3<f32>(0.060, 0.300, 0.360), vec3<f32>(0.012, 0.080, 0.170), depth) * daylight;
    var alpha = mix(0.50, 0.90, depth);
    if uniforms.is_underwater < 0.5 {
        // Schlick's Fresnel term over a mirror of the sky gradient.
        let x = 1.0 - abs(dot(view, in.normal));
        let x2 = x * x;
        let fresnel = 0.02 + 0.70 * x2 * x2 * x;
        let mirrored = reflect(view, in.normal);
        let sky = mix(frame.horizon.rgb, frame.zenith.rgb, clamp(mirrored.y * 1.6, 0.0, 1.0));
        color = mix(color, sky, fresnel);
        let glint = pow(max(dot(mirrored, uniforms.sun_dir), 0.0), 220.0);
        color += frame.sun_color.rgb * glint * 1.5 * frame.horizon.a;
        alpha = clamp(alpha + fresnel * 0.5 + glint, 0.0, 1.0);
    }
    return vec4<f32>(tonemap(mix(color, UNDERWATER_COLOR, in.haze)), max(alpha, in.haze));
}

/// Glass is drawn after water, which writes depth, so panes composite over it.
@fragment
fn fs_glass(in: WaterOutput) -> @location(0) vec4<f32> {
    let palette = min(in.material - GLASS_MATERIAL_BASE, 7u);
    let stained = palette > 0u;
    let f = fract(in.uv);
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    let border = 1.0 - smoothstep(0.045, 0.085, edge);
    let pane = select(vec3<f32>(0.82, 0.92, 1.0), GLASS_TINTS[palette], stained);
    let light = mix(0.20, 1.0, frame.horizon.a) * mix(0.45, 1.0, clamp(in.level / 15.0, 0.0, 1.0));
    let color = mix(pane, vec3<f32>(1.0), border * select(0.55, 0.30, stained)) * light;
    return vec4<f32>(
        tonemap(mix(color, UNDERWATER_COLOR, in.haze)),
        mix(select(0.10, 0.46, stained), 0.85, border) * (1.0 - in.haze * 0.8),
    );
}
