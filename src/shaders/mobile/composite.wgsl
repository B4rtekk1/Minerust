// Copies the scene (or the menu picture) to the screen, scaling it up when it
// was drawn below the native resolution. Menus see it blurred and dimmed.

struct Params {
    /// Part of the source to show (width, height), centred: crops the menu
    /// picture to the screen's aspect ratio.
    cover: vec2<f32>,
    /// 1 behind a menu.
    blur: f32,
    _pad: f32,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var<uniform> params: Params;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: VertexOutput;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = (uv - 0.5) * params.cover + 0.5;
    return out;
}

fn tap(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(source, source_sampler, uv, 0.0).rgb;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    if params.blur < 0.5 {
        return vec4<f32>(tap(in.uv), 1.0);
    }
    let r = vec2<f32>(3.0) / vec2<f32>(textureDimensions(source));
    var sum = tap(in.uv) * 2.0;
    sum += tap(in.uv + vec2<f32>(r.x, 0.0)) + tap(in.uv - vec2<f32>(r.x, 0.0));
    sum += tap(in.uv + vec2<f32>(0.0, r.y)) + tap(in.uv - vec2<f32>(0.0, r.y));
    sum += tap(in.uv + r) + tap(in.uv - r);
    sum += tap(in.uv + vec2<f32>(r.x, -r.y)) + tap(in.uv + vec2<f32>(-r.x, r.y));
    return vec4<f32>(sum * 0.075, 1.0);
}
