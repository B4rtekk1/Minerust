// Physically based bloom (src/app/post.rs), after Jimenez, "Next
// Generation Post Processing in Call of Duty: Advanced Warfare" (2014).
//
// There is no brightness threshold: every pixel scatters a little light,
// as in a real lens, and only HDR highlights are bright enough for the
// scatter to show. The scene is downsampled into a mip chain with a 13-tap
// filter (the first step averages its five 2×2 groups with Karis weights so
// single very bright pixels cannot flicker), then the chain is walked back
// up with a 3×3 tent filter, each level added onto the next larger one. The
// composite pass mixes the normalised result into the scene before exposure.

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VertexOutput;
    out.position = vec4<f32>(positions[index], 0.0, 1.0);
    out.uv = vec2<f32>(positions[index].x * 0.5 + 0.5, 0.5 - positions[index].y * 0.5);
    return out;
}

const MAX_HDR: f32 = 65000.0;

fn tap(uv: vec2<f32>) -> vec3<f32> {
    let c = textureSampleLevel(source, linear_sampler, uv, 0.0).rgb;
    if any(c != c) {
        return vec3<f32>(0.0);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(MAX_HDR));
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

/// The 13 taps of the downsample filter around `uv`, in source texels:
///   a . b . c
///   . j . k .
///   d . e . f
///   . l . m .
///   g . h . i
struct Taps {
    a: vec3<f32>, b: vec3<f32>, c: vec3<f32>,
    d: vec3<f32>, e: vec3<f32>, f: vec3<f32>,
    g: vec3<f32>, h: vec3<f32>, i: vec3<f32>,
    j: vec3<f32>, k: vec3<f32>, l: vec3<f32>, m: vec3<f32>,
};

fn gather(uv: vec2<f32>) -> Taps {
    let t = 1.0 / vec2<f32>(textureDimensions(source));
    var s: Taps;
    s.a = tap(uv + t * vec2<f32>(-2.0, -2.0));
    s.b = tap(uv + t * vec2<f32>(0.0, -2.0));
    s.c = tap(uv + t * vec2<f32>(2.0, -2.0));
    s.d = tap(uv + t * vec2<f32>(-2.0, 0.0));
    s.e = tap(uv);
    s.f = tap(uv + t * vec2<f32>(2.0, 0.0));
    s.g = tap(uv + t * vec2<f32>(-2.0, 2.0));
    s.h = tap(uv + t * vec2<f32>(0.0, 2.0));
    s.i = tap(uv + t * vec2<f32>(2.0, 2.0));
    s.j = tap(uv + t * vec2<f32>(-1.0, -1.0));
    s.k = tap(uv + t * vec2<f32>(1.0, -1.0));
    s.l = tap(uv + t * vec2<f32>(-1.0, 1.0));
    s.m = tap(uv + t * vec2<f32>(1.0, 1.0));
    return s;
}

/// First level: the five box groups are weighted by 1 / (1 + luma) of their
/// average (a partial Karis average), which suppresses fireflies.
@fragment
fn fs_downsample_first(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = gather(in.uv);
    let groups = array<vec3<f32>, 5>(
        (s.j + s.k + s.l + s.m) * 0.25,
        (s.a + s.b + s.d + s.e) * 0.25,
        (s.b + s.c + s.e + s.f) * 0.25,
        (s.d + s.e + s.g + s.h) * 0.25,
        (s.e + s.f + s.h + s.i) * 0.25,
    );
    let shares = array<f32, 5>(0.5, 0.125, 0.125, 0.125, 0.125);
    var color = vec3<f32>(0.0);
    var total = 0.0;
    for (var n = 0; n < 5; n++) {
        let w = shares[n] / (1.0 + luminance(groups[n]));
        color += groups[n] * w;
        total += w;
    }
    return vec4<f32>(color / total, 1.0);
}

@fragment
fn fs_downsample(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = gather(in.uv);
    var color = (s.j + s.k + s.l + s.m) * 0.125;
    color += (s.a + s.c + s.g + s.i) * 0.03125;
    color += (s.b + s.d + s.f + s.h) * 0.0625;
    color += s.e * 0.125;
    return vec4<f32>(color, 1.0);
}

/// 3×3 tent over the smaller level; additively blended onto the target.
@fragment
fn fs_upsample(in: VertexOutput) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(source));
    var color = tap(in.uv) * 4.0;
    color += (tap(in.uv + vec2<f32>(-t.x, 0.0)) + tap(in.uv + vec2<f32>(t.x, 0.0))
        + tap(in.uv + vec2<f32>(0.0, -t.y)) + tap(in.uv + vec2<f32>(0.0, t.y))) * 2.0;
    color += tap(in.uv + vec2<f32>(-t.x, -t.y)) + tap(in.uv + vec2<f32>(t.x, -t.y))
        + tap(in.uv + vec2<f32>(-t.x, t.y)) + tap(in.uv + vec2<f32>(t.x, t.y));
    return vec4<f32>(color / 16.0, 1.0);
}
