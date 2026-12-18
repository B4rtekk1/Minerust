// One pass over the multisampled depth buffer that produces both depth
// targets the frame needs, so every sample is read once instead of twice:
//
// - `resolved_depth`: full resolution, nearest sample per pixel. Used by the
//   shadow mask, god rays, water reflections and the composite upsample.
// - `hiz_seed`: half resolution, farthest sample of each 2×2 (3×3 on odd
//   sizes) footprint. Base level of the Hi-Z pyramid for occlusion culling.
//
// One invocation per Hi-Z texel. The renderer rewrites the depth type and
// SAMPLE_COUNT for the active anti-aliasing mode (2× MSAA, or a plain
// `texture_depth_2d` with one "sample" when anti-aliasing is off: then the
// loop reads mip level 0).
@group(0) @binding(0)
var msaa_depth: texture_depth_multisampled_2d;

@group(0) @binding(1)
var hiz_seed: texture_storage_2d<r32float, write>;

/// r: nearest depth, g: the prepass code of that sample (`prepass_code` in
/// terrain.wgsl: 1 + index into NORMALS in bits 0..3, the atlas layer
/// above; 0 for anything but prepass terrain).
@group(0) @binding(2)
var resolved_depth: texture_storage_2d<rg32float, write>;

/// Face normal codes written by the depth prepass.
@group(0) @binding(3)
var msaa_normal: texture_multisampled_2d<u32>;

const SAMPLE_COUNT: i32 = 4;

/// Nearest (x) and farthest (y) sample of one pixel; also stores the
/// nearest one into the full-resolution target.
fn resolve_pixel(coords: vec2<i32>, src_size: vec2<i32>) -> vec2<f32> {
    let pixel = clamp(coords, vec2<i32>(0), src_size - vec2<i32>(1));
    var near = 2.0;
    var nearest_sample = 0;
    var far = 0.0;
    for (var s = 0; s < SAMPLE_COUNT; s++) {
        let d = textureLoad(msaa_depth, pixel, s);
        if d < near {
            near = d;
            nearest_sample = s;
        }
        far = max(far, d);
    }
    near = min(near, 1.0);
    if all(coords < src_size) {
        let normal = textureLoad(msaa_normal, pixel, nearest_sample).r;
        textureStore(resolved_depth, coords, vec4<f32>(near, f32(normal), 0.0, 1.0));
    }
    return vec2<f32>(near, far);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dst_size = textureDimensions(hiz_seed);
    if id.x >= dst_size.x || id.y >= dst_size.y {
        return;
    }
    let src_size = vec2<i32>(textureDimensions(msaa_depth));
    let base = vec2<i32>(id.xy) * 2;
    var d = max(
        max(resolve_pixel(base, src_size).y,
            resolve_pixel(base + vec2<i32>(1, 0), src_size).y),
        max(resolve_pixel(base + vec2<i32>(0, 1), src_size).y,
            resolve_pixel(base + vec2<i32>(1, 1), src_size).y)
    );

    // Preserve the overlapping 3-texel footprint of hiz.wgsl for odd sizes.
    // Omitting the last row/column could turn background into an occluder.
    // (Neighbouring invocations store identical nearest values for the
    // shared pixels, so the overlap is harmless for `resolved_depth`.)
    if (src_size.x & 1) != 0 {
        d = max(d, max(
            resolve_pixel(base + vec2<i32>(2, 0), src_size).y,
            resolve_pixel(base + vec2<i32>(2, 1), src_size).y
        ));
    }
    if (src_size.y & 1) != 0 {
        d = max(d, max(
            resolve_pixel(base + vec2<i32>(0, 2), src_size).y,
            resolve_pixel(base + vec2<i32>(1, 2), src_size).y
        ));
    }
    if (src_size.x & 1) != 0 && (src_size.y & 1) != 0 {
        d = max(d, resolve_pixel(base + vec2<i32>(2, 2), src_size).y);
    }
    textureStore(hiz_seed, vec2<i32>(id.xy), vec4<f32>(d, 0.0, 0.0, 1.0));
}
