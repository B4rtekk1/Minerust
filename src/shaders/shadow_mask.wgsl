// Deferred voxel sun shadows.
//
// The terrain is depth-only rasterised first; this pass then traces one sun
// ray per *visible* pixel from the resolved depth buffer and stores the
// result in a full-resolution mask that the terrain fragment shader reads.
// Compared with tracing inside the terrain fragment shader this
//
// - traces each visible pixel exactly once (no overdraw, no quad helper
//   lanes, no rays for fragments later hidden by nearer geometry),
// - keeps the heavy, divergent traversal out of the big terrain shader, so
//   that shader needs far fewer registers and runs at higher occupancy,
// - runs in 8×8 compute tiles whose rays are spatially coherent.
//
// Rays are spent hierarchically. `trace` runs at half resolution (one ray
// per 2×2 pixels, from the pixel at the block's top-left corner). `refine`
// then runs per pixel: where the four nearest coarse samples lie on the
// same surface and agree, it copies them; every other pixel is appended to
// a compact list. `rays` (an indirect dispatch over that list, so no lane
// idles beside a busy one) traces the pixel's own ray, and only on a real
// shadow edge (coarse samples on the same surface that disagree) four more
// rays on a rotated grid inside the pixel footprint, which replaces the
// former per-fragment `fwidth` anti-aliasing. TAA averages jittered frames
// instead, so with it the extra rays are off (`SUPERSAMPLE_EDGES`).
//
// Sun rays run exactly through the near grid (`trace_sun_near`, appended
// verbatim from terrain.wgsl by `shadow_mask_source()` in
// src/render/shadow_grid.rs) and continue coarsely through the far height
// field (`trace_far`) wherever the near grid has no data, so shadows reach
// across the whole view distance.

struct Uniforms {
    view_proj:      mat4x4<f32>,
    inv_view_proj:  mat4x4<f32>,
    camera_pos:     vec3<f32>,
    time:           f32,
    sun_dir:        vec3<f32>,
    is_underwater:  f32,
    screen_size:    vec2<f32>,
    water_level:    f32,
    reflection_mode: f32,
    moon_position:  vec3<f32>,
    _pad1_moon:     f32,
    moon_intensity: f32,
    wind_dir_x:     f32,
    wind_dir_z:     f32,
    wind_speed:     f32,
    rain_factor:    f32,
    sky_visibility: f32,
    menu_blur:      f32,
    fog_far:        f32,
};

struct ShadowGrid {
    params: vec4<f32>,
    slots: array<vec4<i32>, 256>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
/// Nearest-sample depth, full resolution (depth_resolve.wgsl).
@group(0) @binding(1) var scene_depth: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> shadow_bits: array<u32>;
@group(0) @binding(3) var<storage, read> shadow_grid: ShadowGrid;
/// Half-resolution coarse samples: visibility (see the sentinels below) and
/// the depth of the pixel it was traced from.
@group(0) @binding(4) var raw_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(5) var raw_in: texture_2d<f32>;
@group(0) @binding(6) var mask_out: texture_storage_2d<r32float, write>;

/// Indirect dispatch arguments of `rays` (x counts workgroups). Bound only
/// to `refine`: `rays` consumes it as its indirect buffer. The renderer
/// zeroes x and `ray_count` every frame.
struct RayArgs {
    x: atomic<u32>,
    y: u32,
    z: u32,
};
/// Pixels (x | y << 16) that need their own ray.
@group(0) @binding(7) var<storage, read_write> ray_list: array<u32>;
@group(0) @binding(8) var<storage, read_write> ray_args: RayArgs;
@group(0) @binding(9) var<storage, read_write> ray_count: atomic<u32>;

const RAYS_WORKGROUP: u32 = 64u;

/// Trace four more rays per pixel on shadow edges. The renderer turns it off
/// with TAA: the jittered frames it averages already sample the edge at
/// different sub-pixel points, and the extra rays (0.45 ms at 1080p in a
/// wide view) changed neither the converged image nor its flicker.
override SUPERSAMPLE_EDGES: bool = true;

/// Height field over the whole view distance (FarGrid in shadow_grid.rs):
/// per chunk slot a tag [cx, cz, max height, 0]; per slot 80 height words:
/// 16 maxima of the 4×4-block columns, then the 256 block-column heights
/// packed four per word. Heights are one past the highest shadow caster.
struct FarGrid {
    /// x: highest caster of the whole field, z: enabled.
    params: vec4<f32>,
    slots: array<vec4<i32>, 4096>,
    heights: array<u32>,
};
@group(0) @binding(10) var<storage, read> far_grid: FarGrid;

const FAR_GRID_CHUNKS: i32 = 64;
const FAR_SLOT_WORDS: u32 = 80u;
const FAR_MAX_STEPS: i32 = 384;
/// Longest far shadow ray (blocks along the ray).
const FAR_RAY_LENGTH: f32 = 512.0;
/// Longest ray through the near grid before it hands over.
const NEAR_RAY_LENGTH: f32 = 256.0;

/// Coarse sample on a face turned away from the sun (unlit, no ray).
const AWAY: f32 = -1.0;
/// Coarse sample on the sky.
const SKY: f32 = 2.0;
/// Relative depth-buffer difference (as a fraction of `1 - depth`, roughly
/// the relative view distance) under which two samples count as one surface.
const SAME_SURFACE: f32 = 0.03;

/// World position of a pixel's nearest sample; w = 0 for sky.
fn world_at(pixel: vec2<i32>, size: vec2<i32>) -> vec4<f32> {
    let p = clamp(pixel, vec2<i32>(0), size - vec2<i32>(1));
    let depth = textureLoad(scene_depth, p, 0).r;
    if depth >= 1.0 {
        return vec4<f32>(0.0);
    }
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = uniforms.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return vec4<f32>(h.xyz / h.w, 1.0);
}

/// Pull-back (fraction of the camera vector) that moves a point rebuilt
/// from the depth buffer out of the surface it lies on. With standard depth
/// and a 0.1 near plane, a depth one rounding step away from the truth is
/// about 6e-7 * d² blocks off along the view ray, so the error grows with
/// the square of the distance; the f32 matrix multiply adds as much again.
/// 1e-4 * d alone was too little beyond ~200 blocks: seen from high up the
/// rebuilt points sank into the terrain on some jitter phases, and the
/// shadow rays starting there darkened the whole traced range for a frame.
fn depth_pullback(to_camera: vec3<f32>) -> f32 {
    return 1e-4 + 3e-6 * length(to_camera);
}

/// Face normals by prepass code - 1 (NORMALS in terrain.wgsl).
const PREPASS_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

struct Surface {
    pos: vec3<f32>,
    normal: vec3<f32>,
    valid: bool,
};

/// World-space footprint of one pixel step along screen x / y.
struct Footprint {
    dx: vec3<f32>,
    dy: vec3<f32>,
};

/// Difference towards whichever neighbour lies on the same surface (the
/// nearer one), so footprints and normals do not straddle a depth edge.
fn footprint(c: vec3<f32>, lo: vec4<f32>, hi: vec4<f32>) -> vec3<f32> {
    let d_hi = hi.xyz - c;
    let d_lo = c - lo.xyz;
    if hi.w > 0.5 && (lo.w < 0.5 || dot(d_hi, d_hi) <= dot(d_lo, d_lo)) {
        return d_hi;
    }
    if lo.w > 0.5 {
        return d_lo;
    }
    return vec3<f32>(0.0);
}

/// Footprint of the pixel whose own sample lies at `c`. Unprojects four
/// neighbours, so only edge pixels and samples without a normal code ask.
fn pixel_footprint(pixel: vec2<i32>, size: vec2<i32>, c: vec3<f32>) -> Footprint {
    return Footprint(
        footprint(c, world_at(pixel - vec2<i32>(1, 0), size), world_at(pixel + vec2<i32>(1, 0), size)),
        footprint(c, world_at(pixel - vec2<i32>(0, 1), size), world_at(pixel + vec2<i32>(0, 1), size)),
    );
}

fn surface_at(pixel: vec2<i32>, size: vec2<i32>) -> Surface {
    var s: Surface;
    let c = world_at(pixel, size);
    s.valid = c.w > 0.5;
    if !s.valid {
        return s;
    }
    s.pos = c.xyz;
    let to_camera = uniforms.camera_pos - c.xyz;
    // The depth prepass wrote the exact face normal next to the resolved
    // depth (0 for geometry it did not draw; bits 3.. hold the material).
    let code = u32(textureLoad(scene_depth, clamp(pixel, vec2<i32>(0), size - vec2<i32>(1)), 0).g) & 7u;
    if code >= 1u && code <= 6u {
        s.normal = PREPASS_NORMALS[code - 1u];
        s.pos += to_camera * depth_pullback(to_camera);
        return s;
    }
    // Otherwise every block face is axis aligned: snap the reconstructed
    // normal to its dominant axis and point it at the camera.
    let f = pixel_footprint(pixel, size, c.xyz);
    var n = cross(f.dx, f.dy);
    if dot(n, n) < 1e-12 {
        n = to_camera;
    }
    let a = abs(n);
    if a.x >= a.y && a.x >= a.z {
        s.normal = vec3<f32>(sign(n.x), 0.0, 0.0);
    } else if a.y >= a.z {
        s.normal = vec3<f32>(0.0, sign(n.y), 0.0);
    } else {
        s.normal = vec3<f32>(0.0, 0.0, sign(n.z));
    }
    if dot(s.normal, to_camera) < 0.0 {
        s.normal = -s.normal;
    }
    // Depth reconstruction error grows with distance and lies along the
    // view ray: pull the point back towards the camera by about that much.
    s.pos += to_camera * depth_pullback(to_camera);
    return s;
}

/// Ray parameter where a ray leaves the `size`-aligned square `cell`.
fn far_square_exit(cell: vec2<i32>, size: f32, origin: vec2<f32>, inv_dir: vec2<f32>,
                   offset: vec2<i32>, moving: vec2<bool>) -> f32 {
    let exits = select(vec2<f32>(1e30), (vec2<f32>(cell + offset) * size - origin) * inv_dir, moving);
    return min(exits.x, exits.y);
}

/// Sun visibility from the far height field: a 2-D DDA over block columns,
/// each a solid prism up to its highest shadow caster. While the ray is above
/// a chunk's (or a 4×4 tile's) highest caster it crosses the whole chunk (or
/// tile) in one step. Exact for terrain without overhangs; under a tree crown
/// the ground counts as covered, and caves do not exist here. `skip_first`
/// ignores the column the ray starts in (the surface's own column).
fn trace_far(origin: vec3<f32>, sun: vec3<f32>, max_t: f32, skip_first: bool) -> f32 {
    if far_grid.params.z < 0.5 {
        return 1.0;
    }
    let top = far_grid.params.x;
    let positive = sun.xz > vec2<f32>(0.0);
    let moving = abs(sun.xz) > vec2<f32>(1e-5);
    let inv_dir = 1.0 / select(vec2<f32>(1.0), sun.xz, moving);
    let step = select(vec2<i32>(-1), vec2<i32>(1), positive);
    let column_delta = select(vec2<f32>(1e30), abs(inv_dir), moving);
    let offset = select(vec2<i32>(0), vec2<i32>(1), positive);

    var t = 0.0;
    var column = vec2<i32>(floor(origin.xz));
    var t_column = select(vec2<f32>(1e30), (vec2<f32>(column + offset) - origin.xz) * inv_dir, moving);
    var skip = skip_first;
    var slot_index = -1;
    var slot = vec4<i32>(0);
    var slot_valid = false;
    for (var i = 0; i < FAR_MAX_STEPS; i++) {
        let y = origin.y + sun.y * t;
        if y >= top || t > max_t {
            return 1.0;
        }
        let chunk = column >> vec2<u32>(4u);
        let index = (chunk.x & (FAR_GRID_CHUNKS - 1)) + (chunk.y & (FAR_GRID_CHUNKS - 1)) * FAR_GRID_CHUNKS;
        if index != slot_index {
            slot_index = index;
            slot = far_grid.slots[index];
            slot_valid = slot.x == chunk.x && slot.y == chunk.y;
        }
        // Outside the loaded view: nothing known to block the sun.
        if !slot_valid {
            return 1.0;
        }
        if !skip {
            let base = u32(index) * FAR_SLOT_WORDS;
            let local = column & vec2<i32>(15);
            var leap = -1.0;
            if y >= f32(slot.z) {
                // Above everything in this chunk.
                leap = far_square_exit(chunk, 16.0, origin.xz, inv_dir, offset, moving);
            } else if y >= f32(far_grid.heights[base + u32((local.y >> 2) * 4 + (local.x >> 2))]) {
                // Above everything in this 4×4 tile.
                leap = far_square_exit(column >> vec2<u32>(2u), 4.0, origin.xz, inv_dir, offset, moving);
            } else {
                let packed = u32(local.y * 16 + local.x);
                let height = (far_grid.heights[base + 16u + (packed >> 2u)] >> ((packed & 3u) * 8u)) & 0xffu;
                if y < f32(height) {
                    return 0.0;
                }
            }
            if leap >= 0.0 {
                // Cross it at once and re-seed the column DDA behind it.
                t = leap;
                column = vec2<i32>(floor(origin.xz + sun.xz * (t + 1e-3)));
                t_column = select(vec2<f32>(1e30), (vec2<f32>(column + offset) - origin.xz) * inv_dir, moving);
                continue;
            }
        }
        skip = false;
        if t_column.x <= t_column.y {
            t = t_column.x;
            t_column.x += column_delta.x;
            column.x += step.x;
        } else {
            t = t_column.y;
            t_column.y += column_delta.y;
            column.y += step.y;
        }
    }
    return 1.0;
}

/// Sun visibility of a point: exact through the near grid, then coarse
/// through the far height field where the near ray runs out of data (the
/// pixel lies outside the near window, or its ray leaves it).
fn traced(s: Surface, offset: vec3<f32>) -> f32 {
    let pos = s.pos + offset;
    let sun = uniforms.sun_dir;
    let near = trace_sun_near(pos, s.normal, sun, NEAR_RAY_LENGTH, SHADOW_MAX_ITERATIONS);
    if near >= 0.0 {
        return near;
    }
    let t = -1.0 - near;
    let origin = pos + s.normal * 0.01 + sun * (t + 1e-3);
    return trace_far(origin, sun, FAR_RAY_LENGTH - t, t <= 0.0);
}

fn shadows_active() -> bool {
    return shadow_grid.params.x > 0.5 && uniforms.sun_dir.y > 0.0;
}

fn in_trace_range(s: Surface) -> bool {
    return s.valid && length(s.pos - uniforms.camera_pos) < shadow_grid.params.y;
}

/// Visibility of one pixel with its own ray, or a sentinel.
fn pixel_visibility(s: Surface) -> f32 {
    if !s.valid {
        return SKY;
    }
    if dot(s.normal, uniforms.sun_dir) <= 0.0 {
        return AWAY;
    }
    if !in_trace_range(s) {
        return 1.0;
    }
    return traced(s, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(scene_depth));
    let coarse = vec2<i32>(id.xy);
    if any(coarse >= vec2<i32>(textureDimensions(raw_out))) {
        return;
    }
    let source = min(coarse * 2, size - vec2<i32>(1));
    var visibility = 1.0;
    if shadows_active() {
        visibility = pixel_visibility(surface_at(source, size));
    }
    let depth = textureLoad(scene_depth, source, 0).r;
    textureStore(raw_out, coarse, vec4<f32>(visibility, depth, 0.0, 1.0));
}

/// The four coarse samples nearest to `pixel`: its own 2×2 block and the
/// neighbouring blocks on the side the pixel sits in. `same` marks those on
/// this pixel's surface (lit or shadowed, not a sentinel, similar depth).
struct Neighbourhood {
    values: array<f32, 4>,
    same: array<bool, 4>,
    all_agree: bool,
};

fn neighbourhood(pixel: vec2<i32>, size: vec2<i32>, depth: f32) -> Neighbourhood {
    var n: Neighbourhood;
    let coarse_size = vec2<i32>(textureDimensions(raw_in));
    let q0 = pixel / 2;
    let step = select(vec2<i32>(-1), vec2<i32>(1), (pixel & vec2<i32>(1)) != vec2<i32>(0));
    let tolerance = (1.0 - depth) * SAME_SURFACE;
    n.all_agree = true;
    for (var i = 0; i < 4; i++) {
        let q = clamp(q0 + vec2<i32>(i & 1, i >> 1) * step, vec2<i32>(0), coarse_size - vec2<i32>(1));
        let sample = textureLoad(raw_in, q, 0).rg;
        let v = sample.x;
        let source_depth = sample.y;
        n.values[i] = v;
        n.same[i] = v >= 0.0 && v <= 1.0 && abs(source_depth - depth) <= tolerance;
        n.all_agree = n.all_agree && n.same[i] && v == n.values[0];
    }
    return n;
}

/// Own ray, plus edge supersampling, for a pixel whose neighbourhood
/// disagrees.
fn traced_pixel(pixel: vec2<i32>, size: vec2<i32>, n: Neighbourhood) -> f32 {
    let s = surface_at(pixel, size);
    var visibility = clamp(pixel_visibility(s), 0.0, 1.0);
    var edge = false;
    for (var i = 0; i < 4; i++) {
        edge = edge || (n.same[i] && n.values[i] != visibility);
    }
    if SUPERSAMPLE_EDGES && edge && dot(s.normal, uniforms.sun_dir) > 0.0 && in_trace_range(s) {
        let f = pixel_footprint(pixel, size, world_at(pixel, size).xyz);
        let o1 = f.dx * 0.125 + f.dy * 0.375;
        let o2 = f.dx * -0.375 + f.dy * 0.125;
        visibility = (visibility
            + traced(s, o1) + traced(s, -o1)
            + traced(s, o2) + traced(s, -o2)) * 0.2;
    }
    return visibility;
}

/// Per-workgroup slice of the ray list: one global atomic per 8×8 group
/// instead of one per listed pixel (a single contended counter was the
/// whole cost of this pass).
var<workgroup> group_count: atomic<u32>;
var<workgroup> group_base: u32;

@compute @workgroup_size(8, 8)
fn refine(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if lane == 0u {
        atomicStore(&group_count, 0u);
    }
    workgroupBarrier();

    let size = vec2<i32>(textureDimensions(scene_depth));
    let pixel = vec2<i32>(id.xy);
    let inside = all(pixel < size);
    var needs_ray = false;
    var n: Neighbourhood;
    if inside {
        let depth = textureLoad(scene_depth, pixel, 0).r;
        if !shadows_active() || depth >= 1.0 {
            textureStore(mask_out, pixel, vec4<f32>(1.0, 0.0, 0.0, 1.0));
        } else {
            n = neighbourhood(pixel, size, depth);
            if n.all_agree {
                textureStore(mask_out, pixel, vec4<f32>(n.values[0], 0.0, 0.0, 1.0));
            } else {
                needs_ray = true;
            }
        }
    }
    var local_slot = 0u;
    if needs_ray {
        local_slot = atomicAdd(&group_count, 1u);
    }
    workgroupBarrier();
    if lane == 0u {
        let total = atomicLoad(&group_count);
        var base = 0u;
        if total > 0u {
            base = atomicAdd(&ray_count, total);
            // Workgroups of `rays` needed to cover the list so far.
            let groups_before = (base + RAYS_WORKGROUP - 1u) / RAYS_WORKGROUP;
            let groups_after = (base + total + RAYS_WORKGROUP - 1u) / RAYS_WORKGROUP;
            if groups_after > groups_before {
                atomicAdd(&ray_args.x, groups_after - groups_before);
            }
        }
        group_base = base;
    }
    let base = workgroupUniformLoad(&group_base);
    if needs_ray {
        let slot = base + local_slot;
        if slot < arrayLength(&ray_list) {
            ray_list[slot] = u32(pixel.x) | (u32(pixel.y) << 16u);
        } else {
            // List full (more than a quarter of the screen disagrees, which
            // does not happen in practice): keep the coarse value rather
            // than pull the whole tracer into this pass.
            textureStore(mask_out, pixel, vec4<f32>(clamp(n.values[0], 0.0, 1.0), 0.0, 0.0, 1.0));
        }
    }
}

@compute @workgroup_size(64)
fn rays(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = min(atomicLoad(&ray_count), arrayLength(&ray_list));
    if id.x >= count {
        return;
    }
    let packed = ray_list[id.x];
    let pixel = vec2<i32>(i32(packed & 0xffffu), i32(packed >> 16u));
    let size = vec2<i32>(textureDimensions(scene_depth));
    let depth = textureLoad(scene_depth, pixel, 0).r;
    let n = neighbourhood(pixel, size, depth);
    textureStore(mask_out, pixel, vec4<f32>(traced_pixel(pixel, size, n), 0.0, 0.0, 1.0));
}
