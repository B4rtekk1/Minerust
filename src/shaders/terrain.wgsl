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

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var texture_atlas: texture_2d_array<f32>;
@group(0) @binding(2) var texture_sampler: sampler;
/// Bilinear at every level (mag included), for the material layers.
@group(0) @binding(5) var material_sampler: sampler;

// ── Voxel sun shadows ─────────────────────────────────────────────────────── //
// One bit per block for a 16×16-chunk toroidal window around the camera
// (see src/render/shadow_grid.rs). A pixel is in shadow when a ray from it
// towards the sun hits a filled cell. Sun rays always climb, so the ray
// walks block *columns* (a 2-D DDA): inside a column only y changes and the
// whole run of cells is one masked word test. A max-height pyramid (column,
// 4×4 tile, chunk) lets the ray cross any tile it is already above in one
// step.
struct ShadowGrid {
    /// x: enabled, y: trace distance, z: highest occluder (exclusive).
    params: vec4<f32>,
    /// Per slot: chunk x, chunk z, max y (exclusive), unused.
    /// w: one past the highest stained glass of the slot (0 = none) in the
    /// low 16 bits, above it a bit per subchunk that holds emitters.
    slots: array<vec4<i32>, 256>,
    /// x: one past the highest stained glass over all slots (0 = none).
    glass: vec4<f32>,
};
/// Per slot: occupancy bits (8 words per column, bit = y), then 256 column
/// heights, then 16 tile heights.
@group(0) @binding(3) var<storage, read> shadow_bits: array<u32>;
@group(0) @binding(4) var<storage, read> shadow_grid: ShadowGrid;

// ── Deferred shadow mask (terrain pipelines only) ─────────────────────────── //
// Sun visibility traced per visible pixel by shadow_mask.wgsl after the depth
// prepass, plus the nearest-sample depth it was traced from. A fragment whose
// depth does not match (the far side of an anti-aliased silhouette, or
// geometry missing from the prepass) traces its own ray instead.
@group(2) @binding(0) var shadow_mask: texture_2d<f32>;
@group(2) @binding(1) var resolved_depth: texture_2d<f32>;

// ── Denoised GI (terrain shading pipelines only) ──────────────────────────── //
// Half-resolution irradiance from gi.wgsl (traced, temporally accumulated
// and variance-guided filtered), its surface metadata, and the dynamic cache.
@group(3) @binding(0) var gi_irradiance: texture_2d<f32>;
@group(3) @binding(1) var gi_geometry: texture_2d<u32>;
@group(3) @binding(2) var gi_cache: texture_3d<f32>;
struct GiCacheParams {
    _prev_view_proj: mat4x4<f32>,
    _prev_camera_pos: vec3<f32>,
    _frame: u32,
    cache_origin: vec3<f32>,
    cache_spacing: f32,
};
@group(3) @binding(3) var<uniform> gi_cache_params: GiCacheParams;
@group(3) @binding(4) var gi_cache_direction: texture_3d<f32>;
// Half-resolution traced reflections (`reflect_trace` / `reflect_temporal`
// in gi.wgsl): radiance of the voxel the mirror lobe hits, premultiplied by
// alpha, the share of rays that hit anything (the rest sees the sky).
@group(3) @binding(5) var gi_reflection: texture_2d<f32>;

fn gi_cache_sample(world_pos: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
    let size = vec3<i32>(textureDimensions(gi_cache));
    let coord = (world_pos - gi_cache_params.cache_origin) / gi_cache_params.cache_spacing;
    let base = vec3<i32>(floor(coord));
    let f = fract(coord);
    var radiance = vec3<f32>(0.0);
    var total_weight = 0.0;
    for (var i = 0; i < 8; i++) {
        let offset = vec3<i32>(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        let cell = base + offset;
        if any(cell < vec3<i32>(0)) || any(cell >= size) {
            continue;
        }
        let value = textureLoad(gi_cache, cell, 0);
        if value.a <= 0.0 {
            continue;
        }
        // No `cache_cell_visible` test here: this lookup only serves
        // fragments with no GI sample on their own face (silhouette slivers;
        // the GI's own `atrous_final` fills larger areas with the tested
        // lookup). Its 24 voxel probes made every warp holding one such
        // pixel pay for them, about 0.2 ms of the pass at 1080p.
        let direction = textureLoad(gi_cache_direction, cell, 0).xyz;
        let axis_weight = mix(vec3<f32>(1.0) - f, f, vec3<f32>(offset));
        let directional_weight = smoothstep(-0.2, 0.65, dot(normalize(direction), normal));
        let weight = axis_weight.x * axis_weight.y * axis_weight.z * value.a * directional_weight;
        radiance += value.rgb * weight;
        total_weight += weight;
    }
    if total_weight <= 1e-4 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(radiance / total_weight, clamp(total_weight, 0.0, 1.0));
}

/// GI at a fragment: the four nearest half-resolution samples, bilinearly
/// weighted, keeping only those on the fragment's own block face plane so
/// light never bleeds across an edge. Samples without a GI estimate carry
/// the irradiance cache (filled by `atrous_final` in gi.wgsl), blended the
/// same way; where no sample matches at all (silhouettes against the sky,
/// geometry missing from the half-resolution samples) the cache is looked up
/// here. Alpha: how converged the result is (0-1), which decides
/// how much of the flood-filled block light it replaces.
struct DeferredSample {
    gi: vec4<f32>,
    /// Traced reflection (see `gi_reflection`), zero (all sky) where no
    /// sample lies on the fragment's face.
    reflection: vec4<f32>,
};

fn gi_sample(frag_xy: vec2<f32>, world_pos: vec3<f32>, normal: vec3<f32>) -> DeferredSample {
    let size = vec2<i32>(textureDimensions(gi_irradiance));
    // Sample h sits at full-res pixel 2h (its centre at 2h + 0.5).
    let p = (frag_xy - vec2<f32>(0.5)) * 0.5;
    let base = vec2<i32>(floor(p));
    let f = p - floor(p);
    let tolerance = 0.05 + 0.004 * length(world_pos - uniforms.camera_pos);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    var confidence = 0.0;
    var reflection = vec4<f32>(0.0);
    var reflection_weight = 0.0;
    // Samples the GI had no estimate for carry the irradiance cache instead
    // (premultiplied, confidence negated in alpha; `atrous_final`).
    var cached_sum = vec4<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let o = vec2<i32>(i & 1, i >> 1);
        let q = clamp(base + o, vec2<i32>(0), size - vec2<i32>(1));
        // Plane offset and normal index + 1 (`pack_geometry` in gi.wgsl).
        let g = textureLoad(gi_geometry, q, 0).xy;
        let face = g.y & 7u;
        if face == 0u || dot(normal, NORMALS[face - 1u]) < 0.5
            || abs(bitcast<f32>(g.x) - dot(normal, world_pos)) > tolerance {
            continue;
        }
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) + 1e-3;
        reflection += textureLoad(gi_reflection, q, 0) * w;
        reflection_weight += w;
        let s = textureLoad(gi_irradiance, q, 0);
        if s.a <= 0.0 {
            cached_sum += vec4<f32>(s.rgb, -s.a) * w;
            continue;
        }
        sum += s.rgb * w;
        confidence += clamp(s.a, 0.0, 1.0) * w;
        weight += w;
    }
    var out: DeferredSample;
    out.reflection = reflection / max(reflection_weight, 1e-6);
    if weight > 0.0 {
        // Any estimate replaces the flood-filled block light in full: a
        // partial, confidence-weighted mix swaps between two differently
        // bright light models whenever history is lost (fast movement).
        out.gi = vec4<f32>(sum / weight, 1.0);
        return out;
    }
    if reflection_weight > 0.0 {
        out.gi = cached_sum / reflection_weight;
        return out;
    }
    // No sample on this face at all (silhouettes, geometry missing from
    // the half-resolution samples): look the cache up here.
    let cached = gi_cache_sample(world_pos, normal);
    out.gi = vec4<f32>(cached.rgb * cached.a, cached.a);
    return out;
}

// @shadow-trace-begin (shared verbatim with shadow_mask.wgsl and gi.wgsl, see shadow_grid.rs)
const SHADOW_SLOT_WORDS: u32 = 2320u;
const SHADOW_BIT_WORDS: u32 = 2048u;
const SHADOW_COLUMN_WORDS: u32 = 8u;
const SHADOW_COLUMNS: u32 = 256u;
const SHADOW_MAX_ITERATIONS: i32 = 128;
const SHADOW_STEP_EPSILON: f32 = 1e-3;
const SDF_DIM: i32 = 64;
const SDF_OFFSET: u32 = 593920u;
const SDF_HEADER_WORDS: u32 = 4u;
const SDF_DISTANCE_OFFSET: u32 = SDF_OFFSET + SDF_HEADER_WORDS;
/// Cell word of an empty 4×4×4 brick; the low 16 bits hold the Chebyshev
/// distance d (in bricks, >= 1) to the nearest brick that is not empty *at
/// the same height or above*: bricks within d - 1 sideways and up to d - 1
/// above are empty. Only valid for climbing rays, which all of these are.
const SDF_EMPTY_FLAG: u32 = 0x80000000u;
/// Cell word of a brick whose 64 cells all cast shadows.
const SDF_FULL_FLAG: u32 = 0x40000000u;

/// Cell word of the brick at `brick` (see voxel_sdf.wgsl): empty with a
/// distance, full, or 0 = "look at the occupancy bits". Also 0 wherever no
/// field is available, which is always safe.
fn shadow_cell(brick: vec3<i32>, sdf_valid: bool, sdf_origin: vec2<i32>) -> u32 {
    if !sdf_valid {
        return 0u;
    }
    let local = brick.xz - sdf_origin;
    if brick.y < 0 || brick.y >= SDF_DIM || any(local < vec2<i32>(0)) || any(local >= vec2<i32>(SDF_DIM)) {
        return 0u;
    }
    return shadow_bits[SDF_DISTANCE_OFFSET + u32(local.x) + 64u * (u32(local.y) + 64u * u32(brick.y))];
}

/// Ray parameter where a climbing ray leaves the bricks within `radius`
/// sideways and above `brick` (radius 0: the brick itself). The region's
/// bottom (`brick - radius` in y) is never reached by a climbing ray.
fn shadow_sdf_box_exit(origin: vec3<f32>, inv_dir: vec3<f32>, positive: vec3<bool>, moving: vec3<bool>,
                       brick: vec3<i32>, radius: i32) -> f32 {
    let radius_f = f32(radius);
    let lower = (vec3<f32>(brick) - vec3<f32>(radius_f)) * 4.0;
    let upper = (vec3<f32>(brick) + vec3<f32>(radius_f + 1.0)) * 4.0;
    let bound = select(lower, upper, positive);
    let hit = (bound - origin) * inv_dir;
    let t = select(vec3<f32>(1e30), hit, moving);
    return min(min(t.x, t.y), t.z);
}

/// Brick-boundary ray parameters of the 3-D DDA: t at which the ray crosses
/// into the next brick along each axis (1e30 on an axis it does not move).
fn shadow_brick_bounds(brick: vec3<i32>, origin: vec3<f32>, inv_dir: vec3<f32>, positive: vec3<bool>,
                       moving: vec3<bool>) -> vec3<f32> {
    let bound = vec3<f32>(brick + select(vec3<i32>(0), vec3<i32>(1), positive)) * 4.0;
    return select(vec3<f32>(1e30), (bound - origin) * inv_dir, moving);
}

/// Sun visibility through the near grid: 0 in shadow, 1 lit, or `-1 - t`
/// when the ray leaves the near grid's data at parameter `t` (outside the
/// loaded window, or above its highest occluder) with nothing hit so far,
/// so a caller with coarser far data can continue from there. `sun` must
/// point upwards. Gives up (lit) after `max_steps` bricks or beyond `max_t`.
///
/// Two-level DDA, as in a brickmap ray tracer. The outer level is an
/// incremental 3-D DDA over 4×4×4 bricks reading one cell word per brick:
/// an empty brick leaps to where the ray leaves the empty box above and
/// around it, a full brick is a hit at once. A partly filled brick is
/// skipped when the ray enters above its tile's height; otherwise the inner
/// level steps its block columns incrementally, and since the bricks are
/// 4-aligned the cells the ray crosses in one column of one brick are a
/// single masked word read.
fn trace_sun_near(pos: vec3<f32>, normal: vec3<f32>, sun: vec3<f32>, max_t: f32, max_steps: i32) -> f32 {
    // Start in the open cell in front of the face.
    let origin = pos + normal * 0.01;
    let positive = sun > vec3<f32>(0.0);
    let moving = abs(sun) > vec3<f32>(1e-5);
    let inv_dir = 1.0 / select(vec3<f32>(1.0), sun, moving);
    // Brick DDA: t to cross one brick per axis, and the step direction.
    let brick_delta = select(vec3<f32>(1e30), abs(inv_dir) * 4.0, moving);
    let brick_step = select(vec3<i32>(-1), vec3<i32>(1), positive);
    // Column DDA inside a brick.
    let column_delta = select(vec2<f32>(1e30), abs(inv_dir.xz), moving.xz);
    let column_offset = select(vec2<f32>(0.0), vec2<f32>(1.0), positive.xz);
    let top = shadow_grid.params.z;
    let sdf_valid = shadow_bits[SDF_OFFSET + 2u] != 0u;
    let sdf_origin = vec2<i32>(bitcast<i32>(shadow_bits[SDF_OFFSET]), bitcast<i32>(shadow_bits[SDF_OFFSET + 1u]));

    var t = 0.0;
    var brick = vec3<i32>(floor(origin / 4.0));
    var t_brick = shadow_brick_bounds(brick, origin, inv_dir, positive, moving);
    var slot_index = -1;
    var slot_valid = false;
    for (var i = 0; i < max_steps; i++) {
        if t > max_t {
            return 1.0;
        }
        let y = origin.y + sun.y * t;
        // Above every occluder of the near grid: nothing left to hit here.
        if y >= top {
            return -1.0 - t;
        }
        let chunk = brick.xz >> vec2<u32>(2u);
        let index = (chunk.x & 15) + (chunk.y & 15) * 16;
        if index != slot_index {
            slot_index = index;
            let slot = shadow_grid.slots[index];
            slot_valid = slot.x == chunk.x && slot.y == chunk.y;
        }
        // Left the loaded window.
        if !slot_valid {
            return -1.0 - t;
        }
        let cell = shadow_cell(brick, sdf_valid, sdf_origin);
        if (cell & SDF_EMPTY_FLAG) != 0u {
            let radius = i32(cell & 0xffffu) - 1;
            t = max(t, shadow_sdf_box_exit(origin, inv_dir, positive, moving, brick, radius));
            // Re-seed the DDA in the brick past the leap.
            brick = vec3<i32>(floor((origin + sun * (t + SHADOW_STEP_EPSILON)) / 4.0));
            t_brick = shadow_brick_bounds(brick, origin, inv_dir, positive, moving);
            continue;
        }
        if (cell & SDF_FULL_FLAG) != 0u {
            return 0.0;
        }

        // Partly filled brick. Its 4×4 columns are exactly one tile of the
        // slot's height pyramid: a climbing ray that enters above the
        // tile's highest occluder cannot hit anything in it (one read
        // instead of a column walk; matters for low, grazing rays).
        let brick_exit = min(min(t_brick.x, t_brick.y), t_brick.z);
        let slot_base = u32(index) * SHADOW_SLOT_WORDS;
        let tile = u32((brick.z & 3) * 4 + (brick.x & 3));
        if y < f32(shadow_bits[slot_base + SHADOW_BIT_WORDS + SHADOW_COLUMNS + tile]) {
            // Otherwise walk its columns.
            let bits_base = slot_base + (u32(max(brick.y, 0)) >> 3u);
            let brick_bottom = brick.y * 4;
            let brick_min = brick.xz * 4;
            var column = clamp(
                vec2<i32>(floor(origin.xz + sun.xz * (t + SHADOW_STEP_EPSILON))),
                brick_min,
                brick_min + vec2<i32>(3),
            );
            var t_column = select(
                vec2<f32>(1e30),
                (vec2<f32>(column) + column_offset - origin.xz) * inv_dir.xz,
                moving.xz,
            );
            var t_in = t;
            for (var j = 0; j < 8; j++) {
                let t_out = min(min(t_column.x, t_column.y), brick_exit);
                // The cells of this column the ray crosses inside the brick.
                let y0 = max(max(i32(floor(origin.y + sun.y * t_in)), brick_bottom), 0);
                let y1 = min(i32(floor(origin.y + sun.y * (t_out - 1e-4))), brick_bottom + 3);
                if y1 >= y0 {
                    let local = column & vec2<i32>(15);
                    let word = shadow_bits[bits_base + u32(local.y * 16 + local.x) * SHADOW_COLUMN_WORDS];
                    let mask = ((1u << u32(y1 - y0 + 1)) - 1u) << (u32(y0) & 31u);
                    if (word & mask) != 0u {
                        return 0.0;
                    }
                }
                if t_out >= brick_exit {
                    break;
                }
                t_in = t_out;
                if t_column.x <= t_column.y {
                    t_column.x += column_delta.x;
                    column.x += brick_step.x;
                } else {
                    t_column.y += column_delta.y;
                    column.y += brick_step.z;
                }
                if any((column >> vec2<u32>(2u)) != brick.xz) {
                    break;
                }
            }
        }

        // 3-D DDA step into the neighbouring brick (branchless axis pick).
        let step_x = t_brick.x <= t_brick.y && t_brick.x <= t_brick.z;
        let step_y = !step_x && t_brick.y <= t_brick.z;
        let axis = vec3<bool>(step_x, step_y, !step_x && !step_y);
        t = brick_exit;
        t_brick += select(vec3<f32>(0.0), brick_delta, axis);
        brick += select(vec3<i32>(0), brick_step, axis);
    }
    return 1.0;
}

/// 1 when `pos` (on a face with normal `normal`) sees the sun, 0 in shadow,
/// using the near grid only (anything it cannot see counts as lit).
fn trace_sun_steps(pos: vec3<f32>, normal: vec3<f32>, sun: vec3<f32>, max_t: f32, max_steps: i32) -> f32 {
    let visibility = trace_sun_near(pos, normal, sun, max_t, max_steps);
    return select(visibility, 1.0, visibility < 0.0);
}

/// [`trace_sun_steps`] with the default step limit.
fn trace_sun(pos: vec3<f32>, normal: vec3<f32>, sun: vec3<f32>, max_t: f32) -> f32 {
    return trace_sun_steps(pos, normal, sun, max_t, SHADOW_MAX_ITERATIONS);
}
// @shadow-trace-end

// ── Stained glass ─────────────────────────────────────────────────────────── //
// Glass never casts a shadow, but stained glass colours the sunlight that
// passes through it. After the shadow mask says a pixel sees the sun, a
// short cell-by-cell ray towards the sun multiplies the colours of the glass
// cells it crosses. Per slot, three occupancy-shaped bit planes after the
// distance field hold each cell's glass palette index (plane p = bit p; see
// `glass_planes` in shadow_grid.rs).
const GLASS_OFFSET: u32 = 856068u;
const GLASS_SLOT_WORDS: u32 = 6144u;
const GLASS_PLANE_WORDS: u32 = 2048u;
const GLASS_MAX_STEPS: i32 = 56;
/// Light colour after each palette entry (mirrors `GLASS_TINTS` in
/// src/core/block.rs; entry 0 is clear glass and never stored).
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

/// Palette index of the stained glass in world cell `cell` (0 = none).
fn glass_code(cell: vec3<i32>, slot_index: ptr<function, i32>, slot_glass: ptr<function, bool>) -> u32 {
    if cell.y < 0 || cell.y >= 256 {
        return 0u;
    }
    let chunk = cell.xz >> vec2<u32>(4u);
    let index = (chunk.x & 15) + (chunk.y & 15) * 16;
    if index != *slot_index {
        *slot_index = index;
        let slot = shadow_grid.slots[index];
        *slot_glass = slot.x == chunk.x && slot.y == chunk.y && (slot.w & 0xffff) != 0;
    }
    if !*slot_glass {
        return 0u;
    }
    let local = cell.xz & vec2<i32>(15);
    let base = GLASS_OFFSET + u32(index) * GLASS_SLOT_WORDS
        + u32(local.y * 16 + local.x) * SHADOW_COLUMN_WORDS + u32(cell.y >> 5u);
    let bit = u32(cell.y) & 31u;
    return ((shadow_bits[base] >> bit) & 1u)
        | (((shadow_bits[base + GLASS_PLANE_WORDS] >> bit) & 1u) << 1u)
        | (((shadow_bits[base + 2u * GLASS_PLANE_WORDS] >> bit) & 1u) << 2u);
}

/// Colour that sunlight reaching `pos` (on a face with normal `normal`) has
/// picked up from the stained glass between it and the sun; white when the
/// ray crosses none.
fn sun_glass_tint(pos: vec3<f32>, normal: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let top = shadow_grid.glass.x;
    var tint = vec3<f32>(1.0);
    if top <= 0.0 || sun.y <= 0.0 {
        return tint;
    }
    let origin = pos + normal * 0.01;
    let positive = sun > vec3<f32>(0.0);
    let moving = abs(sun) > vec3<f32>(1e-5);
    let inv_dir = 1.0 / select(vec3<f32>(1.0), sun, moving);
    let step = select(vec3<i32>(-1), vec3<i32>(1), positive);
    let delta = select(vec3<f32>(1e30), abs(inv_dir), moving);
    var cell = vec3<i32>(floor(origin));
    let next = vec3<f32>(cell) + select(vec3<f32>(0.0), vec3<f32>(1.0), positive);
    var t_max = select(vec3<f32>(1e30), (next - origin) * inv_dir, moving);
    var slot_index = -1;
    var slot_glass = false;
    for (var i = 0; i < GLASS_MAX_STEPS; i++) {
        if f32(cell.y) >= top {
            break;
        }
        let code = glass_code(cell, &slot_index, &slot_glass);
        if code != 0u {
            tint *= GLASS_TINTS[code];
        }
        let step_x = t_max.x <= t_max.y && t_max.x <= t_max.z;
        let step_y = !step_x && t_max.y <= t_max.z;
        if step_x {
            cell.x += step.x;
            t_max.x += delta.x;
        } else if step_y {
            cell.y += step.y;
            t_max.y += delta.y;
        } else {
            cell.z += step.z;
            t_max.z += delta.z;
        }
    }
    return tint;
}

// @gi-trace-begin (shared verbatim with gi.wgsl, see gi_source() in shadow_grid.rs)

/// `true` when the near grid holds a shadow-casting (solid) block at `cell`;
/// cells outside the loaded window count as empty.
fn grid_cell_solid(cell: vec3<i32>) -> bool {
    if cell.y < 0 || cell.y >= 256 {
        return false;
    }
    let chunk = cell.xz >> vec2<u32>(4u);
    let index = (chunk.x & 15) + (chunk.y & 15) * 16;
    let slot = shadow_grid.slots[index];
    if slot.x != chunk.x || slot.y != chunk.y {
        return false;
    }
    let local = cell.xz & vec2<i32>(15);
    let word = shadow_bits[u32(index) * SHADOW_SLOT_WORDS
        + u32(local.y * 16 + local.x) * SHADOW_COLUMN_WORDS + u32(cell.y >> 5)];
    return ((word >> (u32(cell.y) & 31u)) & 1u) != 0u;
}

/// Sky exposure of a traced hit for `fast_global_illumination`: open
/// ground gets the usual 0.75, anything with this many blocks of cover
/// above it (cave walls and floors, deep overhangs) fades to none. A fixed
/// value lit every bounce in a sealed cave with daylight sky ambient, which
/// around a weak light read as light bleeding through the rock.
const HIT_SKY_EXPOSURE: f32 = 0.75;
const HIT_COVER_START: f32 = 2.0;
const HIT_COVER_END: f32 = 10.0;

fn hit_sky_exposure(pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    let air = pos + normal * 0.5;
    let column = vec2<i32>(floor(air.xz));
    let chunk = column >> vec2<u32>(4u);
    let index = (chunk.x & 15) + (chunk.y & 15) * 16;
    let slot = shadow_grid.slots[index];
    if slot.x != chunk.x || slot.y != chunk.y {
        return HIT_SKY_EXPOSURE;
    }
    let local = column & vec2<i32>(15);
    let height = f32(shadow_bits[u32(index) * SHADOW_SLOT_WORDS + SHADOW_BIT_WORDS + u32(local.y * 16 + local.x)] & 0x1ffu);
    return HIT_SKY_EXPOSURE * (1.0 - smoothstep(HIT_COVER_START, HIT_COVER_END, height - air.y));
}

/// Whether a GI irradiance-cache cell can light the surface at `pos`
/// (normal `normal`). `stored` is the cell's direction texel: the normal of
/// the surface it was filled from and that surface's plane offset from the
/// cell centre `center`. The point must lie in front of that plane, and no
/// solid block may lie between the air in front of both surfaces. The
/// cells are 2 blocks apart, so without this they carried light through
/// the walls of narrow corridors and between neighbouring caves.
fn cache_cell_visible(pos: vec3<f32>, normal: vec3<f32>, center: vec3<f32>, stored: vec4<f32>) -> bool {
    let stored_normal = stored.xyz;
    if dot(stored_normal, stored_normal) < 0.25 {
        return false;
    }
    let surface = center + stored_normal * stored.w;
    if dot(pos - surface, stored_normal) < -0.3 {
        return false;
    }
    let a = pos + normal * 0.5;
    let b = surface + stored_normal * 0.5;
    for (var k = 1; k <= 3; k++) {
        if grid_cell_solid(vec3<i32>(floor(mix(a, b, f32(k) * 0.25)))) {
            return false;
        }
    }
    return true;
}
fn fast_global_illumination(
    normal:          vec3<f32>,
    sun_dir:         vec3<f32>,
    day_factor:      f32,
    twilight_factor: f32,
    sky_exposure:    f32,
) -> vec3<f32> {
    let face_sky_visibility = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    // `sky_exposure` is this surface's own world-space sky light, so caves,
    // overhangs and forest floors are dark no matter where the camera is.
    let area_sky_visibility = sky_exposure;
    let cave_ambient = mix(0.06, 1.0, area_sky_visibility);
    let ground_visibility = clamp(0.5 - normal.y * 0.5, 0.0, 1.0);
    let side_visibility   = 1.0 - abs(normal.y);

    let sky_day      = vec3<f32>(0.50, 0.62, 0.78);
    let sky_twilight = vec3<f32>(0.96, 0.48, 0.24);
    let sky_night    = vec3<f32>(0.030, 0.030, 0.034);
    let sky_color = mix(
        mix(sky_night, sky_day, day_factor),
        sky_twilight,
        twilight_factor * 0.45,
    );

    let ground_night = vec3<f32>(0.020, 0.018, 0.020);
    let ground_day   = vec3<f32>(0.26, 0.24, 0.19);
    let grass_bleed  = vec3<f32>(0.08, 0.13, 0.06) * day_factor;
    let ground_color = mix(ground_night, ground_day, day_factor) + grass_bleed;

    let sky_energy    = mix(0.035, 0.27, day_factor) + twilight_factor * 0.08;
    let ground_energy = mix(0.010, 0.070, day_factor) + twilight_factor * 0.020;

    let sky_light    = sky_color * sky_energy * (0.35 + 0.65 * face_sky_visibility) * cave_ambient;
    let ground_light = ground_color
        * ground_energy
        * (ground_visibility + side_visibility * 0.35)
        * mix(0.35, 1.0, area_sky_visibility);

    let bounce_dir = normalize(vec3<f32>(-sun_dir.x, 0.32, -sun_dir.z));
    let wrap_bounce = pow(clamp(dot(normal, bounce_dir) * 0.5 + 0.5, 0.0, 1.0), 2.0);
    let sun_bounce = vec3<f32>(1.0, 0.78, 0.48)
        * wrap_bounce
        * side_visibility
        * day_factor
        * area_sky_visibility
        * 0.045;

    let ambient = sky_light + ground_light + sun_bounce;
    let ambient_luma = dot(ambient, vec3<f32>(0.299, 0.587, 0.114));
    let night_neutralize = (1.0 - day_factor) * (1.0 - twilight_factor) * 0.72;
    return mix(ambient, vec3<f32>(ambient_luma), vec3<f32>(night_neutralize));
}


// ── Physically based shading, ray-marched reflections and GI ──────────────── //
// After albedo: PBR (normal xy, roughness, metallic), emissive (RGB + strength),
// then detail (porosity, subsurface, AO, height).
const PBR_LAYER_OFFSET: u32 = 64u;
const EMISSIVE_LAYER_OFFSET: u32 = 128u;
const MATERIAL_DETAIL_LAYER_OFFSET: u32 = 192u;
/// Pixels further than this (blocks) get no traced reflection / bounce.
const REFLECTION_RANGE: f32 = 80.0;
const GI_RANGE: f32 = 112.0;
const REFLECTION_STEPS: i32 = 56;
/// Surfaces at least this rough (most of the terrain) trace only a short
/// reflection ray: their blurred reflection shows no distant detail, but
/// the ray must still find nearby occluders, or open sky would be
/// reflected from inside foliage and hollows.
const REFLECTION_ROUGH: f32 = 0.45;
const REFLECTION_ROUGH_STEPS: i32 = 8;
const REFLECTION_ROUGH_MAX_T: f32 = 8.0;
const REFLECTION_MAX_T: f32 = 64.0;
/// Roughness the environment reflection treats as its roughest: matte
/// materials (stone, dirt, leaves) still show a dim, blurred reflection of
/// their surroundings, strongest at grazing angles, instead of none.
/// Shared with `reflect_trace` in gi.wgsl so those pixels get a ray.
const REFLECTION_MAX_ROUGHNESS: f32 = 0.6;
const GI_STEPS: i32 = 18;
const GI_MAX_T: f32 = 18.0;
/// Irradiance of the sun in the units of the diffuse lighting above
/// (0.62 = E / pi, see `vertex_lighting`).
const SUN_IRRADIANCE: f32 = 1.95;

const TANGENT_U = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, -1.0),
    vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
);
const TANGENT_V = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
);

struct VoxelHit {
    found: bool,
    /// Distance along the ray to the entered face.
    t: f32,
    normal: vec3<f32>,
    /// Atlas layer showing what was hit.
    layer: u32,
    /// The step budget ran out before the ray reached `max_t` or left the
    /// grid: nothing is known past `t`. Counting that as a miss let light
    /// and sky leak through walls in tight spaces, where every step is a
    /// single cell; shadow rays must treat it as blocked.
    exhausted: bool,
}

/// First filled cell along a ray of any direction. The brick field's empty
/// flag is direction-independent, but its stored distance is not; use the
/// flag to skip one empty 4³ brick, then use exact voxel DDA in occupied or
/// unknown bricks. Misses when the ray leaves the loaded window.
fn trace_voxel(origin: vec3<f32>, dir: vec3<f32>, max_t: f32, max_steps: i32) -> VoxelHit {
    var hit: VoxelHit;
    hit.found = false;
    hit.t = max_t;
    hit.normal = vec3<f32>(0.0, 1.0, 0.0);
    hit.layer = 0u;
    hit.exhausted = false;
    let positive = dir > vec3<f32>(0.0);
    let moving = abs(dir) > vec3<f32>(1e-5);
    let inv_dir = 1.0 / select(vec3<f32>(1.0), dir, moving);
    let step = select(vec3<i32>(-1), vec3<i32>(1), positive);
    let delta = select(vec3<f32>(1e30), abs(inv_dir), moving);
    var cell = vec3<i32>(floor(origin));
    let next = vec3<f32>(cell) + select(vec3<f32>(0.0), vec3<f32>(1.0), positive);
    var t_next = select(vec3<f32>(1e30), (next - origin) * inv_dir, moving);
    let top = shadow_grid.params.z;
    var t = 0.0;
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    var slot_index = -1;
    var slot_valid = false;
    let sdf_valid = shadow_bits[SDF_OFFSET + 2u] != 0u;
    let sdf_origin = vec2<i32>(
        bitcast<i32>(shadow_bits[SDF_OFFSET]),
        bitcast<i32>(shadow_bits[SDF_OFFSET + 1u]),
    );
    var cached_brick = vec3<i32>(0);
    var brick_word = 0u;
    var brick_cached = false;
    let climbing = positive.y && moving.y;
    for (var i = 0; i < max_steps; i++) {
        if t > max_t || cell.y < 0 || (dir.y > 0.0 && f32(cell.y) >= top) {
            return hit;
        }
        let chunk = cell.xz >> vec2<u32>(4u);
        let index = (chunk.x & 15) + (chunk.y & 15) * 16;
        if index != slot_index {
            slot_index = index;
            let slot = shadow_grid.slots[index];
            slot_valid = slot.x == chunk.x && slot.y == chunk.y;
        }
        if !slot_valid {
            return hit;
        }
        // Arithmetic shift = floor division by the 4-block brick size.
        let brick = cell >> vec3<u32>(2u);
        if !brick_cached || any(brick != cached_brick) {
            cached_brick = brick;
            brick_word = shadow_cell(brick, sdf_valid, sdf_origin);
            brick_cached = true;
        }
        if (brick_word & SDF_EMPTY_FLAG) != 0u {
            // The field's distance only looks sideways and up, so a climbing
            // ray (most reflections off tops, most bounce rays) can leap
            // through the whole empty box around and above this brick, as
            // the sun tracer does; any other ray skips just this brick.
            let radius = select(0, i32(brick_word & 0xffffu) - 1, climbing);
            let r = f32(radius);
            let lower = (vec3<f32>(brick) - vec3<f32>(r)) * 4.0;
            let upper = (vec3<f32>(brick) + vec3<f32>(r + 1.0)) * 4.0;
            let t_brick = select(
                vec3<f32>(1e30),
                (select(lower, upper, positive) - origin) * inv_dir,
                moving,
            );
            let exit_x = t_brick.x <= t_brick.y && t_brick.x <= t_brick.z;
            let exit_y = !exit_x && t_brick.y <= t_brick.z;
            if exit_x {
                t = t_brick.x;
                normal = vec3<f32>(-f32(step.x), 0.0, 0.0);
            } else if exit_y {
                t = t_brick.y;
                normal = vec3<f32>(0.0, -f32(step.y), 0.0);
            } else {
                t = t_brick.z;
                normal = vec3<f32>(0.0, 0.0, -f32(step.z));
            }
            if t > max_t {
                return hit;
            }
            cell = vec3<i32>(floor(origin + dir * (t + SHADOW_STEP_EPSILON)));
            let next_cell = vec3<f32>(cell)
                + select(vec3<f32>(0.0), vec3<f32>(1.0), positive);
            t_next = select(
                vec3<f32>(1e30),
                (next_cell - origin) * inv_dir,
                moving,
            );
            brick_cached = false;
            continue;
        }
        let local = cell.xz & vec2<i32>(15);
        let column = u32(local.y * 16 + local.x);
        let slot_base = u32(index) * SHADOW_SLOT_WORDS;
        if cell.y < 256 {
            let word = shadow_bits[slot_base + column * SHADOW_COLUMN_WORDS + u32(cell.y >> 5u)];
            if ((word >> (u32(cell.y) & 31u)) & 1u) != 0u {
                let materials = shadow_bits[slot_base + SHADOW_BIT_WORDS + column];
                let height = materials & 0x1ffu;
                let near_top = u32(cell.y) + 2u >= height;
                let underground = u32(cell.y) + 8u < height;
                hit.found = true;
                hit.t = t;
                hit.normal = normal;
                // Top near the column's top, wall below it, the cave
                // ceiling deep underground (`column_bits` in shadow_grid.rs).
                hit.layer = select(select((materials >> 24u) & 0xffu, (materials >> 9u) & 0x7fu, underground),
                    (materials >> 16u) & 0xffu, near_top || (normal.y > 0.5 && !underground));
                return hit;
            }
        }
        let step_x = t_next.x <= t_next.y && t_next.x <= t_next.z;
        let step_y = !step_x && t_next.y <= t_next.z;
        if step_x {
            t = t_next.x;
            t_next.x += delta.x;
            cell.x += step.x;
            normal = vec3<f32>(-f32(step.x), 0.0, 0.0);
        } else if step_y {
            t = t_next.y;
            t_next.y += delta.y;
            cell.y += step.y;
            normal = vec3<f32>(0.0, -f32(step.y), 0.0);
        } else {
            t = t_next.z;
            t_next.z += delta.z;
            cell.z += step.z;
            normal = vec3<f32>(0.0, 0.0, -f32(step.z));
        }
    }
    hit.exhausted = true;
    hit.t = t;
    return hit;
}

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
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

/// Sky seen along `dir` (also what reflections and bounce rays that leave
/// the world see).
fn sky_color(dir: vec3<f32>) -> vec3<f32> {
    let sun_dir = uniforms.sun_dir;
    let day = smoothstep(-0.10, 0.20, sun_dir.y);
    var sky = sky_base(dir, sun_dir, uniforms.rain_factor);
    let glow = max(dot(dir, sun_dir), 0.0);
    let glow2 = glow * glow;
    let glow4 = glow2 * glow2;
    sky += vec3<f32>(1.0, 0.58, 0.24) * glow4 * glow4 * day * 0.35;
    sky += vec3<f32>(0.18, 0.23, 0.36) * uniforms.moon_intensity * (1.0 - day);
    // Below the horizon there is only dim ground.
    return mix(sky, vec3<f32>(0.10, 0.09, 0.07) * (0.15 + 0.85 * day), smoothstep(0.0, -0.25, dir.y));
}

fn sun_tint_color(day_factor: f32) -> vec3<f32> {
    return mix(vec3<f32>(1.0, 0.78, 0.52), vec3<f32>(1.0, 0.96, 0.86), day_factor);
}

/// Radiance leaving a traced hit towards the ray's origin: the hit's average
/// texture colour lit by the sun (with a shadow ray) and sky, plus the glow
/// of light-emitting blocks.
/// Brick steps of the sun shadow ray cast from a traced hit. Short: the
/// occluders that matter for a bounce or a reflection (trees, nearby
/// walls) are close, and the brick DDA covers ~4 blocks per step.
const HIT_SHADOW_STEPS: i32 = 6;

fn hit_radiance(hit: VoxelHit, origin: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let pos = origin + dir * hit.t;
    let sun_dir = uniforms.sun_dir;
    let day_factor = clamp(sun_dir.y, 0.0, 1.0);
    let twilight = smoothstep(-0.1, 0.15, sun_dir.y) * smoothstep(0.4, 0.0, sun_dir.y);
    let uv = hit_texture_uv(pos, hit.normal, hit.layer);
    let tile_size = f32(textureDimensions(texture_atlas, 0).x);
    let lod = clamp(log2(max(hit.t * tile_size * 2.0 / max(uniforms.screen_size.y, 1.0), 1.0)), 0.0, log2(tile_size));
    let albedo = textureSampleLevel(texture_atlas, texture_sampler, uv, i32(hit.layer), lod).rgb;
    var sun = 0.0;
    let n_dot_l = dot(hit.normal, sun_dir);
    if n_dot_l > 0.0 && day_factor > 0.0 {
        sun = n_dot_l * trace_sun_steps(pos, hit.normal, sun_dir, 96.0, HIT_SHADOW_STEPS);
    }
    // Hits are rarely open to the whole sky; none at all under cover.
    let ambient = fast_global_illumination(hit.normal, sun_dir, day_factor, twilight, hit_sky_exposure(pos, hit.normal));
    let lit = sun_tint_color(day_factor) * (sun * 0.62 * day_factor) + ambient;
    let emission = textureSampleLevel(
        texture_atlas,
        texture_sampler,
        uv,
        i32(hit.layer + EMISSIVE_LAYER_OFFSET),
        lod,
    );
    return albedo * lit + emission.rgb * emission.a * 2.2;
}

fn hit_face_index(normal: vec3<f32>) -> u32 {
    if normal.x < -0.5 { return 0u; }
    if normal.x > 0.5 { return 1u; }
    if normal.y < -0.5 { return 2u; }
    if normal.y > 0.5 { return 3u; }
    if normal.z < -0.5 { return 4u; }
    return 5u;
}

/// Reconstruct the hit face UV and apply the terrain's deterministic tile rotation.
fn hit_texture_uv(pos: vec3<f32>, normal: vec3<f32>, layer: u32) -> vec2<f32> {
    let face = hit_face_index(normal);
    var uv = fract(vec2<f32>(dot(pos, TANGENT_U[face]), dot(pos, TANGENT_V[face])));
    if layer > 2u { return uv; }
    let cell = vec3<i32>(floor(pos - normal * 0.01));
    var hash = (bitcast<u32>(cell.x) * 0x8da6b343u)
        ^ (bitcast<u32>(cell.y) * 0xd8163841u)
        ^ (bitcast<u32>(cell.z) * 0xcb1ab31fu)
        ^ (layer * 0x9e3779b9u);
    hash ^= hash >> 16u;
    hash *= 0x7feb352du;
    hash ^= hash >> 15u;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16u;
    switch hash & 3u {
        case 1u: { uv = vec2<f32>(uv.y, 1.0 - uv.x); }
        case 2u: { uv = vec2<f32>(1.0 - uv.x, 1.0 - uv.y); }
        case 3u: { uv = vec2<f32>(1.0 - uv.y, uv.x); }
        default: {}
    }
    return uv;
}

/// Roughness-aware Schlick Fresnel.
fn fresnel_rough(f0: vec3<f32>, n_dot_v: f32, roughness: f32) -> vec3<f32> {
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow5(clamp(1.0 - n_dot_v, 0.0, 1.0));
}

/// GGX normal distribution (alpha = roughness^2).
fn ggx_d(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (3.14159265 * d * d);
}

fn pixel_hash(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

/// Stable across camera motion: screen-space hashes crawl as the surface
/// slides between pixels and make specular/reflections flicker.
fn world_hash(p: vec3<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec3<f32>(0.06711056, 0.00583715, 0.01982793))));
}

/// Bilinear atlas fetch at mip 0. Used for PBR so Nearest albedo stays crisp
/// while normals/roughness do not snap between texels when the camera moves.
fn sample_atlas_bilinear(uv: vec2<f32>, layer: i32) -> vec4<f32> {
    let size_u = textureDimensions(texture_atlas, 0).xy;
    let size = vec2<f32>(size_u);
    let coord = fract(uv) * size - vec2<f32>(0.5);
    let base = vec2<i32>(floor(coord));
    let f = fract(coord);
    let max_c = vec2<i32>(size_u) - vec2<i32>(1);
    let c00 = textureLoad(texture_atlas, clamp(base, vec2<i32>(0), max_c), layer, 0);
    let c10 = textureLoad(texture_atlas, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_c), layer, 0);
    let c01 = textureLoad(texture_atlas, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_c), layer, 0);
    let c11 = textureLoad(texture_atlas, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_c), layer, 0);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}


/// Light emitted towards traced rays by light-source textures.
// @gi-trace-end

struct PackedQuad { origin_and_face: u32, size_material_ao: u32, light: u32, light_rgb: u32, }
struct SubchunkMeta {
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
    terrain_draw_data: vec4<u32>,
    water_draw_data: vec4<u32>,
    terrain_far_draw_data: vec4<u32>,
    terrain_lod_draw_data: vec4<u32>,
    terrain_groups_a: vec4<u32>,
    terrain_groups_b: vec4<u32>,
    terrain_far_groups_a: vec4<u32>,
    terrain_far_groups_b: vec4<u32>,
    terrain_lod_groups_a: vec4<u32>,
    terrain_lod_groups_b: vec4<u32>,
    // Per near-terrain draw group: [min corner | valid << 31, max corner]
    // as packed 6-bit half-block coordinates (see CullBounds in indirect.rs).
    group_bounds: array<vec4<u32>, 4>,
}
@group(1) @binding(0) var<storage, read> quads: array<PackedQuad>;
@group(1) @binding(1) var<storage, read> subchunks: array<SubchunkMeta>;

// ── Climate tint ──────────────────────────────────────────────────────────── //
// Grass target colours (sRGB) indexed by `tint - 1`; rows frozen → hot,
// columns dry → wet. Mirrors `GRASS_TINTS` in src/core/biome.rs.
const GRASS_TINTS = array<vec3<f32>, 15>(
    vec3<f32>(0.58, 0.67, 0.60), vec3<f32>(0.52, 0.66, 0.60), vec3<f32>(0.47, 0.64, 0.60),
    vec3<f32>(0.50, 0.64, 0.40), vec3<f32>(0.40, 0.62, 0.38), vec3<f32>(0.33, 0.58, 0.40),
    vec3<f32>(0.62, 0.76, 0.32), vec3<f32>(0.47, 0.75, 0.29), vec3<f32>(0.32, 0.66, 0.27),
    vec3<f32>(0.72, 0.75, 0.30), vec3<f32>(0.54, 0.78, 0.26), vec3<f32>(0.28, 0.72, 0.22),
    vec3<f32>(0.82, 0.72, 0.36), vec3<f32>(0.66, 0.75, 0.28), vec3<f32>(0.22, 0.74, 0.18),
);
const LEAVES_TINT_SCALE = vec3<f32>(0.78, 0.86, 0.80);
// Linear luminance of the untinted atlas layers (grass top, grass side
// fringe, leaves), so the recoloured texel keeps the original brightness.
const GRASS_TOP_LUMA:  f32 = 0.2623;
const GRASS_SIDE_LUMA: f32 = 0.2303;
const LEAVES_LUMA:     f32 = 0.1359;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}


// Fog colour: the sky right at the horizon in the view's azimuth
// (`sky_base` with the elevation flattened), so fogged terrain and the sky
// meet without a seam.
fn horizon_color(view_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    return sky_base(vec3<f32>(view_dir.x, 0.0, view_dir.z), sun_dir, uniforms.rain_factor);
}

/// Haze colour and amount for a point, evaluated per vertex.
fn aerial_fog(world_pos: vec3<f32>) -> vec4<f32> {
    if uniforms.is_underwater > 0.5 || uniforms.fog_far <= 0.0 {
        return vec4<f32>(0.0);
    }
    let to_frag = world_pos - uniforms.camera_pos;
    let dist = length(to_frag.xz);
    let fog_far = max(uniforms.fog_far, 64.0);
    let aerial = (1.0 - exp(-dist / (fog_far * 1.6))) * 0.55;
    let edge = smoothstep(fog_far * 0.55, fog_far * 0.96, dist);
    let amount = max(aerial, edge) * mix(0.25, 1.0, clamp(uniforms.sky_visibility, 0.0, 1.0));
    let haze = horizon_color(to_frag / max(length(to_frag), 1e-3), uniforms.sun_dir);
    return vec4<f32>(haze, amount);
}

struct VertexOutput {
    // Invariant: the depth prepass (`vs_depth`) and the shading pass must
    // produce bit-identical depth for the `Equal` depth test.
    @invariant @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv:        vec2<f32>,
    @location(2) @interpolate(flat) tex_index: u32,
    /// Climate tint palette index (0 = untinted).
    @location(3) @interpolate(flat) tint: u32,
    /// Linear climate colour and the base luminance it replaces.
    @location(4) @interpolate(flat) tint_color: vec4<f32>,
    /// Complete lighting (sky light, AO, sun, local tint), per vertex.
    @location(5) light: vec3<f32>,
    /// Aerial perspective: haze colour (rgb) and amount (a), per vertex.
    @location(6) fog: vec4<f32>,
    /// Direct sunlight reaching an unshadowed surface (rgb) and the cheap
    /// sky-light estimate of its visibility (a), used beyond shadow range.
    @location(7) sun: vec4<f32>,
    /// Face direction (index into NORMALS).
    @location(8) @interpolate(flat) normal_index: u32,
    /// Flood-filled light of light-emitting blocks, per vertex. Near the
    /// camera the GI's traced emitter light replaces it (see `shade`).
    @location(9) block_light: vec3<f32>,
};

/// Indirect light and unshadowed direct sunlight of one vertex.
struct VertexLight {
    ambient: vec3<f32>,
    sun: vec4<f32>,
};

struct DepthVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
};

/// Lighting for a vertex. Every input is constant per face or varies
/// smoothly across it, so evaluating once per vertex (instead of per
/// pixel) is visually identical and removes the costly `pow`/`exp`/
/// `normalize` work from the fragment shader.
fn vertex_lighting(normal: vec3<f32>, color: vec3<f32>, ambient_occlusion: f32, sky_level: f32) -> VertexLight {
    let sun_dir = uniforms.sun_dir;
    let day_factor = clamp(sun_dir.y, 0.0, 1.0);
    let twilight_factor = smoothstep(-0.1, 0.15, sun_dir.y) * smoothstep(0.4, 0.0, sun_dir.y);

    // Light levels fall off exponentially, like perceived brightness: one
    // block into a cave is noticeably dimmer, ten blocks in is dark.
    let sky_exposure = pow(0.80, (1.0 - clamp(sky_level, 0.0, 1.0)) * 15.0);
    let indirect_light = fast_global_illumination(normal, sun_dir, day_factor, twilight_factor, sky_exposure);

    let sun_color = mix(vec3<f32>(1.0, 0.78, 0.52), vec3<f32>(1.0, 0.96, 0.86), day_factor);
    // Direct sunlight only reaches surfaces that are (nearly) open to the sky.
    let sun_exposure = smoothstep(0.35, 0.95, sky_exposure);
    // Direct sun is shadowed per pixel; `sun_exposure` is only the fallback
    // estimate beyond the traced range.
    let sun_diff  = max(dot(normal, sun_dir), 0.0) * 0.62 * day_factor;
    let fill_dir  = normalize(vec3<f32>(-sun_dir.x, 0.5, -sun_dir.z));
    let fill_diff = max(dot(normal, fill_dir), 0.0) * 0.045 * day_factor * sun_exposure;

    var face_shade: f32;
    if      abs(normal.y) > 0.5 { face_shade = select(0.5, 1.0, normal.y > 0.0); }
    else if abs(normal.x) > 0.5 { face_shade = 0.7; }
    else                        { face_shade = 0.8; }

    let face_contrast = mix(0.82, 1.0, face_shade);
    let ambient_light =
        (indirect_light * ambient_occlusion
            + vec3<f32>(0.58, 0.68, 0.82) * fill_diff * mix(0.70, 1.0, ambient_occlusion))
        * face_contrast;
    let sun_light = sun_color * sun_diff * face_contrast;
    let total_light = ambient_light + sun_light * sun_exposure;
    let light_luma = dot(total_light, vec3<f32>(0.299, 0.587, 0.114));
    let tint_luma = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    let dark_tint_neutralize = smoothstep(0.16, 0.035, light_luma) * 0.65;
    let local_tint = mix(color, vec3<f32>(tint_luma), vec3<f32>(dark_tint_neutralize));
    var grade = local_tint;

    let sunset_factor = 1.0 - abs(sun_dir.y);
    if sunset_factor > 0.3 && sun_dir.y > -0.2 {
        grade *= mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.85, 0.7), sunset_factor * 0.5);
    }
    return VertexLight(ambient_light * grade, vec4<f32>(sun_light * grade, sun_exposure));
}

/// Linear climate target colour (rgb) and base luminance (a) for a layer.
fn climate_tint_color(tex_index: u32, tint: u32) -> vec4<f32> {
    if tint == 0u || tint > 15u {
        return vec4<f32>(0.0);
    }
    if tex_index == 8u {
        return vec4<f32>(srgb_to_linear(GRASS_TINTS[tint - 1u] * LEAVES_TINT_SCALE), LEAVES_LUMA);
    }
    let base = select(GRASS_TOP_LUMA, GRASS_SIDE_LUMA, tex_index == 1u);
    return vec4<f32>(srgb_to_linear(GRASS_TINTS[tint - 1u]), base);
}

// Retained for dynamic/player models, which still use the shared Vertex buffer.
struct LegacyVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) packed: u32,
};

const NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

@vertex
fn vs_legacy(model: LegacyVertexInput) -> VertexOutput {
    let n_idx = model.packed & 0x7u;
    let t_idx = (model.packed >> 3u) & 0xffu;
    let uv_idx = (model.packed >> 11u) & 0x3u;
    let ao_raw = (model.packed >> 21u) & 0x3u;
    let width = f32(((model.packed >> 13u) & 0xfu) + 1u);
    let height = f32(((model.packed >> 17u) & 0xfu) + 1u);
    let color = vec3<f32>(
        f32((model.packed >> 23u) & 0x7u) / 7.0,
        f32((model.packed >> 26u) & 0x7u) / 7.0,
        f32((model.packed >> 29u) & 0x7u) / 7.0,
    );
    let uvs = array<vec2<f32>, 4>(vec2(0., 0.), vec2(0., 1.), vec2(1., 1.), vec2(1., 0.));
    var out: VertexOutput;
    out.clip_position = uniforms.view_proj * vec4(model.position, 1.0);
    out.world_pos = model.position;
    out.uv = uvs[uv_idx] * vec2(width, height);
    out.tex_index = t_idx;
    out.tint = 0u;
    out.tint_color = vec4<f32>(0.0);
    // Dynamic models (players, dropped items) sit next to the camera, so
    // the camera-area estimate is a fair stand-in for their sky light.
    let lighting = vertex_lighting(
        NORMALS[n_idx % 6u],
        color,
        mix(0.52, 1.0, f32(ao_raw) / 3.0),
        clamp(uniforms.sky_visibility, 0.0, 1.0),
    );
    out.light = lighting.ambient;
    out.block_light = vec3<f32>(0.0);
    out.sun = lighting.sun;
    out.normal_index = n_idx % 6u;
    out.fog = aerial_fog(model.position);
    return out;
}


struct QuadCorner {
    quad: PackedQuad,
    corner: u32,
    n_idx: u32,
    t_idx: u32,
    width: f32,
    height: f32,
    world_position: vec3<f32>,
    /// Fine detail-model quad (bit 31, see `PackedQuad::fine` in quad.rs):
    /// 1/16-block origin offset and size, texture origin in the AO bits,
    /// no AO and no vertex colour.
    fine: bool,
    /// Resource-pack model quad (face 6, see `PackedQuad::model`): corners
    /// and UVs from the baked table; no AO and no vertex colour.
    model: bool,
    model_uv: vec2<f32>,
    /// Model quad of leaves (foliage tint rather than grass tint).
    foliage: bool,
};

/// Position of one pulled quad corner; shared by `vs_main` and `vs_depth`
/// so both compute the clip position with the same expression.
fn quad_corner(vertex_id: u32, subchunk_id: u32) -> QuadCorner {
    var c: QuadCorner;
    c.quad = quads[vertex_id / 4u];
    let bits = c.quad.origin_and_face;
    c.fine = (bits >> 31u) != 0u;
    let diagonal = select((bits >> 30u) & 0x1u, 0u, c.fine);
    c.corner = (vertex_id + diagonal) % 4u;
    c.n_idx = (bits >> 18u) & 0x7u;
    c.model = c.n_idx == MODEL_QUAD_FACE;
    c.model_uv = vec2<f32>(0.0);
    c.foliage = false;
    if c.model {
        let size_bits = c.quad.size_material_ao;
        let id = (size_bits & 0xfffu) | (((size_bits >> 20u) & 0xffu) << 12u);
        let base = MODEL_QUADS_OFFSET + id * MODEL_QUAD_WORDS;
        let k = base + c.corner * 5u;
        let cell = vec3<f32>(f32(bits & 0x3fu), f32((bits >> 6u) & 0x3fu), f32((bits >> 12u) & 0x3fu)) * 0.5;
        let p = vec3<f32>(bitcast<f32>(shadow_bits[k]), bitcast<f32>(shadow_bits[k + 1u]), bitcast<f32>(shadow_bits[k + 2u]));
        c.model_uv = vec2<f32>(bitcast<f32>(shadow_bits[k + 3u]), bitcast<f32>(shadow_bits[k + 4u]));
        let quad_meta = shadow_bits[base + 20u];
        c.n_idx = quad_meta & 0x7u;
        c.foliage = ((quad_meta >> 3u) & 1u) != 0u;
        c.t_idx = (size_bits >> 12u) & 0xffu;
        c.width = 1.0;
        c.height = 1.0;
        c.world_position = subchunks[subchunk_id].aabb_min.xyz + cell + p;
        return c;
    }
    c.t_idx = (c.quad.size_material_ao >> 12u) & 0xffu;
    let size_unit = select(0.5, 0.0625, c.fine);
    c.width = f32(c.quad.size_material_ao & 0x3fu) * size_unit;
    c.height = f32((c.quad.size_material_ao >> 6u) & 0x3fu) * size_unit;
    let fine_offset = select(
        vec3<f32>(0.0),
        vec3<f32>(f32((bits >> 21u) & 0x7u), f32((bits >> 24u) & 0x7u), f32((bits >> 27u) & 0x7u)) * 0.0625,
        c.fine,
    );
    let local_origin = vec3<f32>(
        f32(bits & 0x3fu), f32((bits >> 6u) & 0x3fu), f32((bits >> 12u) & 0x3fu),
    ) * 0.5 + fine_offset;
    let edge_u = array<vec3<f32>, 6>(vec3(0.,0.,1.), vec3(0.,0.,-1.), vec3(0.,0.,-1.), vec3(0.,0.,1.), vec3(-1.,0.,0.), vec3(1.,0.,0.))[c.n_idx];
    let edge_v = array<vec3<f32>, 6>(vec3(0.,1.,0.), vec3(0.,1.,0.), vec3(1.,0.,0.), vec3(1.,0.,0.), vec3(0.,1.,0.), vec3(0.,1.,0.))[c.n_idx];
    let position_corners = array<vec2<f32>, 4>(vec2(0.,0.), vec2(1.,0.), vec2(1.,1.), vec2(0.,1.));
    let local_position = local_origin + edge_u * (position_corners[c.corner].x * c.width) + edge_v * (position_corners[c.corner].y * c.height);
    c.world_position = subchunks[subchunk_id].aabb_min.xyz + local_position;
    return c;
}

fn corner_uv(c: QuadCorner) -> vec2<f32> {
    if c.model {
        return c.model_uv;
    }
    let texture_corners = array<vec2<f32>, 4>(vec2(0.,1.), vec2(1.,1.), vec2(1.,0.), vec2(0.,0.));
    // Fine quads start at their own texture pixel (top-left corner).
    let origin = select(
        vec2<f32>(0.0),
        vec2<f32>(f32((c.quad.size_material_ao >> 20u) & 0xfu), f32((c.quad.size_material_ao >> 24u) & 0xfu)) * 0.0625,
        c.fine,
    );
    return origin + texture_corners[c.corner] * vec2(c.width, c.height);
}

fn pulled_vertex(vertex_id: u32, draw_instance_id: u32) -> VertexOutput {
    let c = quad_corner(vertex_id, draw_instance_id);
    let quad = c.quad;
    let corner = c.corner;
    let n_idx = c.n_idx;
    let t_idx = c.t_idx;
    let world_position = c.world_position;
    // Indexed: 4 unique vertices per quad, triangulated by the shared index
    // pattern (0,1,2)(0,2,3). Rotating the corners by one turns that into
    // the other diagonal (1,2,3)(1,3,0), so AO-driven diagonal flips need no
    // second index pattern.
    let plain = c.fine || c.model;
    let ao_raw = select((quad.size_material_ao >> (20u + corner * 2u)) & 0x3u, 3u, plain);
    let color_bits = select((quad.origin_and_face >> 21u) & 0x1ffu, 0x1ffu, plain);
    let color = vec3<f32>(
        f32(color_bits & 0x7u),
        f32((color_bits >> 3u) & 0x7u),
        f32((color_bits >> 6u) & 0x7u),
    ) / 7.0;

    var out: VertexOutput;
    out.clip_position = uniforms.view_proj * vec4<f32>(world_position, 1.0);
    out.world_pos     = world_position;
    out.uv = corner_uv(c);
    out.tex_index = t_idx;
    out.tint = quad.size_material_ao >> 28u;
    // Model quads tint like leaves (layer 8) or grass (layer 0).
    out.tint_color = climate_tint_color(select(t_idx, select(0u, 8u, c.foliage), c.model), out.tint);
    let normal = NORMALS[n_idx % 6u];
    let ambient_occlusion = mix(0.52, 1.0, f32(ao_raw) / 3.0);
    let sky_level = f32((quad.light >> (corner * 4u)) & 0xfu) / 15.0;
    let block_light_level = vec3<f32>(
        f32((quad.light >> (16u + corner * 4u)) & 0xfu),
        f32((quad.light_rgb >> (corner * 4u)) & 0xfu),
        f32((quad.light_rgb >> (16u + corner * 4u)) & 0xfu),
    ) / 15.0;
    let lighting = vertex_lighting(normal, color, ambient_occlusion, sky_level);
    let colored_block_light = pow(block_light_level, vec3<f32>(1.35))
        * ambient_occlusion * 1.6;
    // Sunlight and sky light reaching terrain under the sea are absorbed with
    // depth, red first. Colored block light and emissive materials are not.
    let water_depth = max(uniforms.water_level + 1.0 - world_position.y, 0.0);
    let water_absorption = exp2(-water_depth * vec3<f32>(0.145, 0.065, 0.029));
    out.light = lighting.ambient * water_absorption;
    out.block_light = colored_block_light;
    out.sun = vec4<f32>(lighting.sun.rgb * water_absorption, lighting.sun.a);
    out.normal_index = n_idx % 6u;
    out.fog = aerial_fog(world_position);
    return out;
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) subchunk_id: u32) -> VertexOutput {
    return pulled_vertex(vertex_id, subchunk_id);
}

struct DepthOutput {
    @invariant @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) tex_index: u32,
    @location(2) world_pos: vec3<f32>,
    @location(3) @interpolate(flat) normal_index: u32,
};

/// Depth prepass: position only (plus the atlas lookup for cutouts), none
/// of the per-vertex lighting.
@vertex
fn vs_depth(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) subchunk_id: u32) -> DepthOutput {
    let c = quad_corner(vertex_id, subchunk_id);
    var out: DepthOutput;
    out.clip_position = uniforms.view_proj * vec4<f32>(c.world_position, 1.0);
    out.uv = corner_uv(c);
    out.tex_index = c.t_idx;
    out.world_pos = c.world_position;
    out.normal_index = c.n_idx;
    return out;
}

/// Deterministically rotate grass and dirt tiles by a quarter turn per block.
/// The same world-space hash is used by depth, albedo, and PBR sampling.
fn block_texture_uv(uv: vec2<f32>, world_pos: vec3<f32>, normal_index: u32, tex_index: u32) -> vec2<f32> {
    return rotated_tile_uv(uv, tile_rotation(world_pos, normal_index, tex_index));
}

/// Tile coordinates of a face UV, turned by `rotation` quarter turns.
fn rotated_tile_uv(uv: vec2<f32>, rotation: u32) -> vec2<f32> {
    // Repeat across merged quads, but clamp a single tile's edge: a quad
    // ending exactly at uv = 1 (detail-model planes) would otherwise wrap
    // its last pixels onto the opposite texture edge.
    let tile_uv = select(fract(uv), min(uv, vec2<f32>(0.99999)), uv < vec2<f32>(1.0001));
    switch rotation {
        case 1u: { return vec2<f32>(tile_uv.y, 1.0 - tile_uv.x); }
        case 2u: { return vec2<f32>(1.0 - tile_uv.x, 1.0 - tile_uv.y); }
        case 3u: { return vec2<f32>(1.0 - tile_uv.y, tile_uv.x); }
        default: { return tile_uv; }
    }
}

/// Quarter turns of the block's tile: hashed from its cell for grass and
/// dirt, none for every other layer.
fn tile_rotation(world_pos: vec3<f32>, normal_index: u32, tex_index: u32) -> u32 {
    if tex_index > 2u {
        return 0u;
    }

    let normal = NORMALS[normal_index];
    let cell = vec3<i32>(floor(world_pos - normal * 0.01));
    var hash = (bitcast<u32>(cell.x) * 0x8da6b343u)
        ^ (bitcast<u32>(cell.y) * 0xd8163841u)
        ^ (bitcast<u32>(cell.z) * 0xcb1ab31fu)
        ^ (tex_index * 0x9e3779b9u);
    hash ^= hash >> 16u;
    hash *= 0x7feb352du;
    hash ^= hash >> 15u;
    hash *= 0x846ca68bu;
    hash ^= hash >> 16u;

    return hash & 3u;
}

/// Depth prepass of opaque blocks: the face normal for the shadow mask and
/// GI (1 + index into NORMALS; the target is cleared to 0).
@fragment
fn fs_depth_normal(in: DepthOutput) -> @location(0) u32 {
    return prepass_code(in);
}

/// What the depth prepass stores per sample: the face normal (1 + index
/// into NORMALS, bits 0..3) and the atlas layer (bits 3..), so the deferred
/// passes know the material without sampling the atlas per pixel. 0 is
/// anything the prepass did not draw.
fn prepass_code(in: DepthOutput) -> u32 {
    return (in.normal_index + 1u) | (in.tex_index << 3u);
}

/// Depth prepass of alpha-tested blocks: the alpha test, then the normal.
@fragment
fn fs_depth_cutout(in: DepthOutput) -> @location(0) u32 {
    let uv = block_texture_uv(in.uv, in.world_pos, in.normal_index, in.tex_index);
    let alpha = textureSample(texture_atlas, texture_sampler, uv, i32(in.tex_index)).a;
    if alpha < 0.5 { discard; }
    return prepass_code(in);
}

/// Recolours grass and leaves texels to the column's climate colour while
/// keeping the texture's per-texel brightness detail.
fn apply_climate_tint(color: vec3<f32>, in: VertexOutput) -> vec3<f32> {
    if in.tint == 0u || in.tint_color.a == 0.0 {
        return color;
    }
    if in.tex_index == 1u && color.g - max(color.r, color.b) < 0.04 {
        // Only the green fringe of the grass side; the dirt stays untouched.
        return color;
    }
    // Grass, grass side, leaves, and resource-pack model layers (56 and up,
    // `BASE_TEXTURE_LAYERS`), whose tint the mesher set from `tintindex`.
    if in.tex_index != 0u && in.tex_index != 1u && in.tex_index != 8u && in.tex_index < 56u {
        return color;
    }
    // An average texel maps exactly onto the target colour; brighter and
    // darker texels keep their relative contrast.
    return in.tint_color.rgb * (luminance(color) / in.tint_color.a);
}

/// Sun shadow ray from a point on the pixel's face.
fn shadow_ray(in: VertexOutput, pos: vec3<f32>) -> f32 {
    return trace_sun(pos, NORMALS[in.normal_index], uniforms.sun_dir, 256.0);
}

/// True when this fragment needs the traced sun visibility: it faces the
/// sun, is not fully fogged, and lies within the traced range.
fn sun_trace_wanted(in: VertexOutput) -> bool {
    let wants_sun = max(in.sun.r, max(in.sun.g, in.sun.b)) > 0.01 && in.fog.a < 0.98;
    let params = shadow_grid.params;
    let dist = length(in.world_pos - uniforms.camera_pos);
    return wants_sun && params.x > 0.5 && uniforms.sun_dir.y > 0.0 && dist < params.y;
}

/// True when `shade` adds the deferred GI (the voxel grid is on and the
/// fragment lies within GI_RANGE).
fn gi_wanted(in: VertexOutput) -> bool {
    let params = shadow_grid.params;
    let grid_on = (params.x > 0.5 || params.w > 0.5) && uniforms.is_underwater < 0.5 && in.fog.a < 0.98;
    return grid_on && length(in.world_pos - uniforms.camera_pos) < GI_RANGE;
}

/// Sun visibility traced in the fragment shader itself (dynamic models,
/// which are not part of the depth prepass). Must be called in uniform
/// control flow (it uses screen-space derivatives).
fn traced_visibility(in: VertexOutput) -> f32 {
    let footprint_x = dpdx(in.world_pos);
    let footprint_y = dpdy(in.world_pos);
    let traced_here = sun_trace_wanted(in);
    var traced = 1.0;
    if traced_here {
        traced = shadow_ray(in, in.world_pos);
    }
    // Shadow edges are exact, so one ray per pixel leaves hard stair-steps
    // that MSAA (geometry edges only) cannot smooth. Where the shadow
    // changes inside this 2×2 pixel quad, supersample the pixel with four
    // more rays on a rotated grid; everywhere else one ray is enough.
    let edge = fwidth(traced);
    if traced_here && edge > 0.0 {
        let o1 = footprint_x * 0.125 + footprint_y * 0.375;
        let o2 = footprint_x * -0.375 + footprint_y * 0.125;
        traced = (traced
            + shadow_ray(in, in.world_pos + o1)
            + shadow_ray(in, in.world_pos - o1)
            + shadow_ray(in, in.world_pos + o2)
            + shadow_ray(in, in.world_pos - o2)) * 0.2;
    }
    return traced;
}

/// Sun visibility from the deferred shadow mask. The mask was traced from
/// the pixel's nearest depth sample; a fragment that is not that surface
/// (the far side of an anti-aliased silhouette) takes the mask of a
/// neighbouring pixel that shows its surface instead. Tracing its own ray
/// here kept the whole sun tracer in this shader, and its registers slowed
/// every terrain fragment down for the few that needed it.
/// Within this distance a fragment the mask does not describe looks for a
/// neighbour; further away it takes the mask anyway (a coarse far shadow is
/// not worth it). Mirrors `NEAR_RAY_DISTANCE` in shadow_grid.rs.
const NEAR_RAY_DISTANCE: f32 = 96.0;

/// `true` when the nearest depth sample of `pixel` lies on the fragment's
/// surface (within `reach` blocks of `world_pos`).
fn mask_describes(pixel: vec2<i32>, size: vec2<i32>, world_pos: vec3<f32>, reach: f32) -> bool {
    let p = clamp(pixel, vec2<i32>(0), size - vec2<i32>(1));
    let nearest = textureLoad(resolved_depth, p, 0).r;
    if nearest >= 1.0 {
        return false;
    }
    let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let h = uniforms.inv_view_proj * vec4<f32>(ndc, nearest, 1.0);
    return length(h.xyz / h.w - world_pos) <= reach;
}

/// `footprint` is the world-space size of the pixel on its face: the
/// nearest depth sample may lie up to about that far from the pixel centre
/// on the same (steeply viewed) face.
fn masked_visibility(in: VertexOutput, footprint: f32) -> f32 {
    let pixel = vec2<i32>(in.clip_position.xy);
    let size = vec2<i32>(textureDimensions(resolved_depth));
    let dist = length(in.world_pos - uniforms.camera_pos);
    let reach = 0.05 + dist * 0.01 + footprint;
    if dist >= NEAR_RAY_DISTANCE || mask_describes(pixel, size, in.world_pos, reach) {
        return textureLoad(shadow_mask, pixel, 0).r;
    }
    // The far side of a silhouette: the neighbour across the edge usually
    // shows this surface (one more pixel of reach for the offset).
    for (var i = 0; i < 4; i++) {
        let q = clamp(pixel + array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1))[i],
            vec2<i32>(0), size - vec2<i32>(1));
        if mask_describes(q, size, in.world_pos, reach + footprint) {
            return textureLoad(shadow_mask, q, 0).r;
        }
    }
    // Nothing nearby shows it (a sliver): the per-vertex sky-light estimate.
    return in.sun.a;
}

/// Horizontal distance at which terrain seen from underwater is fully fogged;
/// terrain beyond it is culled (UNDERWATER_RANGE in constants.rs, cull.wgsl).
const UNDERWATER_RANGE: f32 = 48.0;

/// What the sky pass draws behind everything while the camera is underwater
/// (`underwater_color` in sky.wgsl). Fully fogged terrain must match it
/// exactly, since terrain beyond the range is not drawn.
fn underwater_backdrop(frag_xy: vec2<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(frag_xy.x / uniforms.screen_size.x * 2.0 - 1.0,
                        1.0 - frag_xy.y / uniforms.screen_size.y * 2.0);
    let uv = ndc * 0.5 + 0.5;
    let time = uniforms.time;
    let ripples  = sin(uv.x * 12.0 + time * 1.8) * sin(uv.y * 8.5 - time * 1.2);
    let caustics = ripples * 0.03 + sin((uv.x + uv.y) * 16.0 + time * 0.7) * 0.015;
    let depth_fog = mix(vec3<f32>(0.012, 0.075, 0.22), vec3<f32>(0.05, 0.20, 0.36), uv.y);
    let up = max(0.0, normalize(world_pos - uniforms.camera_pos).y);
    let light_rays = up * up * (sin(uv.x * 18.0 + time * 2.0) * 0.5 + 0.5) * 0.10;
    let tint = vec3<f32>(0.18, 0.42, 0.58) + vec3<f32>(0.08, 0.12, 0.14) * caustics;
    return (depth_fog + tint + light_rays) * (1.0 + caustics);
}

/// Bit mask of the atlas layers shown by light-emitting blocks, in the
/// shadow-grid bits buffer (`emissive_layer_mask` in shadow_grid.rs).
const EMISSIVE_LAYERS_OFFSET: u32 = 2560004u;
/// Baked resource-pack model quads in `shadow_bits` (`MODEL_QUADS_OFFSET`
/// in shadow_grid.rs): four corners of (x, y, z, u, v), then the axis normal
/// (bits 0-2) and the foliage-tint flag (bit 3).
const MODEL_QUADS_OFFSET: u32 = 2560012u;
const MODEL_QUAD_WORDS: u32 = 24u;
/// Face value marking a model quad (`MODEL_QUAD_FACE` in quad.rs).
const MODEL_QUAD_FACE: u32 = 6u;

fn layer_emits(layer: u32) -> bool {
    if layer >= 256u {
        return false;
    }
    return ((shadow_bits[EMISSIVE_LAYERS_OFFSET + (layer >> 5u)] >> (layer & 31u)) & 1u) != 0u;
}

/// Within this distance the GI traces emitter light (GI_TRACE_RANGE in
/// gi.wgsl is 96) and may replace the flood-filled block light.
const EMITTER_GI_RANGE: f32 = 92.0;

/// Everything after the texture fetch and the shadow lookup: the tint, the
/// lighting multiply and fog. `traced` is the sun visibility, used only
/// where `sun_trace_wanted` holds. `gi` is the deferred GI with its
/// convergence in alpha.
fn shade(in: VertexOutput, texel: vec3<f32>, traced: f32, pbr: vec4<f32>, emission: vec4<f32>, details: vec4<f32>, gi: vec4<f32>, reflection: vec4<f32>) -> vec4<f32> {
    let wants_sun = max(in.sun.r, max(in.sun.g, in.sun.b)) > 0.01 && in.fog.a < 0.98;
    let params = shadow_grid.params;
    let to_camera = uniforms.camera_pos - in.world_pos;
    let dist = length(to_camera);
    let view_dir = to_camera / max(dist, 1e-4);
    let traced_here = sun_trace_wanted(in);
    let sun_dir = uniforms.sun_dir;
    let day_factor = clamp(sun_dir.y, 0.0, 1.0);

    // ── Material ──────────────────────────────────────────────────────────
    let albedo = apply_climate_tint(texel, in);
    let roughness = clamp(pbr.b + details.r * 0.12, 0.18, 1.0);
    let metallic = pbr.a;
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let geo_normal = NORMALS[in.normal_index];
    let tangent = TANGENT_U[in.normal_index];
    let bitangent = TANGENT_V[in.normal_index];
    // Tangent-space normal from the material layer (image y points down,
    // against the face's v axis).
    let nxy = pbr.rg * 2.0 - 1.0;
    let nz = sqrt(max(1.0 - dot(nxy, nxy), 0.0));
    var normal = normalize(tangent * nxy.x - bitangent * nxy.y + geo_normal * nz);
    // Rendered faces never show their back: keep the normal in front.
    normal = normalize(normal + geo_normal * max(0.0, 0.15 - dot(normal, geo_normal)));
    let n_dot_v = clamp(dot(normal, view_dir), 0.001, 1.0);
    // Keep mapped detail visible in shadowed areas too: the vertex ambient
    // term was evaluated with the geometric normal, so reweight it using the
    // mapped normal's response to the sky/ground hemisphere.
    let cavity = mix(0.72, 1.0, clamp(dot(normal, geo_normal), 0.0, 1.0));
    let ambient_dir = normalize(vec3<f32>(-sun_dir.x, max(sun_dir.y, 0.2), -sun_dir.z));
    let geo_ambient = max(0.5 + 0.5 * dot(geo_normal, ambient_dir), 0.2);
    let mapped_ambient = max(0.5 + 0.5 * dot(normal, ambient_dir), 0.2);
    let ambient_ratio = clamp(mapped_ambient / geo_ambient, 0.8, 1.25);

    // Block light: the GI's traced emitter light (with real shadows) where
    // it has converged near the camera, the flood fill everywhere else.
    // Light-emitting blocks keep it on their own faces: the GI never
    // lights a block by itself, but its glow belongs on its surface.
    let self_lit = layer_emits(in.tex_index);
    let traced_emitters = select(gi.a, 0.0, self_lit)
        * (1.0 - smoothstep(EMITTER_GI_RANGE * 0.8, EMITTER_GI_RANGE, dist));
    // Baked material AO (LabPBR `_n` blue; 1 for generated materials)
    // darkens crevices for indirect light only: the sun is shadowed by rays.
    let material_ao = details.b;
    var light = (in.light + in.block_light * (1.0 - traced_emitters)) * cavity * ambient_ratio * material_ao;
    var sun_radiance = vec3<f32>(0.0);
    var sun_visibility = 0.0;
    var sun_glass = vec3<f32>(1.0);
    if wants_sun {
        // Exact voxel shadows near the camera, fading into the sky-light
        // estimate at the edge of the traced range.
        var visibility = in.sun.a;
        if traced_here {
            visibility = mix(traced, in.sun.a, smoothstep(params.y * 0.8, params.y, dist));
        }
        sun_visibility = visibility;
        var sun_light = in.sun.rgb * visibility;
        if traced_here && visibility > 0.01 {
            sun_glass = sun_glass_tint(in.world_pos, geo_normal, sun_dir);
            sun_light *= sun_glass;
        }
        // The vertex term is lit by the face normal; re-light it with the
        // mapped normal.
        let geo_dot = max(dot(geo_normal, sun_dir), 0.05);
        let map_ratio = clamp(max(dot(normal, sun_dir), 0.0) / geo_dot, 0.0, 1.8);
        light += sun_light * map_ratio * (1.0 - metallic);
        sun_radiance = sun_tint_color(day_factor) * SUN_IRRADIANCE * day_factor * sun_glass;
    }
    // ── Ray-marched global illumination and reflections ───────────────────
    // Both need the voxel grid and are limited to what is near the camera.
    let grid_on = (params.x > 0.5 || params.w > 0.5) && uniforms.is_underwater < 0.5 && in.fog.a < 0.98;
    // World-space hash so rough-lobe jitter stays put when the camera moves.
    let noise = world_hash(in.world_pos);
    if gi_wanted(in) {
        let fade = 1.0 - smoothstep(GI_RANGE * 0.6, GI_RANGE, dist);
        light += gi.rgb * fade * (1.0 - metallic) * material_ao;
    }

    var specular = vec3<f32>(0.0);
    let alpha = roughness * roughness;
    // Direct sun highlight (GGX).
    if sun_visibility > 0.0 && sun_dir.y > 0.0 {
        let half_dir = normalize(sun_dir + view_dir);
        let n_dot_l = max(dot(normal, sun_dir), 0.0);
        let n_dot_h = max(dot(normal, half_dir), 0.0);
        let v_dot_h = max(dot(view_dir, half_dir), 0.0);
        let fresnel_sun = f0 + (vec3<f32>(1.0) - f0) * pow5(1.0 - v_dot_h);
        let vis = 0.25 / max(n_dot_l * (1.0 - alpha * 0.5) + alpha * 0.5, 0.05)
            / max(n_dot_v * (1.0 - alpha * 0.5) + alpha * 0.5, 0.05) * n_dot_l * n_dot_v;
        specular += sun_radiance * sun_visibility * fresnel_sun
            * min(ggx_d(n_dot_h, max(alpha, 0.03)) * vis, 40.0) * n_dot_l;
    }
    // Environment reflection: a traced ray where the surface is shiny
    // enough (or seen at a grazing angle) to show one, the sky otherwise.
    // Every block reflects: roughness is capped for the environment term so
    // matte materials keep a faint, blurred reflection (see
    // `REFLECTION_MAX_ROUGHNESS`).
    let env_roughness = min(roughness, REFLECTION_MAX_ROUGHNESS);
    let fresnel_env = fresnel_rough(f0, n_dot_v, env_roughness);
    // A rough lobe averages sky, ground and nearby blocks, so it reflects far
    // less than the sharp sky colour; fall off quadratically.
    let gloss = (1.0 - env_roughness) * (1.0 - env_roughness);
    let strength = max(fresnel_env.r, max(fresnel_env.g, fresnel_env.b)) * gloss;
    if strength > 0.012 {
        var refl_dir = reflect(-view_dir, normal);
        refl_dir = normalize(refl_dir + geo_normal * max(0.0, 0.05 - dot(refl_dir, geo_normal)));
        // A cheap stand-in for a rough lobe: wobble the ray by roughness.
        let wobble = vec3<f32>(noise - 0.5, fract(noise * 7.31) - 0.5, fract(noise * 13.7) - 0.5);
        refl_dir = normalize(refl_dir + wobble * alpha * 0.35);
        let sky_vis = mix(0.12, 1.0, in.sun.a);
        let sky = sky_color(refl_dir) * sky_vis;
        var env = sky;
        if grid_on && dist < REFLECTION_RANGE {
            // The voxel ray itself is traced at half resolution by the GI
            // passes (`reflect_trace` in gi.wgsl) around the face's mirror
            // direction; here only the sky it missed is evaluated, with this
            // pixel's own mapped normal. Tracing in this shader made its
            // register use (and so the whole terrain pass) far heavier.
            let traced = reflection;
            // A ray down into the ground that hit nothing (unloaded data).
            let miss = select(sky, sky * 0.5, refl_dir.y <= 0.0);
            let traced_env = traced.rgb + miss * (1.0 - traced.a);
            // Fade the traced result back into the sky at the range's edge.
            env = mix(sky, traced_env, 1.0 - smoothstep(REFLECTION_RANGE * 0.7, REFLECTION_RANGE, dist));
        }
        specular += env * fresnel_env * gloss * material_ao;
    }

    // Light reflected off the surface does not also enter it.
    let diffuse_share = 1.0 - max(fresnel_env.r, max(fresnel_env.g, fresnel_env.b)) * gloss;
    var color = albedo * light * diffuse_share + specular;
    color += albedo * details.g * sun_radiance
        * max(dot(-normal, sun_dir), 0.0) * sun_visibility * 0.08;
    color += emission.rgb * emission.a * 2.2;
    color = mix(color, in.fog.rgb, in.fog.a);

    if uniforms.is_underwater > 0.5 {
        let dist_xz = length(in.world_pos.xz - uniforms.camera_pos.xz);
        color *= vec3<f32>(0.4, 0.7, 1.0);
        let caustic = sin(in.world_pos.x * 0.5 + uniforms.time * 2.0)
                    * sin(in.world_pos.z * 0.5 + uniforms.time * 1.5) * 0.1 + 0.9;
        color *= caustic;
        // Fades into the sky pass's backdrop, reaching it at the cull range.
        color = mix(color, underwater_backdrop(in.clip_position.xy, in.world_pos),
                    smoothstep(8.0, UNDERWATER_RANGE, dist_xz));
    }
    return vec4<f32>(color, 1.0);
}

// ── Parallax occlusion mapping ────────────────────────────────────────── //
/// Depth of a texel with height 0, in blocks (a tile spans one block).
const POM_DEPTH: f32 = 0.25;
const POM_MIN_STEPS: f32 = 8.0;
const POM_MAX_STEPS: f32 = 24.0;
/// Parallax fades out between these material LODs (distance / grazing
/// minification), where the relief is smaller than a pixel anyway.
const POM_LOD_FADE_START: f32 = 1.0;
const POM_LOD_FADE_END: f32 = 2.5;

fn pom_depth(raw_uv: vec2<f32>, rotation: u32, layer: i32, lod: f32) -> f32 {
    let uv = rotated_tile_uv(raw_uv, rotation);
    return 1.0 - textureSampleLevel(texture_atlas, material_sampler, uv, layer, lod).a;
}

/// Steps the view ray down into the height field stored in the material
/// detail layer's alpha (LabPBR `_n` alpha, 1 = top) and returns the raw
/// face UV where it hits. Flat materials stop at the first sample. The
/// depth buffer keeps the flat face, so silhouettes are unchanged.
fn parallax_uv(in: VertexOutput, rotation: u32, view_dir: vec3<f32>, lod: f32) -> vec2<f32> {
    let fade = 1.0 - smoothstep(POM_LOD_FADE_START, POM_LOD_FADE_END, lod);
    if fade <= 0.0 || uniforms.is_underwater > 0.5 {
        return in.uv;
    }
    let geo_normal = NORMALS[in.normal_index];
    // UV x runs along TANGENT_U and UV y against TANGENT_V (see corner_uv).
    let view_ts = vec3<f32>(
        dot(view_dir, TANGENT_U[in.normal_index]),
        -dot(view_dir, TANGENT_V[in.normal_index]),
        dot(view_dir, geo_normal),
    );
    let n_dot_v = max(view_ts.z, 0.0);
    let steps = mix(POM_MAX_STEPS, POM_MIN_STEPS, n_dot_v);
    let layer_step = 1.0 / steps;
    // Grazing views are clamped so the offset stays within about a block.
    let uv_step = -view_ts.xy / max(n_dot_v, 0.25) * (POM_DEPTH * fade) * layer_step;

    let layer = i32(in.tex_index + MATERIAL_DETAIL_LAYER_OFFSET);
    var uv = in.uv;
    var ray_depth = 0.0;
    var surface_depth = pom_depth(uv, rotation, layer, lod);
    var prev_uv = uv;
    var prev_gap = -surface_depth;
    for (var i = 0; i < i32(POM_MAX_STEPS); i++) {
        if ray_depth >= surface_depth || f32(i) >= steps {
            break;
        }
        prev_uv = uv;
        prev_gap = ray_depth - surface_depth;
        uv += uv_step;
        ray_depth += layer_step;
        surface_depth = pom_depth(uv, rotation, layer, lod);
    }
    // Refine between the last step above the surface and the first below.
    let gap = ray_depth - surface_depth;
    if gap > 0.0 && prev_gap < 0.0 {
        return mix(prev_uv, uv, -prev_gap / (gap - prev_gap));
    }
    return uv;
}

/// Terrain shading pass. Runs after the depth prepass with an `Equal` depth
/// test, so alpha-tested blocks need no `discard` here (their cut-out texels
/// never reached the depth buffer) and early depth testing stays on for all
/// terrain. Sun visibility comes from the deferred shadow mask.
@fragment
fn fs_opaque(in: VertexOutput) -> @location(0) vec4<f32> {
    let rotation = tile_rotation(in.world_pos, in.normal_index, in.tex_index);
    let flat_uv = rotated_tile_uv(in.uv, rotation);
    // Derivatives of the flat face: parallax-shifted UVs jump between steps
    // and would pick wrong mips.
    let uv_dx = dpdx(flat_uv);
    let uv_dy = dpdy(flat_uv);
    let footprint = max(length(dpdx(in.world_pos)), length(dpdy(in.world_pos)));
    var traced = 1.0;
    if sun_trace_wanted(in) {
        traced = masked_visibility(in, footprint);
    }
    // Bilinear PBR (normals/roughness) avoids lighting flicker under Nearest
    // albedo; at distance fall back to filtered mips (256×256 tiles → +8 LOD).
    // One hardware-filtered fetch per layer: at LOD 0 the linear magnifier is
    // the same bilinear blend as `sample_atlas_bilinear` (tile UVs are in
    // [0, 1] and the sampler clamps to the edge), for a quarter of the loads.
    let uv_grad = max(dot(uv_dx, uv_dx), dot(uv_dy, uv_dy));
    let pbr_lod = max(0.5 * log2(max(uv_grad, 1e-12)) + 8.0, 0.0);
    let material_lod = select(0.0, pbr_lod, pbr_lod > 0.5);
    let view_dir = normalize(uniforms.camera_pos - in.world_pos);
    let uv = rotated_tile_uv(parallax_uv(in, rotation, view_dir, material_lod), rotation);
    let tex = textureSampleGrad(texture_atlas, texture_sampler, uv, i32(in.tex_index), uv_dx, uv_dy);
    let pbr = textureSampleLevel(texture_atlas, material_sampler, uv, i32(in.tex_index + PBR_LAYER_OFFSET), material_lod);
    let emission = textureSampleLevel(texture_atlas, material_sampler, uv, i32(in.tex_index + EMISSIVE_LAYER_OFFSET), material_lod);
    let details = textureSampleLevel(texture_atlas, material_sampler, uv, i32(in.tex_index + MATERIAL_DETAIL_LAYER_OFFSET), material_lod);
    // `shade` only adds GI within GI_RANGE with the voxel grid on; beyond it
    // the lookup (often the 16-fetch cache fallback) would be thrown away.
    var deferred: DeferredSample;
    if gi_wanted(in) {
        deferred = gi_sample(in.clip_position.xy, in.world_pos, NORMALS[in.normal_index]);
    }
    return shade(in, tex.rgb, traced, pbr, emission, details, deferred.gi, deferred.reflection);
}

/// Alpha-tested dynamic models (remote players): no prepass, so they keep
/// the alpha test and trace their own shadow rays.
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = block_texture_uv(in.uv, in.world_pos, in.normal_index, in.tex_index);
    let tex = textureSample(texture_atlas, texture_sampler, uv, i32(in.tex_index));
    let traced = traced_visibility(in);
    if tex.a < 0.5 { discard; }
    let pbr = sample_atlas_bilinear(uv, i32(in.tex_index + PBR_LAYER_OFFSET));
    let emission = sample_atlas_bilinear(uv, i32(in.tex_index + EMISSIVE_LAYER_OFFSET));
    let details = sample_atlas_bilinear(uv, i32(in.tex_index + MATERIAL_DETAIL_LAYER_OFFSET));
    // Not in the depth prepass, so the deferred GI has no samples for them.
    return shade(in, tex.rgb, traced, pbr, emission, details, vec4<f32>(0.0), vec4<f32>(0.0));
}
