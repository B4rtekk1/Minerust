const WATER_COLOR_SHALLOW: vec3<f32> = vec3<f32>(0.075, 0.410, 0.455);
const WATER_COLOR_DEEP:    vec3<f32> = vec3<f32>(0.010, 0.072, 0.165);
const WATER_OPACITY:       f32 = 0.30;
const FRESNEL_R0:          f32 = 0.020;
// Reflected terrain gets a reflectance floor and a saturation boost so it
// stays readable even when looking steeply down at water.
const SSR_MIN_REFLECTANCE: f32 = 0.42;
const SSR_SATURATION:      f32 = 1.45;
const SSR_BRIGHTNESS:      f32 = 1.18;
// Reflection rays are traced for water within this distance of the camera
// and up to this length; further water reflects only the sky.
const WATER_LEVEL_OFFSET:  f32 = 0.15;


struct Uniforms {
    view_proj:      mat4x4<f32>,
    inv_view_proj:  mat4x4<f32>,
    camera_pos:     vec3<f32>,
    time:           f32,
    sun_position:   vec3<f32>,
    is_underwater:  f32,
    screen_size:    vec2<f32>,
    water_level:    f32,
    water_quality:  f32,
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
    reflection_distance: f32,
    render_radius:  f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(8) var scene_color: texture_2d<f32>;
@group(0) @binding(10) var scene_sampler: sampler;
@group(0) @binding(1) var texture_atlas: texture_2d_array<f32>;
@group(0) @binding(2) var texture_sampler: sampler;
/// Full-resolution single-sample scene depth (level 0 is all that is used).
@group(0) @binding(13) var ssr_hiz: texture_2d<f32>;

// ── Voxel reflections ─────────────────────────────────────────────────────── //
// The sun-shadow occupancy grid (src/render/shadow_grid.rs) is shared with the
// terrain shader. A ray reflected off water always climbs, and it is traced
// with the same two-level brick DDA as sun shadows (`trace_sun_steps` in
// terrain.wgsl): one cell word per 4×4×4 brick (empty: leap, full: hit at the
// brick entry), and an incremental column walk inside partly filled bricks.
// Unlike a shadow ray it needs the *first* hit: its distance, the face it
// entered through and what the column looks like there. On leaving the near
// window the ray continues through the full-range far height field below.
struct ShadowGrid {
    params: vec4<f32>,
    slots: array<vec4<i32>, 256>,
};
@group(0) @binding(14) var<storage, read> shadow_bits: array<u32>;
@group(0) @binding(15) var<storage, read> shadow_grid: ShadowGrid;

/// Coarse continuation over the whole render distance. Its direct toroidal
/// indexing and chunk/tile height leaps keep far rays cheap; no sparse-list
/// lookup or CPU sorting is involved.
struct FarGrid {
    /// x: highest caster, y: water reflections enabled, z: sun shadows enabled.
    params: vec4<f32>,
    slots: array<vec4<i32>, 4096>,
    heights: array<u32>,
};
@group(0) @binding(16) var<storage, read> far_grid: FarGrid;
/// Per far block column: top layer in bits 0..8, wall layer in bits 8..16.
@group(0) @binding(17) var<storage, read> far_materials: array<u32>;

const FAR_GRID_CHUNKS: i32 = 64;
const FAR_SLOT_WORDS: u32 = 80u;
const FAR_MAX_STEPS: i32 = 384;
const GRID_SLOT_WORDS: u32 = 2320u;
const GRID_BIT_WORDS: u32 = 2048u;
const GRID_COLUMN_WORDS: u32 = 8u;
const GRID_MAX_ITERATIONS: i32 = 128;
const GRID_STEP_EPSILON: f32 = 1e-3;
const SDF_DIM: i32 = 64;
const SDF_OFFSET: u32 = 593920u;
const SDF_HEADER_WORDS: u32 = 4u;
const SDF_DISTANCE_OFFSET: u32 = SDF_OFFSET + SDF_HEADER_WORDS;
const SDF_EMPTY_FLAG: u32 = 0x80000000u;
const SDF_FULL_FLAG: u32 = 0x40000000u;

struct ReflectionHit {
    found: bool,
    /// Ray parameter of the hit (blocks along the ray).
    t: f32,
    /// Normal of the face that was hit.
    normal: vec3<f32>,
    /// Atlas layer showing what was hit.
    layer: u32,
    /// Deep below its column's top (a cave): no sky or sun light there.
    underground: bool,
};

/// A hit at least this far below its column's top is in a cave (mirrors
/// `CAVE_DEPTH` in shadow_grid.rs).
const CAVE_DEPTH: u32 = 8u;

/// Cell word of a brick (see voxel_sdf.wgsl), or 0 where no field exists.
fn grid_cell(brick: vec3<i32>, sdf_valid: bool, sdf_origin: vec2<i32>) -> u32 {
    if !sdf_valid {
        return 0u;
    }
    let local = brick.xz - sdf_origin;
    if brick.y < 0 || brick.y >= SDF_DIM || any(local < vec2<i32>(0)) || any(local >= vec2<i32>(SDF_DIM)) {
        return 0u;
    }
    return shadow_bits[SDF_DISTANCE_OFFSET + u32(local.x) + 64u * (u32(local.y) + 64u * u32(brick.y))];
}

/// Ray parameter where the ray leaves the cube of bricks within Chebyshev
/// distance `radius` of `brick` (x), and the normal of the face it enters
/// next (yzw).
fn grid_sdf_box_exit(origin: vec3<f32>, inv_dir: vec3<f32>, positive: vec3<bool>, moving: vec3<bool>,
                     brick: vec3<i32>, radius: i32) -> vec4<f32> {
    let radius_f = f32(radius);
    let lower = (vec3<f32>(brick) - vec3<f32>(radius_f)) * 4.0;
    let upper = (vec3<f32>(brick) + vec3<f32>(radius_f + 1.0)) * 4.0;
    let bound = select(lower, upper, positive);
    let hit = (bound - origin) * inv_dir;
    var exit_t = 1e30;
    var normal = vec3<f32>(0.0);
    if moving.x && hit.x < exit_t {
        exit_t = hit.x;
        normal = vec3<f32>(select(1.0, -1.0, positive.x), 0.0, 0.0);
    }
    if moving.y && hit.y < exit_t {
        exit_t = hit.y;
        normal = vec3<f32>(0.0, select(1.0, -1.0, positive.y), 0.0);
    }
    if moving.z && hit.z < exit_t {
        exit_t = hit.z;
        normal = vec3<f32>(0.0, 0.0, select(1.0, -1.0, positive.z));
    }
    return vec4<f32>(exit_t, normal);
}

/// What a ray sees when it hits cell `hit_y` of a column: the top texture
/// near the column's top, the wall texture further down and the cave
/// ceiling texture deep underground (see `column_bits` in shadow_grid.rs).
fn grid_hit_layer(slot_base: u32, column_id: u32, hit_y: u32) -> u32 {
    let word = shadow_bits[slot_base + GRID_BIT_WORDS + column_id];
    let height = word & 0x1ffu;
    if hit_y + 2u >= height {
        return (word >> 16u) & 0xffu;
    }
    if hit_y + CAVE_DEPTH >= height {
        return (word >> 24u) & 0xffu;
    }
    return (word >> 9u) & 0x7fu;
}

/// `true` when cell `hit_y` of a column lies in a cave below its top.
fn grid_hit_underground(slot_base: u32, column_id: u32, hit_y: u32) -> bool {
    let height = shadow_bits[slot_base + GRID_BIT_WORDS + column_id] & 0x1ffu;
    return hit_y + CAVE_DEPTH < height;
}

/// Traces a climbing ray through the voxel grid to its first hit: the same
/// incremental 3-D brick DDA as sun shadows (`trace_sun_near` in
/// terrain.wgsl), keeping track of the face each brick and column is
/// entered through.
fn trace_reflection_near(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> ReflectionHit {
    var result: ReflectionHit;
    result.found = false;
    result.t = 0.0;
    result.underground = false;
    // `params.w`: the grid is being streamed for reflections.
    if shadow_grid.params.w < 0.5 || dir.y <= 0.0 {
        return result;
    }
    let positive = dir > vec3<f32>(0.0);
    let moving = abs(dir) > vec3<f32>(1e-5);
    let inv_dir = 1.0 / select(vec3<f32>(1.0), dir, moving);
    // Brick DDA: t to cross one brick per axis, the step direction, and the
    // normal of the face a step enters through.
    let brick_delta = select(vec3<f32>(1e30), abs(inv_dir) * 4.0, moving);
    let brick_step = select(vec3<i32>(-1), vec3<i32>(1), positive);
    let step_normal = -vec3<f32>(brick_step);
    let brick_offset = select(vec3<i32>(0), vec3<i32>(1), positive);
    // Column DDA inside a brick.
    let column_delta = select(vec2<f32>(1e30), abs(inv_dir.xz), moving.xz);
    let column_offset = select(vec2<f32>(0.0), vec2<f32>(1.0), positive.xz);
    let top = shadow_grid.params.z;
    let sdf_valid = shadow_bits[SDF_OFFSET + 2u] != 0u;
    let sdf_origin = vec2<i32>(bitcast<i32>(shadow_bits[SDF_OFFSET]), bitcast<i32>(shadow_bits[SDF_OFFSET + 1u]));

    var t = 0.0;
    var brick = vec3<i32>(floor(origin / 4.0));
    var t_brick = select(vec3<f32>(1e30), (vec3<f32>(brick + brick_offset) * 4.0 - origin) * inv_dir, moving);
    // Face the ray entered the current brick through (the water surface
    // below the origin at the start).
    var entry_normal = vec3<f32>(0.0, -1.0, 0.0);
    var slot_index = -1;
    var slot_valid = false;
    for (var i = 0; i < GRID_MAX_ITERATIONS; i++) {
        let y = origin.y + dir.y * t;
        if y >= top || t > max_t {
            result.t = t;
            return result;
        }
        let chunk = brick.xz >> vec2<u32>(2u);
        let index = (chunk.x & 15) + (chunk.y & 15) * 16;
        if index != slot_index {
            slot_index = index;
            let slot = shadow_grid.slots[index];
            slot_valid = slot.x == chunk.x && slot.y == chunk.y;
        }
        if !slot_valid {
            result.t = t;
            return result;
        }
        let slot_base = u32(index) * GRID_SLOT_WORDS;
        let cell = grid_cell(brick, sdf_valid, sdf_origin);
        if (cell & SDF_EMPTY_FLAG) != 0u {
            let exit = grid_sdf_box_exit(origin, inv_dir, positive, moving, brick, i32(cell & 0xffffu) - 1);
            t = max(t, exit.x);
            entry_normal = exit.yzw;
            // Re-seed the DDA in the brick past the leap.
            brick = vec3<i32>(floor((origin + dir * (t + GRID_STEP_EPSILON)) / 4.0));
            t_brick = select(vec3<f32>(1e30), (vec3<f32>(brick + brick_offset) * 4.0 - origin) * inv_dir, moving);
            continue;
        }
        let entry_point = origin + dir * (t + GRID_STEP_EPSILON);
        if (cell & SDF_FULL_FLAG) != 0u {
            // Every cell is filled: the hit is where the ray entered.
            let local = vec2<i32>(floor(entry_point.xz)) & vec2<i32>(15);
            result.found = true;
            result.t = t;
            result.normal = entry_normal;
            let hit_y = u32(max(floor(entry_point.y), 0.0));
            result.layer = grid_hit_layer(slot_base, u32(local.y * 16 + local.x), hit_y);
            result.underground = grid_hit_underground(slot_base, u32(local.y * 16 + local.x), hit_y);
            return result;
        }

        // Partly filled brick. Entering above the highest occluder of its
        // 4×4 columns (one tile of the height pyramid), a climbing ray
        // crosses it without a hit; otherwise walk its columns, lowest
        // filled cell first.
        let brick_exit = min(min(t_brick.x, t_brick.y), t_brick.z);
        let tile = u32((brick.z & 3) * 4 + (brick.x & 3));
        if y < f32(shadow_bits[slot_base + GRID_BIT_WORDS + 256u + tile]) {
            let bits_base = slot_base + (u32(max(brick.y, 0)) >> 3u);
            let brick_bottom = brick.y * 4;
            let brick_min = brick.xz * 4;
            var column = clamp(vec2<i32>(floor(entry_point.xz)), brick_min, brick_min + vec2<i32>(3));
            var t_column = select(
                vec2<f32>(1e30),
                (vec2<f32>(column) + column_offset - origin.xz) * inv_dir.xz,
                moving.xz,
            );
            var t_in = t;
            var column_normal = entry_normal;
            for (var j = 0; j < 8; j++) {
                let t_out = min(min(t_column.x, t_column.y), brick_exit);
                let y0 = max(max(i32(floor(origin.y + dir.y * t_in)), brick_bottom), 0);
                let y1 = min(i32(floor(origin.y + dir.y * (t_out - 1e-4))), brick_bottom + 3);
                if y1 >= y0 {
                    let local = column & vec2<i32>(15);
                    let column_id = u32(local.y * 16 + local.x);
                    let mask = ((1u << u32(y1 - y0 + 1)) - 1u) << (u32(y0) & 31u);
                    let bits = shadow_bits[bits_base + column_id * GRID_COLUMN_WORDS] & mask;
                    if bits != 0u {
                        let hit_y = (u32(y0) & ~31u) + firstTrailingBit(bits);
                        result.found = true;
                        if hit_y == u32(y0) && abs(column_normal.y) < 0.5 {
                            // Entered the cell through a side face.
                            result.t = t_in;
                            result.normal = column_normal;
                        } else {
                            // Rose into the cell through its bottom face.
                            result.t = (f32(hit_y) - origin.y) * inv_dir.y;
                            result.normal = vec3<f32>(0.0, -1.0, 0.0);
                        }
                        result.layer = grid_hit_layer(slot_base, column_id, hit_y);
                        result.underground = grid_hit_underground(slot_base, column_id, hit_y);
                        return result;
                    }
                }
                if t_out >= brick_exit {
                    break;
                }
                t_in = t_out;
                if t_column.x <= t_column.y {
                    t_column.x += column_delta.x;
                    column.x += brick_step.x;
                    column_normal = vec3<f32>(step_normal.x, 0.0, 0.0);
                } else {
                    t_column.y += column_delta.y;
                    column.y += brick_step.z;
                    column_normal = vec3<f32>(0.0, 0.0, step_normal.z);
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
        entry_normal = select(vec3<f32>(0.0), step_normal, axis);
    }
    result.t = t;
    return result;
}

/// Exit of a square in the far 2-D DDA: ray parameter and entered side (x,z).
fn far_square_exit(
    cell: vec2<i32>,
    size: f32,
    origin: vec2<f32>,
    inv_dir: vec2<f32>,
    step: vec2<i32>,
    offset: vec2<i32>,
    moving: vec2<bool>,
) -> vec3<f32> {
    let exits = select(
        vec2<f32>(1e30),
        (vec2<f32>(cell + offset) * size - origin) * inv_dir,
        moving,
    );
    if exits.x <= exits.y {
        return vec3<f32>(exits.x, -f32(step.x), 0.0);
    }
    return vec3<f32>(exits.y, 0.0, -f32(step.y));
}

/// First hit in the far height field. Each column is a solid prism up to its
/// highest caster. Above a tile/chunk top the ray crosses it in one leap.
fn trace_reflection_far(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> ReflectionHit {
    var result: ReflectionHit;
    result.found = false;
    result.t = max_t;
    result.normal = vec3<f32>(0.0, -1.0, 0.0);
    result.layer = 0u;
    result.underground = false;
    if far_grid.params.y < 0.5 {
        return result;
    }
    let top = far_grid.params.x;
    let positive = dir.xz > vec2<f32>(0.0);
    let moving = abs(dir.xz) > vec2<f32>(1e-5);
    let inv_dir = 1.0 / select(vec2<f32>(1.0), dir.xz, moving);
    let step = select(vec2<i32>(-1), vec2<i32>(1), positive);
    let column_delta = select(vec2<f32>(1e30), abs(inv_dir), moving);
    let offset = select(vec2<i32>(0), vec2<i32>(1), positive);

    var t = 0.0;
    var column = vec2<i32>(floor(origin.xz));
    var t_column = select(
        vec2<f32>(1e30),
        (vec2<f32>(column + offset) - origin.xz) * inv_dir,
        moving,
    );
    var column_normal = vec3<f32>(0.0, -1.0, 0.0);
    var slot_index = -1;
    var slot = vec4<i32>(0);
    var slot_valid = false;

    for (var i = 0; i < FAR_MAX_STEPS; i++) {
        let y = origin.y + dir.y * t;
        if y >= top || t > max_t {
            result.t = t;
            return result;
        }
        let chunk = column >> vec2<u32>(4u);
        let index = (chunk.x & (FAR_GRID_CHUNKS - 1)) + (chunk.y & (FAR_GRID_CHUNKS - 1)) * FAR_GRID_CHUNKS;
        if index != slot_index {
            slot_index = index;
            slot = far_grid.slots[index];
            slot_valid = slot.x == chunk.x && slot.y == chunk.y;
        }
        if !slot_valid {
            result.t = t;
            return result;
        }

        let base = u32(index) * FAR_SLOT_WORDS;
        let local = column & vec2<i32>(15);
        let packed = u32(local.y * 16 + local.x);
        var leap = vec3<f32>(-1.0, 0.0, 0.0);
        if y >= f32(slot.z) {
            leap = far_square_exit(chunk, 16.0, origin.xz, inv_dir, step, offset, moving);
        } else if y >= f32(far_grid.heights[base + u32((local.y >> 2) * 4 + (local.x >> 2))]) {
            leap = far_square_exit(column >> vec2<u32>(2u), 4.0, origin.xz, inv_dir, step, offset, moving);
        } else {
            let height = (far_grid.heights[base + 16u + (packed >> 2u)] >> ((packed & 3u) * 8u)) & 0xffu;
            if y < f32(height) {
                result.found = true;
                result.t = t;
                result.normal = column_normal;
                let material = far_materials[u32(index) * 256u + packed];
                let near_top = u32(max(floor(y), 0.0)) + 2u >= height;
                result.layer = select((material >> 8u) & 0xffu, material & 0xffu, near_top);
                return result;
            }
        }
        if leap.x >= 0.0 {
            t = max(t, leap.x);
            column_normal = vec3<f32>(leap.y, 0.0, leap.z);
            column = vec2<i32>(floor(origin.xz + dir.xz * (t + GRID_STEP_EPSILON)));
            t_column = select(
                vec2<f32>(1e30),
                (vec2<f32>(column + offset) - origin.xz) * inv_dir,
                moving,
            );
            continue;
        }

        if t_column.x <= t_column.y {
            t = t_column.x;
            t_column.x += column_delta.x;
            column.x += step.x;
            column_normal = vec3<f32>(-f32(step.x), 0.0, 0.0);
        } else {
            t = t_column.y;
            t_column.y += column_delta.y;
            column.y += step.y;
            column_normal = vec3<f32>(0.0, 0.0, -f32(step.y));
        }
    }
    result.t = t;
    return result;
}

/// Exact near voxels first, then the coarse full-range height field from the
/// precise handoff distance. Short rays retain the old, fast path.
fn trace_reflection(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> ReflectionHit {
    var hit = trace_reflection_grids(origin, dir, max_t);
    // The grids hold every loaded chunk (generation reaches past the render
    // distance), but only the square of `render_radius` chunks is drawn: a
    // hit beyond it would reflect terrain that is not on screen. Rays start
    // inside the square, so one that left it never comes back: it sees sky.
    if hit.found && !column_rendered(origin + dir * hit.t - hit.normal * 0.01) {
        hit.found = false;
    }
    return hit;
}

/// Whether the block column at `pos` is within the drawn (2r+1)² chunk square
/// (`collect_visible_columns` in render.rs).
fn column_rendered(pos: vec3<f32>) -> bool {
    let camera_chunk = vec2<i32>(floor(uniforms.camera_pos.xz / 16.0));
    let d = vec2<i32>(floor(pos.xz / 16.0)) - camera_chunk;
    let r = i32(uniforms.render_radius);
    return max(abs(d.x), abs(d.y)) <= r;
}

fn trace_reflection_grids(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> ReflectionHit {
    let near = trace_reflection_near(origin, dir, max_t);
    if near.found || near.t >= max_t || dir.y <= 0.0 {
        return near;
    }
    let handoff = near.t + GRID_STEP_EPSILON;
    if handoff >= max_t {
        return near;
    }
    var far = trace_reflection_far(origin + dir * handoff, dir, max_t - handoff);
    far.t += handoff;
    return far;
}

// ── Shading of reflected hits ─────────────────────────────────────────────── //
// Every hit is shaded from its own texture and light (a ray traced
// reflection, as `hit_radiance` in terrain.wgsl), so reflections do not end
// at the screen edge. Where the hit is also visible on screen the lit scene
// is blended in (it has the GI, block light and detail a trace lacks),
// fading out towards the screen edges and wherever the screen shows
// something else in front of the hit.

const EMISSIVE_LAYER_OFFSET: u32 = 128u;
const TANGENT_U = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, -1.0),
    vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
);
const TANGENT_V = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
);
/// Screen-space share fades out over this fraction of the screen at its edges.
const SCREEN_EDGE_FADE: f32 = 0.12;
/// Sun shadow ray length from a reflected hit.
const HIT_SHADOW_DISTANCE: f32 = 64.0;

fn hit_face_index(normal: vec3<f32>) -> u32 {
    if normal.x < -0.5 { return 0u; }
    if normal.x > 0.5 { return 1u; }
    if normal.y < -0.5 { return 2u; }
    if normal.y > 0.5 { return 3u; }
    if normal.z < -0.5 { return 4u; }
    return 5u;
}

/// Face UV of a hit with the terrain's per-block tile rotation (mirrors
/// `hit_texture_uv` in terrain.wgsl).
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

/// Sky and ground ambient of a surface (mirrors `fast_global_illumination`
/// in terrain.wgsl).
fn hit_ambient(normal: vec3<f32>, sun_dir: vec3<f32>, day_factor: f32, twilight_factor: f32, sky_exposure: f32) -> vec3<f32> {
    let face_sky_visibility = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let cave_ambient = mix(0.06, 1.0, sky_exposure);
    let ground_visibility = clamp(0.5 - normal.y * 0.5, 0.0, 1.0);
    let side_visibility = 1.0 - abs(normal.y);
    let sky_color = mix(
        mix(vec3<f32>(0.030, 0.030, 0.034), vec3<f32>(0.50, 0.62, 0.78), day_factor),
        vec3<f32>(0.96, 0.48, 0.24),
        twilight_factor * 0.45,
    );
    let ground_color = mix(vec3<f32>(0.020, 0.018, 0.020), vec3<f32>(0.26, 0.24, 0.19), day_factor)
        + vec3<f32>(0.08, 0.13, 0.06) * day_factor;
    let sky_energy = mix(0.035, 0.27, day_factor) + twilight_factor * 0.08;
    let ground_energy = mix(0.010, 0.070, day_factor) + twilight_factor * 0.020;
    let sky_light = sky_color * sky_energy * (0.35 + 0.65 * face_sky_visibility) * cave_ambient;
    let ground_light = ground_color * ground_energy * (ground_visibility + side_visibility * 0.35)
        * mix(0.35, 1.0, sky_exposure);
    let bounce_dir = normalize(vec3<f32>(-sun_dir.x, 0.32, -sun_dir.z));
    let wrap_bounce = pow(clamp(dot(normal, bounce_dir) * 0.5 + 0.5, 0.0, 1.0), 2.0);
    let sun_bounce = vec3<f32>(1.0, 0.78, 0.48) * wrap_bounce * side_visibility * day_factor
        * sky_exposure * 0.045;
    let ambient = sky_light + ground_light + sun_bounce;
    let ambient_luma = dot(ambient, vec3<f32>(0.299, 0.587, 0.114));
    let night_neutralize = (1.0 - day_factor) * (1.0 - twilight_factor) * 0.72;
    return mix(ambient, vec3<f32>(ambient_luma), vec3<f32>(night_neutralize));
}

/// A reflected hit lit from its own texture: sun with a shadow ray through
/// the voxel grid, sky/ground ambient (dark in caves) and emission.
fn traced_hit_color(hit: ReflectionHit, pos: vec3<f32>, path_length: f32, sun_dir: vec3<f32>) -> vec3<f32> {
    let day_factor = clamp(sun_dir.y, 0.0, 1.0);
    let twilight = smoothstep(-0.1, 0.15, sun_dir.y) * smoothstep(0.4, 0.0, sun_dir.y);
    let uv = hit_texture_uv(pos, hit.normal, hit.layer);
    let tile_size = f32(textureDimensions(texture_atlas, 0).x);
    // Mip from the whole path (camera → water → hit), as a mirror image
    // that far away covers few pixels.
    let lod = clamp(log2(max(path_length * tile_size * 2.0 / max(uniforms.screen_size.y, 1.0), 1.0)), 0.0, log2(tile_size));
    let albedo = textureSampleLevel(texture_atlas, texture_sampler, uv, i32(hit.layer), lod).rgb;
    var sun = 0.0;
    let n_dot_l = dot(hit.normal, sun_dir);
    if n_dot_l > 0.0 && day_factor > 0.0 && !hit.underground {
        let shadow = trace_reflection_near(pos + hit.normal * 0.02, sun_dir, HIT_SHADOW_DISTANCE);
        sun = select(n_dot_l, 0.0, shadow.found);
    }
    let sky_exposure = select(0.75, 0.0, hit.underground);
    let ambient = hit_ambient(hit.normal, sun_dir, day_factor, twilight, sky_exposure);
    let sun_color = mix(vec3<f32>(1.0, 0.78, 0.52), vec3<f32>(1.0, 0.96, 0.86), day_factor);
    let lit = sun_color * (sun * 0.62 * day_factor) + ambient;
    let emission = textureSampleLevel(texture_atlas, texture_sampler, uv,
        i32(hit.layer + EMISSIVE_LAYER_OFFSET), lod);
    return albedo * lit + emission.rgb * emission.a * 2.2;
}

/// Share of the on-screen scene usable for a hit at `pos` (0 when it is off
/// screen, hidden behind something else or at the screen edge), and its
/// screen position.
fn screen_hit_weight(pos: vec3<f32>) -> vec3<f32> {
    let clip = uniforms.view_proj * vec4<f32>(pos, 1.0);
    if clip.w <= 0.1 {
        return vec3<f32>(0.0);
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let edge_weight = smoothstep(0.0, SCREEN_EDGE_FADE, edge);
    if edge_weight <= 0.0 {
        return vec3<f32>(0.0);
    }
    let size = vec2<i32>(uniforms.screen_size);
    let pixel = clamp(vec2<i32>(uv * uniforms.screen_size), vec2<i32>(0), size - vec2<i32>(1));
    let hit_distance = length(pos - uniforms.camera_pos);
    let tolerance = 1.0 + hit_distance * 0.03;
    // Share of a 3×3 neighbourhood that shows the hit's surface: isolated
    // matches (thin strips, points) fade out instead of flickering.
    var support = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let neighbor = clamp(pixel + vec2<i32>(x, y), vec2<i32>(0), size - vec2<i32>(1));
            let neighbor_depth = textureLoad(ssr_hiz, neighbor, 0).r;
            let offset = vec2<f32>(f32(x), f32(-y));
            let neighbor_h = uniforms.inv_view_proj * vec4<f32>(ndc.xy + offset * (2.0 / uniforms.screen_size), neighbor_depth, 1.0);
            let neighbor_distance = length(neighbor_h.xyz / neighbor_h.w - uniforms.camera_pos);
            if neighbor_depth < 0.9999 && abs(neighbor_distance - hit_distance) < tolerance {
                support += 1.0;
            }
        }
    }
    return vec3<f32>(edge_weight * smoothstep(4.0, 8.0, support), uv);
}

/// Colour of a reflected hit: the traced shading, with the lit scene blended
/// in where the hit is visible on screen.
fn reflection_hit_color(hit: ReflectionHit, origin: vec3<f32>, dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let pos = origin + dir * hit.t;
    let screen = screen_hit_weight(pos);
    var screen_color = vec3<f32>(0.0);
    if screen.x > 0.0 {
        screen_color = textureSampleLevel(scene_color, scene_sampler, screen.yz, 0.0).rgb;
        if screen.x >= 0.999 {
            return screen_color;
        }
    }
    let path_length = length(origin - uniforms.camera_pos) + hit.t;
    return mix(traced_hit_color(hit, pos, path_length, sun_dir), screen_color, screen.x);
}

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

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos:   vec3<f32>,
    @location(1) normal: vec3<f32>,
    /// Water depth below the surface in blocks (0 at the shore, 15 = deep).
    @location(2) water_depth: f32,
    /// 1 for the top surface, 0 for side faces.
    @location(3) @interpolate(flat) is_surface: u32,
    /// Quad material: an atlas layer for water, `GLASS_MATERIAL_BASE` + the
    /// palette index for glass (see `BlockType::glass_material`).
    @location(4) @interpolate(flat) material: u32,
    /// Position on the face in blocks (glass frame pattern).
    @location(5) glass_uv: vec2<f32>,
};

const GLASS_MATERIAL_BASE: u32 = 128u;
/// Colour of each glass palette entry (mirrors `GLASS_TINTS` in
/// src/core/block.rs; entry 0 is clear glass).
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

// ── Static water ──────────────────────────────────────────────────────────── //
// Per-block absorption of light travelling through water (red is lost
// first, so shallows look turquoise and depths blue).
const ABSORPTION = vec3<f32>(0.26, 0.075, 0.050);
const DEEP_SCATTER = vec3<f32>(0.010, 0.070, 0.115);
const PI: f32 = 3.14159265;

/// GGX normal distribution for the sun highlight.
fn ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a2 = roughness * roughness * roughness * roughness;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn face_normal(index: u32) -> vec3<f32> {
    let normals = array<vec3<f32>, 6>(
        vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0)
    );
    return normals[index % 6u];
}

@vertex
fn vs_water(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) subchunk_id: u32) -> VertexOutput {
    var out: VertexOutput;
    let quad = quads[vertex_id / 6u];
    let corner_id = vertex_id % 6u;
    let diagonal = (quad.origin_and_face >> 30u) & 0x1u;
    let regular = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u)[corner_id];
    let alternate = array<u32, 6>(0u, 1u, 3u, 1u, 2u, 3u)[corner_id];
    let corner = select(regular, alternate, diagonal == 1u);
    let normal_index = (quad.origin_and_face >> 18u) & 0x7u;
    let width = f32(quad.size_material_ao & 0x3fu) * 0.5;
    let height = f32((quad.size_material_ao >> 6u) & 0x3fu) * 0.5;
    let local_origin = vec3<f32>(f32(quad.origin_and_face & 0x3fu), f32((quad.origin_and_face >> 6u) & 0x3fu), f32((quad.origin_and_face >> 12u) & 0x3fu)) * 0.5;
    let edge_u = array<vec3<f32>, 6>(vec3(0.,0.,1.), vec3(0.,0.,-1.), vec3(0.,0.,-1.), vec3(0.,0.,1.), vec3(-1.,0.,0.), vec3(1.,0.,0.))[normal_index];
    let edge_v = array<vec3<f32>, 6>(vec3(0.,1.,0.), vec3(0.,1.,0.), vec3(1.,0.,0.), vec3(1.,0.,0.), vec3(0.,1.,0.), vec3(0.,1.,0.))[normal_index];
    let corner_uv = array<vec2<f32>, 4>(vec2(0.,0.), vec2(1.,0.), vec2(1.,1.), vec2(0.,1.))[corner];
    var pos = subchunks[subchunk_id].aabb_min.xyz + local_origin + edge_u * (corner_uv.x * width) + edge_v * (corner_uv.y * height);

    var normal = face_normal(normal_index);

    // Water: depth below the surface; glass: sky light (same 4-bit slot).
    let depth = f32((quad.light >> (corner * 4u)) & 0xfu);
    let material = (quad.size_material_ao >> 12u) & 0xffu;
    let is_glass = material >= GLASS_MATERIAL_BASE;
    // Flowing water: how far this corner's surface sits below the block top,
    // in sixteenths (block-light slot; 0 = still water / not a top corner).
    let drop = select(f32((quad.light >> (16u + corner * 4u)) & 0xfu) / 16.0, 0.0, is_glass);
    if normal_index != 3u && drop > 0.0 {
        // Top edge of a side face follows the sloped surface.
        pos.y -= max(WATER_LEVEL_OFFSET, drop);
    }
    if normal_index == 3u && !is_glass {
        pos.y -= max(WATER_LEVEL_OFFSET, drop);
    }

    out.clip_position = uniforms.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos;
    out.normal = normal;
    out.water_depth = depth;
    out.is_surface = select(0u, 1u, normal_index == 3u);
    out.material = material;
    out.glass_uv = corner_uv * vec2<f32>(width, height);
    return out;
}

fn schlick_fresnel(cos_theta: f32) -> f32 {
    let x = 1.0 - cos_theta;
    let x2 = x * x;
    return FRESNEL_R0 + (1.0 - FRESNEL_R0) * x2 * x2 * x;
}

fn pow8(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    return x4 * x4;
}

fn sky_reflection_color(view_dir: vec3<f32>, sun_dir: vec3<f32>, moon_intensity: f32) -> vec3<f32> {
    let day = smoothstep(-0.10, 0.20, sun_dir.y);
    let night = 1.0 - day;
    var sky = sky_base(view_dir, sun_dir, uniforms.rain_factor);

    let sun_glow = max(dot(view_dir, sun_dir), 0.0);
    sky += vec3<f32>(1.0, 0.58, 0.24) * pow8(sun_glow) * day * 0.20;
    sky += vec3<f32>(0.18, 0.23, 0.36) * moon_intensity * night;

    return sky;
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

// Fog colour: the sky right at the horizon in the view's azimuth
// (`sky_base` with the elevation flattened), so fogged terrain and the sky
// meet without a seam.
fn horizon_color(view_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    return sky_base(vec3<f32>(view_dir.x, 0.0, view_dir.z), sun_dir, uniforms.rain_factor);
}

fn aerial_perspective(color: vec3<f32>, world_pos: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    if uniforms.fog_far <= 0.0 {
        return color;
    }
    let to_frag = world_pos - uniforms.camera_pos;
    let dist = length(to_frag.xz);
    let fog_far = max(uniforms.fog_far, 64.0);
    let aerial = (1.0 - exp(-dist / (fog_far * 1.6))) * 0.55;
    let edge = smoothstep(fog_far * 0.55, fog_far * 0.96, dist);
    let amount = max(aerial, edge) * mix(0.25, 1.0, clamp(uniforms.sky_visibility, 0.0, 1.0));
    return mix(color, horizon_color(to_frag / max(length(to_frag), 1e-3), sun_dir), amount);
}

fn realistic_water(in: VertexOutput) -> vec4<f32> {
    let to_camera = uniforms.camera_pos - in.world_pos;
    let dist = max(length(to_camera), 0.001);
    let view_dir = to_camera / dist;
    let sun_dir = normalize(uniforms.sun_position);
    let day = smoothstep(-0.08, 0.24, sun_dir.y);
    let depth = max(in.water_depth, 0.0);
    let normal = normalize(in.normal);

    let n_dot_v = clamp(dot(normal, view_dir), 0.0, 1.0);
    let fresnel = schlick_fresnel(n_dot_v);

    // Refraction: the scene behind, bent by the surface and dimmed by the
    // water it shines through (longer path at grazing angles).
    let uv = clamp(in.clip_position.xy / uniforms.screen_size, vec2<f32>(0.0), vec2<f32>(1.0));
    let bend = vec2<f32>(normal.x, -normal.z) * 0.055 * smoothstep(0.0, 3.0, depth) / (1.0 + dist * 0.04);
    let behind = textureSampleLevel(
        scene_color,
        scene_sampler,
        clamp(uv + bend, vec2<f32>(0.0), vec2<f32>(1.0)),
        0.0,
    ).rgb;
    let path = depth / max(view_dir.y, 0.3);
    let transmittance = exp(-ABSORPTION * path);
    let light_level = mix(0.18, 1.0, day) + uniforms.moon_intensity * 0.12;
    let inscatter = DEEP_SCATTER * light_level;
    var refracted = behind * transmittance + inscatter * (vec3<f32>(1.0) - transmittance);

    // Reflection of the sky.
    let refl_dir = normalize(reflect(-view_dir, normal));
    let sky = sky_reflection_color(refl_dir, sun_dir, uniforms.moon_intensity)
        * mix(0.35, 1.0, clamp(uniforms.sky_visibility, 0.0, 1.0));
    // Reflected terrain: a voxel ray march, only for water near the camera.
    var ssr = vec4<f32>(0.0);
    if dist < uniforms.reflection_distance {
        let reflection_ray_length = uniforms.reflection_distance;
        let origin = in.world_pos + normal * 0.04;
        let hit = trace_reflection(origin, refl_dir, reflection_ray_length);
        if hit.found {
            let fade = (1.0 - smoothstep(reflection_ray_length * 0.8, reflection_ray_length, hit.t))
                * (1.0 - smoothstep(uniforms.reflection_distance * 0.8, uniforms.reflection_distance, dist));
            ssr = vec4<f32>(reflection_hit_color(hit, origin, refl_dir, sun_dir), fade);
        }
    }
    let ssr_luma = dot(ssr.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let ssr_color = max(mix(vec3<f32>(ssr_luma), ssr.rgb, SSR_SATURATION), vec3<f32>(0.0)) * SSR_BRIGHTNESS;
    let reflected = mix(sky, ssr_color, ssr.a);
    let reflectance = mix(fresnel, max(fresnel, SSR_MIN_REFLECTANCE), ssr.a);
    var color = mix(refracted, reflected, reflectance);

    // A stable GGX highlight on the flat surface.
    if sun_dir.y > -0.05 {
        let half_dir = normalize(sun_dir + view_dir);
        let roughness = mix(0.07, 0.22, smoothstep(20.0, 220.0, dist));
        let n_dot_h = max(dot(normal, half_dir), 0.0);
        let n_dot_l = max(dot(normal, sun_dir), 0.0);
        let spec = ggx(n_dot_h, roughness) * schlick_fresnel(max(dot(half_dir, view_dir), 0.0)) * n_dot_l;
        let sun_color = mix(vec3<f32>(1.0, 0.62, 0.32), vec3<f32>(1.0, 0.95, 0.86), smoothstep(0.0, 0.35, sun_dir.y));
        color += sun_color * min(spec, 60.0) * 0.30 * day;
    }

    color = aerial_perspective(color, in.world_pos, sun_dir);
    // The refracted scene is composited here, so the result is opaque.
    return vec4<f32>(color, 1.0);
}

/// Translucent glass: a faint pane with a brighter frame on every block
/// face. Stained glass is tinted and more opaque; the sunlight it lets
/// through is coloured in terrain.wgsl (`sun_glass_tint`).
fn glass_shade(in: VertexOutput) -> vec4<f32> {
    let palette = min(in.material - GLASS_MATERIAL_BASE, 7u);
    let stained = palette > 0u;
    let tint = GLASS_TINTS[palette];
    let sun_dir = normalize(uniforms.sun_position);
    let day = smoothstep(-0.08, 0.24, sun_dir.y);
    let sky = clamp(in.water_depth / 15.0, 0.0, 1.0);
    let light = (mix(0.20, 1.0, day) + uniforms.moon_intensity * 0.10) * mix(0.45, 1.0, sky);

    let f = fract(in.glass_uv);
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    let frame = 1.0 - smoothstep(0.045, 0.085, edge);
    // A soft diagonal glint across each pane.
    let glint = smoothstep(0.07, 0.0, abs(f.x + f.y - 0.62)) * (1.0 - frame);

    let pane = select(vec3<f32>(0.82, 0.92, 1.0), tint, stained);
    let frame_color = mix(pane, vec3<f32>(1.0), select(0.55, 0.30, stained));
    var color = mix(pane, frame_color, frame) + vec3<f32>(glint * 0.35);
    color *= light;
    color = aerial_perspective(color, in.world_pos, sun_dir);

    let pane_alpha = select(0.10, 0.46, stained);
    let alpha = clamp(mix(pane_alpha, 0.85, frame) + glint * 0.25, 0.0, 0.9);
    return vec4<f32>(color, alpha);
}

@fragment
fn fs_water(in: VertexOutput) -> @location(0) vec4<f32> {
    // Glass is drawn in a later pass (`fs_glass`) so water can write depth
    // without hiding panes in front of it.
    if in.material >= GLASS_MATERIAL_BASE {
        discard;
    }
    // The realistic path samples textures with implicit derivatives, so it
    // runs under a uniform condition only; side faces (rare) fall through.
    if uniforms.water_quality > 0.5 && uniforms.is_underwater < 0.5 {
        let realistic = realistic_water(in);
        if in.is_surface == 1u {
            return realistic;
        }
    }
    let to_camera = uniforms.camera_pos - in.world_pos;
    let dist = max(length(to_camera), 0.001);
    let view_dir = to_camera / dist;
    let normal = normalize(in.normal);
    let sun_dir = normalize(uniforms.sun_position);
    let day = smoothstep(-0.08, 0.24, sun_dir.y);

    let uv = clamp(in.clip_position.xy / uniforms.screen_size, vec2<f32>(0.0), vec2<f32>(1.0));
    let cos_theta = clamp(dot(view_dir, normal), 0.0, 1.0);
    let fresnel = schlick_fresnel(cos_theta);

    let dist_fade = clamp(1.0 - dist / 120.0, 0.0, 1.0);
    let distortion = vec2<f32>(normal.x, -normal.z) * (0.004 + 0.006 * fresnel) * dist_fade;
    let scene = textureSampleLevel(scene_color, scene_sampler, clamp(uv + distortion, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;

    let depth_tint = clamp(dist / 150.0, 0.0, 1.0);
    var water_color = mix(WATER_COLOR_SHALLOW, WATER_COLOR_DEEP, depth_tint);
    water_color *= mix(0.55, 1.0, day);
    water_color = mix(scene * water_color, water_color, 0.58);

    let refl_dir = normalize(reflect(-view_dir, normal));
    let sky = sky_reflection_color(refl_dir, sun_dir, uniforms.moon_intensity);
    let reflection_mix = clamp(0.055 + fresnel * 0.55, 0.0, 0.58);
    water_color = mix(water_color, sky, reflection_mix);

    if sun_dir.y > 0.0 {
        let glint_dir = max(dot(reflect(-sun_dir, normal), view_dir), 0.0);
        let glint = pow8(pow8(glint_dir)) * day * (0.055 + fresnel * 0.10);
        water_color += vec3<f32>(1.0, 0.92, 0.72) * glint;
    }

    water_color = aerial_perspective(water_color, in.world_pos, sun_dir);

    let alpha = clamp(WATER_OPACITY + fresnel * 0.26 + (1.0 - dist_fade) * 0.10, 0.18, 0.72);
    return vec4<f32>(water_color, alpha);
}

/// Glass-only pass: drawn after water so panes composite over the refracted
/// surface instead of fighting it for the same pixels.
@fragment
fn fs_glass(in: VertexOutput) -> @location(0) vec4<f32> {
    if in.material < GLASS_MATERIAL_BASE {
        discard;
    }
    return glass_shade(in);
}
