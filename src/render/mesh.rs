use crate::core::block::{
    BlockType, SHAPE_EPS, face_axis, face_is_boundary, neighbour_covers_face, own_face_is_covered,
};
use crate::core::vertex::{OutlineVertex, Vertex};

/// Adds a single quad (two triangles) to the vertex and index buffers.
///
/// The quad is defined by four corner positions in counter-clockwise order.
/// UV coordinates are assigned as unit square (0.0–1.0 on both axes).
///
/// # Arguments
/// * `vertices` - Mutable reference to the vertex buffer to append to.
/// * `indices` - Mutable reference to the index buffer to append to.
/// * `v0..v3` - World-space positions of the four corners.
/// * `normal` - Surface normal vector for all four vertices.
/// * `color` - RGB color applied to all four vertices.
/// * `tex_index` - Index into the texture array sampler.
/// * `_roughness` - Reserved for PBR roughness (currently unused).
/// * `_metallic` - Reserved for PBR metallic factor (currently unused).
pub fn add_quad(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    v3: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    tex_index: f32,
    _roughness: f32,
    _metallic: f32,
) {
    add_quad_with_ao(
        vertices, indices, v0, v1, v2, v3, normal, color, tex_index, _roughness, _metallic, [3; 4],
    );
}

/// Adds a single quad with explicit per-corner voxel ambient occlusion.
///
/// `ao` is ordered like the emitted vertices (`v0..v3`) and uses
/// `0 = darkest`, `3 = fully open`.
pub fn add_quad_with_ao(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    v3: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    tex_index: f32,
    _roughness: f32,
    _metallic: f32,
    ao: [u8; 4],
) {
    let n_idx = Vertex::pack_normal(normal);
    let base_idx = vertices.len() as u32;

    vertices.push(Vertex {
        position: v0,
        packed: Vertex::pack_with_ao(n_idx, color, tex_index as u8, 1, 1, 1, ao[0]),
    });
    vertices.push(Vertex {
        position: v1,
        packed: Vertex::pack_with_ao(n_idx, color, tex_index as u8, 2, 1, 1, ao[1]),
    });
    vertices.push(Vertex {
        position: v2,
        packed: Vertex::pack_with_ao(n_idx, color, tex_index as u8, 3, 1, 1, ao[2]),
    });
    vertices.push(Vertex {
        position: v3,
        packed: Vertex::pack_with_ao(n_idx, color, tex_index as u8, 0, 1, 1, ao[3]),
    });
    append_ao_quad_indices(indices, base_idx, ao);
}

/// Adds a greedy-meshed quad to the vertex and index buffers.
///
/// Similar to [`add_quad`], but UV coordinates are scaled by `width` and `height`
/// to support texture tiling across merged voxel faces produced by greedy meshing.
///
/// # Arguments
/// * `vertices` - Mutable reference to the vertex buffer to append to.
/// * `indices` - Mutable reference to the index buffer to append to.
/// * `v0..v3` - World-space positions of the four corners.
/// * `normal` - Surface normal vector for all four vertices.
/// * `color` - RGB color applied to all four vertices.
/// * `tex_index` - Index into the texture array sampler.
/// * `_roughness` - Reserved for PBR roughness (currently unused).
/// * `_metallic` - Reserved for PBR metallic factor (currently unused).
/// * `width` - Number of voxels this quad spans along the horizontal axis (U scale).
/// * `height` - Number of voxels this quad spans along the vertical axis (V scale).
pub fn add_greedy_quad(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    v3: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    tex_index: f32,
    _roughness: f32,
    _metallic: f32,
    width: f32,
    height: f32,
) {
    add_greedy_quad_with_ao(
        vertices, indices, v0, v1, v2, v3, normal, color, tex_index, _roughness, _metallic, width,
        height, [3; 4],
    );
}

/// Adds a greedy-meshed quad with explicit per-corner voxel ambient occlusion.
///
/// `ao` is ordered like the emitted vertices (`v0..v3`) and uses
/// `0 = darkest`, `3 = fully open`.
pub fn add_greedy_quad_with_ao(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    v3: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    tex_index: f32,
    _roughness: f32,
    _metallic: f32,
    width: f32,
    height: f32,
    ao: [u8; 4],
) {
    let n_idx = Vertex::pack_normal(normal);
    let base_idx = vertices.len() as u32;

    let w = width as u8;
    let h = height as u8;

    vertices.push(Vertex {
        position: v0,
        packed: Vertex::pack_with_ao(n_idx, color, tex_index as u8, 1, w, h, ao[0]),
    });
    vertices.push(Vertex {
        position: v1,
        packed: Vertex::pack_with_ao(n_idx, color, tex_index as u8, 2, w, h, ao[1]),
    });
    vertices.push(Vertex {
        position: v2,
        packed: Vertex::pack_with_ao(n_idx, color, tex_index as u8, 3, w, h, ao[2]),
    });
    vertices.push(Vertex {
        position: v3,
        packed: Vertex::pack_with_ao(n_idx, color, tex_index as u8, 0, w, h, ao[3]),
    });
    append_ao_quad_indices(indices, base_idx, ao);
}

/// Triangulates a quad along the diagonal that produces the smoothest AO
/// interpolation. A fixed diagonal creates a visible triangular seam whenever
/// the corner occlusion differs.
fn append_ao_quad_indices(indices: &mut Vec<u32>, base_idx: u32, ao: [u8; 4]) {
    if u16::from(ao[0]) + u16::from(ao[2]) > u16::from(ao[1]) + u16::from(ao[3]) {
        indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 3,
            base_idx + 1,
            base_idx + 2,
            base_idx + 3,
        ]);
    } else {
        indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 2,
            base_idx,
            base_idx + 2,
            base_idx + 3,
        ]);
    }
}

#[cfg(test)]
mod tests {
    use super::{append_ao_quad_indices, build_block_outline};
    use crate::core::block::BlockType;
    use crate::core::vertex::OutlineVertex;

    const AIR: [BlockType; 6] = [BlockType::Air; 6];

    /// Extracts `(start, end)` for every outline segment. Each segment is
    /// stored as four vertices `[a, a, b, b]`.
    fn segments(vertices: &[OutlineVertex]) -> Vec<([f32; 3], [f32; 3])> {
        vertices
            .chunks_exact(4)
            .map(|chunk| (chunk[0].position, chunk[2].position))
            .collect()
    }

    fn axis_range(vertices: &[OutlineVertex], axis: usize) -> (f32, f32) {
        vertices
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), vertex| {
                (lo.min(vertex.position[axis]), hi.max(vertex.position[axis]))
            })
    }

    #[test]
    fn ao_selects_the_alternate_diagonal_when_it_is_smoother() {
        let mut indices = Vec::new();
        append_ao_quad_indices(&mut indices, 10, [3, 0, 3, 0]);

        assert_eq!(indices, vec![10, 11, 13, 11, 12, 13]);
    }

    #[test]
    fn uniform_ao_keeps_the_default_diagonal() {
        let mut indices = Vec::new();
        append_ao_quad_indices(&mut indices, 0, [3; 4]);

        assert_eq!(indices, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn full_cube_outline_covers_the_whole_cell() {
        let (vertices, indices) = build_block_outline(0, 0, 0, BlockType::Stone, AIR);

        // Six faces, four edges each, four vertices per edge.
        assert_eq!(vertices.len(), 6 * 4 * 4);
        assert_eq!(indices.len(), 6 * 4 * 6);

        // Each face is nudged outwards by the outline pad.
        for axis in 0..3 {
            let (lo, hi) = axis_range(&vertices, axis);
            assert!((lo + 0.005).abs() < 1e-3, "axis {axis} starts at {lo}");
            assert!((hi - 1.005).abs() < 1e-3, "axis {axis} ends at {hi}");
        }
    }

    #[test]
    fn outline_is_placed_at_the_block_position() {
        let (vertices, _) = build_block_outline(67, 72, -6, BlockType::Stone, AIR);
        for (axis, origin) in [(0, 67.0), (1, 72.0), (2, -6.0)] {
            let (min, max) = axis_range(&vertices, axis);
            assert!((min - (origin - 0.005)).abs() < 1e-3, "axis {axis} min {min}");
            assert!((max - (origin + 1.005)).abs() < 1e-3, "axis {axis} max {max}");
        }
    }

    #[test]
    fn slab_outline_follows_the_half_cell_shape() {
        let (vertices, _) = build_block_outline(0, 0, 0, BlockType::WoodSlab, AIR);

        // A bottom slab is flat: nothing reaches the top of the cell.
        let (min_y, max_y) = axis_range(&vertices, 1);
        assert!(min_y >= -0.01, "slab outline dips to {min_y}");
        assert!((max_y - 0.505).abs() < 1e-3, "slab outline tops at {max_y}");

        // Horizontal extent is still the full block.
        for axis in [0, 2] {
            let (lo, hi) = axis_range(&vertices, axis);
            assert!((lo + 0.005).abs() < 1e-3);
            assert!((hi - 1.005).abs() < 1e-3);
        }

        let (vertices, _) = build_block_outline(0, 0, 0, BlockType::WoodVerticalSlabX, AIR);
        let (min_x, max_x) = axis_range(&vertices, 0);
        let (min_y, max_y) = axis_range(&vertices, 1);
        assert!((min_x + 0.005).abs() < 1e-3);
        assert!((max_x - 0.505).abs() < 1e-3);
        assert!((min_y + 0.005).abs() < 1e-3);
        assert!((max_y - 1.005).abs() < 1e-3);
    }

    #[test]
    fn outline_skips_faces_hidden_by_neighbours() {
        let (full, _) = build_block_outline(0, 0, 0, BlockType::WoodSlab, AIR);

        // A solid block below hides the slab's bottom face.
        let mut below = AIR;
        below[2] = BlockType::Stone;
        let (bottom_hidden, _) = build_block_outline(0, 0, 0, BlockType::WoodSlab, below);
        assert_eq!(full.len() - bottom_hidden.len(), 4 * 4);

        // Walled in on every side, only the exposed top face is outlined.
        let (boxed_in, _) =
            build_block_outline(0, 0, 0, BlockType::WoodSlab, [BlockType::Stone; 6]);
        assert_eq!(boxed_in.len(), 4 * 4);
    }

    #[test]
    fn stairs_outline_has_no_internal_seam() {
        let (vertices, _) = build_block_outline(0, 0, 0, BlockType::WoodStairs, AIR);
        let segments = segments(&vertices);

        let near = |value: f32, expected: f32| (value - expected).abs() < 2e-3;
        let is_step_edge = |(a, b): &([f32; 3], [f32; 3])| {
            near(a[0], 1.005)
                && near(b[0], 1.005)
                && near(a[1], 0.5)
                && near(b[1], 0.5)
                && near(a[2].min(b[2]), 0.0)
                && near(a[2].max(b[2]), 0.5)
        };
        // The seam between the two boxes at y = 0.5 would run from z = 0.5
        // to z = 1.0 on the +X face; it must be merged away.
        let is_internal_seam = |(a, b): &([f32; 3], [f32; 3])| {
            near(a[0], 1.005)
                && near(b[0], 1.005)
                && near(a[1], 0.5)
                && near(b[1], 0.5)
                && near(a[2].min(b[2]), 0.5)
                && near(a[2].max(b[2]), 1.0)
        };

        assert!(
            segments.iter().any(is_step_edge),
            "the lower step's exposed edge should be outlined"
        );
        assert!(
            !segments.iter().any(is_internal_seam),
            "the seam between the stair boxes should not be outlined"
        );
    }
}

/// Builds the geometry for a screen-space crosshair overlay.
///
/// Produces two orthogonal rectangles (a horizontal bar and a vertical bar)
/// centered at the origin in normalized device coordinates. The aspect ratio
/// correction uses a hardcoded 16:9 ratio so the crosshair appears square
/// on widescreen displays.
///
/// Returns a tuple of `(vertices, indices)` ready to be uploaded to the GPU.
pub fn build_crosshair() -> (Vec<Vertex>, Vec<u32>) {
    let size = 0.02;
    let thickness = 0.001;
    let n_idx = Vertex::pack_normal([0.0, 0.0, 1.0]);

    // Compensate for widescreen aspect ratio so the crosshair isn't stretched.
    let aspect = 16.0 / 9.0;
    let size_x = size / aspect;
    let thickness_x = thickness / aspect;

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    // Horizontal bar.
    vertices.push(Vertex {
        position: [-size_x, -thickness, 0.0],
        packed: Vertex::pack_ui(n_idx, [1.0, 1.0, 1.0, 1.0], 0, 0),
    });
    vertices.push(Vertex {
        position: [size_x, -thickness, 0.0],
        packed: Vertex::pack_ui(n_idx, [1.0, 1.0, 1.0, 1.0], 0, 3),
    });
    vertices.push(Vertex {
        position: [size_x, thickness, 0.0],
        packed: Vertex::pack_ui(n_idx, [1.0, 1.0, 1.0, 1.0], 0, 2),
    });
    vertices.push(Vertex {
        position: [-size_x, thickness, 0.0],
        packed: Vertex::pack_ui(n_idx, [1.0, 1.0, 1.0, 1.0], 0, 1),
    });
    indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);

    // Vertical bar.
    vertices.push(Vertex {
        position: [-thickness_x, -size, 0.0],
        packed: Vertex::pack_ui(n_idx, [1.0, 1.0, 1.0, 1.0], 0, 0),
    });
    vertices.push(Vertex {
        position: [thickness_x, -size, 0.0],
        packed: Vertex::pack_ui(n_idx, [1.0, 1.0, 1.0, 1.0], 0, 3),
    });
    vertices.push(Vertex {
        position: [thickness_x, size, 0.0],
        packed: Vertex::pack_ui(n_idx, [1.0, 1.0, 1.0, 1.0], 0, 2),
    });
    vertices.push(Vertex {
        position: [-thickness_x, size, 0.0],
        packed: Vertex::pack_ui(n_idx, [1.0, 1.0, 1.0, 1.0], 0, 1),
    });
    indices.extend_from_slice(&[4, 5, 6, 4, 6, 7]);

    (vertices, indices)
}

/// Builds a screen-space thick outline for the highlighted block.
///
/// Full cubes are outlined along every exposed face. Partial blocks (stairs
/// and slabs) are outlined along the boundary of their shape boxes: coplanar
/// box faces are merged first, so internal seams are not drawn.
///
/// `neighbors` are the blocks adjacent to the six cell faces in the order
/// `[-X, +X, -Y, +Y, -Z, +Z]`.
pub fn build_block_outline(
    x: i32,
    y: i32,
    z: i32,
    block: BlockType,
    neighbors: [BlockType; 6],
) -> (Vec<OutlineVertex>, Vec<u32>) {
    if block == BlockType::Air {
        return (Vec::new(), Vec::new());
    }

    /// One visible face of a shape box, in its plane's 2-D tangent coords.
    #[derive(Clone, Copy)]
    struct FaceRect {
        face: usize,
        plane: f32,
        min: [f32; 2],
        max: [f32; 2],
    }

    fn tangent_axes(axis: usize) -> (usize, usize) {
        match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        }
    }

    /// World-space point on a face: `plane`, `u` and `v` are all
    /// cell-local, so each is offset by the block's origin.
    fn face_point(origin: [f32; 3], axis: usize, plane: f32, u: f32, v: f32) -> [f32; 3] {
        match axis {
            0 => [origin[0] + plane, origin[1] + u, origin[2] + v],
            1 => [origin[0] + u, origin[1] + plane, origin[2] + v],
            _ => [origin[0] + u, origin[1] + v, origin[2] + plane],
        }
    }

    let mut rects: Vec<FaceRect> = Vec::new();
    for bounds in block.collision_boxes() {
        for (face, &neighbor) in neighbors.iter().enumerate() {
            if own_face_is_covered(block, bounds, face) {
                continue;
            }
            if face_is_boundary(&bounds.min, &bounds.max, face)
                && (!block.should_render_face_against(neighbor)
                    || neighbour_covers_face(neighbor, &bounds.min, &bounds.max, face))
            {
                continue;
            }
            let axis = face_axis(face);
            let plane = if face.is_multiple_of(2) {
                bounds.min[axis]
            } else {
                bounds.max[axis]
            };
            let (u_axis, v_axis) = tangent_axes(axis);
            rects.push(FaceRect {
                face,
                plane,
                min: [bounds.min[u_axis], bounds.min[v_axis]],
                max: [bounds.max[u_axis], bounds.max[v_axis]],
            });
        }
    }

    let packed_color = Vertex::pack_color_rgba([1.0, 0.9, 0.2, 0.95]);
    let half_width_px = 1.5;
    let pad = 0.005;
    let origin = [x as f32, y as f32, z as f32];

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    let mut push_segment = |a: [f32; 3], b: [f32; 3]| {
        let base = vertices.len() as u32;
        vertices.push(OutlineVertex {
            position: a,
            other: [b[0], b[1], b[2], -1.0],
            color: packed_color,
            uv: [half_width_px, 0.0],
            tex_index: 0.0,
        });
        vertices.push(OutlineVertex {
            position: a,
            other: [b[0], b[1], b[2], 1.0],
            color: packed_color,
            uv: [half_width_px, 0.0],
            tex_index: 0.0,
        });
        vertices.push(OutlineVertex {
            position: b,
            other: [a[0], a[1], a[2], -1.0],
            color: packed_color,
            uv: [half_width_px, 0.0],
            tex_index: 0.0,
        });
        vertices.push(OutlineVertex {
            position: b,
            other: [a[0], a[1], a[2], 1.0],
            color: packed_color,
            uv: [half_width_px, 0.0],
            tex_index: 0.0,
        });
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    // Merge visible coplanar rectangles (faces of the same box or of two
    // adjacent boxes) so their shared seam is not outlined.
    let mut groups: Vec<Vec<FaceRect>> = Vec::new();
    for rect in rects {
        if let Some(group) = groups.iter_mut().find(|group| {
            group[0].face == rect.face && (group[0].plane - rect.plane).abs() < SHAPE_EPS
        }) {
            group.push(rect);
        } else {
            groups.push(vec![rect]);
        }
    }

    for group in groups {
        let face = group[0].face;
        let axis = face_axis(face);
        let sign = if face.is_multiple_of(2) { -1.0 } else { 1.0 };
        let plane = group[0].plane + sign * pad;

        let mut us = Vec::new();
        let mut vs = Vec::new();
        for rect in &group {
            us.push(rect.min[0]);
            us.push(rect.max[0]);
            vs.push(rect.min[1]);
            vs.push(rect.max[1]);
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        vs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        us.dedup_by(|a, b| (*a - *b).abs() < SHAPE_EPS);
        vs.dedup_by(|a, b| (*a - *b).abs() < SHAPE_EPS);

        let covered = |i: usize, j: usize| -> bool {
            if i + 1 >= us.len() || j + 1 >= vs.len() {
                return false;
            }
            let u = (us[i] + us[i + 1]) * 0.5;
            let v = (vs[j] + vs[j + 1]) * 0.5;
            group.iter().any(|rect| {
                u > rect.min[0] + SHAPE_EPS
                    && u < rect.max[0] - SHAPE_EPS
                    && v > rect.min[1] + SHAPE_EPS
                    && v < rect.max[1] - SHAPE_EPS
            })
        };

        for i in 0..us.len().saturating_sub(1) {
            for j in 0..vs.len().saturating_sub(1) {
                if !covered(i, j) {
                    continue;
                }
                let (u0, u1, v0, v1) = (us[i], us[i + 1], vs[j], vs[j + 1]);
                let point = |u: f32, v: f32| face_point(origin, axis, plane, u, v);
                if i == 0 || !covered(i - 1, j) {
                    push_segment(point(u0, v0), point(u0, v1));
                }
                if i + 1 == us.len() - 1 || !covered(i + 1, j) {
                    push_segment(point(u1, v0), point(u1, v1));
                }
                if j == 0 || !covered(i, j - 1) {
                    push_segment(point(u0, v0), point(u1, v0));
                }
                if j + 1 == vs.len() - 1 || !covered(i, j + 1) {
                    push_segment(point(u0, v1), point(u1, v1));
                }
            }
        }
    }

    (vertices, indices)
}

/// Builds a simple block-based player model at the given world position and yaw.
///
/// The model consists of eight axis-aligned boxes (head, torso, two arms, two
/// upper legs, and two lower legs/shoes) that are rotated around the Y-axis by
/// `yaw` before being placed in world space.
///
/// All geometry uses `tex_index = -1.0` to signal that no texture should be
/// sampled; shading relies purely on vertex colors.
///
/// # Arguments
/// * `x`, `y`, `z` - World-space origin at the player's feet.
/// * `yaw` - Rotation around the Y-axis in radians (0 = facing +Z).
///
/// # Returns
/// A tuple of `(vertices, indices)` ready to be uploaded to the GPU.
/// Builds a compact, slowly rotating textured cube for a dropped item.
/// The model deliberately uses the regular dynamic-model path so it is lit,
/// fogged and depth-tested exactly like remote players.
pub fn build_item_model(position: [f32; 3], block: BlockType, yaw: f32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    let half = 0.11;
    let (sin_yaw, cos_yaw) = yaw.sin_cos();
    let corners = [
        (-half, -half, -half),
        (half, -half, -half),
        (half, half, -half),
        (-half, half, -half),
        (-half, -half, half),
        (half, -half, half),
        (half, half, half),
        (-half, half, half),
    ];
    let transformed: Vec<[f32; 3]> = corners
        .iter()
        .map(|&(dx, dy, dz)| {
            [
                position[0] + dx * cos_yaw - dz * sin_yaw,
                position[1] + dy,
                position[2] + dx * sin_yaw + dz * cos_yaw,
            ]
        })
        .collect();
    // Corner order follows the player model's outward-facing winding.
    let faces = [
        ([4, 5, 6, 7], [0.0, 0.0, 1.0], 5),
        ([1, 0, 3, 2], [0.0, 0.0, -1.0], 4),
        ([5, 1, 2, 6], [1.0, 0.0, 0.0], 1),
        ([0, 4, 7, 3], [-1.0, 0.0, 0.0], 0),
        ([7, 6, 2, 3], [0.0, 1.0, 0.0], 3),
        ([0, 1, 5, 4], [0.0, -1.0, 0.0], 2),
    ];
    for (face, normal, direction) in faces {
        let base = vertices.len() as u32;
        let packed_normal = Vertex::pack_normal(normal);
        for (corner, &index) in face.iter().enumerate() {
            vertices.push(Vertex {
                position: transformed[index],
                packed: Vertex::pack(
                    packed_normal,
                    block.color(),
                    block.tex_for_face(direction) as u8,
                    corner as u8,
                    1,
                    1,
                ),
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

pub fn build_player_model(x: f32, y: f32, z: f32, yaw: f32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(2000);
    let mut indices = Vec::with_capacity(1000);

    let cos_yaw = yaw.cos();
    let sin_yaw = yaw.sin();

    // Rotates a 2-D offset `(dx, dz)` around the Y-axis by the outer `yaw`.
    let rotate = |dx: f32, dz: f32| -> (f32, f32) {
        (dx * cos_yaw - dz * sin_yaw, dx * sin_yaw + dz * cos_yaw)
    };

    // Appends a yaw-rotated, axis-aligned box to `vertices` and `indices`.
    //
    // The box is defined by its center offset from the player origin
    // `(cx, cy, cz)` and half-extents `(hw, hh, hd)`. All six faces are
    // emitted with correct outward normals and a flat `color`.
    let add_box = |vertices: &mut Vec<Vertex>,
                   indices: &mut Vec<u32>,
                   cx: f32,
                   cy: f32,
                   cz: f32,
                   hw: f32,
                   hh: f32,
                   hd: f32,
                   color: [f32; 3]| {
        // Eight corners of the un-rotated box.
        let corners = [
            (-hw, -hh, -hd),
            (hw, -hh, -hd),
            (hw, hh, -hd),
            (-hw, hh, -hd),
            (-hw, -hh, hd),
            (hw, -hh, hd),
            (hw, hh, hd),
            (-hw, hh, hd),
        ];

        // Apply yaw rotation and translate to world space.
        let transformed: Vec<[f32; 3]> = corners
            .iter()
            .map(|&(dx, dy, dz)| {
                let (rx, rz) = rotate(cx + dx, cz + dz);
                [x + rx, y + cy + dy, z + rz]
            })
            .collect();

        // Each face is a list of corner indices and its outward normal.
        let faces = [
            ([4, 5, 6, 7], [0.0_f32, 0.0, 1.0]), // Front  (+Z)
            ([1, 0, 3, 2], [0.0, 0.0, -1.0]),    // Back   (-Z)
            ([5, 1, 2, 6], [1.0, 0.0, 0.0]),     // Right  (+X)
            ([0, 4, 7, 3], [-1.0, 0.0, 0.0]),    // Left   (-X)
            ([7, 6, 2, 3], [0.0, 1.0, 0.0]),     // Top    (+Y)
            ([0, 1, 5, 4], [0.0, -1.0, 0.0]),    // Bottom (-Y)
        ];

        for (face_indices, normal) in faces {
            let n_idx = Vertex::pack_normal(normal);
            let base_idx = vertices.len() as u32;
            for (i, &idx) in face_indices.iter().enumerate() {
                vertices.push(Vertex {
                    position: transformed[idx],
                    packed: Vertex::pack(n_idx, color, 255, i as u8, 1, 1),
                });
            }
            indices.extend_from_slice(&[
                base_idx,
                base_idx + 1,
                base_idx + 2,
                base_idx,
                base_idx + 2,
                base_idx + 3,
            ]);
        }
    };

    let skin_color = [0.9, 0.75, 0.6]; // Light skin tone.
    let shirt_color = [0.2, 0.5, 0.9]; // Blue shirt / sleeves.
    let pants_color = [0.3, 0.25, 0.2]; // Brown trousers.
    let shoes_color = [0.15, 0.15, 0.15]; // Dark shoes.

    // Head – centered 1.75 units above the feet.
    add_box(
        &mut vertices,
        &mut indices,
        0.0,
        1.75,
        0.0,
        0.25,
        0.25,
        0.25,
        skin_color,
    );

    // Torso.
    add_box(
        &mut vertices,
        &mut indices,
        0.0,
        1.125,
        0.0,
        0.25,
        0.375,
        0.125,
        shirt_color,
    );

    // Right arm.
    add_box(
        &mut vertices,
        &mut indices,
        -0.375,
        1.125,
        0.0,
        0.125,
        0.375,
        0.125,
        shirt_color,
    );

    // Left arm.
    add_box(
        &mut vertices,
        &mut indices,
        0.375,
        1.125,
        0.0,
        0.125,
        0.375,
        0.125,
        shirt_color,
    );

    // Right upper leg (trousers).
    add_box(
        &mut vertices,
        &mut indices,
        -0.125,
        0.5,
        0.0,
        0.125,
        0.25,
        0.125,
        pants_color,
    );

    // Left upper leg (trousers).
    add_box(
        &mut vertices,
        &mut indices,
        0.125,
        0.5,
        0.0,
        0.125,
        0.25,
        0.125,
        pants_color,
    );

    // Right lower leg (shoe).
    add_box(
        &mut vertices,
        &mut indices,
        -0.125,
        0.125,
        0.0,
        0.125,
        0.125,
        0.125,
        shoes_color,
    );

    // Left lower leg (shoe).
    add_box(
        &mut vertices,
        &mut indices,
        0.125,
        0.125,
        0.0,
        0.125,
        0.125,
        0.125,
        shoes_color,
    );

    (vertices, indices)
}
