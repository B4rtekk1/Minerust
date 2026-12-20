use glam::{Mat4, Vec3};

use crate::constants::*;
use crate::core::block::BlockType;
use crate::player::input::InputState;
use crate::world::World;

const JUMP_BUFFER_TIME: f32 = 0.14;
const CROUCH_EDGE_EPSILON: f32 = 0.001;

/// Result of a block raycast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaycastHit {
    /// Coordinates of the block that was hit.
    pub block: [i32; 3],
    /// Adjacent cell on the side the ray entered, where a block is placed.
    pub place: [i32; 3],
    /// Hit point relative to `block`, each component in `0..=1`. Placement
    /// uses this to pick the half of the target cell a partial block fills.
    pub local: [f32; 3],
}

/// First-person camera that doubles as the player's physical body.
///
/// Owns the player's world-space position, look angles, and physics state.
/// Movement, collision detection, and water interaction are all handled in
/// [`Camera::update`]. The eye point is offset above [`Self::position`]
/// based on the current stance.
pub struct Camera {
    /// Foot-level world-space position of the player.
    ///
    /// The Y component represents the bottom of the player's AABB. Use
    /// [`Camera::eye_position`] to get the rendering origin.
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub velocity: Vec3,

    /// `true` when the player is resting on a solid surface.
    ///
    /// Jumping is only allowed when this flag is set. Cleared when the player
    /// moves upward or away from the ground, set when downward collision is detected.
    pub on_ground: bool,

    /// `true` when at least one block overlapping the player's body is [`BlockType::Water`].
    ///
    /// Switches the physics constants to underwater values (reduced gravity,
    /// lower speed, swim controls).
    pub in_water: bool,

    /// Remaining time in which a recent jump press can trigger on landing.
    pub jump_buffer_timer: f32,

    /// `true` while the player is crouching or cannot stand up because a block
    /// occupies the standing-height space.
    pub is_crouching: bool,
}

impl Camera {
    /// Creates a new camera at the given world-space spawn position.
    ///
    /// Yaw and pitch are initialized to `0.0` (looking toward +X).
    /// Velocity is zero and both `on_ground` and `in_water` are `false`.
    pub fn new(spawn: (f32, f32, f32)) -> Self {
        Camera {
            position: Vec3::new(spawn.0, spawn.1, spawn.2),
            yaw: 0.0,
            pitch: 0.0,
            velocity: Vec3::ZERO,
            on_ground: false,
            in_water: false,
            jump_buffer_timer: 0.0,
            is_crouching: false,
        }
    }

    /// Returns the horizontal forward unit vector based on the current yaw.
    ///
    /// Y is always `0.0`; use [`Camera::look_direction`] for the full 3-D
    /// gaze vector including pitch.
    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin()).normalize()
    }

    pub fn right(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, self.yaw.cos()).normalize()
    }

    pub fn look_direction(&self) -> Vec3 {
        Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
        .normalize()
    }

    pub fn eye_position(&self) -> Vec3 {
        Vec3::new(
            self.position.x,
            self.position.y + self.eye_height(),
            self.position.z,
        )
    }

    /// Returns the current physical body height for collision checks.
    pub fn body_height(&self) -> f32 {
        if self.is_crouching {
            PLAYER_CROUCH_HEIGHT
        } else {
            PLAYER_HEIGHT
        }
    }

    fn eye_height(&self) -> f32 {
        if self.is_crouching {
            PLAYER_EYE_HEIGHT - (PLAYER_HEIGHT - PLAYER_CROUCH_HEIGHT)
        } else {
            PLAYER_EYE_HEIGHT
        }
    }

    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye_position();
        let target = eye + self.look_direction();
        Mat4::look_at_rh(eye, target, Vec3::Y)
    }

    /// Returns `true` if the block at the player's feet or mid-body is [`BlockType::Water`].
    ///
    /// Checks two sample points: the foot block (`position.y`) and a mid-body
    /// block (`position.y + 0.9`) to handle partial submersion.
    fn check_in_water(&self, world: &World) -> bool {
        let feet_block = world.get_block(
            self.position.x.floor() as i32,
            self.position.y.floor() as i32,
            self.position.z.floor() as i32,
        );
        let body_block = world.get_block(
            self.position.x.floor() as i32,
            (self.position.y + 0.9).floor() as i32,
            self.position.z.floor() as i32,
        );
        feet_block.is_water() || body_block.is_water()
    }

    /// `true` when the player's feet or body are in a climbable block (a
    /// ladder).
    fn check_on_ladder(&self, world: &World) -> bool {
        [0.0, 0.9].iter().any(|dy| {
            world
                .get_block(
                    self.position.x.floor() as i32,
                    (self.position.y + dy).floor() as i32,
                    self.position.z.floor() as i32,
                )
                .is_climbable()
        })
    }

    /// Returns `true` if the block at the eye position is [`BlockType::Water`].
    ///
    /// Used by the renderer to apply underwater post-processing effects.
    pub fn is_head_underwater(&self, world: &World) -> bool {
        let eye = self.eye_position();
        let block = world.get_block(
            eye.x.floor() as i32,
            eye.y.floor() as i32,
            eye.z.floor() as i32,
        );
        block.is_water()
    }

    /// Advances the player simulation by one frame.
    ///
    /// Each call performs the following steps in order:
    /// 1. Detects water submersion via [`Camera::check_in_water`].
    /// 2. Select physics constants (speed, gravity, drag) based on water state and sprint input.
    /// 3. Accumulates a movement direction from `input` and scales it to `base_speed`.
    /// 4. Applies gravity, buffered jump impulse, and drag.
    /// 5. Resolves collisions on each axis independently using [`Camera::check_collision`].
    /// 6. Clamps Y to a minimum of `1.0` to prevent falling out of the world.
    ///
    /// # Parameters
    /// - `world` — used for block queries during collision and water detection.
    /// - `dt` — delta time in seconds since the last frame.
    /// - `input` — current frame's digital input state.
    pub fn update(&mut self, world: &World, dt: f32, input: &InputState) {
        self.in_water = self.check_in_water(world);

        let stand_blocked = self.is_crouching
            && self.check_collision_with_height(
                world,
                self.position.x,
                self.position.y,
                self.position.z,
                PLAYER_HEIGHT,
            );
        self.is_crouching = input.sneak || stand_blocked;

        let held_jump_repeats = input.jump_held && !input.sprint;

        if self.in_water {
            self.jump_buffer_timer = 0.0;
        } else if input.jump || held_jump_repeats {
            self.jump_buffer_timer = JUMP_BUFFER_TIME;
        } else {
            self.jump_buffer_timer = (self.jump_buffer_timer - dt).max(0.0);
        }

        let (base_speed, gravity, max_fall_speed, jump_velocity, horizontal_drag, vertical_drag) =
            if self.in_water {
                let speed = if self.is_crouching {
                    PLAYER_BASE_SPEED * 0.331 * PLAYER_CROUCH_SPEED_MULTIPLIER
                } else if input.sprint {
                    PLAYER_SPRINT_SPEED * 0.331
                } else {
                    PLAYER_BASE_SPEED * 0.331
                };
                (speed, 6.0, 3.0, 4.0, 0.9, 0.95)
            } else {
                let speed = if self.is_crouching {
                    PLAYER_BASE_SPEED * PLAYER_CROUCH_SPEED_MULTIPLIER
                } else if input.sprint {
                    PLAYER_SPRINT_SPEED
                } else {
                    PLAYER_BASE_SPEED
                };
                (speed, 25.0, 50.0, 8.0, 1.0, 1.0)
            };

        let mut move_dir = Vec3::ZERO;

        if input.forward {
            move_dir += self.forward();
        }
        if input.backward {
            move_dir -= self.forward();
        }
        if input.left {
            move_dir -= self.right();
        }
        if input.right {
            move_dir += self.right();
        }

        if move_dir.length_squared() > 0.0 {
            move_dir = move_dir.normalize() * base_speed;
        }

        self.velocity.x = move_dir.x * horizontal_drag;
        self.velocity.z = move_dir.z * horizontal_drag;

        if self.in_water {
            if input.jump_held {
                self.velocity.y = jump_velocity;
            } else if input.sprint {
                self.velocity.y = -jump_velocity;
            } else {
                self.velocity.y -= gravity * dt;
                self.velocity.y *= vertical_drag;
            }
            self.velocity.y = self.velocity.y.clamp(-max_fall_speed * 2.0, jump_velocity);
        } else if self.check_on_ladder(world) {
            // Ladders: walking into them or holding jump climbs, sneaking
            // holds on, otherwise the player slides down slowly.
            const CLIMB_SPEED: f32 = 2.4;
            const SLIDE_SPEED: f32 = 1.6;
            self.jump_buffer_timer = 0.0;
            if input.forward || input.jump_held {
                self.velocity.y = CLIMB_SPEED;
            } else if self.is_crouching {
                self.velocity.y = 0.0;
            } else {
                self.velocity.y = (self.velocity.y - gravity * dt).max(-SLIDE_SPEED);
            }
        } else {
            if self.jump_buffer_timer > 0.0 && self.on_ground {
                self.velocity.y = jump_velocity;
                self.on_ground = false;
                self.jump_buffer_timer = 0.0;
            }
            self.velocity.y -= gravity * dt;
            self.velocity.y = self.velocity.y.max(-max_fall_speed);
        }

        let new_pos = self.position + self.velocity * dt;

        let edge_guard_active = self.is_crouching && self.on_ground && !self.in_water;

        if !self.check_collision(world, new_pos.x, self.position.y, self.position.z) {
            let next_x = if edge_guard_active {
                self.clamp_x_to_crouch_edge(world, self.position.x, new_pos.x, self.position.y)
            } else {
                new_pos.x
            };

            if !self.check_collision(world, next_x, self.position.y, self.position.z) {
                self.position.x = next_x;
            } else {
                self.velocity.x = 0.0;
            }
        } else {
            self.velocity.x = 0.0;
        }

        if !self.check_collision(world, self.position.x, self.position.y, new_pos.z) {
            let next_z = if edge_guard_active {
                self.clamp_z_to_crouch_edge(world, self.position.z, new_pos.z, self.position.y)
            } else {
                new_pos.z
            };

            if !self.check_collision(world, self.position.x, self.position.y, next_z) {
                self.position.z = next_z;
            } else {
                self.velocity.z = 0.0;
            }
        } else {
            self.velocity.z = 0.0;
        }

        if !self.check_collision(world, self.position.x, new_pos.y, self.position.z) {
            self.position.y = new_pos.y;
            if !self.in_water {
                self.on_ground = false;
            }
        } else {
            if self.velocity.y < 0.0 {
                self.on_ground = true;
            } else if self.velocity.y > 0.0 {
                self.position.y = self.ceiling_limited_y(world, new_pos.y);
            }
            self.velocity.y = 0.0;
        }

        if !self.in_water && self.on_ground && self.jump_buffer_timer > 0.0 {
            self.velocity.y = jump_velocity;
            self.on_ground = false;
            self.jump_buffer_timer = 0.0;
        }

        self.position.y = self.position.y.max(1.0);
    }

    /// Returns `true` if the player AABB centered at `(x, y, z)` overlaps any solid block.
    ///
    /// Iterates over all blocks within the bounding box defined by
    /// [`PLAYER_WIDTH`] and the current stance height, then delegates intersection
    /// testing to [`check_intersection`].
    ///
    /// Used by [`Camera::update`] for per-axis collision resolution.
    pub fn check_collision(&self, world: &World, x: f32, y: f32, z: f32) -> bool {
        self.check_collision_with_height(world, x, y, z, self.body_height())
    }

    fn check_collision_with_height(
        &self,
        world: &World,
        x: f32,
        y: f32,
        z: f32,
        player_height: f32,
    ) -> bool {
        let player_width = PLAYER_WIDTH;

        let min_x = (x - player_width).floor() as i32;
        let max_x = (x + player_width).floor() as i32;
        let min_y = y.floor() as i32;
        let max_y = (y + player_height).floor() as i32;
        let min_z = (z - player_width).floor() as i32;
        let max_z = (z + player_width).floor() as i32;

        for bx in min_x..=max_x {
            for by in min_y..=max_y {
                for bz in min_z..=max_z {
                    let block = world.get_block(bx, by, bz);
                    if block.is_solid()
                        && check_intersection_with_shape(
                            Vec3::new(x, y, z),
                            player_height,
                            bx,
                            by,
                            bz,
                            block,
                        )
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn has_crouch_floor_support(&self, world: &World, x: f32, y: f32, z: f32) -> bool {
        let foot_y = (y - 0.05).floor() as i32;
        let min_x = (x - PLAYER_WIDTH).floor() as i32;
        let max_x = (x + PLAYER_WIDTH).floor() as i32;
        let min_z = (z - PLAYER_WIDTH).floor() as i32;
        let max_z = (z + PLAYER_WIDTH).floor() as i32;

        for bx in min_x..=max_x {
            for bz in min_z..=max_z {
                if world.is_solid(bx, foot_y, bz) && player_footprint_intersects_block(x, z, bx, bz)
                {
                    return true;
                }
            }
        }

        false
    }

    fn clamp_to_last_supported_crouch_position(
        &self,
        world: &World,
        current: f32,
        attempted: f32,
        y: f32,
        make_position: impl Fn(f32) -> (f32, f32),
    ) -> f32 {
        let (attempted_x, attempted_z) = make_position(attempted);
        if self.has_crouch_floor_support(world, attempted_x, y, attempted_z) {
            return attempted;
        }

        let (current_x, current_z) = make_position(current);
        if !self.has_crouch_floor_support(world, current_x, y, current_z) {
            return current;
        }

        let mut supported = current;
        let mut unsupported = attempted;
        for _ in 0..16 {
            let mid = (supported + unsupported) * 0.5;
            let (mid_x, mid_z) = make_position(mid);
            if self.has_crouch_floor_support(world, mid_x, y, mid_z) {
                supported = mid;
            } else {
                unsupported = mid;
            }
        }

        supported
    }

    fn clamp_x_to_crouch_edge(
        &self,
        world: &World,
        current_x: f32,
        attempted_x: f32,
        y: f32,
    ) -> f32 {
        self.clamp_to_last_supported_crouch_position(world, current_x, attempted_x, y, |x| {
            (x, self.position.z)
        })
    }

    fn clamp_z_to_crouch_edge(
        &self,
        world: &World,
        current_z: f32,
        attempted_z: f32,
        y: f32,
    ) -> f32 {
        self.clamp_to_last_supported_crouch_position(world, current_z, attempted_z, y, |z| {
            (self.position.x, z)
        })
    }

    fn ceiling_limited_y(&self, world: &World, attempted_y: f32) -> f32 {
        let player_width = PLAYER_WIDTH;
        let player_height = self.body_height();
        let min_x = (self.position.x - player_width).floor() as i32;
        let max_x = (self.position.x + player_width).floor() as i32;
        let min_z = (self.position.z - player_width).floor() as i32;
        let max_z = (self.position.z + player_width).floor() as i32;
        let head_y = (attempted_y + player_height).floor() as i32;

        for bx in min_x..=max_x {
            for bz in min_z..=max_z {
                if world.is_solid(bx, head_y, bz) {
                    return (head_y as f32 - player_height - 0.01).max(1.0);
                }
            }
        }

        self.position.y
    }

    /// Returns `true` if the player's current AABB intersects the block at `(bx, by, bz)`.
    ///
    /// Convenience wrapper around [`check_intersection`] using [`Self::position`].
    pub fn intersects_block(&self, bx: i32, by: i32, bz: i32) -> bool {
        check_intersection_with_height(self.position, self.body_height(), bx, by, bz)
    }

    /// Casts a ray from the eye position along the look direction and returns
    /// the first solid block hit within `max_dist` world units.
    ///
    /// Steps along the ray in increments of `0.1` units. The returned
    /// [`RaycastHit`] carries the hit block, the adjacent placement cell and
    /// the hit point inside the block, which placement uses to choose which
    /// part of the cell a partial block should occupy.
    pub fn raycast(&self, world: &World, max_dist: f32) -> Option<RaycastHit> {
        raycast_blocks(world, self.eye_position(), self.look_direction(), max_dist)
    }
}

/// Exact voxel raycast (Amanatides & Woo DDA): visits every cell the ray
/// crosses in order, so it never skips a block corner, and intersects the
/// ray with each solid block's shape boxes, so the hit is the face the
/// crosshair is actually on (also for slabs and stairs).
pub fn raycast_blocks(world: &World, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<RaycastHit> {
    let dir = dir.normalize_or_zero();
    if dir == Vec3::ZERO {
        return None;
    }
    let o = origin.to_array();
    let d = dir.to_array();
    let mut cell = [
        origin.x.floor() as i32,
        origin.y.floor() as i32,
        origin.z.floor() as i32,
    ];
    let mut step = [0i32; 3];
    let mut t_next = [f32::INFINITY; 3];
    let mut t_delta = [f32::INFINITY; 3];
    for axis in 0..3 {
        if d[axis] > 0.0 {
            step[axis] = 1;
            t_delta[axis] = 1.0 / d[axis];
            t_next[axis] = ((cell[axis] + 1) as f32 - o[axis]) / d[axis];
        } else if d[axis] < 0.0 {
            step[axis] = -1;
            t_delta[axis] = -1.0 / d[axis];
            t_next[axis] = (cell[axis] as f32 - o[axis]) / d[axis];
        }
    }

    loop {
        let block = world.get_block(cell[0], cell[1], cell[2]);
        // Detail models (torches, ladders) are aimed at by their bounding box.
        if block.is_targetable() {
            let base = [cell[0] as f32, cell[1] as f32, cell[2] as f32];
            // Nearest box entry in this cell: (t, entry axis or None if the
            // eye is inside the box).
            let mut best: Option<(f32, Option<usize>)> = None;
            for b in block.collision_boxes() {
                let mut t_near = f32::NEG_INFINITY;
                let mut t_far = f32::INFINITY;
                let mut near_axis = None;
                let mut miss = false;
                for axis in 0..3 {
                    let lo = base[axis] + b.min[axis];
                    let hi = base[axis] + b.max[axis];
                    if d[axis] == 0.0 {
                        if o[axis] < lo || o[axis] > hi {
                            miss = true;
                            break;
                        }
                        continue;
                    }
                    let t0 = (lo - o[axis]) / d[axis];
                    let t1 = (hi - o[axis]) / d[axis];
                    let (t0, t1) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
                    if t0 > t_near {
                        t_near = t0;
                        near_axis = Some(axis);
                    }
                    t_far = t_far.min(t1);
                }
                if miss || t_near > t_far || t_far < 0.0 {
                    continue;
                }
                let (t, axis) = if t_near < 0.0 { (0.0, None) } else { (t_near, near_axis) };
                if t <= max_dist && best.is_none_or(|(bt, _)| t < bt) {
                    best = Some((t, axis));
                }
            }
            if let Some((t, axis)) = best {
                let hit = origin + dir * t;
                let local = [hit.x - base[0], hit.y - base[1], hit.z - base[2]];
                let normal = match axis {
                    Some(axis) => {
                        let mut n = [0; 3];
                        n[axis] = -step[axis];
                        n
                    }
                    None => block.face_normal_at_point(local),
                };
                return Some(RaycastHit {
                    block: cell,
                    place: [cell[0] + normal[0], cell[1] + normal[1], cell[2] + normal[2]],
                    local: [
                        local[0].clamp(0.0, 1.0),
                        local[1].clamp(0.0, 1.0),
                        local[2].clamp(0.0, 1.0),
                    ],
                });
            }
        }

        // Step into the next cell along the axis whose boundary is nearest.
        let axis = if t_next[0] <= t_next[1] && t_next[0] <= t_next[2] {
            0
        } else if t_next[1] <= t_next[2] {
            1
        } else {
            2
        };
        if t_next[axis] > max_dist {
            return None;
        }
        cell[axis] += step[axis];
        t_next[axis] += t_delta[axis];
    }
}

/// Returns `true` if the player AABB rooted at `pos` overlaps the unit block at `(bx, by, bz)`.
///
/// The player AABB extends [`PLAYER_WIDTH`] units in +/-X and +/-Z from `pos`,
/// and standing [`PLAYER_HEIGHT`] units upward from `pos.y`. Uses a standard
/// axis-aligned box vs. box intersection test.
pub fn check_intersection(pos: Vec3, bx: i32, by: i32, bz: i32) -> bool {
    check_intersection_with_height(pos, PLAYER_HEIGHT, bx, by, bz)
}

fn player_footprint_intersects_block(x: f32, z: f32, bx: i32, bz: i32) -> bool {
    let block_min_x = bx as f32;
    let block_max_x = (bx + 1) as f32;
    let block_min_z = bz as f32;
    let block_max_z = (bz + 1) as f32;

    let player_min_x = x - PLAYER_WIDTH;
    let player_max_x = x + PLAYER_WIDTH;
    let player_min_z = z - PLAYER_WIDTH;
    let player_max_z = z + PLAYER_WIDTH;

    player_max_x > block_min_x + CROUCH_EDGE_EPSILON
        && player_min_x < block_max_x - CROUCH_EDGE_EPSILON
        && player_max_z > block_min_z + CROUCH_EDGE_EPSILON
        && player_min_z < block_max_z - CROUCH_EDGE_EPSILON
}

fn check_intersection_with_height(
    pos: Vec3,
    player_height: f32,
    bx: i32,
    by: i32,
    bz: i32,
) -> bool {
    check_intersection_with_shape(pos, player_height, bx, by, bz, BlockType::Stone)
}

/// AABB test against every collision box of `block` (one full cube for
/// ordinary blocks, half-cells for slabs and stairs).
fn check_intersection_with_shape(
    pos: Vec3,
    player_height: f32,
    bx: i32,
    by: i32,
    bz: i32,
    block: BlockType,
) -> bool {
    let player_width = PLAYER_WIDTH;

    let player_min_x = pos.x - player_width;
    let player_max_x = pos.x + player_width;
    let player_min_y = pos.y;
    let player_max_y = pos.y + player_height;
    let player_min_z = pos.z - player_width;
    let player_max_z = pos.z + player_width;

    block.collision_boxes().iter().any(|shape| {
        let block_min_x = bx as f32 + shape.min[0];
        let block_max_x = bx as f32 + shape.max[0];
        let block_min_y = by as f32 + shape.min[1];
        let block_max_y = by as f32 + shape.max[1];
        let block_min_z = bz as f32 + shape.min[2];
        let block_max_z = bz as f32 + shape.max[2];

        player_max_x > block_min_x
            && player_min_x < block_max_x
            && player_max_y > block_min_y
            && player_min_y < block_max_y
            && player_max_z > block_min_z
            && player_min_z < block_max_z
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raycast_reports_the_hit_point_and_skips_empty_slab_half() {
        use crate::core::chunk::Chunk;

        let mut world = World::new_empty_with_seed(1);
        let mut chunk = Chunk::new(0, 0);
        chunk.set_block_raw(3, 0, 0, BlockType::WoodSlab);
        chunk.rebuild_metadata();
        world.chunks.insert((0, 0), chunk);

        let eye_height = 1.62;
        // Looking horizontally (+X) through the solid lower half of the slab.
        let camera = Camera::new((0.5, 0.25 - eye_height, 0.5));
        let hit = camera
            .raycast(&world, 5.0)
            .expect("lower slab half is solid");
        assert_eq!(hit.block, [3, 0, 0]);
        assert_eq!(hit.place, [2, 0, 0]);
        assert!((hit.local[1] - 0.25).abs() < 1e-4, "{:?}", hit.local);

        // The empty upper half does not block the ray.
        let camera = Camera::new((0.5, 0.75 - eye_height, 0.5));
        assert!(camera.raycast(&world, 5.0).is_none());
    }

    #[test]
    fn crouch_floor_support_tracks_player_footprint_edge() {
        let z = 0.5;

        assert!(player_footprint_intersects_block(
            1.0 + PLAYER_WIDTH - CROUCH_EDGE_EPSILON * 2.0,
            z,
            0,
            0
        ));
        assert!(!player_footprint_intersects_block(
            1.0 + PLAYER_WIDTH,
            z,
            0,
            0
        ));
        assert!(player_footprint_intersects_block(
            -PLAYER_WIDTH + CROUCH_EDGE_EPSILON * 2.0,
            z,
            0,
            0
        ));
        assert!(!player_footprint_intersects_block(-PLAYER_WIDTH, z, 0, 0));
    }
}
