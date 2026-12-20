use glam::Vec3;
use std::time::Instant;

use minerust::{
    BlockType, CHUNK_COMMIT_TARGET_MS, CHUNK_SIZE, MAX_CHUNK_COMMITS_PER_FRAME,
    MAX_CHUNK_COMMITS_PER_FRAME_CEILING, MAX_CHUNKS_PER_FRAME, MAX_MESH_COMMITS_PER_FRAME,
    MAX_MESH_COMMITS_PER_FRAME_CEILING, MESH_COMMIT_BUDGET, NUM_SUBCHUNKS, SUBCHUNK_HEIGHT,
    SubchunkKey,
};
use rustc_hash::FxHashSet;

use crate::multiplayer::network::update_network;
use crate::ui;
use crate::ui::menu::GameState;

use super::state::{State, WorldSnapshot, WorldWriteOps};

/// Fluid ticks touching at most this many subchunks rebuild them on the
/// main thread at once; larger ones go through the mesh workers.
const MAX_SYNC_FLUID_REMESHES: usize = 6;

impl State {
    /// Runs world-drop physics and transfers as much as fits, leaving the
    /// remainder in the physical world entity.
    fn update_item_entities(&mut self, dt: f32) {
        let mut entities = std::mem::take(&mut self.item_entities);
        let player_position = self.camera.position;
        let world = self.world.read();
        entities.retain_mut(|entity| {
            if !entity.update(&world, dt) {
                return false;
            }
            if entity.pickup_delay > 0.0 || entity.position.distance(player_position) >= 1.5 {
                return true;
            }
            match self
                .inventory
                .insert(entity.stack.clone(), minerust::item_registry())
            {
                None => false,
                Some(remainder) => {
                    entity.stack = remainder;
                    true
                }
            }
        });
        drop(world);
        self.item_entities = entities;
    }

    fn spawn_block_drop(&mut self, block: BlockType, x: i32, y: i32, z: i32) {
        let canonical = match block {
            BlockType::WoodLogX | BlockType::WoodLogZ => BlockType::Wood,
            other => other,
        };
        for stack in minerust::item_registry().roll_block_loot(canonical) {
            if let Some(remainder) = self
                .inventory
                .insert_hotbar_first(stack, minerust::item_registry())
            {
                self.spawn_item_stack(
                    remainder,
                    Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5),
                );
            }
        }
    }

    /// Spawns a stack as a physical drop. Used when a UI cursor cannot be
    /// returned to player storage, preventing item loss on inventory close.
    pub(crate) fn spawn_item_stack(&mut self, stack: minerust::ItemStack, position: Vec3) {
        let id = self.next_entity_id;
        self.next_entity_id = self.next_entity_id.wrapping_add(1).max(1);
        let mut entity = minerust::ItemEntity::new(id, stack, position);
        // A small deterministic burst keeps repeated drops from occupying one point.
        entity.velocity.x = ((id.wrapping_mul(37) % 100) as f32 / 100.0 - 0.5) * 2.0;
        entity.velocity.z = ((id.wrapping_mul(71) % 100) as f32 / 100.0 - 0.5) * 2.0;
        self.item_entities.push(entity);
    }

    /// Adds a stale subchunk to the meshing work list exactly once.
    pub(crate) fn enqueue_dirty_mesh(&mut self, key: SubchunkKey) {
        if self.dirty_mesh_queued.insert(key) {
            self.dirty_mesh_queue.push_back(key);
        }
    }

    /// Seeds the queue after replacing or bulk-loading a world.  This runs on
    /// those infrequent events, never on the per-frame render path.
    pub(crate) fn enqueue_all_dirty_meshes(&mut self) {
        self.dirty_mesh_queue.clear();
        self.dirty_mesh_queued.clear();
        let keys = {
            let world = self.world.read();
            world
                .chunks
                .iter()
                .flat_map(|(&(cx, cz), chunk)| {
                    chunk
                        .subchunks
                        .iter()
                        .enumerate()
                        .filter_map(move |(sy, subchunk)| {
                            (!subchunk.is_empty && subchunk.mesh_dirty).then_some(SubchunkKey {
                                chunk_x: cx,
                                chunk_z: cz,
                                subchunk_y: sy as i32,
                            })
                        })
                })
                .collect::<Vec<_>>()
        };
        for key in keys {
            self.enqueue_dirty_mesh(key);
        }
    }

    /// Rebuilds the on-screen coordinate HUD if the camera has moved since the
    /// last update.
    ///
    /// The geometry is rebuilt only when the integer block position changes.
    /// The persistent GPU buffers are rewritten in place instead of creating
    /// new buffers for every movement update.
    pub fn update_coords_ui(&mut self) {
        let Some((vertices, indices)) = ui::ui::coords_geometry(
            self.camera.position,
            &mut self.last_coords_position,
        ) else {
            return;
        };
        let needed_vertices = vertices.len() as u32;
        let needed_indices = indices.len() as u32;
        if needed_vertices == 0 || needed_indices == 0 {
            self.coords_num_indices = 0;
            return;
        }

        if self.coords_vertex_buffer.is_none()
            || needed_vertices > self.coords_vertex_capacity
        {
            let capacity = needed_vertices.next_power_of_two().max(256);
            self.coords_vertex_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Coords Vertex Buffer"),
                size: u64::from(capacity) * std::mem::size_of::<minerust::Vertex>() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.coords_vertex_capacity = capacity;
        }
        if self.coords_index_buffer.is_none() || needed_indices > self.coords_index_capacity {
            let capacity = needed_indices.next_power_of_two().max(384);
            self.coords_index_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Coords Index Buffer"),
                size: u64::from(capacity) * std::mem::size_of::<u32>() as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.coords_index_capacity = capacity;
        }

        if let Some(vb) = &self.coords_vertex_buffer {
            self.queue
                .write_buffer(vb, 0, bytemuck::cast_slice(&vertices));
        }
        if let Some(ib) = &self.coords_index_buffer {
            self.queue
                .write_buffer(ib, 0, bytemuck::cast_slice(&indices));
        }
        self.coords_num_indices = needed_indices;
    }

    /// Drains finished chunk columns, nearest first, under an adaptive budget.
    ///
    /// The floor guarantees that streaming always progresses; the ceiling lets
    /// a spare frame catch up quickly instead of stretching the initial load
    /// over hundreds of frames. The allowance for the *next* frame reacts to
    /// the measured commit window: it grows only while there is a backlog and
    /// the window stays under [`CHUNK_COMMIT_TARGET_MS`], and shrinks once the
    /// window gets expensive. Growing only with a backlog (rather than on idle
    /// frames) avoids committing a large burst after a long quiet period.
    fn poll_completed_chunks(
        &mut self,
        center_cx: i32,
        center_cz: i32,
    ) -> Vec<minerust::ChunkGenResult> {
        let ceiling = MAX_CHUNK_COMMITS_PER_FRAME_CEILING.max(MAX_CHUNK_COMMITS_PER_FRAME);
        let allowance = self
            .chunk_commit_allowance
            .clamp(MAX_CHUNK_COMMITS_PER_FRAME, ceiling);
        let mut results = Vec::with_capacity(allowance);
        while results.len() < allowance {
            let Some(result) = self.chunk_loader.poll_result() else {
                break;
            };
            results.push(result);
        }

        let had_backlog = results.len() == allowance;
        let last_ms = self.frame_profile.chunk_commit_ms;
        self.chunk_commit_allowance = if last_ms > CHUNK_COMMIT_TARGET_MS * 2.0 {
            (allowance * 3 / 4).max(MAX_CHUNK_COMMITS_PER_FRAME)
        } else if had_backlog && last_ms < CHUNK_COMMIT_TARGET_MS {
            (allowance + (allowance / 2).max(1)).min(ceiling)
        } else if !had_backlog {
            // The supply, not the budget, is now the limit. Ease back towards
            // the floor so resuming movement after a quiet period ramps up
            // instead of committing a stale burst in one frame.
            (allowance * 3 / 4).max(MAX_CHUNK_COMMITS_PER_FRAME)
        } else {
            allowance
        };

        // Committing nearest-first keeps the visible horizon ahead of distant
        // terrain when only part of the backlog fits in this frame.
        if results.len() > 1 {
            results
                .sort_unstable_by_key(|r| (r.cx - center_cx).abs().max((r.cz - center_cz).abs()));
        }
        results
    }

    /// Applies a completed mesh result to the GPU indirect draw buffers.
    ///
    /// Called after a background mesh worker finishes building a subchunk.
    /// The method:
    /// 1. Updates the subchunk's index counts and clears its `mesh_dirty` flag
    ///    under a brief write lock.
    /// 2. Uploads the terrain and water meshes to the respective
    ///    `IndirectManager` instances.
    /// 3. Rebuilds vertex-pulling bind groups if an arena moved, and retries
    ///    only a metadata-capacity failure on a later frame.
    ///
    /// Does nothing if the parent chunk has been unloaded since the mesh was
    /// requested.
    pub fn update_subchunk_mesh(&mut self, result: minerust::mesh_loader::MeshResult) {
        // Update CPU-side bookkeeping under a short write lock, then release
        // before touching the GPU buffers to minimize lock contention.
        let commit = Self::apply_mesh_bookkeeping(&mut self.world.write(), &result);
        self.finish_mesh_commit(result, commit);
    }

    /// CPU-side half of a mesh commit, run under the world write lock:
    /// checks that the result is still current and updates the subchunk's
    /// quad counts and dirty flag. Several results share one lock window
    /// (see the mesh upload loop in `update`).
    fn apply_mesh_bookkeeping(
        world: &mut minerust::World,
        result: &minerust::mesh_loader::MeshResult,
    ) -> MeshCommit {
        let (cx, cz, sy) = (result.cx, result.cz, result.sy);
        let Some(chunk) = world.chunks.get_mut(&(cx, cz)) else {
            return MeshCommit::Unloaded; // Chunk was unloaded while the mesh was in flight.
        };
        let subchunk = &mut chunk.subchunks[sy as usize];
        if subchunk.mesh_version != result.mesh_version {
            return MeshCommit::Stale; // A newer block edit or neighbor change invalidated this mesh.
        }
        let aabb = subchunk.aabb;
        let was_rendered = subchunk.num_quads > 0 || subchunk.num_water_quads > 0;
        subchunk.num_quads = result.num_quads;
        subchunk.num_water_quads = result.water.len() as u32;
        subchunk.mesh_dirty = false;
        let is_rendered = subchunk.num_quads > 0 || subchunk.num_water_quads > 0;
        // Whether any other subchunk of the column draws something, for the
        // rendered-column counter.
        let column_other_rendered = chunk.subchunks.iter().enumerate().any(|(other_sy, subchunk)| {
            other_sy != sy as usize && (subchunk.num_quads > 0 || subchunk.num_water_quads > 0)
        });
        MeshCommit::Applied { aabb, was_rendered, is_rendered, column_other_rendered }
    }

    /// GPU half of a mesh commit (no world lock needed).
    fn finish_mesh_commit(&mut self, result: minerust::mesh_loader::MeshResult, commit: MeshCommit) {
        let cx = result.cx;
        let cz = result.cz;
        let sy = result.sy;
        let (aabb_copy, was_rendered, is_rendered, column_other_rendered) = match commit {
            MeshCommit::Unloaded => return,
            MeshCommit::Stale => {
                self.enqueue_dirty_mesh(SubchunkKey {
                    chunk_x: cx,
                    chunk_z: cz,
                    subchunk_y: sy,
                });
                return;
            }
            MeshCommit::Applied { aabb, was_rendered, is_rendered, column_other_rendered } => {
                (aabb, was_rendered, is_rendered, column_other_rendered)
            }
        };

        match (was_rendered, is_rendered) {
            (false, true) => {
                self.subchunks_rendered += 1;
                // A column becomes visible when its first mesh is committed.
                if !column_other_rendered {
                    self.chunks_rendered += 1;
                }
            }
            (true, false) => {
                self.subchunks_rendered = self.subchunks_rendered.saturating_sub(1);
                if !column_other_rendered {
                    self.chunks_rendered = self.chunks_rendered.saturating_sub(1);
                }
            }
            _ => {}
        }

        let key = minerust::render::indirect::SubchunkKey {
            chunk_x: cx,
            chunk_z: cz,
            subchunk_y: sy,
        };

        // Terrain variants were grouped by the mesh worker; this is a pure
        // buffer write.
        let terrain_uploaded = self.indirect_manager.upload_prepared_terrain(
            &self.device,
            &self.queue,
            key,
            &result.prepared_terrain,
        );

        // The worker prepares one merged water range for all distances.
        let water_uploaded = self.water_indirect_manager.upload_subchunk(
            &self.device,
            &self.queue,
            key,
            &result.water,
            &aabb_copy,
        );

        // Compaction relocates every live allocation in an arena. Rebuild the
        // shared records only after both managers have uploaded so terrain and
        // water first_vertex values describe the same allocator generation.
        let metadata_relocated = self.indirect_manager.take_cull_metadata_refresh()
            || self.water_indirect_manager.take_cull_metadata_refresh();
        if metadata_relocated {
            self.indirect_manager
                .refresh_cull_metadata(&self.queue, &self.water_indirect_manager);
        }
        self.indirect_manager.update_cull_subchunk(
            &self.queue,
            key,
            &aabb_copy,
            result.cull_bounds,
            &self.water_indirect_manager,
        );

        // A growing/compacting arena has a new buffer identity. Rebind it before
        // the render pass while retaining every existing subchunk allocation.
        if self.indirect_manager.take_quad_buffer_rebind() {
            let layout = self.render_pipeline.get_bind_group_layout(1);
            self.terrain_quad_bind_group =
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Terrain Quad Vertex Pulling Bind Group"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.indirect_manager.quad_buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self
                                .indirect_manager
                                .subchunk_meta_buffer()
                                .as_entire_binding(),
                        },
                    ],
                });
        }
        if self.water_indirect_manager.take_quad_buffer_rebind() {
            let layout = self.water_pipeline.get_bind_group_layout(1);
            self.water_quad_bind_group =
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Water Quad Vertex Pulling Bind Group"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self
                                .water_indirect_manager
                                .quad_buffer()
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self
                                .indirect_manager
                                .subchunk_meta_buffer()
                                .as_entire_binding(),
                        },
                    ],
                });
        }

        // Upload failure is now reserved for metadata-slot exhaustion; geometry
        // overflow grows or compacts the arena without invalidating the cache.
        if !terrain_uploaded || !water_uploaded {
            let mut world = self.world.write();
            if let Some(chunk) = world.chunks.get_mut(&(cx, cz)) {
                chunk.subchunks[sy as usize].mesh_dirty = true;
            }
            drop(world);
            self.enqueue_dirty_mesh(SubchunkKey {
                chunk_x: cx,
                chunk_z: cz,
                subchunk_y: sy,
            });
        }
    }

    /// Main per-frame update: advances physics, processes input, loads chunks,
    /// builds meshes, and applies world mutations.
    ///
    /// This method coordinates all frame-rate-dependent logic in a deliberate
    /// order to minimize the time the world write-lock is held:
    ///
    /// 1. **Network** – flush incoming packets and send position updates.
    /// 2. **Delta time** – compute `dt`, clamped to 100 ms to survive hitches.
    /// 3. **Chunk streaming** – poll completed chunk generation results,
    ///    nearest-first, under an adaptive commit allowance that keeps the
    ///    commit window near `CHUNK_COMMIT_TARGET_MS`.
    /// 4. **Read-locked snapshot** – run camera physics and collect all
    ///    read-only world queries (raycast, eye-block check) in one pass to
    ///    avoid repeated lock acquisitions.
    /// 5. **Chunk requests** – continue the nearest-first generation scan and
    ///    submit up to `MAX_CHUNKS_PER_FRAME` requests to the loader.
    /// 6. **Digging** – accumulate break progress for the targeted block.
    /// 7. **World write** – insert newly generated chunks, break blocks, and
    ///    evict out-of-range chunks (all in a single write-lock window).
    /// 8. **Mesh uploads** – drain completed mesh results, at least
    ///    `MAX_MESH_COMMITS_PER_FRAME` and up to
    ///    `MAX_MESH_COMMITS_PER_FRAME_CEILING` while the frame has spare time.
    pub fn update(&mut self) {
        let update_start = Instant::now();

        // --- 1. Network ---
        let section_start = Instant::now();
        self.update_network_state();
        self.frame_profile.network_ms = section_start.elapsed().as_secs_f32() * 1000.0;

        // --- 2. Delta time ---
        let now = Instant::now();
        // Cap dt to 100 ms so a single long frame doesn't cause the player to
        // tunnel through terrain or fly out of bounds.
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;

        // Time of day: the slow day cycle plus the `[` / `]` keys.
        self.sun_angle = (self.sun_angle
            + (minerust::SUN_MOVEMENT_SPEED + self.sun_scrub * minerust::SUN_SCRUB_SPEED) * dt)
            .rem_euclid(std::f32::consts::TAU);

        // Paused over a loaded world (pause menu, settings): the game stands
        // still, but chunks keep streaming and meshing, so the world catches
        // up with the render distance slider while the menu is open.
        let paused = self.game_state != GameState::Playing;
        if paused && !self.has_entered_world {
            self.input.jump = false;
            self.highlighted_block = None;
            self.is_underwater = 0.0;
            self.sky_visibility = 1.0;
            self.frame_profile.chunk_poll_ms = 0.0;
            self.frame_profile.physics_snapshot_ms = 0.0;
            self.frame_profile.chunk_requests_ms = 0.0;
            self.frame_profile.chunk_commit_ms = 0.0;
            self.frame_profile.mesh_commit_ms = 0.0;
            self.frame_profile.update_ms = update_start.elapsed().as_secs_f32() * 1000.0;
            return;
        }

        let player_cx = (self.camera.position.x / CHUNK_SIZE as f32).floor() as i32;
        let player_cz = (self.camera.position.z / CHUNK_SIZE as f32).floor() as i32;

        // --- 3. Chunk streaming ---
        let section_start = Instant::now();
        let completed_chunks = self.poll_completed_chunks(player_cx, player_cz);
        self.frame_profile.chunk_poll_ms = section_start.elapsed().as_secs_f32() * 1000.0;

        // --- 4. Read-locked snapshot ---
        // Acquire the read lock once and do all read-only queries inside a
        // single block so the lock is held for the shortest possible time.
        let section_start = Instant::now();
        let snapshot = {
            let world = self.world.read();

            // Only step physics if the 3x3 chunk area around the player is loaded.
            // This prevents falling through the world upon joining or when moving
            // into ungenerated terrain, keeping the player above ground and
            // preventing x-raying from inside solid blocks.
            let mut chunks_loaded = true;
            for cx in (player_cx - 1)..=(player_cx + 1) {
                for cz in (player_cz - 1)..=(player_cz + 1) {
                    if !world.chunks.contains_key(&(cx, cz)) {
                        chunks_loaded = false;
                        break;
                    }
                }
                if !chunks_loaded {
                    break;
                }
            }

            if chunks_loaded && !paused {
                self.camera.update(&*world, dt, &self.input);
            }

            // Raycast whenever the player is actively controlling the camera
            // so the targeted block outline stays visible without requiring a
            // mouse button press.
            let (raycast_result, target_block) = if self.mouse_captured {
                let raycast = self.camera.raycast(&*world, 5.0);
                if let Some(hit) = raycast {
                    let block = world.get_block(hit.block[0], hit.block[1], hit.block[2]);
                    (raycast, Some(block))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

            // Check which block the camera eye is inside (used for the
            // underwater post-process effect).
            let eye_pos = self.camera.eye_position();
            let eye_block = world.get_block(
                eye_pos.x.floor() as i32,
                eye_pos.y.floor() as i32,
                eye_pos.z.floor() as i32,
            );
            let mut sky_visibility = world.sky_visibility_at(
                eye_pos.x.floor() as i32,
                eye_pos.y.floor() as i32,
                eye_pos.z.floor() as i32,
            );
            if eye_block.is_solid_opaque() {
                sky_visibility = 0.0;
            }

            WorldSnapshot {
                raycast_result,
                target_block,
                eye_block,
                sky_visibility,
            }
        }; // Read lock released here.
        self.frame_profile.physics_snapshot_ms = section_start.elapsed().as_secs_f32() * 1000.0;

        self.input.jump = false;

        // Drops are simulated after camera physics, so distance tests use the
        // player's current position and terrain is only read-locked briefly.
        if !paused {
            self.update_item_entities(dt);
        }

        self.highlighted_block = snapshot
            .raycast_result
            .map(|hit| (hit.block[0], hit.block[1], hit.block[2]));

        // --- 5. Chunk requests ---
        // Visit a reusable near-to-far order, continuing where the previous
        // frame stopped. Polled results are already on their way into World.
        let section_start = Instant::now();
        {
            let world = self.world.read();
            // A set keeps the per-candidate test O(1): the scan can visit
            // thousands of positions per frame and the commit budget now
            // allows a correspondingly large batch.
            let completed_keys: FxHashSet<(i32, i32)> =
                completed_chunks.iter().map(|r| (r.cx, r.cz)).collect();
            self.chunk_loader.request_missing_chunks(
                (player_cx, player_cz),
                MAX_CHUNKS_PER_FRAME,
                |cx, cz| world.chunks.contains_key(&(cx, cz)) || completed_keys.contains(&(cx, cz)),
            );
        }
        self.frame_profile.chunk_requests_ms = section_start.elapsed().as_secs_f32() * 1000.0;

        // --- 6. Digging ---
        let mut write_ops = WorldWriteOps {
            completed_chunks: completed_chunks
                .into_iter()
                // A chunk can finish long after the player has moved away.
                // Its pending entry was already released by `poll_results`, so
                // discard it here instead of inserting, dirtying, meshing, and
                // immediately evicting a column outside the current radius.
                .filter(|result| {
                    (result.cx - player_cx).abs() <= minerust::generation_distance()
                        && (result.cz - player_cz).abs() <= minerust::generation_distance()
                })
                .map(|result| (result.cx, result.cz, result.chunk))
                .collect(),
            block_break: None,
            block_places: Vec::new(),
            mark_dirty: Vec::new(),
        };
        let mut lighting_changes = Vec::new();

        self.digging.instant_cooldown = (self.digging.instant_cooldown - dt).max(0.0);
        if self.input.left_mouse {
            if let Some(target_block) = snapshot.target_block {
                if let Some(hit) = snapshot.raycast_result {
                    let target = (hit.block[0], hit.block[1], hit.block[2]);
                    let (bx, by, bz) = target;
                    let break_time = target_block.break_time();

                    if self.digging.instant_break {
                        // Testing mode: break at once (never bedrock), then
                        // wait a moment so a held button doesn't tunnel.
                        if self.digging.instant_cooldown <= 0.0
                            && !matches!(target_block, BlockType::Air | BlockType::Bedrock)
                        {
                            write_ops.block_break = Some((bx, by, bz));
                            write_ops.mark_dirty.push((bx, by, bz));
                            self.spawn_block_drop(target_block, bx, by, bz);
                            self.digging.instant_cooldown = minerust::DiggingState::INSTANT_BREAK_INTERVAL;
                        }
                        self.digging.target = None;
                        self.digging.progress = 0.0;
                    } else if break_time.is_finite() && break_time > 0.0 {
                        if self.digging.target == Some(target) {
                            // Continue accumulating break progress on the same block.
                            self.digging.progress += dt;
                            if self.digging.progress >= break_time {
                                // Block fully broken — schedule removal.
                                write_ops.block_break = Some((bx, by, bz));
                                write_ops.mark_dirty.push((bx, by, bz));
                                self.spawn_block_drop(target_block, bx, by, bz);
                                self.digging.target = None;
                                self.digging.progress = 0.0;
                            }
                        } else {
                            // Player switched to a different block; reset progress.
                            self.digging.target = Some(target);
                            self.digging.progress = 0.0;
                            self.digging.break_time = break_time;
                        }
                    }
                }
            } else {
                // Mouse held but no block targeted (e.g. looking at sky).
                self.digging.target = None;
                self.digging.progress = 0.0;
            }
        } else {
            // Left mouse released — cancel any in-progress dig.
            self.digging.target = None;
            self.digging.progress = 0.0;
            self.digging.instant_cooldown = 0.0;
        }

        let mut placed_from_inventory = false;
        if let Some((px, py, pz, block_to_place)) =
            self.update_held_block_placement(snapshot.raycast_result, dt)
        {
            write_ops.block_places.push((px, py, pz, block_to_place));
            write_ops.mark_dirty.push((px, py, pz));
            placed_from_inventory = true;
        }

        // --- 7. World write ---
        // Batch all mutations into a single write-lock window to minimize
        // contention with background generation and mesh threads.
        let section_start = Instant::now();
        let broke_block = write_ops.block_break.is_some();
        // Detail models (torches, ladders) that lost their support this frame.
        let mut detached_models: Vec<(BlockType, i32, i32, i32)> = Vec::new();
        if !write_ops.completed_chunks.is_empty()
            || write_ops.block_break.is_some()
            || !write_ops.block_places.is_empty()
            || !write_ops.mark_dirty.is_empty()
        {
            let mut world = self.world.write();

            let mut newly_inserted_chunks = Vec::new();
            for (cx, cz, chunk) in write_ops.completed_chunks {
                world.insert_chunk(cx, cz, chunk);
                newly_inserted_chunks.push((cx, cz));
            }

            // A subchunk can only be meshed once all eight neighbouring
            // columns are present, and its snapshot spans the full 3x3
            // neighbourhood.  Marking every subchunk of all nine columns dirty
            // for each inserted chunk used to enqueue thousands of jobs that
            // were immediately discarded as not-ready.  Instead, only columns
            // affected by this commit that are now fully surrounded are
            // invalidated; a column that still waits for another neighbour is
            // picked up automatically when that missing chunk is inserted.
            let mut dirty_meshes = Vec::new();
            if !newly_inserted_chunks.is_empty() {
                let mut affected_columns = FxHashSet::default();
                for &(cx, cz) in &newly_inserted_chunks {
                    for dx in -1..=1 {
                        for dz in -1..=1 {
                            affected_columns.insert((cx + dx, cz + dz));
                        }
                    }
                }
                for (cx, cz) in affected_columns {
                    let ready = (-1..=1).all(|dx| {
                        (-1..=1).all(|dz| world.chunks.contains_key(&(cx + dx, cz + dz)))
                    });
                    if !ready {
                        continue;
                    }
                    let Some(chunk) = world.chunks.get_mut(&(cx, cz)) else {
                        continue;
                    };
                    for sy in 0..NUM_SUBCHUNKS {
                        let subchunk = &mut chunk.subchunks[sy as usize];
                        if subchunk.is_empty {
                            continue;
                        }
                        subchunk.mark_mesh_dirty();
                        dirty_meshes.push(SubchunkKey {
                            chunk_x: cx,
                            chunk_z: cz,
                            subchunk_y: sy,
                        });
                    }
                }
            }

            if let Some((bx, by, bz)) = write_ops.block_break {
                let old_block = world.get_block(bx, by, bz);
                world.set_block_player(bx, by, bz, BlockType::Air);
                lighting_changes.push((bx, by, bz, old_block, BlockType::Air));
                if let Some(tx) = &self.network_tx {
                    let _ = tx.send(crate::multiplayer::protocol::Packet::BlockChange {
                        x: bx,
                        y: by,
                        z: bz,
                        block_type: BlockType::Air.id(),
                    });
                }
                // Torches, ladders and crystals resting on the broken block
                // drop with it.
                for (dx, dy, dz) in [(0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)] {
                    let (nx, ny, nz) = (bx + dx, by + dy, bz + dz);
                    let neighbor = world.get_block(nx, ny, nz);
                    if !neighbor.is_model()
                        || !neighbor.facing().rests_on(neighbor.attach(), -dx, -dy, -dz)
                    {
                        continue;
                    }
                    world.set_block_player(nx, ny, nz, BlockType::Air);
                    lighting_changes.push((nx, ny, nz, neighbor, BlockType::Air));
                    write_ops.mark_dirty.push((nx, ny, nz));
                    detached_models.push((neighbor, nx, ny, nz));
                    if let Some(tx) = &self.network_tx {
                        let _ = tx.send(crate::multiplayer::protocol::Packet::BlockChange {
                            x: nx,
                            y: ny,
                            z: nz,
                            block_type: BlockType::Air.id(),
                        });
                    }
                }
            }

            for (px, py, pz, block_to_place) in std::mem::take(&mut write_ops.block_places) {
                let old_block = world.get_block(px, py, pz);
                let covered_grass = block_to_place != BlockType::Air
                    && !block_to_place.is_water()
                    && !block_to_place.is_model()
                    && py > 0
                    && world.get_block(px, py - 1, pz) == BlockType::Grass;

                world.set_block_player(px, py, pz, block_to_place);
                lighting_changes.push((px, py, pz, old_block, block_to_place));
                if covered_grass {
                    write_ops.mark_dirty.push((px, py - 1, pz));
                }

                if let Some(tx) = &self.network_tx {
                    let _ = tx.send(crate::multiplayer::protocol::Packet::BlockChange {
                        x: px,
                        y: py,
                        z: pz,
                        block_type: block_to_place.id(),
                    });

                    if covered_grass {
                        let _ = tx.send(crate::multiplayer::protocol::Packet::BlockChange {
                            x: px,
                            y: py - 1,
                            z: pz,
                            block_type: BlockType::Dirt.id(),
                        });
                    }
                }
            }

            let unloaded =
                world.unload_chunks_around_player(self.camera.position.x, self.camera.position.z);
            let removed_columns_rendered = unloaded.rendered_columns;
            let removed_subchunks_rendered = unloaded.rendered_subchunks;
            let removed_chunks = unloaded.chunks;

            drop(world); // Release the write lock before GPU work.

            self.chunks_rendered = self
                .chunks_rendered
                .saturating_sub(removed_columns_rendered);
            self.subchunks_rendered = self
                .subchunks_rendered
                .saturating_sub(removed_subchunks_rendered);

            if !newly_inserted_chunks.is_empty() || !removed_chunks.is_empty() {
                self.visible_chunk_columns_dirty = true;
            }

            self.remove_chunk_gpu_data(&removed_chunks);
            for key in dirty_meshes {
                self.enqueue_dirty_mesh(key);
            }
        }
        // Cost of the batch commit window: this is what the adaptive chunk
        // commit allowance reacts to on the next frame.
        self.frame_profile.chunk_commit_ms = section_start.elapsed().as_secs_f32() * 1000.0;
        for (block, x, y, z) in detached_models {
            self.spawn_block_drop(block, x, y, z);
        }
        // Placement is committed above before touching the selected stack.
        // `update_held_block_placement` only yields a block backed by it.
        if placed_from_inventory {
            debug_assert!(self.inventory.selected_stack().is_some());
            let _ = self.inventory.consume_selected(1);
            self.hotbar_dirty = true;
        }
        if broke_block
            && self
                .inventory
                .damage_selected_tool(minerust::item_registry())
        {
            self.hotbar_dirty = true;
        }

        // Dirty-marking runs outside the write-lock window above to avoid
        // holding the lock across the full neighbor scan.
        let player_dirty_blocks = write_ops.mark_dirty;
        self.mark_block_changes_dirty(&player_dirty_blocks, &lighting_changes);
        self.rebuild_player_dirty_meshes_now(&player_dirty_blocks);

        // --- 7b. Dynamic water ---
        if !paused {
            self.update_fluids(dt);
        }

        // Update the underwater post-process uniform.
        self.is_underwater = if snapshot.eye_block.is_water() {
            1.0
        } else {
            0.0
        };
        let sky_blend = 1.0 - (-dt * 8.0).exp();
        self.sky_visibility += (snapshot.sky_visibility - self.sky_visibility) * sky_blend;

        self.update_coords_ui();

        // --- 8. Mesh uploads ---
        // Workers deliver fully prepared geometry, so a commit is little more
        // than a buffer write. Keep a per-frame floor so streaming always
        // progresses, but let spare time drain a large backlog.
        //
        // Mesh workers read-lock the world while they copy a snapshot,
        // usually for ~0.3 ms but occasionally for several milliseconds when
        // a worker is descheduled. Waiting for the write lock once per result
        // turned those into multi-millisecond frame spikes, so results are
        // committed in small batches that share one bounded lock attempt;
        // a batch that cannot get the lock in time waits for the next frame.
        let section_start = Instant::now();
        let mut committed = 0;
        let mut batch = Vec::with_capacity(MESH_COMMIT_BATCH);
        'commit: while committed < MAX_MESH_COMMITS_PER_FRAME_CEILING
            && (committed < MAX_MESH_COMMITS_PER_FRAME
                || section_start.elapsed() < MESH_COMMIT_BUDGET)
        {
            while batch.len() < MESH_COMMIT_BATCH
                && committed + batch.len() < MAX_MESH_COMMITS_PER_FRAME_CEILING
            {
                let next = self
                    .deferred_mesh_results
                    .pop_front()
                    .or_else(|| self.mesh_loader.poll_result());
                let Some(result) = next else {
                    break;
                };
                batch.push(result);
            }
            if batch.is_empty() {
                break;
            }
            let commits: Vec<MeshCommit> = {
                let Some(mut world) = self.world.try_write_for(MESH_COMMIT_LOCK_WAIT) else {
                    // Keep the order: these go back in front of the queue.
                    for result in batch.drain(..).rev() {
                        self.deferred_mesh_results.push_front(result);
                    }
                    break 'commit;
                };
                batch
                    .iter()
                    .map(|result| Self::apply_mesh_bookkeeping(&mut world, result))
                    .collect()
            };
            for (result, commit) in batch.drain(..).zip(commits) {
                self.finish_mesh_commit(result, commit);
                committed += 1;
            }
        }
        self.frame_profile.mesh_commit_ms = section_start.elapsed().as_secs_f32() * 1000.0;
        self.frame_profile.update_ms = update_start.elapsed().as_secs_f32() * 1000.0;
    }

    /// Advances dynamic water at a fixed tick rate and rebuilds the meshes
    /// its changes touch.
    fn update_fluids(&mut self, dt: f32) {
        use minerust::world::fluid::FLUID_TICK_SECONDS;
        // TEMP-WATER-DEMO-BEGIN
        if std::env::var("MINERUST_WATER_DEMO").is_ok() {
            use std::sync::atomic::{AtomicBool, Ordering};
            static DONE: AtomicBool = AtomicBool::new(false);
            static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            let start = *START.get_or_init(Instant::now);
            if !DONE.load(Ordering::Relaxed) && start.elapsed().as_secs_f32() > 5.0 {
                DONE.store(true, Ordering::Relaxed);
                let mut world = self.world.write();
                let ground = |world: &minerust::World, x: i32, z: i32| {
                    (0..minerust::constants::WORLD_HEIGHT).rev().find(|&y| {
                        let b = world.get_block(x, y, z);
                        b.is_solid() && !b.is_leaves() && !b.is_log() && b != BlockType::Cactus
                    })
                };
                let (cx, cz) = (self.camera.position.x as i32, self.camera.position.z as i32);
                let mut best = (cx, cz, 0);
                for x in cx - 24..=cx + 24 {
                    for z in cz - 24..=cz + 24 {
                        if let Some(y) = ground(&world, x, z) {
                            if y > best.2 {
                                best = (x, z, y);
                            }
                        }
                    }
                }
                let (hx, hz, hy) = best;
                world.set_block_player(hx, hy + 1, hz, BlockType::Water);
                let off: i32 = std::env::var("MINERUST_WATER_DEMO")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(12);
                let (ex, ez) = (hx + off, hz + off / 2);
                let ey = hy + 8;
                world.set_block(ex, ey - 1, ez, BlockType::Stone);
                drop(world);
                self.camera.position = Vec3::new(ex as f32 + 0.5, ey as f32 + 0.1, ez as f32 + 0.5);
                let eye = self.camera.eye_position();
                let d = Vec3::new(hx as f32 + 0.5, hy as f32 - 6.0, hz as f32 + 0.5) - eye;
                self.camera.yaw = d.z.atan2(d.x);
                self.camera.pitch = (d.y / d.length()).asin();
                eprintln!(
                    "WATER DEMO source at {hx},{} ,{hz}; camera {ex},{ey},{ez}",
                    hy + 1
                );
            }
        }
        // TEMP-WATER-DEMO-END
        self.fluid_tick_accum += dt;
        if self.fluid_tick_accum < FLUID_TICK_SECONDS {
            return;
        }
        // One tick per frame at most; a long stall does not trigger a burst.
        self.fluid_tick_accum =
            (self.fluid_tick_accum - FLUID_TICK_SECONDS).min(FLUID_TICK_SECONDS);
        let changed = self.world.write().tick_fluids();
        if changed.is_empty() {
            return;
        }

        let changed_positions: Vec<_> = changed.iter().map(|&(x, y, z, _, _)| (x, y, z)).collect();
        let mut geometry_keys = Vec::new();
        for &(x, y, z) in &changed_positions {
            Self::collect_affected_subchunk_keys(x, y, z, &mut geometry_keys);
        }
        geometry_keys.sort_unstable();
        geometry_keys.dedup();

        self.mark_block_changes_dirty(&changed_positions, &changed);
        // Small streams are rebuilt right away so the water visibly moves
        // every tick; floods fall back to the asynchronous mesh workers.
        if geometry_keys.len() <= MAX_SYNC_FLUID_REMESHES {
            self.rebuild_player_dirty_meshes_now(&changed_positions);
        }
    }

    /// Removes all GPU terrain and water mesh data for the given chunk columns.
    ///
    /// Iterates over every subchunk slot in each column and calls
    /// `remove_subchunk` on both indirect managers, zeroing the corresponding
    /// metadata slots so the GPU culling pass stops issuing draw calls for them.
    fn remove_chunk_gpu_data(&mut self, removed_chunks: &[(i32, i32)]) {
        for &(cx, cz) in removed_chunks {
            for sy in 0..NUM_SUBCHUNKS {
                let key = minerust::render::indirect::SubchunkKey {
                    chunk_x: cx,
                    chunk_z: cz,
                    subchunk_y: sy,
                };
                self.indirect_manager.remove_subchunk(&self.queue, key);
                self.water_indirect_manager
                    .remove_subchunk(&self.queue, key);
                // Both geometry allocations are gone; remove their shared cull record.
                self.indirect_manager.remove_cull_subchunk(&self.queue, key);
            }
        }
    }

    /// Invalidates only mesh regions whose baked light can depend on this
    /// block. Emission changes are bounded by the solver radius. Changes to
    /// light transport also affect the sky column below the edit, but only
    /// down to the next opaque block (plus the spread radius).
    pub(super) fn mark_block_changes_dirty(
        &mut self,
        geometry_positions: &[(i32, i32, i32)],
        changes: &[(i32, i32, i32, BlockType, BlockType)],
    ) {
        use minerust::world::skylight::{LIGHT_PAD, medium};

        let mut regions = FxHashSet::default();
        let mut geometry = Vec::with_capacity(geometry_positions.len() * 7);
        for &(x, y, z) in geometry_positions {
            Self::collect_affected_subchunk_keys(x, y, z, &mut geometry);
        }

        regions.extend(geometry);
        {
            let world = self.world.read();
            for &(x, y, z, old_block, new_block) in changes {
                if !(0..minerust::constants::WORLD_HEIGHT).contains(&y) {
                    continue;
                }
                let medium_changed = medium(old_block) != medium(new_block);
                let emission_changed =
                    old_block.light_emission_color() != new_block.light_emission_color();
                if !medium_changed && !emission_changed {
                    continue;
                }

                if emission_changed {
                    Self::collect_subchunks_in_light_region(
                        x,
                        y - LIGHT_PAD,
                        y + LIGHT_PAD,
                        z,
                        LIGHT_PAD,
                        &mut regions,
                    );
                }
                if medium_changed {
                    // A changed blocker can alter paths from nearby emitters
                    // as far as two solver radii away.
                    let block_reach = LIGHT_PAD * 2;
                    Self::collect_subchunks_in_light_region(
                        x,
                        y - block_reach,
                        y + block_reach,
                        z,
                        block_reach,
                        &mut regions,
                    );

                    // Direct sky changes below the edit stop at the next
                    // opaque cell; the solver radius covers light spreading
                    // around that boundary.
                    let sky_bottom = (0..y)
                        .rev()
                        .find(|&scan_y| world.get_block(x, scan_y, z).is_solid_opaque())
                        .map_or(0, |barrier_y| (barrier_y - LIGHT_PAD).max(0));
                    Self::collect_subchunks_in_light_region(
                        x,
                        sky_bottom,
                        y + LIGHT_PAD,
                        z,
                        LIGHT_PAD,
                        &mut regions,
                    );
                }
            }
        }
        self.mark_mesh_regions_dirty(regions);
    }

    fn mark_mesh_regions_dirty(&mut self, regions: FxHashSet<(i32, i32, i32)>) {
        let mut queued = Vec::with_capacity(regions.len());
        {
            let mut world = self.world.write();
            for (cx, cz, sy) in regions {
                let Some(subchunk) = world
                    .chunks
                    .get_mut(&(cx, cz))
                    .and_then(|chunk| chunk.subchunks.get_mut(sy as usize))
                else {
                    continue;
                };
                if subchunk.is_empty {
                    continue;
                }
                subchunk.mark_mesh_dirty();
                queued.push(SubchunkKey {
                    chunk_x: cx,
                    chunk_z: cz,
                    subchunk_y: sy,
                });
            }
        }
        for key in queued {
            self.enqueue_dirty_mesh(key);
        }
    }

    fn collect_subchunks_in_light_region(
        x: i32,
        min_y: i32,
        max_y: i32,
        z: i32,
        horizontal_reach: i32,
        out: &mut FxHashSet<(i32, i32, i32)>,
    ) {
        let world_height = minerust::constants::WORLD_HEIGHT;
        if max_y < 0 || min_y >= world_height {
            return;
        }
        let min_y = min_y.max(0);
        let max_y = max_y.min(world_height - 1);
        let min_sy = min_y.div_euclid(SUBCHUNK_HEIGHT);
        let max_sy = max_y.div_euclid(SUBCHUNK_HEIGHT).min(NUM_SUBCHUNKS - 1);
        for cx in (x - horizontal_reach).div_euclid(CHUNK_SIZE)
            ..=(x + horizontal_reach).div_euclid(CHUNK_SIZE)
        {
            for cz in (z - horizontal_reach).div_euclid(CHUNK_SIZE)
                ..=(z + horizontal_reach).div_euclid(CHUNK_SIZE)
            {
                for sy in min_sy..=max_sy {
                    out.insert((cx, cz, sy));
                }
            }
        }
    }

    pub(super) fn rebuild_player_dirty_meshes_now(&mut self, dirty_blocks: &[(i32, i32, i32)]) {
        if dirty_blocks.is_empty() {
            return;
        }

        let mut subchunks = Vec::with_capacity(dirty_blocks.len() * 7);
        for &(x, y, z) in dirty_blocks {
            Self::collect_affected_subchunk_keys(x, y, z, &mut subchunks);
        }
        subchunks.sort_unstable();
        subchunks.dedup();

        for (cx, cz, sy) in subchunks {
            let snapshot = {
                let world = self.world.read();
                let Some(chunk) = world.chunks.get(&(cx, cz)) else {
                    continue;
                };
                let Some(subchunk) = chunk.subchunks.get(sy as usize) else {
                    continue;
                };
                if !subchunk.mesh_dirty {
                    continue;
                }
                world.snapshot_subchunk_mesh(cx, cz, sy)
            };

            let Some(snapshot) = snapshot else {
                continue;
            };

            let meshes = minerust::World::build_subchunk_mesh_from_snapshot(&snapshot);
            self.update_subchunk_mesh(minerust::mesh_loader::MeshResult::from_meshes(
                cx,
                cz,
                sy,
                snapshot.mesh_version,
                meshes,
            ));
        }
    }

    fn collect_affected_subchunk_keys(x: i32, y: i32, z: i32, out: &mut Vec<(i32, i32, i32)>) {
        let cx = x.div_euclid(CHUNK_SIZE);
        let cz = z.div_euclid(CHUNK_SIZE);
        let sy = y.div_euclid(SUBCHUNK_HEIGHT);
        if !(0..NUM_SUBCHUNKS).contains(&sy) {
            return;
        }

        out.push((cx, cz, sy));

        let lx = x.rem_euclid(CHUNK_SIZE);
        let lz = z.rem_euclid(CHUNK_SIZE);
        let ly = y.rem_euclid(SUBCHUNK_HEIGHT);

        if lx == 0 {
            out.push((cx - 1, cz, sy));
        }
        if lx == CHUNK_SIZE - 1 {
            out.push((cx + 1, cz, sy));
        }
        if lz == 0 {
            out.push((cx, cz - 1, sy));
        }
        if lz == CHUNK_SIZE - 1 {
            out.push((cx, cz + 1, sy));
        }
        if ly == 0 && sy > 0 {
            out.push((cx, cz, sy - 1));
        }
        if ly == SUBCHUNK_HEIGHT - 1 && sy < NUM_SUBCHUNKS - 1 {
            out.push((cx, cz, sy + 1));
        }
    }

    /// Forwards all pending network events to the multiplayer subsystem.
    ///
    /// Sends the local player's current position, yaw, and pitch, processes
    /// incoming state updates from remote players, and handles lobby/game-state
    /// transitions.  Called at the very start of each frame so network state is
    /// fresh before any physics or world queries run.
    fn update_network_state(&mut self) {
        let (new_seed, block_changes) = update_network(
            &mut self.my_player_id,
            &self.camera.position,
            self.camera.yaw,
            self.camera.pitch,
            &mut self.last_position_send,
            &self.network_tx,
            &mut self.network_rx,
            &mut self.remote_players,
            &mut self.game_state,
            &mut self.mouse_captured,
            &self.window,
        );

        if let Some(seed) = new_seed {
            self.has_entered_world = true;
            // Apply new world seed from server
            {
                let mut world_lock = self.world.write();
                *world_lock = minerust::World::new_empty_with_seed(seed);

                // Spawning inside terrain causes "ghost chunk" x-ray glitches because
                // face-culling hides all geometry. Move the local player to the surface
                // of the nearest chunks at spawn if we are switching servers.
                // We fallback to Y=255.0 to allow gravity to pull them down safely.
                self.camera.position =
                    glam::Vec3::new(0.0, minerust::constants::WORLD_HEIGHT as f32 - 1.0, 0.0);
            }
            // Clear rendering buffers and loaders to match the empty world
            self.chunk_loader = minerust::ChunkLoader::new(seed);
            self.mesh_loader =
                minerust::MeshLoader::new(self.world.clone(), minerust::get_mesh_worker_count());
        self.deferred_mesh_results.clear();
        self.post.reset_history();
            self.dirty_mesh_queue.clear();
            self.dirty_mesh_queued.clear();
            self.chunks_rendered = 0;
            self.subchunks_rendered = 0;
            self.indirect_manager.clear_gpu_data(&self.queue);
            self.water_indirect_manager.clear_gpu_data(&self.queue);
            self.hiz_valid = false;
            self.visible_chunk_columns.clear();
            self.visible_chunk_cache_center = (i32::MIN, i32::MIN);
            self.visible_chunk_columns_dirty = true;
        }

        if !block_changes.is_empty() {
            let mut geometry_positions = Vec::with_capacity(block_changes.len());
            let mut lighting_changes = Vec::with_capacity(block_changes.len());
            let mut world = self.world.write();
            for (bx, by, bz, block_type) in block_changes {
                let bt = BlockType::from_u8(block_type);
                let old_block = world.get_block(bx, by, bz);
                world.set_block_player(bx, by, bz, bt);
                geometry_positions.push((bx, by, bz));
                lighting_changes.push((bx, by, bz, old_block, bt));
            }
            drop(world);
            self.mark_block_changes_dirty(&geometry_positions, &lighting_changes);
        }
    }
}

/// Results of a mesh commit batch with more than this many entries hold the
/// world write lock longer than a mesh worker's snapshot copy.
const MESH_COMMIT_BATCH: usize = 8;
/// Longest the main thread waits for the world write lock to commit meshes
/// before deferring them to the next frame. A normal mesh snapshot (the
/// lock's readers) takes ~0.3 ms.
const MESH_COMMIT_LOCK_WAIT: std::time::Duration = std::time::Duration::from_micros(600);

/// Outcome of the locked half of a mesh commit.
enum MeshCommit {
    Unloaded,
    Stale,
    Applied {
        aabb: minerust::render::frustum::AABB,
        was_rendered: bool,
        is_rendered: bool,
        column_other_rendered: bool,
    },
}
