use crate::constants::MAX_PENDING_MESHES;
use crate::render::indirect::{CullBounds, PreparedTerrain};
use crate::render::quad::PackedQuad;
use crate::world::World;
use crate::world::skylight::LightScratch;
use crate::world::terrain::{SubchunkMeshSnapshot, SubchunkMeshes};
use crossbeam_channel::{Receiver, Sender, bounded};
use rustc_hash::FxHashSet;
use std::sync::Arc;
use std::thread;

/// A request to build the terrain and water meshes for one subchunk.
pub struct MeshRequest {
    /// X coordinate of the parent chunk column (in chunk units).
    pub cx: i32,
    /// Z coordinate of the parent chunk column (in chunk units).
    pub cz: i32,
    /// Vertical index of the subchunk within its chunk column.
    pub sy: i32,
}

/// The completed mesh data produced by a worker thread for one subchunk.
///
/// Everything the main thread needs is already prepared here: terrain quads
/// are grouped by draw variant, culling bounds are computed and the near/far
/// water sets are merged. Committing a result is therefore limited to GPU
/// buffer writes.
pub struct MeshResult {
    /// X coordinate of the parent chunk column (in chunk units).
    pub cx: i32,
    /// Z coordinate of the parent chunk column (in chunk units).
    pub cz: i32,
    /// Vertical index of the subchunk within its chunk column.
    pub sy: i32,
    /// Mesh-input revision captured with the world snapshot used for this mesh.
    pub mesh_version: u64,
    /// Terrain quads grouped by draw variant, with their near/far/LOD ranges.
    pub prepared_terrain: PreparedTerrain,
    /// Exact geometry extents for the GPU culling pass.
    pub cull_bounds: CullBounds,
    /// Near water quads followed by the merged far set.
    pub water: Vec<PackedQuad>,
    /// Number of leading quads in [`Self::water`] that carry wave detail.
    pub water_detail: u32,
    /// Near opaque terrain quads, used for CPU-side visibility accounting.
    pub num_quads: u32,
}

impl MeshResult {
    /// Prepares freshly meshed geometry for upload.
    ///
    /// This is the only place that groups terrain variants, computes culling
    /// bounds and merges the water sets, so mesh workers and the synchronous
    /// player-edit path produce identical results.
    pub fn from_meshes(
        cx: i32,
        cz: i32,
        sy: i32,
        mesh_version: u64,
        meshes: SubchunkMeshes,
    ) -> Self {
        let cull_bounds = CullBounds::from_mesh(
            &meshes.terrain,
            &meshes.terrain_far,
            &meshes.terrain_lod,
            &meshes.water,
            &meshes.water_far,
        );
        let prepared_terrain =
            PreparedTerrain::new(&meshes.terrain, &meshes.terrain_far, &meshes.terrain_lod);
        let num_quads = meshes.terrain.len() as u32;
        let water_detail = meshes.water.len() as u32;
        let mut water = meshes.water;
        // An empty near set means the subchunk draws no water at all; the
        // merged far quads would have nothing to stand in for.
        if water_detail > 0 {
            water.extend_from_slice(&meshes.water_far);
        }
        Self {
            cx,
            cz,
            sy,
            mesh_version,
            prepared_terrain,
            cull_bounds,
            water,
            water_detail,
            num_quads,
        }
    }
}

/// Completion message sent by a mesh worker.  A request must produce one of
/// these messages even when its chunk was evicted before the worker obtained a
/// snapshot: otherwise its key would remain in [`MeshLoader::pending`] forever.
enum MeshJobResult {
    Built(MeshResult),
    Cancelled { cx: i32, cz: i32, sy: i32 },
}

/// Asynchronous mesh-building system backed by a fixed pool of worker threads.
///
/// The main thread submits [`MeshRequest`]s via [`request_mesh`] and collects
/// finished [`MeshResult`]s by calling [`poll_result`] once per frame.  A
/// `pending` set prevents the same subchunk from being queued more than once
/// at a time.
///
/// # Channel capacities
/// Both the request and result channels are bounded to 256 entries.  If the
/// request channel is full, [`request_mesh`] silently drops the request; the
/// caller is expected to retry on a future frame.
pub struct MeshLoader {
    /// Sending half of the request channel shared with all worker threads.
    request_tx: Sender<MeshRequest>,
    /// Receiving half of the result channel; workers write completed meshes here.
    result_rx: Receiver<MeshJobResult>,
    /// Set of subchunk keys `(cx, cz, sy)` that have been queued but not yet
    /// collected, used to deduplicate in-flight requests.
    pending: FxHashSet<(i32, i32, i32)>,
}

impl MeshLoader {
    /// Creates a `MeshLoader` and spawns `worker_count` background mesh-builder threads.
    ///
    /// Each worker receives requests from a shared bounded channel, acquires a
    /// read lock on `world` to build the mesh, then sends the result back on a
    /// second bounded channel.  Workers exit cleanly when the request channel is
    /// dropped (i.e. when the `MeshLoader` itself is dropped).
    ///
    /// # Panics
    /// Panics if any worker thread cannot be spawned.
    pub fn new(world: Arc<parking_lot::RwLock<World>>, worker_count: usize) -> Self {
        let (request_tx, request_rx) = bounded::<MeshRequest>(MAX_PENDING_MESHES);
        let (result_tx, result_rx) = bounded::<MeshJobResult>(MAX_PENDING_MESHES);

        for i in 0..worker_count {
            let rx = request_rx.clone();
            let tx = result_tx.clone();
            let world = Arc::clone(&world);

            thread::Builder::new()
                .name(format!("mesh-worker-{}", i))
                .spawn(move || {
                    // One snapshot and one light scratch per worker: both are
                    // refilled for every request, so the region-sized buffers
                    // are allocated once per thread instead of once per job.
                    let mut snapshot = SubchunkMeshSnapshot::default();
                    let mut light_scratch = LightScratch::new();
                    // Block until a request arrives; exit when the sender is dropped.
                    while let Ok(req) = rx.recv() {
                        let filled = {
                            // Hold the read lock only while copying the padded
                            // block cache needed for meshing.
                            let world_read = world.read();
                            world_read.fill_mesh_snapshot(req.cx, req.cz, req.sy, &mut snapshot)
                        };

                        let result = if filled {
                            let meshes = World::build_subchunk_mesh_from_snapshot_with(
                                &snapshot,
                                &mut light_scratch,
                            );
                            MeshJobResult::Built(MeshResult::from_meshes(
                                req.cx,
                                req.cz,
                                req.sy,
                                snapshot.mesh_version,
                                meshes,
                            ))
                        } else {
                            MeshJobResult::Cancelled {
                                cx: req.cx,
                                cz: req.cz,
                                sy: req.sy,
                            }
                        };

                        if tx.send(result).is_err() {
                            // The result receiver has been dropped — the
                            // MeshLoader is shutting down, so exit the loop.
                            break;
                        }
                    }
                })
                .expect("Failed to spawn mesh worker");
        }

        Self {
            request_tx,
            result_rx,
            pending: FxHashSet::default(),
        }
    }

    /// Enqueues a mesh-build request for the subchunk at `(cx, cz, sy)` and
    /// returns whether the request is accepted (or was already in flight).
    ///
    /// Does nothing if the subchunk is already in the pending set, preventing
    /// redundant in-flight work for the same subchunk.
    ///
    /// If the request channel is currently full the request is dropped and a
    /// warning is logged; the caller should retry on a future frame.  The
    /// subchunk is intentionally *not* added to `pending` in this case so that
    /// the next call for the same key can attempt to enqueue it again.
    pub fn request_mesh(&mut self, cx: i32, cz: i32, sy: i32) -> bool {
        let key = (cx, cz, sy);
        if self.pending.contains(&key) {
            return true;
        }
        if self.pending.len() >= MAX_PENDING_MESHES {
            return false;
        }
        match self.request_tx.try_send(MeshRequest { cx, cz, sy }) {
            Ok(_) => {
                self.pending.insert(key);
                true
            }
            Err(_) => {
                // The request channel is full. The subchunk is intentionally
                // not inserted into `pending` here so the caller can retry it
                // on the next frame once the workers drain the backlog.
                //log(crate::logger::LogLevel::Warning, &format!("Mesh request channel full — dropping request for subchunk ({cx}, {cz}, {sy})"));
                false
            }
        }
    }

    /// Returns the next completed mesh result without blocking, or `None` if
    /// no built results are currently available.
    ///
    /// Removes the corresponding entry from the pending set so the subchunk
    /// can be re-requested later if needed.
    pub fn poll_result(&mut self) -> Option<MeshResult> {
        while let Ok(result) = self.result_rx.try_recv() {
            match result {
                MeshJobResult::Built(result) => {
                    self.pending.remove(&(result.cx, result.cz, result.sy));
                    return Some(result);
                }
                MeshJobResult::Cancelled { cx, cz, sy } => {
                    self.pending.remove(&(cx, cz, sy));
                }
            }
        }
        None
    }

    /// Returns `true` if a mesh request for `(cx, cz, sy)` has been enqueued
    /// but its result has not yet been collected.
    pub fn is_pending(&self, cx: i32, cz: i32, sy: i32) -> bool {
        self.pending.contains(&(cx, cz, sy))
    }

    /// Number of mesh jobs that have been accepted but not yet acknowledged by
    /// a worker. Useful for diagnosing streaming backlog.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_unpolled_jobs_remain_inside_pending_budget() {
        let (request_tx, request_rx) = bounded(MAX_PENDING_MESHES);
        let (result_tx, result_rx) = bounded(MAX_PENDING_MESHES);
        let mut loader = MeshLoader {
            request_tx,
            result_rx,
            pending: FxHashSet::default(),
        };
        for cx in 0..MAX_PENDING_MESHES as i32 {
            assert!(loader.request_mesh(cx, 0, 0));
            // Model a worker that already consumed the request.
            let req = request_rx.try_recv().unwrap();
            result_tx
                .send(MeshJobResult::Cancelled {
                    cx: req.cx,
                    cz: req.cz,
                    sy: req.sy,
                })
                .unwrap();
        }
        assert!(loader.request_mesh(0, 0, 0)); // Duplicate is already accepted.
        assert!(!loader.request_mesh(MAX_PENDING_MESHES as i32, 0, 0));
        assert!(loader.poll_result().is_none());
        assert_eq!(loader.pending_count(), 0);
        assert!(loader.request_mesh(MAX_PENDING_MESHES as i32, 0, 0));
    }

    fn quad() -> PackedQuad {
        PackedQuad::default()
    }

    #[test]
    fn from_meshes_prepares_terrain_and_merges_far_water() {
        let meshes = SubchunkMeshes {
            terrain: vec![quad(); 2],
            terrain_far: vec![quad(); 3],
            terrain_lod: vec![quad(); 1],
            water: vec![quad(); 4],
            water_far: vec![quad(); 5],
        };
        let result = MeshResult::from_meshes(1, 2, 3, 9, meshes);
        assert_eq!(result.mesh_version, 9);
        assert_eq!(result.num_quads, 2);
        assert_eq!(result.water_detail, 4);
        // Near water is followed by the merged far set.
        assert_eq!(result.water.len(), 9);
        // Every variant contributes to the uploaded buffer.
        assert_eq!(result.prepared_terrain.len(), 6);
    }

    #[test]
    fn from_meshes_ignores_far_water_without_near_water() {
        let meshes = SubchunkMeshes {
            water_far: vec![quad(); 5],
            ..SubchunkMeshes::default()
        };
        let result = MeshResult::from_meshes(0, 0, 0, 0, meshes);
        assert_eq!(result.water_detail, 0);
        assert!(result.water.is_empty());
        assert!(result.prepared_terrain.is_empty());
    }
}
