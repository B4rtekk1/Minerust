//! Automated CPU frame-time benchmark.
//!
//! ```text
//! MINERUST_AUTOSTART=12345 MINERUST_BENCH=30 cargo run --release
//! ```
//!
//! With `MINERUST_BENCH=<seconds>` set (and a world entered, e.g. through
//! `MINERUST_AUTOSTART`), the camera flies a fixed curving path over the
//! terrain at `MINERUST_BENCH_SPEED` blocks per second (default 20, faster
//! than sprinting), which keeps chunk generation, meshing, uploads and
//! unloading busy (`MINERUST_BENCH_ALTITUDE`, default 6, sets the height
//! above the terrain). When the time is up the game prints per-section frame
//! statistics and the worst frames broken down by section, then exits.
//!
//! `MINERUST_BENCH_VIEW=path` with `MINERUST_BENCH_PATH=x0,y0,z0,x1,y1,z1`
//! is a GI stability test: the camera first stands still at the middle of
//! the segment (captures `path_ref_a` and `path_ref_b` once converged),
//! then runs back and forth along it at `MINERUST_BENCH_SPEED` (default 16,
//! sprinting), facing `x1,y1,z1`. Each pass through the middle saves
//! `path_fwd_N` / `path_back_N` from exactly the reference pose. Time is
//! counted in frames of a virtual `MINERUST_BENCH_FPS` (default 60), so
//! poses repeat exactly; compare the captures with
//! `tools/gi_stability.py`.
//!
//! `MINERUST_BENCH_VIEW=room` builds a closed plank room with a small
//! window facing the sun around the spawn and looks at the light shaft it
//! casts (god-rays test scene; pair it with `MINERUST_SUN_ANGLE`, which the
//! benchmark then holds still). `MINERUST_BENCH_VIEW=pose` with
//! `MINERUST_BENCH_POSE=x,y,z,yaw_deg,pitch_deg` holds a fixed camera (a
//! negative `y` stands on the terrain surface).
//!
//! `MINERUST_BENCH_VIEW=horizon` instead hovers high above the spawn and
//! slowly turns a full circle looking at the horizon (open-landscape
//! rendering cost, no streaming once loaded). `MINERUST_BENCH_SHADOWS=off`
//! disables sun shadows for the run (not saved).
//! `MINERUST_BENCH_RENDER_DISTANCE=<chunks>` switches the render distance
//! 5 s in, like the settings slider (not saved); the report then lists how
//! many chunks were loaded, visible and meshed. GPU pass times are
//! reported when the adapter supports timestamp queries.

use std::time::Instant;

use minerust::BlockType;

use super::state::{FrameProfile, GpuFrameProfile, State};
use crate::logger::{LogLevel, log};

/// Frames slower than this (CPU work, excluding the swap-chain wait) count
/// as spikes.
const SPIKE_MS: f32 = 4.0;
/// Seconds after the start that are not recorded (initial spawn loading).
const WARMUP_SECONDS: f32 = 2.0;
/// The horizon view waits for the whole render distance to load.
const HORIZON_WARMUP_SECONDS: f32 = 10.0;

/// The room view builds the room after this many seconds (spawn loaded)
/// and measures from `ROOM_WARMUP_SECONDS` (lighting and GI converged).
const ROOM_BUILD_SECONDS: f32 = 4.0;
const ROOM_WARMUP_SECONDS: f32 = 12.0;

/// Seconds the path test stands still before running (loading, then
/// GI convergence).
const PATH_SETTLE_SECONDS: f32 = 20.0;

pub struct Bench {
    /// GI stability path: start and end feet positions.
    path: Option<(glam::Vec3, glam::Vec3)>,
    /// Frames since the run started (path test time base).
    frame: u32,
    fps: f32,
    /// Capture the next presented frame under this name.
    capture: Option<String>,
    duration: f32,
    speed: f32,
    /// Height above the terrain (`MINERUST_BENCH_ALTITUDE`); the default
    /// depends on the scenario.
    altitude: Option<f32>,
    /// Horizon view: turn rate in radians per second
    /// (`MINERUST_BENCH_TURN`, degrees per second), instead of one circle.
    turn_rate: Option<f32>,
    horizon: bool,
    /// Room test scene: the floor height once built.
    room: Option<Option<i32>>,
    /// Fixed camera: feet position, yaw and pitch (radians).
    fixed_pose: Option<(glam::Vec3, f32, f32)>,
    /// Time of day held during the run (`MINERUST_SUN_ANGLE`).
    sun_angle: Option<f32>,
    shadows: Option<bool>,
    /// Render distance switched to after 5 s, as the settings slider does
    /// (`MINERUST_BENCH_RENDER_DISTANCE`, not saved).
    render_distance: Option<i32>,
    start: Option<(Instant, glam::Vec3)>,
    samples: Vec<Sample>,
    /// Camera position set for this frame, restored after the physics step
    /// so the path does not depend on frame time (gravity acts within the
    /// frame).
    pose: Option<glam::Vec3>,
}

#[derive(Clone, Copy)]
struct Sample {
    time: f32,
    wall_ms: f32,
    profile: FrameProfile,
    gpu: Option<GpuFrameProfile>,
}

impl Sample {
    /// CPU work of the frame: update plus render, minus waiting for the
    /// swap-chain image.
    fn cpu_ms(&self) -> f32 {
        self.profile.update_ms + self.profile.render_ms - self.profile.acquire_ms
    }
}

/// Named sections of a frame, in frame order.
fn sections(p: &FrameProfile) -> [(&'static str, f32); 16] {
    [
        ("update", p.update_ms),
        ("  network", p.network_ms),
        ("  chunk poll", p.chunk_poll_ms),
        ("  physics/snapshot", p.physics_snapshot_ms),
        ("  chunk requests", p.chunk_requests_ms),
        ("  chunk commit", p.chunk_commit_ms),
        ("  mesh commit", p.mesh_commit_ms),
        ("render", p.render_ms),
        ("  acquire (wait)", p.acquire_ms),
        ("  preparation", p.frame_preparation_ms),
        ("    visible cache", p.visible_cache_ms),
        ("    shadow grid", p.shadow_grid_ms),
        ("    mesh requests", p.render_chunk_scan_ms),
        ("  encode passes", p.encode_ms),
        ("  text", p.text_ms),
        ("  submit+present", p.submit_ms),
    ]
}

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f32 * q).round() as usize]
}

impl Bench {
    pub fn from_env() -> Option<Self> {
        let duration = std::env::var("MINERUST_BENCH").ok()?.parse::<f32>().ok()?;
        let speed = std::env::var("MINERUST_BENCH_SPEED")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20.0);
        let horizon = std::env::var("MINERUST_BENCH_VIEW").is_ok_and(|v| v == "horizon");
        let shadows = std::env::var("MINERUST_BENCH_SHADOWS").ok().map(|v| v != "off");
        let path = std::env::var("MINERUST_BENCH_VIEW")
            .is_ok_and(|v| v == "path")
            .then(|| std::env::var("MINERUST_BENCH_PATH").ok())
            .flatten()
            .and_then(|text| {
                let v: Vec<f32> = text.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                (v.len() == 6).then(|| (glam::Vec3::new(v[0], v[1], v[2]), glam::Vec3::new(v[3], v[4], v[5])))
            });
        let room = std::env::var("MINERUST_BENCH_VIEW").is_ok_and(|v| v == "room").then_some(None);
        let fixed_pose = std::env::var("MINERUST_BENCH_VIEW")
            .is_ok_and(|v| v == "pose")
            .then(|| std::env::var("MINERUST_BENCH_POSE").ok())
            .flatten()
            .and_then(|text| {
                let v: Vec<f32> = text.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                (v.len() == 5).then(|| (glam::Vec3::new(v[0], v[1], v[2]), v[3].to_radians(), v[4].to_radians()))
            });
        let sun_angle = std::env::var("MINERUST_SUN_ANGLE").ok().and_then(|s| s.parse().ok());
        let speed = if path.is_some() && std::env::var("MINERUST_BENCH_SPEED").is_err() { 16.0 } else { speed };
        let altitude = std::env::var("MINERUST_BENCH_ALTITUDE").ok().and_then(|s| s.parse().ok());
        let turn_rate = std::env::var("MINERUST_BENCH_TURN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .map(f32::to_radians);
        let fps = std::env::var("MINERUST_BENCH_FPS").ok().and_then(|s| s.parse().ok()).unwrap_or(60.0);
        Some(Self {
            path,
            frame: 0,
            fps,
            capture: None,
            duration,
            speed,
            altitude,
            turn_rate,
            horizon,
            room,
            fixed_pose,
            sun_angle,
            shadows,
            render_distance: std::env::var("MINERUST_BENCH_RENDER_DISTANCE").ok().and_then(|s| s.parse().ok()),
            start: None,
            samples: Vec::new(),
            pose: None,
        })
    }

    /// Name of a capture requested for the frame being rendered.
    pub fn take_capture(&mut self) -> Option<String> {
        self.capture.take()
    }

    fn warmup(&self) -> f32 {
        if self.path.is_some() {
            PATH_SETTLE_SECONDS
        } else if self.horizon {
            HORIZON_WARMUP_SECONDS
        } else if self.room.is_some() || self.fixed_pose.is_some() {
            ROOM_WARMUP_SECONDS
        } else {
            WARMUP_SECONDS
        }
    }

    /// Feet position, yaw and capture name of path-test frame `frame`.
    fn path_pose(&self, (a, b): (glam::Vec3, glam::Vec3), frame: u32) -> (glam::Vec3, f32, Option<String>) {
        let dir = b - a;
        let yaw = dir.z.atan2(dir.x);
        let mid = 0.5;
        let settle = (PATH_SETTLE_SECONDS * self.fps) as u32;
        let (u, capture) = if frame < settle {
            let name = if frame + 1 == settle - self.fps as u32 {
                Some("path_ref_a".to_string())
            } else if frame + 1 == settle {
                Some("path_ref_b".to_string())
            } else {
                None
            };
            (mid, name)
        } else {
            // Triangle wave from the middle: forward to the end, back to the
            // start, forward to the middle.
            let half = ((dir.length() / self.speed) * self.fps).round().max(2.0) as u32;
            let f = frame - settle;
            let cycle = 2 * half;
            let p = (f % cycle) as f32 / cycle as f32;
            let u = if p < 0.25 { mid + p * 2.0 } else if p < 0.75 { 1.0 - (p - 0.25) * 2.0 } else { (p - 0.75) * 2.0 };
            let n = f / cycle;
            let name = if f % cycle == 0 && f > 0 {
                Some(format!("path_fwd_{n}"))
            } else if f % cycle == half {
                Some(format!("path_back_{}", n + 1))
            } else {
                None
            };
            (u, name)
        };
        (a + dir * u, yaw, capture)
    }

    fn report(&self) -> String {
        let mut out = String::new();
        let n = self.samples.len().max(1) as f32;
        let mut cpu: Vec<f32> = self.samples.iter().map(Sample::cpu_ms).collect();
        cpu.sort_by(f32::total_cmp);
        let mut wall: Vec<f32> = self.samples.iter().map(|s| s.wall_ms).collect();
        wall.sort_by(f32::total_cmp);
        let spikes = cpu.iter().filter(|&&c| c > SPIKE_MS).count();
        let scenario = if self.horizon {
            "horizon view".to_string()
        } else if self.room.is_some() {
            "god-rays room".to_string()
        } else if self.fixed_pose.is_some() {
            "fixed pose".to_string()
        } else {
            format!("flight at {} blocks/s", self.speed)
        };
        out += &format!(
            "\n=== Frame benchmark: {} frames, {:.0} s, {scenario}{} ===\n",
            self.samples.len(),
            self.duration - self.warmup(),
            match self.shadows {
                Some(false) => ", shadows off",
                _ => "",
            }
        );
        out += &format!(
            "frame wall   avg {:6.2}  p50 {:6.2}  p99 {:6.2}  max {:6.2} ms\n",
            wall.iter().sum::<f32>() / n,
            percentile(&wall, 0.5),
            percentile(&wall, 0.99),
            percentile(&wall, 1.0)
        );
        out += &format!(
            "frame CPU    avg {:6.2}  p50 {:6.2}  p99 {:6.2}  max {:6.2} ms   spikes > {SPIKE_MS} ms: {spikes}\n\n",
            cpu.iter().sum::<f32>() / n,
            percentile(&cpu, 0.5),
            percentile(&cpu, 0.99),
            percentile(&cpu, 1.0)
        );
        out += &format!("{:<22}{:>8}{:>8}{:>8}{:>8}\n", "section (ms)", "avg", "p99", "max", "sum s");
        for (i, (name, _)) in sections(&FrameProfile::default()).iter().enumerate() {
            let mut values: Vec<f32> = self.samples.iter().map(|s| sections(&s.profile)[i].1).collect();
            let sum: f32 = values.iter().sum();
            values.sort_by(f32::total_cmp);
            out += &format!(
                "{name:<22}{:>8.3}{:>8.3}{:>8.3}{:>8.2}\n",
                sum / n,
                percentile(&values, 0.99),
                percentile(&values, 1.0),
                sum / 1000.0
            );
        }
        let gpu: Vec<GpuFrameProfile> = self.samples.iter().filter_map(|s| s.gpu).collect();
        if !gpu.is_empty() {
            let g = gpu.len() as f32;
            let avg = |f: fn(&GpuFrameProfile) -> f32| gpu.iter().map(f).sum::<f32>() / g;
            let mut frame: Vec<f32> = gpu.iter().map(|p| p.frame_ms).collect();
            frame.sort_by(f32::total_cmp);
            out += &format!(
                "\nGPU (ms, avg)  frame {:.2} (p99 {:.2})  cull {:.2}  opaque {:.2} (prepass {:.2}, shadow mask {:.2}, gi {:.2}, shading {:.2})  depth resolve {:.2}  hi-z {:.2}  water {:.2}  taa {:.2}  bloom+exposure {:.2}  god rays {:.2}  composite {:.2}  ui {:.2}  text {:.2}\n",
                avg(|p| p.frame_ms),
                percentile(&frame, 0.99),
                avg(|p| p.cull_ms),
                avg(|p| p.opaque_ms),
                avg(|p| p.prepass_ms),
                avg(|p| p.shadow_mask_ms),
                avg(|p| p.gi_ms),
                avg(|p| p.shading_ms),
                avg(|p| p.depth_resolve_ms),
                avg(|p| p.hiz_ms),
                avg(|p| p.water_ms),
                avg(|p| p.taa_ms),
                avg(|p| p.bloom_ms),
                avg(|p| p.god_rays_ms),
                avg(|p| p.composite_ms),
                avg(|p| p.ui_ms),
                avg(|p| p.text_ms),
            );
            let gi = std::array::from_fn::<f32, 6, _>(|i| {
                gpu.iter().map(|p| p.gi_parts_ms[i]).sum::<f32>() / g
            });
            let rays = std::array::from_fn::<f32, 3, _>(|i| {
                gpu.iter().map(|p| p.god_rays_parts_ms[i]).sum::<f32>() / g
            });
            let shadow = std::array::from_fn::<f32, 3, _>(|i| {
                gpu.iter().map(|p| p.shadow_parts_ms[i]).sum::<f32>() / g
            });
            out += &format!(
                "  gi split: trace {:.2}  restir {:.2}  temporal {:.2}  a-trous {:.2}  reflections {:.2}  cache {:.2} | god rays split: sun map {:.2}  march {:.2}  filter {:.2} | shadow split: trace {:.2}  refine {:.2}  rays {:.2}\n",
                gi[0], gi[1], gi[2], gi[3], gi[4], gi[5], rays[0], rays[1], rays[2],
                shadow[0], shadow[1], shadow[2],
            );
        }
        let mut worst: Vec<&Sample> = self.samples.iter().collect();
        worst.sort_by(|a, b| b.cpu_ms().total_cmp(&a.cpu_ms()));
        out += "\nworst frames (CPU ms; largest sections):\n";
        for sample in worst.iter().take(10) {
            let mut parts: Vec<(&str, f32)> = sections(&sample.profile)
                .into_iter()
                .filter(|(name, _)| name.starts_with("  ") && *name != "  acquire (wait)")
                .collect();
            parts.sort_by(|a, b| b.1.total_cmp(&a.1));
            let parts: Vec<String> = parts
                .iter()
                .take(4)
                .map(|(name, ms)| format!("{} {:.2}", name.trim(), ms))
                .collect();
            out += &format!(
                "  t={:5.1}s  cpu {:6.2}  wall {:6.2}  | {}\n",
                sample.time,
                sample.cpu_ms(),
                sample.wall_ms,
                parts.join(", ")
            );
        }
        out
    }
}

impl State {
    /// Moves the camera along the benchmark path. Call before `update`.
    pub(super) fn bench_before_frame(&mut self) {
        let Some(bench) = self.bench.as_mut() else {
            return;
        };
        if !self.has_entered_world {
            return;
        }
        if bench.start.is_none() {
            if let Some(shadows) = bench.shadows {
                self.graphics.shadows = shadows;
            }
        }
        let (start, origin) = *bench.start.get_or_insert((Instant::now(), self.camera.position));
        let t = start.elapsed().as_secs_f32();
        if t >= 5.0 && let Some(chunks) = bench.render_distance.take() {
            self.set_render_distance(chunks, false);
            return;
        }
        if let Some(angle) = bench.sun_angle {
            self.sun_angle = angle;
        }
        if let Some((mut pos, yaw, pitch)) = bench.fixed_pose {
            // A negative height stands on the generated terrain surface.
            if pos.y < 0.0 {
                let ground = self.world.read().get_terrain_height(pos.x.floor() as i32, pos.z.floor() as i32);
                pos.y = (ground + 1) as f32;
            }
            self.camera.position = pos;
            self.camera.velocity = glam::Vec3::ZERO;
            self.camera.yaw = yaw;
            self.camera.pitch = pitch;
            self.mouse_captured = true;
            self.show_debug_overlay = false;
            bench.pose = Some(pos);
            return;
        }
        if let Some(floor) = bench.room {
            let (ox, oz) = (origin.x.floor() as i32, origin.z.floor() as i32);
            let floor = match floor {
                Some(floor) => floor,
                None if t >= ROOM_BUILD_SECONDS => {
                    let floor = self.build_god_rays_room(ox, oz);
                    if let Some(bench) = self.bench.as_mut() {
                        bench.room = Some(Some(floor));
                    }
                    floor
                }
                None => {
                    let ground = self.world.read().get_terrain_height(ox, oz);
                    ground.max(minerust::SEA_LEVEL) + 11
                }
            };
            // `MINERUST_BENCH_ROOM_CAM=dx,dz,yaw_deg,pitch_deg` moves the
            // camera within the room (feet on the floor).
            let cam = std::env::var("MINERUST_BENCH_ROOM_CAM")
                .ok()
                .map(|text| text.split(',').filter_map(|s| s.trim().parse::<f32>().ok()).collect::<Vec<_>>())
                .filter(|v| v.len() == 4)
                .map(|v| (v[0], v[1], v[2].to_radians(), v[3].to_radians()))
                .unwrap_or((3.6, -3.4, 1.0f32.atan2(-0.62), 0.08));
            let pos = glam::Vec3::new(ox as f32 + cam.0, (floor + 1) as f32, oz as f32 + cam.1);
            self.camera.position = pos;
            self.camera.velocity = glam::Vec3::ZERO;
            self.camera.yaw = cam.2;
            self.camera.pitch = cam.3;
            self.mouse_captured = true;
            self.show_debug_overlay = false;
            if let Some(bench) = self.bench.as_mut() {
                bench.pose = Some(pos);
            }
            return;
        }
        if let Some(path) = bench.path {
            // Exposure adapts to what was seen before; hold it once the
            // references are taken so captures differ only in lighting.
            self.scene.freeze_exposure(bench.frame as f32 >= (PATH_SETTLE_SECONDS - 1.5) * bench.fps);
            let (mut pos, yaw, capture) = bench.path_pose(path, bench.frame);
            bench.frame += 1;
            // Stand on the cave floor nearest the interpolated height.
            {
                let world = self.world.read();
                let base = pos.y.round() as i32;
                let walkable = |y: i32| {
                    world.is_solid(pos.x.floor() as i32, y - 1, pos.z.floor() as i32)
                        && !world.is_solid(pos.x.floor() as i32, y, pos.z.floor() as i32)
                        && !world.is_solid(pos.x.floor() as i32, y + 1, pos.z.floor() as i32)
                };
                if let Some(y) = [base, base + 1, base - 1, base + 2, base - 2].into_iter().find(|&y| walkable(y)) {
                    pos.y = y as f32;
                }
            }
            self.camera.position = pos;
            self.camera.velocity = glam::Vec3::ZERO;
            self.camera.yaw = yaw;
            self.camera.pitch = -0.08;
            self.mouse_captured = true;
            // Captures are compared pixel by pixel: no overlay text.
            self.show_debug_overlay = false;
            bench.capture = capture;
            bench.pose = Some(pos);
            return;
        }
        if bench.horizon {
            // Hover high above the spawn and turn a full circle during the
            // measured part, looking slightly below the horizon.
            let ground = self.world.read().get_terrain_height(origin.x as i32, origin.z as i32);
            self.camera.position =
                glam::Vec3::new(origin.x, ground.max(minerust::SEA_LEVEL) as f32 + bench.altitude.unwrap_or(35.0), origin.z);
            self.camera.velocity = glam::Vec3::ZERO;
            let turn = match bench.turn_rate {
                // Mouse-like turning: a fixed rate (radians per second).
                Some(rate) => (t - HORIZON_WARMUP_SECONDS).max(0.0) * rate,
                None => {
                    ((t - HORIZON_WARMUP_SECONDS).max(0.0)
                        / (bench.duration - HORIZON_WARMUP_SECONDS).max(1.0))
                        * std::f32::consts::TAU
                }
            };
            self.camera.yaw = turn;
            self.camera.pitch = -0.12;
            self.mouse_captured = true;
            bench.pose = Some(self.camera.position);
            return;
        }
        // A gently curving path so the view direction and the set of loaded
        // chunks keep changing.
        let x = origin.x + bench.speed * t;
        let z = origin.z + (t * 0.25).sin() * 60.0;
        let ground = self.world.read().get_terrain_height(x.floor() as i32, z.floor() as i32);
        self.camera.position = glam::Vec3::new(x, ground.max(minerust::SEA_LEVEL) as f32 + bench.altitude.unwrap_or(6.0), z);
        self.camera.velocity = glam::Vec3::ZERO;
        self.camera.yaw = (t * 0.25).cos() * 0.6;
        self.camera.pitch = -0.2;
        self.mouse_captured = true;
        bench.pose = Some(self.camera.position);
    }

    /// Builds the god-rays test room around `(ox, oz)`: a closed 9×5×9 plank
    /// room raised above the terrain, a 2×2 window in the +z wall (towards
    /// the morning sun) and a plank block where the shaft lands. Returns
    /// the floor height.
    fn build_god_rays_room(&mut self, ox: i32, oz: i32) -> i32 {
        let mut changes = Vec::new();
        // `MINERUST_BENCH_ROOM_LIGHT=magma|lamp|glowstone|crystal`: a
        // light-leak test instead of the god-rays room. The window is
        // closed, a one-block plank wall at dz = 1 splits the room (with a
        // door at its +x end) and the light sits against its far side; the
        // near side (dz <= 0) must only get light through the door.
        let light = std::env::var("MINERUST_BENCH_ROOM_LIGHT").ok().map(|name| match name.as_str() {
            "lamp" => BlockType::Lamp,
            "glowstone" => BlockType::Glowstone,
            "crystal" => BlockType::GlowCrystal,
            _ => BlockType::Magma,
        });
        let floor = {
            let mut world = self.world.write();
            let mut top = minerust::SEA_LEVEL;
            for dx in -5..=5 {
                for dz in -5..=5 {
                    top = top.max(world.get_terrain_height(ox + dx, oz + dz));
                }
            }
            // Above the tree tops, so nothing outside shades the window.
            // `MINERUST_BENCH_ROOM_DEPTH=<blocks>` buries it that far below
            // the lowest terrain around instead (a cave for the light-leak
            // test).
            let floor = match std::env::var("MINERUST_BENCH_ROOM_DEPTH").ok().and_then(|v| v.parse::<i32>().ok()) {
                Some(depth) => {
                    let mut bottom = top;
                    for dx in -5..=5 {
                        for dz in -5..=5 {
                            bottom = bottom.min(world.get_terrain_height(ox + dx, oz + dz));
                        }
                    }
                    bottom - depth
                }
                None => top + 10,
            };
            for dx in -5..=5i32 {
                for dz in -5..=5i32 {
                    for dy in 0..=6 {
                        let shell = dx.abs() == 5 || dz.abs() == 5 || dy == 0 || dy == 6;
                        let window = dz == 5 && (-1..=0).contains(&dx) && (3..=4).contains(&dy);
                        let table = dy == 1 && (-3..=-2).contains(&dx) && (-1..=0).contains(&dz);
                        let mut block = if (shell && !window) || table {
                            BlockType::Planks
                        } else {
                            BlockType::Air
                        };
                        if let Some(light) = light {
                            let partition = dz == 1 && !(dx == 4 && (1..=2).contains(&dy));
                            if shell || partition {
                                block = BlockType::Planks;
                            } else if (dx, dy, dz) == (-1, 2, 2) {
                                block = light;
                            } else if (dx, dy, dz) == (-1, 1, 2) {
                                block = BlockType::Planks;
                            } else {
                                block = BlockType::Air;
                            }
                        }
                        let (x, y, z) = (ox + dx, floor + dy, oz + dz);
                        let old = world.get_block(x, y, z);
                        if old != block {
                            world.set_block(x, y, z, block);
                            changes.push((x, y, z, old, block));
                        }
                    }
                }
            }
            // `MINERUST_BENCH_ROOM_DETAILS=1`: detail-model test props
            // (torches on the table and walls, a ladder, crystals, a bush).
            if std::env::var("MINERUST_BENCH_ROOM_DETAILS").is_ok() {
                let props = [
                    ((-3, 2, -1), BlockType::Torch),
                    ((-2, 2, 0), BlockType::Torch),
                    ((-4, 3, 2), BlockType::WallTorchEast),
                    ((-4, 3, -3), BlockType::WallTorchEast),
                    ((0, 3, -4), BlockType::WallTorchSouth),
                    ((4, 1, -1), BlockType::LadderWest),
                    ((4, 2, -1), BlockType::LadderWest),
                    ((4, 3, -1), BlockType::LadderWest),
                    ((4, 4, -1), BlockType::LadderWest),
                    ((4, 5, -1), BlockType::LadderWest),
                    ((0, 1, -3), BlockType::CrystalCluster),
                    ((1, 1, -3), BlockType::CrystalCluster),
                    ((2, 1, -2), BlockType::CrystalCluster),
                    ((-1, 1, 3), BlockType::DeadBush),
                ];
                for ((dx, dy, dz), block) in props {
                    let (x, y, z) = (ox + dx, floor + dy, oz + dz);
                    let old = world.get_block(x, y, z);
                    world.set_block(x, y, z, block);
                    changes.push((x, y, z, old, block));
                }
            }
            floor
        };
        let positions: Vec<_> = changes.iter().map(|&(x, y, z, ..)| (x, y, z)).collect();
        self.mark_block_changes_dirty(&positions, &changes);
        self.rebuild_player_dirty_meshes_now(&positions);
        floor
    }

    /// Puts the camera back where [`Self::bench_before_frame`] placed it.
    /// Call after `update`.
    pub(super) fn bench_pin_camera(&mut self) {
        if let Some(pose) = self.bench.as_ref().and_then(|bench| bench.pose) {
            self.camera.position = pose;
            self.camera.velocity = glam::Vec3::ZERO;
        }
    }

    /// Records the finished frame; returns `true` when the run is over.
    pub(super) fn bench_after_frame(&mut self) -> bool {
        let wall_ms = self.frame_time_ms;
        let profile = self.frame_profile;
        let gpu = self.gpu_frame_profile;
        let Some(bench) = self.bench.as_mut() else {
            return false;
        };
        let Some((start, _)) = bench.start else {
            return false;
        };
        let time = if bench.path.is_some() {
            bench.frame as f32 / bench.fps
        } else {
            start.elapsed().as_secs_f32()
        };
        if time >= bench.warmup() {
            bench.samples.push(Sample { time, wall_ms, profile, gpu });
        }
        if time < bench.duration {
            return false;
        }
        let report = bench.report();
        let (loaded, span) = {
            let world = self.world.read();
            let (cx, cz) = (
                (self.camera.position.x / minerust::CHUNK_SIZE as f32).floor() as i32,
                (self.camera.position.z / minerust::CHUNK_SIZE as f32).floor() as i32,
            );
            let span = world.chunks.keys().map(|&(x, z)| (x - cx).abs().max((z - cz).abs())).max();
            (world.chunks.len(), span.unwrap_or(0))
        };
        let report = format!(
            "World: render distance {}, {loaded} chunks loaded (out to {span}), {} columns visible, {} meshed\n{report}",
            minerust::render_distance(),
            self.visible_chunk_columns.len(),
            self.chunks_rendered,
        );
        println!("{report}");
        log(LogLevel::Info, &report);
        true
    }
}
