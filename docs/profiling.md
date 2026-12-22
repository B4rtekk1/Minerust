# Profiling and benchmarking

Always measure a **release** build. Debug builds are an order of magnitude
slower and their profile says little about the shipped game.

## In-game overlay

Press `C` in game for the performance overlay: FPS, frame time, CPU
sections of `update` and `render`, and per-pass GPU times when the adapter
supports timestamp queries.

## Built-in benchmark

The game has a scripted benchmark that prints per-section CPU statistics,
the worst frames, and average GPU pass times, then exits:

```bash
MINERUST_AUTOSTART=12345 MINERUST_BENCH=30 cargo run --release
```

| Variable | Effect |
|---|---|
| `--seed <seed>` | Skips the menu and enters a fresh world with this seed |
| `MINERUST_AUTOSTART=<seed>` | Same as `--seed`, for scripts and benchmarks |
| `MINERUST_BENCH=<seconds>` | Runs the benchmark for this long, then prints the report and exits |
| `MINERUST_BENCH_SPEED=<blocks/s>` | Flight speed of the default scenario (default 20), which keeps streaming and meshing busy |
| `MINERUST_BENCH_ALTITUDE=<blocks>` | Height above the terrain: default flight (default 6) and horizon view (default 35) |
| `MINERUST_BENCH_TURN=<degrees/s>` | Horizon view turns at this rate (like turning with the mouse) instead of one slow circle |
| `MINERUST_BENCH_VIEW=horizon` | Hovers above spawn and slowly turns looking at the horizon: rendering cost without streaming |
| `MINERUST_BENCH_VIEW=path` + `MINERUST_BENCH_PATH=x0,y0,z0,x1,y1,z1` | GI stability test, see below |
| `MINERUST_BENCH_VIEW=room` | Builds a closed plank room with a window towards the sun near spawn and looks at the light shaft (god-rays test; pair with `MINERUST_SUN_ANGLE`, held still during the run). `MINERUST_BENCH_ROOM_CAM=dx,dz,yaw_deg,pitch_deg` moves the camera within the room, e.g. `-1.2,3.0,80,20` stands in the beam looking at the window |
| `MINERUST_BENCH_VIEW=pose` + `MINERUST_BENCH_POSE=x,y,z,yaw_deg,pitch_deg` | Fixed camera (negative `y` stands on the terrain), e.g. `60,-1,-10,80,8` with `MINERUST_SUN_ANGLE=0.25` for shafts through trees on seed 12345 |
| `MINERUST_BENCH_ROOM_LIGHT=magma\|lamp\|glowstone\|crystal` | Turns the room into a light-leak test: window closed, a one-block plank wall splits it (door at its +x end), the light sits against the far side; the near side (`dz <= 0`) must only get light through the door. `MINERUST_BENCH_ROOM_DEPTH=<blocks>` buries the room that far below the terrain (a cave), e.g. `24` with `MINERUST_BENCH_ROOM_CAM=-1,-3.5,90,10` looks at the dark side |
| `MINERUST_GOD_RAYS=quarter\|half\|full` | Overrides the saved god-rays resolution for this run |
| `MINERUST_BENCH_SHADOWS=off` | Disables sun shadows for the run without saving the setting |
| `MINERUST_AA=taa\|4x\|2x\|off` | Overrides the saved anti-aliasing for this run (A/B comparisons) |

The GPU line splits `opaque` into the depth prepass, the shadow mask, the
GI passes (which include the terrain reflection passes) and the terrain
shading pass (the in-game overlay shows the same split). The line below it
splits the GI, the god rays and the shadow mask into their own passes.

When adding a timestamp slot (`GpuFrameProfile` in `src/app/state.rs`): wgpu
resets every query from a pass's begin index to its end index when the pass
starts. A begin/end pair must therefore never enclose a slot already written
in the same frame, or resolving the queries hangs the GPU.

For a reliable A/B comparison run each variant at least twice: run-to-run
noise is around 0.2 ms, and laptop GPUs drift with temperature.

## GI stability test (sprinting)

Measures how much the GI shimmers or lags while the player sprints, by
comparing frames taken from exactly the same pose: once after standing still
(converged) and again on every pass while running back and forth.

```bash
cargo run --release --example find_crystal_path -- 12345   # prints a MINERUST_BENCH_PATH
MINERUST_AUTOSTART=12345 MINERUST_BENCH=40 MINERUST_BENCH_VIEW=path \
  MINERUST_BENCH_PATH=244,44,18,244,44,34 MINERUST_CAPTURE_DIR=/tmp/gi \
  cargo run --release
python3 tools/gi_stability.py /tmp/gi --sheet /tmp/gi/sheet.png
```

The path test runs at `MINERUST_BENCH_SPEED` (default 16, sprinting) with
time counted in frames of `MINERUST_BENCH_FPS` (default 60), hides the debug
overlay and holds the exposure once the references are taken. Lower scores
are better; `ref_a` is the noise floor of a standing camera. Run with
`MINERUST_AA=off` to keep TAA out of the comparison. Seed 12345 reference
paths: crystal grotto `244,44,18,244,44,34`; deep-city street with long
views `237,24,298,237,24,366` (use `MINERUST_BENCH=60`).

## Other switches

| Variable | Effect |
|---|---|
| `MINERUST_GPU_LOG=1` | Logs averaged GPU pass times every 5 seconds |
| `MINERUST_CAPTURE=6,9` | Saves the frame as `capture_N.png` at these seconds after start (for before/after screenshots) |
| `MINERUST_CAPTURE_DIR=<dir>` | Output folder for the captures (default: current directory) |
| `MINERUST_SUN_ANGLE=0.35` | Start time of day as the sun angle in radians (0 = sunrise, π/2 = noon), for repeatable captures |
| `MINERUST_FAR_SHADOWS=off` | Disables the far shadow field (A/B tests) |
| `WGPU_DEBUG=1` | Enables wgpu debug labels so passes are named in external profilers |
| `MINERUST_SHADER_CHECKS=1` | Restores wgpu's full shader runtime checks (loop bounding, integer-division guards), which the game turns off for its own shaders (`src/render/shader.rs`, about 0.4 ms of GPU time at 1080p); for A/B tests or chasing a GPU hang |
| `MINERUST_WAYLAND=1` | Linux: use native Wayland even on NVIDIA, where XWayland is picked by default |

## Graphics settings

Settings are stored in the `[graphics]` section of `settings.toml` in the
platform config directory (`~/.config/minerust/settings.toml` on Linux) and
can be changed in the menu (anti-aliasing applies at the next start).

| Key | Values | Cost |
|---|---|---|
| `anti_aliasing` | `taa`, `4x`, `2x`, `off` | `taa` (default): temporal AA, ~0.6 ms at 1080p on an RTX 3050 Laptop including the light-shaft upsampling it takes over from the composite pass, smooths texture and shading aliasing too; MSAA 4× costs roughly 1.4 ms and 2× roughly 0.7 ms and only smooths geometry edges |
| `shadows` | `on`, `off` | Ray-traced sun shadows (shadow mask pass) |
| `god_rays` | `quarter`, `half`, `full` | Resolution of the volumetric light shafts. On an RTX 3050 Laptop at 1080p: half (default) 0.9 ms in a room and looking at the sun through trees (about 0.2 ms of it builds the sun-space occluder map); quarter about 0.45 ms. Before the occluder map (per-sample voxel traces) quarter cost 0.8 / 1.7 ms and half 2.8 / 6.1 ms |
| `water` | `realistic`, `classic` | `realistic` traces water reflections and keeps the voxel grid streamed for terrain reflections and GI |

## Nsight Graphics GPU Trace (NVIDIA, Linux)

A GPU Trace gives per-pass times and hardware metrics (occupancy, register
use, unit throughput). A recipe that works from the command line:

```bash
NGFX=/opt/nvidia/nsight-graphics-for-linux/<version>/host/linux-desktop-nomad-x64
WAYLAND_DISPLAY= MINERUST_AUTOSTART=12345 WGPU_DEBUG=1 QT_QPA_PLATFORM=offscreen \
  timeout -k 5 240 $NGFX/ngfx --activity "GPU Trace Profiler" \
  --exe "$PWD/target/release/minerust" --dir "$PWD" \
  --start-after-frames 1500 --limit-to-frames 2 --auto-export --output-dir trace
```

Per-pass times are written to `trace/BASE/D3DPERF_EVENTS.xls` and metrics to
`GPUTRACE_REGIMES.xls` (both tab-separated text). Notes:

- Late triggers (4000+ frames) can freeze the game under capture; keep the
  trigger early and the `timeout` in place.
- Nsight locks GPU clocks to base, so absolute times are 30–40 % higher than
  in normal play. Compare runs with each other, not with the in-game overlay.
- After an optimisation the same frame number is reached sooner, with less of
  the world loaded; check that draw counts match before comparing runs.

## Shipped builds

`cargo build --profile dist` is `release` with full (fat) LTO and no debug
info. Meshing runs about 10 % and world generation about 3 % faster, at
roughly twice the link time, so the release workflow uses it while
day-to-day `--release` builds keep thin LTO.

## CPU profiling

```bash
perf record --call-graph=dwarf target/release/minerust
perf report
```

Add `debug = true` under `[profile.release]` in `Cargo.toml` while
profiling to get symbols.

## Offline tools

```bash
# CPU meshing cost and quad counts for a generated region
cargo run --release --example mesh_bench -- 12345

# Top-down PNG of the generator output (seed, radius in chunks, output file)
cargo run --release --example world_map -- 12345 64 map.png
```
