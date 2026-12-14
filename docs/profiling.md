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
| `MINERUST_BENCH_VIEW=horizon` | Hovers above spawn and slowly turns looking at the horizon: rendering cost without streaming |
| `MINERUST_BENCH_SHADOWS=off` | Disables sun shadows for the run without saving the setting |
| `MINERUST_AA=taa\|4x\|2x\|off` | Overrides the saved anti-aliasing for this run (A/B comparisons) |

For a reliable A/B comparison run each variant at least twice: run-to-run
noise is around 0.2 ms, and laptop GPUs drift with temperature.

## Other switches

| Variable | Effect |
|---|---|
| `MINERUST_GPU_LOG=1` | Logs averaged GPU pass times every 5 seconds |
| `MINERUST_CAPTURE=6,9` | Saves the frame as `capture_N.png` at these seconds after start (for before/after screenshots) |
| `MINERUST_CAPTURE_DIR=<dir>` | Output folder for the captures (default: current directory) |
| `MINERUST_FAR_SHADOWS=off` | Disables the far shadow field (A/B tests) |
| `WGPU_DEBUG=1` | Enables wgpu debug labels so passes are named in external profilers |
| `MINERUST_WAYLAND=1` | Linux: use native Wayland even on NVIDIA, where XWayland is picked by default |

## Graphics settings

Settings are stored in the `[graphics]` section of `settings.toml` in the
platform config directory (`~/.config/minerust/settings.toml` on Linux) and
can be changed in the menu (anti-aliasing applies at the next start).

| Key | Values | Cost |
|---|---|---|
| `anti_aliasing` | `taa`, `4x`, `2x`, `off` | `taa` (default): temporal AA, ~0.6–0.7 ms at 1080p on an RTX 3050 Laptop, smooths texture and shading aliasing too; MSAA 4× costs roughly 1.4 ms and 2× roughly 0.7 ms and only smooths geometry edges |
| `shadows` | `on`, `off` | Ray-traced sun shadows (shadow mask pass) |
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
