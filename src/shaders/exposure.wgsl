// Automatic exposure (src/app/post.rs).
//
// `build_histogram` bins the log2 luminance of the half-resolution scene
// (the first bloom level, before any blur is added onto it) into 256
// buckets. `average` then takes the mean log luminance of the pixels
// between two percentiles, so a small bright sky patch or a dark corner
// cannot swing the exposure, converts it into the exposure that maps that
// mean to the target key, and moves the current exposure towards it with an
// exponential, eye-like adaptation (faster towards a brighter scene).

struct ExposureParams {
    delta_time: f32,
    /// 1 = jump straight to the target (first frame).
    reset: u32,
    min_log_lum: f32,
    log_lum_range: f32,
    /// Scene luminance the average is mapped to.
    key: f32,
    min_exposure: f32,
    max_exposure: f32,
    /// Adaptation rates (1/s) when the image must get brighter / darker.
    speed_brighten: f32,
    speed_darken: f32,
    /// Fraction of the darkest / of all pixels below the averaged band.
    low_percentile: f32,
    high_percentile: f32,
    /// Passed through to the composite pass (`ExposureState.sharpen`).
    sharpen: f32,
};

struct ExposureState {
    exposure: f32,
    average_log_lum: f32,
    target_exposure: f32,
    sharpen: f32,
};

const BINS: u32 = 256u;
/// Average log2 luminance of a typical daylight frame (exposure ≈ 1.1 with
/// the 0.34 key); darker scenes adapt only by `DIM_ADAPTATION` of the gap.
const DIM_REFERENCE_LOG_LUM: f32 = -1.7;
const DIM_ADAPTATION: f32 = 0.75;

@group(0) @binding(0) var<uniform> params: ExposureParams;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> histogram: array<atomic<u32>, 256>;
@group(0) @binding(3) var<storage, read_write> state: ExposureState;

var<workgroup> local_bins: array<atomic<u32>, 256>;
var<workgroup> counts: array<u32, 256>;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

/// Bucket 0 holds black pixels; 1..255 cover the log range evenly.
fn bin_of(lum: f32) -> u32 {
    if !(lum > 1e-6) {
        return 0u;
    }
    let t = clamp((log2(lum) - params.min_log_lum) / params.log_lum_range, 0.0, 1.0);
    return 1u + u32(t * 254.0);
}

fn log_lum_of(bin: u32) -> f32 {
    if bin == 0u {
        return params.min_log_lum;
    }
    return params.min_log_lum + (f32(bin - 1u) + 0.5) / 254.0 * params.log_lum_range;
}

@compute @workgroup_size(16, 16)
fn build_histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    atomicStore(&local_bins[local], 0u);
    workgroupBarrier();
    let size = textureDimensions(source);
    if all(id.xy < size) {
        let lum = luminance(textureLoad(source, vec2<i32>(id.xy), 0).rgb);
        atomicAdd(&local_bins[bin_of(lum)], 1u);
    }
    workgroupBarrier();
    let count = atomicLoad(&local_bins[local]);
    if count > 0u {
        atomicAdd(&histogram[local], count);
    }
}

@compute @workgroup_size(256)
fn average(@builtin(local_invocation_index) local: u32) {
    counts[local] = atomicLoad(&histogram[local]);
    // Cleared for the next frame.
    atomicStore(&histogram[local], 0u);
    workgroupBarrier();
    if local != 0u {
        return;
    }
    state.sharpen = params.sharpen;
    var total = 0.0;
    for (var b = 0u; b < BINS; b++) {
        total += f32(counts[b]);
    }
    if total < 1.0 {
        return;
    }
    let low = total * params.low_percentile;
    let high = total * params.high_percentile;
    var below = 0.0;
    var sum = 0.0;
    var weight = 0.0;
    for (var b = 0u; b < BINS; b++) {
        let count = f32(counts[b]);
        // The part of this bucket that lies inside [low, high].
        let inside = max(min(below + count, high) - max(below, low), 0.0);
        sum += inside * log_lum_of(b);
        weight += inside;
        below += count;
    }
    let average_log_lum = sum / max(weight, 1.0);
    // Below daylight levels the eye adapts only partly: a torch-lit room or
    // a cave is opened up, but still reads darker than day instead of being
    // normalised to the same brightness.
    let adapted_log_lum = select(
        average_log_lum,
        DIM_REFERENCE_LOG_LUM + (average_log_lum - DIM_REFERENCE_LOG_LUM) * DIM_ADAPTATION,
        average_log_lum < DIM_REFERENCE_LOG_LUM,
    );
    let target_exposure = clamp(
        params.key / exp2(adapted_log_lum),
        params.min_exposure,
        params.max_exposure,
    );
    var exposure = target_exposure;
    let current = state.exposure;
    if params.reset == 0u && current > 0.0 && current == current {
        let log_now = log2(current);
        let log_target = log2(target_exposure);
        let speed = select(params.speed_darken, params.speed_brighten, log_target > log_now);
        exposure = exp2(log_now + (log_target - log_now) * (1.0 - exp(-params.delta_time * speed)));
    }
    state.exposure = exposure;
    state.average_log_lum = average_log_lum;
    state.target_exposure = target_exposure;
}
