//! River, lake and swamp placement.
//!
//! Rivers are represented as a *drainage potential*: the zero set of a
//! low-frequency warped field.  A second, narrower field adds tributaries whose
//! strength depends on a smooth discharge estimate.  Combining two scales
//! avoids the single-width "blue line" look of a plain noise contour while
//! remaining a pure function of the column coordinates, so channels meet
//! exactly at chunk borders and never depend on chunk load order.

use super::config::GenerationConfig;
use super::fields::FieldSet;

pub const SEA_LEVEL: f32 = 64.0;

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Water-related masks for one column.
#[derive(Clone, Copy, Debug, Default)]
pub struct WaterSample {
    /// Narrow channel strength (`1` on the river bed).
    pub river: f32,
    /// Broad valley influence around the channel.
    pub valley: f32,
    /// Lake strength (`1` in the deepest part).
    pub lake: f32,
    /// Swamp flattening strength.
    pub swamp: f32,
    /// Estimated discharge used by erosion and river width.
    pub discharge: f32,
    /// Height after water shaping.
    pub height: f32,
}

/// Sample the water system and carve it into `height`.
///
/// `height` is the dry-land relief before rivers; the returned height has
/// valleys, channels, lakes and swamps applied.
pub fn shape_water(
    fields: &FieldSet,
    config: &GenerationConfig,
    warped_x: f32,
    warped_z: f32,
    x: f32,
    z: f32,
    height: f32,
    continental: f32,
    mountain: f32,
) -> WaterSample {
    let sea = SEA_LEVEL;
    let mut shaped = height;

    // Discharge: broad wet regions feed wider rivers. Keeping this
    // independent of the channel field makes local river width coherent over
    // hundreds of blocks rather than per-column noise.
    let discharge = (fields.discharge.get_noise_2d(x, z) * 0.5 + 0.5).clamp(0.0, 1.0);
    let river_density = config.river_density;

    // Main channels follow warped coordinates; a second field cuts the
    // narrower tributaries that join them.
    let main_distance = fields
        .river
        .get_noise_2d(warped_x * 0.9 + 1700.0, warped_z * 0.9 - 900.0)
        .abs();
    let tributary_distance = fields
        .river_detail
        .get_noise_2d(x * 1.35 + 4100.0, z * 1.35 - 2600.0)
        .abs();
    let main_width = (0.012 + 0.010 * discharge) * river_density.max(0.0);
    let tributary_width = main_width * 0.42;
    let tributary_activity = smoothstep(0.34, 0.78, discharge) * river_density.min(1.0);

    let main = if main_width > 0.0 {
        (1.0 - smoothstep(main_width * 0.42, main_width, main_distance)).max(0.0)
    } else {
        0.0
    };
    let tributary = if tributary_activity > 0.0 {
        (1.0 - smoothstep(tributary_width * 0.3, tributary_width, tributary_distance))
            .max(0.0)
            * tributary_activity
    } else {
        0.0
    };
    let channel = main.max(tributary);
    let broad = if main_width > 0.0 {
        (1.0 - smoothstep(main_width, main_width * 5.5, main_distance)).max(0.0)
    } else {
        0.0
    };

    let on_land = smoothstep(-0.06, 0.10, continental);
    // Rivers fade out below the snow line of high ranges: glaciers and bare
    // rock replace running water near the summits.
    let altitude_fade = {
        let high = smoothstep(sea + 28.0, sea + 78.0, height);
        let peaks = smoothstep(0.12, 0.48, mountain);
        1.0 - high * peaks
    };
    let river = channel * on_land * altitude_fade;
    let valley = broad * on_land * altitude_fade;

    if valley > 0.0 {
        // The valley is pulled towards a graded profile, then the channel is
        // cut below sea level so every river reaches the ocean.
        let valley_floor = sea + 1.4 + (height - sea).max(0.0) * 0.2;
        shaped = lerp(shaped, valley_floor.min(shaped), valley * 0.88);
        let channel_floor = sea - 1.8 - config.river_depth * river;
        shaped = lerp(shaped, channel_floor, river);
    }

    // Lowland lakes occupy broad basins. A small islet field breaks up the
    // largest lakes without affecting the surrounding shoreline.
    let lowland = 1.0 - smoothstep(sea + 6.0, sea + 22.0, shaped);
    let lake = smoothstep(0.36, 0.62, fields.lakes.get_noise_2d(x, z))
        * lowland
        * smoothstep(0.03, 0.15, continental)
        * (1.0 - mountain)
        * smoothstep(0.0, 0.22, river_density + 0.25);
    if lake > 0.0 {
        shaped = lerp(shaped, sea - 2.0 - 4.5 * lake, lake);
    }

    // Swamps flatten warm, wet lowlands into shallow pools between grass
    // patches. The swamp mask is intentionally separate from lake strength so
    // a swamp can border a lake without becoming one.
    let swamp = smoothstep(0.32, 0.62, discharge)
        * lowland
        * on_land
        * (1.0 - river)
        * (1.0 - lake);
    if swamp > 0.0 {
        let target = sea - 0.25 + fields.hills.get_noise_2d(x * 3.0, z * 3.0) * 2.0;
        shaped = lerp(shaped, target, swamp * 0.8);
    }

    WaterSample {
        river,
        valley,
        lake,
        swamp,
        discharge,
        height: shaped,
    }
}
