//! Local, deterministic erosion operators.
//!
//! A chunk must be a pure function of `(seed, x, z)`, so a global iterative
//! simulation is not possible without introducing chunk-order dependent state
//! or seams.  Instead the pipeline applies a fixed-radius operator to the raw
//! height field.  The operator is evaluated with the same stencil for every
//! column, which makes neighbouring chunks agree exactly while still producing
//! the characteristic effects of erosion:
//!
//! * **Thermal erosion** limits slope above a talus angle by moving material
//!   from high cells to their lower neighbours.  This rounds cliffs and
//!   accumulates scree at their feet.
//! * **Hydraulic erosion** lowers cells along the steepest descent direction,
//!   weighted by a smooth discharge field.  It carves gullies and deepens
//!   valley floors where water would concentrate.

/// Parameters shared by both erosion passes.
#[derive(Clone, Copy, Debug)]
pub struct ErosionSettings {
    pub thermal_passes: u8,
    pub hydraulic_passes: u8,
    /// Maximum stable height difference between neighbouring cells.
    pub talus: f32,
    /// Overall multiplier derived from the preset and quality level.
    pub strength: f32,
}

impl ErosionSettings {
    pub fn new(passes: (u8, u8), strength: f32) -> Self {
        Self {
            thermal_passes: passes.0,
            hydraulic_passes: passes.1,
            // A talus of roughly three blocks per block keeps gentle hills
            // untouched while cutting the sharp noise spikes that read as
            // un-eroded terrain.
            talus: 3.0,
            strength: strength.clamp(0.0, 1.0),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.strength > 0.0 && (self.thermal_passes > 0 || self.hydraulic_passes > 0)
    }
}

pub(crate) const NEIGHBOURS: [(i32, i32, f32); 8] = [
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, 1.414_213_6),
    (1, -1, 1.414_213_6),
    (-1, 1, 1.414_213_6),
    (-1, -1, 1.414_213_6),
];

/// Applies the erosion operator to one column.
///
/// `neighbours` are the *raw* heights of the eight surrounding columns in
/// [`NEIGHBOURS`] order (without erosion), so all passes see the same
/// deterministic input.  `discharge` is a smooth `0..=1` value describing how
/// much water the area receives.
pub fn erode(height: f32, neighbours: &[f32; 8], discharge: f32, settings: ErosionSettings) -> f32 {
    if !settings.is_enabled() {
        return height;
    }

    let mut current = height;
    for _ in 0..settings.thermal_passes {
        let mut delta = 0.0;
        for (index, (_, _, distance)) in NEIGHBOURS.iter().enumerate() {
            let neighbour = neighbours[index];
            if !neighbour.is_finite() {
                continue;
            }
            let difference = (neighbour - current) / distance;
            if difference.abs() > settings.talus {
                // Move material towards equilibrium. A positive difference
                // means the neighbour is higher (fill this cell); a negative
                // difference means this cell is higher (lower it).
                delta += difference.signum()
                    * (difference.abs() - settings.talus).min(12.0)
                    * 0.045
                    * settings.strength;
            }
        }
        current += delta;
    }

    if settings.hydraulic_passes > 0 {
        // Steepest descent and average slope control stream power.
        let mut steepest = 0.0f32;
        let mut average_slope = 0.0f32;
        for (index, (_, _, distance)) in NEIGHBOURS.iter().enumerate() {
            let neighbour = neighbours[index];
            if !neighbour.is_finite() {
                continue;
            }
            let drop = (current - neighbour) / distance;
            average_slope += drop.max(0.0);
            steepest = steepest.max(drop);
        }
        average_slope /= NEIGHBOURS.len() as f32;
        let stream_power = steepest.max(average_slope * 0.6)
            * (0.35 + 0.65 * discharge.clamp(0.0, 1.0))
            * 0.55
            * settings.strength;
        for _ in 0..settings.hydraulic_passes {
            // Apply the same deterministic cut each pass; clamping prevents
            // narrow noise peaks from turning into holes.
            current -= stream_power.min(2.2);
        }
    }

    current
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_ground_is_unchanged() {
        let settings = ErosionSettings::new((3, 2), 1.0);
        assert!((erode(70.0, &[70.0; 8], 0.5, settings) - 70.0).abs() < 1.0e-5);
    }

    #[test]
    fn erosion_reduces_sharp_peaks_and_fills_pits() {
        let settings = ErosionSettings::new((4, 1), 1.0);
        let lowered = erode(90.0, &[70.0; 8], 0.5, settings);
        assert!(lowered < 90.0, "peak was not eroded: {lowered}");

        let raised = erode(50.0, &[70.0; 8], 0.5, settings);
        assert!(raised > 50.0, "pit was not filled: {raised}");
    }

    #[test]
    fn disabled_erosion_is_a_no_op() {
        let settings = ErosionSettings::new((0, 0), 1.0);
        assert_eq!(erode(80.0, &[70.0; 8], 1.0, settings), 80.0);
    }
}
