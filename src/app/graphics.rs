//! Player-selectable graphics options, persisted between runs.

use serde::{Deserialize, Serialize};

/// How water surfaces are rendered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WaterQuality {
    /// Lightweight water shading with a flat surface.
    #[default]
    Classic,
    /// Physically shaded flat water with depth-based colour and reflections.
    Realistic,
}

impl WaterQuality {
    pub fn toggled(self) -> Self {
        match self {
            Self::Classic => Self::Realistic,
            Self::Realistic => Self::Classic,
        }
    }

    /// Value passed to the shaders in the `water_quality` uniform slot.
    pub fn shader_value(self) -> f32 {
        match self {
            Self::Classic => 0.0,
            Self::Realistic => 1.0,
        }
    }

    pub fn menu_label(self) -> &'static str {
        match self {
            Self::Classic => "WATER: CLASSIC",
            Self::Realistic => "WATER: REALISTIC",
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Realistic => "realistic",
        }
    }
}

/// Anti-aliasing. Changing it rebuilds every render pipeline, so the
/// choice is saved and applied at the next start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AntiAliasing {
    /// Temporal anti-aliasing (src/app/post.rs): jittered single-sample
    /// rendering accumulated over frames. Smooths every kind of aliasing
    /// (edges, textures, shading, specular) and costs less than MSAA.
    #[default]
    #[serde(rename = "taa")]
    Taa,
    /// 4× MSAA: smooth geometry edges, highest raster and memory cost.
    #[serde(rename = "4x")]
    Msaa4,
    /// 2× MSAA: roughly half the multisample cost.
    #[serde(rename = "2x")]
    Msaa2,
    /// No anti-aliasing: cheapest, visibly jagged edges.
    #[serde(rename = "off")]
    Off,
}

impl AntiAliasing {
    pub fn next(self) -> Self {
        match self {
            Self::Taa => Self::Msaa4,
            Self::Msaa4 => Self::Msaa2,
            Self::Msaa2 => Self::Off,
            Self::Off => Self::Taa,
        }
    }

    pub fn sample_count(self) -> u32 {
        match self {
            Self::Msaa4 => 4,
            Self::Msaa2 => 2,
            Self::Taa | Self::Off => 1,
        }
    }

    pub fn menu_label(self) -> &'static str {
        match self {
            Self::Taa => "ANTI-ALIASING: TAA",
            Self::Msaa4 => "ANTI-ALIASING: 4X",
            Self::Msaa2 => "ANTI-ALIASING: 2X",
            Self::Off => "ANTI-ALIASING: OFF",
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Taa => "taa",
            Self::Msaa4 => "4x",
            Self::Msaa2 => "2x",
            Self::Off => "off",
        }
    }

    /// `MINERUST_AA=taa|4x|2x|off` overrides the saved choice for this run
    /// (benchmarks and A/B comparisons).
    pub fn from_env() -> Option<Self> {
        let value = std::env::var("MINERUST_AA").ok()?;
        [Self::Taa, Self::Msaa4, Self::Msaa2, Self::Off]
            .into_iter()
            .find(|aa| aa.key() == value)
    }
}

/// Resolution of the volumetric light shafts (`src/app/god_rays.rs`) per
/// axis, relative to the screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GodRaysResolution {
    Full,
    /// Default: the march reads a sun-space occluder map instead of tracing
    /// the voxel grid per sample, so half resolution costs about what
    /// quarter used to and keeps beam edges sharp.
    #[default]
    Half,
    Quarter,
}

impl GodRaysResolution {
    pub const ALL: [Self; 3] = [Self::Full, Self::Half, Self::Quarter];

    /// Screen pixels per god-rays texel along each axis.
    pub fn divisor(self) -> u32 {
        match self {
            Self::Full => 1,
            Self::Half => 2,
            Self::Quarter => 4,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Half => "half",
            Self::Quarter => "quarter",
        }
    }

    /// `MINERUST_GOD_RAYS=full|half|quarter` overrides the saved choice for
    /// this run (benchmarks and A/B comparisons).
    pub fn from_env() -> Option<Self> {
        let value = std::env::var("MINERUST_GOD_RAYS").ok()?;
        Self::ALL.into_iter().find(|r| r.key() == value)
    }
}

/// Graphics options chosen in the main menu; the `[graphics]` section of
/// `settings.toml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsOptions {
    pub water: WaterQuality,
    pub anti_aliasing: AntiAliasing,
    /// Ray-marched voxel sun shadows (toggled in game with F7).
    pub shadows: bool,
    /// Resolution of the volumetric light shafts.
    pub god_rays: GodRaysResolution,
}

impl Default for GraphicsOptions {
    fn default() -> Self {
        Self {
            water: WaterQuality::default(),
            anti_aliasing: AntiAliasing::default(),
            shadows: true,
            god_rays: GodRaysResolution::default(),
        }
    }
}

impl GraphicsOptions {
    /// The saved options (the `[graphics]` section of `settings.toml`).
    pub fn load() -> Self {
        super::settings::Settings::load().graphics
    }

    /// Parses the legacy `graphics.cfg` format (`key=value` lines), used to
    /// migrate it into `settings.toml`.
    pub(super) fn parse(text: &str) -> Self {
        let mut options = Self::default();
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match (key.trim(), value.trim()) {
                ("water", v) if v == WaterQuality::Realistic.key() => {
                    options.water = WaterQuality::Realistic;
                }
                ("shadows", v) => options.shadows = v != "off",
                ("aa", v) => {
                    for aa in [
                        AntiAliasing::Taa,
                        AntiAliasing::Msaa4,
                        AntiAliasing::Msaa2,
                        AntiAliasing::Off,
                    ] {
                        if v == aa.key() {
                            options.anti_aliasing = aa;
                        }
                    }
                }
                _ => {}
            }
        }
        options
    }

    /// Stores these options in `settings.toml`, keeping its other sections.
    pub fn save(&self) {
        let mut settings = super::settings::Settings::load();
        settings.graphics = *self;
        settings.save();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_round_trip_through_text() {
        let realistic = GraphicsOptions {
            water: WaterQuality::Realistic,
            ..Default::default()
        };
        assert_eq!(GraphicsOptions::parse("water=realistic\n"), realistic);
        let off = GraphicsOptions::parse("water=classic\naa=off\n");
        assert_eq!(off.anti_aliasing, AntiAliasing::Off);
        assert_eq!(off.anti_aliasing.sample_count(), 1);
        assert_eq!(AntiAliasing::Off.next(), AntiAliasing::Taa);
        assert_eq!(AntiAliasing::Taa.next(), AntiAliasing::Msaa4);
        assert_eq!(AntiAliasing::Taa.sample_count(), 1);
        assert_eq!(GraphicsOptions::parse("water=classic"), GraphicsOptions::default());
        assert_eq!(GraphicsOptions::parse("garbage"), GraphicsOptions::default());
        assert!(GraphicsOptions::default().shadows);
        assert!(!GraphicsOptions::parse("shadows=off").shadows);
        assert_eq!(WaterQuality::Classic.toggled(), WaterQuality::Realistic);
    }
}
