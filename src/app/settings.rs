//! Player settings, stored as `settings.toml` in the platform config
//! directory (`~/.config/minerust/` on Linux, `%APPDATA%\Minerust\Minerust\config\`
//! on Windows). The file is created with defaults on first start and can be
//! edited by hand; unknown or out-of-range values fall back to defaults.
//! An older `graphics.cfg` next to it is migrated once.

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::graphics::GraphicsOptions;
use crate::logger::{LogLevel, log};
use crate::minerust_data::data::get_project_dirs;

const HEADER: &str = "\
# Minerust settings. Edit while the game is closed; changes apply at the next start.
# Delete a line (or the file) to restore its default.
#
# [graphics]
#   water          = \"realistic\" | \"classic\"
#   anti_aliasing  = \"taa\" | \"4x\" | \"2x\" | \"off\"
#   shadows        = true | false
#   god_rays       = \"quarter\" | \"half\" | \"full\" (resolution of the light shafts)
# [game]
#   render_distance   = 4..32 chunks (4..12 on phones)
#   fog               = true | false (no effect on phones)
#   fov               = 30..120 degrees (vertical)
#   mouse_sensitivity = multiplier, 1.0 is the default speed

";

/// The `[game]` section.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GameOptions {
    /// Render radius in chunks (see `minerust::set_render_distance`).
    pub render_distance: i32,
    /// Distance haze at the horizon. Defaults on for older settings files.
    #[serde(default = "default_fog")]
    pub fog: bool,
    /// Trace water reflections to half or all of the render distance.
    pub full_reflection_distance: bool,
    /// Vertical field of view in degrees.
    pub fov: f32,
    /// Mouse-look speed multiplier.
    pub mouse_sensitivity: f32,
}

impl Default for GameOptions {
    fn default() -> Self {
        Self {
            render_distance: minerust::DEFAULT_RENDER_DISTANCE,
            fog: true,
            full_reflection_distance: false,
            fov: 70.0,
            mouse_sensitivity: 1.0,
        }
    }
}

const fn default_fog() -> bool { true }

/// Knob position `[0, 1]` of the render distance slider for `chunks`.
pub fn render_distance_fraction(chunks: i32) -> f32 {
    let (lo, hi) = (minerust::MIN_RENDER_DISTANCE, minerust::RENDER_DISTANCE);
    (chunks - lo) as f32 / (hi - lo).max(1) as f32
}

/// Render distance (chunks) at slider position `fraction`.
pub fn render_distance_at(fraction: f32) -> i32 {
    let (lo, hi) = (minerust::MIN_RENDER_DISTANCE, minerust::RENDER_DISTANCE);
    lo + (fraction.clamp(0.0, 1.0) * (hi - lo) as f32).round() as i32
}

impl GameOptions {
    /// Mouse-look radians per pixel of mouse movement.
    pub fn look_radians_per_pixel(&self) -> f32 {
        0.002 * self.mouse_sensitivity
    }

    pub fn fov_radians(&self) -> f32 {
        self.fov.to_radians()
    }

    /// Distance (blocks) at which haze hides the terrain; 0 without haze. The
    /// light renderer never has any, whatever an older settings file says.
    pub fn fog_far(&self) -> f32 {
        if self.fog && !minerust::MOBILE {
            (minerust::render_distance() * minerust::CHUNK_SIZE) as f32
        } else {
            0.0
        }
    }

    fn clamped(self) -> Self {
        let default = Self::default();
        let finite = |v: f32, d: f32| if v.is_finite() { v } else { d };
        Self {
            render_distance: self
                .render_distance
                .clamp(minerust::MIN_RENDER_DISTANCE, minerust::RENDER_DISTANCE),
            fog: self.fog,
            full_reflection_distance: self.full_reflection_distance,
            fov: finite(self.fov, default.fov).clamp(30.0, 120.0),
            mouse_sensitivity: finite(self.mouse_sensitivity, default.mouse_sensitivity)
                .clamp(0.05, 10.0),
        }
    }
}

/// Everything in `settings.toml`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub graphics: GraphicsOptions,
    pub game: GameOptions,
}

/// Folder holding `settings.toml` and `keybinds.toml`.
pub fn config_dir() -> Option<PathBuf> {
    get_project_dirs().ok().map(|dirs| dirs.config_dir().to_path_buf())
}

impl Settings {
    fn path() -> Option<PathBuf> {
        config_dir().map(|dir| dir.join("settings.toml"))
    }

    /// Loads the settings, creating the file (or migrating `graphics.cfg`)
    /// when it does not exist yet.
    pub fn load() -> Self {
        let Some(path) = Self::path() else {
            return Self::default();
        };
        match fs::read_to_string(&path) {
            Ok(text) => Self::parse(&text).unwrap_or_else(|error| {
                log(
                    LogLevel::Error,
                    &format!("{} is invalid, using defaults: {error}", path.display()),
                );
                Self::default()
            }),
            Err(_) => {
                let legacy = path.with_file_name("graphics.cfg");
                let settings = Self {
                    graphics: fs::read_to_string(&legacy)
                        .map(|text| GraphicsOptions::parse(&text))
                        .unwrap_or_default(),
                    ..Self::default()
                };
                settings.save();
                settings
            }
        }
    }

    fn parse(text: &str) -> Result<Self, toml::de::Error> {
        let mut settings: Self = toml::from_str(text)?;
        settings.game = settings.game.clamped();
        Ok(settings)
    }

    fn to_text(&self) -> String {
        let body = toml::to_string_pretty(self).unwrap_or_default();
        format!("{HEADER}{body}")
    }

    /// Writes the settings; failures are logged and otherwise ignored.
    pub fn save(&self) {
        let Some(path) = Self::path() else {
            return;
        };
        let result = path
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|_| fs::write(&path, self.to_text()));
        if let Err(error) = result {
            log(
                LogLevel::Warning,
                &format!("Could not save settings to {}: {error}", path.display()),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::graphics::{AntiAliasing, WaterQuality};

    #[test]
    fn render_distance_slider_round_trips_every_value() {
        for chunks in minerust::MIN_RENDER_DISTANCE..=minerust::RENDER_DISTANCE {
            assert_eq!(render_distance_at(render_distance_fraction(chunks)), chunks);
        }
        assert_eq!(render_distance_at(-1.0), minerust::MIN_RENDER_DISTANCE);
        assert_eq!(render_distance_at(2.0), minerust::RENDER_DISTANCE);
    }

    #[test]
    fn settings_round_trip_and_fill_defaults() {
        let settings = Settings {
            graphics: GraphicsOptions {
                water: WaterQuality::Realistic,
                anti_aliasing: AntiAliasing::Msaa2,
                shadows: false,
                god_rays: crate::app::graphics::GodRaysResolution::Half,
            },
            game: GameOptions { render_distance: 12, fog: true, full_reflection_distance: false, fov: 90.0, mouse_sensitivity: 1.5 },
        };
        assert_eq!(Settings::parse(&settings.to_text()).unwrap(), settings);

        let partial = Settings::parse("[graphics]\nanti_aliasing = \"off\"\n[game]\nfov = 80\n").unwrap();
        assert_eq!(partial.graphics.anti_aliasing, AntiAliasing::Off);
        assert!(partial.graphics.shadows);
        assert_eq!(partial.game.fov, 80.0);
        assert_eq!(partial.game.render_distance, minerust::RENDER_DISTANCE);

        let wild = Settings::parse("[game]\nrender_distance = 1000\nfov = 5\nmouse_sensitivity = -3\n").unwrap();
        assert_eq!(wild.game.render_distance, minerust::RENDER_DISTANCE);
        assert_eq!(wild.game.fov, 30.0);
        assert_eq!(wild.game.mouse_sensitivity, 0.05);

        assert!(Settings::parse("[graphics]\nwater = \"lava\"\n").is_err());
    }
}
